# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A policy that compiles its model itself - torch.compile around it, in place, on a method of it or on one of its own, or
torch.jit.script - is left as it compiled it by optimize(): what it compiles comes out whole, as with no check,
nothing of it is compiled again once the check is over, and each switch's line names it. What it calls beside that is
tried as before; and no graph is captured around a call that replays CUDA graphs of its own. A policy whose acts run
nothing compiled has the speed-ups of one that compiles nothing.
torch.compile's backend is a stand-in that counts what it is given and runs it as it is, so nothing here needs a GPU.

    python -m pytest -q tests/engine/test_compiled_by_policy.py
"""
from __future__ import annotations

import contextlib
import os

import pytest

torch = pytest.importorskip("torch")

from sequence_ai.engine import cuda_graphs  # noqa: E402
from sequence_ai.engine.optimize import _namespace, optimize  # noqa: E402
from tests.engine import _clock  # noqa: E402
from tests.engine.test_optimize import _Replay, _slow  # noqa: E402


def _in_file(path: str, calls):
    """A function whose code is in that file, which calls `calls`."""
    there: dict = {"calls": calls}
    exec(compile("def run():\n    calls()\n", path, "exec"), there)
    return there["run"]


def _of_torchs(*file: str, calls=_slow):
    """A function whose code is in that file of torch's: what the check tells a launch of a CUDA graph by. It takes
    test_optimize's 4 ms."""
    return _in_file(os.path.join(os.path.dirname(torch.__file__), *file), calls)


class _Installed(_Replay):
    """A graph a policy put there itself with cuda_graphs.install(), replayed by torch as cuda_graphs' own code asks."""
    launch = staticmethod(_in_file(cuda_graphs.__file__, _of_torchs("cuda", "graphs.py", calls=lambda: None)))

    def replay(self, args, kwargs):
        self.launch()
        return super().replay(args, kwargs)


class _Backend:
    """What torch.compile hands each graph to: `ops`, how many operations each had. `launch`: called as each runs, as
    mode="reduce-overhead" launches a CUDA graph for it."""

    def __init__(self, launch=lambda: None) -> None:
        self.ops: list[int] = []
        self.launch = launch

    def __call__(self, gm, inputs):
        self.ops.append(sum(node.op.startswith("call_") for node in gm.graph.nodes))

        def run(*args):
            self.launch()
            return gm.forward(*args)
        return run


class _Head(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.GELU())
                                          for _ in range(3))

    def forward(self, x):
        for layer in self.layers:
            x = x + layer(x)
        return x


class _Vision(torch.nn.Module):
    def __init__(self, slow: bool) -> None:
        super().__init__()
        self.lin, self.slow, self.asks = torch.nn.Linear(16, 16), slow, False

    def forward(self, x):
        if self.slow:
            _slow()
        if self.asks:
            with contextlib.suppress(Exception):            # a torch built without CUDA raises, once called
                torch.cuda.is_current_stream_capturing()
        return torch.tanh(self.lin(x))


class _Net(torch.nn.Module):
    """Pictures read twice, a head run four times: what a policy's act does. `slow`: the reading takes 4 ms, as
    test_optimize's modules do, where nothing compiles it."""

    def __init__(self, slow: bool) -> None:
        super().__init__()
        self.vision, self.head = _Vision(slow), _Head()

    def forward(self, x):
        return self.sample_actions(x)

    def sample_actions(self, x):
        return self.denoise(self.vision(x) + self.vision(-x))

    @torch.no_grad()
    def plan(self, x):
        return self.sample_actions(x)

    def denoise(self, seen):
        action = torch.zeros_like(seen)
        for _ in range(4):
            action = action + self.head(action + seen)
        return action


class _Policy:
    def __init__(self, how: str, backend: _Backend) -> None:
        torch.manual_seed(0)
        self.how, net = how, _Net(slow=how in PART or how in PLAIN).eval()
        self.model = net
        net.vision.asks = how == "asks whether a graph is captured"
        if how in ("wrapped", "wrapped, another method called"):
            self.model = torch.compile(net, backend=backend)
        elif how == "beside its own":
            self.compiled = torch.compile(net, backend=backend)
        elif how in ("in place", "in place, another method called"):
            net.compile(backend=backend)
        elif how == "its forward, another method called":
            net.forward = torch.compile(net.forward, backend=backend)
        elif how == "a copy never called":
            self.compiled = torch.compile(net, backend=backend)
        elif how == "kept from the compiler":
            self.run = torch.compiler.disable(self.run)
        elif how == "its model kept from the compiler":
            self.model = torch.compiler.disable(net)
        elif how == "its method":
            net.sample_actions = torch.compile(net.sample_actions, backend=backend)
        elif how == "a method under no_grad":
            net.plan = torch.compile(net.plan, backend=backend)
        elif how == "the policy's method":
            self.run = torch.compile(self.run, backend=backend)
        elif how == "one for each batch size":
            self.sizes = {"1": torch.compile(self.run, backend=backend)}
        elif how == "one by number":
            self.sizes = {1: torch.compile(self.run, backend=backend)}
        elif how == "its head":
            net.head = torch.compile(net.head, backend=backend)
        elif how == "its denoising":
            net.denoise = torch.compile(net.denoise, backend=backend)

    def run(self, x):
        return self.model(x)

    @torch.no_grad()
    def __call__(self, obs):
        if self.how == "beside its own":
            return {"action": self.compiled(obs["x"])}
        if self.how == "one for each batch size":
            return {"action": self.sizes[str(len(obs["x"]))](obs["x"])}
        if self.how == "one by number":
            return {"action": self.sizes[len(obs["x"])](obs["x"])}
        if self.how == "its method" or self.how.endswith("another method called"):
            return {"action": self.model.sample_actions(obs["x"])}
        if self.how == "a method under no_grad":
            return {"action": self.model.plan(obs["x"])}
        return {"action": self.run(obs["x"])}


WHOLE = {"wrapped": "self.model", "beside its own": "self.compiled", "in place": "self.model",
         "its method": "self.model.sample_actions", "a method under no_grad": "self.model.plan",
         "the policy's method": "self.run",
         "one for each batch size": "self.sizes.1"}
PART = {"its head": "self.model.head", "its denoising": "self.model.denoise"}
# Nothing compiled runs in their acts: torch.compile(model) compiles the model's forward alone. Each with what it
# compiled
PLAIN = {"nothing compiled": [], "asks whether a graph is captured": [], "kept from the compiler": [],
         "its model kept from the compiler": [], "a copy never called": ["self.compiled"],
         "wrapped, another method called": ["self.model"], "in place, another method called": ["self.model"],
         "its forward, another method called": ["self.model"]}


def _examples(rows: int = 1) -> list:
    return [{"x": torch.randn(rows, 16, generator=torch.Generator().manual_seed(i))} for i in range(8)]


@pytest.fixture(autouse=True)
def nothing_compiled_yet(monkeypatch):
    _clock.install(monkeypatch)
    torch._dynamo.reset()                 # a module compiled in place compiles torch's own code, which every one shares
    yield
    torch._dynamo.reset()


@pytest.mark.parametrize("how", [*WHOLE, *PART])
def test_what_a_policy_compiles_comes_out_whole_and_is_not_compiled_again(how):
    alone = _Backend()
    policy = _Policy(how, alone)
    want = policy(_examples()[0])["action"]
    torch._dynamo.reset()
    checked = _Backend()
    policy = _Policy(how, checked)
    fast = optimize(policy, _examples(), capture=_Replay, say=lambda line: None)
    assert checked.ops == alone.ops, "the check broke up what it compiles"
    assert torch.equal(fast(_examples()[0])["action"], want)
    assert checked.ops == alone.ops, "it was compiled again once the check was over"


def test_what_it_compiles_where_the_check_does_not_find_it_comes_out_whole_all_the_same():
    """Kept by a number in a dict, which no path names: its modules are hooked, so it is compiled once more as the hooks
    go, but never in pieces, and no graph is captured in it."""
    alone, checked = _Backend(), _Backend()
    want = _Policy("one by number", alone)(_examples()[0])["action"]
    torch._dynamo.reset()
    policy = _Policy("one by number", checked)
    report = optimize(policy, _examples(), capture=_Replay, min_speedup=0.0, say=lambda line: None).report
    assert set(checked.ops) == set(alone.ops) and len(checked.ops) <= 2, checked.ops
    assert report["on"] == [] and torch.equal(policy(_examples()[0])["action"], want)


def test_a_module_kept_from_the_compiler_within_it_is_given_no_graph():
    policy = _Policy("one by number", _Backend())
    policy.model.vision.slow = True
    policy.model.vision = torch.compiler.disable(policy.model.vision)
    report = optimize(policy, _examples(), capture=_Replay, min_speedup=0.0, say=lambda line: None).report
    assert report["on"] == [] and not report["captured"], report["switches"]


@pytest.mark.parametrize("how", WHOLE)
def test_with_nothing_beside_it_to_try_each_line_names_what_it_compiled(how):
    said = []
    report = optimize(_Policy(how, _Backend()), _examples(), capture=_Replay, say=said.append).report
    assert report["on"] == [] and not report["captured"]
    assert len(said) == 2 and all(f"off - the policy compiles {WHOLE[how]} itself, which stays as it is" in line
                                  for line in said), said


@pytest.mark.parametrize("how", PART)
def test_what_it_calls_beside_it_is_tried_as_before(how):
    policy = _Policy(how, _Backend())
    fast = optimize(policy, _examples(), capture=_Replay, min_speedup=0.0, say=lambda line: None)
    assert "self.model.vision" in fast.report["switches"]["cuda_graphs"]["modules"]
    graphed = cuda_graphs.modules_of(_namespace(policy))["self.model"].vision.forward
    assert isinstance(graphed, cuda_graphs.Graphed) and graphed.graphs


@pytest.mark.parametrize("how", PLAIN)
def test_a_policy_whose_acts_run_nothing_compiled_has_the_graphs_of_one_that_compiles_nothing(how):
    backend = _Backend()
    policy = _Policy(how, backend)
    assert list(cuda_graphs.compiled_in(_namespace(policy))) == PLAIN[how]
    report = optimize(policy, _examples(), capture=_Replay, say=lambda line: None).report
    graphs, whole = report["switches"]["cuda_graphs"], report["switches"]["whole_graph"]
    assert report["on"] == ["cuda_graphs"] and graphs["modules"][0].endswith(".vision"), graphs
    assert "sample_actions: no faster with it" in whole["why"] and not backend.ops, whole          # tried, on top of it


@pytest.mark.parametrize("how, file", [("its head", ("_inductor", "cudagraph_trees.py")),
                                       ("its denoising", ("_inductor", "cudagraph_trees.py")),
                                       ("its head", ("cuda", "graphs.py"))])
def test_no_graph_is_captured_around_what_replays_cuda_graphs_of_its_own(how, file):
    """On an L4 one captured around such a call ended the process, or raised in torch.compile's own bookkeeping."""
    policy = _Policy(how, _Backend(_of_torchs(*file)))
    said = []
    report = optimize(policy, _examples(), capture=_Replay, min_speedup=0.0, say=said.append).report
    assert report["switches"]["cuda_graphs"]["modules"] == ["self.model.vision"]
    assert report["switches"]["whole_graph"]["why"] == (
        "self.model replays CUDA graphs of its own, and one cannot be captured around another"), said


def test_nor_while_a_switch_that_changes_the_outputs_is_timed():
    """Such a switch is timed under the graphs cuda_graphs would capture, of the same modules."""
    policy, captured = _Policy("nothing compiled", _Backend()), []
    head = policy.model.head
    head.forward = launches = torch.compile(head.forward, backend=_Backend(_of_torchs("cuda", "graphs.py")))

    class Seen(_Replay):
        def __init__(self, inner, *args) -> None:
            captured.append(inner)
            super().__init__(inner, *args)

    report = optimize(policy, _examples(), capture=Seen, min_speedup=0.0, precision="fp16", tolerance=10.0,
                      say=lambda line: None).report
    assert report["switches"]["precision"].get("timed_with") == "cuda_graphs", report["switches"]["precision"]
    assert captured and launches not in captured


def test_one_is_captured_around_what_the_policy_graphed_itself_with_install():
    """Whose module runs as it is written in another's capture."""
    policy = _Policy("nothing compiled", _Backend())
    cuda_graphs.install(policy.model, ["head"], say=lambda line: None, capture=_Installed)
    report = optimize(policy, _examples(), capture=_Replay, cuda_graphs=False, say=lambda line: None).report
    assert report["switches"]["whole_graph"].get("call") == "self.model", report["switches"]["whole_graph"]


def test_what_a_graph_is_captured_of_is_compiled_once():
    backend = _Backend()
    head, x = torch.compile(_Head(), backend=backend), torch.zeros(1, 16)
    with torch.no_grad():
        head(x)
        with cuda_graphs._live_weights():                        # as a graph's capture runs what it is given
            head(x)
    assert len(backend.ops) == 1


def _torchscript(name: str):
    """torch.jit's trace or script, which torch 2.16 has in no public place."""
    return getattr(torch.jit, name, None) or getattr(getattr(torch.jit, f"_{name}"), name)


def test_a_traced_module_is_graphed_as_any_other(monkeypatch):
    candidates = cuda_graphs.Census.candidates                                # however quick: a trace waits for nothing
    monkeypatch.setattr(cuda_graphs.Census, "candidates", lambda self, most=4: candidates(self, min_ms=0.0, most=most))
    policy = _Policy("nothing compiled", _Backend())
    policy.model.head = _torchscript("trace")(policy.model.head, torch.zeros(1, 16))
    report = optimize(policy, _examples(), capture=_Replay, min_speedup=0.0, say=lambda line: None).report
    assert "self.model.head" in report["switches"]["cuda_graphs"]["modules"]


def test_a_scripted_module_which_takes_no_hook_is_not_said_to_have_raised():
    policy = _Policy("as it is", _Backend())
    policy.model = _torchscript("script")(_Head())
    said = []
    report = optimize(policy, _examples(), capture=_Replay, say=said.append).report
    assert report.get("tried") is not False and "traceback" not in report
    assert all("off - the policy compiles self.model itself" in line for line in said), said


def test_nor_one_in_a_model_wrapped_and_called_by_another_method():
    policy = _Policy("wrapped, another method called", _Backend())
    policy.model._orig_mod.head = _torchscript("script")(_Head())
    report = optimize(policy, _examples(), capture=_Replay, say=lambda line: None).report
    assert report["on"] == ["cuda_graphs"] and "traceback" not in report, report["switches"]
