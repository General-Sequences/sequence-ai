# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A kept graph held to eager mode once more, on the first call given something else than the one it was captured on
(cuda_graphs.Graphed._prove): on the input it was captured on, a graph that never reads its input again answers as eager
mode does, and then every other input as that one.

Each call is answered as eager mode answers it, bit for bit, whichever of its calls finds such a graph; one that reads
its input pays one eager run for each tensor of it that is first seen to differ, all those of a call in one run, and is
then neither compared nor run in eager mode again. The graphs' stand-in replays the kernels captured (_kernels).

    python -m pytest -q tests/engine/test_graph_proven.py
"""
from __future__ import annotations

import gc
import importlib
import threading
import weakref

import pytest

torch = pytest.importorskip("torch")

from sequence_ai.engine import cuda_graphs  # noqa: E402
from tests.engine import _clock, _kernels  # noqa: E402

STALE = ("cuda graphs: {} runs in eager mode for one of its shapes: its graph's output differed from eager mode's on "
         "another input than the one it was captured on")


@pytest.fixture
def capture(monkeypatch):
    return _kernels.install(monkeypatch)


class _Counted(torch.nn.Module):
    """A module that counts the times its Python runs: twice a capture, once an eager run, never a replay."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.lin, self.key, self.runs = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4), 0


class _Policy(_Counted):
    def forward(self, seen):
        self.runs += 1
        return torch.tanh(self.lin(seen)) + seen


class _KeepsItsKeys(_Counted):
    """A model that works out the keys of what it sees once an act and keeps them on itself: begun anew for each act."""

    def __init__(self) -> None:
        super().__init__()
        self.kv = None

    def forward(self, seen):
        self.runs += 1
        if self.kv is None:
            self.kv = self.key(seen)
        return torch.tanh(self.lin(self.kv))

    def step(self, x, seen):
        """One step of its denoising: another `x` each, the same `seen` all act."""
        self.runs += 1
        if self.kv is None:
            self.kv = self.key(seen)
        return torch.tanh(self.lin(x) + self.kv)


def _seen(value: float, rows: int = 1):
    return torch.full((rows, 4), value)


def _graphed(model, method, capture, whole):
    said: list = []
    path = method if whole or method != "forward" else ""
    return cuda_graphs.install(model, [path], say=said.append, capture=capture, whole=whole)[path], said


@pytest.mark.parametrize("whole", [False, True])
def test_a_graph_that_never_reads_its_input_again_is_found_out_by_the_first_other_one(capture, whole):
    """Kept while every observation is the sample's, as a sample of zeros leaves it: the first camera frame a robot
    sends is answered by the model itself, that graph let go of and said so, and every later one is its own answer."""
    model, plain = _KeepsItsKeys(), _KeepsItsKeys()
    graphed, said = _graphed(model, "forward", capture, whole)
    with torch.inference_mode():
        for n, value in enumerate((0.0, 0.0, 0.0, 5.0, -2.0, 5.0)):
            model.kv = plain.kv = None                                          # another act
            assert cuda_graphs.same(model.forward(_seen(value)) if whole else model(_seen(value)), plain(_seen(value)))
            assert len(graphed.graphs) == (n < 3) and graphed.report()["unseen"] == ([1] if n < 3 else [])
            assert all(_kernels.left_behind(graph, model) for graph in graphed.graphs.values())
    assert said[1:] == [STALE.format(graphed.path)]


def test_a_steps_condition_is_looked_at_until_it_differs_though_the_action_did_at_the_second_step(capture):
    """A denoiser's second step brings another action and the same condition: the graph that reads the condition's keys
    from the model answers it right, and is kept; the next act's condition finds it out at that act's first step."""
    model, plain = _KeepsItsKeys(), _KeepsItsKeys()
    graphed, said = _graphed(model, "step", capture, False)
    with torch.no_grad():
        for act, value in enumerate((0.0, 0.0, 3.0, -1.0)):
            model.kv = plain.kv = None
            x = y = _seen(1.0)
            for _ in range(4):
                x, y = model.step(x, _seen(value)), plain.step(y, _seen(value))
                assert cuda_graphs.same(x, y), act
            assert graphed.report()["unseen"] == ([1] if act < 2 else [])       # the condition alone still to differ
    assert said[1:] == [STALE.format("step")]


class _KeepsItsStates(_Counted):
    """A model that reads its camera's frame each act and the robot's state as it worked it out once an episode."""

    def __init__(self) -> None:
        super().__init__()
        self.kept = None

    def forward(self, frame, state):
        self.runs += 1
        if self.kept is None:
            self.kept = self.key(state)
        return torch.tanh(self.lin(frame) + self.kept)


@pytest.mark.parametrize("whole", [False, True])
def test_an_input_that_is_still_as_others_change_is_checked_when_it_moves(capture, whole):
    """A robot whose arm is still for its first acts: the frames that change prove the graph for the frame alone, and
    the first state that moves finds out that it does not read the state, at that act."""
    model, plain = _KeepsItsStates(), _KeepsItsStates()
    graphed, said = _graphed(model, "forward", capture, whole)
    acts = [(float(n), 0.0) for n in range(6)] + [(6.0, 1.0), (7.0, 1.0), (7.0, 2.0)]
    with torch.inference_mode():
        for frame, state in acts:
            model.kept = plain.kept = None
            got = (model.forward if whole else model)(_seen(frame), _seen(state))
            assert cuda_graphs.same(got, plain(_seen(frame), _seen(state))), (frame, state)
            still = state == 0.0
            assert len(graphed.graphs) == still
            assert graphed.report()["unseen"] == ([1 if frame else 2] if still else [])
    assert said[1:] == [STALE.format(graphed.path)]


@pytest.mark.parametrize("whole", [False, True])
def test_two_inputs_that_first_change_in_two_acts_cost_two_eager_runs_and_in_one_act_one(capture, whole):
    class Reads(_Counted):
        def forward(self, frame, state):
            self.runs += 1
            return torch.tanh(self.lin(frame) + self.key(state))

    captured = 1 + (4 if whole else 2)
    for acts, more in (([(0, 0), (1, 0), (2, 0), (2, 1), (3, 2), (0, 0)], 2), ([(0, 0), (1, 1), (2, 0), (0, 2)], 1)):
        model = Reads()
        graphed, _ = _graphed(model, "forward", capture, whole)
        with torch.no_grad():
            for frame, state in acts:
                frame, state = _seen(float(frame)), _seen(float(state))
                got = (model.forward if whole else model)(frame, state)
                assert cuda_graphs.same(got, torch.tanh(model.lin(frame) + model.key(state)))
        assert model.runs == captured + more and graphed.report()["unseen"] == [0]


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("encode", [lambda x: x.clamp(-1.0, 1.0), torch.nan_to_num, lambda x: (x > 0).float(),
                                    lambda x: torch.nn.functional.pad(x, (0, 4 - x.shape[1])) if x.shape[1] < 4 else x],
                         ids=["clamped", "nan to num", "as a mask", "padded"])
def test_it_finds_out_alone_a_graph_captured_on_what_the_calls_last_run_left(capture, monkeypatch, encode, whole):
    """The writes back of test_graph_given.py, with every run of a capture handed the one batch: this check on its own
    keeps a robot from the answer to an earlier observation, or an act that raises each time."""
    monkeypatch.setattr(cuda_graphs, "_own", lambda value: value)
    monkeypatch.setattr(cuda_graphs, "_leave", lambda value, static, left: None)

    class Writes(_Counted):
        def forward(self, batch):
            batch["seen"] = encode(batch["seen"])
            return self.lin(batch["seen"])

    model = Writes()
    graphed, _ = _graphed(model, "forward", capture, whole)
    width = 3 if encode(torch.zeros(1, 3)).shape[1] == 4 else 4
    with torch.inference_mode():
        for value in (1.0, 1.0, -0.75, 0.5):
            batch, own = ({"seen": torch.full((1, width), value)} for _ in range(2))
            got = model.forward(batch) if whole else model(batch)
            assert cuda_graphs.same((got, batch), (Writes.forward(model, own), own)), value
    assert not graphed.graphs


@pytest.mark.parametrize("whole", [False, True])
def test_one_other_input_proves_a_graph_then_neither_compared_nor_run_in_eager_mode(capture, monkeypatch, whole):
    model, looked = _Policy(), []
    same, read = cuda_graphs.same, cuda_graphs._bytes
    graphed, said = _graphed(model, "forward", capture, whole)
    monkeypatch.setattr(cuda_graphs, "_bytes", lambda value: looked.append(1) or read(value))
    captured = 1 + (4 if whole else 2)                                           # its eager run, then its captures'
    with torch.inference_mode():
        for value, runs, unseen in ((0.0, captured, 1), (0.0, captured, 1), (0.0, captured, 1),    # the sample's again
                                    (2.0, captured + 1, 0), (0.0, captured + 1, 0), (3.0, captured + 1, 0)):
            looked.clear()
            got = model.forward(_seen(value)) if whole else model(_seen(value))
            asked = len(looked)
            assert same(got, _Policy.forward(model, _seen(value)))
            model.runs -= 1                                                      # the line above's own
            assert (model.runs, graphed.report()["unseen"]) == (runs, [unseen])
    assert asked == 0 and len(said) == 1 and graphed.report()["eager"] == []


class _Masked(_Counted):
    """A denoiser's step: another action each, the same mask all act."""

    def forward(self, x, mask):
        self.runs += 1
        return torch.tanh(self.lin(x)) * mask


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
def test_a_mask_that_every_step_of_an_act_is_given_is_compared_once_an_act(capture, monkeypatch, mode):
    """An act that never brings another mask waits for the GPU once for it, not at each step; the first act that does is
    answered with it."""
    model, looked, read = _Masked(), [], cuda_graphs._bytes
    graphed, _ = _graphed(model, "forward", capture, False)
    with mode():
        for act in range(5):
            x, mask = _seen(1.0 + act), torch.full((1, 4), act < 4)
            monkeypatch.setattr(cuda_graphs, "_bytes", lambda value: looked.append(1) or read(value))
            looked.clear()
            for _ in range(4):
                x = model(x, mask)
            asked = len(looked)
            monkeypatch.setattr(cuda_graphs, "_bytes", read)
            assert (asked == 2) if 0 < act < 4 else asked >= 2, act              # that mask and the graph's, once
            assert cuda_graphs.same(model(x, mask), _Masked.forward(model, x, mask))
    assert graphed.report() | {"captures_s": 0} == {"shapes": 1, "unseen": [0], "eager": [], "captures_s": 0,
                                                    "unkeyed": 0}


class _KeepsItsMask(_Counted):
    """A model that works out what it adds once an act, from a tensor its policy may write in place meanwhile."""

    def __init__(self) -> None:
        super().__init__()
        self.kept = None

    def forward(self, x, bias):
        self.runs += 1
        self.kept = self.key(bias.float()) if self.kept is None else self.kept
        return self.lin(x) + self.kept


@pytest.mark.parametrize("mode, dtype", [(torch.no_grad, torch.float32), (torch.no_grad, torch.uint8),
                                         (torch.no_grad, torch.int64), (torch.inference_mode, torch.float32),
                                         (torch.inference_mode, torch.uint8)])
def test_a_tensor_written_in_place_since_it_was_looked_at_is_looked_at_again(capture, mode, dtype):
    """A buffer a policy keeps for its camera's frames, or an action its loop adds to."""
    model, plain = _KeepsItsMask(), _KeepsItsMask()
    graphed, said = _graphed(model, "forward", capture, False)
    with mode():
        x, bias = _seen(1.0), _seen(0.0).to(dtype)
        for act in range(4):
            model.kept = plain.kept = None
            if act == 3:
                bias.add_(2)
            assert cuda_graphs.same(model(x, bias), plain(x, bias)), act
    assert said[1:] == [STALE.format("")]


@pytest.mark.parametrize("whole", [False, True])
def test_what_a_graph_was_proven_on_is_not_kept_in_memory_for_a_tensor_still_to_differ(capture, whole):
    model = _Masked()
    graphed, _ = _graphed(model, "forward", capture, whole)
    with torch.inference_mode():
        for value in (0.0, 1.0, 2.0):
            model.forward(_seen(value), torch.ones(1, 4)) if whole else model(_seen(value), torch.ones(1, 4))
    ((captured, unseen, _),) = [graph.unseen for graph in graphed.graphs.values()]
    assert unseen == {1} and [t.numel() for t in cuda_graphs._leaves(captured)] == [0, 4]


def _tight(model, graphed):
    """`model`'s runs raise as a GPU out of memory does for as long as the memory of a graph kept is held."""
    held = [weakref.ref(t) for graph in graphed.graphs.values() for t in (*cuda_graphs._leaves(graph.args), graph.out)]
    run = type(model).forward

    def forward(*args):
        gc.collect()
        if any(t() is not None for t in held):
            torch.rand(1)                                     # part of the run, its draws with it
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return run(model, *args)
    graphed.inner = forward
    return held


@pytest.mark.parametrize("whole", [False, True])
def test_a_check_that_finds_no_memory_gives_the_graphs_theirs_back_and_the_act_is_answered(capture, whole):
    """The eager run that a kept graph is held to needs the memory it did before anything was captured, which its graphs
    hold: they are let go of, and the robots of that act are answered in eager mode, as those after it are."""
    class Draws(_Counted):
        def forward(self, seen):
            self.runs += 1
            return torch.rand(1, 4) + self.lin(seen) if whole else self.lin(seen)

    model, plain = Draws(), Draws()
    graphed, said = _graphed(model, "forward", capture, whole)
    call = model.forward if whole else model
    with torch.no_grad():
        for rows in (1, 2):
            call(_seen(0.0, rows=rows))
        held = _tight(model, graphed)
        for value in (3.0, -2.0):
            torch.manual_seed(5)
            got = call(_seen(value))
            torch.manual_seed(5)
            assert cuda_graphs.same(got, plain(_seen(value)))
    assert not graphed.graphs and not any(t() is not None for t in held)
    assert [kind for kind, _ in graphed.report()["eager"]] == ["memory"] and len(said) == 4
    assert said[2] == said[3] and said[2].endswith(
        "the GPU has no memory for the eager run its graph is checked against (OutOfMemoryError: CUDA out of memory. "
        "Tried to allocate 2.00 GiB)")


@pytest.mark.parametrize("whole", [False, True])
def test_batch_sizes_that_come_and_go_are_each_proven_once(capture, whole):
    model = _Policy()
    graphed, _ = _graphed(model, "forward", capture, whole)
    with torch.no_grad():
        for n, rows in enumerate((1, 2, 1, 2, 4, 1, 2, 4, 4, 1)):
            seen = _seen(float(n), rows)
            assert cuda_graphs.same(model.forward(seen) if whole else model(seen), _Policy.forward(model, seen))
    assert graphed.report()["unseen"] == [0, 0, 0] and graphed.report()["eager"] == []
    assert model.runs == 10 + 3 * (1 + (4 if whole else 2)) + 3          # each size: its capture, and once more


def test_a_whole_calls_noise_goes_on_as_eager_modes_through_that_check(capture):
    """A run of acts that draw their noise one after another, never seeded again: each is eager mode's, the one that
    proves the graph and those after it too, and so is what is drawn next."""
    class Draws(_Counted):
        def act(self, seen):
            x = torch.randn(1, 4)
            return x + torch.tanh(self.lin(x + seen))

    model = Draws()
    acts = [_seen(value) for value in (0.0, 0.0, 1.0, 2.0, 2.0)]
    torch.manual_seed(3)
    want = [Draws.act(model, seen) for seen in acts] + [torch.rand(2)]
    graphed, _ = _graphed(model, "act", capture, True)
    torch.manual_seed(3)
    got = [model.act(seen) for seen in acts] + [torch.rand(2)]
    assert cuda_graphs.same(got, want) and graphed.report()["unseen"] == [0]


def test_a_graph_found_out_is_let_go_of_whole_and_other_shapes_are_captured_as_ever(capture):
    """No reference to it is left - a whole call's, registered with the GPU's generator while it lives - and the call's
    other shapes keep theirs."""
    model = _KeepsItsKeys()
    graphed, _ = _graphed(model, "forward", capture, True)
    model.forward(_seen(0.0))
    (graph,) = graphed.graphs.values()
    gone = weakref.ref(graph)
    del graph
    model.kv = None
    model.forward(_seen(1.0))
    gc.collect()
    assert gone() is None and not graphed.graphs
    model.kv = None
    model.forward(_seen(0.0, rows=2))
    assert len(graphed.graphs) == 1 and graphed in cuda_graphs._BOUND


def test_that_check_runs_the_policys_python_once_as_that_act_would(capture):
    """A policy that counts its acts: the act that proves its graph counts one, as each does in eager mode."""
    class Counts(_Counted):
        def act(self, seen):
            self.runs += 1
            return self.lin(seen)

    model = Counts()
    _graphed(model, "act", capture, True)
    model.act(_seen(0.0))
    before = model.runs
    model.act(_seen(1.0))
    assert model.runs == before + 1


def test_a_graphed_module_within_the_call_runs_its_own_forward_in_that_check(capture):
    """What a whole call's graph is held to is eager mode's answer, not that of a module's graph inside it, which that
    run neither replays nor judges."""
    class Holds(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = _KeepsItsKeys()

        def act(self, seen):
            self.head.kv = None
            return self.head(seen)

    model, plain = Holds(), Holds()
    inner, _ = _graphed(model, "head", capture, False)
    model.act(_seen(0.0))                                        # the module's own graph, one that never reads again
    outer, _ = _graphed(model, "act", capture, True)
    for value in (0.0, 0.0, 4.0, 5.0):
        assert cuda_graphs.same(model.act(_seen(value)), Holds.act(plain, _seen(value))), value
    assert outer.report()["unseen"] == [0] and inner.report()["unseen"] == [1]


def test_robots_at_once_are_each_answered_their_own(capture):
    model, right = _Policy(), []
    graphed, _ = _graphed(model, "forward", capture, True)

    def robot(k: int) -> None:
        for n in range(8):
            seen = _seen(float(10 * k + n), rows=1 + n % 2)
            right.append(cuda_graphs.same(model.forward(seen), _Policy.forward(model, seen)))

    robots = [threading.Thread(target=robot, args=(k,)) for k in range(4)]
    for each in robots:
        each.start()
    for each in robots:
        each.join()
    assert right == [True] * 32 and graphed.report()["unseen"] == [0, 0]


def test_a_call_given_no_tensor_is_never_captured():
    """What it acts on is on the model itself, where a replay would go on reading what was there as it was captured."""
    refuses, meta = cuda_graphs._Graph.refuses, torch.ones(2, device="meta")          # "meta" in a GPU's place
    assert refuses((), {}) == refuses((4, "left"), {"steps": None}) == refuses((torch.empty(0),), {}) == "blind"
    assert refuses((meta,), {"steps": 4}) is None


def test_no_act_that_optimize_times_with_its_graphs_on_runs_the_model_itself(capture, monkeypatch):
    """Each graph meets its sample's other observations as its outputs are checked, before any act is timed."""
    module = importlib.import_module("sequence_ai.engine.optimize")
    clock = _clock.install(monkeypatch)

    class Slow(_Policy):
        def act(self, seen):
            clock.wait(0.004)
            return self(self(seen))

    model, ran = Slow().eval(), []

    def policy(observation):
        with torch.no_grad():
            return {"actions": model.act(torch.full((1, 4), observation["x"]))}

    def turns(self, arms, held=None, turns=module._Trial.turns):
        """Its own, how often the model's Python ran in each act timed with the switch on kept in `ran`."""
        def on():
            arms[1]()
            began.append(model.runs)

        def off():
            if began:
                ran.append(model.runs - began.pop())
            arms[0]()
        began: list = []
        return turns(self, [off, on], held)

    monkeypatch.setattr(module._Trial, "turns", turns)
    fast = module.optimize(policy, [{"x": float(i)} for i in range(3)], capture=capture, cuda_graphs=False,
                           say=lambda line: None)
    assert fast.on == ["whole_graph"], fast.report
    assert ran and set(ran) == {0}
