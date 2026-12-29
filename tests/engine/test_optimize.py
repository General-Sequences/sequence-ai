# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A policy made faster, each switch checked on its own observations before it is turned on (optimize.py). Each test pins
one guarantee, with the CUDA graph replaced by a stand-in (`capture`), so they run with no GPU:
  both switches turn on where the outputs stay the same, bit for bit, and the act is at least 10% faster - the modules
  the model calls again and again (cuda_graphs), and the run's whole call, its noise drawn in it (whole_graph);
  a switch whose outputs differ on an observation it was not captured on, or that is no faster, is taken out again, the
  report saying why, and the model is as it was;
  a switch no act of which is that much faster is timed three turns, not twelve; a sample of unlike acts first has each
  of its acts timed with the switch and without;
  a call within one whose graph was no faster is not tried as a whole graph, nor one that takes less of the act than a
  graph has to save; one beside it is, one within a call whose graphs answered some of its shapes alone, and one that
  takes little of a short act of the sample alone; four are tried at the most, those passed over none of them;
  a whole call whose replay does not draw the random numbers eager mode drew is never kept;
  a switch that changes the outputs is timed with cuda_graphs on in both turns where cuda_graphs is tried - as it will
  run - and eager mode's time is still its own; where those graphs do not stay on, the act is timed again as it runs;
  a policy whose eager outputs change from run to run, one with no torch module, one with no observation to check on,
  and a machine with no GPU turn nothing on, each saying why;
  a model that runs otherwise while anything hooks its modules is held to its outputs with nothing of the check's on,
  and tried; one whose noise no random state of the check's reaches still turns nothing on, saying so;
  a batch function is checked at each of its sizes;
  the random states after optimize() are what they would have been without it;
  the modules are found in a function's closure and globals, a bound method's object and a partial's arguments.
Every act is timed on the stand-ins' own time (tests/engine/_clock.py): what a switch saves is what its stand-in saves,
however busy the machine, so a switch that saves nothing is never kept by a slow moment of eager mode.

    python -m pytest -q tests/engine/test_optimize.py
"""
from __future__ import annotations

import contextlib
import functools
import json
import secrets
import sys
import threading
import time

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from sequence_ai.engine import cuda_graphs  # noqa: E402
from sequence_ai.engine.optimize import Optimized, _namespace, apply, differences, optimize  # noqa: E402
from tests.engine import _clock  # noqa: E402

# While set, the stand-in modules skip their wait: what a replayed graph saves, the time of launching its kernels.
FAST = threading.local()
SLEEP_S = 0.004


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """The acts each test times, on the stand-ins' own time (_clock): the same work is the same time on every run."""
    return _clock.install(monkeypatch)


def _slow() -> None:
    # a kernel's launch: SLEEP_S of the clock's time, unless a graph replays it
    if not getattr(FAST, "on", False):
        _clock.CLOCK.wait(SLEEP_S)


class _Replay:
    """A graph that replays its call by running it again, without the time its kernels take to launch (FAST)."""

    def __init__(self, inner, args, kwargs, pool) -> None:
        self.inner = inner

    def replay(self, args, kwargs):
        FAST.on = True
        try:
            return self.inner(*args, **kwargs)
        finally:
            FAST.on = False


class _Slowly(_Replay):
    """A graph that saves nothing: its replay takes as long as eager mode."""

    def replay(self, args, kwargs):
        return self.inner(*args, **kwargs)


class _Captured(_Replay):
    """A graph that returns what it computed on the inputs it was captured on, whatever it is given: right on those
    inputs, wrong on every other - and drawing no random number when replayed."""

    def __init__(self, inner, args, kwargs, pool) -> None:
        super().__init__(inner, args, kwargs, pool)
        FAST.on = True
        try:
            self.out = inner(*args, **kwargs)
        finally:
            FAST.on = False

    def replay(self, args, kwargs):
        return self.out.clone()


class _Denoiser(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin, self.launches = torch.nn.Linear(8, 8), 1

    def forward(self, x):
        for _ in range(self.launches):
            _slow()
        return x + 0.1 * torch.tanh(self.lin(x))


class _Encoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(4, 8)

    def forward(self, state):
        _slow()
        return self.lin(state)


class _Flow(torch.nn.Module):
    """A flow policy's model: its run is a method, not its forward - the noise drawn in it, the state encoded once,
    the denoiser called 4 times."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.encoder, self.dit = _Encoder(), _Denoiser()

    def sample(self, state):
        x = torch.randn(state.shape[0], 8)
        c = self.encoder(state)
        for _ in range(4):
            x = self.dit(x + c)
        return x


def _policy_of(model):
    def policy(observation):
        with torch.no_grad():
            return {"actions": model.sample(torch.as_tensor(observation["state"])[None])[0]}
    return policy


def _examples(n=4):
    return [{"state": np.full(4, i / 10, dtype=np.float32)} for i in range(n)]


def _eager(policy, examples, seeds):
    out = []
    for obs, seed in zip(examples, seeds):
        torch.manual_seed(seed)
        out.append(policy(dict(obs))["actions"].clone())
    return out


def test_both_switches_turn_on_where_the_outputs_stay_the_same_and_the_act_is_faster():
    model = _Flow().eval()
    policy, examples = _policy_of(model), _examples()
    want = _eager(policy, examples, [7, 8, 9, 10])
    said = []
    fast = optimize(policy, examples, capture=_Replay, say=said.append)
    assert isinstance(fast, Optimized) and fast.on == ["cuda_graphs", "whole_graph"]
    report = fast.report["switches"]
    assert report["cuda_graphs"]["modules"] == ["model.dit"] and report["whole_graph"]["call"] == "model.sample"
    assert report["cuda_graphs"]["speedup"] >= 1.1 and report["whole_graph"]["speedup"] >= 1.1
    assert fast.report["note"].startswith("checked on 4 observations")
    assert isinstance(vars(model.dit)["forward"], cuda_graphs.Graphed)           # in place: the policy runs it too
    assert isinstance(vars(model)["sample"], cuda_graphs.Graphed)
    assert [line.split(" - ")[0] for line in said] == ["optimize: cuda_graphs on", "optimize: whole_graph on"]
    assert all(torch.equal(a, b) for a, b in zip(_eager(fast, examples, [7, 8, 9, 10]), want))


class _Backbone(torch.nn.Module):
    def __init__(self, launches: int) -> None:
        super().__init__()
        self.lin, self.launches = torch.nn.Linear(4, 8), launches

    def forward(self, state):
        for _ in range(self.launches):
            _slow()
        return self.lin(state)


class _ActionHead(torch.nn.Module):
    """An action head that denoises in 8 steps, and launches 2 kernels beside its denoiser."""

    def __init__(self) -> None:
        super().__init__()
        self.dit = _Denoiser()

    def get_action(self, features):
        _slow()
        _slow()
        x = torch.randn(features.shape[0], 8)
        for _ in range(8):
            x = self.dit(x + features)
        return x


@pytest.mark.parametrize("launches, kept", [(5, "model.backbone"), (1, "model.head.get_action")])
def test_of_two_calls_beside_each_other_the_one_whose_graph_saves_the_most_is_kept(launches, kept):
    """A model that sees, then acts: its action head, the slower call in eager mode, is tried first, and what of it is
    left to save beside its denoiser's own graph is less than the backbone's, or more."""
    model = torch.nn.Module()
    torch.manual_seed(0)
    model.backbone, model.head = _Backbone(launches), _ActionHead()
    model.eval()

    def policy(observation):
        with torch.no_grad():
            return {"actions": model.head.get_action(model.backbone(torch.as_tensor(observation["state"])[None]))[0]}

    examples, said = _examples(), []
    want = _eager(policy, examples, [7, 8, 9, 10])
    fast = optimize(policy, examples, capture=_Replay, say=said.append)
    whole = fast.report["switches"]["whole_graph"]
    assert fast.on == ["cuda_graphs", "whole_graph"] and whole["call"] == kept
    assert whole["act_ms"]["after"] == fast.report["act_ms"]["optimized"]
    assert whole["act_ms"]["after"] == pytest.approx(4.0 * min(launches, 2), abs=0.1)
    assert [line.split(", one graph")[0] for line in said[1:]] == [
        "optimize: whole_graph on - model.head.get_action", "optimize: whole_graph on - model.backbone",
        f"optimize: whole_graph keeps {kept}, the fastest of the 2 it was on for"]
    graphed = [name for name, module, method in (("model.backbone", model.backbone, "forward"),
                                                 ("model.head.get_action", model.head, "get_action"))
               if isinstance(vars(module).get(method), cuda_graphs.Graphed)]
    assert graphed == [kept]
    assert all(torch.equal(a, b) for a, b in zip(_eager(fast, examples, [7, 8, 9, 10]), want))


@pytest.mark.parametrize("acts", [2, 3, 4, 5, 8])
def test_what_a_check_keeps_is_on_as_it_ends_however_many_acts_its_sample_has(acts):
    """A policy that keeps its episodes is timed in rounds of its sample's acts, with a switch and without by turns: a
    round may end on the turn without it, from where the next switch is tried and a server goes on. Each graph kept is
    on, whichever of the two calls kept one, and an act takes what the report says."""
    model = torch.nn.Module()
    torch.manual_seed(0)
    model.backbone, model.head = _Backbone(5), _ActionHead()
    model.eval()

    def policy(observation):
        with torch.no_grad():
            return {"actions": model.head.get_action(model.backbone(torch.as_tensor(observation["state"])[None]))[0]}

    policy.around_pass = contextlib.nullcontext
    fast = optimize(policy, _examples(acts), capture=_Replay, say=lambda line: None)
    kept = {f"{name}.{method}": graphed.on for name, module in model.named_modules()
            for method, graphed in vars(module).items() if isinstance(graphed, cuda_graphs.Graphed)}
    assert kept == {"head.dit.forward": True, "backbone.forward": True}
    began = _clock.CLOCK.ns
    fast(_examples(1)[0])
    assert (_clock.CLOCK.ns - began) / 1e6 == pytest.approx(fast.report["act_ms"]["optimized"], abs=0.1)


def test_a_graph_right_only_for_the_inputs_it_was_captured_on_is_taken_out_and_the_model_is_as_it_was():
    model = _Flow().eval()
    policy = _policy_of(model)
    fast = optimize(policy, _examples(), capture=_Captured, say=lambda line: None)
    assert fast.on == []
    for name in ("cuda_graphs", "whole_graph"):
        assert not fast.report["switches"][name]["on"]
    # its first call in run 1 captured, its next one in that run its first on another input than that
    assert fast.report["switches"]["cuda_graphs"]["why"] == (
        "model.dit: its graph's output differed from eager mode's on another input than the one it was captured on")
    assert "forward" not in vars(model.dit) and "sample" not in vars(model)


def test_a_switch_that_is_no_faster_is_taken_out():
    # a replay that takes as long as eager mode: on the stand-ins' clock exactly as long, so it is "no faster", never a
    # few percent either way as the wall clock would have it
    model = _Flow().eval()
    fast = optimize(_policy_of(model), _examples(2), capture=_Slowly, say=lambda line: None, whole_graph=False)
    why = fast.report["switches"]["cuda_graphs"]["why"]
    assert not fast.report["switches"]["cuda_graphs"]["on"] and why.startswith("no faster with it (act "), why
    assert "forward" not in vars(model.dit)


def test_a_switch_no_act_of_which_is_that_much_faster_is_timed_three_turns_and_not_twelve():
    """Of its 8 acts counted, 2 its calls are found on, 8 in eager mode, 4 looked at and 8 checked, a switch that saves
    nothing has 6 more timed, and one that is kept its 24."""
    acts = {}
    for capture in (_Slowly, _Replay):
        fast = optimize(_policy_of(_Flow().eval()), _examples(2), capture=capture, whole_graph=False,
                        say=lambda line: None)
        acts[capture] = fast.on, fast.report["acts"]
    assert acts == {_Slowly: ([], 30 + 6), _Replay: (["cuda_graphs"], 30 + 24)}


def test_a_switch_is_given_up_only_once_an_act_of_each_of_the_samples_shapes_was_timed():
    """Twelve observations, the first three of a shape whose graph cannot be captured. A switch that saves of the other
    nine stays on, told apart by an array or by a prompt's words alone; one that saves nothing is given up after the
    fourth, where twelve of one shape take three, unlike as their frames and joints are."""
    def tried(rows, graph, prompted=False):
        model = _Flow().eval()

        def policy(observation):
            words = len(observation["prompt"].split())
            with torch.no_grad():
                return {"actions": model.sample(torch.as_tensor(observation["state"][:words]))[0]}

        def capture(inner, args, kwargs, pool):
            if len(args[0]) > 1:
                raise RuntimeError("no memory for this one")
            return graph(inner, args, kwargs, pool)

        examples = [{"state": np.full((2 if prompted else n, 4), i / 10, dtype=np.float32), "joint": i / 10,
                     "frame": b"x" * i, "prompt": "fold it" if n > 1 or not prompted else "fold"}
                    for i, n in enumerate(rows)]
        return optimize(policy, examples, capture=capture, whole_graph=False, say=lambda line: None)

    unlike = [2] * 3 + [1] * 9
    assert tried(unlike, _Replay).on == tried(unlike, _Replay, prompted=True).on == ["cuda_graphs"]
    assert tried(unlike, _Slowly).report["acts"] - tried([1] * 12, _Slowly).report["acts"] == 2


@pytest.mark.parametrize("unlike", [False, True])
def test_a_switch_timed_in_episodes_is_given_up_once_each_act_was_timed_with_it_and_without(unlike):
    """An episode's acts take a switch by turns, so its first round says nothing of a sample whose every other act is
    heavy: here the light ones go without the switch and the heavy ones with it, slower. A switch that saves nothing is
    given up after two rounds of its 6 acts, and one that saves of the `unlike` ones is timed the four, and kept."""
    model = _Flow().eval()
    policy = _policy_of(model)

    def by_turns(observation):
        heavy = unlike and observation["state"][0] % 2 > 0
        model.dit.launches = 6 if heavy else 1
        for _ in range(25 * heavy):
            _slow()
        return policy(observation)

    by_turns.around_pass = contextlib.nullcontext
    examples = [{"state": np.full(4, i, dtype=np.float32)} for i in range(6)]
    fast = optimize(by_turns, examples, capture=_Replay if unlike else _Slowly, whole_graph=False,
                    say=lambda line: None)
    timed = fast.report["acts"] - (8 + 2 + 8 + 4 + 8)
    assert (fast.on, timed) == ((["cuda_graphs"], 24) if unlike else ([], 12)), fast.report["switches"]["cuda_graphs"]


class _Steps(torch.nn.Module):
    """An action head whose run is get_action: `beside` launches of its own, then 8 steps, each a method that calls the
    denoiser."""

    def __init__(self, beside: int) -> None:
        super().__init__()
        self.dit, self.beside = _Denoiser(), beside

    def velocity(self, x):
        return self.dit(x)

    def get_action(self, features, words):
        for _ in range(self.beside):
            _slow()
        x = torch.randn(features.shape[0], 8)
        for _ in range(8):
            x = self.velocity(x + features)
        return x


def _tried(sees: int, beside: int, saves: list, lengths: tuple = (1, 1, 1, 1), **graphs):
    """The report of a model that sees, a backbone of `sees` launches, then acts (_Steps), by a capture whose graphs
    save the launches of the calls in `saves` and nothing of any other, but for its head's whole run, whose graph is
    `get_action` where it is given; and the calls captured, in their order. `lengths`: its observations' prompts'."""
    model, made = torch.nn.Module(), []
    torch.manual_seed(0)
    model.backbone, model.head = _Backbone(sees), _Steps(beside)
    model.eval()

    def policy(observation):
        with torch.no_grad():
            seen = model.backbone(torch.as_tensor(observation["state"])[None])
            return {"actions": model.head.get_action(seen, torch.zeros(observation["words"]))[0]}

    def capture(inner, args, kwargs, pool):
        path = next(name for name, module in model.named_modules() if module is inner.__self__)
        name = path if inner.__name__ == "forward" else f"{path}.{inner.__name__}"
        made.extend(() if name in made else (name,))
        graph = graphs.get(inner.__name__, _Replay if name in saves else _Slowly)
        return graph(inner, args, kwargs, pool)

    examples = [{**one, "words": n} for one, n in zip(_examples(len(lengths)), lengths)]
    return optimize(policy, examples, capture=capture, say=lambda line: None).report, made


def test_a_call_within_one_whose_graph_was_no_faster_is_not_tried_and_one_beside_it_is():
    """What a graph of the denoiser's step saves, that of the head's whole run around it saved too."""
    report, made = _tried(sees=5, beside=2, saves=["backbone"])
    assert report["on"] == ["whole_graph"] and report["switches"]["whole_graph"]["call"] == "model.backbone"
    assert made == ["head.dit", "head.get_action", "backbone"]


def _no_graph(inner, args, kwargs, pool):
    raise RuntimeError("not of this one")


class _Parts(_Replay):
    """A graph that answers as its call does five times, and then otherwise."""

    left = 5

    def replay(self, args, kwargs):
        self.left -= 1
        return super().replay(args, kwargs) + (self.left < 0)


@pytest.mark.parametrize("get_action", [_no_graph, _Parts])
def test_a_call_within_one_whose_graph_could_not_be_captured_or_answers_otherwise_is_tried(get_action):
    """How much a graph of the head's whole run saves was never seen."""
    report, made = _tried(sees=5, beside=2, saves=["head.velocity"], get_action=get_action)
    assert report["on"] == ["whole_graph"], report["switches"]["whole_graph"]["why"]
    assert report["switches"]["whole_graph"]["call"] == "model.head.velocity"
    assert made == ["head.dit", "head.get_action", "backbone", "head.velocity"]


def _of_one_word(inner, args, kwargs, pool):
    if len(args[1]) > 1:
        raise RuntimeError("no memory for this one")
    return _Replay(inner, args, kwargs, pool)


def test_a_call_within_one_whose_graphs_answer_some_of_its_shapes_alone_is_tried():
    """Prompts of three lengths, and a graph of the head's whole run for one of them: most acts take what they took, and
    a graph of the step in it, whose shape is one for them all, saves of each."""
    report, made = _tried(sees=1, beside=1, saves=["head.velocity"], lengths=(1, 2, 3, 1, 2, 3),
                          get_action=_of_one_word)
    assert report["on"] == ["whole_graph"], report["switches"]["whole_graph"]["why"]
    assert report["switches"]["whole_graph"]["call"] == "model.head.velocity"
    assert made == ["head.dit", "head.get_action", "backbone", "head.velocity"]


class _Part(torch.nn.Module):
    """A part of a model: `launches` of its own, then the parts in it."""

    def __init__(self, launches: int, **parts) -> None:
        super().__init__()
        self.launches, self.parts = launches, torch.nn.ModuleDict(parts)

    def forward(self, x):
        for _ in range(self.launches):
            _slow()
        for part in self.parts.values():
            x = part(x)
        return x + 1


@pytest.mark.parametrize("model, tried", [
    ({f"p{i}": _Part(9 - i) for i in range(6)}, ["p0", "p1", "p2", "p3"]),
    ({"slow": _Part(0, a=_Part(6), b=_Part(6), c=_Part(6)), "none": _Part(0, d=_Part(5), e=_Part(5), f=_Part(5))},
     ["slow", "none", "none.parts.d", "none.parts.e"])], ids=["beside", "within"])
def test_four_calls_are_tried_as_a_whole_graph_at_the_most_and_one_passed_over_is_none_of_them(model, tried):
    """Six calls beside each other, and no graph that saves anything: four are waited for. Of two that call others, one
    whose graph saves nothing and one that can have none, those in the first are passed over, those in the other not."""
    model, made = torch.nn.ModuleDict(model), []

    def policy(observation):
        x = torch.as_tensor(observation["state"])
        for part in model.values():
            x = part(x)
        return {"actions": x}

    def capture(inner, args, kwargs, pool):
        name = next(name for name, module in model.named_modules() if module is inner.__self__)
        made.extend(() if name in made else (name,))
        return (_no_graph if name == "none" else _Slowly)(inner, args, kwargs, pool)

    assert optimize(policy, _examples(), capture=capture, say=lambda line: None).on == [] and made == tried


def test_a_call_that_takes_less_of_the_act_than_its_graph_has_to_save_is_not_tried():
    """A backbone of one launch, 4 of the act's 64 ms: with none at all, the act would be 1.07 times as fast."""
    report, made = _tried(sees=1, beside=15, saves=["head.dit"])
    assert report["on"] == ["cuda_graphs"] and made == ["head.dit", "head.get_action"]
    assert report["switches"]["whole_graph"]["why"] == (
        "model.head.get_action: no faster with it (act 64.0 \u2192 64.0 ms)")


class _Memory(_Backbone):
    """A backbone that looks at each frame it is given, a launch each."""

    def forward(self, frames):
        for _ in frames:
            _slow()
        return self.lin(frames).sum(0, keepdim=True)


@pytest.mark.parametrize("frames", [[1] + [16] * 3, [16, 1] + [16] * 4, [1] * 3 + [16] * 9],
                         ids=["a short act first", "a long act first", "three short acts first"])
def test_a_call_that_takes_little_of_some_of_the_samples_acts_alone_is_tried(frames):
    """A memory of one frame at first and of 16 after: 4 ms of a short act, 64 of a long one's 80."""
    model = torch.nn.Module()
    torch.manual_seed(0)
    model.memory, model.head = _Memory(0), _Steps(4)
    model.eval()

    def policy(observation):
        with torch.no_grad():
            return {"actions": model.head.get_action(model.memory(torch.as_tensor(observation["frames"])),
                                                     torch.zeros(1))[0]}

    examples = [{"frames": np.full((n, 4), i / 10, dtype=np.float32)} for i, n in enumerate(frames)]
    report = optimize(policy, examples, capture=_Replay, say=lambda line: None).report
    assert report["switches"]["whole_graph"].get("call") == "model.memory", report["switches"]["whole_graph"]


class _Frames(torch.nn.Module):
    """A memory that looks at each frame it keeps with a module of its own."""

    def __init__(self) -> None:
        super().__init__()
        self.look = _Backbone(1)

    def forward(self, frames):
        return sum(self.look(frame[None]) for frame in frames)


@pytest.mark.parametrize("keeps, tried", [(1, False), (4, True)])
def test_a_memory_that_grows_over_an_episode_is_tried_and_one_that_does_not_is_passed_over(keeps, tried):
    """An episode's acts as `sequence serve` hands them, each with every call before it: a memory of its last frame, 4
    of each act's 64 ms, and one of its last four, which takes that of the first act alone."""
    model, made = torch.nn.Module(), []
    torch.manual_seed(0)
    model.memory, model.head = _Frames(), _Steps(15)
    model.eval()

    def policy(example):
        frames = [call[1]["state"] for call in example["calls"] if call[0] == "observe"][-keeps:]
        with torch.no_grad():
            seen = model.memory(torch.as_tensor(np.stack(frames)))
            return {"actions": model.head.get_action(seen, torch.zeros(1))[0]}

    def capture(inner, args, kwargs, pool):
        made.append(inner.__self__)
        return (_Slowly if inner.__self__ is model.head else _Replay)(inner, args, kwargs, pool)

    policy.around_pass = contextlib.nullcontext
    calls = [call for seen in _examples(4) for call in (("observe", seen), ("act",))]
    examples = [{"calls": calls[:2 * i + 1]} for i in range(4)]
    fast = optimize(policy, examples, capture=capture, say=lambda line: None)
    whole = fast.report["switches"]["whole_graph"]
    assert (model.memory in made) == tried and whole.get("call") == ("model.memory" if tried else None), whole


def test_a_model_no_call_of_which_takes_that_much_of_the_act_says_so():
    """Its one call beside the denoiser: 4 ms, in an act that spends 100 outside its model."""
    model = _Flow().eval()

    def policy(observation):
        with torch.no_grad():
            x = model.encoder(torch.as_tensor(observation["state"])[None])
            for _ in range(8):
                x = model.dit(x)
            _clock.CLOCK.wait(0.1)
            return {"actions": x[0]}

    fast = optimize(policy, _examples(), capture=_Replay, say=lambda line: None)
    assert fast.on == ["cuda_graphs"] and fast.report["switches"]["whole_graph"]["why"] == (
        "no call left to try takes the 9.5 of the act's 104.0 ms that its graph would have to save")


def test_a_whole_call_whose_replay_does_not_draw_the_noise_eager_mode_drew_is_never_kept():
    model = _Flow().eval()
    fast = optimize(_policy_of(model), _examples(), capture=_Captured, cuda_graphs=False, say=lambda line: None)
    switch = fast.report["switches"]["whole_graph"]
    assert not switch["on"] and "differed" in switch["why"]
    assert "sample" not in vars(model)


def test_a_policy_whose_eager_outputs_change_turns_nothing_on():
    model = _Flow().eval()

    def policy(observation):
        torch.manual_seed(time.perf_counter_ns())                 # its own seed each call: never the same twice
        return {"actions": model.sample(torch.as_tensor(observation["state"])[None])}

    fast = optimize(policy, _examples(), capture=_Replay, say=lambda line: None)
    assert fast.on == [] and "differ from one eager run to the next" in fast.report["switches"]["cuda_graphs"]["why"]


# The reason of a policy whose outputs change from one run with nothing turned on to the next (optimize._Trial.baseline)
DIFFER = ("its outputs (actions) differ from one eager run to the next with the same random state, so no switch can be "
          "shown to keep them exactly")


class _Shy(_Denoiser):
    """A denoiser with a fused path of its own, taken while nothing hooks its calls; while anything does, it falls back
    to its layers one by one, as a model with fused kernels of its own does, their sums rounded apart - one float32 step
    from the fused path's outputs. Each path gives the same outputs on every run."""

    def forward(self, x):
        out = super().forward(x)
        if self._forward_pre_hooks or self._forward_hooks:          # hooked: its layers one by one, rounded apart
            out = torch.nextafter(out, torch.full_like(out, float("inf")))
        return out


def _shy_flow() -> _Flow:
    """_Flow, its denoiser the one above."""
    model = _Flow().eval()
    model.dit = _Shy().eval()
    return model


def test_a_model_that_runs_otherwise_while_hooked_is_held_to_its_outputs_with_nothing_on_and_tried():
    """A model whose denoiser takes another path while anything hooks it - the check's counting of its calls among
    them -, its outputs a float32 step apart there, and the same on every run with nothing hooked: eager mode's outputs
    are those of runs with nothing of the check's on, so it is seen to repeat itself, its speed-ups are tried and CUDA
    graphs kept on its denoiser, its outputs eager mode's bit for bit."""
    model = _shy_flow()
    policy, examples = _policy_of(model), _examples()
    want = _eager(policy, examples, [7, 8, 9, 10])
    fast = optimize(policy, examples, capture=_Replay, say=lambda line: None)
    switch = fast.report["switches"]["cuda_graphs"]
    assert switch["on"], switch["why"]
    assert switch["modules"] == ["model.dit"] and "tried" not in fast.report
    assert all(torch.equal(a, b) for a, b in zip(_eager(fast, examples, [7, 8, 9, 10]), want))


class _OwnNoise(_Flow):
    """A flow model that draws its noise from a generator of its own, seeded anew from the operating system on every
    call - as a policy that gives each episode a seed of its own does: no random state the check fixes reaches it, so
    its outputs differ on every run."""

    def sample(self, state):
        own = torch.Generator().manual_seed(secrets.randbits(31))
        x = torch.randn(state.shape[0], 8, generator=own)
        c = self.encoder(state)
        for _ in range(4):
            x = self.dit(x + c)
        return x


def test_a_model_whose_noise_no_random_state_of_the_check_s_reaches_still_turns_nothing_on():
    """Eager mode's outputs taken with nothing of the check's on let no policy through whose outputs change from one run
    to the next: a model whose noise is its own turns nothing on, each graph switch saying its outputs differ from one
    eager run to the next (DIFFER)."""
    fast = optimize(_policy_of(_OwnNoise().eval()), _examples(), capture=_Replay, say=lambda line: None)
    assert fast.on == []
    assert [fast.report["switches"][name]["why"] for name in ("cuda_graphs", "whole_graph")] == [DIFFER, DIFFER]


def test_nothing_is_turned_on_with_no_torch_module_no_observation_or_every_switch_off():
    def numpy_policy(observation):
        return {"actions": observation["state"] * 2}

    said = []
    assert optimize(numpy_policy, _examples(), say=said.append).report["switches"]["cuda_graphs"]["why"] \
        .startswith("the policy holds no torch module")          # ", and no function made by jax.jit" where jax is in
    policy = _policy_of(_Flow().eval())
    assert optimize(policy, None, capture=_Replay, say=said.append).report["switches"]["whole_graph"]["why"] \
        .startswith("no observation to check the outputs on")
    off = optimize(policy, _examples(), capture=_Replay, cuda_graphs=False, whole_graph=False, say=said.append)
    assert off.on == [] and off.report["switches"]["cuda_graphs"]["why"] == "turned off"


def test_with_no_gpu_nothing_is_turned_on():
    if torch.cuda.is_available():
        pytest.skip("this machine has a GPU")
    fast = optimize(_policy_of(_Flow().eval()), _examples(), say=lambda line: None)
    assert fast.on == [] and fast.report["switches"]["cuda_graphs"]["why"] == "this machine has no CUDA GPU"


def test_a_batch_function_is_checked_at_each_of_its_sizes():
    model = _Flow().eval()

    def batched(observations):
        with torch.no_grad():
            states = torch.as_tensor(np.stack([o["state"] for o in observations]))
            return [{"actions": row} for row in model.sample(states)]

    fast = optimize(batched, _examples(), batch=[1, 2, 4], capture=_Replay, say=lambda line: None)
    assert "cuda_graphs" in fast.on
    graphed = vars(model.dit)["forward"]
    assert graphed.report()["shapes"] == 3                    # a graph for each batch size: 1, 2 and 4
    assert fast.report["runs"] == 8 + 2


def test_the_random_states_after_it_are_what_they_would_have_been():
    policy = _policy_of(_Flow().eval())                 # made first: the model seeds its own weights
    torch.manual_seed(3)
    np.random.seed(3)
    want = (torch.rand(3), np.random.rand(3))
    torch.manual_seed(3)
    np.random.seed(3)
    optimize(policy, _examples(), capture=_Replay, say=lambda line: None)
    got = (torch.rand(3), np.random.rand(3))
    assert torch.equal(got[0], want[0]) and np.array_equal(got[1], want[1])


class _Holder:
    def __init__(self) -> None:
        self.model = _Flow().eval()

    def act(self, observation):
        return self.model.sample(torch.as_tensor(observation["state"])[None])


GLOBAL_MODEL = _Flow().eval()


def _uses_the_global(observation):
    return GLOBAL_MODEL.sample(torch.as_tensor(observation["state"])[None])


def _with_model(model, observation):
    return model.sample(torch.as_tensor(observation["state"])[None])


def test_the_modules_are_found_wherever_the_policy_reaches_them():
    holder = _Holder()
    assert cuda_graphs.modules_of(_namespace(holder.act)) == {"self.model": holder.model}
    assert cuda_graphs.modules_of(_namespace(_uses_the_global)) == {"GLOBAL_MODEL": GLOBAL_MODEL}
    model = _Flow().eval()
    assert cuda_graphs.modules_of(_namespace(_policy_of(model))) == {"model": model}
    assert cuda_graphs.modules_of(_namespace(functools.partial(_with_model, model))) == {"arg0": model}
    # sequence serve's call: a function holding the policy's infer, bound to the policy
    infer = holder.act
    assert cuda_graphs.modules_of(_namespace(lambda observation: infer(observation))) == {"infer.model": holder.model}


def test_differences_measure_how_far_two_outputs_are():
    a = {"actions": np.array([1.0, 2.0, 3.0]), "done": False}
    b = {"actions": np.array([1.0, 2.5, 3.0]), "done": False}
    found = differences(a, b)
    assert found["max_abs"] == 0.5 and abs(found["mean_abs"] - 0.5 / 3) < 1e-12 and 0.99 < found["cosine"] < 1.0
    assert differences(a, {"actions": np.zeros(2), "done": False}) is None          # their structures differ
    assert differences(a, a)["cosine"] == 1.0


# ── the switches that change the outputs ────────────────────────────────────────────────────────────────────────────
from sequence_ai.engine import compiled  # noqa: E402
from sequence_ai.engine.optimize import check_switches  # noqa: E402


def test_a_switch_that_changes_the_outputs_is_refused_without_a_tolerance_and_a_tolerance_is_read():
    for switches in ({"torch_compile": True}, {"fused_kernels": True}, {"tensorrt": True}, {"precision": "fp16"},
                     {"precision": "fp32"}):
        with pytest.raises(ValueError, match="change.* the policy's outputs: give tolerance="):
            check_switches(**switches)
    with pytest.raises(ValueError, match="precision='bf16'"):
        check_switches(precision="bf16")
    with pytest.raises(ValueError, match="with tensorrt, precision is"):
        check_switches(tensorrt=True, precision="fp8", tolerance=0.1)
    with pytest.raises(ValueError, match="its limits are max_abs, mean_abs and cosine, not atol"):
        check_switches(torch_compile=True, tolerance={"atol": 1e-3})
    with pytest.raises(ValueError, match="cosine=1.5"):
        check_switches(torch_compile=True, tolerance={"cosine": 1.5})
    assert check_switches(torch_compile=True, tolerance=1e-3)["tolerance"] == {"max_abs": 1e-3}
    assert check_switches(tolerance={"max_abs": 0.02, "cosine": 0.999})["tolerance"] == {"max_abs": 0.02,
                                                                                          "cosine": 0.999}
    with pytest.raises(ValueError, match="give tolerance="):
        optimize(lambda o: o, [{}], torch_compile=True)


def _compile_that(shift: float):
    """A stand-in for torch.compile: the module's own forward, without the time its kernels take to launch, its
    outputs moved by `shift` (a compiler's other order of the arithmetic)."""
    def torch_compile(module, **_):
        own = compiled.own_forward(module)

        def forward(*args, **kwargs):
            FAST.on = True
            try:
                return own(*args, **kwargs) + shift
            finally:
                FAST.on = False
        return forward
    return torch_compile


# While set, the heavy denoiser's arithmetic takes no time: a switch that computes less.
LIGHT = threading.local()


class _HeavyDenoiser(_Denoiser):
    """A denoiser whose kernels take time to run as well as to launch: a graph saves the launching (FAST), not the
    running."""

    def forward(self, x):
        # its arithmetic: SLEEP_S of the clock's time, unless a switch computes less (LIGHT)
        if not getattr(LIGHT, "on", False):
            _clock.CLOCK.wait(SLEEP_S)
        return super().forward(x)


class _HeavyFlow(_Flow):
    def __init__(self) -> None:
        super().__init__()
        self.dit = _HeavyDenoiser()


def _lighter_that(shift: float, launches: int):
    """A stand-in for torch.compile that computes less - the module's own forward without its arithmetic's time
    (LIGHT) - and launches `launches` waits' worth of kernels in place of its own, saved only in a graph (FAST); its
    outputs moved by `shift`."""
    def torch_compile(module, **_):
        own = compiled.own_forward(module)

        def forward(*args, **kwargs):
            for _ in range(launches):
                _slow()
            fast = getattr(FAST, "on", False)
            LIGHT.on = FAST.on = True                # its own launches are the `launches` above
            try:
                return own(*args, **kwargs) + shift
            finally:
                LIGHT.on, FAST.on = False, fast
        return forward
    return torch_compile


def test_a_switch_within_the_tolerance_stays_on_and_the_graphs_are_held_to_what_it_runs(monkeypatch):
    monkeypatch.setattr(compiled, "torch_compile", _lighter_that(1e-6, launches=1))
    model = _HeavyFlow().eval()
    fast = optimize(_policy_of(model), _examples(), torch_compile=True, tolerance=1e-3, capture=_Replay,
                    say=lambda line: None)
    switch = fast.report["switches"]["torch_compile"]
    assert switch["on"] and switch["modules"] == ["model.dit"] and 0 < switch["differences"]["max_abs"] <= 1e-3
    # the denoiser's graphs are of the compiled denoiser, checked bit for bit against it; the whole call's on top
    assert fast.on == ["cuda_graphs", "whole_graph", "torch_compile"]
    graphed = vars(model.dit)["forward"]
    assert isinstance(graphed, cuda_graphs.Graphed) and "_lighter_that" in graphed.inner.__qualname__


def test_a_switch_that_changes_the_outputs_is_timed_with_cuda_graphs_on_in_both_turns_as_it_will_run(monkeypatch):
    # launching more kernels and computing less: slower alone, faster under the graphs, which take its launches away
    monkeypatch.setattr(compiled, "torch_compile", _lighter_that(1e-6, launches=4))
    alone = optimize(_policy_of(_HeavyFlow().eval()), _examples(), torch_compile=True, tolerance=1e-3,
                     capture=_Replay, cuda_graphs=False, whole_graph=False, say=lambda line: None)
    switch = alone.report["switches"]["torch_compile"]
    assert alone.on == [] and switch["why"].startswith("no faster with it (act ") and "timed_with" not in switch
    said: list = []
    under = optimize(_policy_of(_HeavyFlow().eval()), _examples(), torch_compile=True, tolerance=1e-3,
                     capture=_Replay, whole_graph=False, say=said.append)
    switch = under.report["switches"]["torch_compile"]
    assert under.on == ["cuda_graphs", "torch_compile"] and switch["timed_with"] == "cuda_graphs"
    assert any(line.startswith("optimize: torch_compile on - ") and line.endswith(" ms with cuda_graphs on in both")
               and " runs (largest differences: max_abs " in line for line in said)     # what `sequence serve` prints
    # eager mode's time is its own, timed in the same turns, and not the graphs' the switch was timed against
    assert under.report["act_ms"]["eager"] > switch["act_ms"]["before"]
    # saving only launches: faster alone, and no faster under the graphs, which save them anyway
    monkeypatch.setattr(compiled, "torch_compile", _compile_that(1e-6))
    model = _Flow().eval()
    graphed = optimize(_policy_of(model), _examples(), torch_compile=True, tolerance=1e-3, capture=_Replay,
                       say=lambda line: None)
    switch = graphed.report["switches"]["torch_compile"]
    assert not switch["on"] and switch["timed_with"] == "cuda_graphs" and "with cuda_graphs on in both" in switch["why"]
    assert graphed.on == ["cuda_graphs", "whole_graph"]
    assert vars(model.dit)["forward"].before is cuda_graphs._NONE          # graphed over the denoiser's own forward


def test_a_switch_kept_under_graphs_that_do_not_stay_on_has_the_act_timed_again_as_it_runs(monkeypatch):
    # computing less and launching nothing: as fast under the graphs as alone, so they add nothing once it is on
    monkeypatch.setattr(compiled, "torch_compile", _lighter_that(1e-6, launches=0))
    module = sys.modules["sequence_ai.engine.optimize"]
    turns, arms = module._Trial.turns, []
    monkeypatch.setattr(module._Trial, "turns",           # each timing's arms counted, what else it is handed passed on
                        lambda self, given, **kw: arms.append(len(given)) or turns(self, given, **kw))
    fast = optimize(_policy_of(_HeavyFlow().eval()), _examples(), torch_compile=True, tolerance=1e-3, capture=_Replay,
                    whole_graph=False, say=lambda line: None)
    assert fast.on == ["torch_compile"] and fast.report["switches"]["torch_compile"]["timed_with"] == "cuda_graphs"
    assert "faster" in fast.report["switches"]["cuda_graphs"]["why"]
    assert arms == [3, 2, 1]        # the switch under its graphs, with eager mode; cuda_graphs; what runs now, alone
    assert fast.report["act_ms"]["eager"] > fast.report["act_ms"]["optimized"] > 0


def test_a_switch_past_the_tolerance_is_taken_out_and_the_module_runs_its_own_forward(monkeypatch):
    monkeypatch.setattr(compiled, "torch_compile", _compile_that(0.1))
    model = _Flow().eval()
    fast = optimize(_policy_of(model), _examples(), torch_compile=True, tolerance=1e-3, capture=_Replay,
                    cuda_graphs=False, whole_graph=False, say=lambda line: None)
    why = fast.report["switches"]["torch_compile"]["why"]
    assert fast.on == [] and why.startswith("its max_abs from eager mode's was ") and \
        why.endswith("on run 1 of 8, past the 0.001 of the tolerance")
    assert "forward" not in vars(model.dit)


def test_tensorrt_not_installed_is_said(monkeypatch):
    import importlib.util

    if importlib.util.find_spec("torch_tensorrt") is not None:
        pytest.skip("TensorRT is installed here")
    fast = optimize(_policy_of(_Flow().eval()), _examples(), tensorrt=True, tolerance=1e-3, cuda_graphs=False,
                    whole_graph=False, say=lambda line: None)
    from sequence_ai.engine.compiled import tensorrt_install

    said = fast.report["switches"]["tensorrt"]["why"]
    assert f"TensorRT is not installed: {tensorrt_install()}" in said and "sequence-ai[" not in said


def test_fp8_on_a_machine_without_it_says_why():
    if torch.cuda.is_available():
        pytest.skip("this machine has a GPU")
    fast = optimize(_policy_of(_Flow().eval()), _examples(), precision="fp8", tolerance=0.5, cuda_graphs=False,
                    whole_graph=False, say=lambda line: None)
    assert fast.report["switches"]["precision"]["why"] == "fp8 needs a CUDA GPU"


class _RMSNorm(torch.nn.Module):
    """An RMSNorm as a language model's code writes it: float32 inside, its weight times the normalized row."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight, self.variance_epsilon = torch.nn.Parameter(torch.rand(width) + 0.5), 1e-6

    def forward(self, x):
        variance = x.float().pow(2).mean(-1, keepdim=True)
        return self.weight * (x.float() * torch.rsqrt(variance + self.variance_epsilon)).to(x.dtype)


class _MLP(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = (torch.nn.Linear(16, 32), torch.nn.Linear(16, 32),
                                                        torch.nn.Linear(32, 16))
        self.act_fn = torch.nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _Block(torch.nn.Module):
    """A transformer block's memory-bound steps around its projections: an RMSNorm, a gated MLP."""

    def __init__(self) -> None:
        super().__init__()
        self.norm, self.mlp = _RMSNorm(16), _MLP()

    def forward(self, x):
        _slow()
        return x + self.mlp(self.norm(x))


def _block_policy(block):
    def policy(observation):
        with torch.no_grad():
            x = torch.as_tensor(observation["state"]).repeat(4)[None]
            for _ in range(3):
                x = block(x)
            return {"actions": x[0]}
    return policy


def test_fused_kernels_found_in_the_modules_are_judged_and_taken_out_when_no_faster():
    torch.manual_seed(0)
    block = _Block().eval()
    fast = optimize(_block_policy(block), _examples(), fused_kernels=True, tolerance=1e-4, cuda_graphs=False,
                    whole_graph=False, say=lambda line: None)
    switch = fast.report["switches"]["fused_kernels"]
    # on the CPU the reference runs, as fast as the model's own code: found, within the tolerance, and no faster
    assert switch["replaced"] == ["block.norm: RMSNorm", "block.mlp: gated MLP (silu)"]
    assert not switch["on"] and "faster" in switch["why"] and switch["differences"]["max_abs"] <= 1e-4
    assert "forward" not in vars(block.norm) and "forward" not in vars(block.mlp)


def test_fp8_layers_are_calibrated_once_and_judged(monkeypatch, tmp_path):
    import sequence_ai.engine.fp8 as module

    monkeypatch.setattr(module, "unsupported", lambda device=None: None)     # its CPU reference stands in for the GPU
    calls = []
    real, install = module._measure, module.install
    monkeypatch.setattr(module, "_measure", lambda *a: calls.append(1) or real(*a))
    monkeypatch.setattr(module, "install", lambda m, **k: install(m, **{**k, "cache": tmp_path}))
    torch.manual_seed(0)
    block = _Block().eval()
    for _ in range(2):
        fast = optimize(_block_policy(block), _examples(), precision="fp8", tolerance=0.5, cuda_graphs=False,
                        whole_graph=False, say=lambda line: None)
        switch = fast.report["switches"]["precision"]
        assert switch["precision"] == "fp8" and 1 <= switch["layers"] <= 3
    assert calls == [1] and len(list(tmp_path.glob("*.json"))) == 1            # calibrated once, read the second time
    if not switch["on"]:
        assert all("forward" not in vars(layer) for layer in (block.mlp.gate_proj, block.mlp.up_proj,
                                                              block.mlp.down_proj))


def test_a_policy_that_takes_seed_is_given_each_runs_so_its_fresh_noise_repeats():
    """A template's infer draws fresh noise when it is given no seed, and noise from its seed when it is - as pi0.5's
    do: optimize() gives each run its seed, so eager mode repeats and the graphs can be checked."""
    model = _Flow().eval()

    def policy(observation, seed=None):
        rng = np.random.default_rng(seed)                         # fresh entropy with no seed
        noise = torch.as_tensor(rng.standard_normal((1, 8)), dtype=torch.float32)
        with torch.no_grad():
            c = model.encoder(torch.as_tensor(observation["state"])[None])
            x = noise
            for _ in range(4):
                x = model.dit(x + c)
        return {"actions": x[0]}

    fast = optimize(policy, _examples(), capture=_Replay, whole_graph=False, say=lambda line: None)
    assert fast.on == ["cuda_graphs"], fast.report["switches"]["cuda_graphs"]


def test_what_a_policy_has_around_its_act_is_neither_timed_nor_counted():
    """A policy that keeps its episodes does more than its act (around_act: its observations handed over before it):
    each run's item is given to it, and the act takes what it gives. Its time is not the act's, and its modules'
    calls, in which the encoder is called three times with one shape, make no candidate of it."""
    model, around = _Flow().eval(), []

    @contextlib.contextmanager
    def around_act(item):
        _clock.CLOCK.wait(1.0)
        with torch.no_grad():
            features = [model.encoder(torch.as_tensor(item["state"])[None]) for _ in range(3)]
        around.append("begun")
        yield {"features": sum(features)}
        _clock.CLOCK.wait(1.0)
        around.append("ended")

    def policy(begun):
        assert around[-1] == "begun"
        x = torch.randn(1, 8)
        with torch.no_grad():
            for _ in range(4):
                x = model.dit(x + begun["features"])
        return {"actions": x[0]}

    policy.around_act = around_act
    fast = optimize(policy, _examples(), capture=_Replay, whole_graph=False, say=lambda line: None)
    switch = fast.report["switches"]["cuda_graphs"]
    assert switch["on"] and switch["modules"] == ["model.dit"]
    assert switch["act_ms"]["before"] == pytest.approx(4 * SLEEP_S * 1e3, abs=0.1)
    assert around == ["begun", "ended"] * (len(around) // 2)


def test_a_policy_that_raises_with_nothing_turned_on_is_not_tried():
    """Its answers cannot be compared, so nothing is captured or changed, and it is said as not tried, never as a
    switch that did not help; the random states are put back as after any check."""
    model, said = _Flow().eval(), []

    def policy(observation):
        if observation["state"][0] > 0.15:
            raise KeyError("wrist")
        return {"actions": model.sample(torch.as_tensor(observation["state"])[None])[0]}

    torch.manual_seed(3)
    want = torch.rand(2)
    torch.manual_seed(3)
    fast = optimize(policy, _examples(), capture=_Replay, say=said.append)
    at = f"{cuda_graphs._shown(__file__)}:{policy.__code__.co_firstlineno + 2}"      # its raise, the policy's own line
    why = f"the policy raised on an observation with nothing turned on: KeyError: 'wrist' at {at}"
    assert fast.on == [] and fast.report["tried"] is False and fast.report["switches"]["cuda_graphs"]["why"] == why
    assert said == [f"optimize: not tried - {why}"] and "forward" not in vars(model.dit)
    assert torch.equal(torch.rand(2), want)
    assert optimize(policy, None, capture=_Replay, say=said.append).report["tried"] is False        # nothing to try on
    tried = optimize(_policy_of(_Flow().eval()), _examples(), capture=_Slowly, say=said.append)
    assert tried.on == [] and "tried" not in tried.report                   # tried, and no faster


def test_apply_puts_what_a_check_kept_on_the_policy_built_again_without_checking_it_again():
    fast = optimize(_policy_of(_Flow().eval()), _examples(), capture=_Replay, say=lambda line: None)
    report = json.loads(json.dumps(fast.report))                  # as another process gets it
    model = _Flow().eval()                                        # the policy built again, where it is served
    policy = _policy_of(model)
    want = _eager(policy, _examples(), [7, 8, 9, 10])
    said = []
    applied = apply(policy, report, capture=_Replay, say=said.append)
    assert applied.on == ["cuda_graphs", "whole_graph"] and applied.report["applied"]
    assert applied.report["switches"]["cuda_graphs"]["modules"] == ["model.dit"]
    assert applied.report["switches"]["whole_graph"]["call"] == "model.sample"
    assert isinstance(vars(model.dit)["forward"], cuda_graphs.Graphed)
    assert isinstance(vars(model)["sample"], cuda_graphs.Graphed)
    assert said == ["optimize: cuda_graphs, whole_graph on, as an earlier check kept them"]
    assert all(torch.equal(a, b) for a, b in zip(_eager(applied, _examples(), [7, 8, 9, 10]), want))


def test_apply_leaves_off_what_changes_the_outputs_and_what_a_machine_cannot_graph():
    report = {"switches": {"torch_compile": {"on": True, "modules": ["model.dit"]},
                           "cuda_graphs": {"on": True, "modules": ["model.dit"]},
                           "whole_graph": {"on": False, "why": "no faster with it"}}}
    model = _Flow().eval()
    applied = apply(_policy_of(model), report, say=lambda line: None)          # no capture stand-in, no CUDA GPU here
    whys = {name: applied.report["switches"][name]["why"] for name in ("torch_compile", "cuda_graphs", "whole_graph")}
    assert applied.on == [] and "forward" not in vars(model.dit)
    assert whys == {"torch_compile": "it changes the outputs: optimize() turns it on where it checks it",
                    "cuda_graphs": "this machine has no CUDA GPU", "whole_graph": "turned off"}
