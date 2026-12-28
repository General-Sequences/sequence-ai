# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The speed-ups that a check kept, taken out of a policy between two of its acts while it serves (Optimized.take_out):
from the next act on no graph is replayed, each answer is the one, bit for bit, of the same policy that never had them,
its modules hold nothing that they did not hold before, and the memory of the graphs is given back. What the policy's
author graphs in its own code stays. And all of it let go of as the policy's code changes (in_front.forget), whoever put
it there: captured again as it is asked for.

The policies here keep the last observations of each episode, empty the GPU's cache as an episode begins and answer
several robots in one call: what a graph of one act must not have changed for the next.

    python -m pytest -q tests/engine/test_taken_out.py
"""
from __future__ import annotations

import copy
import gc
import json
import threading
import weakref

import pytest

torch = pytest.importorskip("torch")

from sequence_ai.engine import cuda_graphs, in_front, xla  # noqa: E402
from sequence_ai.engine.optimize import apply  # noqa: E402
from tests.engine import _kernels  # noqa: E402

KEPT = 3                                      # the observations of an episode its policy looks at
MODULES = {"cuda_graphs": {"on": True, "modules": ["model.dit"]}}
WHOLE = {"whole_graph": {"on": True, "call": "model.sample"}}


class _Dit(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)

    def forward(self, x, seen):
        return torch.tanh(self.lin(x) + seen)


class _Model(torch.nn.Module):
    """A denoiser run several times an act on noise of its own, and a head that the act runs once."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.dit, self.head = _Dit(), torch.nn.Linear(4, 2)

    def sample(self, seen):
        x = torch.randn(seen.shape[0], 4)
        for _ in range(3):
            x = self.dit(x, seen)
        return x

    def forward(self, seen):
        return self.head(self.sample(seen))


class _Policy:
    """What an author writes around it: the last observations of each episode, several robots answered in one call."""

    def __init__(self, before=None) -> None:
        self.model, self.seen = _Model().eval(), {}
        if before is not None:
            before(self.model)
        model = self.model

        def act(observations: list) -> list:
            with torch.inference_mode():
                rows = []
                for episode, x in observations:
                    kept = self.seen.setdefault(episode, [])
                    kept[:] = [*kept, torch.tensor(x)][-KEPT:]
                    rows.append(torch.stack(kept).mean(0))
                return [row.clone() for row in model(torch.stack(rows))]

        self.act = act

    def reset(self, episode: str) -> None:
        self.seen.pop(episode, None)
        torch.cuda.empty_cache()


def _obs(robots: int, n: int) -> list:
    return [(f"robot-{r}", [float(n), 0.1 * r, -0.2 * n, 1.0]) for r in range(robots)]


def _play(policy: _Policy, robots: int, taken_out_at: int = -1, take_out=lambda: None, acts: int = 14) -> list:
    """Two episodes of `acts` acts in all, a new one half-way through; `take_out()` before act `taken_out_at`."""
    torch.manual_seed(5)
    answers = []
    for n in range(acts):
        if n == acts // 2:
            for r in range(robots):
                policy.reset(f"robot-{r}")
        if n == taken_out_at:
            take_out()
        answers += policy.act(_obs(robots, n))
    return answers


def _held(model) -> dict:
    """What each module of `model` holds itself: an attribute put in front of its class's is one more."""
    return {name: set(vars(module)) for name, module in model.named_modules()}


@pytest.fixture
def graphs(monkeypatch):
    """The stand-in for a capture, and each graph there is (`made`) and each time one was replayed (`replays`)."""
    capture = _kernels.install(monkeypatch)
    made, replays = weakref.WeakSet(), []
    begun, replay = _kernels.Kernels.__init__, _kernels.Kernels.replay

    def init(self) -> None:
        begun(self)
        self.itself = self                    # in a circle, as a graph and what it captured are: there until collected
        made.add(self)

    def counted(self) -> None:
        replays.append(1)
        replay(self)

    monkeypatch.setattr(_kernels.Kernels, "__init__", init)
    monkeypatch.setattr(_kernels.Kernels, "replay", counted)
    monkeypatch.setattr(_kernels.Kernels, "__hash__", object.__hash__, raising=False)
    return type("Graphs", (), {"capture": staticmethod(capture), "made": made, "replays": replays})


def _with(policy: _Policy, switches: dict, graphs):
    return apply(policy.act, json.loads(json.dumps({"switches": switches})), capture=graphs.capture,
                 say=lambda line: None)


@pytest.mark.parametrize("robots", [1, 3])
@pytest.mark.parametrize("switches", [MODULES, WHOLE, {**MODULES, **WHOLE}], ids=["modules", "whole", "both"])
@pytest.mark.parametrize("at", [4, 7, 9], ids=["within an episode", "as one begins", "in the next one"])
def test_taken_out_between_two_acts_no_graph_answers_and_each_answer_is_that_of_a_policy_without(switches, at, robots,
                                                                                               graphs):
    want = _play(_Policy(), robots)
    policy = _Policy()
    held = _held(policy.model)
    fast = _with(policy, switches, graphs)
    before = []

    def take_out() -> None:
        assert graphs.replays and fast.on                              # they did answer until now
        assert fast.take_out() is True
        before.append(len(graphs.replays))

    got = _play(policy, robots, at, take_out)
    assert len(graphs.replays) == before[0]                            # and none did from there on
    assert all(torch.equal(a, b) for a, b in zip(got, want)) and len(got) == len(want)
    assert _held(policy.model) == held
    assert policy.model.dit.forward.__func__ is _Dit.forward and policy.model.sample.__func__ is _Model.sample
    assert fast.on == [] and not any(row["on"] for row in fast.report["switches"].values())


def test_its_graphs_are_gone_before_the_memory_is_given_back(graphs, monkeypatch):
    policy = _Policy()
    fast = _with(policy, {**MODULES, **WHOLE}, graphs)
    _play(policy, 1)
    assert len(graphs.made) >= 1
    left = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: left.append(len(graphs.made)))
    gc.disable()                                      # one in a circle is there until somebody collects it
    try:
        fast.take_out()
    finally:
        gc.enable()
    assert left == [0]


def test_what_was_in_front_of_a_forward_before_is_there_again(graphs):
    def twice(model) -> None:
        own = model.dit.forward
        model.dit.forward = lambda x, seen: own(own(x, seen), seen)

    want = _play(_Policy(twice), 1)
    policy = _Policy(twice)
    mine = vars(policy.model.dit)["forward"]
    fast = _with(policy, {**MODULES, **WHOLE}, graphs)
    assert vars(policy.model.dit)["forward"] is not mine
    got = _play(policy, 1, 5, fast.take_out)
    assert vars(policy.model.dit)["forward"] is mine and "sample" not in vars(policy.model)
    assert all(torch.equal(a, b) for a, b in zip(got, want))


def test_a_call_the_policy_kept_for_itself_answers_without_a_graph_too(graphs):
    policy = _Policy()
    fast = _with(policy, MODULES, graphs)
    kept = policy.model.dit.forward                                    # as `self.step = model.dit.forward` in its code
    x, seen = torch.ones(1, 4), torch.zeros(1, 4)
    with torch.inference_mode():
        never = _Model().dit                                           # a module of the same weights, never graphed
        for _ in range(3):
            assert torch.equal(kept(x, seen), never(x, seen))
        assert graphs.replays
        fast.take_out()
        replays = len(graphs.replays)
        for shape in (1, 2):                                           # one it had a graph of, and a new one
            rows = x.expand(shape, 4), seen.expand(shape, 4)           # as many in one call: torch 2.8's CPU answers
            assert torch.equal(kept(*rows), never(*rows))              # two rows otherwise, in the last bit, than one
    assert len(graphs.replays) == replays and not graphs.made


def test_taken_out_again_nothing_is_done_and_they_can_be_put_in_place_again(graphs):
    policy = _Policy()
    held = _held(policy.model)
    fast = _with(policy, {**MODULES, **WHOLE}, graphs)
    first = [vars(policy.model.dit)["forward"], vars(policy.model)["sample"]]
    _play(policy, 1)
    assert fast.take_out() is True and fast.take_out() is True
    assert _held(policy.model) == held
    again = _with(policy, {**MODULES, **WHOLE}, graphs)
    replays = len(graphs.replays)
    assert all([one.take_out() for one in first]) and fast.take_out() is True             # each long out: not these
    assert again.on == ["cuda_graphs", "whole_graph"]
    assert vars(policy.model.dit)["forward"].stands and vars(policy.model)["sample"].stands
    policy.seen.clear()
    got = _play(policy, 1)
    assert len(graphs.replays) > replays
    assert all(torch.equal(a, b) for a, b in zip(got, _play(_Policy(), 1)))


def test_a_replay_of_another_thread_ends_before_its_graph_is_let_go_of(graphs, monkeypatch):
    policy = _Policy()
    fast = _with(policy, MODULES, graphs)
    x, seen = torch.ones(1, 4), torch.zeros(1, 4)
    with torch.inference_mode():
        for _ in range(3):
            policy.model.dit(x, seen)
    replaying, go_on, order = threading.Event(), threading.Event(), []
    replay = _kernels.Kernels.replay

    def slow(self) -> None:
        replaying.set()
        go_on.wait(10)
        replay(self)
        order.append("replayed")

    monkeypatch.setattr(_kernels.Kernels, "replay", slow)
    forward = policy.model.dit.forward
    plan = threading.Thread(target=lambda: torch.inference_mode()(forward)(x, seen))
    plan.start()
    assert replaying.wait(10)
    out = threading.Thread(target=lambda: (fast.take_out(), order.append("out")))
    out.start()
    out.join(0.3)
    waited = out.is_alive()
    go_on.set()
    plan.join(10), out.join(10)
    assert waited and order == ["replayed", "out"]


def test_a_call_of_another_thread_that_does_not_end_holds_nobody_and_its_graphs_go_with_it(graphs, monkeypatch):
    policy = _Policy()
    held = _held(policy.model)
    fast = _with(policy, MODULES, graphs)
    x, seen = torch.ones(1, 4), torch.zeros(1, 4)
    with torch.inference_mode():
        want = _Model().dit(x, seen)
        for _ in range(3):
            policy.model.dit(x, seen)
    replaying, go_on, got = threading.Event(), threading.Event(), []
    replay = _kernels.Kernels.replay
    monkeypatch.setattr(_kernels.Kernels, "replay", lambda self: (replaying.set(), go_on.wait(20), replay(self)))
    plan = threading.Thread(target=lambda forward: got.append(torch.inference_mode()(forward)(x, seen)),
                            args=(policy.model.dit.forward,))
    plan.start()
    assert replaying.wait(10)
    vars(policy.model.dit)["forward"].take_out(wait_s=0.05)
    assert _held(policy.model) == held and graphs.made                 # its next act runs with none, this one ends
    assert fast.take_out() is True
    with torch.inference_mode():
        assert torch.equal(policy.model.dit(x, seen), want)
    go_on.set()
    plan.join(20)
    assert torch.equal(got[0], want)
    del plan
    gc.collect()
    assert not graphs.made


@pytest.mark.parametrize("switches", [WHOLE, {**MODULES, **WHOLE}], ids=["another call's", "the same module's too"])
def test_what_the_policys_author_graphs_in_its_own_code_stays(switches, graphs):
    def own(model) -> None:
        cuda_graphs.install(model, ["dit"], capture=graphs.capture, say=lambda line: None)

    policy = _Policy(own)
    mine = vars(policy.model.dit)["forward"]
    fast = _with(policy, switches, graphs)
    _play(policy, 1)
    assert fast.take_out() is True
    assert vars(policy.model.dit)["forward"] is mine and mine.stands and "sample" not in vars(policy.model)
    replays = len(graphs.replays)
    policy.seen.clear()
    got = _play(policy, 1)
    assert len(graphs.replays) > replays
    assert all(torch.equal(a, b) for a, b in zip(got, _play(_Policy(), 1)))


def test_let_go_of_as_its_code_changes_each_is_as_it_was_put_there_and_is_captured_again(graphs):
    """Whatever its calls change is set in _anew(), so none of it is left: an attribute more of its own is told here."""
    def own(model) -> None:
        cuda_graphs.install(model, ["head"], capture=graphs.capture, say=lambda line: None)

    policy = _Policy(own)
    fast = _with(policy, {**MODULES, **WHOLE}, graphs)
    theirs = [vars(policy.model)["sample"], vars(policy.model.dit)["forward"], vars(policy.model.head)["forward"]]
    was = [{name: copy.copy(value) if isinstance(value, (dict, set, list)) else value
            for name, value in vars(one).items()} for one in theirs]
    _play(policy, 1)
    for one in theirs:
        one.eager["a shape"], one.full, one.unkeyed = ("failed", "it read the GPU back"), "tried", 3
        one._spoiled.add("a pool")
    assert graphs.made and theirs[0].tried and theirs[0].captures_s
    assert in_front.forget(5.0) is True
    assert not graphs.made and [vars(one) for one in theirs] == was
    assert in_front.forget(5.0) is False                               # with none to let go of
    assert fast.on == ["cuda_graphs", "whole_graph"] and all(one.stands for one in theirs)
    replays = len(graphs.replays)
    policy.seen.clear()
    got = _play(policy, 1)
    assert len(graphs.replays) > replays
    assert all(torch.equal(a, b) for a, b in zip(got, _play(_Policy(), 1)))


def test_what_was_compiled_of_a_jax_function_without_jax_jit_is_let_go_of_too():
    buffered = xla.Buffered(type("Lowered", (), {"lower": None})(), {})
    buffered.compiled["a signature"] = lambda: "the old code's"
    assert in_front.forget(5.0) is True and buffered.compiled == {} and buffered.take_out() is False


def test_a_policy_with_none_in_place_has_none_taken_out(graphs):
    policy = _Policy()
    held = _held(policy.model)
    fast = _with(policy, {"cuda_graphs": {"on": False, "why": "no faster with it"}}, graphs)
    assert fast.on == [] and fast.take_out() is True and _held(policy.model) == held


def test_a_policy_that_is_no_longer_there_is_not_held_by_its_graphs(graphs):
    policy = _Policy()
    fast = _with(policy, {**MODULES, **WHOLE}, graphs)
    _play(policy, 1)
    model = weakref.ref(policy.model)
    del policy, fast
    gc.collect()
    assert model() is None and not graphs.made


def test_the_whole_graphs_that_a_failed_capture_would_drop_are_the_ones_in_place(graphs):
    policy = _Policy()
    fast = _with(policy, WHOLE, graphs)
    _play(policy, 1)
    mine = vars(policy.model)["sample"]
    assert mine in cuda_graphs._BOUND
    fast.take_out()
    assert mine not in cuda_graphs._BOUND
