# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What a call reads that it was not given, and is somewhere else at the next act or in the next episode, told by running
it as it is (sequence_ai.engine.outside): each way of keeping something, and each that only looks like one.

    python -m pytest -q tests/engine/test_outside.py
"""
from __future__ import annotations

import gc
import inspect
import sys
from collections import deque

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sequence_ai.engine.outside import Look  # noqa: E402

nn = torch.nn
_COULD = pytest.mark.skipif(not hasattr(torch.compiler, "set_stance"), reason="torch before 2.6 is not looked at")


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(16, 4)
        self.register_buffer("shift", torch.arange(4.0))

    def forward(self, x):
        return torch.tanh(self.lin(x)) + self.shift


class _Model(nn.Module):
    """`act` beside what a policy does around it: as an episode `begins`, `before` each act and `after` it."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.net, self.table, self.held = _Net(), torch.linspace(0, 1, 8), torch.zeros(8)
        self.begins()

    def begins(self) -> None:
        self.kept = None

    def before(self, x) -> tuple:
        return (x,)

    def after(self, answer) -> None:
        """Nothing is kept of it."""

    def answer(self, was, x):
        return self.net(torch.cat([was, x], -1))

    def act(self, x):
        return self.answer(x, x)


def _kind(name: str, **parts) -> type:
    return type(name, (_Model,), parts)


def _queue(length: int, *, own: bool = True, padded: bool = True):
    """The act that goes by the frame of `length` - 1 acts ago: its `own` copy of each, or those it was given."""
    def act(self, x):
        self.kept = deque(maxlen=length) if self.kept is None else self.kept
        frame = x * 1 if own else x
        self.kept.extend([frame] * (length if padded and not self.kept else 1))
        return self.answer(self.kept[0] if len(self.kept) == length else x, x)
    return act


def _mean(self, x):
    self.kept = x if self.kept is None else 0.5 * self.kept + 0.5 * x
    return self.answer(self.kept, x)


def _chunk(self, x):
    if not self.kept:
        self.kept = deque([self.answer(x, x) + i for i in range(3)])
    return self.kept.popleft()


def _its_answers(keeps=lambda answer: answer, returns=lambda kept, answer: answer):
    """The act that goes by its answer of a second ago, once it has them: what it `keeps` of each, and `returns`."""
    def act(self, x):
        self.kept = deque(maxlen=31) if self.kept is None else self.kept
        answer = self.answer(self.kept[0][:1].repeat(8) if len(self.kept) == 31 else x, x)
        self.kept.append(keeps(answer))
        return returns(self.kept[-1], answer)
    return act


def _its_chunks(self, x):
    self.kept = deque(maxlen=31) if self.kept is None else self.kept
    self.kept.append(torch.stack([self.answer(x, x) + i for i in range(4)]))
    return self.kept[-1][0] if len(self.kept) < 31 else (self.kept[-1][0] + self.kept[0][3]) / 2


def _its_dicts(self, x):
    self.kept = deque(maxlen=31) if self.kept is None else self.kept
    answer = {"actions": self.answer(x, x)}
    if len(self.kept) == 31:
        answer["actions"] = answer["actions"] + self.kept[0]["actions"]
    self.kept.append(answer)
    return answer


def _worked_out_as_it_begins(self, x):
    self.kept = x * 2 if self.kept is None else self.kept
    return self.answer(self.kept, x)


def _set(self, x):
    self.kept = x * 3
    return (x,)


def _goes_by_it(self, x):
    return self.answer(self.kept, x)


def _logged(self, x):
    self.kept = [*(self.kept or []), x * 3]
    return self.answer(x, x)


def _brought(self, x):
    torch.from_numpy(np.ones(8, np.float32)).to("meta", non_blocking=True)
    return self.answer(x, x)


SPARSE = {
    "coo": lambda dense: dense.to_sparse(),
    "csr": lambda dense: dense.to_sparse_csr(),
    "csc": lambda dense: dense.to_sparse_csc(),
    "bsr": lambda dense: dense.to_sparse_bsr((2, 2)),
    "bsc": lambda dense: dense.to_sparse_bsc((2, 2)),
}


def _kept_sparse(layout: str):
    """The act that goes by the frame before it, kept as a sparse matrix, which has no memory of its own."""
    def act(self, x):
        was, self.kept = self.kept, SPARSE[layout](torch.diag(x))
        return self.answer(x if was is None else was.to_dense().sum(0), x)
    return act


def _with_a_sparse_one(self, x):
    return x, torch.diag(x).to_sparse()


def _keeps_the_sparse_one(self, x, grid):
    self.kept = deque(maxlen=31) if self.kept is None else self.kept
    self.kept.append(grid)
    return self.answer(self.kept[0].to_dense().sum(0) if len(self.kept) == 31 else x, x)


def _by_a_sparse_table(layout: str):
    table = SPARSE[layout](torch.eye(8))
    return lambda self, x: self.answer(table.to_dense() @ x, x)


def _brought_sparse(self, x):
    torch.eye(8).to_sparse().to("meta", non_blocking=True)
    return self.answer(x, x)


_GIVEN = _queue(31, own=False, padded=False)
KEEP = {
    "its last two frames": _kind("Two", act=_queue(2)),
    "its frames of a second, padded": _kind("Second", act=_queue(31)),
    "its frames of a second, read once it has them": _kind("Later", act=_queue(31, padded=False)),
    "the frames it was given": _kind("Given", act=_GIVEN),
    "a view of the frames it was given": _kind("Views", act=lambda self, x: _GIVEN(self, x[None][0])),
    "a running mean": _kind("Mean", act=_mean),
    "the rest of a chunk": _kind("Chunk", act=_chunk),
    "its answers of a second, read once it has them": _kind("Answers", act=_its_answers()),
    "the same, a view of each returned": _kind("Viewed", act=_its_answers(returns=lambda kept, answer: answer[:])),
    "the same, each kept for no gradient": _kind("Detached", act=_its_answers(lambda answer: answer.detach())),
    "its chunks of a second, a row of each returned": _kind("Chunks", act=_its_chunks),
    "the dicts it returned": _kind("Dicts", act=_its_dicts),
    "what it works out as an episode begins": _kind("Begins", act=_worked_out_as_it_begins),
    "what the policy works out as an episode begins": _kind("Text", act=_goes_by_it, before=lambda self, x: (
        x, setattr(self, "kept", x * 2 if self.kept is None else self.kept))[:1]),
    "what the policy sets on it before each act": _kind("Set", act=_goes_by_it, before=_set),
    "what the policy sets on it, handed on as it is": _kind("Passed", act=lambda self, x: self.kept, before=_set),
    "all it ever made": _kind("Logged", act=_logged),
    "memory of the CPU's that is gone, copied without waiting": _kind("Brought", act=_brought),
    "a sparse matrix of the CPU's that is gone, copied without waiting": _kind("Hauled", act=_brought_sparse),
    **{f"its last frame, as a sparse matrix: {layout}": _kind("Sparse", act=_kept_sparse(layout)) for layout in SPARSE},
    "the sparse matrices it was given": _kind("Grids", act=_keeps_the_sparse_one, before=_with_a_sparse_one),
}


def _sampler(self, x):
    self.steps = torch.linspace(0, 1, 8)
    return self.answer(self.steps * x, x)


def _in_place(self, x):
    self.held.copy_(x)
    return self.answer(self.held * 2, x)


def _by_hand(self, x):
    return self.answer(torch.tensor([0.5] * 8) * x + torch.tensor(3.0), x)


def _once(self, x):
    self.made = getattr(self, "made", None)
    self.made = torch.linspace(0, 1, 8) if self.made is None else self.made
    return self.answer(self.made * x, x)


def _seen(self, x):
    self.last, self.out = x * 3, self.answer(x, x)
    return self.out


def _ring(self, x):
    ring = [x * 3]
    ring.append(ring)
    return self.answer(x, x)


def _keeps_it(self, answer):
    self.kept = [*(self.kept or []), answer]


def _handed(self, x):
    self.kept = deque([x] * 31, maxlen=31) if self.kept is None else self.kept
    self.kept.append(x)
    return self.kept[0], x


def _asks_what_it_takes(self, x):
    return self.net(**{name: torch.cat([x, x], -1) for name in inspect.signature(self.net.forward).parameters})


KEEPS_NOTHING = {
    "nothing": _Model,
    "a table made once, long ago": _kind("Table", act=lambda self, x: self.answer(self.table * x, x)),
    "a table made the first time it is asked for": _kind("Once", act=_once),
    "a sampler's steps, made anew each act": _kind("Sampler", act=_sampler),
    "a cache written in place": _kind("Cache", act=_in_place),
    "Python's numbers": _kind("Numbers", act=_by_hand),
    "its last answer, read by nobody": _kind("Seen", act=_seen),
    "what holds nothing but itself": _kind("Ring", act=_ring),
    "its answers, kept by the policy": _kind("Asked", after=_keeps_it),
    "its answers in a dict, kept by the policy": _kind("Named", after=_keeps_it, act=lambda self, x: {
        "actions": self.answer(x, x)}),
    "rows of its answers, kept by the policy": _kind("Rows", after=_keeps_it, act=lambda self, x: list(
        self.answer(x, x))),
    "what it is given, handed back to a policy that keeps it": _kind("Back", act=lambda self, x: x, after=_keeps_it),
    "the policy's frames, handed to it": _kind("Handed", act=_Model.answer, before=_handed),
    "memory of the CPU's that stays, copied without waiting": _kind("Stays", act=lambda self, x: (
        torch.empty(8, device="meta").copy_(self.held, non_blocking=True), self.answer(x, x))[1]),
    "memory of the CPU's that is gone, waited for": _kind("Waits", act=lambda self, x: (
        torch.from_numpy(np.ones(8, np.float32)).to("meta"), self.answer(x, x))[1]),
    "what its network takes, asked of it": _kind("Asks", act=_asks_what_it_takes),
    "a sparse matrix, handed to it": _kind("Grid", before=_with_a_sparse_one, act=lambda self, x, grid: self.answer(
        grid.to_dense().sum(0), x)),
    **{f"a sparse table made once, long ago: {layout}": _kind("Table", act=_by_a_sparse_table(layout))
       for layout in SPARSE},
}


def _looked_at(made: type, mode, paths=("model.act", "model.net")) -> set:
    model = made()

    def act(first: bool) -> None:
        with mode():
            if first:
                model.begins()
            model.after(model.act(*model.before(torch.ones(8) * 0.3)))

    act(True), act(False)
    look = Look({"model": model}, paths)
    collects = gc.isenabled()
    gc.disable()                                     # what holds nothing but itself stays, but for the look's own
    with look.on():
        for _ in range(2):
            with look.episode():
                for first in (True, False):
                    with look.act():
                        act(first)
    if collects:
        gc.enable()
    assert "act" not in vars(model) and "forward" not in vars(model.net)
    return look.moved()


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode, torch.enable_grad])
@pytest.mark.parametrize("what", KEEP)
def test_a_call_that_goes_by_something_kept_is_told_and_not_the_network_that_is_handed_it(what, mode):
    if what.startswith("a view") and not hasattr(torch._C, "_storage_Use_Count"):
        pytest.skip("this torch, a build with no CUDA, does not count what holds a tensor's memory")
    assert _looked_at(KEEP[what], mode) == {"model.act"}


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode, torch.enable_grad])
@pytest.mark.parametrize("what", KEEPS_NOTHING)
def test_one_that_goes_by_what_it_is_given_and_what_stays_is_not(what, mode):
    assert _looked_at(KEEPS_NOTHING[what], mode) == set()


@_COULD
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_what_the_policy_compiled_in_a_call_does_not_look_like_something_kept(backend):
    class Compiled(_Model):
        def __init__(self) -> None:
            super().__init__()
            self.fast = torch.compile(self.net, backend=backend)

        def act(self, x):
            return self.fast(torch.cat([x, x], -1)) * 2

    assert _looked_at(Compiled, torch.no_grad, ["model.act"]) == set()


@_COULD
def test_what_the_policy_compiled_is_not_compiled_again_for_the_look_and_runs_compiled_after_it():
    """Minutes, on a real model; and torch 2.7 left what it was asked for under a watch as it is written for good."""
    built, ran = [], []

    def backend(graph, inputs):
        built.append(graph)
        return lambda *given: (ran.append(1), graph(*given))[1]

    model = _Model()
    fast = torch.compile(model.net, backend=backend)
    model.act = lambda x: fast(torch.cat([x, x], -1))

    def act():
        with torch.no_grad():
            model.act(torch.ones(8) * 0.3)

    act(), act()
    look = Look({"model": model}, ["model.act"])
    with look.on():
        for _ in range(2):
            with look.episode(), look.act():
                act()
    before = len(ran)
    act()
    assert len(built) == 1 and len(ran) == before + 1


def test_where_what_is_compiled_cannot_be_run_as_it_is_written_nothing_is_looked_at(monkeypatch):
    """Torch before 2.6: a look would leave it uncompiled for good. With nothing compiled, there is nothing to spoil."""
    import torch._dynamo.utils as dynamo

    model = _Model()
    look = Look({"model": model}, ["model.act"])
    monkeypatch.delattr(torch.compiler, "set_stance", raising=False)
    monkeypatch.setitem(dynamo.counters, "frames", {"total": 1, "ok": 1})
    with pytest.raises(RuntimeError, match="cannot run what is compiled as it is written"), look.on():
        raise AssertionError("looked at")
    assert "act" not in vars(model)
    monkeypatch.setitem(dynamo.counters, "frames", {})
    with look.on():
        assert "act" in vars(model)


def test_autocasts_own_copies_of_the_weights_do_not_look_like_something_kept():
    """Kept while the autocast around the act lasts, and by none that is captured (cuda_graphs._live_weights)."""
    class Cast(_Model):
        def begins(self) -> None:
            self.net.requires_grad_(True)

        def act(self, x):
            return self.net(torch.cat([x, x], -1)) + self.net(torch.cat([x, x], -1))

    def cast():
        return torch.autocast("cpu", dtype=torch.bfloat16)

    assert _looked_at(Cast, cast) == set()


def test_a_call_answers_the_same_while_it_is_looked_at_and_raises_what_it_raises():
    model = _Model()
    x = torch.ones(8) * 0.3
    plain = model.act(x)
    look = Look({"model": model}, ["model.act", "model.net", "model.nothing", "nothing"])
    with look.on(), look.episode(), look.act():
        assert torch.equal(model.act(x), plain) and vars(model)["act"] is not None
        with pytest.raises(RuntimeError, match="cannot be multiplied"):
            model.act(torch.ones(3))
        assert torch.equal(model.act(x), plain)                         # and is looked at again after it
    assert "act" not in vars(model) and look.moved() == set()


def test_an_operator_in_calls_watched_one_inside_another_is_looked_at_once():
    """A policy's whole run is watched with the calls in it, and the calls in those: each watch at each operator again
    made an act of a real model take eight times as long."""
    model = _Model()

    def operators(paths, call):
        looked = []

        def count(frame, event, arg):
            if event == "call" and frame.f_code.co_name == "__torch_dispatch__":
                looked.append(str(frame.f_locals["func"]))

        look = Look({"model": model}, paths)
        with look.on(), look.episode(), look.act(), torch.no_grad():
            sys.setprofile(count)
            try:
                call()
            finally:
                sys.setprofile(None)
        return looked

    alone = operators(["model.net"], lambda: model.net(torch.ones(16)))
    assert alone
    # and what each call in another returned is copied for its caller
    assert operators(["model.net", "model.answer", "model.act"], lambda: model.act(torch.ones(8))) == [
        "aten.cat.default", *alone, "aten.clone.default", "aten.clone.default"]


def test_a_call_in_a_mode_of_the_policys_own_is_told_by_what_it_runs_itself():
    """The mode runs another operator in place of the one that reads what is kept: the call in it is told all the same,
    and the one around both, in which nothing reads it, is not."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class Instead(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            return torch.zeros(4) if func is torch.ops.aten.sub.Tensor else func(*args, **(kwargs or {}))

    class Its(_Model):
        def begins(self) -> None:
            self.kept = torch.ones(4) * 2

        def without(self, answer):
            return answer - self.kept

        def act(self, x):
            with Instead():
                return self.without(self.answer(x, x))

    assert _looked_at(Its, torch.no_grad, ["model.act", "model.without"]) == {"model.without"}


def test_one_that_calls_itself_is_looked_at_as_the_one_call_that_it_is():
    """What the outer of the two leaves for the inner is in the one graph of both."""
    class Twice(_Model):
        def act(self, x, deep: bool = True):
            if not deep:
                return self.answer(self.kept, x)
            self.kept = x * 2
            return self.act(x, False)

    assert _looked_at(Twice, torch.no_grad) == set()


def test_a_method_put_there_before_is_there_after():
    model = _Model()
    model.act = own = lambda x: x
    with Look({"model": model}, ["model.net", "model.act"]).on():
        pass
    assert vars(model)["act"] is own
