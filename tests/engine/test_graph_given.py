# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A call that writes into what it is given, graphed: a dict, a list or a model's feature dict it puts an item in, takes
one out of, or a tensor it writes in place, as GR00T's action head puts the features it encoded back into their batch.

Each later input is answered as eager mode answers it, bit for bit, and what the call was given is left as eager mode
leaves it, on a whole call's graph and a module's. A graph captured on what its call's last run left there would be kept
where doing it twice is doing it once, and then answer every input as the first.

    python -m pytest -q tests/engine/test_graph_given.py
"""
from __future__ import annotations

import contextlib

import pytest

torch = pytest.importorskip("torch")

from sequence_ai.engine import cuda_graphs  # noqa: E402
from tests.engine import _kernels  # noqa: E402
from tests.engine.test_cuda_graphs import _Features  # noqa: E402
from tests.engine.test_graph_own_mapping import _Batch  # noqa: E402


@pytest.fixture
def capture(monkeypatch):
    return _kernels.install(monkeypatch)


class _Head(torch.nn.Module):
    """An action head: `write(given)` writes into what it is given and says what to denoise on."""

    def __init__(self, write) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.lin, self.write = torch.nn.Linear(4, 4), write

    def forward(self, given):
        x = self.write(given)
        for _ in range(2):
            x = torch.tanh(self.lin(x)) + x
        return {"actions": x}


class _Attributes(dict):
    """The usual attribute dict: its attributes are its items."""

    def __init__(self, **items) -> None:
        super().__init__(**items)
        self.__dict__ = self


def _back(encode):
    """A write back into a dict: its item encoded in its place."""
    def write(batch):
        batch["seen"] = encode(batch["seen"])
        return batch["seen"]
    return write


def _into_a_dict_within(batch):
    batch["obs"]["seen"] = batch["obs"]["seen"].clamp(-1.0, 1.0)
    return batch["obs"]["seen"]


def _into_a_list(frames):
    frames[0] = frames[0].clamp(-1.0, 1.0)
    return frames[0]


def _appended(frames):
    frames.append(frames[0] * 2.0)
    return frames[-1]


def _taken_out(batch):
    seen = batch.pop("seen")
    batch["encoded"], batch["steps"] = seen.clamp(-1.0, 1.0), 4
    return batch["encoded"]


def _emptied(batch):
    batch["obs"], batch["seen_before"] = {"seen": batch["obs"]["seen"]}, {}       # its mask gone, a dict of nothing put
    return batch["obs"]["seen"]


def _shortened(frames):
    del frames[1:]
    return frames[0]


def _padded(batch):
    if batch["seen"].shape[1] < 4:                            # a prompt shorter than the most a policy takes
        batch["seen"] = torch.nn.functional.pad(batch["seen"], (0, 4 - batch["seen"].shape[1]))
    return batch["seen"]


def _by_attribute(batch):
    batch.seen = batch.seen.clamp(-1.0, 1.0)
    return batch.seen


def _served_as_eager(write, given_of, capture, whole, mode=torch.inference_mode, values=(0.0, 0.5, -7.0, 3.0)):
    """The head graphed, called with each value in turn: its answers and what it leaves held to its own forward's."""
    model, said = _Head(write), []
    path = "forward" if whole else ""
    graphed = cuda_graphs.install(model, [path], say=said.append, capture=capture, whole=whole)[path]
    with mode():
        for value in values:
            served, eager = given_of(value), given_of(value)
            assert cuda_graphs.same(model(served), _Head.forward(model, eager)), (value, said)
            assert cuda_graphs.same(served, eager), (value, said)
    for graph in graphed.graphs.values():
        assert not _kernels.left_behind(graph, model)
    return graphed, said


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("write, given_of", [
    (_back(lambda seen: seen * 2.0 + 1.0), lambda v: {"seen": torch.full((1, 4), v), "mask": torch.ones(1, 4)}),
    (_back(lambda seen: seen.clamp(-1.0, 1.0)), lambda v: {"seen": torch.full((1, 4), v), "mask": torch.ones(1, 4)}),
    (_back(lambda seen: seen.clamp(-1.0, 1.0)), lambda v: _Features(seen=torch.full((1, 4), v))),
    (_into_a_dict_within, lambda v: {"obs": {"seen": torch.full((1, 4), v)}}),
    (_into_a_list, lambda v: [torch.full((1, 4), v), torch.ones(1, 4)]),
    (_appended, lambda v: [torch.full((1, 4), v)]),
    (_taken_out, lambda v: {"seen": torch.full((1, 4), v), "mask": torch.ones(1, 4)}),
    (_emptied, lambda v: {"obs": {"seen": torch.full((1, 4), v), "mask": torch.ones(1, 4)}}),
    (_shortened, lambda v: [torch.full((1, 4), v), torch.ones(1, 4)]),
    (_padded, lambda v: {"seen": torch.full((1, 3), v)}),
    (lambda batch: batch.seen.clamp(-1.0, 1.0), lambda v: _Attributes(seen=torch.full((1, 4), v))),
    (_by_attribute, lambda v: _Attributes(seen=torch.full((1, 4), v))),
], ids=["encoded", "clamped", "feature dict", "dict within", "list item", "appended", "taken out", "emptied",
        "shortened", "padded", "attributes read", "attributes"])
def test_a_call_that_writes_into_what_it_is_given_is_answered_and_leaves_it_as_in_eager_mode(capture, write, given_of,
                                                                                             whole):
    graphed, said = _served_as_eager(write, given_of, capture, whole)
    assert graphed.report()["shapes"] == 1 and graphed.report()["eager"] == [], said


@pytest.mark.parametrize("answers", [_Batch, lambda items: _Attributes(**items)], ids=["a dict wrapped", "attributes"])
def test_an_answer_in_a_mapping_of_the_models_own_class_is_each_inputs_own(capture, answers):
    model = _Head(lambda batch: batch["seen"].clamp(-1.0, 1.0))
    model.forward = lambda batch: answers(_Head.forward(model, batch))
    graphed = cuda_graphs.install(model, [""], say=lambda line: None, capture=capture)[""]
    with torch.inference_mode():
        for value in (0.0, 0.5, -7.0):
            batch = {"seen": torch.full((1, 4), value)}
            assert cuda_graphs.same(model(batch), _Head.forward(model, batch)), value
    assert graphed.report()["shapes"] == 1 and graphed.report()["eager"] == []


def test_a_mapping_that_holds_a_tensor_beside_its_items_is_answered_in_eager_mode(capture):
    """Its copy, which a graph would be captured on, holds that tensor of the call it was captured on for good."""
    class Beside(dict):
        """A batch with its mask on it, no item of it."""

    def write(batch):
        return batch["seen"] * batch.mask

    model, said = _Head(write), []
    graphed = cuda_graphs.install(model, [""], say=said.append, capture=capture)[""]
    with torch.inference_mode():
        for value in (0.0, 0.5, -7.0):
            batch = Beside(seen=torch.ones(1, 4))
            batch.mask = torch.full((1, 4), value)
            assert cuda_graphs.same(model(batch), _Head.forward(model, batch)), value
    assert not graphed.graphs and len(said) == 1 and "its Beside holds a tensor that is none of its items" in said[0]


def _in_place_beside(batch):
    batch["seen"].clamp_(-1.0, 1.0)
    return batch["raw"]


def _into_the_other(batch):
    batch["seen"]["x"] = batch["seen"]["x"].clamp(-1.0, 1.0)
    return batch["raw"]["x"]


def _twice(value):
    seen = torch.full((1, 4), value)
    return {"seen": seen, "raw": seen}


def _a_view(value):
    frames = torch.full((2, 4), value)
    return {"seen": frames[1:], "raw": frames[-1:]}


def _one_dict_twice(value):
    seen = {"x": torch.full((1, 4), value)}
    return {"seen": seen, "raw": seen}


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("write, twice, apart", [
    (_in_place_beside, _twice, lambda v: {"seen": torch.full((1, 4), v), "raw": torch.full((1, 4), v)}),
    (_in_place_beside, _a_view, lambda v: {"seen": torch.full((1, 4), v), "raw": torch.full((1, 4), v)}),
    (_into_the_other, _one_dict_twice, lambda v: {"seen": {"x": torch.full((1, 4), v)},
                                                 "raw": {"x": torch.full((1, 4), v)}}),
], ids=["one tensor", "a view", "one dict"])
def test_what_is_written_at_one_of_two_places_that_hold_the_same_is_read_at_the_other(capture, write, twice, apart,
                                                                                       whole):
    """Captured on zeros, which the clamp leaves as they were. One given twice is answered in eager mode; two that hold
    the same values, the same shape, by the graph."""
    runs = []

    def counted(batch):
        runs.append(1)
        return write(batch)

    graphed, said = _served_as_eager(counted, lambda v: (twice if v != 3.0 else apart)(v), capture, whole)
    assert graphed.report()["shapes"] == 1 and graphed.report()["eager"] == [], said
    model, before = graphed.inner.__self__, len(runs)
    with torch.inference_mode():
        model(twice(5.0))
        assert len(runs) == before + 1                        # run in eager mode
        model(apart(5.0))
        assert len(runs) == before + 1                        # replayed


def test_a_batch_in_another_order_is_captured_for_itself(capture):
    """A model may read its batch in its order - its cameras, one after another."""
    def write(batch):
        return torch.cumsum(torch.cat(list(batch.values())), 0)[:1]

    graphed, said = _served_as_eager(write, lambda v: {"a": torch.full((1, 4), v), "b": torch.ones(1, 4)} if v < 1.0
                                     else {"b": torch.ones(1, 4), "a": torch.full((1, 4), v)}, capture, False)
    assert graphed.report()["shapes"] == 2 and graphed.report()["eager"] == [], said
    key = cuda_graphs.signature
    assert key((), {"a": 1, "b": 2}) == key((), {"b": 2, "a": 1})          # by name, whichever order it is called in


def test_what_a_call_leaves_alone_stays_its_callers_own(capture):
    model = _Head(_back(lambda seen: seen + 1.0))
    cuda_graphs.install(model, [""], say=lambda line: None, capture=capture)
    with torch.inference_mode():
        for value in (0.0, 2.0):
            batch = {"seen": torch.full((1, 4), value), "mask": torch.ones(1, 4)}
            mask = batch["mask"]
            model(batch)
            assert batch["mask"] is mask and torch.equal(batch["seen"], torch.full((1, 4), value + 1.0))


def _scaled(x):
    return x.mul_(2.0)


def _in_painted(x):
    x[:, 0] = 7.0                                             # a plan's first steps, held to the ones already sent
    return x


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("mode", [contextlib.nullcontext, torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize("write", [_scaled, _in_painted, lambda x: x.clamp_(-1.0, 1.0)],
                         ids=["scaled", "in-painted", "clamped"])
def test_a_tensor_the_call_writes_in_place_is_its_callers_written_too(capture, write, mode, whole):
    """Captured on zeros, which some writes leave as they were: the caller's own tensor holds after each replay what
    eager mode writes there."""
    graphed, said = _served_as_eager(write, lambda v: torch.full((1, 4), v), capture, whole, mode)
    assert graphed.report()["shapes"] == 1 and graphed.report()["eager"] == [], said


def test_a_graph_that_leaves_something_else_there_is_never_kept(capture):
    """The same answer, but not the batch eager mode leaves: judged as an answer that differs."""
    def forgets(inner, args, kwargs, pool):
        graph = capture(inner, args, kwargs, pool)
        graph.left = cuda_graphs._own((graph.args, graph.kwargs))
        return graph

    model = _Head(_back(lambda seen: seen + 1.0))
    graphed = cuda_graphs.install(model, [""], say=lambda line: None, capture=forgets)[""]
    model({"seen": torch.zeros(1, 4)})
    assert not graphed.graphs and [kind for kind, _ in graphed.report()["eager"]] == ["differs"]


@pytest.mark.parametrize("whole", [False, True])
def test_a_call_that_leaves_there_what_no_graph_can_runs_in_eager_mode(capture, whole):
    class Cache:
        """A model's own cache of what it saw."""

    def write(batch):
        batch["cache"] = Cache()
        return batch["seen"]

    model, said = _Head(write), []
    path = "forward" if whole else ""
    graphed = cuda_graphs.install(model, [path], say=said.append, capture=capture, whole=whole)[path]
    for value in (0.0, 3.0):
        batch = {"seen": torch.full((1, 4), value)}
        assert cuda_graphs.same(model(batch), _Head.forward(model, {"seen": torch.full((1, 4), value)}))
        assert isinstance(batch["cache"], Cache)
    assert not graphed.graphs and said == [
        f"cuda graphs: {path} runs in eager mode for one of its shapes: its capture failed (TypeError: it leaves a "
        "Cache in what it is given, which a graph cannot return)"]


def test_what_cannot_be_copied_is_never_captured_and_its_call_is_answered(capture):
    class Sealed(dict):
        def __copy__(self):
            raise RuntimeError("one batch, one owner")

    model, said = _Head(lambda batch: batch["seen"]), []
    graphed = cuda_graphs.install(model, [""], say=said.append, capture=capture)[""]
    for value in (0.0, 3.0):
        batch = Sealed(seen=torch.full((1, 4), value))
        assert cuda_graphs.same(model(batch), _Head.forward(model, batch))
    assert not graphed.graphs and len(said) == 1 and "one batch, one owner" in said[0]


def test_a_read_of_the_gpu_back_between_two_writes_leaves_its_caller_what_eager_mode_does(capture, monkeypatch):
    """The checks run a new shape under torch's sync check first, stopped at the read with the first write made: what
    the caller gave is written by the whole run that answers it alone - never left half done, nor encoded twice."""
    from tests.engine.test_graph_syncs import _syncs_checked

    def write(batch):
        batch["seen"] = batch["seen"] * 2.0 + 1.0
        batch["mask"].mul_(3.0)
        batch["most"] = batch["seen"] * batch["seen"].max().item()
        batch.pop("prompt")
        return batch["most"]

    def given():
        return {"seen": torch.full((1, 4), 0.5), "mask": torch.ones(1, 4), "prompt": "pick up the cup"}

    monkeypatch.setattr(cuda_graphs, "SYNC_CHECK", True)
    monkeypatch.setattr(cuda_graphs, "_sync_checked", _syncs_checked)
    for whole in (False, True):
        model, batch, eager = _Head(write), given(), given()
        path = "forward" if whole else ""
        graphed = cuda_graphs.install(model, [path], say=lambda line: None, capture=capture, whole=whole)[path]
        mask = batch["mask"]
        with torch.inference_mode():
            assert cuda_graphs.same((model(batch), batch), (_Head.forward(model, eager), eager))
        assert batch["mask"] is mask and [kind for kind, _ in graphed.report()["eager"]] == ["syncs"]
