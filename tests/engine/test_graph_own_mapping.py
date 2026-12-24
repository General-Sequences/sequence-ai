# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A model handed a mapping of its policy's own class, a wrapper round a dict: a shallow copy of it (copy.copy) wraps the
same dict, so what is written into the copy is written into the policy's own.

Read and never written, or written into, each act's batch is answered as eager mode answers it, and holds the policy's
own tensors after - on a whole call's graph and a module's, a new batch each act or the one batch filled again.

    python -m pytest -q tests/engine/test_graph_own_mapping.py
"""
from __future__ import annotations

from collections.abc import MutableMapping

import pytest

torch = pytest.importorskip("torch")

from sequence_ai.engine import cuda_graphs  # noqa: E402
from tests.engine import _kernels  # noqa: E402


@pytest.fixture
def capture(monkeypatch):
    return _kernels.install(monkeypatch)


class _Batch(MutableMapping):
    """A policy's own batch: a dict wrapped, its fields read as items and as attributes."""

    def __init__(self, fields: dict) -> None:
        self.fields = fields

    def __getitem__(self, name):
        return self.fields[name]

    def __setitem__(self, name, value) -> None:
        self.fields[name] = value

    def __delitem__(self, name) -> None:
        del self.fields[name]

    def __iter__(self):
        return iter(self.fields)

    def __len__(self) -> int:
        return len(self.fields)


class _Head(torch.nn.Module):
    def __init__(self, writes: bool) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.lin, self.writes = torch.nn.Linear(4, 4), writes

    def forward(self, batch):
        assert isinstance(batch, _Batch), "its policy's own class"
        seen = batch["seen"] * 2.0 + 1.0
        if self.writes:
            batch["seen"] = seen
        return torch.tanh(self.lin(seen)) * batch["mask"]


def _acts(capture, one: bool, writes: bool, whole: bool) -> tuple:
    """Six acts of a head graphed - given a batch each, or the one batch filled again: (those answered otherwise than in
    eager mode, those whose batch held other than the policy put there or eager mode leaves, its Graphed, its lines)."""
    model, said = _Head(writes), []
    path = "forward" if whole else ""
    graphed = cuda_graphs.install(model, [path], say=said.append, capture=capture, whole=whole)[path]
    kept, answered, held = _Batch({}), [], []
    with torch.inference_mode():
        for act, value in enumerate((0.0, 0.0, 5.0, -2.0, 0.5, 5.0)):
            seen, mask = torch.full((1, 4), value), torch.ones(1, 4)
            batch = kept if one else _Batch({})
            batch["seen"], batch["mask"] = seen, mask
            eager = _Batch({"seen": seen.clone(), "mask": mask.clone()})
            got, want = model(batch), _Head.forward(model, eager)
            if not cuda_graphs.same(got, want):
                answered.append(act)
            if (not cuda_graphs.same(dict(batch), dict(eager)) or batch["mask"] is not mask
                    or not writes and batch["seen"] is not seen):
                held.append(act)
    return answered, held, graphed, said


@pytest.mark.parametrize("whole", [False, True], ids=["module", "whole"])
@pytest.mark.parametrize("writes", [False, True], ids=["reads", "writes"])
@pytest.mark.parametrize("one", [False, True], ids=["a batch each act", "one batch filled again"])
def test_a_batch_of_the_policys_own_class_is_answered_by_what_it_holds_and_left_the_policys_own(capture, one, writes,
                                                                                                 whole):
    answered, held, graphed, said = _acts(capture, one, writes, whole)
    assert (answered, held) == ([], []), said


@pytest.mark.parametrize("whole", [False, True], ids=["module", "whole"])
@pytest.mark.parametrize("writes", [False, True], ids=["reads", "writes"])
def test_its_graph_is_kept_and_reads_that_batch_alone(capture, writes, whole):
    """Not a must: a graph let go of answers right too, in eager mode; kept, it reads nothing else."""
    _, _, graphed, said = _acts(capture, False, writes, whole)
    assert len(graphed.graphs) == 1, said
    for graph in graphed.graphs.values():
        assert not _kernels.left_behind(graph, graphed.inner.__self__)
