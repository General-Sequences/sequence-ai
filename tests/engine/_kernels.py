# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A CUDA graph's stand-in on a machine with no GPU: the kernels cuda_graphs._Graph's own capture ran, run again by each
replay on the same memory. Like a CUDA graph, and unlike a stand-in that calls the module again, it answers a new input
with an earlier one's where the capture read other memory than the graph's buffers, and leaves undone what the call did
in Python.

    capture = _kernels.install(monkeypatch)
    cuda_graphs.install(model, ["sample"], capture=capture, whole=True)
"""
from __future__ import annotations

import contextlib

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from sequence_ai.engine import cuda_graphs


def tensors(value) -> list:
    return [t for t in tree_leaves(value) if isinstance(t, torch.Tensor)]


def memory(t) -> int:
    return t.untyped_storage()._cdata


class Kernels:
    """The graph (torch.cuda.CUDAGraph): each kernel its capture ran, with what it was given and made."""

    def __init__(self) -> None:
        self.ran: list = []

    def replay(self) -> None:
        with torch.inference_mode():
            for func, args, kwargs, out in self.ran:
                for was, now in zip(tensors(out), tensors(func(*args, **kwargs))):
                    if memory(was) != memory(now):                   # a view, or a write in place, is there already
                        was.copy_(now)


def left_behind(graph, model) -> list:
    """What a graph's kernels read that is neither one of its buffers, nor `model`'s weights, nor made by its kernels
    before it is read: memory that no replay writes, which goes on holding what it did as the graph was captured."""
    buffers = [buffer for buffer, _ in cuda_graphs._pairs((graph.args, graph.kwargs), (graph.args, graph.kwargs))]
    known = {memory(t) for t in [*buffers, *model.parameters(), *model.buffers()]}
    found = []
    for func, args, kwargs, out in graph.graph.ran:
        if "lift_fresh" in str(func):                            # a number of its Python's, made a tensor as it ran
            known |= {memory(t) for t in tensors(args)}
        found += [(str(func), t.shape) for t in tensors((args, kwargs)) if memory(t) not in known]
        known |= {memory(t) for t in tensors(out)}
    return found


class _Record(TorchDispatchMode):
    def __init__(self, ran: list) -> None:
        super().__init__()
        self.ran = ran

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self.ran.append((func, args, kwargs or {}, out))
        return out


class _Stream:
    def wait_stream(self, other) -> None:
        """Nothing to wait for."""


def install(monkeypatch):
    """cuda_graphs._Graph on the CPU, torch.cuda's names it captures with replaced; as install's and optimize's
    `capture`, which takes a call given the CPU's tensors, as _Graph alone refuses to."""
    for name, stand_in in {"Stream": _Stream, "current_stream": _Stream, "set_stream": lambda stream: None,
                           "stream": lambda stream: contextlib.nullcontext(), "current_device": lambda: 0,
                           "CUDAGraph": Kernels, "graph": lambda graph, pool=None: _Record(graph.ran),
                           "graph_pool_handle": lambda: "pool"}.items():
        monkeypatch.setattr(torch.cuda, name, stand_in)
    monkeypatch.setattr(cuda_graphs, "_FAILED", [])
    return lambda inner, args, kwargs, pool: cuda_graphs._Graph(inner, args, kwargs, pool)
