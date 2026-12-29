# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What a call into a model reads that it was not given, told in eager mode, before a CUDA graph of it is captured
(sequence_ai.engine.optimize, which leaves no graph on a call that this says keeps something).

A graph reads every tensor where it was as the graph was captured. What the call is given is copied there before each
replay (cuda_graphs), and the model's weights, a table it made once and a cache it writes in place stay where they are.
What else a call reads is somewhere else at the next act, or in the next episode: the frames that a policy keeps of its
last acts, an instruction's features worked out as an episode begins, a condition set on the model before the call. A
graph would go on answering by the old ones - or read memory that was given back since, which ends the process ("an
illegal memory access was encountered").

    look = Look(names, ["policy.model.sample_actions"])
    with look.on():
        for _ in range(2):                          # two episodes, of two acts each
            with look.episode():
                for _ in range(2):
                    with look.act():
                        policy(observation)
    look.moved()                                    # {"policy.model.sample_actions"}, or none

A call is named where, in the second episode, an operator in it reads memory that the call neither was given nor made
and that none read in the first, or that the call then returns; or where something it made, or kept of what it was
given, is still there once the next act is over. Its caller is handed a copy of what it returned, as a graph hands one,
so what is there then is kept by the call and not by a policy that queues the actions of a chunk.

WHY not by its answers: on a sample of one observation, over and over, what was kept is what is kept now, and two that
differ may be answered alike too (an action rounded off). And to compare them a graph is replayed, which is what may end
the process.
WHY two episodes: what is made as one begins is the same for all its acts, and other memory in the next. WHY two acts: a
policy that empties what it keeps as an episode begins reads none of it at the first.
WHY what is still there an act later: a policy that goes by the frame of a second ago reads one only once it has a
second of them. Still there at the end of its own act says nothing: a sampler makes its timesteps anew each act, and
leaves the last ones where they are until then.
"""
from __future__ import annotations

import functools
import gc
import sys
import threading
from contextlib import contextmanager, nullcontext
from typing import Any, Iterable, Iterator

from . import cuda_graphs as graphs

__all__ = ["Look"]


class Look:
    """The calls at `paths` - a module's, or a method's of one, by their names in `inst`, as cuda_graphs.install takes
    them - watched while a policy runs (`on`), an act at a time within an episode at a time. A path that names neither
    is not watched, and neither is a call that no graph is ever captured for (cuda_graphs.signature)."""

    def __init__(self, inst: Any, paths: Iterable[str]) -> None:
        self._inst, self._calls = inst, {path: _Watched() for path in paths}

    @contextmanager
    def on(self) -> Iterator[None]:
        """Each call with its watch in front of it, and as it was after; what the policy compiled run as it is written,
        meanwhile (_as_written)."""
        placed = []
        try:
            for path, call in self._calls.items():
                try:
                    module, method = graphs._target(self._inst, path)
                except (LookupError, TypeError):
                    continue
                placed.append((module, method, vars(module).get(method, graphs._NONE)))
                call.inner = getattr(module, method)
                call.__wrapped__ = call.inner        # what it takes, for a model that asks (inspect.signature)
                setattr(module, method, call)
            with _as_written():
                yield
        finally:
            for module, method, before in reversed(placed):
                if before is graphs._NONE:
                    delattr(module, method)
                else:
                    setattr(module, method, before)

    @contextmanager
    def episode(self) -> Iterator[None]:
        """An episode of the policy's, its acts played in it: what they read is told from what those before it did."""
        for call in self._calls.values():
            call.read.append({})
            call.made, call.stays = {}, False
        yield

    @contextmanager
    def act(self) -> Iterator[None]:
        """An act of it: once it is over, what the calls made in the act before it, and is there yet, is kept."""
        before = {path: call.made for path, call in self._calls.items()}
        for call in self._calls.values():
            call.made = {}
        yield
        if any(_there(made) for made in before.values()):
            gc.collect()                              # what is held by nothing but itself is kept by nobody
        for path, made in before.items():
            self._calls[path].stays |= bool(_there(made))

    def moved(self) -> set[str]:
        """The paths of the calls that read, in the last episode, what is not there for a graph of them to read at every
        act (the module's notes)."""
        out = set()
        for path, call in self._calls.items():
            *had, last = call.read or [{}]
            seen = set().union(*had)
            if call.stays or had and any(memory not in seen for memory in last):
                out.add(path)
        return out


class _Watched:
    """One call, run as it is, with what its operators read noted: an instance attribute in front of its module's
    forward, or of a method of it, as a cuda_graphs.Graphed is."""

    def __init__(self) -> None:
        self.inner: Any = None
        self.read: list[dict] = []          # an episode's each: the memory it read from outside itself
        self.made: dict = {}                # the memory it made in this act
        self.stays = False                  # whether what it made in one act of this episode was there after the next
        self._running = threading.local()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        import torch

        if getattr(self._running, "on", False) or graphs.signature(args, kwargs) is None:
            return self.inner(*args, **kwargs)       # called by itself again, all in the one graph; or never graphed
        given = list(_tensors((args, kwargs)))
        reads = _Reads({memory._cdata for memory in _memories(given)})
        held = [_holds(tensor) for tensor in given]
        self._running.on = True
        try:
            with graphs._live_weights(), _told(reads):   # autocast keeps no copy of a weight, as in a capture
                out = self.inner(*args, **kwargs)
        finally:
            self._running.on = False
        reads.note(_at(out))                         # handed on as it was: nothing in the call need have read it
        with torch.no_grad():                        # nor is anything held on for a gradient's sake
            copied = graphs._clone(out)
        out = out if copied is None else copied          # no graph is kept of one that returns what cannot be copied
        holds = [_holds(tensor) for tensor in given]     # counted as before it: a loop of another form holds one more
        for memory in _memories([given[i] for i, had in enumerate(held) if holds[i] > had]):
            reads.made[memory._cdata] = _weakly(memory)              # held by more than its caller from now on
        self.read[-1].update(reads.outside)
        self.made.update(reads.made)
        return out


class _Reads:
    """What the operators of one call read that is neither `given` to it nor made by one before (`outside`), and what
    they made (`made`): each memory by where it is, held weakly."""

    def __init__(self, given: set) -> None:
        self.given, self.outside, self.made = given, {}, {}

    def note(self, read: list) -> None:
        for at, memory in read:
            if at not in self.given and at not in self.made and at not in self.outside:
                self.outside[at] = _weakly(memory)

    def make(self, made: list) -> None:
        for at, memory in made:                      # written in place, or seen another way: the memory it was
            if at not in self.given and at not in self.outside and at not in self.made:
                self.made[at] = _weakly(memory)


@contextmanager
def _told(reads: _Reads) -> Iterator[None]:
    """`reads` told of every operator this thread runs meanwhile, by the watch of the call this one is made in, where
    there is one.
    WHY one watch for them all: an act is thousands of operators, in calls four deep, and with a watch for each call
    every operator goes through them all, one after another."""
    from torch.utils._python_dispatch import _get_current_dispatch_mode

    watch = _get_current_dispatch_mode()             # not one of another's in between, which may change what is run
    if isinstance(watch, _watch()):
        watch.calls.append(reads)
        try:
            yield
        finally:
            watch.calls.pop()
    else:
        with _watch()([reads]):
            yield


def _watch() -> type:
    """The class of a watch, made once torch is there: this module is imported where it may not be."""
    global _WATCH
    if _WATCH is None:
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode

        lifted = {torch.ops.aten.lift.default, torch.ops.aten.lift_fresh.default}
        into = torch.ops.aten.copy_.default

        class Watch(TorchDispatchMode):
            """While on, in its thread: each operator's memory told to the `calls` it is made in."""

            def __init__(self, calls: list) -> None:
                super().__init__()
                self.calls = calls

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                read = _at((args, kwargs))
                for call in self.calls:
                    # a tensor of Python's numbers is made there and then
                    call.make(read) if func in lifted else call.note(read)
                out = func(*args, **kwargs)
                made, brought = _at(out), []
                if _goes_on(func, args, kwargs):
                    # brought over from the CPU, and a graph brings it again from there: memory that is gone, where the
                    # call made it for that alone (a copy that is waited for is never captured: cuda_graphs, "syncs")
                    its = args[1] if func is into else args[0]
                    brought = _at(its) if its.device.type == "cpu" != out.device.type else []
                for call in self.calls:
                    call.make(made)
                    for at, memory in brought:
                        call.outside.setdefault(at, _weakly(memory))
                return out

        _WATCH = Watch
    return _WATCH


_WATCH: Any = None


def _at(value: Any) -> list:
    """The memory of each tensor in nested containers, with where it is."""
    return [(memory._cdata, memory) for memory in _memories(value)]


def _tensors(value: Any) -> Iterator[Any]:
    """Each tensor in nested containers."""
    import torch

    return (leaf for leaf in graphs._leaves(value) if isinstance(leaf, torch.Tensor))


def _memories(value: Any) -> Iterator[Any]:
    """The storage of each; a sparse one's, of the tensors that it is made of."""
    return (one.untyped_storage() for tensor in _tensors(value) for one in _stored(tensor))


def _stored(tensor: Any) -> tuple:
    """The tensors that hold what one does: itself, but for a sparse one, which has no storage of its own."""
    import torch

    if tensor.layout is torch.strided:
        return (tensor,)
    if tensor.layout is torch.sparse_coo:
        return tensor._indices(), tensor._values()
    if tensor.layout in (torch.sparse_csr, torch.sparse_bsr):
        return tensor.crow_indices(), tensor.col_indices(), tensor.values()
    if tensor.layout in (torch.sparse_csc, torch.sparse_bsc):
        return tensor.ccol_indices(), tensor.row_indices(), tensor.values()
    return (tensor,)


def _holds(tensor: Any) -> int:
    """How much holds a tensor, or, as a view of it does, its memory."""
    import torch

    views = getattr(torch._C, "_storage_Use_Count", None)         # every build with CUDA from 2.1, and any from 2.9
    return sys.getrefcount(tensor) + sum(views(memory._cdata) for memory in _memories(tensor) if views)


@contextmanager
def _as_written() -> Iterator[None]:
    """Every function torch.compile compiled run as it is written, and as it was compiled after. RuntimeError where that
    cannot be told of torch, before its 2.6, and something is compiled.
    WHY: one that is called under a watch as `_watch` is, torch 2.7 marks to be skipped for good, never to run compiled
    again in this process, and torch 2.4 compiles anew at every call."""
    import torch

    stance = getattr(getattr(torch, "compiler", None), "set_stance", None)
    dynamo = sys.modules.get("torch._dynamo.utils")
    if stance is None and dynamo is not None and dynamo.counters["frames"]:
        raise RuntimeError(f"torch {torch.__version__} cannot run what is compiled as it is written")
    with stance("force_eager") if stance is not None else nullcontext():
        yield


@functools.lru_cache(maxsize=None)
def _asked_at(func: Any) -> int:
    """Where an operator is asked not to wait for its copy, among its arguments; past any for one that never is."""
    names = [argument.name for argument in getattr(getattr(func, "_schema", None), "arguments", ())]
    return names.index("non_blocking") if "non_blocking" in names else sys.maxsize


def _goes_on(func: Any, args: tuple, kwargs: dict) -> bool:
    """Whether an operator copies a tensor and goes on before the copy is made."""
    at = _asked_at(func)
    return at < sys.maxsize and bool(kwargs.get("non_blocking", args[at] if at < len(args) else False))


def _weakly(memory: Any) -> Any:
    """A storage held by its place alone: no other is there while this is held, and its data is given back all the
    same."""
    from torch.multiprocessing.reductions import StorageWeakRef

    return StorageWeakRef(memory)


def _there(made: dict) -> bool:
    return any(not memory.expired() for memory in made.values())
