# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A torch module that a model calls many times with the same shapes (a diffusion or flow model's denoiser), replayed
from CUDA graphs captured from its own eager kernels, so the model runs faster and its outputs are exactly the same.

    from sequence_ai.engine import cuda_graphs

    cuda_graphs.install(model, ["action_head.denoiser"])    # model.action_head.denoiser, graphed in place
    model(observation)                                       # a new shape: run in eager mode, captured, checked
    model(observation)                                       # replayed; the first other one, checked once more

In one sentence: count, over a few of the model's runs, the calls each of its modules gets (Census) → a module called
more than once per run with the same shapes each time is a candidate, the outermost and slowest first
(Census.candidates) → each has its calls intercepted in place (install) by a Graphed, which runs a shape it has not seen
in eager mode, then captures those kernels into a graph and replays it on the same inputs: the graph is kept only when
its output is the same, byte for byte, never when the capture fails or differs (that shape then runs in eager mode
permanently, reported once) → on replay, a kept graph copies its inputs into its own buffers and its output out → the
first call whose input differs from the one it was captured on runs in eager mode too, and the graph is held to that
answer once more (Graphed._prove).

A whole call can be graphed the same way (install(..., whole=True)): the outermost method of a module that a run calls
(Calls), a model's forward or a method such as `sample_actions`, its denoising loop and the noise it draws included,
replayed as one graph. Its random draws come from the GPU's generator itself, as eager mode's do (Graphed's `bound`),
so it is kept only when, replayed from the random state its eager run began with, it returns the same output and leaves
the generator where eager mode left it.

WHY captured from its own kernels, never compiled: a graph replays the same kernels that eager mode ran, so its outputs
are eager mode's; torch.compile's fusion changes the order of the arithmetic and so the outputs (GR00T N1.7 on an L4:
inductor 1.45x faster, its outputs 0.0051 apart on average), and its own graph mode did not help (1.00x). Measured on
that model and GPU: its DiT captured this way, 224 -> 146 ms an act, the same outputs on inputs it was not captured on;
torch.compile(backend="cudagraphs") 225 ms.
WHY every new shape is checked against eager mode where it is captured: a graph is correct for the inputs it was
captured on, and may not be for others; and a shape first seen while serving (a new prompt's length, another batch size)
was never checked before.
WHY checked again on the first input that differs: replayed on the one it was captured on, a graph that does not read
its input again answers as eager mode does - one that reads what a model worked out from it and keeps (`if self.kv is
None: self.kv = ...`, taken away before each act), or what its call left in a dict - and then answers every other input
as that one. WHY for each tensor of its input the first time that one differs, those of a call together: a robot's
cameras change while its arm is still, and within an act a denoiser is handed another action at each step and the same
condition, which the next act changes. The tensors that have not are compared at each call given others than the last,
which waits for the GPU once; when all have, nothing is.
WHY the GPU's generator is swapped for a clone of its state while a capture runs, and restored afterwards: a capture
that failed left the generator unusable for the rest of the process (restoring its state's bytes did not help), and a
model draws its noise from it. The clone absorbs whatever the capture does; the generator itself is unchanged, so a
failed shape costs nothing but its graph. (torch 2.9 on an L4: after a failed capture, torch.cuda.set_rng_state and then
torch.randn raised "Offset increment outside graph capture encountered unexpectedly"; with the swap, the draws after a
failed capture were those with no capture.) torch before 2.4 has no way to swap it (graphsafe_set_state), and captures
nothing.
WHY the module stays where it is in the model, the same object of the same class, with only its forward replaced: a
model may check what it holds before it runs, and a module put in its place fails that check
(`assert isinstance(self.dit, ...)`); and a wrapper holding the module would change its state_dict's keys and keep its
hooks out of replayed calls.
WHY a whole call is captured twice, first on a clone of the generator and then on the generator itself: a graph replays
the random draws it captured from the generator's state it was captured on. Captured on a clone, its replays would draw
from that clone, which no later seed reaches, and never answer as eager mode does; captured on the generator itself, a
capture that failed would leave the generator unusable. The first capture finds out whether the call can be captured at
no risk; the second, of a call that just captured, is the one kept. Should it fail all the same, the generator is given
a clone of its state, and every whole graph drawing from the old one is dropped.
WHY a call inside another graph's capture runs in eager mode: a whole call's capture records the kernels of the modules
it calls, and a module graph replayed inside it would be a graph within a graph. So does a call made while the policy
captures a graph of its own on the current stream (torch.cuda.graph, the first time it sees a shape), which no Graphed
began and so is asked of torch: its kernels are the policy's graph's, a graph replayed there would be one within it, and
a capture begun there would first synchronize the device (torch.cuda.graph does), which CUDA refuses while a capture is
under way.
WHY a capture keeps autocast from caching its casts: under torch.autocast, a float32 weight that requires gradients is
cast once and the copy kept until the outermost autocast exits, which frees it, also under torch.no_grad (and, before
torch 2.11, under torch.inference_mode). A graph that read those copies would later read memory that holds something
else, and the check at its capture cannot tell, because the copies still exist then. Without the cache, the graph casts
the weights themselves on every replay, which costs time. Measured on an L4 with torch 2.7.1, on a small float32 model
under torch.no_grad and bfloat16 autocast: with the copies captured, 20 of 20 new inputs were answered wrongly; without
them, none, at 1.41 ms an act instead of 1.10 (eager mode: 2.86).
WHY a failed capture is cleaned up after (_recording): where a capture fails, torch raises before it goes back to the
stream the process was on, and torch 2.12 and earlier before its allocator stops recording. Measured on an L4, after one
capture that failed (a module whose code reads a value back): the process stayed on the capture's stream (torch 2.7.1 to
2.14); with torch 2.7.1, torch.cuda.empty_cache() raised "captures_underway.empty() INTERNAL ASSERT FAILED" and nothing
could be captured again; with 2.8, 2.10 and 2.11, it gave back nothing, and an allocation that needed the cached memory
ran out of memory. With the cleanup, only that shape runs in eager mode, and the memory is given back. torch 2.11 and
2.12 also record pinned memory, which Python cannot end: they go on asking the graph that failed whether its capture is
under way, so it is kept (_FAILED), and they refuse its pool, which is not used again (Graphed's `_spoiled`).
WHY a graph shares the memory of its module's kept graphs alone (_pool): torch refuses to capture into a pool whose
graphs are gone while anything still holds memory in it ("use_count > 0 INTERNAL ASSERT FAILED"), and a whole call is
captured twice, the first graph dropped before the second. Measured on an L4 on small float32 policies: sharing the
first one's pool, the second capture failed in each of 3 workers of a policy whose check had kept its whole call (torch
2.7.1), and in the check of one whose model runs its loop in one call, which kept nothing (2.7.1, 2.8, 2.10 and 2.11).
With a pool of its own it was kept, and an act took 0.9 ms in place of 2.5 to 3.6.
WHY nothing that runs on the CPU is graphed: a graph replays the GPU's kernels alone, so what a call computes on the CPU
is not computed again, and each replay would answer a new input with what it answered as it was captured. Neither the
check at its capture nor one on examples that do not change can tell: on a machine with a GPU, a camera frame's resize
on the CPU, called twice a run on frames of zeros, was kept - the same outputs, bit for bit, on 8 runs - and then
answered every frame as it had the zeros. So a module or a method that computes nothing on the GPU is no candidate
(_computes), a call given a tensor on the CPU is never captured (_Graph.refuses), and a capture that torch says recorded
nothing is never kept (NoKernels): each runs in eager mode.
WHY a graph is captured on a copy of what its call was given, taken before its eager run, and each run of the capture
has containers of its own (_own): a call may write into what it is given - GR00T's action head puts the features it
encoded back into their batch. Captured on what its last run left there, a graph encodes them twice and differs; and
where twice is as once (a clamp, a padding), it answers alike, is kept, and never reads its input again. So a replay
writes there what the call does (_leave), and the checks compare that with eager mode's too. Such a call given one
memory at two places reads at one what it writes at the other, which a graph's own buffers are not: eager mode answers.

Standard library and torch only; torch is imported where it is used, so importing this costs nothing.
"""
from __future__ import annotations

import copy
import functools
import inspect
import os
import re
import sys
import threading
import time
import types
import warnings
import weakref
from collections import defaultdict
from collections.abc import Mapping, MutableMapping
from contextlib import contextmanager, suppress
from itertools import zip_longest
from typing import Any, Callable, Iterator, NamedTuple, Optional

from . import in_front

NOT_A_TENSOR = (bool, int, float, str, type(None))
# Whether wrapped modules replay their graphs: set it False to time the same model in eager mode, True otherwise.
ACTIVE = True
# Where a policy's author reads what keeps a module from being captured, and how to write it so it can be: said after
# a module that reads the GPU back to the CPU (WHY_EAGER's "syncs"), so the line naming the cause also names the fix.
CHECKLIST = "https://generalsequences.com/docs/policy/#cuda-graph-checklist"
# Whether each new shape's first call runs under torch's sync check before it is captured (Graphed._eagerly): while
# optimize()'s checks run, in a process of their own - the check is the process's, and a policy thread of its own that
# reads the GPU back meanwhile would raise too.
SYNC_CHECK = False
# The new shapes one call judges at the most, graphed or not: a capture costs its call time, and a shape holds GPU
# memory or an entry of `eager` as long as the process runs. 8, torch.compile's own recompile_limit for a function.
MOST_GRAPHS = 8
# Why a shape runs in eager mode, by kind: the text of its line (Graphed._eager), with its capture's error filled in.
WHY_EAGER = {"torch": "{}", "failed": "its capture failed ({})",
             "syncs": "it reads a value on the GPU back to the CPU at {}, which a CUDA graph cannot capture - see "
                      + CHECKLIST,
             "unreturnable": "its output is of a type a graph cannot return",
             "differs": "its graph's output differed from eager mode's",
             "stale": "its graph's output differed from eager mode's on another input than the one it was captured on",
             "blind": "it is given no tensor, so nothing would tell its graph that what it reads has changed",
             "memory": "the GPU has no memory for the eager run its graph is checked against ({})",
             "cpu": "it is given a tensor on the CPU, and a graph replays the GPU's work alone",
             "idle": "it runs nothing on the GPU for a graph to replay",
             "dropped": "a later capture on the generator failed, and the graphs drawing from it went with it",
             "full": "it keeps {} graphs already, the most one call keeps",
             "tried": "it saw {} shapes already, graphed or not, the most one call takes"}
# A thread's calls while one Graphed captures: run in eager mode, its own capture recording their kernels.
_LOCAL = threading.local()
# The graphs whose captures failed (_recording), kept for as long as the process runs (module notes).
_FAILED: list = []
# The whole graphs (Graphed's `bound`) whose replays draw from the GPU's generator's state: dropped together should a
# capture on that state fail (_drop_bound).
_BOUND: "weakref.WeakSet" = weakref.WeakSet()


def _capturing() -> bool:
    return getattr(_LOCAL, "depth", 0) > 0


def _stream_capturing() -> bool:
    """Whether a capture is under way on the current stream, whoever began it - a Graphed, or the policy itself. Asked
    only with a CUDA GPU (Graphed's and Census' `_cuda`): torch built without CUDA raises when asked."""
    import torch

    return torch.cuda.is_current_stream_capturing()



def _signature(value):
    """What a graph is keyed on for one argument: a tensor's shape, strides, dtype and device; a plain value itself; a
    container of them, each - a list, a tuple, a dict, or a mapping of another class that can be copied and written
    (a model's feature dict); None for anything else, which no graph is captured for."""
    import torch

    if isinstance(value, torch.Tensor):
        return ("T", tuple(value.shape), tuple(value.stride()), str(value.dtype), str(value.device))
    if isinstance(value, NOT_A_TENSOR):
        return ("V", type(value).__name__, value)
    if isinstance(value, (tuple, list)):
        inner = [_signature(v) for v in value]
        return None if any(s is None for s in inner) else (type(value).__name__, tuple(inner))
    if isinstance(value, dict) or isinstance(value, MutableMapping):
        inner = [(k, _signature(v)) for k, v in value.items()]          # in its own order, which a model may read it in
        return None if any(s is None for _, s in inner) else (type(value).__name__, tuple(inner))
    return None


def signature(args: tuple, kwargs: dict) -> Optional[tuple]:
    """A call's key: its arguments' signatures and the modes it runs in (grad, inference, autocast's dtype); None when
    any argument is of a type no graph is kept for."""
    import torch

    sig = _signature((tuple(args), dict(sorted(kwargs.items()))))
    if sig is None:
        return None
    return sig, torch.is_grad_enabled(), torch.is_inference_mode_enabled(), _autocast()


def _autocast() -> Optional[str]:
    """The dtype that CUDA's autocast casts to; None where it is off. torch 2.4 and later take the device's name, and
    are asked for CUDA's: without a name, newer versions answer for the machine's accelerator."""
    import torch

    if hasattr(torch, "get_autocast_dtype"):
        return str(torch.get_autocast_dtype("cuda")) if torch.is_autocast_enabled("cuda") else None
    return str(torch.get_autocast_gpu_dtype()) if torch.is_autocast_enabled() else None


@contextmanager
def _live_weights() -> Iterator[None]:
    """What runs here casts a model's own weights under autocast, never a copy that autocast keeps (module notes):
    autocast's cache is off, and then as it was. In no autocast there is none to keep, and it is left alone: what
    torch.compile compiled is compiled again once that changes."""
    import torch

    # one turned off around the call is one too: it keeps the copies that one turned on within makes, until it exits
    torch.autocast_increment_nesting()
    if torch.autocast_decrement_nesting() == 0 and _autocast() is None:
        yield
        return
    kept = torch.is_autocast_cache_enabled()
    torch.set_autocast_cache_enabled(False)
    try:
        yield
    finally:
        torch.set_autocast_cache_enabled(kept)


def _mapping(value, items: dict):
    """`items` in a mapping of `value`'s own class: a dict as a dict; another class (a model's feature dict, an output
    with its fields as attributes) as a copy of `value` with each item written into it, so what the model reads of it
    (its class, its attributes) is as it was. TypeError where the copy still holds a tensor of `value`'s - its items
    are `value`'s own, or a tensor is kept beside them: a graph would go on reading the call's it was captured on."""
    import torch

    if type(value) is dict:
        return items
    out = copy.copy(value)
    if getattr(value, "__dict__", None) is value:             # a dict whose attributes are its items: its copy too
        out.__dict__ = out
    fields = getattr(out, "__dict__", {})
    for name, held in fields.items():
        if isinstance(held, (dict, list)):                    # where a policy's own class keeps its items: copied too
            fields[name] = copy.copy(held)
    for k, v in items.items():
        was = value[k]
        out[k] = v
        if value[k] is not was or out[k] is not v:
            value[k] = was
            raise TypeError(f"a copy of its {type(value).__name__} holds no items of its own")
    ours = {id(leaf) for leaf in _leaves(items)}
    held = _leaves(getattr(out, "__dict__", {}))             # as it is now: a class may work it out from its items
    if any(isinstance(leaf, torch.Tensor) and id(leaf) not in ours for leaf in held):
        raise TypeError(f"its {type(value).__name__} holds a tensor that is none of its items")
    return out


def _expanded(value) -> tuple:
    """The axes along which a tensor is expanded - stride 0, more than one element - each of whose elements is one and
    the same memory: what expand() and broadcasting make."""
    return tuple(d for d in range(value.dim()) if value.stride(d) == 0 and value.size(d) > 1)


def _one_slice(value, axes: tuple):
    """`value` narrowed to its first element along each of `axes`: all of it there is, where they are expanded - what a
    copy into a buffer of an expanded input writes, and reads of the input."""
    for d in axes:
        value = value.narrow(d, 0, 1)
    return value


def _static(value):
    """A separate buffer for `value`, with its strides: a graph's inputs, into which each replay's inputs are copied
    (_copy_into). An expanded tensor's (_expanded) keeps its zero strides over storage of one slice along each such
    axis, and that slice alone is copied: the module reads the buffer as it reads the input in eager mode, of the same
    shape and strides. Any other tensor's buffer is storage of its own size.
    WHY one slice: over storage of its full size, the copy into it would write many elements to one location, which
    torch refuses ("more than one element of the written-to tensor refers to a single memory location") - every
    expanded input's capture would fail, and its shape run in eager mode for good. WHY its own strides, never a dense
    copy (clone): a module that reads its input's strides would be captured on others than eager mode's, and answer
    differently on replay - one that multiplies by 1 where stride(0) is 0 and by 2 otherwise, captured on expanded
    zeros, would return 2 for expanded ones, where eager mode returns 1."""
    import torch

    if isinstance(value, torch.Tensor):
        axes = _expanded(value)
        # one slice along each expanded axis, the input's other strides as they are
        size = [1 if d in axes else n for d, n in enumerate(value.size())]
        with torch.inference_mode(False):                         # one made in inference mode counts no writes (_Graph)
            out = torch.empty_strided(size, value.stride(), dtype=value.dtype, device=value.device)
        if axes:
            out = out.as_strided(value.size(), value.stride())     # the input's own shape and strides over it
        _one_slice(out, axes).copy_(_one_slice(value, axes))       # all it holds: one slice along each expanded axis
        return out
    if isinstance(value, (tuple, list)):
        return type(value)(_static(v) for v in value)
    if isinstance(value, Mapping):
        return _mapping(value, {k: _static(v) for k, v in value.items()})
    return value


def _pairs(static, value) -> Iterator[tuple]:
    """Each tensor among a graph's buffers (_static) with the one at its place in `value`, of the same key."""
    import torch

    if isinstance(static, torch.Tensor):
        yield static, value
    elif isinstance(static, (tuple, list)):
        for s, v in zip(static, value):
            yield from _pairs(s, v)
    elif isinstance(static, Mapping):
        for k in static:
            yield from _pairs(static[k], value[k])


def _copy_into(static, value) -> None:
    """A replay's inputs copied into its graph's buffers (_static): of an expanded one, the one slice along each
    expanded axis, which is all it holds - an input of the same key has the same strides, so the same axes expanded."""
    for s, v in _pairs(static, value):
        axes = _expanded(s)
        _one_slice(s, axes).copy_(_one_slice(v, axes))


def _own(value):
    """`value` in containers of its own, their tensors the same: what a call writes into one it is given stays there."""
    if isinstance(value, (tuple, list)):
        return type(value)(_own(v) for v in value)
    if isinstance(value, Mapping):
        return _mapping(value, {k: _own(v) for k, v in value.items()})
    return value


def _leave(value, static, left) -> None:
    """The containers a replayed call was given (`value`) as the call leaves them: each item the captured call put in
    its own (`left`, no longer `static`'s) copied out of the graph's memory, and each it took out taken out."""
    if isinstance(left, Mapping):
        for k in [k for k in value if k not in left]:
            del value[k]
        items, held = left.items(), static
    else:
        if isinstance(left, list):
            del value[len(left):]
        items, held = enumerate(left), dict(enumerate(static))
    for k, item in items:
        was = held.get(k, _NONE)
        if item is was:
            continue
        if type(item) is type(was) and isinstance(item, (tuple, list, Mapping)):
            _leave(value[k], was, item)
            continue
        copied = _clone(item)
        if copied is None and item is not None:
            raise TypeError(f"it leaves a {type(item).__name__} in what it is given, which a graph cannot return")
        if isinstance(left, list) and k == len(value):
            value.append(copied)
        else:
            value[k] = copied


def _clone(value):
    """An output copied out of a graph's memory, which its next replay overwrites; None for an output of a type it
    cannot copy."""
    import torch

    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, NOT_A_TENSOR):
        return value
    if isinstance(value, (tuple, list)):
        inner = [_clone(v) for v in value]
        missed = any(i is None and v is not None for i, v in zip(inner, value))
        return None if missed else type(value)(inner)
    if isinstance(value, dict) or isinstance(value, MutableMapping):
        inner = {k: _clone(v) for k, v in value.items()}
        if any(inner[k] is None and value[k] is not None for k in value):
            return None
        try:
            return _mapping(value, inner)
        except Exception:  # noqa: BLE001 (a mapping that cannot be copied is an output a graph cannot return)
            return None
    return None


def _bytes(value):
    """A tensor's bytes, one after another, as it is read. WHY not by view(-1): torch has no view of another type of one
    marked as its memory's conjugate, nor of a single element whose stride is not 1, a column of a table of one row."""
    import torch

    flat = value.resolve_conj().resolve_neg().contiguous()
    return flat.as_strided((flat.numel(),), (1,)).view(torch.uint8)


def same(a: Any, b: Any) -> bool:
    """Whether two outputs are equal byte for byte: the same structure, each tensor of the same dtype and shape holding
    the same bytes (a NaN equals the same NaN, where == would report a difference)."""
    import torch

    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            return False
        if a.dtype != b.dtype or a.shape != b.shape:
            return False
        return torch.equal(_bytes(a), _bytes(b))
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


def _leaves(value: Any) -> Iterator[Any]:
    """Each value in nested containers (tuples, lists, mappings) that is none of these itself."""
    if isinstance(value, (tuple, list)):
        for inner in value:
            yield from _leaves(inner)
    elif isinstance(value, Mapping):
        for inner in value.values():
            yield from _leaves(inner)
    else:
        yield value


def _writes(value) -> Optional[int]:
    """How many times a tensor was written in place, as it counts them. One made in inference mode counts none: 0 for a
    mask or an id, by its dtype, and None, unknown, for any other (Graphed._new)."""
    import torch

    if value.is_inference():
        return 0 if value.dtype in (torch.bool, torch.int32, torch.int64) else None
    return value._version


def _shared(given: Any) -> bool:
    """Whether a call is given one memory at two places: one tensor's, a view's of it, or one list or mapping."""
    import torch

    seen, left = set(), [given]
    while left:
        value = left.pop()
        if isinstance(value, (tuple, list, Mapping)):
            left.extend(value.values() if isinstance(value, Mapping) else value)
        if isinstance(value, torch.Tensor):
            memory = value.untyped_storage()._cdata
        elif isinstance(value, (list, Mapping)):
            memory = id(value)
        else:
            continue
        if memory in seen:
            return True
        seen.add(memory)
    return False


def _computes(given: Any, output: Any, gpu: str) -> bool:
    """Whether a call computed anything on the GPU (`gpu`, its device's type), as its output says: a tensor there, with
    elements, in memory the call was not `given` (an input passed on, or a view of one, is computed by nothing) - or an
    object not looked into here, which may hold one. False for a call that ran on the CPU, or on tensors with no
    elements: no kernel of it is there for a graph to replay (module notes)."""
    import torch

    leaves = list(_leaves(output))
    made = [t for t in leaves if isinstance(t, torch.Tensor) and t.device.type == gpu and t.numel()]
    if not made:
        return any(not isinstance(leaf, (torch.Tensor, *NOT_A_TENSOR)) for leaf in leaves)
    held = {t.untyped_storage()._cdata for t in _leaves(given) if isinstance(t, torch.Tensor)}
    return any(t.untyped_storage()._cdata not in held for t in made)


def _gpu_counted(gpu: Optional[str]) -> str:
    """The type of the device whose work the counters (Census, Calls) count: `gpu` where given; else "cuda" on a machine
    with a CUDA GPU, and "" on one without, where every call counts, wherever it ran."""
    import torch

    return gpu if gpu is not None else "cuda" if torch.cuda.is_available() else ""


class NoSwap(RuntimeError):
    """This torch cannot swap the GPU's generator for a capture: no graph is captured with it."""


class NoKernels(RuntimeError):
    """A capture that recorded nothing: what ran in it ran on the CPU, which no replay runs again."""


class _Random:
    """The random state preserved across a capture: torch's CPU generator state, restored afterwards; and the current
    GPU's generator, swapped for a clone of its state while the capture runs and restored afterwards, so the capture,
    failed or not, never touches the generator the model draws from."""

    def __init__(self) -> None:
        import torch

        self.cpu = torch.get_rng_state()
        self.gen = self.state = None
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            gen = torch.cuda.default_generators[torch.cuda.current_device()]
            if not all(hasattr(gen, n) for n in ("clone_state", "graphsafe_get_state", "graphsafe_set_state")):
                raise NoSwap("cuda graphs need torch 2.4 or later")
            self.gen, self.state = gen, gen.graphsafe_get_state()
            gen.graphsafe_set_state(gen.clone_state())

    def put_back(self) -> None:
        import torch

        torch.set_rng_state(self.cpu)
        if self.gen is not None:
            self.gen.graphsafe_set_state(self.state)


def _generator():
    """The current GPU's generator; None where CUDA is not in use."""
    import torch

    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return torch.cuda.default_generators[torch.cuda.current_device()]
    return None


def _rng_state() -> tuple:
    """Every random state a call may draw from: Python's, NumPy's (where NumPy is imported), torch's CPU generator's
    and the current GPU's generator's (where CUDA is in use)."""
    import random

    import torch

    np = sys.modules.get("numpy")
    gpu = torch.cuda.get_rng_state() if _generator() is not None else None
    return random.getstate(), (np.random.get_state() if np is not None else None), torch.get_rng_state(), gpu


def _put_rng(state: tuple) -> None:
    import random

    import torch

    py, np_state, cpu, gpu = state
    random.setstate(py)
    if np_state is not None:
        sys.modules["numpy"].random.set_state(np_state)
    torch.set_rng_state(cpu)
    if gpu is not None:
        torch.cuda.set_rng_state(gpu)


def _same_rng(a: tuple, b: tuple) -> bool:
    """Whether two random states (_rng_state) are the same: whether two calls drew alike."""
    import torch

    if a[0] != b[0] or not torch.equal(a[2], b[2]):
        return False
    if (a[3] is None) != (b[3] is None) or (a[3] is not None and not torch.equal(a[3], b[3])):
        return False
    if (a[1] is None) != (b[1] is None):
        return False
    # NumPy's: (its generator's name, its keys, its position, whether it holds a Gaussian, that Gaussian)
    return a[1] is None or (a[1][0] == b[1][0] and bool((a[1][1] == b[1][1]).all()) and a[1][2:] == b[1][2:])


# What torch raises at a read of the GPU back to the CPU under its sync check, set_sync_debug_mode("error") (2.1-2.15)
_SYNCED = "called a synchronizing CUDA operation"


@contextmanager
def _sync_checked() -> Iterator[None]:
    """torch's sync check on while a call runs - a read of the GPU back to the CPU (a tensor's bool, item(), .cpu())
    then raises at once, before it reaches the GPU - and put back as it was after; nothing on a machine with no GPU."""
    import torch

    if not torch.cuda.is_available():
        yield
        return
    before = torch.cuda.get_sync_debug_mode()
    with _not_a_prototype():
        torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        with _not_a_prototype():
            torch.cuda.set_sync_debug_mode(before)


@contextmanager
def _not_a_prototype() -> Iterator[None]:
    """torch's warning, as its sync check is turned on or off, that the check is a prototype, kept from the policy's
    log: a line of no use to its author for each shape checked. Every other warning is said as before.
    WHY: torch 2.15 warns "Synchronization debug mode is a prototype feature and does not detect all synchronizing
    operations" each time the mode is set, which would put that line in the policy's log once a shape."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Synchronization debug mode is a prototype feature")
        yield


def _read_back_at(exc: BaseException) -> Optional[str]:
    """Where a call read a value on the GPU back to the CPU, as torch's sync check raised it (`exc`): the file - by its
    path from where Python imports it -, the line and the code of the innermost frame of its traceback in no file of
    torch's or sequence_ai's, and in no torch function mode's handler: "mypkg/model/transformer.py:432 (None if
    mask.all() else mask)". None for any other error.
    WHY the innermost of the policy's: torch's check raises in the read itself - a tensor's bool, item() - which is C++
    of torch's, so the line that asked for it is the policy's, or a library's it calls, and that is the line its author
    changes, where the error a failed capture gives names no line at all."""
    import linecache
    import traceback

    import torch

    if not (isinstance(exc, RuntimeError) and _SYNCED in str(exc)):
        return None
    theirs = tuple(os.path.dirname(module.__file__) + os.sep for module in (torch, sys.modules["sequence_ai"]))
    for frame in reversed(traceback.extract_tb(exc.__traceback__)):
        if frame.filename.startswith(theirs) or frame.filename.startswith("<") or frame.name == "__torch_function__":
            continue
        raw = linecache.getline(frame.filename, frame.lineno or 0)
        code = (frame.line or raw).strip()
        start, end = getattr(frame, "colno", None), getattr(frame, "end_colno", None)
        if start is not None and end is not None and frame.lineno == getattr(frame, "end_lineno", None) and raw:
            code = raw[start:end].strip() or code         # the expression it raised in, where Python says it
        return f"{_shown(frame.filename)}:{frame.lineno} ({code})"
    return None


def _shown(path: str) -> str:
    """A file by its path from the folder Python imports it from - a site-packages' or the policy's own folder -, the
    shortest such; as it is where none holds it."""
    best = path
    for root in sys.path:
        root = os.path.abspath(root or ".") + os.sep
        if path.startswith(root) and len(path) - len(root) < len(best):
            best = path[len(root):]
    return best


def _error(exc: BaseException, most: int = 120) -> str:
    """What was raised, as a reason says it: its class, and its message on one line of at most `most` characters
    (_one_line), without the help torch adds after every CUDA error (_TORCH_HELP) - a capture's here, a policy's own in
    optimize's reasons (160 there).
    WHY one line: a reason is one line of a policy's status ("CUDA graphs: off - ..."), of its build's log and of its
    own log, and torch's CUDA errors run to several lines - cut at a fixed length as they were, a status said the rest
    on a line of its own, its last word cut short with nothing to say so.
    WHY without torch's help: it is the same after every CUDA error, and it filled the line - a reason cut at 160
    characters said "CUDA error: invalid argument", then where to look the error's name up, and was cut there."""
    return f"{type(exc).__name__}: {_one_line(_without_help(str(exc)), most)}"


# What torch adds after a CUDA error's own words, the same after every one: where to look the error's name up (the name
# kept, in brackets after the words), that a kernel's error may be reported at a later call, and how to debug one.
# Each is matched on the message as one line (_one_line's spaces), a full stop after it or none.
_TORCH_HELP = ((re.compile(r" ?Search for `(cudaError\w+)' in \S+ for more information\.?"), r" (\1)"),
               (re.compile(r" ?CUDA kernel errors might be asynchronously reported at some other API call, so the "
                           r"stacktrace below might be incorrect\.?"), ""),
               (re.compile(r" ?For debugging consider passing CUDA_LAUNCH_BLOCKING=1\.?"), ""),
               (re.compile(r" ?Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions\.?"), ""))


def _without_help(text: str) -> str:
    """An error's message on one line without what torch adds after every CUDA error (_TORCH_HELP): "CUDA error:
    invalid argument (cudaErrorInvalidValue)". Any other message is as it was, on one line."""
    flat = " ".join(text.split())
    for help_, kept in _TORCH_HELP:
        flat = help_.sub(kept, flat)
    return flat.strip()


def _raised_at(exc: BaseException) -> Optional[str]:
    """Where `exc` was raised, as "file:line" (the file by its path from where Python imports it: _shown): the
    innermost frame of the policy's own code in its traceback - in no file of sequence_ai's, seq's or sequence_cloud's
    (the packages that serve it), torch's, Python's own or an installed package's -, else in those of the errors it was
    raised from or while handling; else its innermost frame of all. None for an error with no frame.
    WHY the policy's own first: torch's error at a model given what it was not made for is raised in torch's own code
    (a linear layer's), and the line its author changes is the policy's call that led there.
    WHY seq and sequence_cloud by name: a platform's worker may hold them in a folder of their own, no installed
    package's, and the line said would be theirs where no frame of the policy's is in the traceback."""
    import sysconfig
    import traceback

    # each path matched both as named and resolved: Homebrew names its stdlib by an opt/ link and runs it from
    # Cellar/; conda and stow keep a real stdlib folder of a link to each file, whose frames match only as named
    spellings = (os.path.abspath, os.path.realpath)
    theirs = {os.path.dirname(spelled(module.__file__))
              for module in (sys.modules.get(name) for name in ("sequence_ai", "seq", "sequence_cloud", "torch"))
              if module is not None and getattr(module, "__file__", None) for spelled in spellings}
    theirs |= {spelled(sysconfig.get_paths()[name]) for name in ("stdlib", "platstdlib") for spelled in spellings}
    theirs_ = tuple(os.path.join(path, "") for path in theirs)

    def own(filename: str) -> bool:
        parts = filename.replace("\\", "/").split("/")
        return not (filename.startswith("<") or any(spelled(filename).startswith(theirs_) for spelled in spellings)
                    or "site-packages" in parts or "dist-packages" in parts)

    chain, seen, one = [], set(), exc
    while one is not None and id(one) not in seen:
        seen.add(id(one))
        chain.append(one)
        one = one.__cause__ or (None if one.__suppress_context__ else one.__context__)
    for one in chain:
        for frame in reversed(traceback.extract_tb(one.__traceback__)):
            if own(frame.filename):
                return f"{_shown(frame.filename)}:{frame.lineno}"
    frames = [frame for frame in traceback.extract_tb(exc.__traceback__) if not frame.filename.startswith("<")]
    return f"{_shown(frames[-1].filename)}:{frames[-1].lineno}" if frames else None


def _one_line(text: str, most: int) -> str:
    """`text` on one line of at most `most` characters: each run of whitespace, its line breaks among them, one space;
    past `most`, cut after its last word that fits, "…" in place of the rest - mid-word only where no word ends in the
    latter half of it (a long path, a URL), so a reason never shrinks to its first word."""
    flat = " ".join(text.split())
    if len(flat) <= most:
        return flat
    head = flat[:most - 1]                       # one character kept for the "…"
    if flat[most - 1] != " ":                    # the cut falls in a word: back to where the word before it ends
        end = head.rfind(" ")
        if end >= most // 2:
            head = head[:end]
    return head.rstrip(",;:") + "…"              # "…" says the rest, no comma or colon left before it


def _drop_bound(say) -> None:
    """Every whole graph's shapes back to eager mode: their replays draw from a generator state that is no more."""
    dropped = 0
    for graphed in list(_BOUND):
        for key in list(graphed.graphs):
            graphed.graphs.pop(key)
            graphed.eager[key] = ("dropped", "")
            dropped += 1
    if dropped:
        say(f"cuda graphs: {dropped} whole-call shapes run in eager mode: {WHY_EAGER['dropped']}")


class _Ending:
    """torch.cuda.graph's context, whose end says what torch only warns of: that the graph is empty (`empty`). Any other
    warning torch gives there is given as it was.
    WHY read from the warning: torch counts the graph's nodes as each capture ends and says it nowhere else (2.4 to
    2.14); its warning, left alone, tells a user of a wrong device or stream, which this is not."""

    def __init__(self, capture) -> None:
        self.capture, self.empty = capture, False

    def __enter__(self) -> None:
        self.capture.__enter__()

    def __exit__(self, *raised):
        with warnings.catch_warnings(record=True) as given:      # around the end alone: the model's own are its own
            warnings.simplefilter("always")
            handled = self.capture.__exit__(*raised)
        for warning in given:
            if "CUDA Graph is empty" in str(warning.message):
                self.empty = True
            else:
                warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
        return handled


@contextmanager
def _recording(graph, pool) -> Iterator[None]:
    """torch.cuda.graph(graph, pool), with the process put back as it was where the capture fails, and NoKernels raised
    where it recorded nothing (module notes)."""
    import torch

    stream = torch.cuda.current_stream()
    try:
        ending = _Ending(torch.cuda.graph(graph, pool=pool))
        with ending:
            yield
    except BaseException:
        _FAILED.append(graph)
        torch.cuda.set_stream(stream)
        _end_recording(pool)
        raise
    if ending.empty:                           # it ended as any other does: nothing to put back
        raise NoKernels("its capture recorded nothing")


def _end_recording(pool) -> None:
    """A failed capture's recording into `pool` ended, and its use of the pool given back, where torch left them."""
    import torch

    end = (getattr(torch._C, "_cuda_endAllocateToPool", None)
           or getattr(torch._C, "_cuda_endAllocateCurrentStreamToPool", None))      # its name in earlier versions
    if end is None:
        return
    device = torch.cuda.current_device()
    try:
        end(device, pool)
    except RuntimeError:                                  # not recording: torch ended it, or it never began
        return
    torch._C._cuda_releasePool(device, pool)              # which a graph gives back only once its capture has ended


class _Graph:
    """One shape's graph of a module: its input buffers, its output, and the graph that replays its kernels; and what
    the call writes into what it is given (`writes`: whether it does): the buffers it writes in place, as their version
    counters say (`written`, each by its place among them), and the containers as it leaves them (`left`)."""

    def __init__(self, inner, args: tuple, kwargs: dict, pool) -> None:
        import torch

        self.pool = pool if pool is not None else torch.cuda.graph_pool_handle()   # one per module, for all its shapes
        self.args, self.kwargs = static = _static(tuple(args)), _static(dict(kwargs))
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with _live_weights():
            with torch.cuda.stream(side):
                first = _own(static)
                inner(*first[0], **first[1])                  # its first run on these buffers, outside the capture
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            self.left, versions = _own(static), [buffer._version for buffer, _ in _pairs(static, static)]
            with _recording(self.graph, self.pool):
                self.out = inner(*self.left[0], **self.left[1])
        self.written = [i for i, (buffer, _) in enumerate(_pairs(static, static)) if buffer._version != versions[i]]
        self.writes = bool(self.written) or any(a is not b for a, b in zip_longest(_leaves(static), _leaves(self.left)))

    def replay(self, args: tuple, kwargs: dict):
        static, given = (self.args, self.kwargs), (tuple(args), dict(kwargs))
        _copy_into(static, given)
        self.graph.replay()
        for i, (buffer, value) in enumerate(_pairs(static, given)):
            if i in self.written:
                value.copy_(buffer)
        _leave(given, static, self.left)
        return _clone(self.out)

    @staticmethod
    def refuses(args: tuple, kwargs: dict) -> Optional[str]:
        """Why a call with these arguments is never captured, as a kind of WHY_EAGER; None: it may be. One given a
        tensor on the CPU reads it there - into a kernel's constants, or through work of the CPU's own - which no
        replay reads again, so its graph would answer every other value of it as it did the one it was captured on. One
        given none reads what it acts on from the model itself, where no replay sees another put in its place."""
        import torch

        tensors = [t for t in _leaves((args, kwargs)) if isinstance(t, torch.Tensor) and t.numel()]
        return "blind" if not tensors else "cpu" if any(t.device.type == "cpu" for t in tensors) else None


class Graphed:
    """A module's calls served from graphs of its own kernels, one per shape, MOST_GRAPHS judged at the most, kept or
    not. Each shape's first call runs in eager mode, and its graph is kept only when its output for that call is the
    same, byte for byte, and again for the first that is given something else (_prove). A shape whose capture fails or
    differs runs in eager mode permanently, reported once; so does each new shape once it has judged MOST_GRAPHS,
    reported once for them all. `inner` is what it runs in eager mode and captures: a module's original forward, or
    another method of it (install). `bound`: a whole call, whose graphs draw their random numbers from the GPU's
    generator itself (_try_bound). `capture` replaces the graph in tests: (inner, args, kwargs, pool) -> an object with
    replay(args, kwargs); it takes every call, unless it has a `refuses` (_Graph's)."""

    def __init__(self, inner, path: str, *, say=print, capture=None, bound: bool = False) -> None:
        import torch

        self.inner, self.path, self.say, self.bound = inner, path, say, bound
        self.at: Optional[tuple] = None            # its module and the name of the method it is in front of (install)
        self.before: Any = _NONE                   # what was there before it
        self.on = True                             # False: every call runs in eager mode, as with ACTIVE False
        self._anew()
        self._capture = capture or _Graph
        self._refuses = getattr(self._capture, "refuses", lambda args, kwargs: None)
        self._lock = threading.Lock()
        self._running = threading.local()          # .on while this thread runs its inner, eagerly or under capture
        self._cuda = torch.cuda.is_available()     # asked once: whether a capture of the policy's own can be under way
        if bound:
            _BOUND.add(self)
        in_front.add(self)

    def _anew(self) -> None:
        """All that its calls change, as before the first of them: each such attribute is set here, and nowhere else, so
        that forget() leaves none out."""
        self.graphs: dict = {}
        self.eager: dict = {}                      # a shape's key -> why it runs in eager mode
        self.tried = 0                             # the new shapes it judged: refused or captured, kept or not
        self.full: Optional[str] = None            # once a new shape found MOST_GRAPHS judged: the kind said, once
        self.captures_s: list[float] = []
        self.unkeyed = 0                           # calls with an argument no graph is keyed on, run in eager mode
        self._spoiled: set = set()                 # the pools a capture failed in, which none is captured into again

    def forget(self, wait_s: float) -> bool:
        """As before any call (in_front.forget): its graphs are let go of, and what it noted of each shape with them, so
        that each is captured again as it is asked for. A call of another thread ends first, `wait_s` at the most."""
        if not self._lock.acquire(timeout=wait_s):
            raise RuntimeError(f"a call of {self.path or 'its model'} did not end within {wait_s:g} s")
        try:
            held = bool(self.graphs)
            self._anew()
            return held
        finally:
            self._lock.release()

    @property
    def stands(self) -> bool:
        """Whether its call runs through it now: in front of its module's method, and on."""
        return self.on and self.at is not None and vars(self.at[0]).get(self.at[1]) is self

    def take_out(self, wait_s: float = 5.0) -> bool:
        """Its call runs as it did before install(): what was in front of it then is there again - its class's own where
        nothing was - and its graphs are gone. One that the policy reaches by a reference of its own (`self.step =
        self.dit.forward`) runs its inner from now on. A call that another thread is still in after `wait_s` seconds
        ends with its graphs, which go with it."""
        module, method = self.at
        self.on = False
        if vars(module).get(method) is self:
            if self.before is _NONE:
                delattr(module, method)
            else:
                setattr(module, method, self.before)
        _BOUND.discard(self)
        with suppress(RuntimeError):
            self.forget(wait_s)
        return True

    def __call__(self, *args, **kwargs):
        if getattr(self._running, "on", False) or _capturing():
            # its module's forward calling its own forward again (on its submodules, for example), or a call made within
            # another Graphed's capture: the original forward, within that call's eager run or its capture
            return self.inner(*args, **kwargs)
        if not (ACTIVE and self.on) or (self._cuda and _stream_capturing()):
            # off; or a call made while the policy captures a graph of its own (module notes): the original forward, its
            # kernels that capture's
            return self.inner(*args, **kwargs)
        key = signature(args, kwargs)
        if key is None:
            self.unkeyed += 1
            return self.inner(*args, **kwargs)
        with self._lock:
            graph = self.graphs.get(key)
            if graph is not None and not (getattr(graph, "writes", False) and _shared((args, kwargs))):
                new = self._new(graph, args, kwargs)
                return self._prove(key, graph, new, args, kwargs) if new else graph.replay(args, kwargs)
            trying = graph is None and key not in self.eager
            if trying and self.tried >= MOST_GRAPHS:
                # neither judged nor kept in `eager`: a call given new shapes without end would grow that too
                self._filled()
                trying = False
            if trying and (kind := self._refuses(args, kwargs)) is not None:
                self.tried += 1
                self._eager(key, kind)                     # never captured: each of its calls runs in eager mode
                trying = False
            given = None
            if trying:
                try:
                    given = _static((tuple(args), dict(kwargs)))    # before its eager run writes into it (module notes)
                except Exception as exc:  # noqa: BLE001 (what cannot be copied is never captured)
                    self.tried += 1
                    self._eager(key, "failed", _error(exc))
                    trying = False
            before = _rng_state() if trying and self.bound else None
            with self._inner_alone(trying):
                eager, read = self._eagerly(args, kwargs, given, checked=trying and SYNC_CHECK)
                if read is not None:
                    self.tried += 1
                    self._eager(key, "syncs", read)    # never captured: a capture of it fails half-way, on a GPU
                elif trying:
                    self.tried += 1
                    left = eager, (args, kwargs)
                    why = self._try_bound(key, given, left, before) if self.bound else self._try(key, given, left)
                    if why is not None:
                        self._eager(key, *why)
                return eager

    @contextmanager
    def _inner_alone(self, whole: bool) -> Iterator[None]:
        """This thread's calls of it within run its `inner`; and, for `whole`, each graphed module they call its own."""
        self._running.on = True
        _LOCAL.depth = getattr(_LOCAL, "depth", 0) + whole
        try:
            yield
        finally:
            self._running.on = False
            _LOCAL.depth -= whole

    def _eagerly(self, args: tuple, kwargs: dict, given: Optional[tuple], *, checked: bool) -> tuple:
        """Its call in eager mode: (its output, where it reads a value on the GPU back to the CPU, or None). `checked`,
        a shape's first call as the checks run (SYNC_CHECK): run first, on a copy of what it was `given`, under torch's
        sync check, which raises at such a read before any capture began, leaving the process's CUDA context as it was;
        then, unchecked and from the random state it began with, for its output, so that what it was given is written
        by one whole run and never by the part of one that came before the read.
        WHY before the capture: a read back in a capture fails it half-way - "operation failed due to a previous error
        during capture", which names no line of the policy's - and may leave the process's CUDA context failing the
        calls after it. Checked first, the capture never begins, and the line is named. On an L4 with torch 2.15 the
        check named the line, cost no more than the failed capture did (about half a second for a small model), and
        left the process capturing other graphs as before; checked only after a failed capture, it named the act's own
        copy of its input to the GPU, not the module's read."""
        read = None
        if checked:
            state, own = _rng_state(), _static(given)   # taken before the check: reading a GPU's state reads it back
            try:
                with _sync_checked():
                    self.inner(*own[0], **own[1])
            except Exception as exc:  # noqa: BLE001 (any other error is the policy's own, which the run below raises)
                read = _read_back_at(exc)
            _put_rng(state)
        return self.inner(*args, **kwargs), read

    def _pool(self):
        """The memory its kept graphs share, for the next one to share too; None, a new one, while it keeps none or a
        capture into theirs failed."""
        pools = (getattr(graph, "pool", None) for graph in self.graphs.values())
        return next((pool for pool in pools if pool is not None and pool not in self._spoiled), None)

    def _try(self, key, given: tuple, eager: tuple) -> Optional[tuple]:
        """Capture a graph of this shape on what this call was `given`: kept where, replayed on that, it is held to be
        `eager`'s (_held); else why not."""
        try:
            kept = _Random()
        except NoSwap as exc:
            return "torch", str(exc)
        started, pool = time.perf_counter(), self._pool()
        try:
            graph = self._capture(self.inner, *given, pool)
            why = self._held(graph, given, eager)
        except NoKernels:
            return "idle", ""
        except Exception as exc:  # noqa: BLE001 (a failed capture only leaves this shape in eager mode)
            self._spoiled.add(pool)
            return "failed", _error(exc)
        finally:
            kept.put_back()
        return why or self._keep(key, graph, given, started)

    def _try_bound(self, key, given: tuple, eager: tuple, before: tuple) -> Optional[tuple]:
        """A whole call's graph of this shape: captured on a clone of the generator, so that a capture that fails
        changes nothing; then again on the generator itself, so that each replay draws where eager mode would. Kept
        when, replayed from the random state its eager run began with (`before`), it is held to be eager's (_held) and
        leaves every random state where eager mode left it - never when the call drew what a graph cannot draw again (on
        the CPU, from NumPy, from Python's generator)."""
        after = _rng_state()
        try:
            kept = _Random()
        except NoSwap as exc:
            return "torch", str(exc)
        started, pool = time.perf_counter(), self._pool()
        try:
            trial = self._capture(self.inner, *given, pool)
        except NoKernels:
            return "idle", ""
        except Exception as exc:  # noqa: BLE001 (captured on a clone: a failure leaves this shape in eager mode alone)
            self._spoiled.add(pool)
            return "failed", _error(exc)
        finally:
            kept.put_back()
        del trial
        gen = _generator()
        spare = gen.clone_state() if gen is not None else None
        try:
            graph = self._capture(self.inner, *given, pool)             # never the trial's own, whose graph is gone
        except Exception as exc:  # noqa: BLE001 (on the generator itself: it is given a clone of its state)
            self._spoiled.add(pool)
            if gen is not None:
                gen.graphsafe_set_state(spare)
                _drop_bound(self.say)
            _put_rng(after)
            return "failed", _error(exc)
        return self._held(graph, given, eager, before, after) or self._keep(key, graph, given, started)

    def _held(self, graph, given: tuple, eager: tuple, before: Optional[tuple] = None,
              after: Optional[tuple] = None) -> Optional[tuple]:
        """A graph's answer to what a call was `given` held to `eager`'s, byte for byte - its output, and its arguments
        as it left them: None where they are the same; else why not, as a kind of WHY_EAGER and an error. A whole
        call's is replayed from the random state its eager run began with (`before`) and must end in the one that run
        ended in (`after`), which is put back."""
        alike = True
        try:
            own = _static(given)
            if before is not None:
                _put_rng(before)
            output = graph.replay(*own)
            if before is not None:
                alike = _same_rng(_rng_state(), after)
            if output is None:
                return "unreturnable", ""
            return None if alike and same((output, own), eager) else ("differs", "")
        except Exception as exc:  # noqa: BLE001 (a replay that fails leaves this shape in eager mode)
            return "failed", _error(exc)
        finally:
            if before is not None:
                _put_rng(after)

    def _keep(self, key, graph, given: tuple, started: float) -> None:
        """A graph kept for its shape - and, until each of its tensors has differed in a later call, the input it was
        captured on, with the places of those that have not and the tensors last found the same there
        (`graph.unseen`)."""
        graph.unseen = given, {i for i, (t, _) in enumerate(_pairs(given, given)) if t.numel()}, {}
        self.graphs[key] = graph
        self.captures_s.append(round(time.perf_counter() - started, 3))
        self.say(f"cuda graphs: captured {self.path} for a new shape in {self.captures_s[-1]:.1f} s")

    @staticmethod
    def _new(graph, args: tuple, kwargs: dict) -> set:
        """The tensors of a call's input that differ from the ones its graph was captured on, where no call's before did
        (_keep), by their places: read back from the GPU once for them all. One last found the same is not looked at
        again while it is the very tensor, not written since: the mask or the id that every step of an act is given.
        One made in inference mode counts no writes, so there one of floats or bytes, an action a loop adds to in place
        or a camera's buffer, is looked at each time."""
        import torch

        captured, unseen, found = graph.unseen
        look = {}
        for i, (was, now) in enumerate(_pairs(captured, (args, kwargs)) if unseen else ()):
            seen, writes = found.get(i, (None, None))
            if i in unseen and not (seen is not None and seen() is now and writes == _writes(now)):
                look[i] = was, now
        if not look:
            return set()
        try:
            differ = [(_bytes(was) != _bytes(now)).any() for was, now in look.values()]    # on several GPUs, each one's
            differ = torch.stack([d.to(differ[0].device) for d in differ]).tolist()
        except torch.cuda.OutOfMemoryError:                    # none to compare them in: as though they all did
            return set(look)
        for (i, (_, now)), other in zip(look.items(), differ):
            if not other and _writes(now) is not None:
                found[i] = weakref.ref(now), _writes(now)
        return {i for i, other in zip(look, differ) if other}

    def _prove(self, key, graph, new: set, args: tuple, kwargs: dict):
        """A call answered in eager mode, as the first whose tensors at `new` differ from those its graph was captured
        on, and the graph held to that answer: kept, those tensors never looked at again, where it gives the same; its
        shape left to eager mode where it does not (module notes)."""
        import torch

        given = why = short = None
        before = _rng_state() if self.bound else None
        try:
            given = _static((tuple(args), dict(kwargs)))
        except Exception as exc:  # noqa: BLE001 (no memory for a copy of its input: its eager run answers)
            why = "failed", _error(exc)
        with self._inner_alone(True):
            try:
                eager = self.inner(*args, **kwargs)
            except torch.cuda.OutOfMemoryError as exc:
                short = _error(exc)
            if short is not None:
                return self._let_go(graph, short, before, args, kwargs)
        why = why or self._held(graph, given, (eager, (args, kwargs)), before, _rng_state() if self.bound else None)
        if why is not None:
            del self.graphs[key]
            self._eager(key, *(("stale", "") if why[0] == "differs" else why))
        else:
            captured, unseen, found = graph.unseen
            for i, (was, _) in enumerate(_pairs(captured, captured)):
                if i in new:
                    was.set_()                             # never compared again: its memory given back
            graph.unseen = (captured, unseen - new, found) if unseen - new else ((), set(), {})
        return eager

    def _let_go(self, graph, error: str, before: Optional[tuple], args: tuple, kwargs: dict):
        """A call whose eager run found no memory beside its graphs (_prove), answered in eager mode with theirs given
        back, as it was before any was captured: every shape of it left to eager mode. One that writes into what it is
        given has left it half-written, and raises, as the policy's own run out of memory would."""
        import torch

        for key in list(self.graphs):
            del self.graphs[key]
            self._eager(key, "memory", error)
        if getattr(graph, "writes", False):
            raise torch.cuda.OutOfMemoryError(error)
        vars(graph).clear()                                # its caller holds it still, and with it its memory
        torch.cuda.empty_cache()
        if before is not None:
            _put_rng(before)
        return self.inner(*args, **kwargs)

    def _eager(self, key, kind: str, error: str = "") -> None:
        self.eager[key] = (kind, error)
        why = WHY_EAGER[kind].format(error)
        self.say(f"cuda graphs: {self.path} runs in eager mode for one of its shapes: {why}")

    def _filled(self) -> None:
        """A new shape, found MOST_GRAPHS judged: run in eager mode, as each after it is; said the first time - that it
        keeps them all ("full"), or that some of them it did not keep ("tried")."""
        if self.full is None:
            self.full = "full" if len(self.graphs) >= MOST_GRAPHS else "tried"
            self.say(f"cuda graphs: {self.path} runs in eager mode for its new shapes: "
                     f"{WHY_EAGER[self.full].format(MOST_GRAPHS)}")

    def report(self) -> dict:
        """What it did: the number of shapes captured, and for each graph kept how many tensors of its input no call has
        differed in yet (`unseen`: 0, one held to eager mode on another input, whole); each distinct reason a shape runs
        in eager mode, as [its kind (WHY_EAGER), its capture's error], the shapes' own first, MOST_GRAPHS reached last;
        each capture's duration in seconds; and how many calls had an argument no graph is keyed on.
        WHY the shapes' own first: optimize says the first as why a call kept no graph, and a shape's own says why its
        graph was not kept, where MOST_GRAPHS reached says only that no more were tried."""
        whys = sorted(set(self.eager.values())) + ([(self.full, str(MOST_GRAPHS))] if self.full else [])
        return {"shapes": len(self.graphs), "unseen": [len(graph.unseen[1]) for graph in self.graphs.values()],
                "eager": [list(e) for e in whys],
                "captures_s": self.captures_s, "unkeyed": self.unkeyed}


# ── which modules ───────────────────────────────────────────────────────────────────────────────────────────────────
def modules_of(inst: Any, depth: int = 3) -> dict[str, object]:
    """The torch modules reachable from an object through its attributes (a policy's `self._policy.model`, for example),
    each by its path from the object ("" for an object that is itself a module); an attribute that is not a module is
    searched `depth` levels down. Empty in a process that never imported torch, which is not imported for the search: a
    JAX model's own CUDA libraries are left untouched."""
    if "torch" not in sys.modules:
        return {}
    import torch

    return {path: obj for path, obj in _reached(inst, depth) if isinstance(obj, torch.nn.Module)}


def _reached(inst: Any, depth: int) -> Iterator[tuple[str, Any]]:
    """Each object reached from `inst` through attributes and dicts, `depth` levels down, by its path from it; a torch
    module's own attributes are not searched."""
    import torch

    seen: set[int] = set()

    def walk(obj, path: str, left: int) -> Iterator[tuple[str, Any]]:
        if id(obj) in seen:
            return
        seen.add(id(obj))
        yield path, obj
        if (isinstance(obj, (torch.nn.Module, *NOT_A_TENSOR, bytes, type)) or left <= 0
                or callable(obj) and not hasattr(obj, "__dict__")):
            return
        items = obj.items() if isinstance(obj, dict) else vars(obj).items() if hasattr(obj, "__dict__") else ()
        for name, value in items:
            if isinstance(name, str) and not name.startswith("__"):
                yield from walk(value, f"{path}.{name}" if path else name, left - 1)

    return walk(inst, "", depth + 1)


class Compiled(NamedTuple):
    """One thing a policy compiled itself (compiled_in). `inside`: the ids of the modules that run in it, as far as its
    code names them; `graphs`: whether torch.compile launches it as CUDA graphs of its own (mode="reduce-overhead")."""
    inside: "set[int]"
    graphs: bool = False


def compiled_in(inst: Any, depth: int = 3) -> dict[str, Compiled]:
    """What the policy `inst` is the names of (as modules_of takes it) compiled itself, by torch.compile - a module it
    wrapped or compiled in place, a method of one, a function of its own - or by torch.jit.script: each by its path."""
    parts: dict[str, Compiled] = {}
    inside, seen = set(), set()
    if "torch" not in sys.modules:
        return parts
    import torch

    def found(fn: Any) -> bool:
        return (isinstance(fn, types.FunctionType) and id(fn) not in seen and hasattr(fn, "_torchdynamo_orig_callable")
                and not getattr(fn, "_torchdynamo_disable", False))      # torch.compiler.disable's: never compiled

    def take(path: str, fn: Any, modules: Any, but: Any = None) -> None:
        """`but`: a module among them whose call is Python's still, what it calls compiled."""
        seen.add(id(fn))
        ids = {id(m) for module in modules for m in module.modules() if m is not but}
        config = getattr(fn, "get_compiler_config", lambda: None)()
        graphs = isinstance(config, dict) and bool(config.get("triton.cudagraphs"))
        had = parts.get(path, Compiled(set()))
        parts[path] = Compiled(had.inside | ids, had.graphs or graphs)
        inside.update(ids)

    for path, obj in _reached(inst, depth):
        if found(obj):                                               # a function of the policy's
            take(path, obj, _named(None, obj._torchdynamo_orig_callable, set()))
        for name, module in obj.named_modules() if isinstance(obj, torch.nn.Module) else ():
            at = f"{path}.{name}" if path and name else name or path
            if id(module) not in inside and isinstance(module, torch.jit.RecursiveScriptModule):
                parts[at] = Compiled({*map(id, module.modules())})
                inside.update(parts[at].inside)
            for attr, fn in () if id(module) in inside else [*vars(module).items()]:
                if not found(fn):
                    continue
                itself = attr in ("forward", "_compiled_call_impl")          # its own call: said as the module
                take(at if itself else f"{at}.{attr}" if at else attr, fn,
                     [module] if itself else _named(module, fn._torchdynamo_orig_callable, set()),
                     but=module if attr == "forward" else None)
    return parts


def _named(obj: Any, fn: Any, seen: set) -> Iterator[Any]:
    """The torch modules of `obj`'s that `fn`, a method of it, names in its code, and those the methods it names do.
    `obj` None: what `fn` is bound to. Read under what wraps it, as torch.no_grad does a method."""
    import torch

    while True:
        obj = getattr(fn, "__self__", None) if obj is None else obj
        if not hasattr(fn, "__wrapped__"):
            break
        fn = fn.__wrapped__
    code = getattr(getattr(fn, "__func__", fn), "__code__", None)
    for name in getattr(code, "co_names", ()) if hasattr(obj, "__dict__") else ():
        if name in seen:
            continue
        seen.add(name)
        modules = [value for held in (vars(obj), getattr(obj, "_modules", {}))
                   if isinstance(value := held.get(name), torch.nn.Module)]
        yield from modules
        if not modules and inspect.isfunction(method := getattr(type(obj), name, None)):
            yield from _named(obj, method, seen)


def resolve(inst: Any, path: str) -> Any:
    """(the object holding the module at `path`, its attribute's name)."""
    *parents, name = path.split(".")
    holder = inst
    for part in parents:
        holder = holder[part] if isinstance(holder, dict) else getattr(holder, part)
    return holder, name


def _target(inst: Any, path: str):
    """What `path` names, as (the module, the name of its method that is graphed): a module's "forward", or a method of
    a module (`model.sample_actions`); "" names `inst` itself. LookupError when it names nothing in the model, TypeError
    when it names something that is neither."""
    import torch

    if path == "":
        holder, name, found = None, "", inst
    else:
        try:
            holder, name = resolve(inst, path)
            found = holder[name] if isinstance(holder, dict) else getattr(holder, name)
        except (AttributeError, KeyError, TypeError, IndexError):
            raise LookupError(path) from None
    if isinstance(found, torch.nn.Module):
        return found, "forward"
    if isinstance(holder, torch.nn.Module) and (isinstance(vars(holder).get(name), Graphed)
                                                or callable(found) and getattr(found, "__self__", None) is holder):
        return holder, name
    raise TypeError(path)


def install(inst: Any, paths: list[str], *, say: Callable[[str], Any] = print,
            capture: Optional[Callable[..., Any]] = None, whole: bool = False) -> dict[str, Graphed]:
    """Graph each module at `paths` in place: the module stays, the same object of the same class, and only its calls
    are intercepted. Its `forward`, an instance attribute from now on, is a Graphed of its original forward. Returns
    {path: its Graphed}. So what the model checks about it (isinstance, its type) still holds, the methods the model
    calls on it directly are its own, its state_dict and parameters are unchanged, and its hooks fire around each call,
    including a replayed one, outside any graph. A path may also name a method of a module (`model.sample_actions`),
    graphed the same way: an instance attribute in front of its class's. A path that names neither is reported and
    skipped; a module named twice is graphed once. `whole`: each is a whole call, whose graphs draw from the GPU's
    generator itself (Graphed's `bound`). On a machine with no CUDA GPU nothing is graphed, which is reported once, and
    {} is returned; each path is still looked up, so a mistyped path is reported on a laptop and not first on the
    GPU."""
    import torch

    has_gpu = capture is not None or torch.cuda.is_available()
    out: dict[str, Graphed] = {}
    for path in paths:
        try:
            module, method = _target(inst, path)
        except LookupError:
            say(f"cuda graphs: {path} is not in this model: not captured")
            continue
        except TypeError:
            say(f"cuda graphs: {path} is not a torch module or a method of one: not captured")
            continue
        if not has_gpu:
            continue
        graphed = vars(module).get(method)
        if not isinstance(graphed, Graphed):
            before = vars(module).get(method, _NONE)          # another forward put there before: take_out's again
            graphed = Graphed(getattr(module, method), path, say=say, capture=capture, bound=whole)
            graphed.at, graphed.before = (module, method), before
            setattr(module, method, graphed)   # torch runs the hooks, then this instance attribute, not the class's
        out[path] = graphed
    if not has_gpu:
        say("cuda graphs: no CUDA GPU available: nothing captured")          # the model is unchanged, at no cost
    return out


def uninstall(inst: Any, paths: list[str]) -> list[str]:
    """Each path's graphs taken out: its module's forward, or its method, what it was before (its class's, or the
    forward another switch put there), and its graphs dropped. Returns the paths that were graphed."""
    out = []
    for path in paths:
        try:
            module, method = _target(inst, path)
        except (LookupError, TypeError):
            continue
        graphed = vars(module).get(method)
        if isinstance(graphed, Graphed):
            graphed.take_out()
            out.append(path)
    return out


class _None:
    """No instance attribute was there: the class's own applies."""


_NONE = _None()


class Census:
    """Each module's calls per run of the model (an "act"), counted while the model runs a few times: how many, whether
    their shapes stay the same, whether they compute anything on the GPU (_computes), and the time they take (CUDA
    events; the wall clock on a machine with no GPU). Hooks on every module under `roots` ({its path: a module}, as
    modules_of returns them), removed by close(); end_act() ends each run. `gpu`: as _gpu_counted takes it. `raised`:
    the first error one of its own CUDA calls raised - an event's record, the device's synchronize, an elapsed time -,
    raised as it was; None while none has. Each module's `untimed` in a run: its calls there inside a capture, counted
    and not timed. `compiled`: what the policy compiled itself (compiled_in), no module inside it hooked.

    WHY what it computes is read from its outputs, beside its time: the time between two CUDA events holds the GPU's
    idle time too, so a module that works on the CPU alone takes as long by them as it keeps the GPU waiting.
    WHY no event while a capture is under way on the current stream: a policy may capture CUDA graphs of its own
    (torch.cuda.graph, the first time it sees a shape), its modules called inside that capture as they are counted. An
    event recorded there is part of the graph being captured, which CUDA neither runs then nor lets a program time, and
    the time between two such events is no time the act took. Those calls are counted, their time is not: the capture
    is the policy's, and counting it leaves it as it would be.
    WHY no hook inside what the policy compiled, and one that does nothing as torch.compile traces it: a hook is
    compiled with the module it is on, and an event breaks the graph there - a model compiled as it was counted came out
    in pieces, minutes of compiling on a real one, and stayed so for that shape once the hooks were gone. The modules of
    torch.jit.script take none."""

    def __init__(self, roots: dict[str, object], *, gpu: Optional[str] = None,
                 compiled: Mapping[str, Compiled] = types.MappingProxyType({})) -> None:
        import torch

        self._cuda = torch.cuda.is_available()
        self._gpu = _gpu_counted(gpu)
        compiling = getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)      # torch 2.3 and later
        inside = set().union(*(part.inside for part in compiled.values()))
        self.acts: list[dict] = []
        self._act: dict = defaultdict(lambda: {"calls": 0, "keys": set(), "spans": [], "untimed": 0, "gpu": False})
        self._open: dict[int, list] = defaultdict(list)
        self._hooks = []
        self.raised: Optional[BaseException] = None
        for root, module in roots.items():
            for name, sub in module.named_modules():
                if id(sub) in inside or isinstance(sub, torch.jit.RecursiveScriptModule):
                    continue
                path = f"{root}.{name}" if root and name else name or root
                self._hooks.append(sub.register_forward_pre_hook(self._pre(path, compiling), with_kwargs=True))
                self._hooks.append(sub.register_forward_hook(self._post(path, compiling), with_kwargs=True))

    def _mark(self):
        """Now, as a span of a call begins or ends: a CUDA event recorded on the current stream (the wall clock with no
        GPU) - None while a capture is under way on it (the class's notes), a span with it untimed."""
        import torch

        if not self._cuda:
            return time.perf_counter()
        with self._own():
            if _stream_capturing():
                return None
            e = torch.cuda.Event(enable_timing=True)
            e.record()
        return e

    @contextmanager
    def _own(self) -> Iterator[None]:
        """One of the census's own CUDA calls: the first error one raises kept (`raised`), and raised as it was."""
        try:
            yield
        except Exception as exc:
            if self.raised is None:
                self.raised = exc
            raise

    def _pre(self, path: str, compiling: Callable[[], bool]):
        def hook(module, args, kwargs):
            if compiling():
                return
            row = self._act[path]
            row["calls"] += 1
            row["keys"].add(signature(args, kwargs))
            self._open[id(module)].append(self._mark())
        return hook

    def _post(self, path: str, compiling: Callable[[], bool]):
        def hook(module, args, kwargs, output):
            if compiling():
                return
            opened, row = self._open[id(module)], self._act[path]
            if opened:
                began, ended = opened.pop(), self._mark()
                if began is not None and ended is not None:         # neither inside a capture: a span it took
                    row["spans"].append((began, ended))
                else:
                    row["untimed"] += 1
            row["gpu"] = row["gpu"] or not self._gpu or _computes((args, kwargs), output, self._gpu)
        return hook

    def end_act(self) -> None:
        """End one run: record each module's calls, shapes and time in it."""
        import torch

        done = {}
        with self._own():
            if self._cuda:
                torch.cuda.synchronize()
            times = {path: sum(a.elapsed_time(b) if self._cuda else (b - a) * 1e3 for a, b in row["spans"])
                     for path, row in self._act.items()}
        for path, row in self._act.items():
            ms = times[path]
            done[path] = {"calls": row["calls"], "one_shape": len(row["keys"]) == 1 and None not in row["keys"],
                          "ms": ms, "untimed": row["untimed"], "gpu": row["gpu"]}
        self.acts.append(done)
        self._act.clear()

    @contextmanager
    def act(self) -> Iterator[None]:
        """One run counted by itself, and ended: calls made since the last one, before it began, are left out."""
        self._act.clear()
        yield
        self.end_act()

    def close(self) -> None:
        """Remove the counting hooks from the modules: the census is over."""
        for h in self._hooks:
            h.remove()
        self._hooks = []

    @property
    def idle(self) -> bool:
        """Whether the runs counted called modules and none of them computed anything on the GPU: a model that runs on
        the CPU, on a machine with a GPU."""
        return any(self.acts) and not any(row["gpu"] for act in self.acts for row in act.values())

    def candidates(self, *, min_ms: float = 1.0, most: Optional[int] = 4) -> list[dict]:
        """The modules worth graphing: called more than once in every run counted, with one shape throughout each run,
        at least `min_ms` of GPU time per run, and something computed on the GPU. The outermost of nested ones, the
        slowest first, at most `most` (None: all of them)."""
        return self._rows(2, min_ms, most)

    def called(self, *, min_ms: float = 1.0, most: Optional[int] = None) -> list[dict]:
        """The outermost modules every run counted calls at least once, with one shape throughout each run, and at
        least `min_ms` of time per run: where a model spends its time when no module of it is called again. The
        slowest first, at most `most` (None: all of them)."""
        return self._rows(1, min_ms, most)

    def _rows(self, calls: int, min_ms: float, most: Optional[int]) -> list[dict]:
        if not self.acts:
            return []
        paths = set.intersection(*(set(a) for a in self.acts))
        ok = {p for p in paths if all(a[p]["calls"] >= calls and a[p]["one_shape"] for a in self.acts)
              and any(a[p]["gpu"] for a in self.acts)}
        outer = {p for p in ok if not any(_within(p, q) for q in ok)}
        rows = [{"path": p, "calls": min(a[p]["calls"] for a in self.acts),
                 "ms": round(sorted(a[p]["ms"] for a in self.acts)[len(self.acts) // 2], 2)} for p in outer]
        rows = [r for r in rows if r["ms"] >= min_ms]
        return sorted(rows, key=lambda r: -r["ms"])[:most]


def _within(path: str, other: str) -> bool:
    """Whether the module at `path` is inside the one at `other` ("" is the model itself, which holds every other)."""
    return path != other and (other == "" or path.startswith(other + "."))


class Calls:
    """The calls a run makes to its torch modules' methods - a module's forward, or a method of it the code calls
    directly (`sample_actions`, `get_action`) - each with where it was called from, found by Python's profiler while the
    model runs (`with calls.run(): model(...)`). The modules are those under `roots`, as Census takes them; a method of
    torch itself (a module's __call__, its hooks) is not counted.

    WHY the profiler and not forward hooks: a policy's whole run is often a method that is not a forward (a flow model's
    sampling loop, its noise drawn in it), which no hook sees; the profiler sees every Python call, and only the calls
    whose `self` is one of the model's modules are kept. `gpu`: as _gpu_counted takes it.
    WHY none made in a function torch.compile compiled is counted, but its module's path kept (`compiled`): its frames
    are calls to the profiler too, and a graph put in front of one is compiled with it. WHY a call that launches CUDA
    graphs of the policy's own - torch.compile's, or torch.cuda's - says so (`replays`): one captured around another
    fails, or ends the process."""

    # What launches no graph in torch's files of CUDA graphs: transformers asks the first for each mask it makes
    _ASKS = ("is_current_stream_capturing", "mark_step_begin")

    def __init__(self, roots: dict[str, object], *, gpu: Optional[str] = None) -> None:
        import torch

        self._gpu = _gpu_counted(gpu)
        self._paths: dict[int, str] = {}
        for root, module in roots.items():
            for name, sub in module.named_modules():
                self._paths.setdefault(id(sub), f"{root}.{name}" if root and name else name or root)
        self._torch = os.path.dirname(torch.__file__) + os.sep
        self.acts: list[list[dict]] = []
        self._stack: list = []
        self._act: list[dict] = []
        code = os.path.dirname(torch.__file__)
        self._compile = os.path.join(code, "_dynamo", "eval_frame.py")
        self._graphs = {os.path.join(code, "cuda", "graphs.py"), os.path.join(code, "_inductor", "cudagraph_trees.py")}
        self._inside = None                       # the frame of the compiled function under way, and the module that
        self._wrapped: Optional[str] = None       # is torch.compile's around one, where it is one's
        self.compiled: set[str] = set()
        self._launched: set[str] = set()          # the modules, and the methods, that launched graphs of their own

    @contextmanager
    def run(self) -> Iterator[None]:
        """A context in which the calls are counted, as one run: `with calls.run(): model(...)`."""
        self._stack, self._act = [], []
        previous = sys.getprofile()
        sys.setprofile(self._hook)
        try:
            yield
        finally:
            sys.setprofile(previous)
            self.acts.append(self._act)

    def _hook(self, frame, event, arg) -> None:
        if event == "call":
            code = frame.f_code
            if code.co_filename in self._graphs and self._launches(frame):
                self._launched.update(_method(path, name) for _, path, name, _, _ in self._stack)
                self._launched.update(() if self._wrapped is None else (self._wrapped,))
            elif code.co_filename == self._compile and self._inside is None and code in _compiled_calls():
                self._inside = frame
                self._wrapped = next((path for at in (frame, frame.f_back) if at is not None and (
                    path := self._paths.get(id(at.f_locals.get("self")))) is not None), None)
            if not code.co_argcount or code.co_varnames[0] != "self" or code.co_filename.startswith(self._torch):
                return
            path = self._paths.get(id(frame.f_locals.get("self")))
            if path is not None and self._inside is not None:
                self.compiled.add(path)
            elif path is not None:
                parent = self._stack[-1][3] if self._stack else None
                self._stack.append((frame, path, code.co_name, len(self._act), time.perf_counter()))
                self._act.append({"path": path, "method": code.co_name, "parent": parent, "ms": 0.0, "gpu": False})
        elif event == "return" and frame is self._inside:
            self._inside = self._wrapped = None
        elif event == "return" and self._stack and self._stack[-1][0] is frame:
            _, _, _, index, started = self._stack.pop()
            self._act[index].update(ms=(time.perf_counter() - started) * 1e3,          # `arg`: what it returned
                                    gpu=not self._gpu or _computes((), arg, self._gpu))

    def _launches(self, frame) -> bool:
        """Whether a call in torch's files of CUDA graphs launches one that none can be captured around: not one of this
        file's own (a policy may install() them itself), whose module runs in eager mode in another's capture."""
        while frame is not None and frame.f_code.co_filename in self._graphs:
            if frame.f_code.co_name in self._ASKS:
                return False
            frame = frame.f_back
        return frame is None or frame.f_code.co_filename != Graphed.__call__.__code__.co_filename

    def outermost(self, *, most: Optional[int] = 4) -> list[dict]:
        """The calls worth a whole graph, in the order to try them: each made the same number of times in every run
        counted and returning something computed on the GPU, the outermost first (those no other counted call made),
        then the calls they made, the slowest first within each; at most `most` (None: all of them). Each as {"path":
        the module's path, or its method's (`model.sample_actions`), "calls": per run, "ms": its time in the first run,
        all its calls', "within": the paths of the calls that each of them was made in, there}."""
        if not self.acts:
            return []
        counts = [defaultdict(int) for _ in self.acts]
        for counted, act in zip(counts, self.acts):
            for call in act:
                counted[(call["path"], call["method"])] += 1
        on_gpu = {(call["path"], call["method"]) for act in self.acts for call in act if call["gpu"]}
        steady = {k for k in counts[0] if k in on_gpu and all(c.get(k) == counts[0][k] for c in counts)}
        first, rows, seen = self.acts[0], [], set()

        def named(call: dict) -> str:
            return _method(call["path"], call["method"])

        def within(call: dict) -> list[str]:
            made_in = None if call["parent"] is None else first[call["parent"]]
            return [] if made_in is None else [named(made_in), *within(made_in)]

        took: dict = defaultdict(float)
        made_in: dict = {}
        for call in first:
            key = (call["path"], call["method"])
            if key in steady:
                took[key] += call["ms"]
                around = within(call)
                made_in[key] = [path for path in made_in.get(key, around) if path in around]

        for depth_of in _depths(first):
            level = sorted(((i, c) for i, c in enumerate(first) if depth_of(i)), key=lambda ic: -ic[1]["ms"])
            for _, call in level:
                key = (call["path"], call["method"])
                if key in steady and key not in seen:
                    seen.add(key)
                    rows.append({"path": named(call), "calls": counts[0][key], "ms": round(took[key], 2),
                                 "within": made_in[key]})
        return rows[:most]

    def replays(self, path: str) -> bool:
        """Whether the call at `path` - a module's, or a method's of one - launched CUDA graphs of the policy's own, or
        a module in it did."""
        return any(own == path or _within(own, path) for own in self._launched)

    def ran(self, compiled: Mapping[str, Compiled]) -> dict[str, Compiled]:
        """`compiled` (compiled_in) as the runs ran it: without the modules they called as those are written, and those
        in them; what is left with none is left out.
        WHY: a policy may compile what its acts do not run so - torch.compile(model) compiles the model's forward alone,
        and an act that calls its `sample_actions` runs all of it as it is written -, whose modules are any others."""
        inside = set().union(*(part.inside for part in compiled.values()))
        called = {call["path"] for act in self.acts for call in act}
        tops = {path for i, path in self._paths.items() if i in inside and path in called}
        plain = {i for i, path in self._paths.items() if i in inside and _under(path, tops)
                 and not _under(path, self.compiled)}
        return {path: part._replace(inside=part.inside - plain) for path, part in compiled.items()
                if not part.inside or part.inside - plain}


def _under(path: str, tops: set) -> bool:
    """Whether the module at `path` is one of those at `tops`, or inside one."""
    return "" in tops or path in tops or any(path[:i] in tops for i, c in enumerate(path) if c == ".")


@functools.lru_cache(maxsize=1)
def _compiled_calls() -> frozenset:
    """The code of what torch.compile puts in front of a function. torch.compiler.disable's is in the same file, and
    what it is in front of runs as it is written."""
    from torch._dynamo.eval_frame import _TorchDynamoContext

    return frozenset(c for c in _TorchDynamoContext.__call__.__code__.co_consts if isinstance(c, types.CodeType))


def _method(path: str, name: str) -> str:
    """The path of a module's method `name`: the module's own for its forward."""
    return path if name == "forward" else f"{path}.{name}" if path else name


def _depths(act: list[dict]):
    """For the calls of one run, a test per depth - the outermost calls first, then the calls they made, and so on."""
    depth: list[int] = []
    for call in act:
        depth.append(0 if call["parent"] is None else depth[call["parent"]] + 1)
    for d in range(max(depth, default=-1) + 1):
        yield lambda i, d=d: depth[i] == d
