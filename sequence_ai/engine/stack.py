# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A @seq.concurrent policy's acts as one batch, and its batched answer back as one answer per act - what a server does
for an infer that does not say collate=False (engine.adapter RegisteredAdapter.infer_batch), a deployment's worker and
a policy server of your own alike.

In one sentence: stack(items) walks the acts' inputs side by side → a mapping key by key, a list as one more axis, each
array, tensor or number stacked along a new first axis (B, ...), text and anything else kept as a list of B → windows
whose first axis differs padded with zeros to the longest, `<key>_mask` beside them, (B, L) and True where real, and
pictures of different sizes or types never one batch, a key not every act sends a list with None where one sent none →
unstack(out, n) splits the answer along its first axis into the n acts' answers.

WHY the server's, not the policy author's: an author writes the batched model once and is handed the batch stacked,
unless the infer says @seq.concurrent(collate=False), which hands it the list. A batch goes in a size @seq.concurrent
lists, and acts of one that set other inference parameters go in a call of their own, padded to a listed size by the
adapter (RegisteredAdapter._stacked). WHY masked, not refused, where a window's first axis differs: a window is
shorter at an episode's start, and a model compiled for fixed shapes takes one shape a batch - a model whose requests
may lack a camera masks it the same way, True where real.

WHY a picture is never padded, nor stacked with one of another type: a policy reads all of it, as it reads one act's
alone. Its first axis is its height or its channels, never time: padded, the shorter of two pictures of one width would
be handed to the model with black rows under it, and one of three channels with an empty fourth, with no error. And a
policy tells by its type what a picture's values are - uint8's are divided by 255, uint16's depth is in millimeters -
and stacking it with a picture of another type changes the type and not the values. Acts that do not stack are answered
apart, each as it is alone (RegisteredAdapter._apart).
"""
from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import Any

from .owned import own

# How long each side of an array of two axes is, at the least, for it to be taken for a picture whatever its type
# (_picture): a window of vectors, or a sentence's embeddings, has a shorter side. A smaller picture of floats, which
# its shape cannot tell from a window, is one once its channel is an axis too: (height, width, 1).
PICTURE_SIDE = 64

# The words every refusal ends with: what an author does about acts that do not stack.
_ESCAPE = ("or declare @seq.concurrent(sizes=[...], collate=False) and the policy's infer is handed the acts as a "
           "list, to batch in its own code")


class Unstackable(ValueError):
    """The acts of a batch cannot be one: said in words, with what to do about it."""


def stack(items: list) -> Any:
    """The acts' inputs as one batch: a mapping key by key, a list as one more axis, each array, tensor or number
    stacked along a new first axis (B, ...) - tensors on the first one's device - and text or anything else kept as a
    list of B. Windows whose first axis differs - arrays that are no picture (_picture) - are padded with zeros to the
    longest, with `<key>_mask` beside them: (B, L), True where the row is real. Raises Unstackable for acts that cannot
    be one batch, as pictures, or windows of them, of different sizes or types cannot."""
    rows = list(items)
    if not rows:
        raise Unstackable("a batch of no acts")
    batch, lengths = _stack(rows, "")
    if lengths is not None:
        raise Unstackable(f"the acts are arrays whose first axis differs and which have no key a mask could stand "
                          f"beside: send each act's inputs as a dict, {_ESCAPE}")
    return batch


def shape(value: Any) -> tuple:
    """What of an act's inputs decides which others they stack with - the keys of its mappings, the lengths of its lists
    and the shapes of its arrays, a number an array of none, with the types of its pictures - to compare and to hash:
    acts of one shape stack together, unless none of them stacks at all."""
    if isinstance(value, Mapping):
        return "mapping", frozenset((key, shape(item)) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return "list", tuple(shape(item) for item in value)
    if not _numeric(value):
        return "other", ()
    return "array", _axes(value), str(value.dtype) if _pictures(value) else ""


def unstack(out: Any, n: int) -> list:
    """A batched answer as one answer per act, in the order stack took them: each array or tensor split along its first
    axis, each mapping key by key, each tuple item by item; a list is one entry an act already, and a number, a string
    or None is every act's. Any other object - a robot-arm preset's ActionChunk - is one act's answer: a batch of more
    than one answers a list of them, never one handed to every act."""
    if isinstance(out, Mapping):
        parts = {key: unstack(value, n) for key, value in out.items()}
        return [{key: part[i] for key, part in parts.items()} for i in range(n)]
    if isinstance(out, tuple):
        parts = [unstack(value, n) for value in out]
        make = getattr(type(out), "_make", tuple)              # a namedtuple stays one
        return [make(part[i] for part in parts) for i in range(n)]
    if isinstance(out, list):
        if len(out) != n:
            raise Unstackable(f"the policy's infer answered a list of {len(out)} for a batch of {n} acts: answer one "
                              f"batch whose arrays have {n} rows, or a list of {n}")
        return list(out)
    shape = getattr(out, "shape", None)
    if shape is not None and len(shape) >= 1:
        if shape[0] != n:
            raise Unstackable(f"the policy's infer answered an array of {shape[0]} rows for a batch of {n} acts: its "
                              f"first axis is the batch's")
        return [out[i] for i in range(n)]
    if n > 1 and not isinstance(out, (str, bytes, bool, int, float, complex, type(None))):
        raise Unstackable(f"the policy's infer answered one {type(out).__name__} for a batch of {n} acts: answer a "
                          f"list of {n}, one an act, or one batch whose arrays have {n} rows")
    return [out] * n


def _at(where: str) -> str:
    return f"at {where}, " if where else ""


def _stack(rows: list, where: str) -> tuple[Any, list[int] | None]:
    """The acts' values at one place (`where`, its keys joined by dots) side by side, as one: the batch's value, and
    each act's length along the first axis when those differ (None when they do not)."""
    first = rows[0]
    if isinstance(first, Mapping):
        return _stack_mappings(rows, where), None
    if isinstance(first, (list, tuple)):
        return _stack_lists(rows, where)
    if _numeric(first):
        return _stack_arrays(rows, where)
    return [own(r) for r in rows], None         # the batch's own, as what is stacked is: each act's is its server's


def _stack_mappings(rows: list, where: str) -> dict:
    """The acts' dicts key by key, every key any of them sends. A key not every act sends comes as a list, None where
    an act sent none, never stacked - an array is not made up for an act that sent none: pi05-droid-qwen's robots send
    a prompt connected to it and none through its planner, and both may share a copy's batch."""
    for r in rows:
        if not isinstance(r, Mapping):
            raise Unstackable(f"{_at(where)}one act has {type(r).__name__} where another has a dict: {_ESCAPE}")
    keys = list(dict.fromkeys(key for r in rows for key in r))
    out: dict = {}
    for key in keys:
        if any(key not in r for r in rows):
            out[key] = [own(r.get(key)) for r in rows]
            continue
        value, lengths = _stack([r[key] for r in rows], f"{where}.{key}" if where else str(key))
        out[key] = value
        if lengths is not None:
            mask = f"{key}_mask"
            if mask in keys:
                raise Unstackable(f"{_at(where)}{mask} is a key of the acts already, and the mask that says which of "
                                  f"{key}'s rows are real would replace it: rename it, {_ESCAPE}")
            out[mask] = _mask(value, lengths)
    return out


def _stack_lists(rows: list, where: str) -> tuple[Any, list[int] | None]:
    """Each act's list as one more axis: its entries stacked along a first axis of their own - alike in shape within one
    act - then the acts' stacks side by side, as arrays of that shape are."""
    inner = []
    for r in rows:
        if not isinstance(r, (list, tuple)):
            raise Unstackable(f"{_at(where)}one act has {type(r).__name__} where another has a list: {_ESCAPE}")
        if not r:
            raise Unstackable(f"{_at(where)}one act's list is empty and has no shape to stack: {_ESCAPE}")
        value, lengths = _stack(list(r), where)
        if lengths is not None:
            raise Unstackable(f"{_at(where)}one act's list holds arrays whose first axis differs; only the list's own "
                              f"length may differ between acts: {_ESCAPE}")
        inner.append(value)
    if isinstance(inner[0], list):                  # text and the like: each act's list as it was
        return [list(own(r)) for r in rows], None
    return _stack(inner, where)


def _numeric(v: Any) -> bool:
    """A number, or an array or tensor (anything with a shape and a dtype): what stacks."""
    return isinstance(v, (bool, int, float, complex)) or (hasattr(v, "shape") and hasattr(v, "dtype"))


def _axes(value: Any) -> tuple:
    """An array's shape; none for a number."""
    return tuple(getattr(value, "shape", ()))


def _picture(value: Any) -> bool:
    """Whether an array may be one picture, its first axis its height or its channels: three axes of any type - color
    or not, channels last or first - or two, where its type is a gray or a depth picture's or a mask's - unsigned, or
    bool - or each side is PICTURE_SIDE or more. One axis, and two of other types and sizes, are vectors and windows of
    them; four or more, windows of pictures, their first axis time or the camera. A window of three axes is taken for a
    picture too: where it is shorter, its act is answered apart, never padded."""
    axes = _axes(value)
    if len(axes) != 2:
        return len(axes) == 3
    kind = str(value.dtype).rpartition(".")[2]                          # numpy's "uint16", torch's "torch.uint16"
    return kind.startswith(("uint", "bool")) or min(axes) >= PICTURE_SIDE


def _pictures(value: Any) -> bool:
    """Whether an array may hold pictures: one (_picture), or a window of them."""
    return len(_axes(value)) > 3 or _picture(value)


def _torch(values: list) -> Any:
    """The torch module, when any of `values` is one of its tensors."""
    torch = sys.modules.get("torch")
    return torch if torch is not None and any(isinstance(v, torch.Tensor) for v in values) else None


def _stack_arrays(rows: list, where: str) -> tuple[Any, list[int] | None]:
    for r in rows:
        if not _numeric(r):
            raise Unstackable(f"{_at(where)}one act has {type(r).__name__} where another has a number or an array: "
                              f"{_ESCAPE}")
    torch = _torch(rows)
    if torch is not None:
        device = next(r.device for r in rows if isinstance(r, torch.Tensor))
        arrays = [r if isinstance(r, torch.Tensor) else torch.as_tensor(r, device=device) for r in rows]
        joined = torch.stack
    else:
        import numpy as np

        arrays = [np.asarray(r) for r in rows]
        joined = np.stack
    shapes = [tuple(a.shape) for a in arrays]
    if len(set(shapes)) > 1:
        listed = ", ".join(str(s) for s in sorted(set(shapes)))
        if any(_picture(a) for a in arrays):
            raise Unstackable(f"{_at(where)}arrays of shapes {listed} cannot be one batch, as a picture is never "
                              f"padded: send pictures of one size, {_ESCAPE}")
        if any(len(s) != len(shapes[0]) or not s or s[1:] != shapes[0][1:] for s in shapes):
            raise Unstackable(f"{_at(where)}arrays of shapes {listed} cannot be one batch, as only their first axis "
                              f"may differ (padded, with a mask beside it): {_ESCAPE}")
    if any(a.dtype != arrays[0].dtype for a in arrays) and any(_pictures(a) for a in arrays):
        types = ", ".join(sorted({str(a.dtype).removeprefix("torch.") for a in arrays}))
        raise Unstackable(f"{_at(where)}arrays of {types} cannot be one batch, as a picture's type says what its "
                          f"values are: send pictures of one type, {_ESCAPE}")
    if torch is not None:
        dtype = arrays[0].dtype
        for a in arrays[1:]:
            dtype = torch.promote_types(dtype, a.dtype)
        arrays = [a.to(device=device, dtype=dtype) for a in arrays]
    if len(set(shapes)) == 1:
        return joined(arrays), None
    longest = max(s[0] for s in shapes)
    return joined([_pad(a, longest, torch) for a in arrays]), [s[0] for s in shapes]


def _pad(a: Any, length: int, torch: Any) -> Any:
    """`a` with rows of zeros after it, `length` long along its first axis."""
    more = length - a.shape[0]
    if not more:
        return a
    if torch is not None:
        return torch.cat([a, a.new_zeros((more, *a.shape[1:]))])
    import numpy as np

    return np.concatenate([a, np.zeros((more, *a.shape[1:]), dtype=a.dtype)])


def _mask(value: Any, lengths: list[int]) -> Any:
    """(B, L): True where an act's first axis has a real row, False where it was padded."""
    torch = _torch([value])
    if torch is not None:
        steps = torch.arange(value.shape[1], device=value.device)
        return steps[None, :] < torch.as_tensor(lengths, device=value.device)[:, None]
    import numpy as np

    return np.arange(value.shape[1])[None, :] < np.asarray(lengths)[:, None]
