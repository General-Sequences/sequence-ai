# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What a policy's code is handed of what its server keeps - an episode's latest observation, and the record of its last
minute: a copy that is the policy's own, which it may write into, from as many threads as it likes. What the server
keeps is never handed out, so whatever a policy does to what it is handed, its next call, another robot's act and the
record read what the robot sent.

    self._infer(own(latest))             # a call's observation, copied as the call is made
    episode.state["seq.observations"]    # Steps: {step: frame}, each frame read from it a copy of its own (read)

In one sentence: each call of the policy's code - an act, one run again after its batch failed, an observe function's, a
warm-up's, a speed-up's trial - is handed own(value): its dicts, lists and tuples made anew and each array, tensor,
buffer, number of numpy's and bytes in them copied, at any depth; text and Python's own numbers, which nothing can write
into, as they are → a record is read a value at a time (read): a small one copied whole, as a plain dict or list, a
large one a Lazy or a LazyList, whose own values are copied as they are read - so a policy that reads one number of each
of 900 observations copies no picture → in a record, the `data` of a marked item (sequence_ai.base.codec.marked: a video
frame, a depth map or a tactile picture, compressed) is the one thing handed as it is kept, and is not to be written
into: it is decoded before any use, and copying a minute of it at each act would be tens of megabytes.

WHY a copy, not an array marked read-only: torch.from_numpy writes through one, as torch.frombuffer writes into bytes
and into a number of numpy's, and a dict or a list has no such mark. A policy that normalises its picture in place would
answer each act of one observation from what its last call left.
WHY as the call is made, not as the observation is kept or its act arrives: a call that failed may have written into
what it was handed, and its act, run again, reads the observation as its robot sent it.
WHY a small value is copied whole: that takes no longer than making it lazy, and it is then a plain dict or list.
WHY what to copy of a step is worked out as the step is kept (_maker): a policy may read every step of a minute at each
act, and what the server keeps never changes, so each read only copies - about a microsecond a step.
WHY a Lazy holds a mark in the place of each value it has not read, and never the server's value: whichever thread
reads, writes or takes away at once, none can come by what the server keeps, and all that read one value are handed one
copy, the first made (_take). Nothing here waits for another thread, so a large copy holds up no other read.
"""
from __future__ import annotations

import copy
import dataclasses
import sys
from collections.abc import Callable, ItemsView, ValuesView
from functools import partial
from typing import Any

import numpy as np

try:
    from sequence_ai.base.codec.marked import is_marked
except ImportError:                     # not installed (Python 3.9): no robot's stream, so no marked item, reaches it
    def is_marked(value: Any) -> bool:
        """Whether a robot's stream marked `value` as one of its compressed items: never here, on Python 3.9, where
        the contract sequence_ai.base is not and no robot's stream reaches it."""
        return False

__all__ = ["Lazy", "LazyList", "Seen", "Steps", "own", "read"]

# What nothing can write into: handed as it is.
_FIXED = frozenset({type(None), bool, int, float, complex, str})
# The most read() copies whole, in bytes of arrays, tensors, buffers and bytes: a few microseconds' worth.
SMALL = 1 << 16


# ── a copy ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def own(value: Any) -> Any:
    """`value` as the policy's own: every dict, list, tuple and set in it made anew, as its own class, and every array,
    tensor, buffer, number of numpy's and bytes copied - one that is there twice, twice, as it would come off the wire.
    Of any other object, a dataclass's and a pydantic model's fields are each copied so, and the rest is as
    copy.deepcopy copies it - which keeps bytes as they are - or as it is where it cannot be copied (an open file)."""
    kind = type(value)
    if kind in _FIXED:
        return value
    if isinstance(value, np.ndarray):
        # its memory laid out as it was, and its class kept
        return _objects(value) if value.dtype.hasobject else value.copy(order="K")
    if kind is dict:
        return {key: item if type(item) in _FIXED else own(item) for key, item in value.items()}
    if kind is list:
        return [item if type(item) in _FIXED else own(item) for item in value]
    if kind is tuple:
        return tuple([own(item) for item in value])
    if kind is bytes:
        return bytes(memoryview(value))             # bytes(value) and copy.deepcopy(value) are value itself
    if isinstance(value, np.generic):
        return value.copy()
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        return value.detach().clone()
    if kind is memoryview:
        return _buffer(value)
    try:
        return _other(value)
    except Exception:  # noqa: BLE001 - what cannot be copied, which no robot sends: handed as it is
        return value


def _objects(array: Any) -> Any:
    """An array that holds objects, each of them own()'s."""
    if array.dtype != object or not array.ndim:
        return copy.deepcopy(array)
    mine = array.copy(order="K")
    for at in np.ndindex(array.shape):
        mine[at] = own(array[at])
    return mine


def _buffer(view: memoryview) -> memoryview:
    """A memoryview over a writable copy of what `view` shows, its format and shape kept where they can be."""
    mine = memoryview(bytearray(view.tobytes()))
    try:
        return mine.cast(view.format, view.shape) if view.ndim and view.nbytes else mine
    except (TypeError, ValueError):                 # a format memoryview has no cast to: its bytes
        return mine


def _other(value: Any) -> Any:
    """Any other object, copied (own)."""
    kind = type(value)
    if kind in _READERS:
        return copy.deepcopy(value)                 # a plain dict, list or tuple of what it reads
    if isinstance(value, tuple):
        return tuple.__new__(kind, map(own, value))                                 # a namedtuple
    if isinstance(value, (set, frozenset)):
        return kind(map(own, value))
    if isinstance(value, dict):
        mine = copy.copy(value)
        for key in list(mine):
            mine[key] = own(mine[key])
        return mine
    if isinstance(value, list):
        mine = copy.copy(value)
        mine[:] = [own(item) for item in mine]
        return mine
    names = set(getattr(value, "__dict__", ()))
    if dataclasses.is_dataclass(value):
        names |= {field.name for field in dataclasses.fields(value)}
    elif hasattr(kind, "model_fields"):
        names |= {"__pydantic_extra__", "__pydantic_private__"}
    else:
        return copy.deepcopy(value)
    mine = copy.copy(value)
    for name in names:
        if hasattr(value, name):
            object.__setattr__(mine, name, own(object.__getattribute__(value, name)))     # a frozen one's too
    return mine


# ── the record, a value at a time ────────────────────────────────────────────────────────────────────────────────────

def read(value: Any) -> Any:
    """`value`, which the server keeps, as a policy reads it: own(value), but for the `data` of the marked items in it,
    where that copies SMALL bytes at most, else a Lazy for a dict and a LazyList for a list, each of their own values
    read so in turn as it is read."""
    kind = type(value)
    if kind in _FIXED:
        return value
    if (kind is dict or kind is list) and _room(value, SMALL) < 0:
        return Lazy.over(value) if kind is dict else LazyList.over(value)
    return _whole(value)


def _compressed(value: dict) -> bool:
    """Whether a dict is a marked item whose `data` the platform compressed."""
    return "data" in value and is_marked(value)


def _whole(value: Any) -> Any:
    """own(value), but for the `data` of each marked item in it, as it is kept."""
    kind = type(value)
    if kind is dict:
        if _compressed(value):
            return {key: item if key == "data" or type(item) in _FIXED else own(item) for key, item in value.items()}
        return {key: item if type(item) in _FIXED else _whole(item) for key, item in value.items()}
    if kind is list:
        return [item if type(item) in _FIXED else _whole(item) for item in value]
    return own(value)


def _maker(value: Any) -> Any:
    """What makes _whole(value) anew each time it is called, worked out once: a call copies, and weighs nothing. Each
    part of `value` it hands as it is, it hands because it is so at this call: what the server keeps never changes."""
    kind = type(value)
    if kind is dict:
        whole = _compressed(value)                  # all of it but its data copied as own copies it, as _whole does
        parts = [(key, partial(own, item) if whole else _maker(item)) for key, item in value.items()
                 if type(item) not in _FIXED and not (whole and key == "data")]
        return partial(_filled, value.copy, parts) if parts else value.copy
    if kind is list:
        parts = [(at, _maker(item)) for at, item in enumerate(value) if type(item) not in _FIXED]
        return partial(_filled, value.copy, parts) if parts else value.copy
    if kind is np.ndarray and not value.dtype.hasobject:
        return partial(value.copy, "K")
    return partial(own, value)


def _makers(value: dict) -> dict:
    """{key: what makes read(value[key]) anew}, of each value of a large dict that is not read as it is."""
    return {key: partial(read, item) if (type(item) is dict or type(item) is list) and _room(item, SMALL) < 0
            else _maker(item) for key, item in value.items() if type(item) not in _FIXED}


def _filled(shallow: Any, parts: list) -> Any:
    """A dict's or a list's shallow copy, each of its `parts` made anew in it."""
    mine = shallow()
    for at, made in parts:
        mine[at] = made()
    return mine


def _room(value: Any, room: int) -> int:
    """`room` less the bytes _whole(value) would copy, counted until it is below 0."""
    kind = type(value)
    if kind is dict or kind is list or kind is tuple:
        skip = kind is dict and _compressed(value)  # its data, which is not copied
        for key, item in (value.items() if kind is dict else enumerate(value)):
            if type(item) not in _FIXED and not (skip and key == "data"):
                room = _room(item, room)
                if room < 0:
                    break
        return room
    return room - (len(value) if kind is bytes or kind is bytearray else int(getattr(value, "nbytes", 0) or 0))


class _Mark:
    """What a Lazy or a LazyList holds in the place of a value it has not read: in a LazyList, the place it has in what
    the server keeps (`at`), which goes with it as it is moved."""

    __slots__ = ("at",)

    def __init__(self, at: Any = None) -> None:
        self.at = at


_UNREAD, _NONE = _Mark(), object()


def _take(lazy: Any, at: Any) -> Any:
    """The copy of what is kept at `at` (a Lazy's key, a LazyList's place) that everyone who reads it is handed: made by
    the first of them, or, of copies made at once, the first that was finished (setdefault is one step)."""
    mine = lazy._mine.get(at, _NONE)
    if mine is not _NONE:
        return mine
    made = lazy._made.get(at) if lazy._made is not None else None
    return lazy._mine.setdefault(at, read(lazy._kept[at]) if made is None else made())


class _Values(ValuesView):
    __slots__ = ()

    def __iter__(self):
        return (self._mapping._opened(key, held) for key, held in list(dict.items(self._mapping)))

    def __reversed__(self):
        return (self._mapping._opened(key, held) for key, held in list(dict.items(self._mapping))[::-1])


class _Items(ItemsView):
    __slots__ = ()

    def __iter__(self):
        return ((key, self._mapping._opened(key, held)) for key, held in list(dict.items(self._mapping)))

    def __reversed__(self):
        return ((key, self._mapping._opened(key, held)) for key, held in list(dict.items(self._mapping))[::-1])


class _Read(dict):
    """A dict that hands out what it holds only as it opens it (_opened), whichever way it is read: each way takes what
    it holds in one step of dict's own, then opens that. Its values and items are walked over what it held as the walk
    began, as list(a dict's items()) is: another thread may write it meanwhile. A copy of it - pickled, deep - is a
    plain dict."""

    __slots__ = ()

    def _opened(self, key, held):
        raise NotImplementedError

    def __getitem__(self, key):
        return self._opened(key, dict.__getitem__(self, key))

    def __iter__(self):
        # with an __iter__ of its own, what reads a whole dict at once - dict(self), {**self}, self | other, its copy()
        # and another dict's update(self) - reads each value by __getitem__ too
        return dict.__iter__(self)

    def get(self, key, default=None):
        held = dict.get(self, key, _NONE)
        return default if held is _NONE else self._opened(key, held)

    def values(self):
        return _Values(self)

    def items(self):
        return _Items(self)

    def pop(self, key, *default):
        held = dict.pop(self, key, _NONE)
        if held is _NONE:
            return dict.pop(self, key, *default)    # what dict's own does of a key that is not there
        return self._opened(key, held)

    def popitem(self):
        key, held = dict.popitem(self)
        return key, self._opened(key, held)

    def setdefault(self, key, default=None):
        return self._opened(key, dict.setdefault(self, key, default))

    def __reduce__(self):
        return dict, (dict(self),)


class Steps(_Read):
    """{step: value}, a record of an episode's as its policy reads it: what a step holds is read (read) anew each time,
    so what a policy writes into one is its own alone - a small one by what put worked out it copies (_maker). The
    server's own reads and writes are put, kept, drop and oldest_first."""

    __slots__ = ("_made",)                          # {step: (a dict or a small value put there, what reads it)}

    def __init__(self, *args) -> None:
        dict.__init__(self, *args)
        self._made: dict = {}

    def _opened(self, step, held):
        made = self._made.get(step)
        # what a policy put at a step itself, or a value of another thread's put meanwhile, is read as it is now
        return made[1]() if made is not None and made[0] is held else read(held)

    def put(self, step: int, value: Any) -> None:
        """`value` kept at `step`, itself."""
        _in_trees()
        kind = type(value)
        if kind in _FIXED:
            self._made.pop(step, None)
        elif _room(value, SMALL) >= 0:
            self._made[step] = (value, _maker(value))
        elif kind is dict:
            self._made[step] = (value, partial(Lazy.over, value, _makers(value)))
        else:
            self._made.pop(step, None)              # a large list, array or bytes: read as read() reads it
        dict.__setitem__(self, step, value)

    def kept(self, step: int) -> Any:
        """What is kept at `step`, itself, or None."""
        return dict.get(self, step)

    def drop(self, step: int) -> None:
        """`step` let go."""
        dict.pop(self, step, None)
        self._made.pop(step, None)

    def oldest_first(self) -> list:
        """What each step holds, itself, in the steps' order (list(): another thread writes it)."""
        return [value for _, value in sorted(list(dict.items(self)), key=lambda item: item[0])]


class Lazy(_Read):
    """A dict of a policy's own over a large one the server keeps: each value is read (read) the first time it is read,
    and is this dict's from then on, as is what is written into it. The server's dict never changes, and this one never
    holds a value of it: a mark (_UNREAD) is in its place, read or not."""

    # the server's dict, the copies made of its values by key, and what makes them where Steps.put worked it out
    __slots__ = ("_kept", "_mine", "_made")

    def __init__(self, *args, **kwargs) -> None:    # one made by anyone else holds what it is given
        dict.__init__(self, *args, **kwargs)
        self._kept, self._mine, self._made = {}, {}, None

    @classmethod
    def over(cls, kept: dict, made: dict | None = None) -> "Lazy":
        lazy = cls.__new__(cls)
        dict.update(lazy, dict.fromkeys(kept, _UNREAD))
        lazy._kept, lazy._mine, lazy._made = kept, {}, made
        return lazy

    def _opened(self, key, held):
        return _take(self, key) if held is _UNREAD else held

    def copy(self) -> Lazy:
        """A shallow copy, as dict.copy: what is unread in this one is unread in it too, and is read once for both."""
        lazy = type(self)()
        dict.update(lazy, dict.items(self))         # its marks too: what is unread in it stays so, and is read once
        lazy._kept, lazy._mine, lazy._made = self._kept, self._mine, self._made
        return lazy

    __copy__ = copy

    def __eq__(self, other):
        return dict(self) == other

    def __ne__(self, other):
        return not self == other

    __hash__ = None

    def __repr__(self):
        return repr({key: self._mine.get(key, self._kept[key]) if held is _UNREAD else held
                     for key, held in list(dict.items(self))})


class LazyList(list):
    """A list of a policy's own over a large one the server keeps, its entries read as Lazy reads its values: a mark of
    each entry's place is in its place, read or not, and goes with it as it is moved. What compares entries compares
    those of a plain list of them. A copy of it - pickled, deep - is a plain list."""

    __slots__ = ("_kept", "_mine", "_made")         # the server's list, the copies made of its entries by place, None

    def __init__(self, *args) -> None:
        list.__init__(self, *args)
        self._kept, self._mine, self._made = [], {}, None

    @classmethod
    def over(cls, kept: list) -> "LazyList":
        lazy = cls(map(_Mark, range(len(kept))))
        lazy._kept = kept
        return lazy

    def _opened(self, held):
        return _take(self, held.at) if type(held) is _Mark else held

    def __getitem__(self, i):
        got = list.__getitem__(self, i)
        return [self._opened(held) for held in got] if isinstance(i, slice) else self._opened(got)

    def __iter__(self):
        return (self._opened(held) for held in list.__iter__(self))

    def __reversed__(self):
        return (self._opened(held) for held in list.__reversed__(self))

    def pop(self, i: int = -1) -> Any:
        """The entry at `i` taken out of it, as list.pop: read, if it was not."""
        return self._opened(list.pop(self, i))

    def copy(self) -> LazyList:
        """A shallow copy, as list.copy: what is unread in this one is unread in it too, and is read once for both."""
        lazy = type(self)()
        list.extend(lazy, list.__getitem__(self, slice(None)))
        lazy._kept, lazy._mine, lazy._made = self._kept, self._mine, self._made
        return lazy

    __copy__ = copy

    def remove(self, value: Any) -> None:
        """Its first entry equal to `value` taken out, as list.remove."""
        del self[self.index(value)]

    def sort(self, *, key: Callable[[Any], Any] | None = None, reverse: bool = False) -> None:
        """Its entries in order, as list.sort: each read, to be compared."""
        self[:] = sorted(self, key=key, reverse=reverse)

    def __radd__(self, other):
        return other + list(self)

    def __reduce__(self):
        return list, (list(self),)


def _as_a_plain_list(name: str):
    def method(self, *args) -> Any:
        return getattr(list(self), name)(*[list(arg) if isinstance(arg, LazyList) else arg for arg in args])

    method.__name__ = name
    method.__doc__ = f"As list.{name}, on a plain list of its entries."
    return method


for _name in ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__", "__add__", "__mul__", "__rmul__",
              "__contains__", "__repr__", "count", "index"):
    setattr(LazyList, _name, _as_a_plain_list(_name))


class Seen(tuple):
    """A record's values, oldest first, as a plan reads them: each read (read) anew each time it is read. A copy of it
    is a plain tuple."""

    __slots__ = ()

    def __getitem__(self, i):
        got = tuple.__getitem__(self, i)
        return Seen(got) if isinstance(i, slice) else read(got)

    def __iter__(self):
        return (read(value) for value in tuple.__iter__(self))

    def __add__(self, other):
        return tuple(self) + other

    def __radd__(self, other):
        return other + tuple(self)

    def __mul__(self, times):
        return tuple(self) * times

    __rmul__ = __mul__

    def __reduce__(self):
        return tuple, (tuple(self),)


_READERS = frozenset({Steps, Lazy, LazyList, Seen})


# ── jax's and torch's trees ──────────────────────────────────────────────────────────────────────────────────────────

def _in_jax() -> None:
    from jax import tree_util

    def by_key(read_):
        keys = tuple(sorted(read_))                 # the order a dict's own leaves are in
        return [read_[key] for key in keys], keys

    for cls in (Steps, Lazy):
        tree_util.register_pytree_node(cls, by_key, lambda keys, leaves: dict(zip(keys, leaves)))
    for cls, plain in ((LazyList, list), (Seen, tuple)):
        tree_util.register_pytree_node(cls, lambda read_: (list(read_), None),
                                       lambda _, leaves, plain=plain: plain(leaves))


def _in_torch() -> None:
    from torch.utils import _pytree as tree

    register = getattr(tree, "register_pytree_node", None) or tree._register_pytree_node
    for cls in (Steps, Lazy):
        register(cls, lambda read_: (list(read_.values()), list(read_)), lambda leaves, keys: dict(zip(keys, leaves)))
    for cls, plain in ((LazyList, list), (Seen, tuple)):
        register(cls, lambda read_: (list(read_), None), lambda leaves, _, plain=plain: plain(leaves))


_TREES = {"jax": _in_jax, "torch": _in_torch}       # those not told yet


def _in_trees() -> None:
    """Tell jax's and torch's trees, once each is imported, that what reads a record is a dict, a list or a tuple, so
    that a function mapped over one is mapped over each value in it and gives a plain one back. WHY: they go by a
    value's own class, and take one of another class as a single value - handed whole to the function, or, where the
    function passes over what is no array, back as it was."""
    for name in tuple(_TREES):
        module = sys.modules.get(name)
        if module is None or getattr(getattr(module, "__spec__", None), "_initializing", False):
            continue                                # not imported, or another thread is importing it now
        tell = _TREES.pop(name, None)
        try:
            if tell is not None:
                tell()
        except Exception:  # noqa: BLE001 - a version of it that says this another way: each record is one value to it
            pass
