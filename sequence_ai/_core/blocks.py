"""
An observation's large arrays, bytes and text sent once an episode, at the robot (sequence_ai.base codec.blocks is the
worker's half, byte for byte the same format; the SDK keeps its own, as it does msgpack_io: nothing of the platform's
packages on a robot's act path).

In one sentence: observe() cuts each unmarked numpy array, bytes or str of
MIN_BLOCK_BYTES or more into blocks - an array stacked along its first axis, 2 to SPLIT_MAX slices each of
MIN_BLOCK_BYTES or more, a block a slice - each named by the first ID_BYTES of its sha256, on the robot's own thread
(Cut) → its frame carries references in their place → its post (observe_stream) carries the content of each block its
worker does not hold, as both sides count it (Retention: what the last KEEP_OBSERVATIONS observations that used a block
used), each compressed where that pays (compress.Squeeze) → the worker turns each frame back as its turn comes; one that
lacks a block refuses the episode's next act from it (409 frames_missing), and the robot sends from there with every
block. One whose blocks its worker would have no room for goes whole (Table).

What a frame's references look like is codec.blocks': {"__seq__": "array", "v": 1, "type", "shape", "blocks": [id,
...]}, {"__seq__": "bytes", "v": 1, "blocks": [id]}, {"__seq__": "str", "v": 1, "blocks": [id]}.
"""
from __future__ import annotations

import hashlib
import sys
from collections import deque
from typing import Any, Iterable, Optional

from . import msgpack_io as _msgpack

MARK = "__seq__"
KINDS = ("array", "bytes", "str")
VERSION = 1
ID_BYTES = 16
MIN_BLOCK_BYTES = 16 * 1024
SPLIT_MAX = 64
KEEP_OBSERVATIONS = 8




TABLE_BYTES = 48 * 1024 * 1024


def block_id(data: bytes) -> bytes:
    """A block's name: the first ID_BYTES of its content's sha256 (sequence_ai.base codec.blocks.block_id)."""
    return hashlib.sha256(data).digest()[:ID_BYTES]


def cut(value: Any) -> "Optional[list[bytes]]":
    """The blocks a value is sent as - its content, or an array stacked along its first axis a slice each - or None for
    one that is no block (sequence_ai.base codec.blocks.cut, the same rule)."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        data = bytes(value)
        return [data] if len(data) >= MIN_BLOCK_BYTES else None
    if isinstance(value, str):
        data = value.encode("utf-8")
        return [data] if len(data) >= MIN_BLOCK_BYTES else None
    np = sys.modules.get("numpy")
    if np is None or not isinstance(value, np.ndarray) or value.dtype.hasobject or value.nbytes < MIN_BLOCK_BYTES:
        return None
    data = np.ascontiguousarray(value)
    if data.ndim >= 2 and 2 <= data.shape[0] <= SPLIT_MAX and data.nbytes // data.shape[0] >= MIN_BLOCK_BYTES:
        return [data[i].tobytes() for i in range(data.shape[0])]
    return [data.tobytes()]


def encode(value: Any) -> "tuple[Any, dict[bytes, bytes], list[bytes], dict[bytes, tuple]]":
    """`value` - an observation, its markers encoded - with every block it holds, in dicts, lists and tuples at any
    depth and never inside a map of the observation format's own (a marked or compressed item), put as its reference
    (tuples become lists, as msgpack writes them); the blocks' contents by id; every id it used, in order, once each;
    and each id's place in it (the path its compressing is decided by, compress.Squeeze). The same object where it
    holds none."""
    contents: dict[bytes, bytes] = {}
    used: list[bytes] = []
    paths: dict[bytes, tuple] = {}
    return _put(value, (), contents, used, paths), contents, used, paths


def _put(v: Any, path: tuple, contents: dict, used: list, paths: dict) -> Any:
    """encode's, of the value at `path`. A function of its own: one inside encode would hold itself, and what each
    observation was cut into, till the garbage collector came by."""
    if isinstance(v, dict):
        if MARK in v:
            return v
        out = {k: _put(x, path + (k,), contents, used, paths) for k, x in v.items()}
        return out if any(out[k] is not v[k] for k in v) else v
    if isinstance(v, (list, tuple)):
        out = [_put(x, path + (i,), contents, used, paths) for i, x in enumerate(v)]
        return out if isinstance(v, tuple) or any(a is not b for a, b in zip(out, v)) else v
    parts = cut(v)
    if parts is None:
        return v
    ids = []
    for part in parts:
        bid = block_id(part)
        if bid not in contents:
            contents[bid] = part
            used.append(bid)
            paths[bid] = path
        ids.append(bid)
    if isinstance(v, str):
        return dict([(MARK, "str"), ("v", VERSION), ("blocks", ids)])
    if isinstance(v, (bytes, bytearray, memoryview)):
        return dict([(MARK, "bytes"), ("v", VERSION), ("blocks", ids)])
    return dict([(MARK, "array"), ("v", VERSION), ("type", v.dtype.str), ("shape", list(v.shape)), ("blocks", ids)])


def decode(value: Any, contents: dict) -> Any:
    """`value` with every reference turned back from `contents` into what was cut (inline)."""
    if isinstance(value, dict):
        if value.get(MARK) in KINDS:
            data = b"".join(bytes(contents[bytes(b)]) for b in value["blocks"])
            if value[MARK] == "bytes":
                return data
            if value[MARK] == "str":
                return data.decode("utf-8")
            import numpy as np

            return np.frombuffer(data, dtype=np.dtype(value["type"])).reshape(value["shape"])
        if MARK in value:
            return value
        return {k: decode(v, contents) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v, contents) for v in value]
    return value


def inline(frame: bytes, contents: dict) -> bytes:
    """A packed frame ({"seq", "inputs"}) whose inputs hold references, packed again with each turned back: one kept
    for the episode's next act, as its worker went as it was cut, and no worker counts what it holds yet."""
    from . import observe_stream as _observe

    f = _msgpack.unpack(frame)
    return _observe.frame(f["seq"], _observe.packed(decode(f["inputs"], contents)))


def whole(inputs: bytes, contents: dict, squeeze: Any = None) -> bytes:
    """An observation's packed inputs with each reference in them turned back, packed again: its large items compressed
    where that pays (`squeeze`), as they go where nothing is cut."""
    value = decode(_msgpack.unpack(inputs), contents)
    return _msgpack.pack(value if squeeze is None else squeeze.apply(value))


class Held:
    """The blocks of an episode its robot counts on its worker holding: those its newest observation used, and those
    the ones before it did, newest first, as far as they all come to TABLE_BYTES - of the last KEEP_OBSERVATIONS that
    used any (Retention, the worker's own count). What it no longer counts on goes again with the next that names it.
    WHY TABLE_BYTES: a worker that says whether it has room (observe_stream.ROOM_FORMAT) lets go of the blocks used
    longest ago where new ones need theirs, past MAX_STREAM_BYTES, and these are used last - with as many bytes left as
    may be on their way. One that names a block let go of is refused, its act with it, and sent again whole. A worker
    that lets go of none holds at least these: Table keeps its robot to what it can hold."""

    def __init__(self) -> None:
        self._recent: deque = deque(maxlen=KEEP_OBSERVATIONS)

    def held(self) -> "dict[bytes, int]":
        out: dict = {}
        for n, used in enumerate(reversed(self._recent)):
            more = sum(size for bid, size in used.items() if bid not in out)
            if n and sum(out.values()) + more > TABLE_BYTES:
                break
            out.update(used)
        return out

    def use(self, sizes: "dict[bytes, int]") -> None:
        if sizes:
            self._recent.append(sizes)

    def copy(self) -> "Held":
        out = Held()
        out._recent.extend(self._recent)
        return out


class Table:
    """How many bytes of an episode's blocks a worker that makes no room for new ones holds (Held says which does), as
    Retention counts them, and whether an observation's go there too (takes): with room for them within TABLE_BYTES
    beside the last KEEP_OBSERVATIONS observations' that used any, as its worker holds both while it takes it."""

    def __init__(self) -> None:
        self._recent: deque = deque(maxlen=KEEP_OBSERVATIONS)

    def takes(self, contents: "dict[bytes, bytes]") -> bool:
        """Whether the next observation's blocks go to its worker, and then counted as held there: False has it sent
        whole, and moves nothing."""
        held: dict = {}
        for used in self._recent:
            held.update(used)
        new = sum(len(c) for b, c in contents.items() if b not in held)
        if sum(held.values()) + new > TABLE_BYTES:
            return False
        self._recent.append({b: len(c) for b, c in contents.items()})
        return True


class Cut:
    """One observation's cutting at observe(), in place of its compressing (marked_observe.packed's `squeeze`): its
    blocks put as references, then the rest compressed where that pays (`squeeze`); what it cut kept for the stream (`last`: used, contents, paths) - again if its observation is
    encoded again before it is numbered."""

    def __init__(self, squeeze: Any = None) -> None:
        self._squeeze = squeeze
        self.last: "Optional[tuple[list[bytes], dict[bytes, bytes], dict[bytes, tuple]]]" = None

    def apply(self, value: Any) -> Any:
        encoded, contents, used, paths = encode(value)
        self.last = (used, contents, paths) if used else None
        return encoded if self._squeeze is None else self._squeeze.apply(encoded)


class Retention:
    """The blocks an episode's worker holds, as the robot and the worker both count them (sequence_ai.base
    codec.blocks.Retention, the same rule): those the last `keep` observations that used any block used, in their
    order; an observation of no block moves nothing."""

    def __init__(self, keep: int = KEEP_OBSERVATIONS) -> None:
        self._recent: deque = deque(maxlen=keep)

    def holds(self, bid: bytes) -> bool:
        return any(bid in used for used in self._recent)

    def held(self) -> set:
        return set().union(*self._recent) if self._recent else set()

    def use(self, ids: Iterable[bytes]) -> set:
        ids = frozenset(ids)
        if not ids:
            return set()
        before = self.held()
        self._recent.append(ids)
        return before - self.held()
