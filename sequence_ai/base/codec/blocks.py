"""
Observe blocks: an episode's large arrays, bytes and text crossing to its worker once - what a robot's SDK puts in place
of one whose content its worker already holds, and what the worker turns back - so a sliding window of frames, or a
large input sent again with every observation, goes up once.

In one sentence: the SDK, packing an observation for its worker, cuts each unmarked numpy array, bytes or str of
MIN_BLOCK_BYTES or more into blocks - an array stacked along its first axis, 2 to SPLIT_MAX slices each of
MIN_BLOCK_BYTES or more, a block a slice; a str of MIN_TEXT_BYTES or more, for a worker that says it takes those
(contract.dataplane TEXT_FORMAT) - each named by the first ID_BYTES of its sha256 (block_id) → puts a reference
in its place (encode) → its post carries the content of each block its worker does not hold (ObserveRequest.blocks), as
both sides count what the worker holds (Retention) → the worker keeps each episode's blocks and, as each observation's
turn comes, in order, turns its references back into what the robot built (decode): arrays read-only, as msgpack_io
reads them, bytes, str - so its policy is handed the bytes the robot sent.

A reference, inside the observation's msgpack (`blocks`: the ids, each ID_BYTES bin, in order):
  {"__seq__": "array", "v": 1, "type": numpy's string for its dtype, "shape": [...], "blocks": [id, ...]}
  {"__seq__": "bytes", "v": 1, "blocks": [id]}
  {"__seq__": "str", "v": 1, "blocks": [id]}                       the text's UTF-8
WHY by content, not by key or place: a window's frames change places as it slides, and the user names its own keys;
only the bytes say a frame was sent before. WHY cut a stacked window by its first axis: as it slides, the stacked array
is new every time - a slice of it is not. WHY the robot decides what is held, by a rule both count alike: asking the
worker would add a round trip to every observation.
A worker that lacks a block after all - restarted, another one, past what it keeps - answers frames_missing, and the
robot sends again with every block's content: never a wrong observation, only that once more bytes.
WHY the observation format's reserved key: marked (codec/marked.py) and compressed (codec/compressed.py) items already
take a map with "__seq__"; a reference is never inside either, and neither is cut into blocks.

    encoded, contents, used = encode(observation)          # the SDK, packing it
    observation = decode(encoded, table)                    # the worker, at its turn: table maps id -> content
"""
from __future__ import annotations

import hashlib
import sys
from collections import deque
from typing import Any, Iterable, Mapping

from sequence_ai.base.codec.compressed import is_compressed
from sequence_ai.base.codec.marked import MARK, is_marked

__all__ = ["ID_BYTES", "KEEP_OBSERVATIONS", "KINDS", "MIN_BLOCK_BYTES", "MIN_TEXT_BYTES", "MOST_TEXTS", "SPLIT_MAX",
           "VERSION", "BlocksError", "MissingBlock", "Retention", "block_id", "cut", "decode", "encode", "ids_of",
           "is_reference"]

KINDS = ("array", "bytes", "str")
VERSION = 1
ID_BYTES = 16
MIN_BLOCK_BYTES = 16 * 1024
MIN_TEXT_BYTES = 1024
MOST_TEXTS = 1024
SPLIT_MAX = 64
KEEP_OBSERVATIONS = 8


class BlocksError(ValueError):
    """A reference that does not read: a kind or version not taken, ids that are not ID_BYTES bin, a shape and dtype
    that do not match the blocks' bytes."""


class MissingBlock(BlocksError):
    """A reference naming a block its worker does not hold (`block`): its robot sends it again, with the content."""

    def __init__(self, block: bytes) -> None:
        super().__init__(f"a block this worker does not hold: {bytes(block).hex()}")
        self.block = bytes(block)


def block_id(data: bytes | bytearray | memoryview) -> bytes:
    """A block's name: the first ID_BYTES of its content's sha256 - whose OpenSSL implementation runs on a CPU's SHA
    instructions (Apple M, ARMv8.2 with crypto - Jetson Orin's generation -, x86 with SHA-NI) about three times as
    fast as blake2b."""
    return hashlib.sha256(data).digest()[:ID_BYTES]


def is_reference(value: Any) -> bool:
    return isinstance(value, dict) and value.get(MARK) in KINDS


def cut(value: Any, text_from: int = MIN_BLOCK_BYTES) -> "list[bytes] | None":
    """The blocks a value is sent as - its content, or an array stacked along its first axis a slice each - or None for
    one that is no block: smaller than MIN_BLOCK_BYTES, or a str than `text_from`, of another type, or an array whose
    bytes do not stand for its values (numpy's object dtype)."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        data = bytes(value)
        return [data] if len(data) >= MIN_BLOCK_BYTES else None
    if isinstance(value, str):
        data = value.encode("utf-8")
        return [data] if len(data) >= text_from else None
    np = sys.modules.get("numpy")
    if not isinstance(value, getattr(np, "ndarray", ())) or value.dtype.hasobject or value.nbytes < MIN_BLOCK_BYTES:
        return None
    data = np.ascontiguousarray(value)
    if data.ndim >= 2 and 2 <= data.shape[0] <= SPLIT_MAX and data.nbytes // data.shape[0] >= MIN_BLOCK_BYTES:
        return [data[i].tobytes() for i in range(data.shape[0])]
    return [data.tobytes()]


def encode(value: Any, text_from: int = MIN_BLOCK_BYTES) -> "tuple[Any, dict[bytes, bytes], list[bytes]]":
    """`value` with every block it holds - in dicts, lists and tuples at any depth, never inside a marked or compressed
    item - put as its reference (tuples become lists, as msgpack writes them); the blocks' contents by id; and every id
    it used, in order, once each. A value that holds none is handed back as it is, the same object."""
    contents: dict[bytes, bytes] = {}
    used: list[bytes] = []

    def walk(v: Any) -> Any:
        if isinstance(v, dict):
            if is_marked(v) or is_compressed(v) or is_reference(v):
                return v
            out = {k: walk(x) for k, x in v.items()}
            return out if any(out[k] is not v[k] for k in v) else v
        if isinstance(v, (list, tuple)):
            out = [walk(x) for x in v]
            return out if isinstance(v, tuple) or any(a is not b for a, b in zip(out, v)) else v
        parts = cut(v, text_from if len(used) < MOST_TEXTS else MIN_BLOCK_BYTES)
        if parts is None:
            return v
        ids = []
        for part in parts:
            bid = block_id(part)
            if bid not in contents:
                contents[bid] = part
                used.append(bid)
            ids.append(bid)
        if isinstance(v, str):
            return dict([(MARK, "str"), ("v", VERSION), ("blocks", ids)])
        if isinstance(v, (bytes, bytearray, memoryview)):
            return dict([(MARK, "bytes"), ("v", VERSION), ("blocks", ids)])
        return dict([(MARK, "array"), ("v", VERSION), ("type", v.dtype.str), ("shape", list(v.shape)),
                     ("blocks", ids)])

    return walk(value), contents, used


def ids_of(value: Any) -> list[bytes]:
    """Every block id `value`'s references name, in order, once each - what turning it back needs."""
    seen: dict[bytes, None] = {}

    def walk(v: Any) -> None:
        if is_reference(v):
            for bid in _ids(v):
                seen.setdefault(bid, None)
        elif isinstance(v, dict) and not (is_marked(v) or is_compressed(v)):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)

    walk(value)
    return list(seen)


def decode(value: Any, table: Mapping[bytes, Any]) -> Any:
    """`value` with every reference turned back from `table` (id → the block's content) into what the robot built: an
    array read-only, its dtype and shape the reference's - a stacked one put together once, the only copy - bytes, or
    str. The same objects where it holds none. MissingBlock for a block `table` lacks; BlocksError for a reference that
    does not read."""
    def walk(v: Any) -> Any:
        if isinstance(v, dict):
            if is_reference(v):
                return _value(v, table)
            if is_marked(v) or is_compressed(v):
                return v
            out = {k: walk(x) for k, x in v.items()}
            return out if any(out[k] is not v[k] for k in v) else v
        if isinstance(v, list):
            out = [walk(x) for x in v]
            return out if any(a is not b for a, b in zip(out, v)) else v
        return v

    return walk(value)


def _ids(ref: dict) -> list[bytes]:
    if ref.get("v") != VERSION:
        raise BlocksError(f"a {ref.get(MARK)} reference of version {ref.get('v')!r}: {VERSION} is read")
    ids = ref.get("blocks")
    if not isinstance(ids, list) or not ids or not all(isinstance(b, (bytes, bytearray)) and len(b) == ID_BYTES
                                                       for b in ids):
        raise BlocksError(f"a {ref.get(MARK)} reference whose blocks are not a list of {ID_BYTES}-byte ids")
    return [bytes(b) for b in ids]


def _value(ref: dict, table: Mapping[bytes, Any]) -> Any:
    kind, ids = ref[MARK], _ids(ref)
    parts = []
    for bid in ids:
        part = table.get(bid)
        if part is None:
            raise MissingBlock(bid)
        parts.append(part)
    if kind in ("bytes", "str"):
        if len(parts) != 1:
            raise BlocksError(f"a {kind} reference of {len(parts)} blocks: one is read")
        return bytes(parts[0]) if kind == "bytes" else bytes(parts[0]).decode("utf-8")
    np = _numpy()
    if np is None:
        raise BlocksError("an array reference, and no numpy to make it with")
    from sequence_ai.base.msgpack_io import MsgpackError, _dtype

    shape = ref.get("shape")
    if not isinstance(shape, list) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
        raise BlocksError("an array reference whose shape is not a list of non-negative ints")
    try:
        dtype = _dtype(ref.get("type"))
    except MsgpackError as exc:
        raise BlocksError(f"an array reference: {exc}") from None
    data = parts[0] if len(parts) == 1 else b"".join(bytes(p) for p in parts)
    if dtype.itemsize * int(np.prod(shape, dtype=np.int64)) != len(data):
        raise BlocksError(f"an array reference of {dtype} and shape {shape} whose blocks hold {len(data)} bytes")
    out = np.frombuffer(data, dtype=dtype).reshape(shape)
    out.flags.writeable = False
    return out


class Retention:
    """The blocks an episode's worker holds, as the robot and the worker both count them: those the last `keep`
    observations that used any block used, in the observations' order - an observation of no block (its joints alone,
    an instruction) moves nothing. The robot sends the content of each block an observation uses that is not held
    (holds) before it; the worker, turning each observation back in order, keeps what is held after it (use)."""

    def __init__(self, keep: int = KEEP_OBSERVATIONS) -> None:
        self._recent: deque = deque(maxlen=keep)

    def holds(self, bid: bytes) -> bool:
        return any(bid in used for used in self._recent)

    def held(self) -> set:
        return set().union(*self._recent) if self._recent else set()

    def use(self, ids: Iterable[bytes]) -> set:
        """An observation's blocks, in its turn: the ids held no more after it (its worker drops their contents)."""
        ids = frozenset(ids)
        if not ids:
            return set()
        before = self.held()
        self._recent.append(ids)
        return before - self.held()


def _numpy():
    """numpy where it is installed, to read an array reference."""
    try:
        import numpy as np
    except ImportError:
        return None
    return np
