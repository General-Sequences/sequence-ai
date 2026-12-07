"""
Compressed observe items: what a robot's SDK puts in place of a large array or bytes of its observe data when sending it
compressed saves more upload time than compressing it costs, and what a worker turns back - losslessly, so every reader
after the worker is handed the bytes the robot built.



In one sentence: the robot's SDK compresses an unmarked numpy array or bytes of 16 KiB or more with zstd level 1 (zlib
level 1 where it has no zstd) and puts the map below in its place → as a post comes, before anything keeps it, expand() turns every map back into the array or
bytes it was (np.frombuffer: read-only, as msgpack_io reads an array) and says how many bytes that added.

The map, version 1 (inside the observe body's msgpack; `data` is bin):
  {"__seq__": "compressed", "v": 1, "codec": "zstd" | "zlib", "n": <bytes before>, "data": <compressed>}
      bytes as they were
  ... and "type": numpy's string for its dtype, "shape": the array's - an array, its data C-ordered
`n` is checked against the bytes the data turns back into, and against the most one item may hold (the bytes of an
episode's observations a worker keeps): a map that says less than it holds is refused rather than decompressed past it.

WHY the observation format's reserved key: marked items (codec/marked.py) already take a map with "__seq__", so one key
is reserved in observe data, not two; a compressed item is never inside a marked one - the SDK compresses after encoding
its markers and leaves their maps as they are - and expand() does not look inside one.
WHY decompressed as the post comes, at the parent: the stream, Field data and the standby's saves all read a post's
frames as it comes, and each must keep the robot's data, not the wire's.

    wire = compress(frame, "zstd")                       # a reference encoder (the SDK has its own, with its rule)
    value, grew = expand(post_inputs, limit=64 << 20)    # the worker, as a post comes
"""
from __future__ import annotations

import zlib
from typing import Any

from sequence_ai.base.codec.marked import MARK, is_marked

__all__ = ["CODECS", "KIND", "VERSION", "CompressedError", "compress", "expand", "holds", "is_compressed"]

KIND = "compressed"
VERSION = 1
CODECS = ("zstd", "zlib")
_LEVEL = 1


class CompressedError(ValueError):
    """A compressed item that does not read: an unknown codec, data that does not turn back into the `n` bytes it says,
    an `n` past the limit, or an array's type or shape that does not fit them."""


def is_compressed(value: Any) -> bool:
    return isinstance(value, dict) and value.get(MARK) == KIND


def _stdlib_zstd():
    """Python 3.14's compression.zstd, where zstandard is not installed: with neither, ModuleNotFoundError names
    zstandard - the package to install below 3.14, where `pip install -U sequence-ai` brings it - never `compression`,
    which no pip install gives."""
    try:
        from compression import zstd
    except ImportError:
        raise ModuleNotFoundError("No module named 'zstandard'", name="zstandard") from None
    return zstd


def _zstd():
    """zstd's (compress, decompress) - zstandard's, else Python 3.14's compression.zstd. The decompress takes the bytes
    the item says it holds and refuses a frame whose header says other: a header is what sizes the buffer."""
    try:
        import zstandard

        def unzstd(b: bytes, n: int) -> bytes:
            said = zstandard.frame_content_size(b)
            if said not in (-1, n):
                raise CompressedError(f"a zstd item whose frame says {said} bytes and whose map says {n}")
            return zstandard.ZstdDecompressor().decompress(b, max_output_size=n)

        return (lambda b: zstandard.ZstdCompressor(level=_LEVEL).compress(b), unzstd)
    except ImportError:
        zstd = _stdlib_zstd()

        def unzstd(b: bytes, n: int) -> bytes:
            said = zstd.get_frame_info(b).decompressed_size
            if said not in (None, n):
                raise CompressedError(f"a zstd item whose frame says {said} bytes and whose map says {n}")
            d = zstd.ZstdDecompressor()
            raw = d.decompress(b, max_length=n)
            if not d.eof:
                raise CompressedError(f"a zstd item that holds more than the {n} bytes it says")
            return raw

        return (lambda b: zstd.compress(b, level=_LEVEL), unzstd)


def compress(value: Any, codec: str = "zstd") -> dict:
    """`value` - a numpy array or bytes - as its compressed item: a reference encoder, for tests and the platform's own
    senders; the robot's SDK decides by its own rule what to compress."""
    import numpy as np

    if isinstance(value, np.ndarray):
        raw = np.ascontiguousarray(value).tobytes()
        extra = {"type": value.dtype.str, "shape": list(value.shape)}
    else:
        raw, extra = bytes(value), {}
    if codec == "zstd":
        data = _zstd()[0](raw)
    elif codec == "zlib":
        data = zlib.compress(raw, _LEVEL)
    else:
        raise CompressedError(f"no codec {codec!r}: {', '.join(CODECS)}")
    return dict([(MARK, KIND), ("v", VERSION), ("codec", codec), ("n", len(raw)), *extra.items(), ("data", data)])


def _raw(item: dict, limit: int) -> bytes:
    codec, n, data = item.get("codec"), item.get("n"), item.get("data")
    if codec not in CODECS:
        raise CompressedError(f"a compressed item of codec {codec!r}: {', '.join(CODECS)} are read")
    if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= limit:
        raise CompressedError(f"a compressed item of {n!r} bytes: at most {limit} are taken")
    if not isinstance(data, (bytes, bytearray)):
        raise CompressedError("a compressed item whose data is not bytes")
    try:
        if codec == "zstd":
            raw = _zstd()[1](bytes(data), n)
        else:
            d = zlib.decompressobj()
            raw = d.decompress(bytes(data), n)
            if d.unconsumed_tail or not d.eof:
                raise CompressedError(f"a zlib item that holds more than the {n} bytes it says")
    except CompressedError:
        raise
    except Exception as exc:
        raise CompressedError(f"a {codec} item that does not read: {exc}") from None
    if len(raw) != n:
        raise CompressedError(f"a {codec} item of {len(raw)} bytes that says it holds {n}")
    return raw


def _value(item: dict, limit: int) -> Any:
    raw = _raw(item, limit)
    if "type" not in item and "shape" not in item:
        return raw
    import numpy as np

    from sequence_ai.base.msgpack_io import MsgpackError, _dtype

    shape = item.get("shape")
    if not isinstance(shape, list) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
        raise CompressedError("a compressed array whose shape is not a list of non-negative ints")
    try:
        dtype = _dtype(item.get("type"))
    except MsgpackError as exc:
        raise CompressedError(f"a compressed array: {exc}") from None
    if dtype.itemsize * int(np.prod(shape, dtype=np.int64)) != len(raw):
        raise CompressedError(f"a compressed {dtype} array of shape {shape} that holds {len(raw)} bytes")
    return np.frombuffer(raw, dtype=dtype).reshape(shape)


def expand(value: Any, *, limit: int) -> "tuple[Any, int]":
    """`value` with every compressed item in it - in dicts and lists at any depth, never inside a marked item - turned
    back into the array or bytes it was, the same objects where none is; and how many bytes that added. `limit`: the
    most bytes one item may turn back into. CompressedError for an item that does not read."""
    grew = [0]

    def walk(v: Any) -> Any:
        if isinstance(v, dict):
            if is_compressed(v):
                out = _value(v, limit)
                grew[0] += max(0, int(v["n"]) - len(v["data"]))
                return out
            if is_marked(v) or not holds(v):
                return v
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v] if holds(v) else v
        return v

    return walk(value), grew[0]


def holds(value: Any) -> bool:
    """Whether `value` holds a compressed item - in dicts and lists at any depth, not inside a marked item."""
    if isinstance(value, dict):
        return is_compressed(value) or (not is_marked(value) and any(holds(v) for v in value.values()))
    if isinstance(value, list):
        return any(holds(v) for v in value)
    return False
