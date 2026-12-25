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
  ... and "codec": "zstd-diff" | "zlib-diff", "across": <bool> - a camera's picture alone, "type" "|u1" and "shape"
      [height, width, 3], each side PICTURE_MIN_SIDE to PICTURE_MAX_SIDE: its data is that of the picture's differences
      (_differences) - each row less the one above it and, `across`, each pixel less the one before it, then the first
      and the third byte of each pixel less its second, mod 256 -, sent to a worker that names PICTURE_DIFF_FORMAT
      (contract.dataplane) and to no other
`n` is checked against the bytes the data turns back into, and against the most one item may hold (the bytes of an
episode's observations a worker keeps): a map that says less than it holds is refused rather than decompressed past it.

WHY the observation format's reserved key: marked items (codec/marked.py) already take a map with "__seq__", so one key
is reserved in observe data, not two; a compressed item is never inside a marked one - the SDK compresses after encoding
its markers and leaves their maps as they are - and expand() does not look inside one.
WHY decompressed as the post comes, at the parent: the stream, Field data and the standby's saves all read a post's
frames as it comes, and each must keep the robot's data, not the wire's.
WHY the differences have codecs of their own, not a key beside the old ones: a worker built before them refuses a codec
it does not know, where it passes over a key - and would hand its policy the differences as the picture.
WHY these differences: numpy alone turns them back, whole rows at a time, on the worker's one event loop. A video
codec's lossless mode comes to fewer bytes still, and would have it read what a robot sent as video. WHY two ways:
across its rows too a photograph's come to a tenth fewer bytes, a noisy or a drawn picture's to a tenth more.

    wire = compress(frame, "zstd")                       # a reference encoder (the SDK has its own, with its rule)
    value, grew = expand(post_inputs, limit=64 << 20)    # one value
    frames, contents, grew = expand_post(post)           # the worker, as a post comes: within what a post may hold
"""
from __future__ import annotations

import zlib
from typing import Any

from sequence_ai.base.codec.marked import MARK, is_marked
from sequence_ai.base.constants.limits import MAX_POST_BYTES, MAX_POST_ITEMS, MAX_STREAM_BYTES

__all__ = ["CODECS", "KIND", "PICTURE_CODECS", "PICTURE_MAX_SIDE", "PICTURE_MIN_SIDE", "VERSION", "CompressedError",
           "compress", "expand", "expand_post", "holds", "is_compressed", "past_post_limits"]

KIND = "compressed"
VERSION = 1
CODECS = ("zstd", "zlib")
PICTURE_CODECS = ("zstd-diff", "zlib-diff")


PICTURE_MIN_SIDE, PICTURE_MAX_SIDE = 32, 16384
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


def _differences(picture: Any, across: bool) -> Any:
    """A picture's differences - height x width x 3 uint8, C-contiguous -, each byte where the picture's was: `across`,
    each pixel less the one before it in its row, the first as it is; each row less the one above it, the first as it
    is; then of each pixel its first and its third byte less its second, all mod 256. A camera's pixels are much like
    those beside them, and a pixel's colors like each other: what is left is mostly small."""
    import numpy as np

    rows = picture.reshape(len(picture), -1)
    if across:
        left = np.empty_like(rows)
        left[:, :3] = rows[:, :3]
        np.subtract(rows[:, 3:], rows[:, :-3], out=left[:, 3:])
        rows = left
    left = np.empty_like(rows)
    left[0] = rows[0]
    np.subtract(rows[1:], rows[:-1], out=left[1:])
    greens = left & _green(rows.shape[1])
    left[:, :-1] -= greens[:, 1:]
    left[:, 1:] -= greens[:, :-1]
    return left


def _green(size: int) -> Any:
    """What keeps, of a row of `size` bytes, each pixel's second: whole rows are added so, not one byte in three."""
    import numpy as np

    out = np.zeros(size, np.uint8)
    out[1::3] = 255
    return out


def _picture(raw: bytes, height: int, width: int, across: bool) -> Any:
    """The picture whose differences `raw` holds, read-only. Its rows' sums, each of all above it, in about
    2 log2(height) additions of many rows at once - twice the picture's bytes in all - and, `across`, its pixels',
    each of all before it in its row, in log2(width) of the whole picture."""
    import numpy as np

    rows = np.frombuffer(raw, np.uint8).reshape(height, 3 * width).copy()
    greens = rows & _green(3 * width)
    rows[:, :-1] += greens[:, 1:]
    rows[:, 1:] += greens[:, :-1]
    step = 1
    while 2 * step <= height:
        to = rows[2 * step - 1::2 * step]
        to += rows[step - 1::2 * step][:len(to)]
        step *= 2
    while step > 1:
        step //= 2
        to = rows[3 * step - 1::2 * step]
        to += rows[2 * step - 1::2 * step][:len(to)]
    step = 3 if across else 3 * width
    while step < 3 * width:
        rows[:, step:] += rows[:, :-step]
        step *= 2
    rows.flags.writeable = False
    return rows.reshape(height, width, 3)


def compress(value: Any, codec: str = "zstd", *, across: bool = False) -> dict:
    """`value` - a numpy array or bytes; for one of PICTURE_CODECS a picture, height x width x 3 uint8, `across` its
    rows too - as its compressed item: a reference encoder, for tests and the platform's own senders; the robot's SDK
    decides by its own rule what to compress."""
    import numpy as np

    if codec not in (*CODECS, *PICTURE_CODECS):
        raise CompressedError(f"no codec {codec!r}: {', '.join((*CODECS, *PICTURE_CODECS))}")
    if isinstance(value, np.ndarray):
        data = np.ascontiguousarray(value)
        extra = {"type": value.dtype.str, "shape": list(value.shape)}
    else:
        data, extra = bytes(value), {}
    if codec in PICTURE_CODECS:
        extra["across"] = across
        _sides({**extra, "codec": codec, "n": len(data) if isinstance(data, bytes) else data.nbytes})
        data = _differences(data, across)
    raw = data if isinstance(data, bytes) else data.tobytes()
    packed = _zstd()[0](raw) if codec.startswith("zstd") else zlib.compress(raw, _LEVEL)
    return dict([(MARK, KIND), ("v", VERSION), ("codec", codec), ("n", len(raw)), *extra.items(), ("data", packed)])


def _sides(item: dict) -> "tuple[int, int]":
    """The height and width of the picture a PICTURE_CODECS item says it holds: CompressedError where it says no
    picture, or an `n` that is not its bytes."""
    kind, shape, n = item.get("type"), item.get("shape"), item.get("n")
    if kind != "|u1" or not isinstance(shape, list) or len(shape) != 3 or shape[2] != 3 or not all(
            isinstance(d, int) and not isinstance(d, bool) for d in shape) or not all(
            PICTURE_MIN_SIDE <= d <= PICTURE_MAX_SIDE for d in shape[:2]):
        raise CompressedError(f"a {item['codec']} item of type {kind!r} and shape {shape!r}: it holds a picture alone, "
                              f"type '|u1' and shape [height, width, 3], each side {PICTURE_MIN_SIDE} to "
                              f"{PICTURE_MAX_SIDE}")
    if not isinstance(item.get("across"), bool):
        raise CompressedError(f"a {item['codec']} item that does not say whether its differences go across its rows: "
                              f"across {item.get('across')!r}")
    if shape[0] * shape[1] * 3 != n:
        raise CompressedError(f"a {item['codec']} item, a picture of shape {shape}, that says it holds {n!r} bytes")
    return shape[0], shape[1]


def _raw(item: dict, limit: int) -> bytes:
    codec, n, data = item.get("codec"), item.get("n"), item.get("data")
    if codec not in (*CODECS, *PICTURE_CODECS):
        raise CompressedError(f"a compressed item of codec {codec!r}: {', '.join((*CODECS, *PICTURE_CODECS))} are read")
    if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= limit:
        raise CompressedError(f"a compressed item of {n!r} bytes: at most {limit} are taken")
    if not isinstance(data, (bytes, bytearray)):
        raise CompressedError("a compressed item whose data is not bytes")
    try:
        if codec.startswith("zstd"):
            raw = _zstd()[1](bytes(data), n)
        else:
            d = zlib.decompressobj()
            raw = d.decompress(bytes(data), max(n, 1))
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
    if item.get("codec") in PICTURE_CODECS:
        height, width = _sides(item)
        return _picture(_raw(item, limit), height, width, item["across"])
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


def expand_post(post: Any, *, limit: int = MAX_STREAM_BYTES, most: int = MAX_POST_BYTES,
                items: int = MAX_POST_ITEMS) -> "tuple[list, dict, int]":
    """A post's observations (sequence_ai.base.contract.observe.ObserveRequest) with every compressed item in them - its
    frames' inputs, then its blocks' contents - turned back (expand): [(seq, inputs), ...] in order, {block id: its
    bytes}, and how many bytes that added. Each item may turn back into `limit` bytes, and the post's `items` of them
    into `most` in all: CompressedError at the first past either, or that says it holds 0, before any of the post is
    decompressed, by what each map says it holds - expand() refuses one that holds other. ValueError for a block that
    is not ID_BYTES of id and the bytes it holds."""
    from sequence_ai.base.codec.blocks import ID_BYTES

    held = [0, 0]

    def count(v: Any, where: str) -> None:
        if isinstance(v, dict):
            if is_compressed(v):
                n = v.get("n")
                held[0] += 1

                held[1] += n if isinstance(n, int) and not isinstance(n, bool) and 0 <= n <= limit else 0
                if held[0] > items:
                    raise CompressedError(f"compressed item {held[0]} of the post ({where}'s) is past the {items} a "
                                          "post may hold: its sender put more in one post than a worker takes - "
                                          "sequence-ai 0.76.0 and later split their posts to fit on their own: pip "
                                          "install -U sequence-ai")


                if n == 0 and not isinstance(n, bool):
                    raise CompressedError(f"compressed item {held[0]} of the post ({where}'s) says it holds 0 bytes: "
                                          f"one holds 1 to {limit}")
                if held[1] > most:
                    raise CompressedError(f"compressed item {held[0]} of the post ({where}'s) turns its items back "
                                          f"into {held[1]} bytes, past the {most} a post's may come to: its sender "
                                          "put more in one post than a worker takes - sequence-ai 0.76.0 and later "
                                          "split their posts to fit on their own: pip install -U sequence-ai")
            elif not is_marked(v):
                for x in v.values():
                    count(x, where)
        elif isinstance(v, list):
            for x in v:
                count(x, where)

    for f in post.frames:
        count(f.inputs, f"observation {f.seq}")
    for value in post.blocks.values():
        count(value, "a block")
    frames, contents, grew = [], {}, 0
    for f in post.frames:
        inputs, more = expand(f.inputs, limit=limit)
        frames.append((f.seq, inputs))
        grew += more
    for bid, value in post.blocks.items():
        content, more = expand(value, limit=limit)
        if len(bid) != ID_BYTES or not isinstance(content, (bytes, bytearray)):
            raise ValueError(f"a block is {ID_BYTES} bytes of id and the bytes it holds")
        contents[bytes(bid)] = bytes(content)
        grew += more
    return frames, contents, grew


def past_post_limits(post: Any, *, limit: int = MAX_STREAM_BYTES, most: int = MAX_POST_BYTES,
                     items: int = MAX_POST_ITEMS) -> bool:
    """Whether `post` holds over `items` compressed items, or ones whose maps say they come to over `most` bytes, each
    counted as expand_post counts it. WHY apart: expand_post raises the one CompressedError for these and for an item
    that says it holds 0, and a post past them is answered 413 (POST_TOO_LARGE), its episode whole, where one that does
    not read is answered 400."""
    held = [0, 0]

    def count(v: Any) -> None:
        if isinstance(v, dict):
            if is_compressed(v):
                n = v.get("n")
                held[0] += 1
                held[1] += n if isinstance(n, int) and not isinstance(n, bool) and 0 <= n <= limit else 0
            elif not is_marked(v):
                for x in v.values():
                    count(x)
        elif isinstance(v, list):
            for x in v:
                count(x)

    for f in post.frames:
        count(f.inputs)
    for value in post.blocks.values():
        count(value)
    return held[0] > items or held[1] > most


def holds(value: Any) -> bool:
    """Whether `value` holds a compressed item - in dicts and lists at any depth, not inside a marked item."""
    if isinstance(value, dict):
        return is_compressed(value) or (not is_marked(value) and any(holds(v) for v in value.values()))
    if isinstance(value, list):
        return any(holds(v) for v in value)
    return False
