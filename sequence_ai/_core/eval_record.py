"""
An eval episode's record read back: what its policy was sent and what it answered, step by step, as `sequence eval report
--records` saved each episode (eval-<id>-<n>.rec.zst) before evals went
.

In one sentence: the file's first bytes say its version → version 1 is one zstd stream of entries, and version 2 an index
and the parts it names, its entries one zstd stream and each camera its frames' H.264 → the entries are decompressed as
they are read, each a 4-byte length and that many bytes of msgpack, never the file whole → an observe entry's camera
reference is given back what the policy got: a marked camera's H.264 item as it went, an unmarked camera's frame, decoded
in order from the camera's own stream, as an RGB array.

WHY the frame as an array: an unmarked camera went to the policy as raw pixels, and the record keeps them as H.264 - what
was sent is told again, less what the H.264 lost and the alpha of an RGBA frame, not as a video item the policy never saw.
WHY decoded in order, a frame at a time: a stream is decoded from its keyframe on, an episode's cameras come to gigabytes
as arrays, and the reader that takes an episode's entries one after another asks for each frame once.

"""
from __future__ import annotations

import json
import struct
from typing import Any, BinaryIO, Iterator, Optional

from sequence_ai._core import msgpack_io
from sequence_ai.errors import MissingPackage

MAGIC = b"SEQREC2\n"
ZSTD = b"\x28\xb5\x2f\xfd"
_LEN = struct.Struct(">I")
_ENTRY_MOST = 1024 * 1024 * 1024
_MARK = "__seq__"


def is_record(path: str) -> bool:
    """Whether `path` begins as an eval's record, of either version."""
    with open(path, "rb") as f:
        head = f.read(len(MAGIC))
    return head == MAGIC or head[:len(ZSTD)] == ZSTD


def read(path: str) -> Iterator[dict]:
    """The entries of an eval's record, in order: an "episode" header, "observe", "act" and "plan" entries as they came,
    a "result" at the end. MsgpackError for a file that is no record or is cut short inside an entry."""
    with open(path, "rb") as f:
        head = f.read(len(MAGIC))
        if head == MAGIC:
            yield from _version2(path, f)
        elif head[:len(ZSTD)] == ZSTD:
            f.seek(0)
            yield from _entries(path, f)
        else:
            raise msgpack_io.MsgpackError(f"{path} is no eval record: it begins with neither version's first bytes")


def _version2(path: str, f: BinaryIO) -> Iterator[dict]:
    """A version 2 file's entries, each observation's camera references filled from the cameras' parts."""
    size = f.read(_LEN.size)
    if len(size) < _LEN.size:
        raise msgpack_io.MsgpackError(f"{path} is no eval record: it ends before its index")
    (n,) = _LEN.unpack(size)
    raw = f.read(n)
    base = len(MAGIC) + _LEN.size + n
    try:
        if len(raw) < n:
            raise ValueError("cut short")
        index = json.loads(raw)
        entries, cameras = index["entries"], index["cameras"]
        start, size = base + int(entries["at"]), int(entries["bytes"])
        rows = [dict(c) for c in cameras]
    except (ValueError, KeyError, TypeError) as exc:
        raise msgpack_io.MsgpackError(f"{path} is no eval record: its index does not read ({exc})") from None
    with open(path, "rb") as units:
        streams = [_Camera(units, base + int(c["at"]), c) for c in rows]
        for entry in _entries(path, _Part(f, start, size)):
            if entry.get("kind") == "observe":
                entry["observation"] = _filled(entry.get("observation"), streams)
            yield entry


def _entries(path: str, source: Any) -> Iterator[dict]:
    """The entries of a zstd stream of them, each read as it is asked for."""
    reader = _unzipped(source)
    while True:
        head = _exactly(reader, _LEN.size)
        if not head:
            return
        if len(head) < _LEN.size:
            raise msgpack_io.MsgpackError(f"{path} is cut short inside an entry")
        (n,) = _LEN.unpack(head)
        if n > _ENTRY_MOST:
            raise msgpack_io.MsgpackError(f"{path} holds no entry of {n} bytes: it is no eval record past here")
        body = _exactly(reader, n)
        if len(body) < n:
            raise msgpack_io.MsgpackError(f"{path} is cut short inside an entry")
        yield msgpack_io.unpack(body)


def _exactly(reader: Any, n: int) -> bytes:
    """`n` bytes of `reader`, fewer only at its end."""
    out = bytearray()
    while len(out) < n:
        got = reader.read(n - len(out))
        if not got:
            break
        out += got
    return bytes(out)


def _unzipped(source: Any) -> Any:
    """A reader of what `source`'s zstd holds: Python 3.14's compression.zstd, else zstandard, installed with this package."""
    try:
        from compression import zstd
    except ImportError:
        pass
    else:
        return zstd.ZstdFile(source)
    try:
        import zstandard
    except ImportError:
        raise MissingPackage("an eval's record is zstd, which needs zstandard",
                             hint="pip install zstandard") from None
    return zstandard.ZstdDecompressor().stream_reader(source)


class _Part:
    """A bounded read of `size` bytes of `f` from `start`, read as a file of them: the entries part of a version 2 file."""

    def __init__(self, f: BinaryIO, start: int, size: int) -> None:
        self._f, self._left = f, size
        f.seek(start)

    def read(self, n: int = -1) -> bytes:
        got = self._f.read(self._left if n is None or n < 0 else min(n, self._left))
        self._left -= len(got)
        return got


class _Camera:
    """One camera of a version 2 file: its row of the index, its access units in the file, and - for an unmarked camera
    - its frames, decoded in order as they are asked for."""

    def __init__(self, f: BinaryIO, start: int, row: dict) -> None:
        self._f, self._row = f, row
        sizes = [int(n) for n in row.get("sizes") or []]
        self.frames = len(sizes)
        self._at = []
        for n in sizes:
            self._at.append((start, n))
            start += n
        self._ctx: Any = None
        self._fed = self._decoded = 0
        self._ready: list = []
        self._last: tuple[int, Any] = (-1, None)

    @property
    def marked(self) -> bool:
        return self._row.get("source") == "marked"

    def unit(self, k: int) -> Optional[bytes]:
        """Its k-th access unit; None for a frame its stream lost (the row's "error")."""
        if k >= self.frames:
            return None
        at, n = self._at[k]
        self._f.seek(at)
        return self._f.read(n)

    def frame(self, k: int) -> Any:
        """Its k-th frame, HxWx3 uint8 RGB; None for one its stream lost. Asked in order, as an episode's entries come:
        one already passed is an error, never an array of another."""
        if self._last[0] == k:
            return self._last[1]
        if k >= self.frames:
            return None
        if k < self._decoded:
            raise msgpack_io.MsgpackError(f"a frame of camera {self._row.get('key')} is asked again, out of its order")
        while self._decoded <= k and (self._fed < self.frames or self._ready):
            if self._ready:
                self._decoded += 1
                got = self._ready.pop(0)
                if self._decoded > k:
                    self._last = (k, got.to_ndarray(format="rgb24"))
                    return self._last[1]
                continue
            self._feed()
        return None

    def _feed(self) -> None:
        """The next access unit to the decoder, and what it gives back to what is ready to be asked for; after the last,
        the frames the decoder still holds."""
        try:
            import av
        except ImportError:
            raise MissingPackage(
                "an eval's record keeps its unmarked cameras as H.264, which decoding needs PyAV",
                hint="pip install -U sequence-ai, on Python 3.10 or later (3.11 or later on Windows on ARM)") from None
        if self._ctx is None:
            self._ctx = av.CodecContext.create("h264", "r")
            self._ctx.thread_count = 1
        data = self.unit(self._fed)
        self._fed += 1
        try:
            self._ready += self._ctx.decode(av.Packet(data))
            if self._fed == self.frames:
                self._ready += self._ctx.decode(None)
        except av.error.FFmpegError as exc:
            raise msgpack_io.MsgpackError(f"frame {self._fed - 1} of camera {self._row.get('key')} does not decode: "
                                          f"{exc}") from None


def _filled(value: Any, cameras: list) -> Any:
    """`value` with each camera reference in it - {"__seq__", "camera", "frame"} - given back what the policy got."""
    if isinstance(value, dict):
        if value.get(_MARK) is not None and "camera" in value and "frame" in value:
            return _given(value, cameras)
        return {k: _filled(v, cameras) for k, v in value.items()}
    if isinstance(value, list):
        return [_filled(v, cameras) for v in value]
    return value


def _given(ref: dict, cameras: list) -> Any:
    """What `ref` stands for: a marked camera's H.264 item as it went to the policy, its access unit its data; an unmarked
    one's frame, its RGB array cropped to the frame's own sides. A frame a stream lost is the item without its data, or
    None."""
    camera = cameras[int(ref["camera"])]
    k = int(ref["frame"])
    if camera.marked:
        out = {name: v for name, v in ref.items() if name not in ("camera", "frame")}
        data = camera.unit(k)
        return {**out, "data": data} if data is not None else out
    frame = camera.frame(k)
    return None if frame is None else frame[:int(ref["h"]), :int(ref["w"])]
