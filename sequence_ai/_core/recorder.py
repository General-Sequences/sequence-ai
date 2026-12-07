"""
A recording in a file: one msgpack map after another behind a header - what a policy server of your own's recorder saves
(sequence_ai.network.record.save, from serve()'s GET /record), what sequence_ai.read_record reads back, and what `sequence data
export` turns into a dataset. (The platform's recorder of a robot's steps - sequence_ai.record, `sequence robot record`, a
robot's Record - went with recording.)
"""
from __future__ import annotations

import time
from typing import IO, Iterator, Optional

from . import msgpack_io


FORMAT = 1
_READ_CHUNK = 4 * 1024 * 1024
_ITEM_MOST = 1024 * 1024 * 1024


def header(robot: Optional[str]) -> dict:
    """A recording file's first map: what it is, its format, its robot, and when it began (epoch seconds)."""
    return {"kind": "recording", "format": FORMAT, "robot": robot, "began_at": time.time()}


def write(out: IO[bytes], item: dict) -> int:
    """`item` - the header, or a recorded item - at the end of a recording file, one msgpack map after another, as any
    msgpack reader reads them; the bytes written."""
    data = msgpack_io.pack(item)
    out.write(data)
    return len(data)


def read(path: str) -> Iterator[dict]:
    """The items of a recording file, in order: its header (its first map, "kind" "recording")
    checked, not given. Read a chunk at a time: an item that does not read whole from what is read so far is read on,
    twice as much each time it still does not - so an item of any size is read once more, not once a chunk - and only at
    the file's end is one that never does said: MsgpackError, for a file cut short inside an item (a recorder stopped as
    it wrote: those before it are given first) or no recording at all."""
    with open(path, "rb") as f:
        buf, first, end, want = b"", True, False, _READ_CHUNK
        while True:
            at, short = 0, False
            view = memoryview(buf)
            while at < len(buf):
                try:
                    value, at_next = msgpack_io._Reader(view).read(at, 0)
                except msgpack_io.MsgpackError:
                    if end:
                        raise
                    short = True
                    break
                at = at_next
                if first:
                    first = False
                    if not (isinstance(value, dict) and value.get("kind") == "recording"):
                        raise msgpack_io.MsgpackError(f"{path} is no recording: it begins with no header")
                    continue
                yield value
            buf = buf[at:]
            if end:
                return
            if len(buf) > _ITEM_MOST:
                raise msgpack_io.MsgpackError(f"{path} holds no whole item in {_ITEM_MOST} bytes: it is no recording "
                                              "past here")
            want = want * 2 if short and at == 0 else _READ_CHUNK
            chunk = f.read(want)
            end = not chunk
            if end and not buf:
                return
            buf += chunk
