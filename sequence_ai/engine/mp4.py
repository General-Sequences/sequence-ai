# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
When each frame of a video is shown, by the table its MP4 file keeps of them: no decoder opened, no picture read.

    from sequence_ai.engine.mp4 import shown

    times, sizes = shown("file-000.mp4")        # each frame's second in the video, in order, and its bytes

In one sentence: an MP4 is boxes in boxes, and of its video the box moov says how long each frame lasts (stts), how much
later than it is decoded it is shown (ctts), how large it is (stsz), where it is in the file (stsc, stco) and which
stretch of them all is played (elst) -> each frame's time as PyAV gives it, in a fifth of what PyAV takes: a dataset has
a video a camera of every episode, tens of thousands of them.

A file in another form, an MP4 in fragments, or one whose tables do not add up is read by PyAV.
"""
from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import numpy as np

__all__ = ["shown"]


def shown(path: str | os.PathLike) -> tuple:
    """(when each frame of a video file is shown, in seconds, in order; how many bytes each is). ValueError, saying why,
    for a file that holds no whole video."""
    moov, at = b"", 0
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        while at + 8 <= size:
            f.seek(at)
            kind, skip, length = _head(f.read(16), size - at)
            if kind == b"moof" or not at and kind != b"ftyp":
                return _demuxed(path)
            if kind == b"moov":
                if at + length > size:                  # before the rest of the file is read for it
                    raise ValueError(_cut(size, at + length))
                f.seek(at + skip)
                moov = f.read(length - skip)
            at += length
    if not moov:
        raise ValueError("it holds no list of its frames, as a video that was cut short does")
    for kind, track in _boxes(moov):
        if kind == b"trak" and _box(track, b"mdia", b"hdlr")[8:12] == b"vide":
            try:
                times, sizes, end = _track(track, moov, size)
            except (ArithmeticError, LookupError, ValueError):
                return _demuxed(path)
            if end > size:
                raise ValueError(_cut(size, end))
            return times, sizes
    raise ValueError("it holds no video")


def _track(track: Any, moov: Any, size: int) -> tuple:
    """(when each frame of a track is shown, how many bytes each is, where in the file the last of them ends), in a file
    of `size` bytes. An error of numpy's or Python's own for one whose tables do not add up."""
    table = dict(_boxes(_box(track, b"mdia", b"minf", b"stbl")))
    stsz = table[b"stsz"]
    alike, n = np.frombuffer(stsz, ">u4", 2, 4).tolist()
    counts, lasts = _entries(table[b"stts"], ">u4", 2).T
    if counts.sum() != n or alike * n > size:           # before memory is taken for so many
        raise ValueError(n)
    times = np.append(0, np.cumsum(np.repeat(lasts, counts)))[:n]
    late = table.get(b"ctts")
    if late:
        counts, by = _entries(late, ">i4" if late[0] else ">u4", 2).T
        if counts.sum() != n:
            raise ValueError(n)
        times = times + np.repeat(by, counts)
    sizes = np.full(n, alike, np.int64) if alike else np.frombuffer(stsz, ">u4", n, 12).astype(np.int64)

    # a chunk is frames that stand one after another in the file, from its offset on
    offsets = _entries(table[b"stco"], ">u4", 1) if b"stco" in table else _entries(table[b"co64"], ">u8", 1)
    runs = _entries(table[b"stsc"], ">u4", 3)
    held = np.repeat(runs[:, 1], np.diff(np.append(runs[:, 0], len(offsets) + 1)))
    before, last = np.append(0, np.cumsum(sizes)), np.cumsum(held)
    ends = offsets[:, 0] + before[last] - before[last - held]

    order = np.argsort(times, kind="stable")
    edits, per_s = _box(track, b"edts", b"elst"), _rate(_box(moov, b"mvhd"))
    if len(edits) > 8 and int.from_bytes(edits[4:8], "big") > 2:
        raise ValueError("played in parts")
    begin, end, wait = 0, np.inf, 0.0
    long = ">u8" if len(edits) and edits[0] else ">u4"
    edit = [("", long), ("", long.replace("u", "i")), ("", ">u4")]
    for lasts_for, begins, _ in np.frombuffer(edits, edit, offset=8) if len(edits) > 8 else ():
        if begins < 0:                                              # nothing is shown for so long, and then the video
            wait += int(lasts_for) / per_s
        else:
            begin, end = int(begins), int(lasts_for) / per_s or np.inf
    whole = times[order] >= times[:1]                   # one shown before the first decoded needs what is not there
    times = (times[order] - begin) / _rate(_box(track, b"mdia", b"mdhd"))
    played = whole & (times > -1e-6) & (times < end - 1e-6)
    return times[played] + wait, sizes[order][played], int(ends.max(initial=0))


def _demuxed(path: str | os.PathLike) -> tuple:
    """shown() of a file in any form, by PyAV."""
    import av

    try:
        with av.open(os.fspath(path)) as video:
            stream = video.streams.video[0]
            each = [(float(p.pts * stream.time_base), p.size) for p in video.demux(stream) if p.pts is not None]
    except IndexError:
        raise ValueError("it holds no video") from None
    except av.error.FFmpegError as exc:
        raise ValueError(exc.strerror) from None
    times, sizes = np.array(sorted(one for one in each if one[0] >= each[0][0])).reshape(-1, 2).T
    return times, sizes.astype(np.int64)


def _head(data: Any, rest: int) -> tuple:
    """(the kind of the box that `data` begins with, the bytes before its contents, all its bytes), where `rest` are
    left of what it is in."""
    length = int.from_bytes(data[:4], "big")
    if length == 1:
        return bytes(data[4:8]), 16, max(16, int.from_bytes(data[8:16], "big"))
    return bytes(data[4:8]), 8, max(8, length or rest)


def _boxes(data: Any) -> Iterator[tuple]:
    """(its kind, its contents) of each box in the contents of another."""
    data, at = memoryview(data), 0
    while at + 8 <= len(data):
        kind, skip, length = _head(data[at:at + 16], len(data) - at)
        yield kind, data[at + skip:at + length]
        at += length


def _box(data: Any, *kinds: bytes) -> Any:
    """The contents of the first box of a kind, in the first of another, and so on in; empty where there is none."""
    for kind in kinds:
        data = next((held for k, held in _boxes(data) if k == kind), memoryview(b""))
    return data


def _entries(box: Any, dtype: str, width: int) -> np.ndarray:
    """The rows of a box that is a table: its version, how many there are, and they."""
    n = int.from_bytes(box[4:8], "big")
    return np.frombuffer(box, dtype, n * width, 8).astype(np.int64).reshape(n, width) if n else \
        np.empty((0, width), np.int64)


def _cut(size: int, whole: int) -> str:
    return f"it is cut short, {size:,} bytes of {whole:,}"


def _rate(head: Any) -> int:
    """How many units a second the times of a track, or of a whole file, are counted in, by its header."""
    return int.from_bytes(head[20:24] if head[0] else head[12:16], "big")
