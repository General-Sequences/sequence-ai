# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
When each frame of a video is shown, by the table its MP4 file keeps of them, no decoder opened and no picture read;
and single pictures of it, with no more of the file read than those take.

    from sequence_ai.engine.mp4 import Stills, shown

    times, sizes = shown("file-000.mp4")        # each frame's second in the video, in order, and its bytes
    Stills("file-000.mp4").at([3.2, 3.6])       # {3.2: the frame shown then, 3.6: ...}, as PyAV decodes them

In one sentence: an MP4 is boxes in boxes, and of its video the box moov says how long each frame lasts (stts), how much
later than it is decoded it is shown (ctts), how large it is (stsz), where it is in the file (stsc, stco) and which
stretch of them all is played (elst) -> each frame's time as PyAV gives it, in a fifth of what PyAV takes: a dataset has
a video a camera of every episode, tens of thousands of them.

A file in another form, an MP4 in fragments, or one whose tables do not add up is read by PyAV. No single picture is
taken of one (Stills): those are of what is worth a look, and it is looked at elsewhere.
"""
from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np

__all__ = ["Stills", "shown"]

# {how a track says its frames are coded: (the decoder, the box that says how it is set up)}; PyAV's own av1 is a GPU's
_CODECS = {b"avc1": ("h264", b"avcC"), b"avc3": ("h264", b"avcC"), b"hvc1": ("hevc", b"hvcC"),
           b"hev1": ("hevc", b"hvcC"), b"av01": ("libdav1d", b"av1C"), b"vp09": ("vp9", b"vpcC"),
           b"mp4v": ("mpeg4", b"esds")}
_ENTRY = 78                     # bytes of a video's sample entry before the boxes in it
_VISUAL = b"\x20"               # what an mp4v's own descriptor calls MPEG-4's video, among all it may be


def shown(path: str | os.PathLike) -> tuple:
    """(when each frame of a video file is shown, in seconds, in order; how many bytes each is). ValueError, saying why,
    for a file that holds no whole video."""
    moov, size = _table(path)
    if moov is None:
        return _demuxed(path)
    for track in _videos(moov):
        try:
            times, order, sizes, begins = _track(track, moov, size)
        except (ArithmeticError, LookupError, ValueError):
            return _demuxed(path)
        end = int((begins + sizes).max(initial=0))
        if end > size:
            raise ValueError(_cut(size, end))
        return times, sizes[order]
    raise ValueError("it holds no video")


class Stills:
    """Single pictures of a video file, each decoded from the last frame before it that needs no other. ValueError for
    one whose frames are not told apart here (_CODECS), or that holds no whole video."""

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = path
        moov, size = _table(path)
        track = next(_videos(moov), None) if moov else None
        if track is None:
            raise ValueError("no table says where its frames are")
        stbl = _box(track, b"mdia", b"minf", b"stbl")
        kind, entry = next(_boxes(_box(stbl, b"stsd")[8:]), (b"", b""))
        if kind not in _CODECS:
            raise ValueError(f"its frames are coded as {kind.decode('latin-1')}")
        self.codec, setup = _CODECS[kind]
        self.setup = bytes(_box(entry[_ENTRY:], setup))
        if setup == b"esds":
            self.setup = _mpeg4(self.setup)
        try:
            self.times, self._order, self._sizes, self._begins = _track(track, moov, size)
            keys = _box(stbl, b"stss")
            self._keys = _entries(keys, ">u4", 1)[:, 0] - 1 if len(keys) else np.arange(len(self._sizes))
        except (ArithmeticError, LookupError) as exc:
            raise ValueError(f"its tables do not add up: {exc}") from None
        if not len(self.times) or not len(self._keys) or int((self._begins + self._sizes).max()) > size:
            raise ValueError("it is cut short")

    def _runs(self, seconds: Iterable[float]) -> dict:
        """{a frame that needs no other: [(a second asked for, which frame is shown then)]}, each by its place in the
        order they are decoded in."""
        out: dict = {}
        for second in seconds:
            k = int(np.searchsorted((self.times[1:] + self.times[:-1]) / 2, second))       # the nearest to it
            frame = int(self._order[k])
            before = self._keys[self._keys <= frame]
            out.setdefault(int(before[-1]) if len(before) else 0, []).append((second, frame))
        return out

    def frames(self, seconds: Iterable[float]) -> int:
        """How many frames at() decodes for the pictures at `seconds`."""
        return sum(max(frame for _, frame in wanted) + 1 - key for key, wanted in self._runs(seconds).items())

    def spans(self, seconds: Iterable[float]) -> list:
        """What of the file at() reads for the pictures at `seconds`: [(from which byte, how many)]."""
        out = []
        for key, wanted in sorted(self._runs(seconds).items()):
            for i in range(key, max(frame for _, frame in wanted) + 1):
                begin, n = int(self._begins[i]), int(self._sizes[i])
                if out and out[-1][0] + out[-1][1] == begin:
                    out[-1][1] += n
                else:
                    out.append([begin, n])
        return [tuple(each) for each in out]

    def at(self, seconds: Iterable[float]) -> Iterator[tuple]:
        """(a second asked for, the av.VideoFrame shown then), as they are decoded."""
        import av

        with open(self.path, "rb", buffering=0) as f:           # what stands around them may not be here yet
            for key, wanted in self._runs(seconds).items():
                decoder, whose = av.CodecContext.create(self.codec, "r"), {}
                decoder.extradata = self.setup or None
                for second, frame in wanted:
                    whose.setdefault(frame, []).append(second)
                last = max(whose)
                for i in range(key, last + 2):
                    packet = None                               # and what it holds back, once it has them all
                    if i <= last:
                        f.seek(int(self._begins[i]))
                        packet = av.Packet(f.read(int(self._sizes[i])))
                        packet.pts = packet.dts = i
                    for picture in decoder.decode(packet):
                        for second in whose.pop(picture.pts, ()):
                            yield second, picture


def _mpeg4(box: bytes) -> bytes:
    """How a decoder of MPEG-4's is set up, of a box of descriptors in descriptors: each a kind, a length in as many
    bytes as say that another follows, and its contents. ValueError where it is of frames coded otherwise, as JPEGs
    are."""
    at = 4
    while at < len(box):
        kind, n, at = box[at], 0, at + 1
        while at < len(box):
            n, at = n << 7 | box[at] & 127, at + 1
            if box[at - 1] < 128:
                break
        if kind == 4 and box[at:at + 1] != _VISUAL:
            raise ValueError(f"its frames are coded as mp4v {box[at:at + 1].hex()}")
        if kind == 5:
            return box[at:at + n]
        at += {3: 3, 4: 13}.get(kind, n)                # those that hold others, past what they say themselves
    return b""


def _table(path: str | os.PathLike) -> tuple:
    """(the contents of a file's box moov, or None where the file is another form's or in fragments; its size).
    ValueError, saying why, for one cut short."""
    moov, at = b"", 0
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        while at + 8 <= size:
            f.seek(at)
            kind, skip, length = _head(f.read(16), size - at)
            if kind == b"moof" or not at and kind != b"ftyp":
                return None, size
            if kind == b"moov":
                if at + length > size:                  # before the rest of the file is read for it
                    raise ValueError(_cut(size, at + length))
                f.seek(at + skip)
                moov = f.read(length - skip)
            at += length
    if not moov:
        raise ValueError("it holds no list of its frames, as a video that was cut short does")
    return moov, size


def _videos(moov: Any) -> Iterator:
    """The tracks of a file that are videos."""
    return (track for kind, track in _boxes(moov) if kind == b"trak" and
            _box(track, b"mdia", b"hdlr")[8:12] == b"vide")


def _track(track: Any, moov: Any, size: int) -> tuple:
    """(when each frame of a track is shown, in order; which each is, by the order they are decoded in; and in that
    order how many bytes each is, and from which of the file on), in a file of `size` bytes. An error of numpy's or
    Python's own for one whose tables do not add up."""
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
    stands = before[:-1] + np.repeat(offsets[:, 0] - before[last - held], held)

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
    return times[played] + wait, order[played], sizes, stands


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
