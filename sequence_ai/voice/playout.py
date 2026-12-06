"""A reply's audio on its way to the loudspeaker: written as it is made, read as it is played, and stopped, held or
dropped when a person speaks over it.

In one sentence: the session writes each sentence's audio (Playout.write) → whatever plays it - a loudspeaker's
callback, a robot's own audio loop - reads the next samples when it needs them (Playout.read), silence when there are
none → pause() holds what is left, resume() lets it play on, clear() drops it → `played` says how much was heard.
WHY read and not pushed: the one who plays decides when samples are needed, so a held or dropped reply is a matter of
what read() answers - nothing has to be taken back from a device - and what was heard is exactly what was read.

decode() makes the samples: a voice's mp3, as speech(stream=True) gives it, to 16-bit mono PCM at the rate asked,
piece by piece as the pieces come, with PyAV (which sequence-ai already installs for video) - on Python 3.10 or later.
Where PyAV is not installed, as on Python 3.9, a voice is played in "pcm" alone: require() refuses any other format
with what to do about it, and a session asks it as it is made.

Adapted from livekit/agents livekit-agents/livekit/agents/voice/io.py (Apache-2.0): what an audio output answers to -
AudioOutput's capture_frame (line 241), clear_buffer (253), pause (264) and resume (269), and the playback position
a PlaybackFinishedEvent carries (110-111) - here as one buffer that is read, where LiveKit's pushes frames to a room
or a device. Copyright 2023 LiveKit, Inc.
"""

from __future__ import annotations

import importlib.util
import threading
from collections import deque
from collections.abc import Iterable, Iterator

from ..errors import MissingPackage, Unavailable

__all__ = ["Playout", "decode", "require"]


class Playout:
    """`sample_rate` is the rate of what is written and read: 16-bit mono PCM. Every method may be called from any
    thread; read() does no more than copy bytes, so an audio callback may call it."""

    def __init__(self, sample_rate: int = 24000) -> None:
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._chunks: deque[bytes] = deque()
        self._pending = 0
        self._paused = False
        self._read = 0
        self._empty = threading.Event()
        self._empty.set()

    def write(self, pcm: bytes) -> None:
        """More of the reply's audio, to be played after what is already written."""
        if not pcm:
            return
        with self._lock:
            self._chunks.append(pcm)
            self._pending += len(pcm)
            self._empty.clear()

    def read(self, samples: int) -> bytes:
        """The next `samples` samples to play: the reply's audio, and silence where there is none or it is held."""
        want = samples * 2
        out = bytearray()
        with self._lock:
            while not self._paused and self._chunks and len(out) < want:
                chunk = self._chunks.popleft()
                take = want - len(out)
                if len(chunk) > take:
                    self._chunks.appendleft(chunk[take:])
                    chunk = chunk[:take]
                out += chunk
            self._pending -= len(out)
            self._read += len(out)
            if not self._chunks:
                self._empty.set()
        return bytes(out) + b"\x00" * (want - len(out))

    def pause(self) -> None:
        """Hold what is left: read() answers silence until resume()."""
        with self._lock:
            self._paused = True

    def resume(self) -> None:
        with self._lock:
            self._paused = False

    def clear(self) -> float:
        """Drop what is left, held or not, and start counting again; the seconds of audio read since the last clear()."""
        with self._lock:
            heard = self._read / (2 * self.sample_rate)
            self._chunks.clear()
            self._pending = self._read = 0
            self._paused = False
            self._empty.set()
        return heard

    @property
    def played(self) -> float:
        """Seconds of audio read since the last clear()."""
        with self._lock:
            return self._read / (2 * self.sample_rate)

    @property
    def playing(self) -> bool:
        """Whether audio is coming out now: there is some left and it is not held."""
        with self._lock:
            return bool(self._chunks) and not self._paused

    @property
    def remaining(self) -> float:
        """Seconds of audio written and not yet read."""
        with self._lock:
            return self._pending / (2 * self.sample_rate)

    @property
    def held(self) -> bool:
        """Whether what is left is held (pause()), to play on or be dropped."""
        with self._lock:
            return self._paused

    def wait_empty(self, timeout: float | None = None) -> bool:
        """Wait until everything written has been read or dropped; False if `timeout` seconds passed first."""
        return self._empty.wait(timeout)


def _no_pyav(format: str) -> MissingPackage:
    """What is raised where a voice in `format` cannot be decoded: PyAV is not on this machine. sequence-ai installs
    it on Python 3.10 or later (3.11 or later on Windows on ARM), so on Python 3.9 the hint's first way is another
    Python, and its second - "pcm", which needs no decoding - is the one that works there.
    
"""
    return MissingPackage(
        f'a voice asked for as format="{format}" is decoded with PyAV, which is not installed',
        hint='pip install -U sequence-ai, on Python 3.10 or later (3.11 or later on Windows on ARM) - or '
             'format="pcm", the voice\'s raw samples at the session\'s sample_rate')


def require(format: str) -> None:
    """Refuse a format decode() could not decode on this machine, with what to do about it: MissingPackage. "pcm" is
    never refused. A session asks as it is made, so one that could not speak is refused then and not at its first
    reply; PyAV is looked for and not loaded.
    
"""
    if format != "pcm" and importlib.util.find_spec("av") is None:
        raise _no_pyav(format)


def decode(pieces: Iterable[bytes], *, format: str, sample_rate: int) -> Iterator[bytes]:
    """A voice's audio, in the pieces speech(stream=True) gives, as 16-bit mono PCM at `sample_rate`, each piece decoded
    as it comes. `format` is the one speech() was asked for: "pcm" is passed on as it is - raw samples say no rate, so
    the voice must write at `sample_rate` - and any other is decoded and brought to `sample_rate`."""
    if format == "pcm":
        yield from pieces
        return
    try:
        import av
    except ImportError:
        raise _no_pyav(format) from None

    codec = av.CodecContext.create(format, "r")
    resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
    given = made = 0

    def samples(packet) -> Iterator[bytes]:
        try:
            frames = codec.decode(packet)
        except av.error.InvalidDataError:
            return
        for frame in frames:
            for out in resampler.resample(frame):
                yield out.to_ndarray().tobytes()

    for piece in pieces:
        given += len(piece)
        for packet in codec.parse(piece):
            for pcm in samples(packet):
                made += len(pcm)
                yield pcm
    for pcm in samples(None):
        made += len(pcm)
        yield pcm
    for out in resampler.resample(None):
        yield out.to_ndarray().tobytes()
    if given and not made:
        raise Unavailable(f"{given} bytes of {format} audio came and none of it could be decoded")
