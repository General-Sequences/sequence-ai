"""
An observation's large arrays and bytes compressed before they go up - losslessly, and only where that saves more upload
time than it costs - which its worker turns back as each post comes (sequence_ai.base codec.compressed), so its policy
is handed the bytes the robot built.

In one sentence: observe() → each unmarked numpy array or bytes of MIN_BYTES or more, by its path in the observation →
compressed with zstd level 1 (Python 3.14's compression.zstd, or zstandard where it is installed; else zlib level 1)
while what it saves at the uplink's rate - measured from this connection's own posts (Uplink) - is more than the robot's
time compressing it and the worker's turning it back → in its place the map codec.compressed reads → a path whose bytes
compress less than POOR times goes as it is for its next PAUSE observations, and so does one where compressing stopped
paying; then it is tried again.

WHY by path: whether something compresses is what it is - a camera's frames do, a JPEG's bytes never do - and a path is
the same thing every observation.
WHY measured from the posts: the link is the robot's own and changes as it moves; a post's time less the least time a
small post took is what its bytes cost to carry. Posts on their way at once share the link, so each looks slower than the
link is: a rate measured so errs towards compressing, which costs a robot about a millisecond a megabyte.
WHY an act's network time counted with its writing: a link with a deep buffer in it, a modem's or a router's, takes
hundreds of KB at once and carries them after. By their writing alone the slowest links looked the fastest, and nothing
was compressed on them; the act that goes behind the posts comes once they have.
WHY tried again: a link speeds up and slows down, and a camera's scene changes; a path paused is looked at anew.

A camera's picture sent as it is (marked_observe) always goes compressed: its bytes, or - to a server that said as the
robot's stream opened that it turns them back (DIFF_FORMAT) - its differences, 0.5-0.6 of the bytes for a real camera's,
as soon made and turned back in two to three times the time, where the upload time that saves is more than what it
costs (picture). A post that holds one is Diffed: it goes on no stream whose server did not say so (worker_stream), and
a frame made for one that did goes to any other as that one reads it (observe_stream.plain).
WHY never sent on trust: a server from before them refuses the post, and its episode's acts with it.
"""
from __future__ import annotations

import sys
import threading
import time
import zlib
from typing import Any, Callable, Optional


MARK, KIND, VERSION = "__seq__", "compressed", 1



DIFF_FORMAT, DIFF, DIFF_MIN_SIDE, DIFF_MAX_SIDE = "x-seq-picture-diff/1", "-diff", 32, 16384
MIN_BYTES = 16 * 1024
POOR = 1.05
PAUSE = 64
PAUSE_MOST = 1024
RATE_S = 6e6

SMALL, LARGE = 16 * 1024, 64 * 1024


UNPACK_S = {"zstd": 1.3e-9, "zlib": 1.6e-9}

PACK_S = {"zstd": 2.2e-9, "zlib": 1.0e-8}




DIFF_PACK_S, DIFF_UNPACK_S, HELD_UP = 0.6e-9, {False: 1.2e-9, True: 2.8e-9}, 4.0
_PATHS_KEPT = 1024


def _codec() -> "tuple[str, Callable[[bytes], bytes], Callable[[bytes, int], bytes]]":
    """The codec this robot has - (name, compress, decompress) - zstd where Python or an installed package has it."""
    try:
        from compression import zstd

        return "zstd", (lambda b: zstd.compress(b, level=1)), (lambda b, n: zstd.decompress(b))
    except ImportError:
        pass
    try:
        import zstandard

        return ("zstd", (lambda b: zstandard.ZstdCompressor(level=1).compress(b)),
                (lambda b, n: zstandard.ZstdDecompressor().decompress(b, max_output_size=n)))
    except ImportError:
        return "zlib", (lambda b: zlib.compress(b, 1)), (lambda b, n: zlib.decompress(b))


class Diffed(bytes):
    """A post's body that holds a picture's differences, for a stream whose server said it turns them back alone
    (worker_stream.WorkerStream.submit)."""

    __slots__ = ()


def item(codec: str, picture: Any, data: bytes) -> dict:
    """The compressed item of `picture`, a C-contiguous array, `data` what `codec` made of it."""
    return dict([(MARK, KIND), ("v", VERSION), ("codec", codec), ("n", picture.nbytes), ("type", picture.dtype.str),
                 ("shape", list(picture.shape)), ("data", data)])


def _differences(picture: Any, across: bool) -> Any:
    """A picture's differences (sequence_ai.base codec.compressed._differences, byte for byte): `across`, each pixel
    less the one before it in its row; each row less the one above it; then of each pixel its first and its third byte
    less its second, mod 256. `picture`: C-contiguous."""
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
    green = np.zeros(rows.shape[1], np.uint8)
    green[1::3] = 255
    greens = left & green
    left[:, :-1] -= greens[:, 1:]
    left[:, 1:] -= greens[:, :-1]
    return left


def undiffed(made: dict) -> dict:
    """The item of a picture's differences, `made`, as every server reads that picture: compressed as it is."""
    import numpy as np

    codec, pack, unpack = _codec()
    left = np.frombuffer(unpack(made["data"], made["n"]), np.uint8).reshape(made["shape"]).copy()
    left[..., 0] += left[..., 1]
    left[..., 2] += left[..., 1]
    picture = np.cumsum(left, axis=0, dtype=np.uint8)
    if made["across"]:
        picture = np.cumsum(picture, axis=1, dtype=np.uint8)
    return item(codec, picture, pack(picture.tobytes()))




_FEW_MATCHES = {"window_log": 18, "chain_log": 6, "hash_log": 6, "search_log": 1, "min_match": 7, "target_length": 0}


def _diff_pack(codec: str) -> "Callable[[Any], bytes]":
    """What compresses a picture's differences on this robot, for `codec` as every reader of it reads them."""
    if codec == "zlib":
        def runs(b: Any) -> bytes:
            z = zlib.compressobj(1, zlib.DEFLATED, 15, 8, zlib.Z_RLE)
            return z.compress(b) + z.flush()
        return runs
    try:
        from compression import zstd

        few = {getattr(zstd.CompressionParameter, name): n for name, n in _FEW_MATCHES.items()}
        few[zstd.CompressionParameter.strategy] = zstd.Strategy.fast
        return lambda b: zstd.compress(b, options=few)
    except ImportError:
        import zstandard

        params = zstandard.ZstdCompressionParameters(strategy=zstandard.STRATEGY_FAST, **_FEW_MATCHES)
        return lambda b: zstandard.ZstdCompressor(compression_params=params).compress(b)


class Uplink:
    """This connection's upload rate, bytes a second, from its own posts' sizes and times (the module's docstring)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._floor: Optional[float] = None
        self._rate: Optional[float] = None

    def note(self, size: int, seconds: float, behind: float = 0.0) -> None:
        """A post of `size` bytes took `seconds` to go, and an act goes there and back in `behind` at least: what of
        such a post is on its way still as it was written, and a round trip. 0 before one did: a line is then taken for
        no faster than it was, as a buffer in it may hold all that was written."""
        with self._lock:
            if size < SMALL:
                self._floor = seconds if self._floor is None else min(self._floor, seconds)
            elif size >= LARGE:
                carried = seconds - (self._floor or 0.0) + behind
                if carried > 1e-3:
                    sample, was = size / carried, self._rate
                    if not behind:
                        sample = min(sample, was or RATE_S)
                    self._rate = sample if was is None else 0.7 * was + 0.3 * sample

    def rate(self) -> float:
        with self._lock:
            return self._rate if self._rate is not None else RATE_S


class _Path:
    __slots__ = ("ratio", "until")

    def __init__(self) -> None:
        self.ratio: Optional[float] = None
        self.until = 0


class _Camera:
    """What each byte of a camera's picture last came to, compressed as it is (None) and as its differences, across its
    rows too (True) or not (False); how many pictures it made, and which of them each way is tried on next: PAUSE after
    a try that another `way` came of, else twice as many as before it (`pause`), PAUSE_MOST at most, as a try holds a
    robot's loop three times as long - and as many more as cameras came before it (`place`), so that hardly an
    observation has two tried."""

    __slots__ = ("size", "made", "place", "tried_at", "pause", "way")

    def __init__(self, place: int) -> None:
        self.size: "dict[Optional[bool], float]" = {None: 1.0, False: 1.0, True: 1.0}
        self.made, self.place, self.tried_at, self.pause = 0, place, 0, PAUSE
        self.way: Any = "not tried yet"


class Squeeze:
    """One connection's compressing of its observations (the module's docstring): its codec, its uplink, and what each
    path last did."""

    def __init__(self) -> None:
        self.codec, self._pack, _ = _codec()
        self._pack_diffs = _diff_pack(self.codec)
        self.uplink = Uplink()
        self._lock = threading.Lock()
        self._paths: "dict[tuple, _Path]" = {}
        self._seen = 0
        self._pack_s = PACK_S[self.codec]
        self._cameras: "dict[tuple, _Camera]" = {}
        self._diff_s = DIFF_PACK_S

    def apply(self, value: Any) -> Any:
        """`value` - an observation, its markers encoded - with each large array or bytes that pays compressed: the
        same objects where nothing is."""
        with self._lock:
            self._seen += 1
            if len(self._paths) > _PATHS_KEPT:
                self._paths.clear()
            return self._walk(value, ())

    def _walk(self, value: Any, path: tuple) -> Any:
        if isinstance(value, dict):
            if MARK in value:
                return value
            out = {k: self._walk(v, path + (k,)) for k, v in value.items()}
            return out if any(out[k] is not value[k] for k in value) else value
        if isinstance(value, (list, tuple)):
            out = [self._walk(v, path + (i,)) for i, v in enumerate(value)]
            return out if any(a is not b for a, b in zip(out, value)) else value
        raw, extra = _raw(value)
        if raw is None or len(raw) < MIN_BYTES:
            return value
        return self._maybe(path, value, raw, extra)

    def _maybe(self, path: tuple, value: Any, raw: bytes, extra: dict) -> Any:
        state = self._paths.get(path)
        if state is None:
            state = self._paths[path] = _Path()
        if self._seen < state.until:
            return value
        if state.ratio is not None and not state.until and not self._pays(state.ratio):
            state.until = self._seen + PAUSE
            return value

        state.until = 0
        t0 = time.perf_counter()
        data = self._pack(raw)
        self._pack_s = 0.8 * self._pack_s + 0.2 * (time.perf_counter() - t0) / len(raw)
        state.ratio = len(raw) / max(1, len(data))
        if state.ratio < POOR:
            state.until = self._seen + PAUSE
            return value
        return dict([(MARK, KIND), ("v", VERSION), ("codec", self.codec), ("n", len(raw)), *extra.items(),
                     ("data", data)])

    def picture(self, path: tuple, picture: Any) -> dict:
        """A camera's picture for a server that turns differences back, every pixel of it: compressed as it is, or as
        its differences - down its rows, or across them too - where they pay (_way). `path`: the camera's place in its
        observation. Each is made of a camera's first picture and of one now and then after it (_Camera), one right
        after the other, which says what each comes to and takes; of the others the one that goes."""
        import numpy as np



        a = np.array(picture, order="C")
        if min(a.shape[:2]) < DIFF_MIN_SIDE or max(a.shape[:2]) > DIFF_MAX_SIDE:
            return item(self.codec, a, self._pack(a.tobytes()))
        with self._lock:
            if len(self._cameras) > _PATHS_KEPT:
                self._cameras.clear()
            camera = self._cameras.get(path)
            if camera is None:
                camera = self._cameras[path] = _Camera(len(self._cameras))
            nth, across = camera.made, self._way(camera)
            tried = nth == camera.tried_at
            camera.tried_at += PAUSE if tried else 0
            camera.made += 1
        if not tried:
            return self._made(a, across)
        made, took = {}, {}
        for way in (None, False, True):
            t0 = time.perf_counter()
            made[way] = self._made(a, way)
            took[way] = time.perf_counter() - t0
        with self._lock:
            more = max(0.0, (took[False] + took[True]) / 2 - took[None]) / a.nbytes
            self._diff_s = 0.8 * self._diff_s + 0.2 * min(more, HELD_UP * self._diff_s)
            camera.size = {way: len(each["data"]) / a.nbytes for way, each in made.items()}
            way = self._way(camera)
            camera.pause = min(2 * camera.pause, PAUSE_MOST) if way == camera.way else PAUSE
            camera.way, camera.tried_at = way, nth + camera.pause + camera.place
            return made[way]

    def _made(self, a: Any, across: Optional[bool]) -> dict:
        """The item of a picture `a`, C-contiguous: as it is (None), or as its differences, `across` its rows too or
        not."""
        if across is None:
            return item(self.codec, a, self._pack(a.tobytes()))
        return {**item(self.codec + DIFF, a, self._pack_diffs(_differences(a, across))), "across": across}

    def _way(self, camera: _Camera) -> Optional[bool]:
        """How a camera's pictures go (under self._lock): as their differences, `across` or not, where they come to POOR
        times fewer bytes at least and those save more of the upload's time than making and turning back differences
        takes more, the way that saves the most - else as they are, None."""
        rate, best, way = self.uplink.rate(), 0.0, None
        for across, more in DIFF_UNPACK_S.items():
            saves = (camera.size[None] - camera.size[across]) / rate - self._diff_s - more
            if camera.size[None] >= POOR * camera.size[across] and saves > best:
                best, way = saves, across
        return way

    def content(self, path: tuple, data: bytes) -> Any:
        """A block's content as it goes on its post (blocks.py; observe_stream): compressed where that pays, as an
        item at `path` of its observation would be - its compressed item - else as it is."""
        with self._lock:
            return self._maybe(path, data, bytes(data), {})

    def _pays(self, ratio: float) -> bool:
        """Whether a byte that compresses `ratio` times saves more upload time than it costs to compress and to turn
        back."""
        return (1.0 - 1.0 / ratio) / self.uplink.rate() > self._pack_s + UNPACK_S[self.codec]


def _raw(value: Any) -> "tuple[Optional[bytes], dict]":
    """The bytes a value carries and what turns them back: an array's data with its type and shape, bytes as they are;
    (None, {}) for anything else."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value), {}
    np = sys.modules.get("numpy")
    if np is not None and isinstance(value, np.ndarray) and not (value.dtype.hasobject or value.dtype.kind in "OV"):
        return np.ascontiguousarray(value).tobytes(), {"type": value.dtype.str, "shape": list(value.shape)}
    return None, {}


def of(conn: Any) -> Squeeze:
    """The connection's Squeeze, made at first use."""
    squeeze = conn.__dict__.get("_squeeze")
    if squeeze is None:
        squeeze = conn.__dict__.setdefault("_squeeze", Squeeze())
    return squeeze
