"""
Marked observation items: what the observation format puts on the wire. A robot marks items of its own observe data as
sequence_ai.Video, Depth or Tactile; each marked item travels as the map below and the worker turns it back into the
array it was, so the policy's observe function reads the data the robot built, item for item.



In one sentence: the robot's SDK keeps one Encoder per marked item of an episode (its path in the observe data) → each
observe() puts the map that item's encoder writes in place of the marked value → the worker keeps one Decoder per path
of each episode (Streams) and puts each map's array back (decode) before the policy's observe function is called.

The three kinds:
- video - an RGB camera frame, HxWx3 uint8: H.264 for low latency - no B-frames, no lookahead, every frame out of the
  encoder as it goes in - with a keyframe every second (KEYFRAME_S) and whenever the robot asks for one (force_keyframe:
  after a reconnect, or after frames it dropped). Lossy (crf VIDEO_CRF), and compressed harder at each level past 0
  (LEVELS), which a robot that chose connect(pictures="auto") asks for where its connection cannot carry its video
  (level()). A camera picture the robot did not mark goes as a video item too where it chose lossy pictures -
  connect(pictures="keyframes"), or "auto" where its line asks for it -, each one a keyframe of its own at x264's
  constant QP, set by its size alone (picture_qp) or by auto's tier (at()), never a frame another is decoded from. By
  default (connect(pictures="exact")) such a picture is no video item at all: it goes losslessly, a compressed item
  (codec/compressed.py).
- depth - a depth map of any integer or float dtype, in the robot's own unit: lossless. Each frame on its own, every
  value predicted from its left neighbour (an integer's difference, a float's bits XORed) and the bytes zstd-compressed.
  640x480 sensor depth comes to about 2.3-2.5 times smaller in about a millisecond each way, as small as anything else
  measured and the fastest; frames are not predicted from the frame before, because a sensor's noise is new in every
  frame and that gained nothing.
- tactile - a tactile reading. Image-like (HxWx3 uint8, what a camera-based sensor gives) is H.264 at high quality
  (crf TACTILE_CRF); any other array, a pressure grid, travels as it is. Named tactile whatever it travels as.

The map, version 1 (inside the observe body's msgpack; `data` is bin):
  {"__seq__": "video" | "tactile", "v": 1, "codec": "h264", "w", "h", "n", "kf", "data"}
      w, h: the frame's size (an odd one is padded to even for the encoder and cut back after); n: the frame's number in
      its stream, from 0, never reused - a gap in n is frames the robot dropped; kf: a keyframe, which a decoder can
      start from; data: one H.264 access unit (Annex B, its parameter sets in front of every keyframe).
  {"__seq__": "depth", "v": 1, "codec": "zstd-delta" | "zstd-xor", "dtype", "shape", "data"}
      dtype: numpy's string for it ("<u2", "<f4", ...); shape: the array's; data: the predicted values' bytes, byte
      planes apart, zstd-compressed.
  {"__seq__": "tactile", "v": 1, "codec": "raw", "value"}
      value: the array (or whatever was marked), as msgpack carries any array.
  {"__seq__": "depth", "v": 2, "codec": "zstd-delta" | "png", "unit": "m" | "inverse", ..., "shape": [h, w], "data"}
      a perception policy's depth item (sequence_ai.perception.depth: metres, or relative inverse depth), which a robot
      may observe too: read back as perception reads it, float32. "v" alone tells it from a depth stream's map, never
      its fields or the key a frame holds it under.

WHY a map with a reserved key rather than a msgpack extension type: sequence_ai.base.msgpack_io refuses every extension
type, so that reading a body runs nothing its sender chose; a map reads as data everywhere.
WHY the codecs live here: the SDK encodes with the same module the worker decodes with, so the two cannot drift, and one
round-trip test pins the format (tests/test_marked.py), as codec/image.py does for the frames of the robot-arm preset.

Needs numpy, PyAV (av) and zstd - zstandard, else Python 3.14's own compression.zstd - which `pip install sequence-ai`
brings; each is imported where a codec first needs it, so nothing here is needed by a robot that marks nothing.

    enc = encoder("video"); wire = enc.encode(frame); enc.force_keyframe()      # the robot, one per marked item
    streams = Streams(); value = decode(value, streams)                        # the worker, one Streams per episode
"""
from __future__ import annotations

import time
from fractions import Fraction
from typing import Any, Callable

__all__ = ["KINDS", "MARK", "VERSION", "Decoder", "Encoder", "MarkedError", "NeedsKeyframe", "Streams", "decode",
           "decode_one", "encoder", "floor_levels", "is_marked", "is_picture", "levels", "picture", "picture_qp",
           "stream_crf"]

MARK = "__seq__"
VERSION = 1
KINDS = ("video", "depth", "tactile")


PERCEIVED_DEPTH = 2

KEYFRAME_S = 1.0
VIDEO_CRF = 23
TACTILE_CRF = 12











_LEVELS = ((0, 1.0), (5, 1.0), (10, 1.0), (10, 4.0))
SMALL_PIXELS, _SMALL_CRF = 100_000, 5


LEVELS = ((0, 1.0, 1.0), (1, 0.55, 1.0), (2, 0.30, 1.0), (3, 0.30, 4.0))
SMALL_LEVELS = ((0, 1.0, 1.0), (1, 0.55, 1.0), (3, 0.55, 4.0))
_PRESET = "ultrafast"
_ZSTD_LEVEL = 1
















PICTURE_QP, PICTURE_LARGE_QP, PICTURE_LARGE_PIXELS = 17, 28, 640 * 480


class MarkedError(ValueError):
    """A value a marker cannot carry (encoding), or a map that is not one this reads (decoding)."""


class NeedsKeyframe(MarkedError):
    """A video frame that follows a gap in its stream and is not a keyframe: nothing before it to decode it from. The
    robot's encoder sends a keyframe after any frame it dropped (force_keyframe), so this is never the robot's data."""


def is_marked(value: Any) -> bool:
    return isinstance(value, dict) and value.get(MARK) in KINDS


def _wire(kind: str, **fields: Any) -> dict:
    """A marked item's map: its kind under MARK, the version, then its codec's fields."""
    return dict([(MARK, kind), ("v", VERSION), *fields.items()])



class Encoder:
    """One marked item's stream: `encode(value)` -> its map for this observe; `force_keyframe()` makes the next video
    frame a keyframe."""

    kind = ""
    picture = False
    qp: "int | None" = None

    def encode(self, value: Any) -> dict:
        raise NotImplementedError

    def force_keyframe(self) -> None:
        """Nothing to do for a kind with no state between frames."""

    def level(self, n: int) -> None:
        """Its H.264 compressed at level `n` (_LEVELS) from now on: at a higher crf from its next frame, a keyframe; at a
        lower one from its next keyframe. Nothing to do for a kind that is sent as it is."""

    @property
    def crf(self) -> "int | None":
        """The crf its last frame was compressed at: None for one sent as it is."""
        return None


def levels(kind: str, value: Any) -> tuple:
    """The levels a "video" or "tactile" stream of pictures like `value` has (LEVELS, SMALL_LEVELS)."""
    import numpy as np

    h, w = np.asarray(value).shape[:2]
    return SMALL_LEVELS if kind == "video" and h * w < SMALL_PIXELS else LEVELS


def stream_crf(kind: str, h: int, w: int, level: int = 0) -> int:
    """The CRF of a stream at this level, with smaller Video frames capped at 28."""
    more = _LEVELS[level][0]
    if kind == "tactile":
        return TACTILE_CRF + more
    return VIDEO_CRF + (min(more, _SMALL_CRF) if h * w < SMALL_PIXELS else more)


def picture_qp(h: int, w: int) -> int:
    """The QP a camera picture not marked, h x w, goes at with connect(pictures="keyframes") (PICTURE_QP and the rest
    above): PICTURE_QP up to SMALL_PIXELS, PICTURE_LARGE_QP from PICTURE_LARGE_PIXELS on, rounded in step with the log
    of its pixels between - 424x240 17, 384x384 21, 640x360 25.
    WHY in step between: a camera just past SMALL_PIXELS, RealSense's 424x240, would otherwise go from 17 to 28 at once.
    """
    import math

    span = math.log2(PICTURE_LARGE_PIXELS / SMALL_PIXELS)

    up = min(max(math.log2(max(h * w, 1) / SMALL_PIXELS) / span, 0.0), 1.0)
    return round(PICTURE_QP + (PICTURE_LARGE_QP - PICTURE_QP) * up)


def floor_levels(kind: str, value: Any) -> tuple:
    """The levels connect(pictures="auto") takes a "video" or "tactile" stream like `value` through (levels()), from its
    full quality to its floor: those at the crf sequence-ai 0.72 sent the kind at or finer - VIDEO_CRF for a Video of
    any size, TACTILE_CRF for a Tactile image. Both stay at full quality, with a keyframe every second.
    WHY the floor: auto goes no coarser than the first version sent - crf 23 for every Video then, 12 for a Tactile.
    

"""
    import numpy as np

    h, w = np.asarray(value).shape[:2]
    floor = TACTILE_CRF if kind == "tactile" else VIDEO_CRF

    return tuple(lv for lv in levels(kind, value) if lv[2] == 1.0 and stream_crf(kind, h, w, lv[0]) <= floor)


def encoder(kind: str, *, clock: Callable[[], float] = time.monotonic, picture: bool = False) -> Encoder:
    """A new stream's encoder for `kind` ("video", "depth" or "tactile"); `picture`: one for a camera picture not
    marked, each one a keyframe of its own at its own QP (_PictureEncoder), a "video" item."""
    if picture:
        if kind != "video":
            raise MarkedError(f"a camera picture not marked goes as a video item, not {kind!r}")
        return _PictureEncoder()
    if kind == "video":
        return _VideoEncoder(clock)
    if kind == "depth":
        return _DepthEncoder()
    if kind == "tactile":
        return _TactileEncoder(clock)
    raise MarkedError(f"no marker {kind!r}: the kinds are {', '.join(KINDS)}")


def is_picture(value: Any) -> bool:
    """Whether `value` is what H.264 carries: an RGB image, HxWx3 uint8."""
    import numpy as np

    a = np.asarray(value)
    return a.dtype == np.uint8 and a.ndim == 3 and a.shape[2] == 3 and min(a.shape[:2]) >= 2


def picture(value: Any, kind: str) -> Any:
    """`value` as the array a `kind` stream's H.264 encodes; MarkedError for one it cannot."""
    import numpy as np

    a = np.asarray(value)
    if not is_picture(a):
        raise MarkedError(f"a {kind} frame is an RGB image, HxWx3 uint8; got {a.dtype} {tuple(a.shape)} - send other "
                          "arrays unmarked, or as Depth or Tactile")
    return a


class _H264:
    """libx264 for one stream: low latency, every frame out at once, a forced keyframe an IDR the decoder starts from. Its
    crf changes at a keyframe, with a context opened anew: PyAV sets none on an open one, and opening one takes about a
    millisecond."""

    def __init__(self, kind: str, clock: Callable[[], float]) -> None:
        self._kind, self._clock = kind, clock
        self._level = 0
        self.crf: "int | None" = None
        self._ctx = None
        self._size: tuple[int, int] | None = None
        self._n = 0
        self._key_at: float | None = None
        self._force = True

    def force_keyframe(self) -> None:
        self._force = True

    def level(self, n: int) -> None:
        self._level = n

    def encode(self, frame: Any) -> dict:
        import av

        a = picture(frame, self._kind)
        h, w = int(a.shape[0]), int(a.shape[1])
        now = self._clock()
        every = _LEVELS[self._level][1]
        crf = stream_crf(self._kind, h, w, self._level)
        key = (self._force or self._key_at is None or now - self._key_at >= every * KEYFRAME_S
               or (h, w) != self._size or crf > (self.crf or 0))
        if (h, w) != self._size or (key and crf != self.crf):
            self._ctx, self._size, self.crf = _context(av, h, w, {"crf": str(crf)}), (h, w), crf
        data, kf = _one_frame(av, self._ctx, a, self._n, key)
        if kf:
            self._key_at, self._force = now, False
        n, self._n = self._n, self._n + 1
        return _wire(self._kind, codec="h264", w=w, h=h, n=n, kf=kf, data=data)


def _context(av, h: int, w: int, rate: dict) -> Any:
    """A libx264 context for frames of h x w (an odd side padded to even), its rate control `rate` - {"crf": ...} for a
    stream, {"qp": ...} for a picture of its own (_PictureEncoder) - opened. PyAV sets no option on an open one."""
    ctx = av.CodecContext.create("libx264", "w")
    ctx.width, ctx.height, ctx.pix_fmt = w + w % 2, h + h % 2, "yuv420p"
    ctx.time_base = Fraction(1, 30)




    params = "keyint=1000000:min-keyint=1:scenecut=0:bframes=0:stitchable=1"




    ctx.options = {"preset": _PRESET, "tune": "zerolatency", "forced-idr": "1", **rate,
                   "x264-params": params + (":ipratio=1" if "qp" in rate else "")}
    ctx.thread_count = 1
    ctx.open()
    return ctx


def _one_frame(av, ctx: Any, a: Any, n: int, key: bool) -> "tuple[bytes, bool]":
    """`a` (HxWx3 uint8) encoded by `ctx` as frame `n`, an IDR where `key`: its access unit, and whether it is a
    keyframe."""
    import numpy as np

    h, w = a.shape[:2]
    if h % 2 or w % 2:
        a = np.pad(a, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
    vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(a), format="rgb24").reformat(format="yuv420p")
    vf.pts = n
    if key:
        vf.pict_type = av.video.frame.PictureType.I
    packets = ctx.encode(vf)
    if len(packets) != 1:
        raise MarkedError(f"the H.264 encoder answered {len(packets)} packets for one frame")
    return bytes(packets[0]), bool(packets[0].is_keyframe)


class _PictureEncoder(Encoder):
    """A camera picture not marked, sent lossy (connect(pictures="keyframes"), or "auto" past lossless:
    marked_observe._Picture): each one a keyframe of its own at x264's constant QP - picture_qp(), or the one at()
    fixed. It has no rate control to carry from one picture to the next, so the same picture reaches the worker as the
    same pixels whatever was sent before it - only its bytes differ where it is its camera's first (x264's SEI goes with
    it) or its IDR's number, 0 and 1 in turn, is the other. One context a camera, opened anew for another size or QP
    alone.
    """

    kind = "video"
    picture = True

    def __init__(self) -> None:
        self._ctx, self._size, self._n = None, None, 0
        self._fixed: "int | None" = None

    def at(self, qp: "int | None") -> None:
        """Its pictures from the next on at x264's constant QP `qp`, whatever their size - one of auto's tiers past
        lossless (sequence_ai._core.marked_observe.AUTO_QPS), which its robot's line chose - or, None, at picture_qp()
        again. A line never changes it otherwise (Encoder.level does nothing here).
        WHY a QP of the tier's own, not picture_qp's: auto goes no coarser than QP 28 for a picture of any size, as
        coarse as sequence-ai 0.72 sent one (crf 23: QP 28-29 after a connection's first, and 4.0 KB at 224x224 on a
        SO-101's cameras against QP 28's 5.3 KB).
        
"""
        self._fixed = qp

    def encode(self, value: Any) -> dict:
        import av

        a = picture(value, self.kind)
        h, w = int(a.shape[0]), int(a.shape[1])

        qp = self._fixed if self._fixed is not None else picture_qp(h, w)
        if (h, w) != self._size or qp != self.qp:
            self._ctx, self._size, self.qp = _context(av, h, w, {"qp": str(qp)}), (h, w), qp
        data, kf = _one_frame(av, self._ctx, a, self._n, True)
        n, self._n = self._n, self._n + 1
        return _wire(self.kind, codec="h264", w=w, h=h, n=n, kf=kf, data=data)


class _VideoEncoder(Encoder):
    kind = "video"

    def __init__(self, clock: Callable[[], float]) -> None:
        self._h264 = _H264("video", clock)

    def encode(self, value: Any) -> dict:
        return self._h264.encode(value)

    def force_keyframe(self) -> None:
        self._h264.force_keyframe()

    def level(self, n: int) -> None:
        self._h264.level(n)

    @property
    def crf(self) -> "int | None":
        return self._h264.crf


class _DepthEncoder(Encoder):
    kind = "depth"

    def encode(self, value: Any) -> dict:
        import numpy as np

        a = np.asarray(value)
        if a.dtype.kind not in "uif" or a.ndim < 1 or a.size == 0:
            raise MarkedError(f"a depth map is a non-empty array of integers or floats; got {a.dtype} {tuple(a.shape)}")
        codec, data = _predict(a)
        return _wire("depth", codec=codec, dtype=a.dtype.str, shape=list(a.shape), data=data)


class _TactileEncoder(Encoder):
    kind = "tactile"

    def __init__(self, clock: Callable[[], float]) -> None:
        self._h264 = _H264("tactile", clock)

    def encode(self, value: Any) -> dict:
        if not isinstance(value, (bytes, str, dict)) and is_picture(value):
            return self._h264.encode(value)
        return _wire("tactile", codec="raw", value=value)

    def force_keyframe(self) -> None:
        self._h264.force_keyframe()

    def level(self, n: int) -> None:
        self._h264.level(n)

    @property
    def crf(self) -> "int | None":
        return self._h264.crf



def _zstd():
    """zstd as a depth item takes it - zstandard's where it is installed, else Python 3.14's compression.zstd, as
    compressed._zstd: (compress at _ZSTD_LEVEL, the bytes a frame says it holds - None where it says none - and its
    bytes read back up to n, ValueError where they do not read back or hold more than n)."""
    try:
        import zstandard
    except ImportError:
        from .compressed import _stdlib_zstd

        zstd = _stdlib_zstd()

        def said(frame: bytes):
            try:
                return zstd.get_frame_info(frame).decompressed_size
            except zstd.ZstdError as exc:
                raise ValueError(str(exc)) from None

        def unzstd(frame: bytes, n: int) -> bytes:
            d = zstd.ZstdDecompressor()
            try:
                raw = d.decompress(frame, max_length=n)
            except zstd.ZstdError as exc:
                raise ValueError(str(exc)) from None
            if not d.eof:
                raise ValueError(f"it holds more than the {n} bytes it says")
            return raw

        return (lambda b: zstd.compress(b, level=_ZSTD_LEVEL)), said, unzstd

    def said(frame: bytes):
        try:
            n = zstandard.frame_content_size(frame)
        except zstandard.ZstdError as exc:
            raise ValueError(str(exc)) from None
        return None if n == -1 else n

    def unzstd(frame: bytes, n: int) -> bytes:
        try:
            return zstandard.ZstdDecompressor().decompress(frame, max_output_size=n)
        except zstandard.ZstdError as exc:
            raise ValueError(str(exc)) from None

    return (lambda b: zstandard.ZstdCompressor(level=_ZSTD_LEVEL).compress(b)), said, unzstd


def _predict(a) -> tuple[str, bytes]:
    import numpy as np

    le = a.astype(a.dtype.newbyteorder("<"), copy=False)
    size = le.dtype.itemsize
    rows = np.ascontiguousarray(le).reshape(-1, le.shape[-1]).view(f"<u{size}")
    out = rows.copy()
    if le.dtype.kind == "f":
        out[:, 1:] = rows[:, 1:] ^ rows[:, :-1]
        codec = "zstd-xor"
    else:
        out[:, 1:] = rows[:, 1:] - rows[:, :-1]
        signed = out.view(f"<i{size}")
        out = ((signed << 1) ^ (signed >> (8 * size - 1))).view(f"<u{size}")
        codec = "zstd-delta"
    planes = out.view(np.uint8).reshape(-1, size).T.tobytes()
    return codec, _zstd()[0](planes)


def _unpredict(m: dict):
    """A depth item back to its array, read only up to what its dtype and shape say - those at most MAX_STREAM_BYTES -
    and refused before its buffer is made when its frame says more: a few KB of zstd can say gigabytes, and the worker
    decodes a robot's item in its policy's process."""
    import math

    import numpy as np

    from sequence_ai.base.constants.limits import MAX_STREAM_BYTES

    dtype, shape, codec = np.dtype(m["dtype"]), tuple(int(s) for s in m["shape"]), m["codec"]
    size = dtype.itemsize
    want = math.prod(shape) * size
    if codec not in ("zstd-delta", "zstd-xor") or dtype.kind not in "uif" or not shape or min(shape) < 0:
        raise MarkedError(f"a depth map that does not read back: {codec} {m['dtype']} {list(shape)}")
    if want > MAX_STREAM_BYTES:
        raise MarkedError(f"a depth map of {want} bytes ({m['dtype']} {list(shape)}): at most {MAX_STREAM_BYTES}")
    _, said_of, unzstd = _zstd()
    try:
        said = said_of(m["data"])
    except ValueError as exc:
        raise MarkedError(f"a depth map that does not read back: {exc}") from None
    if said not in (None, want):
        raise MarkedError(f"a depth map whose frame says {said} bytes and whose dtype and shape say {want}")
    cols = shape[-1]
    try:
        raw = unzstd(m["data"], max(want, 1))
    except ValueError as exc:
        raise MarkedError(f"a depth map that does not read back: {exc}") from None
    if len(raw) != want:
        raise MarkedError(f"a depth map that does not read back: {codec} {m['dtype']} {list(shape)}")
    rows = np.frombuffer(raw, np.uint8).reshape(size, -1).T.copy().view(f"<u{size}").reshape(-1, cols)
    if codec == "zstd-xor":
        values = np.bitwise_xor.accumulate(rows, axis=1)
    else:
        signed = rows.view(f"<i{size}")
        steps = ((rows >> 1).view(f"<i{size}") ^ -(signed & 1)).view(f"<u{size}")
        values = np.cumsum(steps, axis=1, dtype=f"<u{size}")
    return values.view(dtype.newbyteorder("<")).reshape(shape).astype(dtype, copy=False)



class Decoder:
    """One marked item's stream: `decode(map)` -> the array it carries."""

    def decode(self, m: dict) -> Any:
        return decode_one(m)


class _VideoDecoder(Decoder):
    """H.264 for one stream, frames in order; after a gap in n it waits for a keyframe (NeedsKeyframe until then)."""

    def __init__(self) -> None:
        self._ctx = None
        self._last: int | None = None
        self._whole = False

    def decode(self, m: dict) -> Any:
        import av

        n, kf = int(m["n"]), bool(m["kf"])
        if self._last is not None and n != self._last + 1:
            self._whole = False
        self._last = n
        if kf:
            self._whole = True
        if not self._whole:
            raise NeedsKeyframe(f"{m.get(MARK)} frame {n} follows a gap in its stream and is not a keyframe")
        if self._ctx is None:
            self._ctx = av.CodecContext.create("h264", "r")
            self._ctx.thread_count = 1
        frames = self._ctx.decode(av.Packet(m["data"]))
        if not frames:
            raise MarkedError(f"{m.get(MARK)} frame {n} decoded to nothing")
        import numpy as np

        rgb = frames[-1].to_ndarray(format="rgb24")
        h, w = int(m["h"]), int(m["w"])
        return rgb if rgb.shape[:2] == (h, w) else np.ascontiguousarray(rgb[:h, :w])


def decode_one(m: dict) -> Any:
    """A map with no state between frames - depth, or tactile as it is - back to its value. Video needs its stream's
    Decoder (Streams). A depth map of version 2 is a perception depth item, read by perception's own reader
    (_perceived)."""
    if is_marked(m) and m[MARK] == "depth" and m.get("v") == PERCEIVED_DEPTH:
        return _perceived(m)
    if not is_marked(m) or int(m.get("v") or 0) != VERSION:
        raise MarkedError(f"not a marked item of version {VERSION}: {sorted(m) if isinstance(m, dict) else type(m)}")
    codec = m.get("codec")
    if m[MARK] == "depth":
        return _unpredict(m)
    if m[MARK] == "tactile" and codec == "raw":
        return m.get("value")
    raise MarkedError(f"a {m[MARK]} item in {codec!r} decodes in its stream's order (Streams)")


def _perceived(m: dict) -> Any:
    """A perception depth item (version 2) back to float32 HxW by sequence_ai.perception's reader, imported here so the
    contract alone loads none of it; a map that does not read raises MarkedError. A shape past MAX_STREAM_BYTES as
    float32 is refused before reading, as a depth stream's is (_unpredict): a few KB of zstd can claim gigabytes, and
    the worker decodes it in its policy's process (a robot reading answers on its own machine allows more). Without
    sequence-ai's perception (the contract vendored alone), the MarkedError says so."""
    import math

    from sequence_ai.base.constants.limits import MAX_STREAM_BYTES

    shape = m.get("shape")
    if (isinstance(shape, list) and shape and all(isinstance(s, int) and not isinstance(s, bool) for s in shape)
            and math.prod(shape) * 4 > MAX_STREAM_BYTES):
        raise MarkedError(f"a depth map of {math.prod(shape) * 4} bytes as float32 ({shape}): at most "
                          f"{MAX_STREAM_BYTES}")
    try:
        from sequence_ai import perception

        read, unread = perception.read_depth, perception.PerceptionDecodeError
    except (ImportError, AttributeError) as exc:
        raise MarkedError(f"a perception depth map (depth, version 2) is read by sequence-ai's own perception, which "
                          f"is not here ({exc}): pip install -U sequence-ai") from None
    try:
        return read(m)
    except unread as exc:
        raise MarkedError(f"a depth map that does not read back: {exc}") from None


class Streams:
    """One episode's decoders, by the path of each marked item in its observe data."""

    def __init__(self) -> None:
        self._decoders: dict[tuple, Decoder] = {}

    def decoder(self, path: tuple, m: dict) -> Decoder:
        d = self._decoders.get(path)
        if d is None:
            d = self._decoders[path] = _VideoDecoder() if m.get("codec") == "h264" else Decoder()
        return d


def decode(value: Any, streams: Streams, path: tuple = ()) -> Any:
    """`value` with every marked map in it - in dicts and lists, at any depth - replaced by its array; everything else
    as it was, the same objects. A map that is not marked is walked; one that is decodes with its path's decoder."""
    if isinstance(value, dict):
        if is_marked(value):
            return streams.decoder(path, value).decode(value)
        if not any(_holds_mark(v) for v in value.values()):
            return value
        return {k: decode(v, streams, path + (k,)) for k, v in value.items()}
    if isinstance(value, list):
        if not any(_holds_mark(v) for v in value):
            return value
        return [decode(v, streams, path + (i,)) for i, v in enumerate(value)]
    return value


def _holds_mark(value: Any) -> bool:
    if isinstance(value, dict):
        return is_marked(value) or any(_holds_mark(v) for v in value.values())
    if isinstance(value, list):
        return any(_holds_mark(v) for v in value)
    return False
