"""
What a policy that sees answers each frame with - a depth map, masks, a class map, boxes, a small VLM's words - and how
its robot reads it: one encoding in the SDK, so no template writes its own, and one decoding on the robot, so no robot
does. A perception policy is a policy like any other (deploy, connect, observe, act); it says it is one with
@seq.policy(perception=True), and only then does a robot's act() read its answers this way.

    # the policy's act function, one robot: the observation it was handed, and what it saw in it
    return perception.answer(observation, depth=perception.depth(depth_m), cars=perception.boxes(xyxy, confidence=s))
    # ... a batch of robots (@seq.concurrent): one answer each - a robot whose frame failed is answered that alone
    return perception.answers(observations, depth=perception.depth(depth_batch_m))
    # the robot
    n = policy.observe({"image": frame})
    seen = policy.act(max_age_s=0.2)     # a PerceptionResult: seen["depth"] float32 metres, seen.frame == n,
                                         # seen.age_s, seen.late - True where the frame is older than max_age_s

In one sentence: the robot's observe() numbers each frame, and its worker writes that number into the observation the
policy is handed ("seq.frame", engine.obs_format) → the act function returns answer(observation, ...), an envelope
that names the frame it answers - one that names none, its worker names (framed) → the platform carries it as any
answer (ActResponse.outputs) → the robot's act() reads it back (Policy.act): a PerceptionResult whose light items are
there at once and whose depth maps, class maps and masks are decoded when first read, with the frame's number, when
the robot handed it to observe() (`observed_at`, its own monotonic clock), its age, and whether that age was past the
act's max_age_s.

The envelope, version 1 (`data` and each of `counts` are bin; an item's optional keys go only where they hold some):
  {"__seq__": "perception", "v": 1, "frame": n | None, "captured_at"?: as the robot gave it, "items": {name: item}}
  {"__seq__": "perception", "v": 1, "frame": n | None, "error": {"code": word, "message": words}}
      one robot whose frame its policy did not answer - a batch's other robots answered all the same
  an item, by its kind - or any other value, as it is (a VLM's words, a number, an array):
  {"__seq__": "depth", "v": 2, "codec": "zstd-delta" | "png", "unit": "m", "scale": s, "shape": [h, w], "data"}
      metric depth, uint16 q: 0 no reading, 65535 beyond the range or infinitely far, q x scale metres between.
  {"__seq__": "depth", "v": 2, "codec": ..., "unit": "inverse", "lo": lo, "hi": hi, "shape": [h, w], "data"}
      relative inverse depth, larger nearer: 0 none, 1..65535 the frame's lo..hi, never infinitely far.
  {"__seq__": "labels", "v": 1, "codec": "zstd-delta", "dtype": "|u1" | "<u2", "shape": [h, w], "data", "names"?}
      each pixel's class index; `names` each index's name.
  {"__seq__": "masks", "v": 1, "codec": "rle", "shape": [h, w], "counts": [bin, ...], "label"?, "confidence"?,
   "instance_id"?, "box_index"?}
      each mask its runs, row by row, of 0s then 1s by turns, each a LEB128 varint; `box_index` its box in a boxes item.
  {"__seq__": "boxes", "v": 1, "xyxy": float32 (n, 4), "size"?: [w, h], "confidence"?, "label"?}
  a depth or labels item may say "region": [x0, y0, x1, y1], the pixels of the robot's picture its map covers
      (depth(size=, region=)); without it, the map is the picture at its own size. Every coordinate is in pixels of
      the picture the robot sent, from its top-left corner, x right, y down.
  a "depth" item of version 1 is a robot's own depth stream (sequence_ai.Depth): a reader tells the two by "v" alone.
  Byte for byte: the docs' page "How is a perception answer laid out, byte for byte?".

WHY the frame's number is written where the frame is handed to the policy, not guessed on the robot: an act is
answered from what its worker holds when it is served, so "the newest frame before act()" can be another frame than
the answer's, and a depth map paired with the wrong frame is projected from the wrong pose.
WHY the age is the robot's own clock alone: observe() keeps when each frame was handed over; no server's clock is read
and nothing has to be kept in step. captured_at - the robot's own stamp, any number - goes up and back untouched.
WHY a late answer is handed over, marked: it is still the newest the robot knows of its scene, and a planner with the
frame's number and its pose can use it; an answer of a frame older than one act() already handed over (a reconnect's
or a retry's) is None instead. max_age_s is the one number act() takes for it: only the robot knows how old a frame
may be, and a robot that would rather skip a late result skips it on `.late`.
WHY the deadline is the robot's (act(max_age_s=)), not max_wait_for_batch: that is how long a worker holds an act to
batch it, a few milliseconds, where an answer's age is its upload, that wait, the GPU, the download and the decoding.
WHY decoded on first read: a robot that reads only the boxes decodes no map on its control thread; each header is
checked first, so no answer makes a robot allocate more than MOST_PIXELS a map, MOST_MASKS masks or MOST_BYTES.
WHY zstd-delta and not PNG by default: it writes a 640x480 depth map in about 1 ms, where a 16-bit PNG of about the
same size takes 11 ms - 34 ms for a sensor's noisy map - of the 15 ms a frame may take on its worker, encoding
included. It is also the codec of sequence_ai.Depth's observation items. PNG stays (codec="png") for a robot that reads
it with ROS's or another language's tools, written and read here alone, its bit depth checked.
WHY one envelope a robot, each with its own frame and error: a @seq.concurrent infer answers a list, one answer an
act, which the platform hands each robot (engine.stack.unstack) - one envelope for a whole batch would be split key by
key; and a frame that cannot be answered fails its own robot alone, never the batch.
WHY plain Python 3.9, numpy imported where it is needed: the robot's client installs on 3.9 and never imports
sequence_ai.base; Pillow is imported only to write or read a PNG.
"""
from __future__ import annotations

import io
import logging
import math
import numbers
import re
import struct
import threading
import time
from collections.abc import Mapping
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from .errors import PolicyError

__all__ = [
    "PerceptionResult", "Masks", "FrameError", "PerceptionDecodeError", "UnsupportedEnvelopeVersionError",
    "answer", "answers", "depth", "labels", "masks", "boxes", "check_frames", "decode", "is_answer",
    "FRAME_KEY", "CAPTURED_KEY", "VERSION",
]


MARK, KIND, VERSION = "__seq__", "perception", 1
DEPTH, LABELS, MASKS, BOXES = "depth", "labels", "masks", "boxes"
ITEM_KINDS = (DEPTH, LABELS, MASKS, BOXES)


ITEM_VERSIONS = dict([(DEPTH, 2), (LABELS, 1), (MASKS, 1), (BOXES, 1)])


FRAME_KEY, CAPTURED_KEY = "seq.frame", "seq.captured_at"
PLATFORM_KEYS = (FRAME_KEY, CAPTURED_KEY)


_NOT_ITEMS = ("frame", "captured_at", "observation", "observations", "actions")





SINCE = "0.75.0"
READS_HEADER, READS = "X-Seq-Reads", "perception/1"
_AGENT = re.compile(r"\bsequence-ai-python/(\d+)\.(\d+)\.(\d+)")
CODECS = ("zstd-delta", "png")
UNITS = ("m", "inverse")
DEFAULT_SCALE = 0.001
_NONE, _BEYOND, _TOP = 0, 65535, 65535





MOST_PIXELS = 64 * 1024 * 1024
MOST_MASKS = 4096
MOST_BOXES = 100_000
MOST_BYTES = 128 * 1024 * 1024

_VARINT_MOST = 5
_ZSTD_LEVEL = 1
_PNG_HEAD = b"\x89PNG\r\n\x1a\n"

_log = logging.getLogger("sequence_ai")


_SAID: set = set()
_SAID_LOCK = threading.Lock()



class PerceptionDecodeError(PolicyError):
    """A perception answer this robot could not read - its envelope, or the item read just now: what it says is not
    what it holds, says more than a robot allocates for one (MOST_PIXELS, MOST_MASKS, MOST_BOXES, MOST_BYTES), or names
    a codec this sequence-ai does not read. `.raw` is the answer as it came, every byte of it."""

    def __init__(self, message: str, *, raw: Any = None, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.raw = raw


class UnsupportedEnvelopeVersionError(PerceptionDecodeError):
    """A perception answer of a version this sequence-ai does not read: `pip install -U sequence-ai`, or `.raw` for it
    as it came. Never handed over as a plain dict in place of a result: a robot's code reads a result, and a dict where
    it expects one would be read wrong."""


class FrameError(ValueError):
    """A robot's frame its policy will not take - its row in answers() is answered this alone, and that robot's act()
    raises PolicyError with its words. `code` says what kind, in a word ("frame": its shape, channels or size)."""

    def __init__(self, message: str, *, code: str = "frame") -> None:
        super().__init__(message)
        self.code = code


def _numpy() -> Any:
    """numpy, imported where it is first needed: `import sequence_ai` loads none of it."""
    import numpy

    return numpy


def older_than_since(agent: str) -> Optional[Tuple[str, str]]:
    """(its version, SINCE) for a User-Agent that names a sequence-ai older than SINCE ("sequence-ai-python/0.71.12");
    None for one as new or newer, and for any other agent."""
    found = _AGENT.search(agent or "")
    if found is None:
        return None
    if tuple(int(part) for part in found.groups()) >= tuple(int(part) for part in SINCE.split(".")):
        return None
    return ".".join(found.groups()), SINCE



class _Item:
    """An item of an answer as the policy gave it (depth(), labels(), masks(), boxes()), kept as it is: answer()
    encodes it, answers() a robot's row of it at a time, so one robot's row that does not encode fails it alone."""

    __slots__ = ()

    def _rows(self) -> int:
        """How many robots' rows it holds, for answers(): its first value's first axis, or its length."""
        raise NotImplementedError

    def _row(self, i: int) -> "_Item":
        """Robot i's row of it, as an item of one robot's."""
        raise NotImplementedError

    def _wire(self) -> dict:
        """The item's map, as a robot reads it (the module's docstring); raises what it cannot be encoded for."""
        raise NotImplementedError


class _Depth(_Item):
    __slots__ = ("value", "unit", "scale", "codec", "size", "region")

    def __init__(self, value: Any, unit: str, scale: float, codec: str, size: Any, region: Any) -> None:
        self.value, self.unit, self.scale, self.codec = value, unit, scale, codec
        self.size, self.region = size, region

    def _rows(self) -> int:
        return _length(self.value, "depth")

    def _row(self, i: int) -> "_Depth":
        return _Depth(self.value[i], self.unit, self.scale, self.codec, _shared(self.size, 2, i),
                      _shared(self.region, 4, i))

    def _wire(self) -> dict:
        np = _numpy()
        a = _plane(np, self.value, "a depth map")
        if a.dtype.kind not in "uif":
            raise TypeError(f"a depth map holds numbers, and this one holds {a.dtype}")
        a, region = _fitted(np, a, self.size, self.region)
        q, said = _quantized(np, a, self.unit, self.scale)
        item = _item(DEPTH, codec=self.codec, unit=self.unit, **said, shape=[int(a.shape[0]), int(a.shape[1])])
        if region is not None:
            item["region"] = region
        item["data"] = _zstd_delta(np, q) if self.codec == "zstd-delta" else _png16(np, q)
        return item


class _Labels(_Item):
    __slots__ = ("value", "names", "size", "region")

    def __init__(self, value: Any, names: Any, size: Any, region: Any) -> None:
        self.value, self.names, self.size, self.region = value, names, size, region

    def _rows(self) -> int:
        return _length(self.value, "labels")

    def _row(self, i: int) -> "_Labels":

        names = self.names if _all_names(self.names) else _at(self.names, i, nested=True)
        return _Labels(self.value[i], names, _shared(self.size, 2, i), _shared(self.region, 4, i))

    def _wire(self) -> dict:
        np = _numpy()
        a = _plane(np, self.value, "a class map")
        if a.dtype.kind not in "ui" or (a.size and (int(a.min()) < 0 or int(a.max()) > 65535)):
            raise ValueError(f"a class map holds class indices from 0 to 65535, and this one holds {a.dtype}"
                             + (f" from {int(a.min())} to {int(a.max())}" if a.size else ""))
        a, region = _fitted(np, a, self.size, self.region)

        small = not a.size or int(a.max()) < 256
        ids = a.astype(np.uint8 if small else np.uint16, copy=False)
        item = _item(LABELS, codec="zstd-delta", dtype="|u1" if small else "<u2",
                     shape=[int(a.shape[0]), int(a.shape[1])], data=_zstd_delta(np, ids))
        if region is not None:
            item["region"] = region
        if self.names is not None:
            item["names"] = [str(n) for n in self.names]
        return item


class _Masks(_Item):
    __slots__ = ("value", "label", "confidence", "instance_id", "box_index")

    def __init__(self, value: Any, label: Any, confidence: Any, instance_id: Any, box_index: Any) -> None:
        self.value, self.label, self.confidence = value, label, confidence
        self.instance_id, self.box_index = instance_id, box_index

    def _rows(self) -> int:
        return _length(self.value, "masks")

    def _row(self, i: int) -> "_Masks":
        return _Masks(self.value[i], _at(self.label, i, nested=True), _at(self.confidence, i, nested=True),
                      _at(self.instance_id, i, nested=True), _at(self.box_index, i, nested=True))

    def _wire(self) -> dict:
        np = _numpy()
        stack = _mask_stack(np, self.value)
        n, h, w = (int(s) for s in stack.shape)
        item = _item(MASKS, codec="rle", shape=[h, w], counts=[_runs(np, stack[i]) for i in range(n)])

        for key, value, kind in (("label", self.label, "label"), ("confidence", self.confidence, "f4"),
                                 ("instance_id", self.instance_id, "i4"), ("box_index", self.box_index, "i4")):
            if value is not None:
                item[key] = _column(np, value, n, key, kind)
        return item


class _Boxes(_Item):
    __slots__ = ("xyxy", "confidence", "label", "size")

    def __init__(self, xyxy: Any, confidence: Any, label: Any, size: Any) -> None:
        self.xyxy, self.confidence, self.label, self.size = xyxy, confidence, label, size

    def _rows(self) -> int:
        return _length(self.xyxy, "boxes")

    def _row(self, i: int) -> "_Boxes":

        size = self.size if _is_size(self.size) else _at(self.size, i, nested=True)
        return _Boxes(self.xyxy[i], _at(self.confidence, i, nested=True), _at(self.label, i, nested=True), size)

    def _wire(self) -> dict:
        np = _numpy()
        _raise_failed(self.xyxy)
        xyxy = np.asarray(_host(self.xyxy), dtype=np.float32)
        if xyxy.size == 0:
            xyxy = xyxy.reshape(0, 4)
        if xyxy.ndim != 2 or xyxy.shape[1] != 4:
            raise ValueError(f"boxes are (n, 4), each x0, y0, x1, y1 - these are {tuple(xyxy.shape)}")
        n = int(xyxy.shape[0])
        if n > MOST_BOXES:
            raise ValueError(f"{n} boxes: an answer holds at most {MOST_BOXES}")
        item = _item(BOXES, xyxy=np.ascontiguousarray(xyxy))
        if self.size is not None:
            if not _is_size(self.size):
                raise ValueError(f"size is the picture's (width, height), not {self.size!r}")
            item["size"] = [int(self.size[0]), int(self.size[1])]
        for key, value, kind in (("confidence", self.confidence, "f4"), ("label", self.label, "label")):
            if value is not None:
                item[key] = _column(np, value, n, key, kind)
        return item


def depth(value: Any, *, unit: str = "m", scale: float = DEFAULT_SCALE, codec: str = "zstd-delta", size: Any = None,
          region: Any = None) -> _Item:
    """A depth map as an answer's item: HxW numbers. unit="m" (the default): metres - NaN, a value at or below 0 or
    -inf none, +inf or one past 65534 x scale beyond the range - kept in steps of `scale` metres (0.001: millimetres, up
    to 65.534 m; 0.0001 for a wrist camera's tenth of a millimetre). unit="inverse": relative inverse depth, larger
    nearer (what Depth Anything V2's relative models answer), kept from its own least to its greatest in 65535 steps,
    NaN and infinities none. codec="zstd-delta" (the default, about as small as a PNG and many times faster to write)
    or "png" (a 16-bit greyscale PNG any PNG reader opens).
    `region`: (x0, y0, x1, y1), the pixels of the map alone that go - what a robot asked about; `size`: (width,
    height) the map goes at, each pixel the nearest of the map's, never a blend of a near and a far one - (320, 240)
    for a quarter of a 640x480 map's bytes. The robot reads which pixels of its picture the map covers
    (PerceptionResult.region). For answers(), a batch: (B, H, W), or a list of B maps; a size or region every robot's,
    or a list of B."""
    if unit not in UNITS:
        raise ValueError(f"unit is one of {', '.join(UNITS)} - metres, or relative inverse depth - not {unit!r}")
    if codec not in CODECS:
        raise ValueError(f"codec is one of {', '.join(CODECS)}, not {codec!r}")
    if not isinstance(scale, numbers.Real) or isinstance(scale, bool) or not (0 < float(scale) < math.inf):
        raise ValueError(f"scale is the metres one step of a depth map is, more than 0 - not {scale!r}")
    return _Depth(value, unit, float(scale), codec, size, region)


def labels(value: Any, *, names: Optional[Sequence[Any]] = None, size: Any = None, region: Any = None) -> _Item:
    """A semantic segmentation as an answer's item: an HxW map of class indices, 0 to 65535, each pixel's class, and
    `names` each index's name (["ground", "grass", ...]); `region` and `size` as depth() takes them. For answers(), a
    batch: (B, H, W), or a list of B maps, and names one list for every robot or a list of B."""
    return _Labels(value, None if names is None else names, size, region)


def masks(value: Any, *, label: Any = None, confidence: Any = None, instance_id: Any = None, box_index: Any = None) -> _Item:
    """Instance masks as an answer's item: (n, H, W) - nonzero in the object - a list of n HxW masks, or one HxW; any
    number of one class, each mask with its own `label` (a name or a class index; class indices a numpy or torch integer
    array too, whose kind a robot reads with no masks as well), `confidence`, `instance_id` (the same
    object from frame to frame, where a tracker says so) and `box_index` (its box in a boxes() item of the same
    answer): n of each, or none. For answers(), a batch: a list of B of those, and each of the four a list of B."""
    return _Masks(value, label, confidence, instance_id, box_index)


def boxes(xyxy: Any, *, confidence: Any = None, label: Any = None, size: Any = None) -> _Item:
    """Boxes as an answer's item: (n, 4), each x0, y0, x1, y1 in pixels of the picture the robot sent, from its top-left
    corner, x right and y down; `size` that picture's (width, height); `confidence` and `label` n of each - label names,
    or class indices: whole numbers, or a numpy or torch integer array, whose kind a robot reads with no boxes as well.
    For answers(), a batch: a list of B (n, 4) - or (B, n, 4) - confidence and label a list of B; a size of two numbers
    is every robot's picture's."""
    return _Boxes(xyxy, confidence, label, size)


def answer(observation: Any = None, *, frame: Any = ..., captured_at: Any = ..., **items: Any) -> dict:
    """One robot's answer: each item by its name - depth(), labels(), masks() and boxes() encoded, any other value
    (a VLM's words, a number, an array) as it is - and the frame it answers: `observation`'s, the observation the act
    function was handed, whose number its worker wrote in it ("seq.frame") - None where none is, which its worker
    names as it sends the answer: the frame it handed the act (framed). `frame=` names one the policy chooses itself -
    an observe function's `step`, say - which its worker keeps.
    Every array an item holds may be a torch tensor as its model gave it - on its GPU, of any dtype, bfloat16 too, its
    grad kept - copied here once and sent as numpy's of the same values would be. Raises what an item cannot be encoded
    for, as any act function that raises: the act fails."""
    return _envelope(items, _frame_of(observation, frame), _captured_of(observation, captured_at))


def answers(observations: Any = None, *, frame: Any = ..., captured_at: Any = ..., **items: Any) -> List[dict]:
    """A batch's answers, one a robot in its order (@seq.concurrent): `observations` as the act function was handed
    them - the batch, its "seq.frame" a row a robot, or a list of each robot's - and each item a row a robot: an
    item of depth(), labels(), masks() or boxes() given the batch's rows, a list of B, or an array whose first axis is
    B; a string, a number or None is every robot's. `frame=` a list of B, for a policy handed no observations.
    A robot whose row cannot be encoded, or whose value in it is an exception - a frame the policy did not take
    (check_frames(), FrameError) - or whose frame is no frame's number, is answered that error alone (its frame None
    where it is the frame that does not read, which its worker then names, framed), and its act() raises PolicyError in
    its words: the others are answered as ever. Rows that disagree on B are the policy's own error, raised for the
    batch."""
    size = _batch_size(observations, frame, captured_at, items)
    out = []
    for i in range(size):
        seen = _row_of_observations(observations, i)

        number = None
        try:


            number = _frame_of(seen, _at(frame, i) if frame is not ... else ...)
            row = {name: (value._row(i) if isinstance(value, _Item) else _at(value, i))
                   for name, value in items.items()}
            stamp = _captured_of(seen, _at(captured_at, i) if captured_at is not ... else ...)
            out.append(_envelope(row, number, stamp))
        except Exception as exc:
            _say_failed(i, size, exc)
            out.append(_failed_envelope(number, exc))
    return out


def check_frames(frames: Any, *, channels: Optional[int] = None, max_pixels: Optional[int] = None,
                 dtype: Any = None) -> list:
    """A batch's frames checked one a robot before any goes into one GPU tensor: each frame as it is, or a FrameError in
    its place for one that is no HxW or HxWxC array, has another number of channels than `channels`, more pixels than
    `max_pixels`, or another dtype than `dtype` - which answers() answers its robot alone. So a 4K frame, or a picture
    of the wrong kind, fails its own robot, and never the batch's tensor, its memory or the others' answers."""
    np = _numpy()
    out = []
    for i in range(_length(frames, "frames")):
        frame = frames[i]
        try:

            a = frame if hasattr(frame, "shape") and hasattr(frame, "dtype") else np.asarray(frame)
            shape = tuple(int(n) for n in a.shape)
            if len(shape) not in (2, 3) or 0 in shape:
                raise FrameError(f"robot {i}'s frame is {shape}: a picture is HxW or HxWxC")
            if channels is not None and (shape[2] if len(shape) == 3 else 1) != channels:
                raise FrameError(f"robot {i}'s frame has {shape[2] if len(shape) == 3 else 1} channels, not {channels}")
            pixels = shape[0] * shape[1]
            if max_pixels is not None and pixels > max_pixels:
                raise FrameError(f"robot {i}'s frame is {shape[1]}x{shape[0]}, {pixels} pixels: this policy takes "
                                 f"at most {max_pixels}", code="too_large")
            held = a.dtype.name if isinstance(a.dtype, np.dtype) else str(a.dtype).rsplit(".", 1)[-1]
            if dtype is not None and held != np.dtype(dtype).name:
                raise FrameError(f"robot {i}'s frame holds {held}, not {np.dtype(dtype)}")
            out.append(frame)
        except FrameError as exc:
            out.append(exc)
        except Exception as exc:
            out.append(FrameError(f"robot {i}'s frame is no array: {exc}"))
    return out



def _item(kind: str, **fields: Any) -> dict:
    """An item's map: its kind under MARK, its kind's version (ITEM_VERSIONS), then its own fields."""
    return dict([(MARK, kind), ("v", ITEM_VERSIONS[kind]), *fields.items()])


def _envelope(items: Dict[str, Any], frame: Optional[int], captured_at: Any) -> dict:
    """One robot's envelope: its frame - always said, None where it is not known - its captured_at where the robot
    gave one, and its items encoded."""
    out: Dict[str, Any] = dict([(MARK, KIND), ("v", VERSION), ("frame", frame)])
    if captured_at is not None:
        out["captured_at"] = captured_at
    named: Dict[str, Any] = {}
    for name, value in items.items():
        if name in _NOT_ITEMS:
            raise ValueError(f"{name!r} is no item's name: an answer keeps it for the platform"
                             + (" (a later version's: actions and what a policy saw in one answer)"
                                if name == "actions" else ""))
        _raise_failed(value)
        named[name] = value._wire() if isinstance(value, _Item) else value
    out["items"] = named
    return out


def _failed_envelope(frame: Optional[int], exc: BaseException) -> dict:
    """One robot's envelope that says its frame was not answered, and why: a code - the error's own, a FrameError's or
    its type's name - and its words."""
    code = getattr(exc, "code", None)
    code = code if isinstance(code, str) and code else type(exc).__name__
    words = str(exc) or type(exc).__name__
    return dict([(MARK, KIND), ("v", VERSION), ("frame", frame), ("error", {"code": code, "message": words})])


def framed(value: Any, frame: Optional[int], captured_at: Any = None) -> Any:
    """A perception policy's answer as its worker sends it back: an envelope that names no frame names `frame`, the
    number of the frame its act was answered from, and - one of items that says no stamp - `captured_at`, the robot's
    own stamp of that frame ("seq.captured_at"), in a copy, so an answer the policy keeps and answers again is left as
    it made it; any other value, and an envelope that names a frame of its own - whose stamp only it knows - as it is.
    WHY by its worker: an act function that takes its inputs by name is handed no "seq.frame" nor "seq.captured_at"
    (base.by_name), and one that makes its answer with no observation names neither, so its robot could not tell which
    frame an answer is of, how old it is, nor read its own stamp of it back (PerceptionResult.captured_at)."""
    if frame is None or not is_answer(value) or value.get("frame") is not None:
        return value
    out = {**value, "frame": frame}
    stamp = _captured_of(None, captured_at)
    if stamp is not None and "items" in out and out.get("captured_at") is None:

        items = out.pop("items")
        out["captured_at"], out["items"] = stamp, items
    return out


def _say_failed(i: int, size: int, exc: BaseException) -> None:
    """One robot of a batch answered its error alone, said on the policy's log once a process for each kind of it."""
    key = (type(exc).__name__, str(exc)[:200])
    with _SAID_LOCK:
        if key in _SAID or len(_SAID) >= 256:
            return
        _SAID.add(key)
    _log.warning("perception.answers(): robot %d of a batch of %d is answered its error alone, the others as ever: %s: "
                 "%s", i, size, type(exc).__name__, exc)


def _raise_failed(value: Any) -> None:
    """A value that is an exception - a frame the policy did not take, in its robot's row - raised, for that robot's
    envelope to say."""
    if isinstance(value, BaseException):
        raise value


def _frame_of(observation: Any, given: Any) -> Optional[int]:
    """The frame an answer is of: `given` where the policy named one (... where it did not), else the observation's
    "seq.frame" - None where it holds none."""
    value = given if given is not ... else (observation.get(FRAME_KEY) if isinstance(observation, Mapping) else None)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) and not _is_whole(value):
        raise ValueError(f"a frame is the number observe() gave it, a whole number - not {value!r}")
    number = int(value)
    if number < 0:
        raise ValueError(f"a frame's number is 0 or more, not {number}")
    return number


def _captured_of(observation: Any, given: Any) -> Any:
    """The robot's own stamp of the frame, as it gave it (observe(captured_at=)): `given`, else the observation's -
    None where there is none. A number of numpy's goes as Python's, which every msgpack and JSON reader reads."""
    value = given if given is not ... else (observation.get(CAPTURED_KEY) if isinstance(observation, Mapping)
                                            else None)
    if value is None:
        return None
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    return value


def _is_whole(value: Any) -> bool:
    """A numpy integer, or anything that is a whole number by its __index__."""
    try:
        return int(value.__index__()) == value
    except (AttributeError, TypeError, ValueError):
        return False


def _is_size(value: Any) -> bool:
    """A picture's (width, height): two whole numbers above 0."""
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and all(isinstance(v, numbers.Integral) and not isinstance(v, bool) and v > 0 for v in value))


def _length(value: Any, what: str) -> int:
    """How many robots' rows a batched value holds: its first axis, or its length."""
    shape = getattr(value, "shape", None)
    if shape is not None and len(shape) >= 1:
        return int(shape[0])
    if isinstance(value, (list, tuple)):
        return len(value)
    raise ValueError(f"answers() takes {what} a row a robot - a list, or an array whose first axis is the batch's - "
                     f"and this is a {type(value).__name__}")


def _at(value: Any, i: int, *, nested: bool = False) -> Any:
    """Robot i's row of a batched value: a list's, a tuple's or an array's i-th; a string, a number or None every
    robot's. `nested`: an item's own field (a label list, a confidence array) - None stays None, as for every robot."""
    if value is None or isinstance(value, (str, bytes, bool, numbers.Number)):
        return value
    if isinstance(value, (list, tuple)) or getattr(value, "shape", None) is not None and len(value.shape) >= 1:
        return value[i]
    if nested:
        raise ValueError(f"answers() takes an item's field a row a robot - a list, or an array whose first axis is the "
                         f"batch's - and this is a {type(value).__name__}")
    return value


def _batch_size(observations: Any, frame: Any, captured_at: Any, items: Dict[str, Any]) -> int:
    """B, the robots of the batch: what every batched value says, the same; ValueError, naming each, where they
    disagree or none says it."""
    said: Dict[str, int] = {}
    if observations is not None:
        if isinstance(observations, Mapping):
            rows = observations.get(FRAME_KEY)
            if rows is not None and not isinstance(rows, numbers.Number):
                said["observations"] = _length(rows, "observations")
        else:
            said["observations"] = _length(observations, "observations")
    for name, value in (("frame", frame), ("captured_at", captured_at)):
        if value is not ... and value is not None:
            said[name] = _length(value, name)
    for name, value in items.items():
        if isinstance(value, _Item):
            said[name] = value._rows()
        elif isinstance(value, (list, tuple)) or getattr(value, "shape", None) is not None and len(value.shape) >= 1:
            said[name] = _length(value, name)
    if not said:
        raise ValueError("answers() answers a batch: give it the observations, or an item a row a robot")
    if len(set(said.values())) > 1:
        raise ValueError("answers()'s rows a robot disagree: " + ", ".join(f"{k} {v}" for k, v in said.items()))
    return next(iter(said.values()))


def _row_of_observations(observations: Any, i: int) -> Any:
    """Robot i's observation, for its frame and stamp alone: a list's i-th, or the batch's two keys' i-th."""
    if observations is None:
        return None
    if isinstance(observations, Mapping):
        return {key: _at(observations[key], i) for key in PLATFORM_KEYS if observations.get(key) is not None}
    return observations[i]


def _shared(value: Any, n: int, i: int) -> Any:
    """A size (n=2) or a region (n=4) of a batch: one of n numbers is every robot's, anything else a row a robot."""
    if value is None or (isinstance(value, (list, tuple)) and len(value) == n
                         and all(isinstance(v, numbers.Number) for v in value)):
        return value
    return _at(value, i, nested=True)


def _all_names(value: Any) -> bool:
    """A list of class names - every robot's, in a batch - rather than a list a robot."""
    return isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value)


def _fitted(np: Any, a: Any, size: Any, region: Any) -> Tuple[Any, Optional[List[int]]]:
    """A dense map as it goes: its `region` (x0, y0, x1, y1) alone, then at `size` (width, height), each pixel the
    nearest of the map's - and the region of the robot's picture it covers, the whole map's where no region is given;
    None where neither is given."""
    if size is None and region is None:
        return a, None
    h, w = int(a.shape[0]), int(a.shape[1])
    x0, y0, x1, y1 = 0, 0, w, h
    if region is not None:
        if (not isinstance(region, (list, tuple)) or len(region) != 4
                or not all(isinstance(v, numbers.Integral) and not isinstance(v, bool) for v in region)):
            raise ValueError(f"region is (x0, y0, x1, y1), whole pixels of the map - not {region!r}")
        x0, y0, x1, y1 = (int(v) for v in region)
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(f"region {tuple(region)} is no part of a {w}x{h} map: 0 <= x0 < x1 <= {w}, "
                             f"0 <= y0 < y1 <= {h}")
        a = a[y0:y1, x0:x1]
    if size is not None:
        if not _is_size(size):
            raise ValueError(f"size is the (width, height) a map goes at, two whole numbers above 0 - not {size!r}")
        out_w, out_h = int(size[0]), int(size[1])
        if out_w * out_h > MOST_PIXELS:
            raise ValueError(f"size {out_w}x{out_h}: a map goes at most at {MOST_PIXELS} pixels")
        in_h, in_w = int(a.shape[0]), int(a.shape[1])

        rows = np.minimum(((np.arange(out_h) + 0.5) * in_h / out_h).astype(np.int64), in_h - 1)
        cols = np.minimum(((np.arange(out_w) + 0.5) * in_w / out_w).astype(np.int64), in_w - 1)
        a = a[rows[:, None], cols[None, :]]
    return a, [x0, y0, x1, y1]


def _plane(np: Any, value: Any, what: str) -> Any:
    """An HxW array of `value`, refused where it is none or more than MOST_PIXELS."""
    _raise_failed(value)
    a = np.asarray(_host(value))
    if a.ndim != 2 or 0 in a.shape:
        raise ValueError(f"{what} is HxW, and this one is {tuple(a.shape)}"
                         + (" - a batch's maps go to answers() as (B, H, W), a robot's row each"
                            if a.ndim == 3 else ""))
    if a.size > MOST_PIXELS:
        raise ValueError(f"{what} of {a.shape[1]}x{a.shape[0]}: at most {MOST_PIXELS} pixels")
    return a


def _quantized(np: Any, a: Any, unit: str, scale: float) -> Tuple[Any, dict]:
    """A depth map's uint16 values and what reads them back (the module's docstring): metric - 0 none, 65535 beyond,
    q x scale between - or relative inverse depth from its frame's lo to hi in 1..65535."""
    f = a.astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        if unit == "m":
            steps = f / scale
            known = ~np.isnan(steps) & (steps > 0)
            beyond = known & (steps >= _BEYOND - 0.5)
            q = np.where(beyond, _BEYOND, np.where(known, np.maximum(np.rint(steps), 1), _NONE))
            return q.astype(np.uint16), {"scale": scale}
        known = np.isfinite(f)
        if not known.any():
            return np.zeros(a.shape, np.uint16), {"lo": 0.0, "hi": 0.0}
        lo, hi = float(f[known].min()), float(f[known].max())
        span = hi - lo

        q = np.where(known, 1 + (np.rint((f - lo) / span * (_TOP - 1)) if span > 0 else 0), _NONE)
        return q.astype(np.uint16), {"lo": lo, "hi": hi}


def _mask_stack(np: Any, value: Any) -> Any:
    """(n, H, W) of bools: an array of n masks, a list of HxW ones, or one HxW."""
    _raise_failed(value)
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("masks() of an empty list has no picture's size: give (0, H, W) for none")
        for m in value:
            _raise_failed(m)
        stack = np.stack([np.asarray(_host(m)) for m in value])
    else:
        stack = np.asarray(_host(value))
        if stack.ndim == 2:
            stack = stack[None]
    if stack.ndim != 3 or 0 in stack.shape[1:]:
        raise ValueError(f"masks are (n, H, W), a list of HxW, or one HxW - these are {tuple(stack.shape)}")
    if stack.shape[0] > MOST_MASKS:
        raise ValueError(f"{stack.shape[0]} masks: an answer holds at most {MOST_MASKS}")
    if int(stack.shape[1]) * int(stack.shape[2]) > MOST_PIXELS:
        raise ValueError(f"masks of {stack.shape[2]}x{stack.shape[1]}: at most {MOST_PIXELS} pixels")
    return stack != 0


def _host(value: Any) -> Any:
    """A torch tensor a policy's model gave, on any device and of any dtype, as numpy holds it on this host: detached,
    copied here once in its own dtype - bfloat16's two bytes a value - and made float32 only where numpy has no such
    dtype (bfloat16, a float8), which holds each of its values exactly; anything else as it is. Each field is made of it
    what the format says as of any array, so a tensor goes byte for byte as its values would as numpy's. torch is never
    imported here."""
    if not (hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy")):
        return value
    tensor = value.detach().cpu()
    try:
        return tensor.numpy()
    except TypeError:
        return tensor.float().numpy()


def _label_values(value: Any) -> Optional[list]:
    """A label's values as Python's: an array's by one tolist() - a torch tensor's comes as numpy's (_host), copied
    from its GPU once - and then each value that has a tolist() of its own by that (a tensor's 0-d element, a numpy 0-d
    array or whole number in a list): never a value whose str() would go as a name, 'tensor(3)'. None for a string or
    a single value, which no label is."""
    if isinstance(value, (str, bytes)):
        return None
    listed = value.tolist() if hasattr(value, "tolist") else value
    if not isinstance(listed, (list, tuple)):
        try:
            listed = list(listed)
        except TypeError:
            return None
    return [v.tolist() if hasattr(v, "tolist") and not isinstance(v, (str, bytes)) else v for v in listed]


def _whole_dtype(value: Any) -> Optional[bool]:
    """Whether `value` is an array of whole numbers by its own dtype ("i", "u"), however many it holds - a torch tensor
    as numpy holds it (_host) - None where it has no dtype (a list, a tuple), whose none says no kind."""
    kind = getattr(getattr(value, "dtype", None), "kind", None)
    return kind in "iu" if isinstance(kind, str) else None


def _column(np: Any, value: Any, n: int, key: str, kind: str) -> Any:
    """An item's field of one value a mask or a box: n of them, as `kind` says - "f4" float32, "i4" int32, "label" a
    list of names or an int32 array of class indices."""
    _raise_failed(value)
    if kind == "label":
        value = _host(value)
        values = _label_values(value)
        if values is None or len(values) != n:
            raise ValueError(f"{key} is one a {'mask' if n else 'row'} - {n} of them - not {value!r}")


        floats = [v for v in values if isinstance(v, float)]
        if floats:
            raise ValueError(f"{key} holds floats, such as {floats[0]!r}: give class indices as whole numbers - "
                             "cls.long() or .astype(int) - and names as strings")


        if _whole_dtype(value) or (values and all(isinstance(v, numbers.Integral) and not isinstance(v, bool)
                                                  for v in values)):
            return np.asarray(values, dtype=np.int32)
        return [v if isinstance(v, str) else str(v) for v in values]
    a = np.asarray(_host(value), dtype=np.float32 if kind == "f4" else np.int32).reshape(-1)
    if a.shape[0] != n:
        raise ValueError(f"{key} is one a mask or box - {n} of them - and this holds {a.shape[0]}")
    return a



def _zstd() -> Tuple[Callable[[bytes], bytes], Callable[[bytes], Optional[int]], Callable[[bytes, int], bytes]]:
    """zstd as a map takes it - zstandard's where it is installed, else Python 3.14's compression.zstd, as
    sequence_ai.base's depth items take it: (compress at level 1, the bytes a frame says it holds - None where it says
    none - and its bytes read back up to n, ValueError where they do not read back or hold more than n)."""
    try:
        import zstandard
    except ImportError:
        try:
            from compression import zstd
        except ImportError:
            raise ModuleNotFoundError("No module named 'zstandard'", name="zstandard") from None

        def said(frame: bytes) -> Optional[int]:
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

    def said_(frame: bytes) -> Optional[int]:
        try:
            n = zstandard.frame_content_size(frame)
        except zstandard.ZstdError as exc:
            raise ValueError(str(exc)) from None
        return None if n == -1 else n

    def unzstd_(frame: bytes, n: int) -> bytes:
        try:
            return zstandard.ZstdDecompressor().decompress(frame, max_output_size=n)
        except zstandard.ZstdError as exc:
            raise ValueError(str(exc)) from None

    return (lambda b: zstandard.ZstdCompressor(level=_ZSTD_LEVEL).compress(b)), said_, unzstd_


def _zstd_delta(np: Any, a: Any) -> bytes:
    """An HxW map of uint8 or uint16, as zstd-delta writes it (the docs' "How is a perception answer laid out, byte for
    byte?"): each row's values less their left neighbour - the first less 0 - modulo 2^bits, zigzagged, little-endian,
    the low bytes of every value then the high bytes, one zstd frame at level 1. The bytes sequence_ai.base's depth
    item carries for the same uint16 map (codec.marked._predict), which a test holds."""
    size = a.dtype.itemsize
    rows = np.ascontiguousarray(a, dtype=f"<u{size}")
    out = rows.copy()
    out[:, 1:] = rows[:, 1:] - rows[:, :-1]
    signed = out.view(f"<i{size}")
    out = ((signed << 1) ^ (signed >> (8 * size - 1))).view(f"<u{size}")
    planes = out.view(np.uint8).reshape(-1, size).T.tobytes()
    return _zstd()[0](planes)


def _undelta(np: Any, data: Any, h: int, w: int, size: int) -> Any:
    """zstd-delta's bytes back to the HxW map of `size`-byte values they are, read only up to what h, w and size say -
    and refused, before anything is allocated, where the zstd frame says more."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError(f"its data is {type(data).__name__}, not bytes")
    want = h * w * size
    _, said_of, unzstd = _zstd()
    said = said_of(bytes(data))
    if said not in (None, want):
        raise ValueError(f"its zstd frame says {said} bytes, and its shape {h}x{w} of {size}-byte values says {want}")
    raw = unzstd(bytes(data), max(want, 1))
    if len(raw) != want:
        raise ValueError(f"it holds {len(raw)} bytes, and its shape {h}x{w} of {size}-byte values says {want}")
    rows = np.frombuffer(raw, np.uint8).reshape(size, -1).T.copy().view(f"<u{size}").reshape(h, w)
    signed = rows.view(f"<i{size}")
    steps = ((rows >> 1).view(f"<i{size}") ^ -(signed & 1)).view(f"<u{size}")
    return np.cumsum(steps, axis=1, dtype=f"<u{size}")



def _png16(np: Any, q: Any) -> bytes:
    """A uint16 HxW map as a 16-bit greyscale PNG, Pillow's writer at its own level: a picture any PNG reader opens.
    Built from the values' little-endian bytes as Pillow's "I;16" - its 16-bit greyscale since long before Pillow 10,
    which its PNG writer writes big-endian, as PNG is - never from an array whose byte order Pillow guesses."""
    from PIL import Image

    h, w = (int(s) for s in q.shape)
    image = Image.frombytes("I;16", (w, h), np.ascontiguousarray(q, dtype="<u2").tobytes())
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _unpng16(np: Any, data: Any, h: int, w: int) -> Any:
    """A 16-bit greyscale PNG back to its HxW uint16 values: its header read first - a PNG, 16 bits, greyscale, of the
    item's shape - and refused where it is not, before Pillow decodes a pixel."""
    from PIL import Image

    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError(f"its data is {type(data).__name__}, not bytes")
    raw = bytes(data)
    if len(raw) < 33 or raw[:8] != _PNG_HEAD or raw[12:16] != b"IHDR":
        raise ValueError("its data is no PNG")
    pw, ph, bits, colour = struct.unpack(">IIBB", raw[16:26])
    if bits != 16 or colour != 0:
        raise ValueError(f"its PNG is {bits}-bit, colour type {colour}: a depth map's is 16-bit greyscale (type 0)")
    if (ph, pw) != (h, w):
        raise ValueError(f"its PNG is {pw}x{ph}, and its shape says {w}x{h}")
    with Image.open(io.BytesIO(raw), formats=("PNG",)) as image:
        image.load()

        values = np.frombuffer(image.tobytes("raw", "I;16B"), dtype=">u2")
    return values.reshape(h, w).astype(np.uint16)



def _runs(np: Any, mask: Any) -> bytes:
    """One HxW mask as its runs, row by row, of 0s then 1s by turns - the first may be 0 - each a LEB128 varint."""
    flat = np.ascontiguousarray(mask, dtype=bool).ravel()
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], change, [flat.size])))
    if flat[0]:
        counts = np.concatenate(([0], counts))
    return _varints(np, counts)


def _varints(np: Any, counts: Any) -> bytes:
    """Each count as LEB128: 7 bits a byte, low bits first, the top bit set on every byte but a count's last."""
    c = np.asarray(counts, dtype=np.uint64)
    n = 1 + sum((c >= (1 << (7 * k))).astype(np.int64) for k in range(1, _VARINT_MOST))
    which = np.repeat(np.arange(c.size), n)
    place = np.arange(which.size) - np.repeat(np.cumsum(n) - n, n)
    byte = (c[which] >> (7 * place).astype(np.uint64)) & 0x7F
    more = (place < n[which] - 1).astype(np.uint64) << 7
    return (byte | more).astype(np.uint8).tobytes()


def _unruns(np: Any, data: Any, h: int, w: int) -> Any:
    """One mask's runs back to its HxW bools: the runs read and added up first - each at most _VARINT_MOST bytes, the
    last ended, together h x w - and refused where they are not, before the mask is allocated."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError(f"a mask's runs are bytes, not {type(data).__name__}")
    a = np.frombuffer(bytes(data), np.uint8)
    if not a.size:
        raise ValueError("a mask with no runs")
    ends = np.flatnonzero(a < 0x80)
    if not ends.size or ends[-1] != a.size - 1:
        raise ValueError("a mask's last run is cut off")
    starts = np.concatenate(([0], ends[:-1] + 1))
    lengths = ends - starts + 1
    if int(lengths.max()) > _VARINT_MOST:
        raise ValueError(f"a mask's run of {int(lengths.max())} bytes: at most {_VARINT_MOST}")
    place = np.arange(a.size) - np.repeat(starts, lengths)
    counts = np.add.reduceat((a & 0x7F).astype(np.uint64) << (7 * place).astype(np.uint64), starts)
    if int(counts.sum()) != h * w:
        raise ValueError(f"a mask's runs add up to {int(counts.sum())} pixels, and its shape says {h}x{w}")
    values = np.zeros(counts.size, dtype=bool)
    values[1::2] = True
    return np.repeat(values, counts.astype(np.int64)).reshape(h, w)



def is_answer(value: Any) -> bool:
    """Whether `value` is a perception answer's envelope, by its mark alone - act() reads one only of a policy that
    says it is a perception policy (@seq.policy(perception=True)): a dict of another policy's that happens to hold the
    mark is handed over as it is."""
    return isinstance(value, dict) and value.get(MARK) == KIND


def decode(value: Any) -> "PerceptionResult":
    """A perception answer as any way other than act() brought it - another process, a log - read: a
    PerceptionResult, its frame the one the answer names; when it was handed to observe(), its age and whether it was
    late are act()'s alone to know, and None here. Raises PerceptionDecodeError for one that does not read,
    UnsupportedEnvelopeVersionError for a version this sequence-ai does not read, and PolicyError for one that says its
    policy did not answer the robot's frame (one robot of a batch)."""
    return _received(value)


def _received(value: Any, *, observed_at: Optional[Callable[[int], Optional[float]]] = None,
              max_age_s: Optional[float] = None, now: Optional[float] = None,
              request_id: Optional[str] = None) -> "PerceptionResult":
    """An answer act() was handed back, read (decode(), Policy.act): its envelope checked - its version, its frame, its
    items or its error - and each item kept as it came, to be decoded when it is first read. `observed_at(frame)` is
    when the robot handed that frame to observe() (None: not known), `now` when the answer came, by the same clock."""
    if not is_answer(value):
        raise PerceptionDecodeError("the policy's answer is no perception answer: it holds no "
                                    f'{{"{MARK}": "{KIND}"}}, as perception.answer() makes', raw=value,
                                    request_id=request_id)
    version = value.get("v")
    if version != VERSION:
        raise UnsupportedEnvelopeVersionError(
            f"the policy answered a perception answer of version {version!r}, and this sequence-ai reads version "
            f"{VERSION}: pip install -U sequence-ai - the answer as it came is this error's .raw", raw=value,
            request_id=request_id)
    frame = value.get("frame")
    if frame is not None and (isinstance(frame, bool) or not isinstance(frame, int) or frame < 0):
        raise PerceptionDecodeError(f"a perception answer's frame is a number observe() gave, not {frame!r}", raw=value,
                                    request_id=request_id)
    error = value.get("error")
    if error is not None:
        code = error.get("code") if isinstance(error, dict) else None
        message = error.get("message") if isinstance(error, dict) else error
        raise PolicyError(f"the policy did not answer this robot's frame{'' if frame is None else f' {frame}'}: "
                          f"{message}", exception_type=code if isinstance(code, str) else None,
                          details={"code": code, "frame": frame}, request_id=request_id)
    items = value.get("items")
    if not isinstance(items, dict):
        raise PerceptionDecodeError("a perception answer holds its items in a map, and this one holds "
                                    f"{type(items).__name__}", raw=value, request_id=request_id)
    seen = observed_at(frame) if observed_at is not None and frame is not None else None
    late = None
    if seen is not None and now is not None and max_age_s is not None:
        late = (now - seen) > max_age_s
    return PerceptionResult(value, frame=frame, captured_at=value.get("captured_at"), observed_at=seen, late=late,
                            request_id=request_id)


class PerceptionResult(Mapping):
    """
    A perception answer as a robot reads it (act() of a perception policy): its items by their names - a depth map a
    float32 HxW array (metres: NaN no reading, +inf beyond the range; inverse: NaN none), a class map {"ids": HxW,
    "names"}, masks a Masks, boxes {"xyxy", "confidence", "label", "size"}, any other value as the policy gave it - each
    decoded when it is first read, and kept.

    frame        the number observe() gave the frame it answers; None where the policy's worker wrote none
    captured_at  the robot's own stamp of that frame (observe(captured_at=)), as it gave it; None where it gave none
    observed_at  when the robot handed that frame to observe(), by time.monotonic(); None where it is not known
    age_s        how old that frame is now, in seconds - read it when it is used, as it grows; None where not known
    late         whether it was older than act(max_age_s=) as act() handed it over; None where no max_age_s was given
    raw          the answer as it came
    request_id   the act's id: `sequence policy logs <name> --rid` finds its worker's lines
    """

    __slots__ = ("raw", "frame", "captured_at", "observed_at", "late", "request_id", "_items", "_read", "_lock")

    def __init__(self, raw: dict, *, frame: Optional[int], captured_at: Any, observed_at: Optional[float],
                 late: Optional[bool], request_id: Optional[str] = None) -> None:
        self.raw, self.frame, self.captured_at = raw, frame, captured_at
        self.observed_at, self.late, self.request_id = observed_at, late, request_id
        self._items: dict = raw["items"]
        self._read: Dict[str, Any] = {}
        self._lock = threading.Lock()

    @property
    def age_s(self) -> Optional[float]:
        """How old the frame it answers is, now: time.monotonic() less when observe() was handed it."""
        return None if self.observed_at is None else time.monotonic() - self.observed_at

    def __getitem__(self, name: str) -> Any:
        """The item `name`, decoded the first time it is read - PerceptionDecodeError, with `.raw`, where it does not
        read - and kept."""
        with self._lock:
            if name in self._read:
                return self._read[name]
        item = self._items[name]
        value = _read_item(item, name, self.raw, self.request_id) if _is_item(item) else item
        with self._lock:
            return self._read.setdefault(name, value)

    def region(self, name: str) -> Optional[Tuple[int, int, int, int]]:
        """The pixels of the robot's picture item `name` covers, (x0, y0, x1, y1) - its map's pixel (row i, column j)
        the picture's around x0 + (j + 0.5) x (x1 - x0) / width, y0 + (i + 0.5) x (y1 - y0) / height - where its policy
        sent a part of it or sent it smaller (perception.depth(size=, region=)); None for one at the picture's own
        size."""
        item = self._items[name]
        region = item.get("region") if isinstance(item, dict) else None
        if (not isinstance(region, list) or len(region) != 4
                or not all(isinstance(v, int) and not isinstance(v, bool) for v in region)):
            return None
        return region[0], region[1], region[2], region[3]

    def __contains__(self, name: object) -> bool:

        return name in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        kinds = ", ".join(f"{name}: {item.get(MARK) if _is_item(item) else type(item).__name__}"
                          for name, item in self._items.items())
        return f"PerceptionResult(frame={self.frame}, {{{kinds}}}, late={self.late})"


class Masks:
    """
    Instance masks as a robot reads them: each mask decoded when it is asked for, so a robot that reads one of fifty
    1080p masks decodes one, not all fifty's 104 MB.

    len(masks)        how many
    masks.shape       (h, w) of each
    masks.label       each one's label - names, or an int32 array of class indices, as the policy gave them; of
                      that kind with no masks, [] or length 0; None where the policy gave none
    masks.confidence, masks.instance_id, masks.box_index    float32 and int32 arrays, n of each; None where none
    masks.mask(i)     mask i, an HxW bool array
    masks.dense()     all of them, (n, h, w) bool - n x h x w bytes at once
    """

    __slots__ = ("shape", "label", "confidence", "instance_id", "box_index", "_counts", "_raw", "_rid")

    def __init__(self, item: dict, raw: Any, request_id: Optional[str]) -> None:
        self._raw, self._rid = raw, request_id
        self.shape = _shape(item, raw, request_id)
        counts = item.get("counts")
        if not isinstance(counts, list):
            raise PerceptionDecodeError("a masks item holds its runs a mask in a list", raw=raw, request_id=request_id)
        if len(counts) > MOST_MASKS:
            raise PerceptionDecodeError(f"a masks item of {len(counts)} masks: a robot reads at most {MOST_MASKS}",
                                        raw=raw, request_id=request_id)
        self._counts = counts
        np = _numpy()
        self.label = _read_label(np, item.get("label"))
        self.confidence = _read_column(np, item.get("confidence"), np.float32)
        self.instance_id = _read_column(np, item.get("instance_id"), np.int32)
        self.box_index = _read_column(np, item.get("box_index"), np.int32)

    def __len__(self) -> int:
        return len(self._counts)

    def mask(self, i: int) -> Any:
        """Mask i, an HxW bool array, decoded now."""
        h, w = self.shape
        try:
            return _unruns(_numpy(), self._counts[i], h, w)
        except ValueError as exc:
            raise PerceptionDecodeError(f"mask {i} does not read: {exc}", raw=self._raw,
                                        request_id=self._rid) from None

    def dense(self) -> Any:
        """Every mask, (n, h, w) bool, decoded now - refused past MOST_BYTES."""
        np = _numpy()
        h, w = self.shape
        if len(self) * h * w > MOST_BYTES:
            raise PerceptionDecodeError(f"{len(self)} masks of {w}x{h} are {len(self) * h * w} bytes at once: a robot "
                                        f"allocates at most {MOST_BYTES} - read them one at a time with mask(i)",
                                        raw=self._raw, request_id=self._rid)
        if not len(self):
            return np.zeros((0, h, w), dtype=bool)
        return np.stack([self.mask(i) for i in range(len(self))])

    def __repr__(self) -> str:
        return f"Masks({len(self)} of {self.shape[1]}x{self.shape[0]})"


def _is_item(value: Any) -> bool:
    """An item of a kind this sequence-ai reads: any other value - a VLM's words, a later version's kind of item - is
    handed over as it came."""
    return isinstance(value, dict) and value.get(MARK) in ITEM_KINDS


def _read_item(item: dict, name: str, raw: Any, request_id: Optional[str]) -> Any:
    """One item read back (PerceptionResult.__getitem__): its version and codec checked, then decoded; anything that
    does not read is PerceptionDecodeError, in words that name the item."""
    kind = item.get(MARK)
    if kind == DEPTH and item.get("v") == 1:

        raise UnsupportedEnvelopeVersionError(
            f"item {name!r} is a depth map of version 1, a robot's own depth stream's layout (sequence_ai.Depth): a "
            f"policy answers a depth map with perception.depth(), which writes version {ITEM_VERSIONS[DEPTH]} - the "
            "answer as it came is this error's .raw", raw=raw, request_id=request_id)
    if item.get("v") != ITEM_VERSIONS[kind]:
        raise UnsupportedEnvelopeVersionError(
            f"item {name!r} is a {kind} item of version {item.get('v')!r}, and this sequence-ai reads version "
            f"{ITEM_VERSIONS[kind]}: pip install -U sequence-ai", raw=raw, request_id=request_id)
    np = _numpy()
    try:
        if kind == DEPTH:
            return _read_depth(np, item)
        if kind == LABELS:
            return _read_labels(np, item)
        if kind == MASKS:
            return Masks(item, raw, request_id)
        return _read_boxes(np, item)
    except PerceptionDecodeError:
        raise
    except (ValueError, TypeError, KeyError, OSError, struct.error) as exc:
        raise PerceptionDecodeError(f"item {name!r} ({kind}) does not read: {exc}", raw=raw,
                                    request_id=request_id) from None


def read_depth(item: Any) -> Any:
    """A depth item (depth(), version 2) back to float32 HxW, as act() reads one - wherever it came from: a perception
    answer, or a frame a robot observed it in, which the worker's decoder of a robot's frames hands here by its mark and
    its "v" (base/codec/marked.py decode_one). PerceptionDecodeError for one that does not read, or that is no depth
    item of version 2."""
    if not isinstance(item, dict) or item.get(MARK) != DEPTH:
        raise PerceptionDecodeError(f"no depth item: {sorted(item) if isinstance(item, dict) else type(item).__name__}",
                                    raw=item)
    return _read_item(item, DEPTH, item, None)


def _shape(item: dict, raw: Any = None, request_id: Optional[str] = None) -> Tuple[int, int]:
    """An item's [h, w], each at least 1, together at most MOST_PIXELS."""
    shape = item.get("shape")
    if (not isinstance(shape, (list, tuple)) or len(shape) != 2
            or not all(isinstance(s, int) and not isinstance(s, bool) and s >= 1 for s in shape)):
        raise PerceptionDecodeError(f"an item's shape is [h, w], not {shape!r}", raw=raw, request_id=request_id)
    h, w = int(shape[0]), int(shape[1])
    if h * w > MOST_PIXELS:
        raise PerceptionDecodeError(f"an item of {w}x{h}: a robot reads at most {MOST_PIXELS} pixels", raw=raw,
                                    request_id=request_id)
    return h, w


def _read_depth(np: Any, item: dict) -> Any:
    """A depth item back to float32 HxW: metric - NaN no reading, +inf beyond the range, q x scale metres - or relative
    inverse depth from lo to hi, NaN none, 65535 its nearest point and never infinitely far."""
    h, w = _shape(item)
    codec, unit = item.get("codec"), item.get("unit")
    if codec == "zstd-delta":
        q = _undelta(np, item.get("data"), h, w, 2)
    elif codec == "png":
        q = _unpng16(np, item.get("data"), h, w)
    else:
        raise ValueError(f"its codec {codec!r} is none this sequence-ai reads ({', '.join(CODECS)}): pip install -U "
                         "sequence-ai")
    if unit == "m":
        scale = item.get("scale", DEFAULT_SCALE)
        if not isinstance(scale, (int, float)) or isinstance(scale, bool) or not (0 < scale < math.inf):
            raise ValueError(f"its scale is metres a step, more than 0 - not {scale!r}")
        out = q.astype(np.float64) * float(scale)
        out[q == _NONE] = np.nan
        out[q == _BEYOND] = np.inf
        return out.astype(np.float32)
    if unit == "inverse":
        lo, hi = item.get("lo"), item.get("hi")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (lo, hi)) \
                or hi < lo:
            raise ValueError(f"its lo and hi are two finite numbers, lo at most hi - not {lo!r} and {hi!r}")
        out = lo + (q.astype(np.float64) - 1) * ((hi - lo) / (_TOP - 1))
        out[q == _NONE] = np.nan
        return out.astype(np.float32)
    raise ValueError(f"its unit {unit!r} is none this sequence-ai reads ({', '.join(UNITS)})")


def _read_labels(np: Any, item: dict) -> dict:
    """A class map back to {"ids": HxW uint8 or uint16, "names": its names or None}."""
    h, w = _shape(item)
    if item.get("codec") != "zstd-delta":
        raise ValueError(f"its codec {item.get('codec')!r} is none this sequence-ai reads (zstd-delta): pip install -U "
                         "sequence-ai")
    size = {"|u1": 1, "<u2": 2}.get(item.get("dtype"))
    if size is None:
        raise ValueError(f"its dtype is |u1 or <u2, not {item.get('dtype')!r}")
    names = item.get("names")
    return {"ids": _undelta(np, item.get("data"), h, w, size),
            "names": [str(n) for n in names] if isinstance(names, list) else None}


def _read_boxes(np: Any, item: dict) -> dict:
    """A boxes item back to {"xyxy": float32 (n, 4), "confidence", "label", "size"} - each None where the policy gave
    none."""
    xyxy = np.asarray(item.get("xyxy"), dtype=np.float32)
    if xyxy.size == 0:
        xyxy = xyxy.reshape(0, 4)
    if xyxy.ndim != 2 or xyxy.shape[1] != 4:
        raise ValueError(f"its xyxy is (n, 4), not {tuple(xyxy.shape)}")
    if xyxy.shape[0] > MOST_BOXES:
        raise ValueError(f"{xyxy.shape[0]} boxes: a robot reads at most {MOST_BOXES}")
    size = item.get("size")
    return {"xyxy": xyxy, "confidence": _read_column(np, item.get("confidence"), np.float32),
            "label": _read_label(np, item.get("label")), "size": tuple(size) if isinstance(size, list) else None}


def _read_column(np: Any, value: Any, dtype: Any) -> Any:
    """A field of one value a mask or box, as an array of `dtype`; None where there is none."""
    return None if value is None else np.asarray(value, dtype=dtype).reshape(-1)


def _read_label(np: Any, value: Any) -> Any:
    """Labels as the policy gave them: names, as a list; class indices, as an int32 array - each of its kind with no
    masks or boxes, [] or of length 0, as it is sent; None where the policy gave none."""
    if value is None:
        return None

    if isinstance(value, list) and (not value or any(isinstance(v, str) for v in value)):
        return [str(v) for v in value]
    return np.asarray(value, dtype=np.int32).reshape(-1)
