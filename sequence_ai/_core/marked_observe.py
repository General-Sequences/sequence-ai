"""
The observation format on the robot: observe() data that holds markers
(sequence_ai.Video, Depth, Tactile) has each marked item replaced by the map its encoder writes
(sequence_ai.base.codec.marked) before it is packed, so the worker can turn it back; data with no marker is packed as it
always was.

In one sentence: observe(x) → each marker in x, by its path (keys and indices from the top), goes to its encoder - one
an item of each worker-side episode, its stream's frames numbered, a keyframe every second - and the map it writes
takes the marker's place → the frame is packed and numbered as any other → what breaks a stream at the worker forces a
keyframe: a reconnect, a worker missing frames (frames_missing), frames it refused to keep (left out); frames encoded
before the refusal, which the worker could no longer decode, go as left out with it. Its cameras not wrapped in a Video
go as connect(pictures=) says (PICTURES): by default every pixel as it is, losslessly (a compressed item: _lossless);
as a video keyframe of its own where the robot chose that. Every camera of the connection is counted on its line
(video_line): with connect(pictures="auto") its Video and image-like Tactile items, and its pictures, go as hard as the
line asks for, every one alike and never coarser than sequence-ai 0.72 sent them; otherwise none is ever compressed
harder, and a line that cannot carry them is said, with what would keep up.

WHY one encoder set per worker-side episode: an episode the platform starts anew (a copy that stopped, another worker)
is a fresh decoder at the worker, whose first frame must be a keyframe - a new episode id, new encoders, so it is.
WHY imported only for a marker: sequence_ai.base and the encoders need Python 3.10; a robot that marks
nothing needs neither, and this core stays 3.9 and httpx-only. A picture sent as it is needs neither either: its
compressing is this core's own (compress.py).
WHY pictures as they are by default: the robot's own pictures are what its policy is handed, whatever its line - a
lossy picture is the robot's choice alone, and so is having the SDK choose (auto).



"""
from __future__ import annotations

import collections
import contextlib
import logging
import sys
import threading
import weakref
from typing import Any, Callable, Iterator, Optional

from ..errors import InvalidRequest, MissingPackage
from ..markers import _Marked
from . import blocks as _blocks
from . import compress as _compress
from . import msgpack_io as _msgpack
from . import observe_stream as _observe
from .video_line import BACKLOG_S, PlainLine, VideoLine, _carries, _kb, _which
from .warn import warn

_log = logging.getLogger("sequence_ai")

_EPISODES_KEPT = 8
_NEEDS = ("the observation format's markers (sequence_ai.Video, Depth, Tactile) need Python 3.10 or later and their "
          "encoders")
_INSTALL = ("pip install -U sequence-ai, on Python 3.10 or later (3.11 or later on Windows on ARM, up to 3.13 on a Linux "
            "with a glibc older than 2.28)")










PICTURES = ("exact", "auto", "keyframes")
DEFAULT_PICTURES = "exact"
PICTURE_MIN_SIDE = 32







AUTO_QPS = (17, 23, 28)





AUTO_LEVELS = ((0, 1.0, 1.0), (1, 0.094, 1.0), (2, 0.060, 1.0), (3, 0.042, 1.0))
AUTO_LARGE_LEVELS = ((0, 1.0, 1.0), (1, 0.078, 1.0), (2, 0.043, 1.0), (3, 0.027, 1.0))


DIFFED_SIZE = 0.55
_SMALL_PIXELS = 100_000


class _Picture(_Marked):
    """An unmarked camera picture (HxWx3 uint8, each side PICTURE_MIN_SIDE or more), as connect(pictures="keyframes")
    sends it: a video keyframe of its own at its own QP (codec.marked's picture encoder), never a frame another is
    decoded from. The other ways one goes are its subclasses (_Auto, _Exact): a picture all the same, counted on its
    line (_fitted)."""

    kind = "video"
    __slots__ = ()


class _Auto(_Picture):
    """An unmarked camera picture as connect(pictures="auto") sends it: as it is (_lossless) at its line's level 0, else
    a keyframe of its own at that level's QP (AUTO_QPS)."""

    __slots__ = ()


class _Exact(_Picture):
    """An unmarked camera picture as connect(pictures="exact"), the default, sends it: every pixel as it is (_lossless),
    no H.264 at all - so neither sequence_ai.base nor PyAV, and Python 3.9 sends it too."""

    __slots__ = ()



_MARKS = {"exact": _Exact, "auto": _Auto, "keyframes": _Picture}


def is_picture(value: Any) -> bool:
    """Whether `value` is an unmarked camera picture: a numpy array HxWx3 of uint8, each side PICTURE_MIN_SIDE or more."""
    shape = getattr(value, "shape", None)
    return (type(value).__name__ == "ndarray" and str(getattr(value, "dtype", "")) == "uint8" and shape is not None
            and len(shape) == 3 and shape[2] == 3 and min(shape[0], shape[1]) >= PICTURE_MIN_SIDE)


def _holds_picture(value: Any) -> bool:
    if is_picture(value):
        return True
    if isinstance(value, dict):
        return any(_holds_picture(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_holds_picture(v) for v in value)
    return False


def as_arrays(value: Any) -> Any:
    """`value` with each PIL image in it - in dicts, lists, tuples and markers, as resize_image() hands one - as the
    array its pixels are, before anything looks for its pictures: it goes as connect(pictures=) says, and is counted on
    its line, as its array would be. InvalidRequest for one Pillow cannot read."""

    image = getattr(sys.modules.get("PIL.Image"), "Image", None)
    if not isinstance(image, type):
        return value
    try:

        return _arrays(value, (image, dict, list, tuple, _Marked))
    except _msgpack.MsgpackError as unread:
        raise InvalidRequest(f"observe(): this observation cannot be sent - {unread}") from None


def _arrays(value: Any, holds: tuple) -> Any:
    """as_arrays' of one value; `holds`: PIL's Image, then the types that may hold one."""
    if isinstance(value, holds[0]):
        return _msgpack.pil_as_array(value)
    if isinstance(value, _Marked):
        array = _arrays(value.value, holds)
        return value if array is value.value else type(value)(array)
    if isinstance(value, dict):
        made = {k: _arrays(v, holds) for k, v in value.items() if isinstance(v, holds)}
        return {**value, **made} if any(v is not value[k] for k, v in made.items()) else value
    if isinstance(value, (list, tuple)):
        nested = {i: _arrays(v, holds) for i, v in enumerate(value) if isinstance(v, holds)}
        if any(v is not value[i] for i, v in nested.items()):
            return [nested.get(i, v) for i, v in enumerate(value)]
    return value


def _pictures_marked(value: Any, mark: type) -> Any:
    """`value` with each unmarked picture in it - in dicts, lists and tuples - marked `mark` (_MARKS)."""
    if is_picture(value):
        return mark(value)
    if isinstance(value, dict):
        return {k: _pictures_marked(v, mark) for k, v in value.items()} if _holds_picture(value) else value
    if isinstance(value, (list, tuple)):
        return [_pictures_marked(v, mark) for v in value] if _holds_picture(value) else value
    return value


def _marked_pictures(conn: Any, inputs: Any) -> Any:
    """`inputs` as connect(pictures=) sends them: each unmarked picture marked to go as it says (_MARKS) - as it is,
    where it says H.264 and this machine has no encoder for it, said once a connection. A picture as it is needs none
    (_Exact)."""
    if not _holds_picture(inputs):
        return inputs
    how = getattr(conn, "pictures", DEFAULT_PICTURES)
    if how != "exact" and not _can_encode():
        if not conn.__dict__.get("_pictures_said"):
            conn.__dict__["_pictures_said"] = True
            warn(f'observe(): pictures go as they are, every pixel of them: connect(pictures="{how}") sends them as '
                 f"video keyframes, which needs Python 3.10 or later and the encoders: {_INSTALL}")
        how = "exact"
    return _pictures_marked(inputs, _MARKS.get(how, _Exact))


def say_pictures(pictures: str) -> str:
    """What connect() writes in the log (logger "sequence_ai", INFO) of how this robot's unmarked camera pictures go,
    and returns: connect(pictures=) in words, with the codec this machine sends them with.
    WHY at connect: a policy trained or judged on lossy pictures is handed other bytes where they go as they are, so how
    its pictures go is said before the first goes."""
    if pictures == "auto":
        said = ('camera pictures go as connect(pictures="auto") chooses: as they are where the connection carries '
                f"that, else as H.264 keyframes at QP {', '.join(map(str, AUTO_QPS))} - {AUTO_QPS[-1]} the most")
    elif pictures == "keyframes":
        said = ('camera pictures go as connect(pictures="keyframes") says: H.264 keyframes, lossy, at QP 17 to 28 by '
                "their size, whatever the connection")
    else:
        said = ('camera pictures go as they are, every pixel (connect(pictures="exact"), the default): lossless, '
                f"{_codec_name()} level 1, or the differences between their pixels where the server reads those and "
                "that saves time")
    _log.info("%s", said)
    return said


_PACK: list = []


def _codec_name() -> str:
    """The codec a picture as it is goes with on this machine: "zstd", else "zlib" (compress._codec)."""
    if not _PACK:
        _PACK.append(_compress._codec())
    return _PACK[0][0]


def _lossless(picture: Any) -> dict:
    """A camera picture as it is, every pixel: its bytes compressed by this machine's zstd level 1 (zlib level 1 where
    it has none: compress._codec), as the compressed item every worker turns back as a post comes, before anything reads
    it (sequence_ai.base codec.compressed.expand) - an array of the robot's own bytes, of its dtype and shape.
    WHY always compressed: a real camera's picture comes to 0.33-0.94 of its bytes (the median of 56 of a SO-101's two
    cameras: 132,019 of 150,528 at 224x224, 661,797 of 921,600 at 640x480) in 0.2-1.3 ms of a Mac mini's core, which no
    line a robot's pictures cross to a GPU carries faster. A worker that turns a picture's differences back is sent
    those where they save more time than they cost (_as_it_is)."""
    import numpy as np

    _codec_name()
    name, pack, _ = _PACK[0]
    a = np.ascontiguousarray(picture)
    return _compress.item(name, a, pack(a.tobytes()))


def _as_it_is(conn: Any, made_for_a_worker: bool) -> "Callable[[tuple, Any], dict]":
    """How an observation's pictures that go as they are go, by their paths: as every worker reads them (_lossless), or,
    `made_for_a_worker` that said as the robot's stream to it opened that it turns their differences back, as those
    where they pay (compress.Squeeze.picture). One kept for the next act goes to a worker nobody knows yet."""
    if not (made_for_a_worker and getattr(getattr(conn, "_worker", None), "takes_diffs", False)):
        return lambda path, picture: _lossless(picture)
    return _compress.of(conn).picture


_ENCODES: list = []


def _can_encode() -> bool:
    """Whether a picture can go as video here: sequence_ai.base's encoders and PyAV installed - looked up once, PyAV not
    imported (its first import takes seconds)."""
    if not _ENCODES:
        import importlib.util

        try:
            _codec()
            here = importlib.util.find_spec("av") is not None
        except (MissingPackage, ImportError, ValueError):
            here = False
        _ENCODES.append(here)
    return _ENCODES[0]


_WARM: list = []
_WARM_LOCK = threading.Lock()




SAY_LOADING_AFTER_S = 1.0


def loading_words() -> str:
    """What a robot that waits for the encoders says (Policy._wait_loaded): what it waits for, and on a Mac why the
    first run after an install waits - macOS checks each library PyAV brings (17 of FFmpeg's and 50 of its own, PyAV
    19.0.2) as a process first loads it, one after another, and remembers it. No seconds, as no wait a robot says does.
    


    """
    if sys.platform == "darwin":
        return ("loading the video encoder (PyAV): the first run after installing it waits while macOS checks its "
                "libraries, once - later runs start at once")
    return "loading the video encoder (PyAV) for this robot's camera pictures"


def may_send_video(value: Any) -> bool:
    """Whether a robot whose observations are like `value` - a policy's example, as its server reads it - may send some
    of them as video: an array of three dimensions or more, a camera's picture of any size or several at once, which
    connect() sends as a keyframe as it is (is_picture) or marked (sequence_ai.Video, an image-like Tactile). An
    example holds no marker: it is sent as msgpack, which takes none. Read wide - any dtype, numpy's or another
    library's array - so a robot whose example has its picture as floats, or as a tensor, still loads its encoder
    before its first act, as warm() is for; one that turns out to send none only loads what it did before.
    

"""
    shape = getattr(value, "shape", None)
    if shape is not None and hasattr(value, "dtype"):
        return len(shape) >= 3
    if isinstance(value, dict):
        return any(may_send_video(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(may_send_video(v) for v in value)
    return False


def warm() -> threading.Event:
    """The encoders a first picture loads - sequence_ai.base's codec, PyAV and the H.264 encoder it opens - loaded now, on a
    thread of their own, once a process: the event set when they are, or are found missing here (which that first
    picture then says, as it would have). wait_until_ready() waits for it, so the robot's first act does not.
    WHY: PyAV's first import after its install loads its own libraries for the first time, and a first observe() of a
    picture paid that inside the robot's first act - 20.8 s in a fresh venv on a Mac mini, 20.1 s installed with
    --compile-bytecode (so not the bytecode), 0.25 s in every process after.

"""
    with _WARM_LOCK:
        if _WARM:
            return _WARM[0]
        done = threading.Event()
        _WARM.append(done)

    def load() -> None:
        try:
            if _can_encode():
                import numpy as np

                _codec().encoder("video").encode(np.zeros((PICTURE_MIN_SIDE, PICTURE_MIN_SIDE, 3), np.uint8))
        except Exception:
            return
        finally:
            done.set()

    threading.Thread(target=load, daemon=True, name="seq-encoders").start()
    return done


def holds(value: Any) -> bool:
    """Whether `value` holds a marker, in dicts, lists and tuples at any depth."""
    if isinstance(value, _Marked):
        return True
    if isinstance(value, dict):
        return any(holds(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(holds(v) for v in value)
    return False


def _codec():
    try:
        from sequence_ai.base.codec import marked
    except ImportError:
        raise MissingPackage(_NEEDS, hint=_INSTALL) from None
    return marked


@contextlib.contextmanager
def _encoding(path: tuple, kind: str) -> Iterator[None]:
    """What an item's encoder refuses, or imports as it first encodes and this machine lacks - PyAV for a Video, zstandard
    for a Depth, the extra's -, said to the robot's observe() with the item's path and what installs it, not as a bare
    ModuleNotFoundError from sequence_ai.base."""
    where = "/".join(str(p) for p in path) or "the observation"
    try:
        yield
    except _codec().MarkedError as exc:
        raise InvalidRequest(f"observe(): {where}: {exc}") from None
    except ImportError as exc:
        raise MissingPackage(f"observe(): {where}: a {kind} item is encoded with {exc.name or exc}, which this machine "
                             "lacks", hint=_INSTALL) from None


class Marked:
    """One connection's encoders, by worker-side episode and item path, and which numbers of each episode hold video.
    `line`: its cameras' line (video_line), from the connection's first observation with a camera picture - which sets
    how hard they are compressed where the robot chose connect(pictures="auto") (`auto`), and says what does not keep up
    otherwise."""

    def __init__(self, pictures: str = DEFAULT_PICTURES) -> None:
        self.line: Optional[VideoLine] = None
        self.plain = PlainLine()

        self.auto = pictures == "auto"
        self.crf: dict = {}
        self.crf_full: dict = {}


        self.qp: Optional[int] = None
        self.cameras = 0

        self.names: tuple = ()
        self._lock = threading.Lock()
        self._encoders: "collections.OrderedDict[str, dict]" = collections.OrderedDict()
        self._epoch: dict = {}
        self._video: dict = {}
        self._follow: dict = {}

    def encode(self, episode: str, value: Any,
               as_it_is: "Optional[Callable[[tuple, Any], dict]]" = None) -> "tuple[Any, int, int, dict, int]":
        """`value` with each marker replaced by its encoder's map - a picture that goes as it is by `as_it_is`
        (_as_it_is; None: _lossless); the bytes of the video items among them, 0 for none;
        the episode's epoch it was encoded at, which current() checks; by its path, each marker whose map is decoded
        from the frames before it, a copy of its picture in it (Shown); and the bytes of its unmarked pictures - each as
        it is (_lossless), or a keyframe of its own at its own QP (codec.marked's picture encoder), never a frame
        another is decoded from - which the line counts as it counts video.
        How hard: as connect(pictures=) says - with "auto" (`auto`), at its line's level: a picture as it is at level 0,
        else at that level's QP (AUTO_QPS); a Video or a Tactile image at that level, its floor at most
        (codec.marked.floor_levels). Otherwise every one at its own quality, whatever its line.
        WHY its pictures counted on the line too: a camera not wrapped in a Video, as most robots' are, went at crf 23
        on any line - three of them took about 1.9 s an act at 100 KB/s.


        WHY the line moves auto's alone: compressing harder as the line asks changes what the policy is handed, which
        the robot chooses.
        WHY an encoder of their own, not a Video's with its keyframes forced: x264's crf carried its rate control from
        one picture to the next, so a picture went at QP 20 first and 28-29 after, as the pictures before it had been -
        the same picture reached its policy as two.
 """
        with self._lock:
            encoders = self._encoders.get(episode)
            began = encoders is None
            if encoders is None:
                encoders = self._encoders[episode] = {}
                while len(self._encoders) > _EPISODES_KEPT:
                    gone, _ = self._encoders.popitem(last=False)
                    for kept in (self._epoch, self._video, self._follow):
                        kept.pop(gone, None)
            else:
                self._encoders.move_to_end(episode)
            epoch = self._epoch.get(episode, 0)
        if began and self.auto and self.line is not None:
            self.line.episode_begins()
        video, pictures, crf, stills, qp, full = [], {}, {}, [], {}, {}



        level = self.line.level if self.auto and self.line is not None else 0
        cameras, exact = [0], [0]

        def one(path: tuple, m: _Marked) -> Any:
            still = isinstance(m, _Picture)
            cameras[0] += still or m.kind == "video"
            if isinstance(m, _Exact) or (isinstance(m, _Auto) and not level):


                wire = as_it_is(path, m.value) if as_it_is is not None else _lossless(m.value)
                stills.append(len(wire["data"]))
                exact[0] += 1
                return wire
            marked = _codec()
            with _encoding(path, m.kind):
                with self._lock:
                    enc = encoders.get(path)

                    if enc is None or enc.kind != m.kind or enc.picture != still:
                        enc = encoders[path] = marked.encoder(m.kind, picture=still)
                if isinstance(m, _Auto):
                    enc.at(AUTO_QPS[min(level, len(AUTO_QPS)) - 1])
                elif self.auto and _streamed(m):

                    enc.level(min(level, marked.floor_levels(m.kind, m.value)[-1][0]))
                wire = enc.encode(m.value)
            if wire.get("codec") == "h264":
                if still:
                    stills.append(len(wire["data"]))
                    qp["now"] = max(enc.qp, qp.get("now", 0))
                else:
                    crf[m.kind] = max(enc.crf, crf.get(m.kind, 0))

                    full[m.kind] = max(marked.stream_crf(m.kind, wire["h"], wire["w"]), full.get(m.kind, 0))
                    video.append(len(wire["data"]))
                    if not wire.get("kf"):
                        pictures[path] = type(m)(_copy(m.value))
            return wire

        encoded = _replaced(value, (), one)
        self.crf.update(crf)
        self.crf_full.update(full)
        if qp or exact[0]:
            self.qp = qp.get("now")
        if cameras[0]:
            self.cameras = cameras[0]
        return encoded, sum(video), epoch, pictures, sum(stills)

    def current(self, episode: str, epoch: int) -> bool:
        """Whether no keyframe was forced for `episode` since `epoch`: a frame encoded before one goes again."""
        with self._lock:
            return self._epoch.get(episode, 0) == epoch

    def note(self, episode: str, number: int, video: int, follows: bool = False) -> None:
        if video:
            with self._lock:
                self._video.setdefault(episode, set()).add(number)
                if follows:
                    self._follow.setdefault(episode, set()).add(number)

    def has_video(self, episode: str) -> bool:
        """Whether `episode` has a frame that holds video: one its worker decodes from the frames before it."""
        with self._lock:
            return bool(self._video.get(episode))

    def moved(self, old: Optional[str], new: str, alone: int) -> None:
        """The frames of episode `old` are `new`'s, number `alone` encoded by itself."""
        with self._lock:
            for of in (self._video, self._follow):
                if old in of:
                    of[new] = of.pop(old)
            self._follow.get(new, set()).discard(alone)

    def begins(self, episode: str, number: int) -> bool:
        """Whether frame `number` of `episode` holds video, and none decoded from the frames before it."""
        with self._lock:
            return number in self._video.get(episode, ()) and number not in self._follow.get(episode, ())

    def force(self, episode: Optional[str] = None) -> None:
        """The next video frame of `episode` - of every episode, None - a keyframe."""
        with self._lock:
            for e in ([episode] if episode is not None else list(self._encoders)):
                for enc in (self._encoders.get(e) or {}).values():
                    enc.force_keyframe()
                self._epoch[e] = self._epoch.get(e, 0) + 1

    def left_out(self, episode: str, numbers: "set[int]") -> "set[int]":
        """The worker refused frames `numbers` of `episode`: its keyframes forced, and the numbers after them that hold
        video - encoded before the refusal, so following frames the worker never had - to go as left out as well."""
        self.force(episode)
        with self._lock:
            later = {n for n in self._video.get(episode, ()) if n > max(numbers)} if numbers else set()
        return later


def packed(conn: Any, inputs: Any, episode_id: str, squeeze: Any = None) -> "tuple[bytes, Optional[_Pending]]":
    """observe()'s packing: data with markers encoded for the episode's worker-side id and packed (and a _Pending to
    settle once it is numbered), anything else packed as it always was - its large arrays and bytes compressed where
    that pays, and its blocks cut (`squeeze`: blocks.Cut, compress.Squeeze); its unmarked pictures as connect(pictures=)
    says (_marked_pictures). ValueError (msgpack's) as _observe.packed."""
    inputs = _marked_pictures(conn, inputs)
    if not holds(inputs):
        return _observe.packed(inputs if squeeze is None else squeeze.apply(inputs)), None
    marks = of(conn)
    with conn._lock:
        episode = _worker_side(conn, episode_id)
    as_it_is = _as_it_is(conn, squeeze is not None)
    encoded, video, epoch, pictures, stills = marks.encode(episode, inputs, as_it_is)
    return (_observe.packed(encoded if squeeze is None else squeeze.apply(encoded)),
            _Pending(marks, inputs, episode, video, epoch, pictures, squeeze, stills, as_it_is))


def _copy(picture: Any) -> Any:
    """A picture of the robot's as an array of its own (np.array copies), kept for the frames decoded from it: what its
    robot writes into its buffers next changes nothing of it."""
    import numpy as np

    return np.array(_msgpack.pil_as_array(picture))


class Shown:
    """The robot's latest observation of an episode as observe() took it, for the episode to begin with should it go on
    anew (again): as it was packed, the blocks its references name, and a copy of each picture whose frame is decoded
    from those before it, which the new episode's worker has none of.
    WHY not what the robot handed over: a robot that fills one buffer again for each frame had begun on its next - a
    picture half written, joints it never observed - and that went. WHY no copy of the rest: what is packed is one
    already.
 """

    __slots__ = ("_packed", "_contents", "_pictures")

    def __init__(self, packed_frame: bytes, contents: dict, pictures: dict) -> None:
        self._packed, self._contents, self._pictures = packed_frame, contents, pictures

    def again(self) -> bytes:
        """It packed for a new episode, whole: no block its worker would have to hold, and each such picture encoded
        alone (_alone), which the episode's own frames, from encoders new to it, do not follow."""
        frame = _blocks.whole(self._packed, self._contents) if self._contents else self._packed
        return _observe.packed(self._with(frame, _alone)) if self._pictures else frame

    @property
    def size(self) -> int:
        """Its bytes as it was packed."""
        return len(self._packed)

    def inputs(self) -> Any:
        """One kept back (kept_back) as observe() takes it, to be sent now: each of its pictures marked as it was."""
        return self._with(self._packed, lambda m: m)

    def _with(self, frame: bytes, of: "Callable[[_Marked], Any]") -> Any:
        """`frame` unpacked, `of` each picture in its place."""
        value = _msgpack.unpack(frame)
        for path, m in self._pictures.items():
            if not path:
                return of(m)
            at = value
            for key in path[:-1]:
                at = at[key]
            at[path[-1]] = of(m)
        return value


def _alone(m: _Marked) -> Any:
    """A picture of an observation that goes again for a new episode (Shown.again), encoded alone: as it is where its
    connection sends pictures so (connect(pictures="exact"), and "auto", which begins there anew), else a keyframe of an
    encoder of its own - no sequence_ai.base for one as it is."""
    if isinstance(m, (_Exact, _Auto)):
        return _lossless(m.value)
    return _codec().encoder(m.kind, picture=isinstance(m, _Picture)).encode(m.value)


class _Pending:
    """A marked observation encoded outside the connection's lock, settled under it once numbered (settle)."""

    def __init__(self, marks: Marked, inputs: Any, episode: str, video: int, epoch: int, pictures: dict,
                 squeeze: Any = None, stills: int = 0, as_it_is: Any = None) -> None:
        self._marks, self._inputs, self._episode, self._epoch = marks, inputs, episode, epoch
        self._as_it_is = as_it_is
        self.video, self.pictures, self._squeeze, self.stills = video, pictures, squeeze, stills

        self.line = marks.line if video or stills else None

    def settle(self, conn: Any, episode_id: str, number: int, packed_frame: bytes) -> bytes:
        """Under the connection's lock: the frame as it goes - encoded again, a keyframe of each of its cameras, when its
        episode moved on to another id or had a keyframe forced while it was encoded (rare) - its number noted."""
        episode = _worker_side(conn, episode_id)
        if episode != self._episode or not self._marks.current(episode, self._epoch):
            self._marks.force(episode)
            encoded, self.video, _, self.pictures, self.stills = self._marks.encode(episode, self._inputs,
                                                                                    self._as_it_is)
            packed_frame = _observe.packed(encoded if self._squeeze is None else self._squeeze.apply(encoded))
        self._marks.note(episode, number, self.video, bool(self.pictures))
        return packed_frame


def _streamed(m: _Marked) -> bool:
    """Whether a marker's frames are video decoded from those before them: a Video, or a Tactile that is an image."""
    return (m.kind == "video" and not isinstance(m, _Picture)) or (
        m.kind == "tactile" and not isinstance(m.value, (bytes, str, dict)) and _codec().is_picture(m.value))


def _fitted(value: Any) -> "Iterator[_Marked]":
    """Each marker in `value` that its line counts as a camera: those decoded from the frames before them, and the
    unmarked pictures, whichever way they go (_Picture and its subclasses)."""
    if isinstance(value, _Marked):
        if _streamed(value) or isinstance(value, _Picture):
            yield value
    elif isinstance(value, (dict, list, tuple)):
        for v in value.values() if isinstance(value, dict) else value:
            yield from _fitted(v)


def line_of(conn: Any, inputs: Any) -> Optional[VideoLine]:
    """The connection's VideoLine, where `inputs` hold a camera - video decoded from the observations before it, or
    unmarked pictures, whichever way connect(pictures=) sends them - None where they hold neither, or a camera this
    machine lacks the encoders for, which its encoding says. Its levels: auto's for its first observation's cameras, the
    most of any (_levels). It moves among them where the robot chose connect(pictures="auto") alone; otherwise it stays
    where its cameras go (_fixed) and says what does not keep up (line_words).
    WHY every way counted on it: pictures as they are take many times the upload of keyframes, and a line that cannot
    carry them is said - by what each observation takes to go up and what is left out - not left to show as acts that
    wait; and an observation the line is behind for is kept back, a newer one going in its place
    (direct_observe._keep_back), for a policy that reads the newest alone."""
    inputs = _marked_pictures(conn, inputs)
    fitted = list(_fitted(inputs)) if holds(inputs) else []
    if not fitted:
        return None

    if not all(isinstance(m, _Exact) for m in fitted) and not _can_encode():
        return None
    marks = of(conn)
    if marks.line is None:
        try:
            ladders = [_levels(m) for m in fitted]
        except ValueError:
            return None
        levels = max(ladders, key=len)
        first = fitted[ladders.index(levels)]
        marks.names = _names(first, levels)


        marks.auto = marks.auto and not all(isinstance(m, _Exact) for m in fitted)
        marks.line = VideoLine(levels, adapts=marks.auto, at=0 if marks.auto else _fixed(first))
    return marks.line


def _levels(m: _Marked) -> tuple:
    """The levels a line of `m`'s has (VideoLine): auto's - a picture's by its size (AUTO_LEVELS, AUTO_LARGE_LEVELS), a
    stream's to its floor (codec.marked.floor_levels) - whichever way it goes: a line that does not move says by them
    what auto would send."""
    if isinstance(m, _Picture):
        h, w = m.value.shape[:2]
        return AUTO_LEVELS if h * w < _SMALL_PIXELS else AUTO_LARGE_LEVELS
    return _codec().floor_levels(m.kind, m.value)


def _names(m: _Marked, levels: tuple) -> tuple:
    """What each of `levels` is called where its line is said: "as they are" and auto's QPs for a picture, a stream's
    crf."""
    if isinstance(m, _Picture):
        return ("as they are", *(f"QP {qp}" for qp in AUTO_QPS))[:len(levels)]
    h, w = m.value.shape[:2]
    return tuple(f"crf {_codec().stream_crf(m.kind, h, w, lv[0])}" for lv in levels)


def _fixed(m: _Marked) -> int:
    """The level of auto's where a camera that goes as it was chosen goes, for a line that does not move: a picture sent
    as a keyframe (connect(pictures="keyframes")) at the first of AUTO_QPS as coarse as its own QP or coarser - 17 at
    224x224, 28 at 640x480 - else 0: a picture as it is, a stream at its full quality."""
    if type(m) is not _Picture:
        return 0
    h, w = m.value.shape[:2]
    qp = _codec().picture_qp(h, w)
    return next((i + 1 for i, q in enumerate(AUTO_QPS) if q >= qp), len(AUTO_QPS))


def as_is_size(conn: Any, worker: Any) -> float:
    """What a picture as it is comes to on its way to `worker`, of its bytes by zstd alone (VideoLine.made): DIFFED_SIZE
    where that one takes its differences - on a line slow enough for its levels to matter they pay -, else 1.0, as for a
    line of a stream's levels, whose first is no picture."""
    pictures = of(conn).names[:1] == ("as they are",)
    return DIFFED_SIZE if pictures and getattr(worker, "takes_diffs", False) else 1.0


def line_words(conn: Any, every: bool) -> Optional[str]:
    """What the robot is told of its line, once each (VideoLine): that it does not keep up - where nothing is compressed
    harder for it, or auto is at its floor - and what would; and, with auto, how hard its cameras went while compressed
    harder for a while."""
    marks = of(conn)
    pictures = marks.names[:1] == ("as they are",)
    said = marks.line.short_words(every, marks.cameras, marks.names, auto=marks.auto, pictures=pictures)
    if said is not None or not marks.auto:
        return said
    return marks.line.words(every, marks.names, pictures=pictures)


def look(conn: Any, waited_s: float) -> Optional[str]:
    """An act has waited `waited_s`: the connection's line judged by what came of its observation (VideoLine.look), and
    what the robot is told of it then, once (line_words); None for nothing, and where no camera has gone."""
    marks, worker = conn.__dict__.get("_marked"), getattr(conn, "_worker", None)
    if marks is None or worker is None:
        return None
    stream = getattr(worker, "_stream", None)
    most_s = min(BACKLOG_S, getattr(conn, "oldest_s", None) or BACKLOG_S)
    if marks.line is None:
        marks.plain.look(stream, waited_s, most_s)
        return None
    every = not getattr(worker, "latest_only", False)
    marks.line.look(stream, every, waited_s, most_s)
    return line_words(conn, every)


def up(conn: Any, since: float, most_s: Optional[float] = None) -> Optional[tuple]:
    """Why an act under way since `since` is not answered, where its connection takes longer over one observation than a
    picture may be old, or than its robot allows, `most_s`: in words, how many seconds one takes, and how to tell it
    from a busy server (VideoLine.up)."""
    marks = conn.__dict__.get("_marked")
    if marks is None:
        return None
    if marks.line is None:
        return marks.plain.up(since, most_s)
    return marks.line.up(marks.cameras, marks.names, since, auto=marks.auto, most_s=most_s)


def waits_words(conn: Any, waits: int, rate: float) -> tuple[str, str]:
    """What an act says of the observations before it that are not up yet: that `waits` bytes are, and how long they
    take at the `rate` a second its line brings, 0 where that is not known, or none - and what would keep up."""
    marks = conn.__dict__.get("_marked")
    auto = "" if marks is None or marks.line is None or marks.auto else 'connect(..., pictures="auto"), or '
    said = f"It waits behind observations made before it that are not up yet, {_kb(waits)} of them"
    if rate:
        said += f": at what this robot's {_carries(False)} {_kb(rate)} a second, {waits / rate:.0f} s more"
    return said, (f"where this goes on, this robot makes more than goes up: {auto}smaller pictures, or fewer a second, "
                  f"would keep up{_which(False, rate) if rate else ''}")


def backlog_words(conn: Any, waits: int, most_s: float) -> Optional[str]:
    """For direct_observe._hand_over, of a policy sent every observation (its worker's not latest_only): the words
    observe() raises Unavailable with, refusing the observation it was handed, where what waits to go up - `waits` bytes
    not on the robot's stream yet, and those on their way - would take past `most_s` (waits.FRESH_S) at what its line
    was seen to carry, or, with that not measured, where none of it was answered for as long (VideoLine.backlog_words) -
    or past less, of a robot held to that (DirectConnection.held_to). None where it would not, or the connection has no
    line - no camera."""
    marks = conn.__dict__.get("_marked")
    if marks is None or marks.line is None:
        return None
    return marks.line.backlog_words(waits, marks.cameras, marks.names, most_s, auto=marks.auto, held_to=conn.held_to())


def acted(conn: Any, total_ms: float, perf: dict) -> None:
    """An act was answered in `total_ms`, `perf` its worker's own times of it (base.contract.dataplane.Perf): told to the
    line its video is fitted to, less its policy's and its wait for a replica or a batch. Its worker's handler_ms holds its
    wait for the act's observation too, as the act itself, a few bytes, goes ahead of it."""
    marks = conn.__dict__.get("_marked")
    theirs = [perf.get(k) for k in ("inference_ms", "queue_wait_ms", "batch_wait_ms")]
    if marks is not None and marks.line is not None and isinstance(theirs[0], (int, float)):
        marks.line.acted((total_ms - sum(ms for ms in theirs if isinstance(ms, (int, float)))) / 1000.0)


def answer_age(conn: Any, worker: Any, observed_at: float) -> None:
    """Record an observation's age when its act answer reached this robot, on the same clock as observe()."""
    marks = conn.__dict__.get("_marked")
    if marks is not None and marks.line is not None:
        marks.line.answer_age(getattr(worker, "_stream", None), observed_at)


def video_crf(conn: Any) -> Optional[int]:
    """The crf the connection's Videos are compressed at now, the most of its cameras: None before its first."""
    marks = conn.__dict__.get("_marked")
    return marks.crf.get("video") if marks is not None else None


def pictures_qp(conn: Any) -> Optional[int]:
    """The QP the connection's pictures not marked go at now, the most of its cameras: None before its first."""
    marks = conn.__dict__.get("_marked")
    return marks.qp if marks is not None else None


def upload_rate(conn: Any) -> Optional[int]:
    """What the connection carries of its cameras' observations, in bytes a second, while it does not keep up with them
    (VideoLine.carries): None while it does."""
    marks = conn.__dict__.get("_marked")
    return marks.line.carries if marks is not None and marks.line is not None else None


def kept_back(conn: Any, inputs: Any) -> Shown:
    """An observation that goes later, or never (direct_observe._keep_back): what H.264 carries of it copied as it is,
    encoded only once it goes, and the rest packed now - so what cannot be sent is refused to the robot's own call, and
    what its robot writes into its buffers next changes nothing of it."""
    pictures: dict = {}

    def one(path: tuple, m: _Marked) -> Any:
        if isinstance(m, _Exact):
            pictures[path] = _Exact(_copy(m.value))
            return None
        marked = _codec()
        with _encoding(path, m.kind):
            if isinstance(m, _Picture) or _streamed(m):
                pictures[path] = type(m)(_copy(marked.picture(m.value, m.kind)))
                return None
            return marked.encoder(m.kind).encode(m.value)
    return Shown(_observe.packed(_replaced(_marked_pictures(conn, inputs), (), one)), {}, pictures)


def opened(line: Any, worker: Any, crowded: bool = False) -> None:
    """`line`, the connection's VideoLine, told of `worker`'s stream, its round trip and whether the worker is coming up:
    the connect that reached it waited out its start (ConnectTrace.waited_start), and it has answered no act since - the
    trace goes with the connection until its first act is answered (post_act). Or that it has no room for what it is sent
    (ObserveStream.crowded), or nothing passes on its stream (StreamLink.out): `crowded`."""
    line.opened(getattr(worker, "_stream", None), getattr(getattr(worker, "outside", None), "ping_ms", None),
                starting=crowded or bool(getattr(getattr(worker, "connect_trace", None), "waited_start", False)))


def counted(conn: Any, worker: Any) -> "Callable[..., bool]":
    """The worker's submit_observe for the robot's stream of observations: each post counted by the connection's VideoLine
    as it is queued and as its worker has it, questions ahead of it and one behind it where the line asks them. `conn`
    held weakly, as left_out_of holds it."""
    ref = weakref.ref(conn)

    def submit(body: bytes, episode: Optional[str] = None, *, done: Any, again: Any = None, **asks: bool) -> bool:
        held = ref()
        marks = held.__dict__.get("_marked") if held is not None else None
        line, size, on = marks.line if marks is not None else None, len(body), getattr(worker, "_stream", None)
        if line is None and held is not None:
            of(held).plain.went(size)
        if line is None or on is None:
            return worker.submit_observe(body, episode, done=done, again=again, **asks)

        def came(exc: Optional[BaseException], took: Optional[float]) -> None:
            line.came(size, on)
            done(exc, took)



        stream = getattr(held, "_stream", None)
        opened(line, worker, stream is not None and held._stream_to is worker and stream.crowded())
        for first in line.asks_first():
            worker.ask_taken(first)
        said = line.went(size, on)
        if not worker.submit_observe(body, episode, done=came, again=again, **asks):
            line.came(size, on)
            if said is not None:
                said(False)
            return False
        if said is not None:
            worker.ask_taken(said)
        return True
    return submit


def of(conn: Any) -> Marked:
    """The connection's encoders, made at its first marked observation, for the way connect(pictures=) said."""
    marks = conn.__dict__.get("_marked")
    if marks is None:
        marks = conn.__dict__.setdefault("_marked", Marked(getattr(conn, "pictures", DEFAULT_PICTURES)))
    return marks


def left_out_of(conn: Any) -> "Callable[[str, set], set]":
    """The stream's on_left_out for `conn`: nothing more left out for a connection that marked nothing. It holds `conn`
    weakly: the stream's thread holds it, and a connection the robot dropped without close() must still be collected,
    so its finalizer gives its seat back (seat._give_back)."""
    ref = weakref.ref(conn)

    def on_left_out(episode: str, numbers: "set[int]") -> "set[int]":
        held = ref()
        marks = held.__dict__.get("_marked") if held is not None else None
        return marks.left_out(episode, numbers) if marks is not None else set()
    return on_left_out


def begins_of(conn: Any) -> "Callable[[str, int], bool]":
    """Whether the video of a frame of an episode, by its number, is decoded with none before it (Marked.begins), for
    the robot's stream, which leaves out those before such a one as stale (observe_stream._newest). `conn` held weakly,
    as left_out_of holds it."""
    ref = weakref.ref(conn)

    def begins(episode: str, number: int) -> bool:
        held = ref()
        marks = held.__dict__.get("_marked") if held is not None else None
        return marks is not None and marks.begins(episode, number)
    return begins


def video_of(conn: Any) -> "Callable[[str], bool]":
    """Whether an episode's frames hold video (Marked.has_video), for the robot's stream. `conn` held weakly, as
    left_out_of holds it."""
    ref = weakref.ref(conn)

    def video(episode: str) -> bool:
        held = ref()
        marks = held.__dict__.get("_marked") if held is not None else None
        return bool(marks is not None and marks.has_video(episode))
    return video


def following(conn: Any, episode: str) -> "set[int]":
    """The numbers of `episode`'s frames that hold video decoded from the frames before them."""
    marks = conn.__dict__.get("_marked")
    if marks is None:
        return set()
    with marks._lock:
        return set(marks._follow.get(episode, ()))


def moved(conn: Any, old: Optional[str], new: str, alone: int) -> None:
    """An episode goes on under another worker-side id, its frame `alone` packed again by itself (Shown.again)."""
    marks = conn.__dict__.get("_marked")
    if marks is not None:
        marks.moved(old, new, alone)


def force(conn: Any, episode: Optional[str] = None) -> None:
    """A reconnect (every episode), or a worker missing frames of `episode`: its next video frame a keyframe."""
    marks = conn.__dict__.get("_marked")
    if marks is not None:
        marks.force(episode)


def unsent(conn: Any, episode_id: str) -> None:
    """An observation of the robot's `episode_id` was not sent: whatever its markers' encoders made of it, the episode's
    next video frame is a keyframe."""
    if conn.__dict__.get("_marked") is not None:
        with conn._lock:
            episode = _worker_side(conn, episode_id)
        force(conn, episode)


def _worker_side(conn: Any, episode_id: str) -> str:
    return conn._worker_episode if episode_id == conn._caller_episode and conn._worker_episode else episode_id


def _replaced(value: Any, path: tuple, fn: "Callable[[tuple, _Marked], Any]") -> Any:
    if isinstance(value, _Marked):
        return fn(path, value)
    if isinstance(value, dict):
        return {k: _replaced(v, path + (k,), fn) for k, v in value.items()} if holds(value) else value
    if isinstance(value, (list, tuple)):
        return [_replaced(v, path + (i,), fn) for i, v in enumerate(value)] if holds(value) else value
    return value
