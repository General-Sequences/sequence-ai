"""
The cameras of this computer: which of them is which of the policy's, told by what each sees now and what its
recordings show, and their newest pictures while the arm works.

In one sentence: look() → a picture of every camera there is → match(), each against the policy's recordings, by the
marks found again where they were (_fit) → the camera of each key, or a key to ask a person about, with sheet() to
ask with → open_cameras(), a thread a camera → latest().

WHY: two cameras swapped, or one put up another way, raise no error anywhere. The arm only misses, and nobody thinks of
the cameras. So a camera is taken for one of the policy's only where the pictures leave no doubt; else a person says.
"""
from __future__ import annotations

import os
import sys
import tempfile
import textwrap
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from seq.run.needs import Camera
from seq.run.robot import Cameras, Halt, Picture

_LONG = 320
_CELL = 12
_LINE = 9

_CLEAR = 5

_MEASURED = 6
_STILL = (1.0, 1.0, 1.0, 0.02)

_TOLD = 3.0


_WARM_S = 1.0
_FIRST_S = 5.0
_PLACES = 60
_V4L = Path("/sys/class/video4linux")


_REFUSED = "this computer does not let you use it yet"
_BUSY = "another program is using it"
_SILENT = "it gives no picture. Pull its cable out and push it in again"
_CROWDED = ("it gives no picture while the others are on. Plug it into another USB port of the computer, not into the "
            "same hub")


@dataclass(frozen=True, eq=False)
class Seen:
    """One camera of this computer and what it sees at this moment."""

    where: int
    name: str
    image: Optional[np.ndarray]
    why: Optional[str] = None


@dataclass(frozen=True, eq=False)
class Kept:
    """What a person said of a camera on this computer before: `image` is what it saw then, not turned."""

    where: int
    name: str
    turns: int
    image: np.ndarray


@dataclass(frozen=True)
class Match:
    of: Dict[str, Tuple[Seen, int]]
    unsure: Tuple[str, ...] = ()
    missing: Tuple[str, ...] = ()





def match(seen: Sequence[Seen], cameras: Sequence[Camera], samples: Mapping[str, Sequence[np.ndarray]],
          kept: Mapping[str, Kept]) -> Match:
    """Which of `seen` is each of `cameras`, by its recorded pictures (`samples`, by its key) and by what a person said
    before (`kept`): what a camera saw as he said so is one more picture of that key. A key is told only where its
    camera is over the line by itself, and the best way to deal the cameras out loses _CLEAR cells without it."""
    there = {s.where: s for s in seen if s.image is not None}
    marked: Dict[int, _Seeing] = {where: _Seeing(s.image) for where, s in there.items() if s.image is not None}
    found: Dict[str, Dict[int, Tuple[int, int]]] = {}
    for camera in cameras:
        known = list(samples.get(camera.key) or ())
        if camera.key in kept:
            known.append(_turned(kept[camera.key].image, kept[camera.key].turns))
        recorded = [_Seeing(k) for k in known]
        found[camera.key] = {where: _likest(recorded, now) for where, now in marked.items()}
    dealt, total = _dealt(found)
    of = {key: (there[where], found[key][where][1]) for key, where in dealt.items()
          if found[key][where][0] >= _LINE and total - _dealt(found, (key, where))[1] >= _CLEAR}
    rest = tuple(c.key for c in cameras if c.key not in of)
    left = set(there) - {s.where for s, _ in of.values()}
    return Match(of, unsure=rest if left else (), missing=() if left else rest)


def turns_of(seen: Seen, samples: Sequence[np.ndarray]) -> int:
    """The quarters, clockwise, that `seen` is to be turned by to stand as `samples` do, for a camera a person chose."""
    if seen.image is None:
        return 0
    cells, turns = _likest([_Seeing(s) for s in samples], _Seeing(seen.image))

    return 0 if turns == 2 and cells < _MEASURED else turns


def _dealt(found: Mapping[str, Mapping[int, Tuple[int, int]]], but: Optional[Tuple[str, int]] = None,
           ) -> Tuple[Dict[str, int], int]:
    """The way to give each key a camera of its own, or none, that finds the most again, the pair `but` left out: that
    way, and how many cells."""
    if not found:
        return {}, 0
    key, *others = found
    best = _dealt({k: found[k] for k in others}, but)
    for where, (cells, _) in found[key].items():
        if not cells or (key, where) == but:
            continue
        rest = {k: {w: v for w, v in found[k].items() if w != where} for k in others}
        dealt, total = _dealt(rest, but)
        if total + cells > best[1]:
            best = {key: where, **dealt}, total + cells
    return best


def _likest(known: Sequence["_Seeing"], now: "_Seeing") -> Tuple[int, int]:
    """(cells of `now` where it shows what one of `known` does, the quarters it is turned by for that): the most of
    them all, not turned where none shows anything."""

    ways = (1, 3) if known and known[0].high != now.high else (0, 2)
    best = (0, ways[0])
    for was in known:
        wide, high = was.small
        there, here = was.marks(wide, high), now.marks(*((high, wide) if ways[0] else (wide, high)))
        for turns in ways:
            fit = _fit(there, _marks_turned(here, turns))
            if fit is not None and fit.cells(wide) > best[0]:
                best = fit.cells(wide), turns
    return best


class _Seeing:
    """A picture, and its marks at each size they were asked for."""

    def __init__(self, image: np.ndarray) -> None:
        self.image, self.high = image, image.shape[0] > image.shape[1]
        shrunk = min(1.0, _LONG / max(image.shape[:2]))
        self.small = max(1, round(image.shape[1] * shrunk)), max(1, round(image.shape[0] * shrunk))
        self._marks: Dict[Tuple[int, int], _Marks] = {}

    def marks(self, wide: int, high: int) -> "_Marks":
        if (wide, high) not in self._marks:
            self._marks[wide, high] = _marks(self.image, (wide, high))
        return self._marks[wide, high]


@dataclass(frozen=True, eq=False)
class _Marks:
    """The marks of a picture (SIFT): where each is, which way up it is, how large, and what it looks like."""

    at: np.ndarray
    angle: np.ndarray
    size: np.ndarray
    like: np.ndarray
    wide: int
    high: int


def _marks(image: np.ndarray, size: Tuple[int, int]) -> _Marks:
    import cv2


    high, wide = image.shape[:2]
    cut = round(min(wide, high * size[0] / size[1])), round(min(high, wide * size[1] / size[0]))
    left, top = (wide - cut[0]) // 2, (high - cut[1]) // 2
    grey = cv2.cvtColor(image[top:top + cut[1], left:left + cut[0]], cv2.COLOR_RGB2GRAY)
    grey = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(nfeatures=700, contrastThreshold=0.015, edgeThreshold=15)
    points, like = sift.detectAndCompute(grey, None)
    if like is None:
        like = np.zeros((0, 128), np.float32)

    like = np.sqrt(like / np.maximum(like.sum(1, keepdims=True), 1e-6))
    return _Marks(at=np.array([p.pt for p in points], np.float32).reshape(-1, 2),
                  angle=np.array([p.angle for p in points], np.float32),
                  size=np.array([p.size for p in points], np.float32), like=like, wide=size[0], high=size[1])


def _marks_turned(marks: _Marks, turns: int) -> _Marks:
    """The marks of the same picture turned clockwise by `turns` quarters."""
    at, wide, high = marks.at, marks.wide, marks.high
    for _ in range(turns):
        at, wide, high = np.stack([high - 1 - at[:, 1], at[:, 0]], 1), high, wide
    return _Marks(at, (marks.angle + 90 * turns) % 360, marks.size, marks.like, wide, high)


@dataclass(frozen=True, eq=False)
class _Fit:
    """How one picture lies over another: `turn_and_move`, 2 x 3, takes a place in the first to its place in the second,
    in pixels, and `at` are the marks of the first that agree on it."""

    turn_and_move: np.ndarray
    at: np.ndarray

    def cells(self, wide: int) -> int:
        """In how many cells of the picture there is one of them."""
        return len({(x, y) for x, y in (self.at * _CELL / wide).astype(int).tolist()})


def _fit(was: _Marks, now: _Marks, far: float = 0.12, tilt: float = 20.0, within: float = 2.5) -> Optional[_Fit]:
    """The marks of the recorded picture that are found again where they were, as they stood and as large, all of them
    moved alike; None for fewer than four. A mark counts where the likeliest to it in the whole of `now` is there, and
    it is the likeliest to that one: in a picture of something else that is one in some hundreds, whatever it shows."""
    import cv2

    if len(was.at) < 4 or len(now.at) < 4:
        return None
    with np.errstate(all="ignore"):
        alike = was.like @ now.like.T
    likest = alike.argmax(1)
    moved = np.abs(now.at[likest] - was.at)
    tilted = np.abs((now.angle[likest] - was.angle + 180) % 360 - 180)
    larger = now.size[likest] / was.size
    at = np.flatnonzero((alike.argmax(0)[likest] == np.arange(len(likest))) & (alike.max(1) > 0.8)
                        & (moved.max(1) <= far * was.wide) & (tilted <= tilt) & (larger < 1.5) & (larger > 1 / 1.5))
    if len(at) < 4:
        return None
    cv2.setRNGSeed(0)
    moves, agree = cv2.estimateAffinePartial2D(was.at[at], now.at[likest[at]], method=cv2.RANSAC,
                                               ransacReprojThreshold=within, maxIters=500, confidence=0.995)
    if moves is None or agree.sum() < 4 or not 1 / 1.5 < np.hypot(*moves[:, 0]) < 1.5:
        return None
    return _Fit(moves, was.at[at][agree.ravel() > 0])





def light(image: np.ndarray) -> float:
    """How bright a picture is, 0 to 255, by one in 64 of its pixels: asked for at each step of an arm."""
    return float(image[::8, ::8].mean())


@dataclass(frozen=True)
class Shift:
    """How what a camera sees now lies against what its recordings show."""

    right: float
    down: float
    turned: float
    closer: float
    said: str


def shifted(now: np.ndarray, samples: Sequence[np.ndarray], turns: int) -> Optional[Shift]:
    """How far the camera of `now`, to be turned by `turns` quarters, was moved since its recordings. None where that
    cannot be told: too little of the picture is found again, there is one recording alone, or they lie apart
    themselves, as those of a camera on the arm do that began in other poses."""
    recorded, seeing = [_Seeing(s) for s in samples], _Seeing(_turned(now, turns))
    between = [_moved(r, other) for i, r in enumerate(recorded) for other in recorded[:i]]
    if not between or any(m is None or _far(m[1]) > 1 for m in between):
        return None
    moves = [m for m in (_moved(r, seeing) for r in recorded) if m is not None]
    if not moves:
        return None
    _, moved = max(moves)
    return Shift(*moved, said=_said(*moved))


def _moved(was: "_Seeing", now: "_Seeing") -> Optional[Tuple[int, Tuple[float, float, float, float]]]:
    """In how many cells `was` is found again in `now`, and the (right, down, turned, closer) of a Shift by those; None
    for too few."""
    wide, high = was.small
    found = None
    for far in (0.02, 0.3):
        fit = _fit(was.marks(wide, high), now.marks(wide, high), far=far, within=1.5)
        if fit is None or fit.cells(wide) < _MEASURED:
            continue
        cos, sin = fit.turn_and_move[:, 0]
        middle = np.array([wide / 2, high / 2, 1.0])
        right, down = fit.turn_and_move @ middle - middle[:2]
        moved = (float(100 * right / wide), float(100 * down / high), float(np.degrees(np.arctan2(sin, cos))),
                 float(np.hypot(sin, cos)))
        found = fit.cells(wide), moved
        if _far(moved) <= 1:
            break

    return found


def _far(moved: Tuple[float, float, float, float]) -> float:
    """How far that is, 1 being the least that is said."""
    right, down, turned, closer = moved
    return max(abs(right) / _STILL[0], abs(down) / _STILL[1], abs(turned) / _STILL[2], abs(closer - 1) / _STILL[3])


def _said(right: float, down: float, turned: float, closer: float) -> str:
    """What moved the most, and the way back: the camera follows what it sees."""
    ways = {
        abs(right) / _STILL[0]: f"what it sees lies {abs(right):.0f}% further {_side(right)}. Turn it a little to the "
                                f"{_side(right)}",
        abs(down) / _STILL[1]: f"what it sees lies {abs(down):.0f}% {'lower' if down > 0 else 'higher'}. Tilt it a "
                               f"little {'down' if down > 0 else 'up'}",
        abs(turned) / _STILL[2]: f"what it sees leans {abs(turned):.0f} degrees to the {_side(turned)}. Lean it a "
                                 f"little to the {_side(turned)}",
        abs(closer - 1) / _STILL[3]: f"what it sees looks {abs(closer - 1):.0%} {'larger' if closer > 1 else 'smaller'}"
                                     f". Move it a little {'back' if closer > 1 else 'closer'}",
    }
    most = max(ways)
    return ways[most] if most > _TOLD else ""


def _side(value: float) -> str:
    return "right" if value > 0 else "left"





def letter(number: int) -> str:
    return "ABCDEFGHIJKLMOPQRSTUVWXYZ"[number]


def sheet(camera: Camera, samples: Sequence[np.ndarray], seen: Sequence[Seen]) -> Any:
    """What to ask a person with where match() is not sure of `camera`, as a PIL image: its recordings at the left, and
    each of `seen` at the right under its letter, in their order, turned as turns_of() has it."""
    from PIL import Image, ImageDraw, ImageFont

    def font(size: int) -> Any:
        try:
            return ImageFont.load_default(size)
        except (TypeError, ImportError):
            return ImageFont.load_default()

    recorded = [Image.fromarray(s) for s in samples[:3]]
    now = [None if s.image is None else Image.fromarray(_turned(s.image, turns_of(s, samples))) for s in seen]
    why = [s.why or "" for s in seen]
    across = 1 if len(now) < 2 else 2
    wide, gap, line = 480, 24, 44
    high = max([round(wide * p.height / p.width) for p in recorded + [p for p in now if p]], default=360)
    high = min(high, 480)
    down = max(1, -(-len(now) // across))
    past = (wide + gap if recorded else 0) + gap
    page = Image.new("RGB", (past + (wide + gap) * across + gap, (high + line + gap) * down + line + gap), "white")
    draw = ImageDraw.Draw(page)

    def put(picture: Any, left: int, top: int, high: int) -> None:
        if picture is None:
            draw.rectangle((left, top, left + wide, top + high), fill=(238, 238, 238))
            return
        scale = min(wide / picture.width, high / picture.height)
        page.paste(picture.resize((round(picture.width * scale), round(picture.height * scale)), Image.LANCZOS),
                   (left, top))

    if recorded:
        draw.text((gap, gap // 2), f'"{camera.name}" in your recordings', fill="black", font=font(24))
        draw.line((past, gap, past, page.height - gap), fill=(200, 200, 200), width=2)
    for row, picture in enumerate(recorded[:down]):
        put(picture, gap, line + gap // 2 + line + row * (high + line + gap), high)
    draw.text((past + gap, gap // 2), "your cameras now", fill="black", font=font(24))
    for number, picture in enumerate(now):
        left = past + gap + (wide + gap) * (number % across)
        top = line + gap // 2 + (number // across) * (high + line + gap)
        draw.text((left, top), letter(number), fill="black", font=font(34))
        put(picture, left, top + line, high)
        if picture is None:
            for row, words in enumerate(textwrap.wrap(why[number], 40)):
                draw.text((left + gap, top + line + gap + 26 * row), words, fill=(90, 90, 90), font=font(20))
    return page





def look(height: int, width: int, hz: float) -> List[Seen]:
    """A picture of each camera of this computer, asked for as LeRobot asks for `height` x `width` at `hz`. One is
    opened after another and given back: two on one USB port may not both have room there."""
    high, wide = sorted((height, width))
    found: List[Seen] = []
    listed = _listed()
    missed = 0
    for where in listed if listed is not None else range(_PLACES):
        name = (listed or {}).get(where) or f"camera {where}"
        capture, why = _opened(where, high, wide, hz)
        if capture is None:
            if why:
                found.append(Seen(where, name, None, why))
            missed += 1
            if listed is None and missed == 3:
                break
            continue
        missed = 0
        size, reader = _size(capture), _Reader(capture)
        reader.warm()
        reader.end()
        picture = reader.newest
        found.append(Seen(where, name, _scaled(picture.image, size)) if picture else Seen(where, name, None, _SILENT))
    return found


def _listed() -> Optional[Dict[int, str]]:
    """The cameras there are and what the system calls them, by what OpenCV opens them by; None where it does not
    say."""
    if not sys.platform.startswith("linux") or not _V4L.is_dir():
        return None
    names = {}
    for node in _V4L.glob("video*"):
        try:

            if int((node / "index").read_text()) == 0:
                first, _, same = (node / "name").read_text().strip().partition(": ")
                names[int(node.name[5:])] = first if same in ("", first) else f"{first}: {same}"
        except (OSError, ValueError):
            continue
    return dict(sorted(names.items()))


def _opened(where: int, height: int, width: int, hz: float, packed: bool = False) -> Tuple[Any, Optional[str]]:
    """`where` opened and set as LeRobot sets one, in its order, and nothing read yet; or None, and why. No why: there
    is no camera there."""
    cv2 = _cv2()
    with _overheard() as said:
        capture = cv2.VideoCapture(where, cv2.CAP_ANY)
        if capture.isOpened():
            _set(capture, height, width, hz, packed)
            if not packed and 0 < capture.get(cv2.CAP_PROP_FPS) < 0.9 * hz:
                _set(capture, height, width, hz, True)
            return capture, None
        capture.release()
        words = said()
    node = f"/dev/video{where}"
    if "not authorized" in words or "access has been denied" in words or (
            os.path.exists(node) and not os.access(node, os.R_OK | os.W_OK)):
        return None, _REFUSED
    return None, _BUSY if "device is busy" in words else None


def _set(capture: Any, height: int, width: int, hz: float, packed: bool) -> None:
    cv2 = _cv2()
    asked = [(cv2.CAP_PROP_FRAME_WIDTH, width), (cv2.CAP_PROP_FRAME_HEIGHT, height), (cv2.CAP_PROP_FPS, hz)]
    if packed:
        asked.insert(3 if sys.platform == "win32" else 0, (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")))
    for what, value in asked:
        capture.set(what, float(value))


def _size(capture: Any) -> Tuple[int, int]:
    """The height and width a camera takes its pictures at. On a Mac they come scaled to what was asked for, and nothing
    else tells."""
    cv2 = _cv2()
    return round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))


def _scaled(image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    return image if image.shape[:2] == size or not all(size) else _cv2().resize(image, size[::-1])


def _cv2() -> Any:
    if sys.platform == "win32":
        os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
    import cv2

    return cv2


@contextmanager
def _overheard() -> Iterator[Callable[[], str]]:
    """What OpenCV's own code writes to the terminal meanwhile, kept off it: on a Mac and on Linux it is the only word
    there is of why a camera does not open."""
    cv2 = _cv2()
    levels = cv2 if hasattr(cv2, "setLogLevel") else cv2.utils.logging
    sys.stderr.flush()
    with tempfile.TemporaryFile("a+b") as heard:
        terminal = os.dup(2)
        os.dup2(heard.fileno(), 2)
        levels.setLogLevel(4)

        def said() -> str:
            heard.seek(0)
            return heard.read().decode(errors="replace")

        try:
            yield said
        finally:
            levels.setLogLevel(0)
            os.dup2(terminal, 2)
            os.close(terminal)


class _Reader(threading.Thread):
    """One open camera. This thread alone reads it, and gives it back: one given back under a read takes the process
    with it."""

    def __init__(self, capture: Any, shape: Optional[Tuple[int, int]] = None, turns: int = 0) -> None:
        super().__init__(name="camera", daemon=True)
        self.newest: Optional[Picture] = None
        self.gives: Optional[Tuple[int, int]] = None
        self._capture, self._shape, self._turns = capture, shape, turns
        self._first, self._over = threading.Event(), threading.Event()
        self._since = 0.0
        self.start()

    def warm(self) -> bool:
        """Whether it gives pictures: waits for the first, then until it has seen how bright the room is."""
        if self._first.wait(_FIRST_S):
            self._over.wait(max(0.0, self._since + _WARM_S - time.monotonic()))
        return self.newest is not None

    def end(self) -> None:
        self._over.set()

    def run(self) -> None:
        import cv2

        last: Any = None
        try:
            while not self._over.is_set():
                try:
                    given, image = self._capture.read()
                except Exception:
                    given, image = False, None
                at = time.monotonic()
                if not given or image is None or (last is not None and np.array_equal(image, last)):
                    self._over.wait(0.005)
                    continue
                last, self.gives = image, image.shape[:2]
                if self._shape in (None, self.gives):
                    self.newest = Picture(_turned(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), self._turns), at)
                if not self._since:
                    self._since = at
                    self._first.set()
        finally:
            self._capture.release()





class Unopened(Halt):
    """A camera chosen for the policy cannot be read as it needs it: which key, on which camera, and why."""

    def __init__(self, camera: Camera, seen: Seen, why: str) -> None:
        super().__init__(f"The {camera.name} camera ({seen.name}): {why}.")
        self.camera, self.seen, self.why = camera, seen, why


def open_cameras(chosen: Mapping[str, Tuple[Seen, int]], cameras: Sequence[Camera], hz: float) -> Cameras:
    """The cameras match() found or a person chose, by key: open, set as LeRobot sets one, each with a picture. Unopened
    for one that cannot be: another size than the recordings' is said, and no picture is scaled to pass for it."""
    needed = {c.key: c for c in cameras}
    for packed in (False, True):
        silent: List[str] = []
        readers: Dict[str, _Reader] = {}
        try:
            for key, (seen, turns) in chosen.items():
                camera = needed[key]
                high, wide = (camera.width, camera.height) if turns % 2 else (camera.height, camera.width)
                capture, why = _opened(seen.where, high, wide, hz, packed)
                if capture is None:
                    raise Unopened(camera, seen, why or _SILENT)
                size = _size(capture)
                readers[key] = _Reader(capture, (high, wide), turns)
                if size != (high, wide):
                    raise Unopened(camera, seen, _other(size, camera))
            for key, reader in readers.items():
                if reader.warm():
                    continue
                if reader.gives:
                    raise Unopened(needed[key], chosen[key][0], _other(reader.gives, needed[key]))
                silent.append(key)
            if not silent:
                return _Open(readers)
        except BaseException:
            _Open(readers).close()
            raise
        _Open(readers).close()
    key = silent[0]
    seen, _ = chosen[key]
    alone = {s.where: s.image is not None for s in _again_alone(seen, needed[key], hz)}
    raise Unopened(needed[key], seen, _CROWDED if len(chosen) > 1 and alone.get(seen.where) else _SILENT)


def _other(size: Tuple[int, int], camera: Camera) -> str:
    return f"its pictures are {size[1]}x{size[0]}, and those of your recordings {camera.width}x{camera.height}"


def _again_alone(seen: Seen, camera: Camera, hz: float) -> List[Seen]:
    """`seen`, read once more with no other camera on."""
    high, wide = sorted((camera.height, camera.width))
    capture, why = _opened(seen.where, high, wide, hz)
    if capture is None:
        return [Seen(seen.where, seen.name, None, why)]
    reader = _Reader(capture)
    given = reader.warm()
    reader.end()
    reader.join(2)
    return [Seen(seen.where, seen.name, reader.newest.image if given and reader.newest else None)]


class _Open:
    """Cameras (robot.py) over a reader each."""

    def __init__(self, readers: Mapping[str, _Reader]) -> None:
        self._readers = dict(readers)

    def latest(self) -> Dict[str, Picture]:
        return {key: reader.newest for key, reader in self._readers.items() if reader.newest is not None}

    def close(self) -> None:
        for reader in self._readers.values():
            reader.end()
        for reader in self._readers.values():
            reader.join(2)


def _turned(image: np.ndarray, turns: int) -> np.ndarray:
    """`image` turned clockwise by `turns` quarters, as LeRobot's rotation has it: 90, 180, and -90 for 3."""
    return np.ascontiguousarray(np.rot90(image, -turns)) if turns % 4 else image
