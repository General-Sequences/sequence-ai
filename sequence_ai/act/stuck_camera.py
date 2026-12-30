"""
One camera of several that is stuck: its picture the same, byte for byte, for seconds, while the robot moved and its other
cameras went on - said once, by the name the robot gives it, and once more as it goes on again.

In one sentence: each observation observe() is handed → a few rows of each camera's picture against the same rows of its
last → one that stays the same for STILL_S, which until then changed as a real camera's does (_as_a_real_one), while each
number that moved with it goes on moving (_robot_goes_on) and another camera hands new ones → the words observe() warns
with. Nothing is stopped or changed for it, nor by it: seen() never raises, as a robot's loop ends where observe() does.

WHY so much is asked of it: no two frames of a real camera are the same, its sensor has noise. A picture with none - a
simulator's, a video's, one made by hand - is the same as long as nothing in its view moves, which is no fault of
anyone's: a simulator's arm leaves the view of a camera, or one of two arms stands still with its own. A camera said to be
stuck that is not has its owner search for a loose cable; one said later, or not at all, leaves them where they were.
"""
from __future__ import annotations

import logging
import sys
import threading
from collections import deque
from typing import Any

from ..markers import _Marked

_log = logging.getLogger("sequence_ai")



STILL_S = 3.0
_TIMES = 3


_KEPT_AFTER_S = 1.0


_LAST = 4
_APART_S = 1.0
_APART_OBSERVATIONS = 2


_ROWS = 16
_PART = 64
_PARTS_LEAST = 16
_CHANGED = 0.7

_STEPS_AWAY = 8.0

_SIDE = 32
_NUMBERS_MOST = 1024

_CAMERAS_MOST = 64


def _apart(value: Any, path: tuple, pictures: dict, numbers: list) -> None:
    """The camera pictures in `value`, by their path, and its numbers, in order. A function of its own: one inside
    another would hold every picture till the garbage collector came by, and a robot may run with it off."""
    if isinstance(value, dict):
        for k, v in value.items():
            _apart(v, path + (k,), pictures, numbers)
    elif isinstance(value, (list, tuple)):
        if len(value) < _NUMBERS_MOST > len(numbers):
            for i, v in enumerate(value):
                _apart(v, path + (i,), pictures, numbers)
    elif isinstance(value, _Marked):
        if _is_picture(value.value):
            pictures[path] = value.value
    elif isinstance(value, (int, float)):
        numbers.append(value)
    elif _is_picture(value):
        pictures[path] = value
    elif type(value).__module__ == "numpy" and value.dtype.kind in "fiu" and value.size < _NUMBERS_MOST:
        numbers.extend(value.ravel().tolist())


def _is_picture(value: Any) -> bool:
    """A PIL image, or a numpy array of two or three dimensions, its two larger ones a picture's sides: its channels
    last, first or none."""
    if type(value).__name__ == "ndarray":
        return value.ndim in (2, 3) and value.dtype.kind in "fiu" and sorted(value.shape)[-2] >= _SIDE
    image = getattr(sys.modules.get("PIL.Image"), "Image", None)
    return isinstance(image, type) and isinstance(value, image) and min(value.size) >= _SIDE


def _rows(picture: Any) -> bytes:
    """A few of a picture's rows, from its top to its bottom: its channels first, of each."""
    if not hasattr(picture, "ndim"):
        wide, high = picture.size
        return b"".join(picture.crop((0, y, wide, y + 1)).tobytes() for y in range(0, high, max(1, high // _ROWS)))
    down = int(picture.ndim == 3 and picture.shape[0] < _SIDE)
    step = max(1, picture.shape[down] // _ROWS)
    return (picture[:, ::step] if down else picture[::step]).tobytes()


class _Camera:
    """One camera's last new pictures, and what went on since the last of them."""

    def __init__(self) -> None:
        self.last: deque = deque(maxlen=_LAST)
        self.numbers: Any = None
        self.moved: Any = None
        self.said_after: float | None = None
        self.done = False
        self._same_from_here()

    def _same_from_here(self) -> None:
        self.times = 0
        self.others = 0
        self.whole: bytes | None = None
        self.reach = self.way = self.before = None
        self.real: bool | None = None

    def new(self, at: float, nth: int, rows: bytes, numbers: Any) -> None:
        self.moved = abs(numbers - self.numbers) if _alike(numbers, self.numbers) else None
        self.numbers = numbers
        if self.last and len(rows) != len(self.last[-1][2]):
            self.last.clear()
        self.last.append((at, nth, rows))
        self._same_from_here()

    def same(self, at: float, picture: Any, numbers: Any, another: bool, np: Any) -> bool:
        """The same rows again: whether it is stuck."""
        self.times += 1
        self.others += another
        if _alike(numbers, self.numbers):
            before = self.numbers if self.before is None else self.before
            away, step = abs(numbers - self.numbers), abs(numbers - before)
            self.reach = away if self.reach is None else np.maximum(self.reach, away)
            self.way = step if self.way is None else self.way + step
            self.before = numbers
        still = at - self.last[-1][0]
        if self.whole is None:
            if still >= _KEPT_AFTER_S:
                self.whole = picture.tobytes()
            return False
        if min(self.times, self.others) < _TIMES or still < max(STILL_S, 3 * self._every()) or not self._robot_goes_on():
            return False
        if self.real is None:
            self.real = self._as_a_real_one(np)
        if not self.real:
            return False
        if picture.tobytes() != self.whole:
            self.last[-1] = (at, *self.last[-1][1:])
            self._same_from_here()
            return False
        self.said_after = still
        return True

    def _every(self) -> float:
        """How long it took at most from one of its last new pictures to the next."""
        times = [at for at, _, _ in self.last]
        return max((b - a for a, b in zip(times, times[1:])), default=0.0)

    def _robot_goes_on(self) -> bool:
        """Whether the robot moves, and each of its numbers that moved as the last new picture came has moved as far
        since: an arm that stopped just then has its own camera show the same."""
        if self.moved is None or self.reach is None:
            return False
        away = self.reach > min(_STEPS_AWAY, 0.6 * self.times) * self.way / self.times
        return bool(away.any() and (self.reach >= self.moved).all())

    def _as_a_real_one(self, np: Any) -> bool:
        """Whether its last new pictures came as a camera's do, one soon after the other, each other than the one before
        nearly everywhere: by its sensor's noise, where nothing moved. A simulator's camera that stands still shows the
        same around what moves, one that comes to rest the same nearly everywhere in the end. What is one plain value -
        a bar beside the picture, a lens with a cap on it - shows nothing either way."""
        if len(self.last) < _LAST:
            return False
        (first, from_nth, _), (until, to_nth, _) = self.last[0], self.last[-1]
        if until - first > (_LAST - 1) * _APART_S and to_nth - from_nth > (_LAST - 1) * _APART_OBSERVATIONS:
            return False
        parts = [np.frombuffer(rows, np.uint8)[:len(rows) // _PART * _PART].reshape(-1, _PART) for _, _, rows in self.last]
        for a, b in zip(parts, parts[1:]):
            shows = (a.max(1) != a.min(1)) & (b.max(1) != b.min(1))
            if shows.sum() < _PARTS_LEAST or (a != b).any(1)[shows].mean() < _CHANGED:
                return False
        return True


def _alike(numbers: Any, others: Any) -> bool:
    return others is not None and numbers.shape == others.shape


class Cameras:
    """A robot's cameras, by their place in what it hands observe()."""

    def __init__(self) -> None:
        self._cameras: "dict[tuple, _Camera]" = {}
        self._nth = 0
        self._lock = threading.Lock()

    def seen(self, observation: Any, at: float) -> "list[str]":
        """One observation, made at `at` (seconds of a clock that only goes on): what is to be said of its cameras."""
        np = sys.modules.get("numpy")

        if np is None or "nan_to_num" not in vars(np):
            return []
        try:
            return self._seen(observation, at, np)
        except Exception:
            _log.debug("an observation's cameras were not looked at", exc_info=True)
            return []

    def _seen(self, observation: Any, at: float, np: Any) -> "list[str]":
        pictures: dict = {}
        each: list = []
        _apart(observation, (), pictures, each)
        if len(pictures) < 2:
            return []
        with self._lock, np.errstate(all="ignore"):
            return self._told(pictures, np.nan_to_num(np.array(each, dtype=float)), at, np)

    def _told(self, pictures: dict, numbers: Any, at: float, np: Any) -> "list[str]":
        self._nth += 1
        if len(self._cameras) > _CAMERAS_MOST:
            self._cameras = {path: camera for path, camera in self._cameras.items() if path in pictures}
        said, new, still = [], [], []
        for path, picture in pictures.items():
            camera = self._cameras.setdefault(path, _Camera())
            if camera.done:
                continue
            rows = _rows(picture)
            if camera.last and rows == camera.last[-1][2]:
                still.append((path, picture, camera))
                continue
            since = camera.last[-1][0] if camera.last else at
            camera.new(at, self._nth, rows, numbers)
            new.append(path)
            if camera.said_after is not None:
                camera.done = True
                said.append(f"camera {_name(path)} hands over new pictures again, after {at - since:.0f} s of the same one")
        for path, picture, camera in still:
            if camera.said_after is None and camera.same(at, picture, numbers, bool(new), np):
                others = ", ".join(_name(p) for p in new) or "another"
                said.append(
                    f"camera {_name(path)} has handed over the same picture, byte for byte, for {camera.said_after:.0f} s, "
                    f"while the robot moved and {others} went on: it is stuck, or its driver hands back a frame it kept, and "
                    "the policy acts on a scene that is gone. Check its cable and port, then that your code still gets new "
                    "frames from it. act() answers as before; said once a camera")
        return said


def _name(path: tuple) -> str:
    return "/".join(map(str, path))
