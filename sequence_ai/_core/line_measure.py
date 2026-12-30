"""
What a robot's connection was seen to carry, in bytes a second: the number video_line.VideoLine says to the robot, and
refuses an observation by. Measured, or none: how hard the robot's cameras are compressed goes by VideoLine's own
judgment, which has to be soon, and takes the time an answer took for the time its bytes did.

In one sentence: an answer comes late for its bytes' sake or for its own - held by a forwarder, a tunnel, a server that
is busy -, and only the first says what the line carries → a post that goes alone while the line is in doubt has two
questions ahead of it and one behind, and is a measure where the last answer is later than the first by more than
those two come apart by themselves (Ahead) → where posts go one over another, or one takes the line seconds, the measure
is how far they had come by each answer since the first late one, where that is less than was sent, and how far the
robot's own socket had taken them while it had no room for the rest (Flow) - either only where the earlier half of it
went as fast as the later.
WHY two ahead, not one: a tunnel or a forwarder that passes on one answer before it reads the next holds the second for
its own sake, and one alone would take that for the post's.
WHY two halves: what is ahead of the line - the machine's buffers, a proxy's - takes what it has room for at once: on a
line of 20 KB/s through a forwarder a robot's socket took 430 KB in its first moment, then 240 KB every few seconds,
which over any one stretch comes to anything from a third of the line's rate to 60 times it.

As a robot's worker comes up neither says anything of the line: what is asked is answered as the worker comes to it. Its
kernel does, Linux's and macOS's: how many of the bytes written the other end has, and for how long that had no room for
more (Start).
"""
from __future__ import annotations

from typing import Optional



LEAST_S, IN_TIME_S = 0.05, 0.15


SECONDS, SPAN_S, FRESH_S = 3, 0.5, 5.0




START_S, TRIPS, SHUT, FEW_BYTES = 1.0, 4, 0.1, 4 * 1024

STEADY = 1.5


class Ahead:
    """Two questions that nothing went before, asked at `asked`, the post after them, and the question behind it."""

    __slots__ = ("_asked", "_came")

    def __init__(self, asked: float) -> None:
        self._asked = asked
        self._came: list = []

    def answered(self, now: float) -> None:
        """One of the two was."""
        self._came.append(now)

    @property
    def second_at(self) -> float:
        """When the second was answered: 0 where it was not."""
        return self._came[1] if len(self._came) == 2 else 0.0

    def rate(self, size: int, now: float, trip: float) -> float:
        """What the line carried the post's `size` bytes at, the question behind it answered `now`, a round trip being
        `trip` at least: 0 where that took no longer than answers do by themselves. It took no less than from the first
        answer to the last - and no more than from when it went, but for the round trip, where the first came in time:
        what passes it on in pieces brings the questions with its first. Halfway between the two."""
        if len(self._came) < 2:
            return 0.0
        first, second = self._came
        took, more = now - first, max(0.0, first - self._asked - trip)
        if took <= 1.25 * (second - first) + LEAST_S:
            return 0.0
        return size / (took + (more / 2 if more <= IN_TIME_S else 0.0))


class Flow:
    """Posts that go one over another: how far they had come as each answer said, and how far the robot's socket had
    taken them as it took each piece - points, (when, how many bytes)."""

    def __init__(self) -> None:
        self._came: list = []
        self._took: list = []

    def came_by(self, at: float, size: int, late: bool) -> None:
        """An answer said, `at`, that the first `size` bytes of them had come; `late`: later than an answer takes."""
        self._came = _with(self._came, at, size) if late else []

    def took_by(self, at: float, size: int, full: bool) -> None:
        """The robot's socket took a piece of them `at`, `size` bytes before it; `full`: it has no room for the rest."""
        if not full:
            self._took = []
        elif at and (not self._took or at > self._took[-1][0]):
            self._took = _with(self._took, at, size)

    @property
    def late(self) -> bool:
        """Whether answers come late now: none has come in time since the points began."""
        return bool(self._came)

    def came(self, now: float) -> float:
        """What came a second: no more than was sent, so what the line carries only where that is more. 0: not
        measured."""
        return max(_halves(self._came, now))

    def sent(self, now: float) -> float:
        """What the robot's socket took a second with no room for all of it: it takes a piece once the line has all but
        a little of those before. 0: it has room, or not measured."""
        return _halves(self._took, now)[1]


class Start:
    """As a robot's worker comes up: how many observations its camera makes a second, and what its line brings, by the
    robot's kernel (WorkerStream.line_has) - points, (for how long there were bytes to bring, how many the other end
    has), since something else than the line last held them up: since the other end had no room for more, none was on
    the line with some waiting here, or the last that came in time was made. What waits then waits for its worker, and
    measures no line.
    What is known of the line stands meanwhile: all that waits has to go up on it once its worker reads again.
    WHY in time, not none on the line: where a round trip takes longer than the next picture does to be made, some
    always is, and what comes a second is what the camera made of late, on any line. A camera whose pictures got a tenth
    larger then made more than its line was seen to bring, and each was refused till its worker answered."""

    def __init__(self) -> None:
        self.brings = 0.0
        self._less: Optional[int] = None
        self._points: list = []
        self._all: list = []
        self._handed: list = []
        self._busy_s, self._shut_s, self._trip_s = 0.0, 0.0, float("inf")
        self._first, self._many = 0.0, 0

    def made(self, now: float) -> None:
        """An observation was."""
        self._first, self._many = self._first or now, self._many + 1

    def hz(self, now: float) -> float:
        """How many are made a second: 0 before the second."""
        return (self._many - 1) / max(now - self._first, LEAST_S) if self._many > 1 else 0.0

    def told(self, waits: int, on_line: int, passed: int, busy_s: float, shut_s: float, trip_s: float) -> None:
        """Of the bytes made, `waits` are not on the robot's stream yet, `on_line` are the line's to bring yet, and the
        other end has `passed`. There were some to bring for `busy_s`, and for `shut_s` of that it had no room; a round
        trip takes `trip_s` now, 0 where none was timed yet."""
        self._trip_s = min(self._trip_s, trip_s or float("inf"))
        due = [p for p in self._handed if busy_s - p[0] >= self._trip_s + IN_TIME_S][-1:]
        if shut_s - self._shut_s > SHUT * (busy_s - self._busy_s) or on_line < min(waits, FEW_BYTES):
            self._points = []
        elif due and due[0][1] <= passed:
            self._points = [p for p in self._points if p[0] >= due[0][0]]
        self._busy_s, self._shut_s = busy_s, shut_s
        self._handed = _with(self._handed, busy_s, passed + on_line + waits)
        self._points, self._all = _with(self._points, busy_s, passed), _with(self._all, busy_s, passed)
        if busy_s - self._points[0][0] >= max(START_S, min(TRIPS * trip_s, 0.9 * SECONDS)):
            self.brings = max(_halves(self._points, busy_s)) or self.brings
        if self.brings:
            self.brings = max(self.brings, *((passed - had) / max(START_S, busy_s - at) for at, had in self._all))

    def less(self, than: float, passed: int, once: float) -> float:
        """What the line brings a second, where that is less `than` that much, and was all the while that `once` more
        bytes came: of those that `passed`. 0 else."""
        if not 0 < self.brings < than:
            self._less = None
            return 0.0
        self._less = passed if self._less is None else self._less
        return self.brings if passed - self._less >= once else 0.0


def _with(points: list, at: float, size: int) -> list:
    """`points` and this one, without those older than SECONDS but the last three."""
    return [p for n, p in enumerate(points, 3 - len(points)) if p[0] < at and (n >= 0 or at - p[0] <= SECONDS)] + [
        (at, size)]


def _halves(points: list, now: float) -> tuple[float, float]:
    """The bytes a second of the earlier half of `points` and of the later. 0 and 0 where they are too few or old, or
    the two do not agree: what a buffer on the way took at once, or the moment answers began to come late, is in one."""
    if len(points) < 3 or points[-1][0] - points[0][0] < SPAN_S or now - points[-1][0] > FRESH_S:
        return 0.0, 0.0
    (first, a), (last, c) = points[0], points[-1]
    middle, b = min(points[1:-1], key=lambda p: abs(p[0] - (first + last) / 2))
    before, after = (b - a) / (middle - first), (c - b) / (last - middle)
    return (before, after) if max(before, after) <= STEADY * min(before, after) else (0.0, 0.0)
