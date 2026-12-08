"""
A robot's video fitted to its line: where the connection cannot carry its sequence_ai.Video items - and its cameras not
wrapped in one, each picture a video keyframe of its own (marked_observe._Picture) - as fast as the robot makes them,
they are compressed harder, all its cameras alike, and at full quality again once it can; and, for a policy that reads
each act's newest observation alone, no act waits behind observations that are of no more use.

In one sentence: each post of observations is counted as it is queued on the robot's stream (went) and as its worker
has it (came) → the line is behind once the oldest on its way has been for longer than the line's round trip and
LATE_S, is not written LATE_S after it was made, or too much is on its way at once (behind, MOST_BYTES) → from then on
a question goes behind each post (GET /ping on the robot's stream, whose answer says the worker took what came before
it), until a second at full quality was kept up with, or LASTS_S where that is a try → the seconds are judged by the
robot's observations (seen): one is late for a policy sent every observation where what is on its way is long and does
not drain, for one that reads the newest alone where LEFT_OUT of them were left out for want of room (direct_observe
keeps the newest back while the line is behind, and leaves out the one it kept before), and for either where one post
alone took the line over WAITS_S, whatever its robot waits for between them → a line that is late has the quality
lowered (codec.marked.levels), by as much as what the observations come to against what the line carried asks for, each
camera going on from a keyframe of its own → one that has kept up since has it raised, a level at a time: after a few
seconds where it has shown that it got better - by how soon a post that found nothing on its way was its worker's - and
otherwise as a try, later (UP_S); one that did not last is made again half as soon → a quality lowered for SAY_S is
said once a connection, with what the observations come to and what the line carries (words).

WHY asked of the worker, not read off the socket: what is written waits on in the machine's send queue, a modem's or a
proxy's, where it can be left out no more - at 100 KB/s a queue of 500 KB is 5 s of every act - and is written in bursts
that say nothing of the line.

WHY not asked of a line that keeps up, but for its first post: an act's answer within a round trip of another small one
waits, in the tunnel in front of a worker, till the robot acknowledged that one. {worker_stream, "WHY no answer to a post
that went well"}
WHY a round trip is taken only of a post that found nothing on its way: one behind others measures their queue, and a
bound widened by its own queue widens again.
WHY the video is not encoded before it goes: an H.264 frame is decoded from the one before it, so leaving out one that
was encoded costs a keyframe, 5 to 14 times the bytes of another frame on real cameras - and on a slow line that leaves
out the next. One its encoder never had costs nothing.


"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from typing import Any, Callable, Optional, Sequence



LATE_S = 0.15



MOST_BYTES = 256 * 1024




PERIOD_S, LEFT_OUT, SECONDS = 1.0, 0.2, 3






WAITS_S, DRAINS, FAR_S, RAMP_S = 0.5, 0.1, 2.0, 0.1

SHARE = 0.8






UP_S, BETTER, LASTS_S, UP_MOST_S = (15.0, 5.0), 1.5, 30.0, 120.0


LEAST_S = 0.05

SAY_S = 8.0


class VideoLine:
    """One connection's (module docstring). `levels`: those its video may be compressed at, each with what a frame's bytes
    come to against the first's, full quality, and the seconds between its keyframes (codec.marked.levels)."""

    def __init__(self, levels: Sequence[tuple], clock: Callable[[], float] = time.monotonic) -> None:
        self._levels, self._clock = levels, clock
        self._cv = threading.Condition()
        self._at = 0

        self._stream: Any = None
        self._went = self._came = 0

        self._asks, self._asks_next = False, True

        self._questions: "OrderedDict[int, tuple]" = OrderedDict()
        self._asked, self._last_asked = 0, True



        self._trips: deque = deque(maxlen=16)
        self._rates: deque = deque(maxlen=16)
        self._trip = 0.0


        self._began: Optional[float] = None
        self._seen = self._left = self._had = self._waited = 0
        self._none = 0.0

        self._late: list = []
        self._lefts: deque = deque(maxlen=SECONDS)


        self._key = self._other = self._rest = self._hz = 0.0


        self._still = 0.0


        self._alone, self._slow = None, 0
        self._carries = 0.0
        self._shown = 0.0


        self._since, self._up_s, self._tried, self._try = clock(), list(UP_S), 0.0, None
        self._lowered: Optional[float] = None
        self._said = False


    def opened(self, stream: Any, trip_ms: Optional[float]) -> None:
        """The robot's `stream`, as it observes: another one's round trip is its own, `trip_ms` as it opened until it is
        measured, and its first post is asked of."""
        with self._cv:
            if stream is not self._stream:
                self._stream, self._asks_next = stream, True
                self._trips.clear()
                self._rates.clear()
            if trip_ms is not None and not self._trips:
                self._trip = trip_ms / 1000.0
                self._trips.append(self._trip)

    def went(self, size: int) -> "Optional[Callable[[bool], None]]":
        """A post of `size` bytes was queued on the robot's stream: what the question behind it calls once it is answered
        (True) or cannot be - None where none goes."""
        with self._cv:
            self._went += size
            self._last_asked = False
            return self._question(0 if self._questions else size) if self._asks or self._asks_next else None

    def came(self, size: int) -> None:
        """A post of `size` bytes that went is its worker's - or was lost with its stream, and goes again."""
        with self._cv:
            self._came += size

    def asks_now(self) -> "Optional[Callable[[bool], None]]":
        """went()'s, of a question behind what went already: None where the last of it has one."""
        with self._cv:
            return None if self._last_asked else self._question(0)

    def _question(self, alone: int) -> "Callable[[bool], None]":
        """A question on its way (under self._cv); `alone`: the bytes of the post it goes behind, where that found nothing
        on its way."""
        self._asks_next, self._last_asked, self._asked = False, True, self._asked + 1
        number, queued = self._asked, self._clock()
        self._questions[number] = (queued, self._went)

        def said(answered: bool) -> None:
            with self._cv:
                for n in [n for n in self._questions if n <= number]:
                    del self._questions[n]
                if answered and alone:
                    took = self._clock() - queued
                    self._trips.append(took)
                    self._trip = min(self._trip, took)
                    took -= self._trip
                    rate = alone / max(took, LEAST_S)
                    self._rates.append(rate)
                    self._shown = max(self._shown, rate)
                    self._asks = self._asks or took > LATE_S
                    if took > WAITS_S:
                        self._alone, self._slow = rate, self._slow + 1
                    elif self._fits(self._at, rate):
                        self._slow = 0
                self._cv.notify_all()
        return said

    def behind(self, since: Optional[float]) -> bool:
        """Whether the line is behind as an observation is made (module docstring); `since`: when the oldest not yet
        written was handed over. From then on a question goes behind each post."""
        now = self._clock()
        with self._cv:
            oldest = next(iter(self._questions.values()), None)
            in_time = min(self._trips, default=0.0) + LATE_S
            late = (since is not None and now - since > LATE_S) or (oldest is not None and (
                now - oldest[0] > in_time
                or self._went - self._came > max(MOST_BYTES, in_time * max(self._rates, default=0.0))))
            self._asks = self._asks or late
            return late

    def acted(self, waited_s: float) -> None:
        """An act was answered after `waited_s` that neither its policy nor its place among others took: past a round trip
        and LATE_S, it may have waited for the line, so a question goes behind the next post - and past WAITS_S, it counts
        as one post that took as long alone. A robot that waits for each act before it observes again has nothing on its
        way as it does, for behind() to find."""
        with self._cv:
            late = waited_s - min(self._trips, default=0.0)
            if late > LATE_S and not self._last_asked:
                self._asks_next, self._slow = True, max(self._slow, int(late > WAITS_S))

    def clear(self, timeout_s: float) -> bool:
        """Wait until no question is on its way, `timeout_s` at most."""
        with self._cv:
            return self._cv.wait_for(lambda: not self._questions, timeout_s)


    def seen(self, waits: int, every: bool) -> None:
        """The robot made an observation with video: `waits`, the bytes of those before it not queued on its stream yet;
        `every`: whether its policy is sent every one of them."""
        now = self._clock()
        with self._cv:
            waits += self._went - self._came
            took = now - self._began if self._began is not None else 2 * PERIOD_S + 1.0
            if took > 2 * PERIOD_S and self._alone is None:
                self._late, self._none = [], 0.0
                self._lefts.clear()
            elif took >= PERIOD_S:
                self._second(now, took, waits, every)
            if took >= PERIOD_S:
                self._began, self._seen, self._left, self._had, self._waited = now, 0, 0, self._came, waits
                self._alone = None
            self._seen += 1

    def _second(self, now: float, took: float, waits: int, every: bool) -> None:
        """A second is over (under self._cv): late, or kept up with."""
        carried, self._hz = self._came - self._had, self._seen / took
        self._none += took
        if carried:
            carried, self._none = carried / self._none, 0.0
        elif self._questions:


            queued, went = next(iter(self._questions.values()))
            carried = max(0, went - self._came) / max(now - queued - self._trip, LEAST_S)

        long = every and self._asks and waits > WAITS_S * carried
        late = (long and waits > self._waited - DRAINS * carried * took) if every else (
            self._left >= LEFT_OUT * self._seen)
        self._late = [*self._late, carried] if late else []
        self._lefts.append(self._left)
        if late or long:
            self._since, self._shown = now, 0.0
            if carried:
                self._carries += (0.3 if self._carries else 1.0) * (carried - self._carries)
        if self._try is not None and now - self._tried >= LASTS_S:
            self._try, self._up_s = None, self._up_s if self._at else list(UP_S)
        shown = self._at > 0 and self._shown >= BETTER * self._carries and self._fits(self._at - 1, self._shown)
        again, once = len(self._late) > 1, self._trip <= RAMP_S
        alone = self._alone is not None and self._slow > 1 and not self._fits(self._at, self._alone)
        if alone or (late and (again or (once and waits > FAR_S * carried) if every else
                               again and sum(self._lefts) >= LEFT_OUT * SECONDS * self._seen)):
            carries = self._alone if alone else sum(self._late[-2:]) / len(self._late[-2:])
            self._since, self._shown = now, 0.0
            if not self._fits(self._at, carries):
                self._carries = carries
                self._lower(now)
        elif self._at and now - self._since >= self._up_s[shown]:
            self._to(self._at - 1)
            self._since, self._tried, self._try = now, now, shown
            self._lowered = self._lowered if self._at else None
        elif not (late or long or self._at) and self._alone is None and self._try is None:
            self._asks = False

    def _lower(self, now: float) -> None:
        """The quality lowered to the level whose video fits what the line carried, by one at least (under self._cv) - with
        no room to spare after a try that did not last: the level it was made at had been kept up with. As it is where the
        lowest would not save LEFT_OUT of what the observations come to: depth maps beside it, or the lowest already."""
        to, last, share = self._at, len(self._levels) - 1, SHARE
        if self._makes(last) > (1 - LEFT_OUT) * self._makes(to):
            return
        if self._try is not None:
            self._up_s[self._try], self._try, share = min(UP_MOST_S, 2 * self._up_s[self._try]), None, 1.0
        while to < last and (to == self._at or not self._fits(to, self._carries, share)):
            to += 1
        if to != self._at:
            self._lowered = now if self._lowered is None else self._lowered
            self._to(to)
            self._late = []
            self._lefts.clear()

    def _to(self, to: int) -> None:
        """The video at the level `to` from here on (under self._cv)."""
        less = self._levels[to][1] / self._levels[self._at][1]
        self._at, self._key, self._other, self._slow = to, self._key * less, self._other * less, 0
        self._still *= less

    @property
    def level(self) -> int:
        """How hard the connection's video is compressed now (codec.marked.Encoder.level)."""
        return self._levels[self._at][0]

    def _makes(self, at: int) -> float:
        """What the observations come to at the level `at`, in bytes a second, were each of them sent: those of keyframes,
        as often as they come there, the others, and what goes beside the video (under self._cv)."""
        _, size, every_s = self._levels[at]
        keys = min(self._hz, 1.0 / every_s)

        video = (self._key * keys + self._other * (self._hz - keys) + self._still * self._hz) * size \
            / self._levels[self._at][1]
        return video + self._rest * self._hz

    def _fits(self, at: int, rate: float, share: float = SHARE) -> bool:
        """Whether a line of `rate` bytes a second carries the observations at the level `at`, in `share` of it (under
        self._cv)."""
        key = (self._key + self._still) * self._levels[at][1] / self._levels[self._at][1] + self._rest
        return self._makes(at) <= share * rate and key <= WAITS_S * rate

    def made(self, size: int, key: bool, rest: int = 0, stills: int = 0) -> None:
        """An observation with video goes, `size` bytes of it - all keyframes, `key` -, `stills` of its pictures that go
        each as a keyframe of its own, and `rest` of anything else."""
        with self._cv:
            if key:
                self._key = float(size)
            else:
                self._other = 0.8 * self._other + 0.2 * size if self._other else float(size)
            self._rest = 0.8 * self._rest + 0.2 * rest if self._rest else float(rest)
            self._still = 0.8 * self._still + 0.2 * stills if self._still else float(stills)

    def left_out(self) -> None:
        """An observation with video was left out for want of room."""
        with self._cv:
            self._left += 1


    def words(self, every: bool, crf: Optional[int], full: int) -> Optional[str]:
        """What the robot is told once its quality has been lowered for SAY_S, once a connection: what its observations
        come to - or its largest, where one alone takes the line too long -, what its line carries, and the quality its
        video goes at - `crf`, `full` the full one's. None before, and after."""
        with self._cv:
            if self._said or self._lowered is None or self._clock() - self._lowered < SAY_S or not self._carries:
                return None
            self._said = True
            all_, makes, carries = self._makes(0), self._makes(self._at), self._carries
            largest = (self._key + self._still) * self._levels[0][1] / self._levels[self._at][1] + self._rest
            last = self._at == len(self._levels) - 1
        if all_ > carries:
            said = f"observations take {_kb(all_)} a second at full quality and its connection carries {_kb(carries)}"
        else:
            said = (f"largest observation is {_kb(largest)} at full quality and its connection carries {_kb(carries)} a "
                    "second")
        said = (f"this robot's {said}, so its video is sent compressed harder, at crf {crf} (full quality: {full}), until "
                "the connection carries more")
        if not last or makes <= carries:
            return said
        if every:
            return (f"{said}. That is as hard as it is compressed, and still {_kb(makes)} a second, so act() waits for "
                    "the observations not sent yet: smaller pictures, or fewer a second, would keep up")
        return f"{said}; where that is still too much, the newest observation goes and those before it are left out"


def _kb(size: float) -> str:
    return f"about {size / 1000:,.0f} KB"
