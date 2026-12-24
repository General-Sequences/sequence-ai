"""
A robot's cameras on its line: where the connection cannot carry its sequence_ai.Video items and its cameras not
wrapped in one (marked_observe._Picture: as they are by default) as fast as the robot makes them - with
connect(pictures="auto"), the robot's own choice, they are compressed harder, all its cameras alike, never coarser than
their floor (QP 28 for a picture, crf 23 for a Video), and at full quality again once it can; otherwise nothing is
compressed harder and the robot is told, once, what does not keep up and what would (short_words). And, for a policy
that reads each act's newest observation alone, no act waits behind observations that are of no more use: the newest
alone is kept back for it.

In one sentence: each post of observations is counted as it is queued on the robot's stream (went) and as its worker
has it (came) → the line is behind once the oldest on its way has been for longer than the line's round trip and
LATE_S, is not written LATE_S after it was made, or too much is on its way at once (behind, MOST_BYTES) → from then on
a question goes behind each post (GET /ping on the robot's stream, whose answer says the worker took what came before
it), until a second at full quality was kept up with, or LASTS_S where that is a try → the seconds are judged by the
robot's observations (seen): one is late for a policy sent every observation where what is on its way is long and does
not drain, for one that reads the newest alone where LEFT_OUT of them were left out for want of room (direct_observe
keeps the newest back while the line is behind, and leaves out the one it kept before), and for either where one post
alone took the line over WAITS_S, whatever its robot waits for between them → with auto (`adapts`), a line that is
late has the quality lowered (marked_observe's levels: AUTO_LEVELS, codec.marked.floor_levels), by as much as what the
observations come to against what the line carried asks for, each camera going on from a keyframe of its own → one that
has kept up since has it raised, a level at a time: after a few seconds where it has shown that it got better - by how
soon a post that found nothing on its way was its worker's - and otherwise as a try, later (UP_S); one that did not last
is made again half as soon → a quality lowered for SAY_S is said once a connection, with what the observations come to
and what the line carries (words) → a line late where nothing is lowered - no auto, or auto at its last level - is
said once, with what each observation takes to go up and what would keep up (short_words).

WHY asked of the worker, not read off the socket: what is written waits on in the machine's send queue, a modem's or a
proxy's, where it can be left out no more - at 100 KB/s a queue of 500 KB is 5 s of every act - and is written in bursts
that say nothing of the line.
WHY not asked of a line that keeps up, but for its first post: an act's answer within a round trip of another small one
waits, in the tunnel in front of a worker, till the robot acknowledged that one (worker_stream).
WHY a round trip is taken only of a post that found nothing on its way: one behind others measures their queue, and a
bound widened by its own queue widens again.
WHY the video is not encoded before it goes: an H.264 frame is decoded from the one before it, so leaving out one that
was encoded costs a keyframe, 5 to 14 times the bytes of another frame on real cameras - and on a slow line that leaves
out the next. One its encoder never had costs nothing.
WHY nothing is judged while its worker comes up - from a connect that waited out its start (opened's `starting`) until
the worker answered its first act, and what was asked of it meanwhile is answered: a worker that has just started takes
what it is sent as it comes up, not as the line brings it - no post measured, no second judged (its first act, the one
after a connect, is never counted: Policy._note_outside). Judged then, a robot whose camera goes on meanwhile would have
its observations kept back and left out, and its video compressed harder from its first episode on.
"""
from __future__ import annotations

import math
import statistics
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





SAY_SHORT_S = 3.0




JUMP = 3.0






BACKLOG_S = 5.0


class VideoLine:
    """One connection's (module docstring). `levels`: those its video may be compressed at, each with what a frame's bytes
    come to against the first's, full quality, and the seconds between its keyframes (codec.marked.levels).
    `adapts`: whether it moves among them as its line asks (connect(pictures="auto")) - else it stays `at` whatever the
    line, and a line that does not keep up is said (short_words), as is one that does not at the last of them.
    WHY it moves for auto alone: what is compressed harder is what the policy is handed, which is the robot's to
    choose."""

    def __init__(self, levels: Sequence[tuple], clock: Callable[[], float] = time.monotonic, *, adapts: bool = True,
                 at: int = 0) -> None:
        self._levels, self._clock = levels, clock
        self._cv = threading.Condition()

        self._adapts, self._top = adapts, 0 if adapts else at
        self._at = self._top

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



        self._short: Optional[float] = None
        self._short_waits = 0
        self._short_said = False

        self._answer_ages: deque[tuple[float, float]] = deque(maxlen=32)
        self._seens: deque = deque(maxlen=SECONDS)


        self._starting, self._came_up = False, 0


    def opened(self, stream: Any, trip_ms: Optional[float], starting: bool = False) -> None:
        """The robot's `stream`, as it observes and as a post goes: another one's round trip is its own, `trip_ms` as it
        opened until it is measured, and its first post is asked of. None, no other open yet: what the last one showed
        stands till one is - a robot whose network is out is refused what it could not send for as long. `starting`: its
        worker is coming up - the connect that reached it waited out its start, and it has answered no act since (module
        docstring) - or has no room for what it is sent, which says as little of the line."""
        with self._cv:
            if stream is not None and stream is not self._stream:
                self._stream, self._asks_next = stream, True
                self._trips.clear()
                self._rates.clear()
                self._answer_ages.clear()
                self._carries = self._shown = 0.0


                self._went = self._came = 0
                self._questions.clear()
                self._last_asked, self._began = True, None
                self._cv.notify_all()
            if trip_ms is not None and not self._trips:
                self._trip = trip_ms / 1000.0
                self._trips.append(self._trip)
            if self._starting and not starting:
                self._came_up = self._asked
            self._starting = starting

    def _coming_up(self) -> bool:
        """Whether its worker is coming up, or a question asked of it meanwhile is on its way still: what it then takes
        says nothing of the line (under self._cv). Questions are answered in order: the oldest on its way says."""
        return self._starting or (bool(self._questions) and next(iter(self._questions)) <= self._came_up)

    def went(self, size: int, on: Any = None) -> "Optional[Callable[[bool], None]]":
        """A post of `size` bytes goes on the robot's stream, `on`: what the question behind it calls once it is answered
        (True) or cannot be - None where none goes. Nothing is counted of another stream than the last opened, here or
        in came()."""
        with self._cv:
            if on is not None and on is not self._stream:
                return None
            self._went += size
            self._last_asked = False

            return (self._question(0 if self._questions or self._starting else size) if self._asks or self._asks_next
                    else None)

    def came(self, size: int, on: Any = None) -> None:
        """A post of `size` bytes that went `on` the robot's stream is its worker's - or was lost with it, and goes
        again."""
        with self._cv:
            if on is None or on is self._stream:

                self._came = min(self._came + size, self._went)

    def asks_now(self) -> "Optional[Callable[[bool], None]]":
        """went()'s, of a question behind what went already: None where the last of it has one."""
        with self._cv:
            return None if self._last_asked else self._question(0)

    def _question(self, alone: int) -> "Callable[[bool], None]":
        """A question on its way (under self._cv); `alone`: the bytes of the post it goes behind, where that found nothing
        on its way."""

        self._asks_next = self._asks_next and self._starting
        self._last_asked, self._asked = True, self._asked + 1
        number, queued = self._asked, self._clock()
        self._questions[number] = (queued, self._went)

        def said(answered: bool) -> None:
            with self._cv:
                if number not in self._questions:
                    return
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
        written was handed over. From then on a question goes behind each post.
        Too much on its way: more than the line was seen to bring in a round trip and LATE_S - until it was seen to
        bring any (_rates), more than an observation's bytes, MOST_BYTES at most.
        WHY not MOST_BYTES alone: a camera's picture as it is, 61-660 KB, is seconds of a slow line - with 256 KB of
        them gone before the next is kept back, an act on a 60 KB/s line waits seconds behind pictures already on
        their way."""
        now = self._clock()
        with self._cv:
            oldest = next(iter(self._questions.values()), None)
            in_time = min(self._trips, default=0.0) + LATE_S
            one = self._key + self._still + self._rest
            most = in_time * max(self._rates) if self._rates else min(MOST_BYTES, max(one, 1.0))
            late = (since is not None and now - since > LATE_S) or (oldest is not None and (
                now - oldest[0] > in_time or self._went - self._came > most))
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

    def answer_age(self, stream: Any, observed_at: float) -> None:
        """Keep the age of an observation actually used in a recent answer, measured on the robot's clock."""
        with self._cv:
            if stream is self._stream:
                now = self._clock()
                self._answer_ages.append((now, now - observed_at))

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

            fresh = self._coming_up() or (took > 2 * PERIOD_S and self._alone is None)
            if fresh:
                self._late, self._none = [], 0.0
                self._lefts.clear()
                self._seens.clear()
            elif took >= PERIOD_S:
                self._second(now, took, waits, every)
            if fresh or took >= PERIOD_S:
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
        self._seens.append(self._seen)


        alone = self._alone is not None and self._slow > 1 and not self._fits(self._at, self._alone)
        if late or long:
            self._since, self._shown = now, 0.0
            if carried:
                self._carries += (0.3 if self._carries else 1.0) * (carried - self._carries)
        elif not alone:


            self._short = None
        lowered = self._at > self._top
        if self._try is not None and now - self._tried >= LASTS_S:
            self._try, self._up_s = None, self._up_s if lowered else list(UP_S)
        shown = lowered and self._shown >= BETTER * self._carries and self._fits(self._at - 1, self._shown)
        again, once = len(self._late) > 1, self._trip <= RAMP_S
        if alone or (late and (again or (once and waits > FAR_S * carried) if every else
                               again and sum(self._lefts) >= LEFT_OUT * SECONDS * self._seen)):
            carries = self._alone if alone else sum(self._late[-2:]) / len(self._late[-2:])
            self._since, self._shown = now, 0.0
            if not self._fits(self._at, carries):
                self._carries = carries
                if not (self._adapts and self._lower(now, every)):

                    self._short, self._short_waits = self._short or now, waits
        elif self._adapts and lowered and now - self._since >= self._up_s[shown] and not self._jumps():
            self._raise(now, shown)
        elif not (late or long or lowered) and self._alone is None and self._try is None:

            self._asks, self._carries = False, 0.0

    def _raise(self, now: float, shown: bool) -> None:
        """A better quality tried, a level at a time (under self._cv): `shown`, where the line has shown it carries
        it."""
        self._to(self._at - 1)
        self._since, self._tried, self._try = now, now, shown
        self._lowered = self._lowered if self._at > self._top else None

    def _jumps(self) -> bool:
        """Whether the better level is the best, JUMP times or more the bytes of this one (under self._cv): tried only
        as an episode begins."""
        return self._at - 1 == self._top and self._levels[self._top][1] >= JUMP * self._levels[self._at][1]

    def episode_begins(self) -> None:
        """An episode's first observation is about to be encoded (marked_observe.Marked.encode): where the line has kept
        up as long as a better quality waits (UP_S), the step to the best that is JUMP times the bytes is taken now, so
        the episode goes at it from its first - the one step auto never takes in the middle of an episode."""
        now = self._clock()
        with self._cv:
            lowered = self._at > self._top
            shown = lowered and self._shown >= BETTER * self._carries and self._fits(self._at - 1, self._shown)
            if self._adapts and lowered and self._jumps() and now - self._since >= self._up_s[shown]:
                self._raise(now, shown)

    def _lower(self, now: float, every: bool = True) -> bool:
        """The quality lowered to the level whose video fits what the line carried, by one at least (under self._cv) - with
        no room to spare after a try that did not last: the level it was made at had been kept up with; nor, for a policy
        that reads the newest alone (`every` False), from full quality: its line was idle between its posts, each sent
        once the one before it came, so it carries more than it was seen to. As it is where the lowest would not save
        LEFT_OUT of what the observations come to: depth maps beside it, or the lowest already. Whether it was lowered.
        WHY not from full quality alone with none spare for one sent every observation: its line is full, what it was
        seen to carry is what it carries."""
        to, last, share = self._at, len(self._levels) - 1, SHARE
        if self._makes(last) > (1 - LEFT_OUT) * self._makes(to):
            return False
        if self._try is not None:
            self._up_s[self._try], self._try, share = min(UP_MOST_S, 2 * self._up_s[self._try]), None, 1.0
        if not every and self._at == self._top:
            share = 1.0
        while to < last and (to == self._at or not self._fits(to, self._carries, share)):
            to += 1
        if to == self._at:
            return False
        self._lowered = now if self._lowered is None else self._lowered
        self._to(to)
        self._late = []
        self._lefts.clear()
        self._seens.clear()
        return True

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


    def words(self, every: bool, names: Sequence[str], *, pictures: bool = True) -> Optional[str]:
        """What the robot is told once auto has compressed its cameras harder for SAY_S, once a connection: what its
        observations come to - or its largest, where one alone takes the line too long -, what its line carries, and how
        hard they go - `names`, what each level is called ("as it is", "QP 17", "crf 23"); `pictures`: a line of camera
        pictures, else of video. None before, and after. At its last level, what still does not keep up is said by
        short_words."""
        with self._cv:
            if self._said or self._lowered is None or self._clock() - self._lowered < SAY_S or not self._carries:
                return None
            self._said = True
            all_, carries = self._makes(self._top), self._carries
            largest = (self._key + self._still) * self._levels[self._top][1] / self._levels[self._at][1] + self._rest
            now_name, full_name = names[self._at], names[self._top]
        if all_ > carries:
            said = (f"observations take {_kb(all_)} a second sent {_sent(full_name)} and its connection carries "
                    f"{_kb(carries)}")
        else:
            said = (f"largest observation is {_kb(largest)} sent {_sent(full_name)} and its connection carries "
                    f"{_kb(carries)} a second")
        what = "its camera pictures go" if pictures else "its video goes"
        return (f'this robot\'s {said}, so {what} {_sent(now_name)}, as connect(pictures="auto") chose, until the '
                "connection carries more")

    def backlog_words(self, waits: int, cameras: int, names: Sequence[str], most_s: float = BACKLOG_S, *,
                      auto: bool = False) -> Optional[str]:
        """For a policy sent every observation: the words observe() refuses the observation it was handed with
        (Unavailable, direct_observe._hand_over), where what waits to go up - `waits` bytes not on the robot's stream
        yet, and those on their way - would take past `most_s` to go at what the line was seen to carry as it did not
        keep up (_carries): how long, how much, what its `cameras` make and what would keep up. None where it would take
        no longer, or the line was never seen to carry less than was made - a connection just made, with nothing
        measured. `names`: what each level is called (short_words). BACKLOG_S says why."""
        with self._cv:
            rate = self._carries
            if not rate:
                return None
            backlog = waits + max(0, self._went - self._came)
            took = backlog / rate
            if took <= most_s:
                return None
            hz, at, last = self._hz, self._at, len(self._levels) - 1
            makes = self._makes(at) if hz else 0.0
            camera = (makes - self._rest * hz) / hz / max(cameras, 1) if hz else 0.0
        return _backlog_said(took, backlog, rate, cameras, camera, hz, makes, _sent(names[at]), most_s,
                             names[last] if auto else None, at == last)

    def short_words(self, every: bool, cameras: int, names: Sequence[str], *, auto: bool,
                    pictures: bool = True) -> Optional[str]:
        """What the robot is told once a connection where what its cameras make does not fit its line and nothing is
        compressed harder for it - it chose its pictures as they are or as keyframes, or auto is at its last level
        (_short): `cameras` an observation (pictures and Videos), how many bytes each, how many a second, what they come
        to and what its line carried; what that costs its acts - for a policy that reads the newest alone, how long each
        observation takes to go up and how many were left out; for one sent every observation, how long what waits to
        go takes. The age of observations used in recent answers is measured separately. What would keep up: the first of auto's
        levels its line carries (_fits), its bytes an estimate (the levels' ratios), and how auto is turned on - or, at
        auto's last, smaller pictures or fewer a second. `names`: what each level is called; `pictures`: a line of
        camera pictures, else of video. None before, after, and where nothing is late enough to say: a policy that reads
        the newest alone whose each observation goes up within LATE_S, the most an act waits for observations before its
        own on a line that keeps up.
        WHY said, never answered by compressing harder: a lossy picture is the robot's choice, and what it chose is
        what its policy is handed; WHY these numbers: what a developer needs to choose.
        WHY judged as the line judges lowering - two late seconds one after another, a stall alone never, nothing while
        its worker comes up - and not said where each goes up within LATE_S: a warning that says what is not so is
        taken out whole."""
        with self._cv:
            if (self._short_said or self._short is None or self._clock() - self._short < SAY_SHORT_S or not
            self._carries
                    or not self._hz):
                return None
            hz, carries, at, last = self._hz, self._carries, self._at, len(self._levels) - 1
            makes = self._makes(at)
            each = makes / hz
            camera = (makes - self._rest * hz) / hz / max(cameras, 1)
            up_s = each / carries
            if not every and up_s <= LATE_S:
                return None
            self._short_said = True
            waits_s, left, seen = self._short_waits / carries, sum(self._lefts), sum(self._seens)

            since = self._clock() - 30.0
            ages = sorted(age for at_s, age in self._answer_ages if at_s >= since)
            fit = next((i for i in range(at + 1, last + 1) if self._fits(i, carries)), None)
            fits_each = self._makes(fit) / hz if fit is not None else None
            least = self._makes(last)
        what = "camera pictures take" if pictures else "video takes"
        said = (f"this robot's {what} more than its connection carries: {cameras} camera{'' if cameras == 1 else 's'} "
                f"an observation, {_kb(camera)} each sent {_sent(names[at])}, {_each_second(hz)} observations a "
                f"second, come to {_kb(makes)} a second, and its connection carried {_kb(carries)} a second")
        if every:
            said += (". Its policy reads every observation, so none is left out: each act waits for those before it to "
                     "go up. At the measured upload rate, "
                     f"the queued observations would take about {waits_s:.1f} s to go up")
        else:
            said += (f". Each observation takes about {up_s:.2f} s to go up at that rate"
                     + (f"; {left} of the last {seen} were left out" if left else ""))
        if ages:


            high = (f"90th percentile {ages[math.ceil(0.9 * len(ages)) - 1]:.2f} s" if len(ages) >= 10
                    else f"the oldest of {len(ages)}, {ages[-1]:.2f} s")
            said += (f". When recent act() answers arrived, the observations they used were typically "
                     f"{statistics.median(ages):.2f} s old ({high})")
        if auto and at == last:
            return (f'{said}. They go {_sent(names[last])}, as hard as connect(pictures="auto") compresses them: '
                    "smaller pictures, or fewer a second, would keep up")
        if auto:
            return (f"{said}. What goes beside the cameras is most of it, so compressing them harder would not keep "
                    "up: smaller observations, or fewer a second, would")
        if fit is not None:
            most = "" if fit == last else f" - and never coarser than {names[last]}"
            return (f'{said}. connect(..., pictures="auto") sends them {_sent(names[fit])} where the connection asks '
                    f"for it: {_kb(fits_each)} an observation, an estimate, which it carries{most}. Or send smaller "
                    "pictures, or fewer a second")
        return (f'{said}. Even {_sent(names[last])}, as hard as connect(pictures="auto") compresses them, they '
                f"would come to {_kb(least)} a second, an estimate: smaller pictures, or fewer a second, would keep up")


def _backlog_said(took: float, backlog: float, rate: float, cameras: int, camera: float, hz: float, makes: float,
                  how: str, most_s: float, floor: Optional[str], at_floor: bool) -> str:
    """backlog_words' words: what waits and how long it takes, what the cameras make, and what would keep up - auto
    where it is not on; where it is (`floor` its last level's name), that it compresses them harder as it can, or, at
    its floor (`at_floor`), that smaller pictures or fewer a second would."""
    said = (f"observe(): this observation is not sent - its policy reads every observation, and those not up yet would "
            f"take about {took:.1f} s to go at what this robot's connection carried, {_kb(rate)} a second: "
            f"{_kb(backlog)} of them. Its {cameras} camera{'' if cameras == 1 else 's'} make {_kb(camera)} a picture "
            f"sent {how}, {_each_second(hz)} observations a second, {_kb(makes)} a second; past {most_s:.0f} s none "
            "of its acts would be answered")
    if floor is not None and at_floor:
        return (f'{said}. They go at {floor}, as hard as connect(pictures="auto") compresses them: smaller pictures, '
                "or fewer a second, would keep up")
    if floor is not None:
        return (f'{said}. connect(pictures="auto") compresses them harder as the connection asks for it, to {floor} at '
                "most; smaller pictures, or fewer a second, would keep up sooner")
    return (f'{said}. connect(..., pictures="auto") sends them as keyframes where the connection asks for it, never '
            "coarser than QP 28; or send smaller pictures, or fewer a second")


def _sent(name: str) -> str:
    """How a level called `name` is sent, in words: "as they are", else "at QP 17", "at crf 23"."""
    return name if name.startswith("as ") else f"at {name}"


def _kb(size: float) -> str:
    """`size` bytes in words: "about 225 KB", a tenth of a KB below 10 ("about 4.2 KB") - never "about 0 KB"."""
    return f"about {size / 1000:,.0f} KB" if size >= 9_950 else f"about {size / 1000:.1f} KB"


def _each_second(hz: float) -> str:
    """How many a second, in words: "15", a tenth below 10 ("0.4") - never "0"."""
    return f"{hz:.0f}" if hz >= 9.95 else f"{hz:.1f}"
