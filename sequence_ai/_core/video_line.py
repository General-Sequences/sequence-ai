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
observations come to against what the line carried asks for, each camera going on from a keyframe of its own → so has
one an act waits on while an observation takes seconds to go up, by what came of it so far: from the first one on, with
nothing answered yet (look), and an act refused as its picture got too old on the way says so (up) → one that
has kept up since has it raised, a level at a time: after a few seconds where it has shown that it got better - by how
soon a post that found nothing on its way was its worker's - and otherwise as a try, later (UP_S); one that did not last
is made again half as soon → a quality lowered for SAY_S is said once a connection, with what the observations come to
and what the line carries (words) → a line late where nothing is lowered - no auto, or auto at its last level - is
said once, with what each observation takes to go up and what would keep up (short_words) → what the line carries is
said, and an observation refused by it, only as measured (line_measure): answers held on their way are no slow line.

WHY asked of the worker, not read off the socket: what is written waits on in the machine's send queue, a modem's or a
proxy's, where it can be left out no more - at 100 KB/s a queue of 500 KB is 5 s of every act - and is written in bursts
that say nothing of the line.
WHY look() goes by what came of an observation still on its way: where one takes past five seconds, no question behind
it is answered while its act still waits, and the robot would hear for as long that its server may be computing.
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
its observations kept back and left out, and its video compressed harder from its first episode on. But for what waits
for a policy sent every observation, refused by what the robot's kernel says that the line brings (line_measure.Start):
its first act would wait for all that was made till then, a minute of it on a line that brings half of what is made.
"""
from __future__ import annotations

import math
import statistics
import threading
import time
from collections import OrderedDict, deque
from typing import Any, Callable, Optional, Sequence

from sequence_ai._core.line_measure import Ahead, Flow, Start
from sequence_ai._core.worker_stream import MEASURED_BYTES, MEASURED_MOST, PIECE_BYTES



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


NOT_SENT = "this observation is not sent - its policy reads every observation"





HELD_SHARE = 0.5





HELD_S = 1.0




KNOWN_S = 0.5


LATER_S = 2.0



ANY_S = 1.25





MEASURES_S = 2.0



LOOK_S, PIECES, GAP_S, GAPS, GROWS, ONCE_S = 2.0, 6, 0.4, 4, 1.5, 0.01


TAKES = 1.5


IDLE_S, SOONER = 30.0, 3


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

        self._posted: deque = deque()




        self._made = self._last = (0, 0, self._at)
        self._going: Optional[tuple] = None
        self._up: Optional[tuple] = None


        self._how: Optional[tuple] = None
        self._measured_at, self._measured = -math.inf, 0

        self._asks, self._asks_next = False, True

        self._questions: "OrderedDict[int, tuple]" = OrderedDict()
        self._asked, self._last_asked = 0, True



        self._trips: deque = deque(maxlen=16)
        self._rates: deque = deque(maxlen=16)
        self._trip = 0.0



        self._began: Optional[float] = None
        self._seen = self._left = self._had = self._waited = 0
        self._none, self._pace = 0.0, None


        self._late: list = []
        self._lefts: deque = deque(maxlen=SECONDS)


        self._key = self._other = self._rest = self._hz = 0.0


        self._still = 0.0

        self._as_is = 1.0


        self._alone, self._slow = None, 0
        self._carries = 0.0
        self._shown = 0.0
        self._sooner = 0


        self._since, self._up_s, self._tried, self._try = clock(), list(UP_S), 0.0, None
        self._lowered: Optional[float] = None
        self._said = False



        self._short: Optional[float] = None
        self._short_waits = 0
        self._short_said = False

        self._answer_ages: deque[tuple[float, float]] = deque(maxlen=32)
        self._seens: deque = deque(maxlen=SECONDS)




        self._ahead: Optional[Ahead] = None
        self._posts: deque = deque(maxlen=SECONDS)
        self._flow, self._flowed, self._came_at, self._late_s = Flow(), 0.0, 0.0, 0.0


        self._full = 0

        self._less_at = 0.0


        self._held = 0.0

        self._was = (0, self._at)



        self._starting, self._came_up = False, 0
        self._start: Optional[Start] = Start()
        self._any = Start()


    def opened(self, stream: Any, trip_ms: Optional[float], starting: bool = False) -> None:
        """The robot's `stream`, as it observes and as a post goes: another one's round trip is its own, `trip_ms` as it
        opened until it is measured, and its first post is asked of. None, no other open yet: what the last one showed
        stands till one is. `starting`: its worker is coming up - the connect that reached it waited out its start, and it
        has answered no act since (module docstring) - or has no room for what it is sent, or nothing passes, the network
        out: either says as little of the line."""
        with self._cv:
            if stream is not None and stream is not self._stream:
                self._stream, self._asks_next = stream, True
                self._trips.clear()
                self._rates.clear()
                self._answer_ages.clear()
                self._carries, self._shown, self._sooner = 0.0, 0.0, 0


                self._went = self._came = 0
                self._questions.clear()
                self._last_asked, self._began, self._pace = True, None, None
                self._posts.clear()
                self._posted.clear()
                self._was = (0, self._at)
                self._ahead, self._flow, self._flowed, self._late_s, self._full = None, Flow(), 0.0, 0.0, 0
                self._going = self._up = self._how = None
                self._start, self._any = Start(), Start()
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

    def asks_first(self) -> "tuple[Callable[[bool], None], ...]":
        """went()'s, of the two questions ahead of the post that goes next (line_measure.Ahead): none where nothing came
        late so far, none goes behind the post, or something is on its way that their answers would wait for; nor once
        what they are for was said, or enough were measured - each answer more is one more that a stall can hold up."""
        with self._cv:
            self._ahead = None
            late = self._slow or self._late or self._left or any(self._lefts)
            said = self._said if self._adapts and self._at < len(self._levels) - 1 else self._short_said
            if (said or self._flowed or len(self._posts) == SECONDS or not late
                    or not (self._asks or self._asks_next) or self._starting or self._questions
                    or self._went != self._came):
                return ()
            ahead = self._ahead = Ahead(self._clock())

        def came(answered: bool) -> None:
            with self._cv:
                if answered:
                    ahead.answered(self._clock())
        return came, came

    def went(self, size: int, on: Any = None) -> "Optional[Callable[[bool], None]]":
        """A post of `size` bytes goes on the robot's stream, `on`: what the question behind it calls once it is answered
        (True) or cannot be - None where none goes. Nothing is counted of another stream than the last opened, here or
        in came()."""
        with self._cv:
            if on is not None and on is not self._stream:
                return None
            self._went += size

            one, of_cameras, at = self._made
            self._last, self._last_asked = (min(one, size), min(of_cameras, size), at), False

            ahead, self._ahead, queued, stream = self._ahead, None, self._clock(), self._stream
            if (self._asks or self._asks_next) and hasattr(self._stream, "measures"):
                if queued - self._measured_at >= MEASURES_S:
                    self._measured_at, self._measured = queued, 0
                if not self._measured or self._measured + size <= MEASURED_MOST:
                    self._stream.measures = True
                    self._measured += size
            self._posted.append((queued, self._went))
            said = (self._question(0 if self._questions or self._starting else size, ahead, size)
                    if self._asks or self._asks_next else None)
        if said is None or ahead is None:
            return said

        def measured(answered: bool) -> None:
            with self._cv:
                now = self._clock()
                rate = ahead.rate(size, now, self._trip) if answered else 0.0

                if self._stream is stream and (rate or answered and now - queued > self._trip + LATE_S):
                    self._posts.append(rate)
            said(answered)
        return measured

    def came(self, size: int, on: Any = None) -> None:
        """A post of `size` bytes that went `on` the robot's stream is its worker's - or was lost with it, and goes
        again."""
        with self._cv:
            if on is not None and on is not self._stream:
                return

            self._came, self._came_at = min(self._came + size, self._went), self._clock()
            while len(self._posted) > 1 and self._posted[0][1] < self._came:
                self._posted.popleft()
            late = bool(self._posted) and self._came_at - self._posted[0][0] > self._trip + LATE_S
            self._flow.came_by(self._came_at, self._came, late)

    def asks_now(self) -> "Optional[Callable[[bool], None]]":
        """went()'s, of a question behind what went already: None where the last of it has one."""
        with self._cv:
            return None if self._last_asked else self._question(0)

    def _question(self, alone: int, ahead: Optional[Ahead] = None, size: int = 0) -> "Callable[[bool], None]":
        """A question on its way (under self._cv); `alone`: the bytes of the post it goes behind, where that found nothing
        on its way but the questions `ahead` of it, and `size`, whatever it found."""

        self._asks_next = self._asks_next and self._starting
        self._last_asked, self._asked = True, self._asked + 1
        number, queued = self._asked, self._clock()
        self._questions[number] = (queued, self._went)

        def said(answered: bool) -> None:

            stream = self._stream
            came = (stream.coming() or stream.brought) if hasattr(stream, "brought") else ()
            with self._cv:
                if number not in self._questions:
                    return
                for n in [n for n in self._questions if n <= number]:
                    del self._questions[n]
                how = _how(stream, came) if came else (False, 0.0)
                if any(how) or len(_pieces(came)) >= PIECES:
                    self._how = how
                if answered and self._clock() - queued > LATE_S:
                    self._late_s = self._clock() - queued
                if answered and size:

                    soon = (self._clock() - queued - self._trip) * BETTER * self._carried(True, self._top) < size
                    self._sooner = self._sooner + 1 if soon else 0
                if answered and alone:
                    took = self._clock() - queued
                    if ahead is not None:
                        took = min(took, self._clock() - ahead.second_at + self._trip)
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


            measures = (self._short is not None and not self._short_said and self._went != self._came
                        and not self._flowed and not any(self._posts) and len(self._posts) < SECONDS)
            return late or measures

    def acted(self, waited_s: float) -> None:
        """An act was answered after `waited_s` that neither its policy nor its place among others took: past a round trip
        and LATE_S, it may have waited for the line, so a question goes behind the next post - and past WAITS_S, it counts
        as one post that took as long alone. A robot that waits for each act before it observes again has nothing on its
        way as it does, for behind() to find."""
        with self._cv:
            late = waited_s - min(self._trips, default=0.0)
            if late > LATE_S and not self._last_asked:
                self._asks_next, self._slow = True, max(self._slow, int(late > WAITS_S))

    def look(self, stream: Any, every: bool, waited_s: float, most_s: float = BACKLOG_S) -> None:
        """An act has waited `waited_s`: its line judged by what came so far of the observation on its way on `stream`,
        the robot's (WorkerStream.coming), where that one is measured - and what is left of it to write, and the next
        one, are, once an act waited this long. With auto the quality is lowered now, for the next observation, where
        one takes longer to go up than was looked at. Where one takes past `most_s`, how old it may be, an act refused
        for its picture says why (up); with nothing to lower, it is short once one has taken BACKLOG_S (short_words)."""
        now, came, look_s = self._clock(), stream.coming() if hasattr(stream, "coming") else None, _look_s(most_s)
        if waited_s > look_s and hasattr(stream, "measure"):
            stream.measure()
        with self._cv:
            each = self._key + self._still + self._rest
            if self._going is not None and (not came or self._came >= self._going[-1]):
                if now - self._going[-2] <= most_s:
                    self._up = None
                self._going = None
            if came:
                self._going = self._going or (*self._last, max(came[0][0], self._came_at), self._went)
            rate = _carrying(came, now, look_s)
            if not rate or not each:
                return
            self._how = _how(stream, came)
            sure = _is_line(self._how, rate)
            if self._coming_up() and not sure:
                return
            self._hz = self._hz or rate / each
            self._up = (*self._going[:3], rate, sure, now) if self._going[0] > most_s * rate else None
            never = each > BACKLOG_S * rate
            late = never or self._adapts and each > look_s * rate
            if not (late or self._up):
                return
            self._carries = self._flowed = rate
            self._posts.clear()
            self._since, self._shown, self._sooner = now, 0.0, 0
            if late and not (self._adapts and self._lower(now, every)) and never and now - came[0][0] >= BACKLOG_S:
                self._short = self._short or now - SAY_SHORT_S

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


    def seen(self, waits: int, every: bool, unwritten: int = 0, sent: int = 0, sent_at: float = 0.0) -> None:
        """The robot made an observation with video: `waits`, the bytes of those before it not queued on its stream yet;
        `every`: whether its policy is sent every one of them; `unwritten`: the bytes queued there that its socket has
        had no room for yet, and `sent`: how many it had taken as it took the last piece of them, at `sent_at`."""
        now = self._clock()
        with self._cv:
            waits += self._went - self._came
            if not self._coming_up():
                self._start = None
            elif self._start is not None:
                self._start.made(now)
            self._flow.took_by(sent_at, sent, unwritten > 0)
            took = now - self._began if self._began is not None else 2 * PERIOD_S + 1.0

            fresh = self._coming_up() or (took > 2 * PERIOD_S and self._alone is None)
            if fresh:
                self._late, self._none = [], 0.0
                self._lefts.clear()
                self._seens.clear()
                self._flow = Flow()
            elif took >= PERIOD_S:
                self._second(now, took, waits, every)
                if self._since == now:
                    flows = self._flows(now) if every else self._flow.sent(now)
                    more = self._flow.came(now) > (1 + DRAINS) * self._flowed
                    self._flowed = flows or (0.0 if more else self._flowed)
                else:
                    self._full = 0
                    if self._short is None and self._lowered is None:
                        self._posts.clear()
                        self._flowed = 0.0
            if fresh or took >= PERIOD_S:
                self._began, self._seen, self._left, self._had, self._waited = now, 0, 0, self._came, waits
                self._alone = None
            self._seen += 1

    def _second(self, now: float, took: float, waits: int, every: bool) -> None:
        """A second is over (under self._cv): late, or kept up with.
        What the line carries, one says that brought some. Not the first that did after far longer than it takes between
        two: it was out, or is slower than it was - all that waited over all that time would say a tenth of what it
        carries -, and the next says which. Nor, of a policy sent every observation, one that brought nothing: what waits
        is refused, or the robot told, for what the line was seen to carry alone."""
        carried, self._hz = self._came - self._had, self._seen / took
        self._none = self._none + took if carried or waits else 0.0
        says = bool(carried) or self._pace is None or not every
        if self._pace is not None and self._none > 2 * self._pace + PERIOD_S:
            self._carries, self._shown, self._short, says = 0.0, 0.0, None, False
            if carried:
                self._since, self._late, self._none, self._pace = now, [], 0.0, None
                self._lefts.clear()
                self._seens.clear()
                return
        if carried:
            carried, self._none, self._pace = carried / self._none, 0.0, self._none
        elif self._questions:



            queued, went = next(iter(self._questions.values()))
            carried = max(0, went - self._came) / max(now - max(queued, self._came_at) - self._trip, LEAST_S)
            says = says and carried > 0


        long = every and self._asks and (waits > WAITS_S * carried or self._held > 0)
        late = (long and waits > self._waited - DRAINS * carried * took) if every else (
            self._left >= LEFT_OUT * self._seen)
        self._late = [*self._late, carried if says else None] if late else []
        self._lefts.append(self._left)
        self._seens.append(self._seen)


        alone = self._alone is not None and self._slow > 1 and not self._fits(self._at, self._alone)
        if late or long:
            self._since, self._shown = now, 0.0
            if carried and says:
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
            known = [self._alone] if alone else [rate for rate in self._late[-2:] if rate is not None]
            carries = sum(known) / len(known) if known else 0.0
            self._since, self._shown = now, 0.0
            if not self._fits(self._at, carries):
                if known:
                    self._carries = carries
                if not (self._adapts and self._lower(now, carries, every)) and known:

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
        return self._at - 1 == self._top and self._size(self._top) >= JUMP * self._size(self._at)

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

    def _lower(self, now: float, carries: float, every: bool = True) -> bool:
        """The quality lowered to the level whose video fits what the line `carries`, by one at least (under self._cv) - with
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
        while to < last and (to == self._at or not self._fits(to, carries, share)):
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
        went, before = self._was
        self._was = (self._went, min(before, self._at) if self._came <= went else self._at)
        less = self._size(to) / self._size(self._at)
        self._at, self._key, self._other, self._slow = to, self._key * less, self._other * less, 0
        self._still *= less

    def _size(self, at: int) -> float:
        """What a frame's bytes come to at the level `at` against full quality's (under self._cv). WHY not the levels'
        own number for a picture as it is: they count the others against its bytes by zstd alone (marked_observe
        AUTO_LEVELS), of which its differences are about half, and what it comes to is counted as it goes (made)."""
        return self._levels[at][1] * (self._as_is if at == 0 else 1.0)

    @property
    def carries(self) -> Optional[int]:
        """What the line is measured to carry, or its busy server to read (_sure), in bytes a second, where that is less
        than its cameras make at full quality: the figure words and short_words say. None where it carries them, once it
        has shown that it carries BETTER times that, by one post or by SOONER that came too soon for it - of small
        pictures, as auto may send them, none alone shows it -, where nothing was measured - its answers alone come late
        (_carried) -, and IDLE_S after its robot last observed."""
        with self._cv:
            idle = self._began is None or self._clock() - self._began > IDLE_S
            rate = 0.0 if idle or self._sooner >= SOONER else self._carried(True, self._top)
            return round(rate) if self._shown < BETTER * rate else None

    @property
    def level(self) -> int:
        """How hard the connection's video is compressed now (codec.marked.Encoder.level)."""
        return self._levels[self._at][0]

    def _makes(self, at: int, hz: Optional[float] = None) -> float:
        """What the observations come to at the level `at`, in bytes a second, were each of them sent: those of keyframes,
        as often as they come there, the others, and what goes beside the video (under self._cv). `hz`: how many there
        are a second, as it was last judged else."""
        size, every_s, hz = self._size(at), self._levels[at][2], self._hz if hz is None else hz
        keys = min(hz, 1.0 / every_s)

        video = (self._key * keys + self._other * (hz - keys) + self._still * hz) * size / self._size(self._at)
        return video + self._rest * hz

    def _fits(self, at: int, rate: float, share: float = SHARE) -> bool:
        """Whether a line of `rate` bytes a second carries the observations at the level `at`, in `share` of it (under
        self._cv)."""
        key = (self._key + self._still) * self._size(at) / self._size(self._at) + self._rest
        return self._makes(at) <= share * rate and key <= WAITS_S * rate

    def made(self, size: int, key: bool, rest: int = 0, stills: int = 0, as_is: float = 1.0) -> None:
        """An observation with video goes, `size` bytes of it - all keyframes, `key` -, `stills` of its pictures that go
        each as a keyframe of its own, and `rest` of anything else. `as_is`: what a picture as it is comes to on this
        connection, of its bytes by zstd alone (_size)."""
        with self._cv:
            self._as_is, self._made = as_is, (size + stills + rest, size + stills, self._at)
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


    def _flows(self, now: float) -> float:
        """What the line is measured to carry of posts that go one over another (under self._cv): 0 where nothing was, or
        as much comes as is made, and it is their answers that come late."""
        came, sent = self._flow.came(now), self._flow.sent(now)
        if sent:
            return min(came or sent, sent)
        went, before = self._was
        return came if came < (1 - DRAINS) * self._makes(before if self._came <= went else self._at) else 0.0

    def _carried(self, every: bool, at: int) -> float:
        """What the line was measured to carry as it did not keep up (under self._cv): 0 where nothing was, or it carries
        the observations at the level `at`, and it is their answers that come late."""
        rate = every and self._flowed or (statistics.median_high(self._posts) if self._posts else 0.0) or self._flowed
        return 0.0 if self._fits(at, rate) else rate

    def _sure(self, rate: float) -> bool:
        """Whether `rate`, the bytes a second the line was measured to carry, is the line's (_is_line), and not, or not
        known not to be, what a busy worker reads. True on a stream that does not say how its observations come (under
        self._cv)."""
        return not hasattr(self._stream, "brought") if self._how is None else _is_line(self._how, rate)

    def words(self, every: bool, names: Sequence[str], *, pictures: bool = True) -> Optional[str]:
        """What the robot is told once auto has compressed its cameras harder for SAY_S, once a connection: what its
        observations come to - or its largest, where one alone takes the line too long -, what its line carries, and how
        hard they go - `names`, what each level is called ("as it is", "QP 17", "crf 23"); `pictures`: a line of camera
        pictures, else of video. Where what it carries was not measured in twice as long, how late their answers are.
        None before, and after. At its last level, what still does not keep up is said by short_words."""
        with self._cv:
            carries, late_s = self._carried(every, self._top), self._late_s
            if (self._said or self._lowered is None or not (carries or late_s)
                    or self._clock() - self._lowered < (SAY_S if carries else 2 * SAY_S)):
                return None
            self._said = True
            all_ = self._makes(self._top)
            largest = (self._key + self._still) * self._size(self._top) / self._size(self._at) + self._rest
            now_name, full_name, sure = names[self._at], names[self._top], self._sure(carries)
        what = "its camera pictures go" if pictures else "its video goes"
        if not carries:
            return (f"this robot's observations are answered for about {late_s:.1f} s after they go, so {what} "
                    f'{_sent(now_name)}, as connect(pictures="auto") chose, until that is sooner')
        if all_ > carries:
            said = (f"observations take {_kb(all_)} a second sent {_sent(full_name)} and its {_carries(sure)} "
                    f"{_kb(carries)}")
        else:
            said = (f"largest observation is {_kb(largest)} sent {_sent(full_name)} and its {_carries(sure)} "
                    f"{_kb(carries)} a second")
        return (f'this robot\'s {said}, so {what} {_sent(now_name)}, as connect(pictures="auto") chose, until '
                f"{'the connection carries' if sure else 'either takes'} more")

    def backlog_words(self, waits: int, cameras: int, names: Sequence[str], most_s: float = BACKLOG_S, *,
                      auto: bool = False, held_to: Optional[tuple] = None) -> Optional[str]:
        """For a policy sent every observation: the words observe() refuses the observation it was handed with
        (Unavailable, direct_observe._hand_over), where what waits to go up - `waits` bytes not on the robot's stream
        yet, and those on their way - and this one behind it would take past `most_s` to go at what the line is measured
        to carry (Flow): how long, how much, what its `cameras` make and what would keep up. Where nothing was measured:
        once none was answered for in as long, how long the first of them was not, and from then on where as much waits
        still - one that comes makes room for one, not for `most_s` more. None before, and where nothing waits. `names`:
        what each level is called (short_words). BACKLOG_S says why.
        `held_to`: how old the robot says what an act goes on may be, None where it says nothing, and what its policy
        takes of that (direct_observe.held_to): on a line measured to carry less than is made, what waits may take
        HELD_SHARE of the rest at most, and HELD_S once it is known to be one (LATER_S) - but while auto has a harder
        level to go to: it makes less a second or two later, and none is refused for that. One of its machine's own
        stalls leaves what came before it and after not alike, and nothing measured (Flow): such a line goes by what it
        was last measured to carry, while its answers come late.
        WHY: unmeasured for a second or two, it took seconds of them at once, and no act was answered till they were
        up.
        While its worker comes up: by what the line brings, as the robot's kernel has it, and only where that is less
        than is made (Start) - else what waits does so for its worker, which reads as it comes up -, once that is so for
        KNOWN_S to HELD_SHARE of `most_s` at most, of which the line has that much to bring yet: the rest of what that
        worker has not answered for is there.
        WHY half of it already then: the first act goes behind all that waits, and at `most_s` of it its picture is always
        too old by the trip its answer takes. Not once its robot moves: that goes on answered from such pictures."""
        start, stream = self._start, self._stream
        told = stream.line_has() if start is not None and hasattr(stream, "line_has") else None
        with self._cv:
            now, oldest = self._clock(), next(iter(self._questions.values()), None)
            rate, backlog = self._flows(now), waits + max(0, self._went - self._came)
            holds = held_to is not None and self._flow.late and (rate > 0 or not self._flow.came(now))
            self._held = (rate or self._held) if holds else 0.0
            rate = rate or self._held
            hz, at, last = self._hz if start is None else start.hz(now), self._at, len(self._levels) - 1
            makes = self._makes(at, hz) if hz else 0.0
            slow = (1 - DRAINS) * makes
            if start is not None:
                rate = 0.0
                if told:
                    on_line, passed, busy_s, shut_s, trip_s = told
                    for count, count_s, once in zip((start, self._any), busy_s, (0.0, ANY_S * makes)):
                        count.told(waits, on_line, passed, count_s, shut_s, trip_s)
                        rate = max(rate, count.less(slow, passed, once))
            less = 0 < rate < slow
            self._less_at = (self._less_at or now) if less else 0.0
            known = less and now - self._less_at >= (LATER_S if start is None else KNOWN_S)
            if holds and held_to[0] is None:
                self._held = rate if known else 0.0
            if not backlog or not rate and (oldest is None or self._coming_up()):
                return None
            one = makes / hz if hz else 0.0
            if rate:
                took = (backlog + one) / rate
            else:
                if now - max(oldest[0], self._came_at) - self._trip > most_s:
                    self._full = min(self._full or backlog, backlog)
                took = now - oldest[0] - self._trip if self._full and backlog >= self._full else 0.0
            held_s = most_s
            if held_to is not None and less and not (self._adapts and at < last):
                if held_to[0] is not None:
                    held_s = min(held_s, HELD_SHARE * max(0.0, held_to[0] - held_to[1]))
                if known and start is None:
                    held_s = min(held_s, HELD_S)
            brings, first = HELD_SHARE * held_s, known and start is not None
            most = min(held_s, HELD_SHARE * most_s) if first else held_s
            if took <= most or rate and told and (waits + told[0] + one) / rate <= brings:
                return None
            camera = (makes - self._rest * hz) / hz / max(cameras, 1) if hz else 0.0
            sure = start is not None or self._sure(rate)
        if held_s <= most and held_s < most_s:
            aged = "" if held_s == HELD_S else (", and max_observation_age_s lets none be answered from an observation "
                                                f"over {held_to[0]:g} s old")
            past = f"each act waits for all of them{aged}, so no more than {held_s:.1f} s of them wait"
        elif first:
            past = (f"its first act waits for all of them, and none is answered from an observation over {most_s:g} s old, "
                    f"so no more than {most:.1f} s of them wait")
        else:
            past = f"past {most_s:.0f} s none of its acts would be answered"
        return _backlog_said(took, backlog, rate, sure, cameras, camera, hz, makes, _sent(names[at]), past,
                             names[last] if auto else None, at == last)

    def up(self, cameras: int, names: Sequence[str], since: float, *, auto: bool,
           most_s: Optional[float] = None) -> Optional[tuple]:
        """Why an act under way since `since` is not answered, where one observation takes longer to go up than its
        picture may be old - BACKLOG_S, or what its robot allows (connect(max_observation_age_s=)), `most_s` -, as was
        seen meanwhile (look): in words - how long, at what its line carries, and what would keep up, or, with auto, how
        its cameras go from the next on -, how many seconds, and how to tell its line from a busy server (_which). None
        else. `cameras`, `names`: short_words'."""
        with self._cv:
            if self._up is None or self._up[-1] < since:
                return None
            each, of_cameras, at, rate, sure, _ = self._up
            if each <= (most_s or BACKLOG_S) * rate:
                return None
            then = (f"its cameras go {_sent(names[self._at])} from the next one on, as "
                    'connect(pictures="auto") chose' if self._at > at else
                    self._would_keep_up(names, rate, sure, auto, True, most_s or BACKLOG_S))
        return (f"this robot's {_carries(sure)} {_kb(rate)} a second, and an observation, {_cameras(cameras)} of "
                f"{_kb(of_cameras / max(cameras, 1))}{' each' if cameras > 1 else ''} sent {_sent(names[at])}, takes "
                f"about {each / rate:.1f} s to go up, past the {_allowed(most_s, 'a picture may be')}: {then}",
                each / rate, _which(sure, rate))

    def _would_keep_up(self, names: Sequence[str], carries: float, sure: bool, auto: bool, alone: bool,
                       most_s: float = BACKLOG_S) -> str:
        """What a line that carries `carries` bytes a second would keep up with, in words (under self._cv): the first of
        auto's levels it carries, and how auto is turned on - or, at auto's last or where not even that would do,
        smaller pictures or fewer a second, and the least a line has to carry (`sure`: _carries). `alone`: one
        observation takes too long by itself, so fewer of them would not help: auto, where one then goes up in time,
        within `most_s`, and how long it takes, else a line that takes _look_s(most_s) for it."""
        at, last, hz = self._at, len(self._levels) - 1, self._hz
        fewer, less = "" if alone else ", or fewer a second", "smaller pictures"
        less += f"{fewer}," if fewer else ""
        key = (self._key + self._still) * self._size(last) / self._size(at) + self._rest
        needs = (f"over {_kb(key / _look_s(most_s))}" if alone else
                 _kb(max(self._makes(last) / SHARE, key / WAITS_S)))
        needs = f"or {_needed(sure)} {needs} a second"
        if auto and at == last:
            return (f'they go {_sent(names[last])}, as hard as connect(pictures="auto") compresses them: {less} would '
                    f"keep up, {needs}")
        if auto:
            return ("what goes beside the cameras is most of it, so compressing them harder would not keep up: "
                    f"smaller observations{fewer}{'' if alone else ','} would")
        fit = next((i for i in range(at + 1, last + 1) if self._fits(i, carries)
                    and (not alone or self._makes(i) <= most_s * carries * hz)), None)
        if fit is None and alone and key <= most_s * carries:
            fit = last
        if fit is not None:
            one, most = self._makes(fit) / hz, "" if fit == last else f" - and never coarser than {names[last]}"
            takes = f"which takes about {max(0.1, one / carries):.1f} s to go up" if alone else "which it carries"
            return (f'connect(..., pictures="auto") sends them {_sent(names[fit])} where the connection asks for it: '
                    f"{_kb(one)} an observation, an estimate, {takes}{most}. Or send smaller pictures{fewer}")
        comes = (f"an observation would be {_kb(key)}" if alone else
                 f"they would come to {_kb(self._makes(last))} a second")
        return (f'even {_sent(names[last])}, as hard as connect(pictures="auto") compresses them, {comes}, an '
                f"estimate: {less} would keep up, {needs}")

    def short_words(self, every: bool, cameras: int, names: Sequence[str], *, auto: bool,
                    pictures: bool = True) -> Optional[str]:
        """What the robot is told once a connection where what its cameras make does not fit its line and nothing is
        compressed harder for it - it chose its pictures as they are or as keyframes, or auto is at its last level
        (_short): `cameras` an observation (pictures and Videos), how many bytes each, how many a second, what they come
        to and what its line carried; what that costs its acts - for a policy that reads the newest alone, how long each
        observation takes to go up and how many were left out; for one sent every observation, how long what waits to
        go takes; where one alone takes past BACKLOG_S, what that makes of its acts. The age of observations used in
        recent answers is measured separately. What would keep up: _would_keep_up. `names`: what each level is called;
        `pictures`: a line of camera pictures, else of video. None before, after, and where nothing is late enough to
        say: a policy that reads the newest alone whose each observation goes up within LATE_S, the most an act waits
        for observations before its own on a line that keeps up.
        WHY said, never answered by compressing harder: a lossy picture is the robot's choice, and what it chose is
        what its policy is handed; WHY these numbers: what a developer needs to choose.
        WHY judged as the line judges lowering - two late seconds one after another, a stall alone never, nothing while
        its worker comes up - and not said where each goes up within LATE_S: a warning that says what is not so is
        taken out whole."""
        with self._cv:
            carries = self._carried(every, self._at)
            if (self._short_said or self._short is None or self._clock() - self._short < SAY_SHORT_S or not carries
                    or not self._hz):
                return None
            hz, at = self._hz, self._at
            makes = self._makes(at)
            each = makes / hz
            camera = (makes - self._rest * hz) / hz / max(cameras, 1)
            up_s = each / carries
            if not every and up_s <= LATE_S:
                return None
            self._short_said = True
            waits_s, left, seen = self._short_waits / carries, sum(self._lefts), sum(self._seens)

            since = self._clock() - IDLE_S
            ages = sorted(age for at_s, age in self._answer_ages if at_s >= since)
            alone = up_s > BACKLOG_S and self._up is not None
            sure = self._up[-2] if alone else self._sure(carries)
            then = self._would_keep_up(names, carries, sure, auto, alone)
        what = "camera pictures take" if pictures else "video takes"
        made = f"{_cameras(cameras)} an observation, {_kb(camera)} each sent {_sent(names[at])}"
        if alone:
            said = (f"this robot's {what} more than its {_carries(sure).rstrip(',')}: {made}, and its "
                    f"{_carried(sure)} {_kb(carries)} a second. Each observation takes about {up_s:.1f} s to go up, "
                    f"past the {BACKLOG_S:.0f} s a picture may be: its acts are refused")
        elif makes > carries:
            said = (f"this robot's {what} more than its {_carries(sure).rstrip(',')}: {made}, {_each_second(hz)} "
                    f"observations a second, come to {_kb(makes)} a second, and its {_carried(sure)} {_kb(carries)} a "
                    "second")
        else:
            said = (f"this robot's {what} long to go up{' on its connection' if sure else ''}: {made}, and "
                    f"{'it carried' if sure else 'its ' + _carried(sure)} {_kb(carries)} a second")
        if every and not alone:
            said += (". Its policy reads every observation, so none is left out: each act waits for those before it to "
                     "go up. At the measured upload rate, "
                     f"the queued observations would take about {waits_s:.1f} s to go up")
        elif not alone:
            said += (f". Each observation takes about {up_s:.2f} s to go up at that rate"
                     + (f"; {left} of the last {seen} were left out" if left else ""))
        if ages and not alone:


            high = (f"90th percentile {ages[math.ceil(0.9 * len(ages)) - 1]:.2f} s" if len(ages) >= 10
                    else f"the oldest of {len(ages)}, {ages[-1]:.2f} s")
            said += (f". When recent act() answers arrived, the observations they used were typically "
                     f"{statistics.median(ages):.2f} s old ({high})")
        return f"{said}. {then}" if then.startswith("connect(") else f"{said}. {then[0].upper()}{then[1:]}"


class PlainLine:
    """The line of a connection whose observations hold no camera: nothing of them is compressed harder or kept back,
    and only where one takes longer to go up than what an act is answered from may be old is anything said of it, as of
    one with cameras (VideoLine.look, up)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._made = self._size = 0
        self._up: Optional[tuple] = None

    def made(self, size: int) -> None:
        """An observation of `size` bytes goes."""
        self._made = size

    def went(self, size: int) -> None:
        """A post of `size` bytes goes, of one observation or more (VideoLine.went)."""
        self._size = min(self._made, size)

    def look(self, stream: Any, waited_s: float, most_s: float = BACKLOG_S) -> None:
        if waited_s > _look_s(most_s) and hasattr(stream, "measure"):
            stream.measure()
        now = self._clock()
        came = stream.coming() if hasattr(stream, "coming") else None
        rate = _carrying(came, now, _look_s(most_s))
        if rate:
            sure = _is_line(_how(stream, came), rate)
            self._up = (self._size, rate, sure, now) if self._size > most_s * rate else None

    def up(self, since: float, most_s: Optional[float] = None) -> Optional[tuple]:
        if self._up is None or self._up[-1] < since or self._up[0] <= (most_s or BACKLOG_S) * self._up[1]:
            return None
        size, rate, sure, _ = self._up
        return (f"this robot's {_carries(sure)} {_kb(rate)} a second, and an observation, {_kb(size)}, takes about "
                f"{size / rate:.1f} s to go up, past the "
                f"{_allowed(most_s, 'what an act is answered from may be old')}: smaller observations would keep up, "
                f"or {_needed(sure)} over {_kb(size / _look_s(most_s or BACKLOG_S))} a second",
                size / rate, _which(sure, rate))


def _allowed(most_s: Optional[float], what: str) -> str:
    """How old an observation may be, in words: `most_s`, as its robot allows (connect(max_observation_age_s=)), else
    BACKLOG_S, `what`."""
    return f"{BACKLOG_S:.0f} s {what}" if most_s is None else f"{most_s:g} s max_observation_age_s allows"


def _look_s(most_s: float) -> float:
    """How long back look() goes for an act whose picture may be `most_s` old: LOOK_S, or half that time where it is
    less, so a line too slow for it is known, and its pictures compressed harder, before the act is given up on."""
    return min(LOOK_S, most_s / 2)


def _carrying(came: "Optional[Sequence[tuple]]", now: float, look_s: float) -> float:
    """The bytes a second an observation on its way goes at, by what `came` over the last `look_s` seconds
    (WorkerStream.coming); 0 where it has not been on its way that long, or its pieces say nothing of that yet: too few,
    none for a while, or ever more of them, as on a line that opened just now."""
    if not came or now - came[0][0] < look_s or len(came) <= PIECES + 1:
        return 0.0
    seen = [[came[1][0], *came[1]]]
    for at, had in came[2:]:
        if at - seen[-1][0] < ONCE_S:
            seen[-1][1:] = at, had
        else:
            seen.append([at, at, had])
    since = next((i for i in range(len(seen) - 1, -1, -1) if seen[i][1] <= now - look_s), 0)
    seen = [(at, had) for _, at, had in seen[min(since, max(0, len(seen) - 1 - PIECES)):]]
    if len(seen) < 3:
        return 0.0
    (began, first), (last, all_) = seen[0], seen[-1]
    took, longest = last - began, max(now - last, *(b[0] - a[0] for a, b in zip(seen, seen[1:])))
    a, b = next((a, b) for a, b in zip(seen, seen[1:]) if b[0] >= began + took / 2)
    half = a[1] + (b[1] - a[1]) * (began + took / 2 - a[0]) / (b[0] - a[0]) - first
    if longest > max(GAP_S, GAPS * took / (len(seen) - 1)) or all_ - first - half > GROWS * half:
        return 0.0
    return (all_ - first) / took


def _pieces(came: Sequence[tuple]) -> list:
    """The pieces of MEASURED_BYTES of what `came` of an observation (WorkerStream.coming), but its first: how long each
    took, and its bytes. None else says how a small one comes, or counts as one that does: several of a large one take
    a busy worker as much longer, and what else is asked behind a piece (WorkerStream.ping), its own few bytes, none."""
    return [(b[0] - a[0], b[1] - a[1]) for a, b in zip(came[1:], came[2:])
            if MEASURED_BYTES[0] / 2 < b[1] - a[1] < PIECE_BYTES]


def _how(stream: Any, came: Sequence[tuple]) -> tuple:
    """How an observation that `came` on `stream` (WorkerStream.coming) did: whether as a line alone brings one
    (_evenly), where its pieces are enough to tell, and what the line took a second as it did, by the robot's kernel
    (line_takes): 0 where that does not say."""
    each = _pieces(came)
    return len(each) >= PIECES and _evenly(each), stream.line_takes()


def _is_line(how: tuple, rate: float) -> bool:
    """Whether `rate`, the bytes a second of observations that came so (_how), is what their line carries, and not, or
    not known not to be, what a busy worker reads."""
    evenly, takes = how
    return evenly or 0 < takes <= TAKES * rate


def _evenly(each: Sequence[tuple]) -> bool:
    """Whether `each` piece of an observation (_pieces) came as a line alone brings them: one at a time, a small one in
    less than a large one. Many at once, or each in as long whatever its size, a busy worker reads - or a line brings,
    whose answers the tunnel in front of a worker passes on once a round trip: which of the two, how they come does not
    tell."""
    mean = statistics.fmean(size for _, size in each)
    small, large = [s for s, size in each if size < mean], [s for s, size in each if size >= mean]
    half = statistics.fmean(large) / 2
    return bool(small) and statistics.median(large) >= max(half, ONCE_S) and half >= statistics.fmean(small)


def _carries(sure: bool) -> str:
    """What takes a robot's observations no sooner, in words that a number follows; `sure`: whether it is its line
    (_is_line)."""
    return "connection carries" if sure else "connection carries, or its busy server reads,"


def _carried(sure: bool) -> str:
    return "connection carried" if sure else "connection carried, or its busy server read,"


def _needed(sure: bool) -> str:
    """What would keep up, in words that the least of it follows: never as what was measured is said."""
    return "a connection of" if sure else "a connection, and a server, that take"


def _which(sure: bool, rate: float) -> str:
    """How to tell a line that carries `rate` bytes a second from a busy server, in a sentence of its own; "" where it
    is known to be the line."""
    return "" if sure else (". An upload speed test on the robot's machine tells which of the two it is: where that "
                            f"shows much more than {max(0.1, rate * 8 / 1e6):.1f} Mbit/s, it is the server")


def _backlog_said(took: float, backlog: float, rate: float, sure: bool, cameras: int, camera: float, hz: float,
                  makes: float, how: str, past: str, floor: Optional[str], at_floor: bool) -> str:
    """backlog_words' words: what waits and how long it takes - or, with no `rate`, how long the first of it was not
    answered for, which its server may be the reason of too -, what the cameras make, what more of them would come to
    (`past`), and what would keep up - auto where it is not on; where it is (`floor` its last level's name), that it
    compresses them harder as it can, or, at its floor (`at_floor`), that smaller pictures or fewer a second would."""
    why = (f"those not up yet would take about {took:.1f} s to go at what this robot's {_carried(sure).rstrip(',')}, "
           f"{_kb(rate)} a second: {_kb(backlog)} of them") if rate else (
        f"the first of those on their way was not answered for in {took:.1f} s: {_kb(backlog)} of them")
    said = (f"observe(): {NOT_SENT}, and {why}. Its {cameras} "
            f"camera{'' if cameras == 1 else 's'} make {_kb(camera)} a picture sent {how}, {_each_second(hz)} "
            f"observations a second, {_kb(makes)} a second; {past}")
    if not rate:
        said += ". Its server is slow to answer, or its connection carries less than they come to"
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


def _cameras(count: int) -> str:
    return f"{count} camera{'' if count == 1 else 's'}"


def _each_second(hz: float) -> str:
    """How many a second, in words: "15", a tenth below 10 ("0.4") - never "0"."""
    return f"{hz:.0f}" if hz >= 9.95 else f"{hz:.1f}"
