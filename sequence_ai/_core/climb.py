

"""
An act on its way up its robot's stream (worker_stream.WorkerStream), as this machine's kernel says of the line: whether it
goes on, stands still, is all at the other end, or a proxy there lost it - what act_wait waits for it by.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .worker_stream import WorkerStream






STILL_S, PAUSE_KEPT_S, SPARED_S = 0.3, 60.0, 3.0



GONE_S = 1.0


ACK_S = 0.2



HAD_S, COMES_S = 0.05, 3.0


OLD_S, IN_TIME_S = 5.0, 4.5



LATE_S, PAST_S = 1.0, 0.5


class Climb:
    """An act on its way up `stream`, from when it was to go: behind the observations of its episode, those not queued
    here yet among them (WorkerStream.expects_act). `pending`: its request, once queued."""

    alone = True
    __slots__ = ("stream", "pending", "timed", "_since", "_looked", "_passed", "_reached", "_moved", "_before", "_stood",
                 "_full", "_goes", "_went", "_trip", "_there", "_given")

    def __init__(self, stream: "WorkerStream") -> None:
        self.stream, self.pending = stream, None
        self.timed = False
        self._since = self._looked = time.monotonic()
        self._passed, self._reached = stream.passed_on(), stream.delivered()
        self._moved: Optional[float] = None
        self._before = self._since
        self._stood: Optional[float] = None
        self._full = self._since
        self._goes: Optional[float] = self._since
        self._went = 0.0
        self._trip = stream.least_trip_s()
        self._there: Optional[float] = None
        self._given = 0.0

    def pace(self) -> float:
        """The bytes a second its worker is heard to get of what goes up with it, but for where that stopped (WorkerStream.
        pace): a stop says nothing of how fast its line goes on. 0 where nothing says so."""
        goes = self._goes
        return max(self._went, self.stream.pace(goes) if goes is not None else 0.0) or self.stream.pace(self._since)

    def most(self) -> float:
        """The bytes a second that it goes at, at most, as far as its worker was heard to get it (WorkerStream.most)."""
        goes = self._goes
        return max(self._went, self.stream.most(self._since if goes is None else goes))

    def moved(self) -> Optional[float]:
        """When its line was last seen to have passed some of it on, or of what goes before it, at this look or one
        before, or its worker to have answered anything on this stream, a ping: None, at none."""
        now, act = time.monotonic(), self.pending
        passed, reached = self.stream.passed_on(), self.stream.delivered()
        if act is not None and act.sent.is_set():
            passed, reached = min(passed, act.put), reached if passed < act.put else 0
        went = passed > self._passed or reached > self._reached
        if went:
            self._passed, self._reached = max(passed, self._passed), max(reached, self._reached)
            if self._stood is not None:
                self.stream.paused(self._looked - self._stood)
            self._moved, self._before = now, self._looked
        elif self.stream.heard_at > (self._moved or self._since):
            self._moved = self.stream.heard_at
        holds = self.stream.holds()
        if went or not holds:
            self._stood = None
        if holds and self._stood is None:
            self._stood = now if went else self._looked
        if self._stood is not None and now - self._stood >= STILL_S and self.stream.full():
            self._full = now
        goes = self._goes
        if self._stood is not None and now - max(self._stood, self._full) >= STILL_S or self.stream.silent_s() >= STILL_S:
            if goes is not None:
                self._went, self._goes = max(self._went, self.stream.went(goes)), None
        elif goes is None:
            self._goes = now
        self._looked = now
        return self._moved

    def there(self) -> Optional[float]:
        """When its worker was first heard to have all of it, a ping behind it answered: what it answers from then on says
        nothing of its way up. None before."""
        act = self.pending
        if self._there is None and act is not None and act.sent.is_set():
            self._there = self.stream.had(act.upto)
        return self._there

    def done(self) -> bool:
        return self.pending is not None and self.pending.done.is_set()

    @property
    def episode(self) -> Optional[str]:
        """The episode of an act queued and not answered yet."""
        asks = self.pending.asks if self.pending is not None else None
        return asks[7] if asks is not None else None

    def begun(self) -> bool:
        """Whether any of it was written, here or on another connection it went up (WorkerStream.hands_over): its worker may
        have it. Else all of it waits behind what goes before it."""
        act = self.pending
        copy = act.copy if act is not None else None
        written = copy is not None and copy.begun
        while act is not None and not written:
            written, act = act.begun, act.first
        return written

    def may_be_there(self) -> bool:
        """Whether its worker may have it, as far as the system says: its line brought all of it to its other end, or
        any of it was written on another connection. Written here alone, it may wait for seconds in this machine's own
        buffers and those on the way, behind what went before it."""
        act = self.pending
        if act is None:
            return False
        return self.brought() or act.copy is not None and act.copy.begun or act.first is not None and act.first.begun

    def brought(self) -> bool:
        """Whether its line has all of it at the other end: what it waits for is its worker, or a proxy on the way."""
        act = self.pending
        return act is not None and act.sent.is_set() and act.put <= self.stream.passed_on()

    def to_bring(self) -> int:
        """The bytes its line has yet to pass on for all of it to be at the other end."""
        act = self.pending
        if act is None or not act.sent.is_set():
            return self.stream.to_bring()
        return max(0, act.put - self.stream.passed_on())

    def still(self) -> bool:
        """Whether its line stands still with some of it: with none, its worker may have no room for what goes before it, or
        its robot is not done making it."""
        moved, due = self.moved() or self._since, max(STILL_S, min(1.5 * self.stream.pauses_s(), GONE_S), 2 * self._trip)
        return (self._stood is not None and time.monotonic() - max(self._stood, self._full, moved) >= (
            SPARED_S if self.stream.spared() else due) and not self.taken())

    def taken(self) -> bool:
        """Whether the other end has all of it, or all it has room for (WorkerStream.full): what it waits for is its worker,
        or a proxy on the way."""
        return self.brought() or self.stream.full()

    def lost(self, since: bool) -> bool:
        """Of an act its worker says it has not, or says nothing of: whether nothing tells any more that a proxy on the way
        brings it on (taken) - a ping sent among it STILL_S past its time or, none on its way, its worker asked `since` the
        last of it went: before, it had not come yet."""
        return (self.taken() and time.monotonic() >= self._given
                and (self.stream.silent_s() >= STILL_S if self.stream.pinged else since))

    def late(self) -> bool:
        """Of an act that a proxy on the way has, all of it (brought), and brings on: whether too slowly (slow), once it goes
        on for LATE_S. Pings go among it on a line that takes a while over a picture anyway, and each comes in its time,
        however slow a proxy became: nothing is lost there (lost), and another connection may be quicker
        (StreamLink.beside)."""
        goes = self._goes
        if goes is None or time.monotonic() - (self._since if self._went else goes) < LATE_S or not self.brought():
            return False
        return self.stream.to_come(self.pending.upto) > 0 and self.slow()

    def slow(self) -> bool:
        """Whether its worker has all of an act that was written here only once its picture was too old for PAST_S (OLD_S), as
        fast as the pings among it say that it goes (pace)."""
        act = self.pending
        if act is None or not act.sent.is_set():
            return False
        left, pace, came_at = self.stream.to_come(act.upto), self.pace(), max(self._since, self.stream.came_at())
        return pace > 0.0 and came_at + left / pace > self._since + OLD_S + PAST_S

    def gives(self, bps: float, at_most_s: float) -> bool:
        """Whether the proxy that has all of it, or all it has room for, may bring it yet on a line that carries `bps`, as
        another connection found: it has till then, `at_most_s` from now, and is not lost before - and no longer than the
        other connection needs to have all of it there in time (IN_TIME_S), once it had three quarters of its own time:
        behind a proxy the one line may be slower than the other. Nothing but this act is judged by that: a line that is
        unsteady for a moment looks slow by as little."""
        now, comes, takes_s = time.monotonic(), self.stream.comes_at(bps) + STILL_S, self.stream.to_come() / bps
        in_time = self._since + IN_TIME_S - takes_s
        if comes > in_time >= comes - STILL_S - takes_s / 4:
            comes = in_time
        self._given = min(comes, now + at_most_s) if comes > now else 0.0
        return comes > now

    def heard(self, since: float) -> bool:
        """Whether its worker said anything on this stream after `since`: an answer, or to a ping."""
        return self.stream.heard_at > since

    def mute(self, since: float) -> bool:
        """Of a question asked at `since` that no answer came to in its time: whether its worker, heard since (heard), is of
        no use all the same - it had one of them (WorkerStream.asked_there) and says nothing. Else the question is behind
        what the line, or a proxy on it, brings: for as long as more of that comes, COMES_S at most between."""
        there, now = self.stream.asked_there(), time.monotonic()
        return self.heard(since) and (there is not None and now - there >= HAD_S or now - self.stream.came_at() >= COMES_S)

    def silent_s(self) -> float:
        """How long the connection it went up is silent (WorkerStream.silent_s)."""
        return self.stream.silent_s()

    def silent(self, for_s: float) -> bool:
        """Of an act its worker said that it runs: whether a ping on its way is `for_s` past its time. Nothing else says that
        its line died."""
        return self.brought() and self.stream.silent_s(self.pending.upto) >= for_s

    def gone_s(self) -> float:
        """How long its line is given past the last it passed on, where its worker answers no question either: GONE_S, or
        one and a half round trips as they are now, on one that was at it for STILL_S, a slow one, where a question or a
        dial beside it comes behind what waits in the line; as long again as it was at it on a quicker one; and twice as long
        as it paused before, where some of the act is on its way. 0 for one that passed nothing."""
        if self._moved is None:
            return 0.0
        brought = self.brought()
        up_s = self._before - self._since - (ACK_S if brought else 0.0)
        given = max(GONE_S, 1.5 * self.stream.trip_s()) if up_s >= STILL_S else max(0.0, up_s)
        return given if brought else max(given, min(2 * self.stream.pauses_s(), 2 * GONE_S))

    def loaded(self) -> bool:
        """WorkerStream.loaded of the connection it went up."""
        return self.stream.loaded()
