"""
The arm with nothing valid left to play, said the moment it happens: once the answer a robot plays runs out with no
answer after it in hand, connect(on_stale=) is called then, from a thread of the SDK's; once one comes, on_resume,
before act() hands it back. Each is logged on "sequence_ai" and kept on `policy.stale`.

In one sentence: an act sent while the answer its robot plays still has valid steps - the robot asks ahead, as late.py
holds it - → that answer runs out at its own act's send time plus its action_chunk_valid_len steps at hz (what the act
told the worker was left of it, X-Seq-Chunk-Left-Ms; never later than its act() call plus those steps - but an episode's
first, and one that took as long as it plays, those steps after it came, and one its arm stopped for later by the stop
where the next is asked for with those rows still playing: act/policy.py) and so, once such an act is answered, does the
new one → past that time with no answer in hand the arm has nothing valid to play: stale - "late"
while an act is on its way, "failed" when the last one raised, "not asked" when the robot's loop asked for none in time
(the loop's heartbeat: one that hangs mid-run is said as surely as a late answer) → on_stale called first, then the log
→ the next answer ends it, with how long the arm went without one. Only an answer moves that time: an act sent after it
never does.
Not watched: a robot that asks only once the answer before ran out (it waits for every answer, its loop's own pace, as
late.py holds none of it), an episode ended (end_episode()), a closed Policy, and a policy that declares no valid
length or no hz.
WHY: a robot's code would otherwise keep a watchdog of its own, and the deadline it needs - when the answer it plays
runs out - is the SDK's to know. It is no emergency stop: a physical one stays between this library and the motors.
The time is the policy's declared numbers, whatever the robot's loop does: the SDK cannot see how a robot plays its rows
(pace.py). The first stretch is said once a process: where no on_stale is set, once its robot's asks are known (pace.py,
a few asks) or SAY_STALE_WITHIN_S on; where one is set, the first whose robot's own loop asked later than the declared
numbers have it, as on_stale is called. What is said is what happened, by those numbers: which answer ran out and when,
that none came after it, when the next act went - or that none did - against where the numbers have it, the two things
that can be, and how to ask on time; never a rate, nor a later deadline. A stretch of a robot whose own loop asks later
than those numbers is that loop's, told in one warning a process with what pace.py and late.py have of it - by
whichever saw it first (pace.explain_once) - and otherwise on the log at INFO.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from .pace import Pace, declared, explain_once, held_back, held_up, late_ask, lines, link, ms
from .warn import warn

_log = logging.getLogger("sequence_ai")


_SAID, _SAID_CALLED = threading.Event(), threading.Event()
_SAID_LOCK = threading.Lock()

SAY_STALE_WITHIN_S = 15.0
_TAIL = "(said once a process; each is on the log of \"sequence_ai\" and in policy.stale)"
_CALLED_TAIL = ("(said once a process; on_stale is called each time, and each is on the log of \"sequence_ai\" and in "
                "policy.stale)")

LATE, FAILED, NOT_ASKED = "late", "failed", "not asked"
_WHY = dict([(LATE, "the act for the next one still on its way"), (FAILED, "the act for the next one raised"),
             (NOT_ASKED, "no act asked for the next one")])


@dataclass(frozen=True)
class Stale:
    """
    One stretch the arm had nothing valid to play: what on_stale and on_resume are called with.

    reason      "late": the act for the next answer was on its way; "failed": the last act raised (the robot's loop
                has its error); "not asked": no act was on its way - the robot's loop asked for none in time
    at          when the answer the robot played ran out (UTC)
    episode_id  the episode it was in
    request_id  the act on its way ("late"): `sequence policy logs --rid` finds the worker's lines of it
    stale_s     on_resume's: how long the arm went without an answer; None in on_stale's, said as it ran out
    """
    reason: str
    at: datetime
    episode_id: Optional[str] = None
    request_id: Optional[str] = None
    stale_s: Optional[float] = None


@dataclass(frozen=True)
class StaleState:
    """`policy.stale`: the stretch under way (None while the arm has an answer to play), how many there were and how
    long the ended ones lasted together, the last that ended, and whether the robot asks ahead now - its answer
    watched to when it runs out (what its heartbeat says as "acting")."""
    now: Optional[Stale]
    events: int
    stale_s: float
    last: Optional[Stale]
    ahead: bool = False


class StaleWatch:
    """One Policy's arm, watched (see the module): asking() as an act goes, trying() for each try of it, answered() as
    its answer comes, failed() as it raises, ended() as its episode ends, close() with the Policy.
    `thread` False: no watcher of its own - check() is the step it takes, a test's to call."""

    def __init__(self, on_stale: Optional[Callable[[Stale], None]] = None,
                 on_resume: Optional[Callable[[Stale], None]] = None, *,
                 clock: Callable[[], float] = time.monotonic,
                 wall: Callable[[], datetime] = lambda: datetime.now(timezone.utc), thread: bool = True,
                 pace: Optional[Pace] = None) -> None:
        self._pace = pace

        self._pending: Optional[tuple] = None
        self._said_lock = threading.Lock()
        self._on_stale = on_stale
        self._on_resume = on_resume
        self._clock = clock
        self._wall = wall
        self._threaded = thread
        self._cond = threading.Condition()
        self._ends: Optional[float] = None
        self._asked = False
        self._asked_at: Optional[float] = None
        self._rid: Optional[str] = None
        self._failed = False
        self._episode: Optional[str] = None
        self._now: Optional[Stale] = None
        self._since: Optional[float] = None
        self._events = 0
        self._stale_s = 0.0
        self._last: Optional[Stale] = None
        self._thread: Optional[threading.Thread] = None
        self._closed = False

    @property
    def state(self) -> StaleState:
        with self._cond:
            return StaleState(self._now, self._events, round(self._stale_s, 3), self._last,
                              ahead=self._ends is not None and self._now is None)

    def asking(self, ends: Optional[float], episode: Optional[str]) -> None:
        """An act going now, the answer the robot plays running out at `ends` (the clock's; None: not known - a
        connection with no answer on it yet). The time watched is never moved later by it - only an answer moves it
        (answered): a later `ends` (an act interrupt() gave up on, whose answer reached the transport after all) is
        held to the time watched, an unknown one leaves it watched, and one already past leaves it for the watcher to
        say at once - "not asked", as no act was on its way when it ran out."""
        with self._cond:
            now = self._clock()
            self._asked, self._asked_at, self._rid, self._failed, self._episode = True, now, None, False, episode
            if ends is not None and ends > now:

                self._ends = ends if self._ends is None else min(self._ends, ends)
                self._start()
            elif ends is not None and self._ends is not None:
                self._ends = min(self._ends, ends)


            self._cond.notify()
        self._flush()

    def trying(self, rid: str) -> None:
        """The act on its way goes as `rid` now (each try is a request of its own)."""
        with self._cond:
            self._rid = rid

    def answered(self, ends: Optional[float], ahead: bool) -> Optional[Stale]:
        """Its answer came: the robot plays it to `ends`, watched there if its act was asked ahead and that time is
        still to come (an answer that came after its own valid time, counted from its send as late.py counts it,
        leaves the loop asking once it ran out: its own pace again); the stretch it ends, for resume() - None when
        there was none."""
        with self._cond:
            self._asked, self._rid, self._failed = False, None, False
            self._ends = ends if ahead and ends is not None and ends > self._clock() else None
            done = self._end()
            if self._ends is not None:
                self._start()
            self._cond.notify()
        self._flush()
        return done

    def failed(self) -> None:
        """The act raised: the answer the robot plays still runs out when it does, said "failed" then."""
        with self._cond:
            self._asked, self._rid, self._failed = False, None, True
            self._cond.notify()

    def ended(self) -> None:
        """Nothing of the policy's to watch - its episode ended: a stretch under way ends with no resume, no answer
        having come."""
        with self._cond:
            self._ends, self._asked, self._rid, self._failed = None, False, None, False
            done = self._end()
            self._cond.notify()
        if done is not None:
            _log.info("the arm's stretch with nothing to play ended with its episode after %.0f ms (%s)",
                      (done.stale_s or 0.0) * 1000.0, done.reason)

    def close(self) -> None:
        """The Policy closed: nothing more is watched, and its watcher ends."""
        with self._cond:
            self._closed, self._ends = True, None
            self._end()
            self._cond.notify_all()
        self._flush(force=True)

    def check(self) -> None:
        """Say a stretch that begins now: the watcher's step."""
        with self._cond:
            due = self._due()
        if due is not None:
            self._say(*due)

    def resume(self, done: Stale) -> None:
        """The stretch `done` ended with an answer: logged, and on_resume called, on the act's own thread. Never raises:
        that answer is act()'s to hand back."""
        _log.info("an answer came after the arm had nothing to play for %.0f ms (%s)", (done.stale_s or 0.0) * 1000.0,
                  done.reason)
        if self._on_resume is not None:
            try:
                self._on_resume(done)
            except Exception:
                _log.exception("on_resume raised")

    def _due(self) -> Optional[tuple]:
        """Under the lock: the stretch that begins now, the answer the robot plays having run out with none after it -
        (it, what its robot's asks were as it ran out, whether they had made no pair yet: _facts) - or None. "late" only
        where an act was on its way as it ran out: one asked after that came too late to be. All read before on_stale
        is called, which may end the episode they are of."""
        if self._closed or self._ends is None or self._now is not None:
            return None
        now = self._clock()
        if now < self._ends:
            return None
        late = self._asked and self._asked_at is not None and self._asked_at <= self._ends
        reason = LATE if late else FAILED if self._failed else NOT_ASKED
        at = self._wall() - timedelta(seconds=now - self._ends)
        self._now = Stale(reason, at, self._episode, self._rid if reason == LATE else None)
        self._since, self._ends = self._ends, None
        self._events += 1
        facts, unpaired = self._facts(reason, self._since)
        return self._now, facts, unpaired

    def _facts(self, reason: str, ran_out: float) -> tuple:
        """Under the lock: what the robot's asks were as the answer it played ran out at `ran_out`, where they show its
        own loop asked later than the declared numbers have it - (the time from that answer's act to the next ask, or to
        `ran_out` where none was asked; whether one was; (hz, valid, replan)) - or None; and whether its asks had
        made no pair yet (pace.py has no two of them, or not that act's answer, to read), read in the same breath. Its
        own loop: never an ask the answer before held back (pace.held_back) - that is the answer's time, late.py's. A
        stretch whose last act raised is that act's, never its loop's: no facts and no missing pair, as nothing of the
        loop's was to be read for it - so _flush never takes it for a slow loop's first asks and drops its warning."""
        if self._pace is None or reason == FAILED:
            return None, False
        if reason == LATE:
            pair = self._pace.seen()
            if pair is None:
                return None, True
            gap, waited, plays = pair
            ran = ran_out - (self._asked_at - gap)
        else:
            last = self._pace.last_ask()
            if last is None or last[1] is None:
                return None, True
            sent, waited, plays = last
            gap = ran = ran_out - sent
        hz, valid, replan = plays
        own = not held_back(gap, waited, hz, replan)

        return ((gap, reason == LATE, plays, ran) if own and late_ask(gap, hz, valid, replan) else None), False

    def _end(self) -> Optional[Stale]:
        """Under the lock: the stretch under way ended, its time counted; None when there was none."""
        if self._now is None:
            return None
        lasted = max(0.0, self._clock() - (self._since or self._clock()))
        self._stale_s += lasted
        done = self._last = replace(self._now, stale_s=round(lasted, 3))
        self._now = self._since = None
        return done

    def _say(self, began: Stale, facts: Optional[tuple] = None, unpaired: bool = False) -> None:
        """A stretch begins: on_stale called first - the robot's hold before anything is written - then logged, however
        on_stale returns, and no more than that of a robot whose arm stands still for its answers (pace.py stands); with
        no on_stale set, the first kept to be said once a process, once its robot's asks are
        known (_flush); with one set, the first whose robot's own loop asked later than the declared numbers have it
        (`facts`) told once a process, as on_stale was called - in the warning of that loop, where none was said yet
        (_tell)."""
        try:
            if self._on_stale is not None:
                try:
                    self._on_stale(began)
                except Exception:
                    _log.exception("on_stale raised")
        finally:
            _log.info("the answer this robot played ran out with %s: the arm has nothing valid to play",
                      _WHY[began.reason])
        if self._pace is not None and self._pace.stands():
            return
        if self._on_stale is None:
            if not _SAID.is_set():
                with self._said_lock:
                    if self._pending is None:

                        self._pending = (began, self._clock(), facts, unpaired)
                self._flush()
            return
        if facts is None:
            return
        with _SAID_LOCK:
            if _SAID_CALLED.is_set():
                return
            _SAID_CALLED.set()
        self._tell(began, facts, called=True)

    def _tell(self, began: Stale, facts: tuple, *, called: bool) -> None:
        """A stretch of a robot whose own loop asked later than the declared numbers have it (`facts`, _facts): the one
        warning of that loop, said whole, where pace.py or late.py did not say it first (pace.explain_once) - else what
        happened, with its numbers, on the log at INFO, which nothing prints unless asked: never a second warning of the
        same loop."""
        if explain_once():
            warn(self._words(began, facts, called=called), line=False)
        else:
            _log.info(self._words(began, facts, called=called, whole=False))

    def _flush(self, force: bool = False) -> None:
        """The first stretch said, once its robot's asks are known (pace.py), SAY_STALE_WITHIN_S went by since it began,
        or `force` (the Policy closes): once a process, with those asks where they look slower than hz (_tell). One with
        none of them whose robot's loop pace.py finds later than the declared numbers - its first asks, before they made
        a pair - is that loop's, which pace.py told: its log line all there is of it, no warning of what on_stale is for
        beside the loop's. That one alone: any other with none of them - an act that raised, asks that kept to the
        numbers or that the answer before held back - is no loop's, and its warning is said whatever pace.py found."""
        with self._said_lock:
            pending = self._pending
            if pending is None:
                return
            known = self._pace is None or self._pace.known()
            if not (force or known or self._clock() - pending[1] >= SAY_STALE_WITHIN_S):
                return
            self._pending = None
        with _SAID_LOCK:
            if _SAID.is_set():
                return
            _SAID.set()
        began, _, facts, unpaired = pending
        if facts is not None:
            self._tell(began, facts, called=False)
        elif not unpaired or self._pace.late() is None:

            warn(self._words(began, None, called=False), line=False)


    def _words(self, began: Stale, facts: Optional[tuple], *, called: bool, whole: bool = True) -> str:
        """What a stretch is said as: where its robot's own loop asked later than the declared numbers have it (`facts`,
        _facts) - which answer ran out and when by those numbers, that none came after it, when the act for the next
        went or that none had, against where the numbers have it, what that left its answer, the two things it can be
        and how to ask on time - or, `whole` False, what happened and those numbers alone, for the log where the
        loop's warning said the rest (_tell); else what on_stale is for. `called`: on_stale was called for it."""
        if facts is not None:
            gap, asked, (hz, valid, replan), ran = facts
            runs = valid / hz
            stood = f", and {ms(ran - runs)} the arm stood still" if ran - runs >= 0.5 / hz else ""
            event = (f"{'on_stale was called: ' if called else ''}the answer this robot played ran out {ms(ran)} after "
                     f"its act ({valid} rows at {hz:g} Hz{stood}), with no next answer in.")
            if asked:
                said_when = f"The act for the next went {ms(gap)} after that act; {declared(hz, replan)}"
                then = f"That left its answer {ms(runs - gap)}, where {ms((valid - replan) / hz)} were planned."
            else:
                said_when, then = f"No act had asked for the next yet; {declared(hz, replan)}", ""
            if not whole:

                return lines(event, f"{said_when}, as said before.")
            tail = _CALLED_TAIL if called else _TAIL
            return lines(event, f"{said_when}.", then, held_up(hz, valid, replan), link(tail))
        return lines(f"the answer this robot played ran out with {_WHY[began.reason]}.",
                     "The arm had nothing valid to play until the next came.",
                     "connect(on_stale=..., on_resume=...) is called the moment that happens, to hold the arm, and as "
                     "the next answer comes.",
                     _TAIL)

    def _start(self) -> None:
        """Under the lock: the watcher, started with the first deadline - a Policy that never asks ahead runs none."""
        if self._thread is None and self._threaded and not self._closed:
            self._thread = threading.Thread(target=self._watch, daemon=True, name="seq-stale")
            self._thread.start()

    def _watch(self) -> None:
        """The watcher: asleep until the answer the robot plays runs out (woken by every change), then that stretch
        said - on this thread of its own, whatever the robot's loop is doing."""
        while True:
            with self._cond:
                if self._closed:
                    return
                due = self._due()
                if due is None:
                    ends = self._ends if self._now is None else None
                    self._cond.wait(None if ends is None else max(0.001, ends - self._clock()))
                    continue
            self._say(*due)
