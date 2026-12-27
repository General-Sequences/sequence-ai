"""
When a robot asks for its answers, as its acts show it - said to whoever wrote its loop where it is later than the
policy's declared numbers have it, and never timed by: on_stale and the late answers are timed at those numbers
whatever is read here (stale.py, late.py).

In one sentence: each act's send (asked) and its answer (answered) → the time between two sends, counted where the
robot's own loop set the second: the act before was sent with an answer playing, and its answer was in hand a whole
step before a robot at hz would ask again ((replan - 1) / hz after its send) → the episode's last _KEPT of them → their
median, once _AT_LEAST are in, against action_chunk_replan_at steps at hz → later than ON_TIME allows, or as late as an
answer's valid steps at hz: said once a process (Asks.explained) - what was measured, what on_stale does by the
declared numbers, the two things it can be, how to ask on time - and on the log each time an episode falls behind or
catches up → what late.py and stale.py say in place of a step to ask at. One loop, one warning: whichever of this
module, stale.py and late.py sees a robot's own loop asking later than the declared numbers first says it whole
(explain_once), and what the other two have of the same loop goes on the log at INFO. No deadline moves by it, and no
rate is said: the SDK sees when a robot asks, never how it plays its rows.
A loop that asks on the thread its arm moves on, twice in a row, stands its arm still while each answer comes, as the
templates' READMEs have it (stands): its time between two asks is counted from when the answer came, and stale.py and
late.py warn of none of its waits, which it means to have, but for one past a max_wait_for_batch its policy declares.
One that keeps asking more than a step before its rows till the replan step can have been played there - a thread that
connects and asks, its arm moved by another - is held to its sends. on_stale, the late answers counted and what is
reported of them are timed for it as for any other.
Not counted: the interval after an act that raised, and any across an episode's end: each episode is measured on its
own. Nor, of a loop whose arm stands still, the one before an act asked in place of an answer it dropped. Nor, of one
that asks ahead, the one after an act whose answer the robot waited for before it played a row of it (a connection's or
an episode's first, one that took as long as it plays, the one asked again in its place), and one whose answer came
later than (replan - 1) / hz after its send (the robot may have waited for it to ask again: its network's time, not
its loop's).

WHY facts alone: the SDK cannot see what an act's rows are or how the robot plays them, only when it asks.
WHY a loop that keeps its declared numbers is never told: a warning that can be wrong is worse than none.
WHY each episode measured anew: a loop's pace is measured continuously, not once a process.
"""
from __future__ import annotations

import logging
import os
import statistics
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .warn import warn

_log = logging.getLogger("sequence_ai")

_KEPT = 16

_AT_LEAST = 3




ON_TIME, CAUGHT_UP = 0.85, 0.92

DOCS = "https://generalsequences.com/docs/run/#loop"



_SAID, _EXPLAINED = threading.Event(), threading.Event()
_SAID_LOCK, _EXPLAIN_LOCK = threading.Lock(), threading.Lock()
_TAIL = "(said once a process; each episode that falls behind is on the log of \"sequence_ai\")"






_HELD_QOS = {0x11: "utility", 0x09: "background", 0x05: "maintenance"}
_PRIO_DARWIN_PROCESS = 4


def _darwin_readings() -> tuple:
    """(its main thread's QoS class, getpriority(PRIO_DARWIN_PROCESS, 0)) of this process, as macOS gives them: what
    background() reads. ctypes imported here alone, on a Mac, as the robot's process first warns of its pace."""
    import ctypes

    return ctypes.CDLL("/usr/lib/libSystem.B.dylib").qos_class_main(), os.getpriority(_PRIO_DARWIN_PROCESS, 0)


def background() -> Optional[str]:
    """Why macOS holds this process's timers back, where it runs it in the background - its main thread's QoS class
    utility, background or maintenance, or the process in the darwin background (taskpolicy -b) - in a few words; None
    where it runs it in the foreground, where it cannot be read, and on any other system.
    WHY: a robot's loop sleeps to each step's time, and macOS lets a background process's timers fire late to save
    power - a 20 ms sleep takes about 165 ms at QoS utility, 23-28 ms in the foreground - so asking earlier or declaring
    a lower hz does not help such a loop.
    WHY these two readings: they are what tells the two apart. The QoS of a thread the process makes, or one it raises
    its main thread to, says nothing - a thread raised to user-interactive in such a job still sleeps late - and
    getpriority(PRIO_DARWIN_PROCESS) is 0 there; under taskpolicy -b the QoS reads default (0x15) and darwinbg 1."""
    if sys.platform != "darwin":
        return None
    try:
        qos, darwin_bg = _darwin_readings()
    except (OSError, AttributeError):
        return None
    if qos in _HELD_QOS:
        return f"its QoS is {_HELD_QOS[qos]}"
    return "it is in the darwin background" if darwin_bg else None


def explain_once() -> bool:
    """Whether a warning is the first in this process of a robot's own loop asking later than the declared numbers have
    it - pace.py's asks, stale.py's stretch with `facts`, late.py's late answers of such a loop - True once: that one is
    the warning of the loop, said whole: what happened or was measured, the two things it can be, how to ask on time.
    False after it: the caller puts its words on the log at INFO, which nothing prints unless the robot's program sets
    logging up, and warns nothing - one loop, one warning, whichever module saw it first.
    WHY one warning: this module, stale.py and late.py each see the same slow loop, which would otherwise be told
    three times."""
    with _EXPLAIN_LOCK:
        if _EXPLAINED.is_set():
            return False
        _EXPLAINED.set()
        return True


def ms(seconds: float) -> str:
    """Seconds as whole milliseconds, as every sentence here says a time."""
    return f"{seconds * 1000.0:.0f} ms"


def declared(hz: float, replan: int) -> str:
    """Where the declared numbers have the next ask: action_chunk_replan_at steps at hz after the act before."""
    return f"action_chunk_replan_at={replan} at {hz:g} Hz asks at {ms(replan / hz)}"


def lines(*said: str) -> str:
    """A warning as short lines, one thing each - what was measured, what follows, what it can be, what to do, where it
    is said - none of them a sentence of many clauses."""
    return "\n".join(line for line in said if line)


def cap(line: str) -> str:
    """`line` begun with a capital, as a line of its own after a warning's first."""
    return line[:1].upper() + line[1:]


def causes(hz: float, replan: int) -> str:
    """The two things an ask later than declared can be - never which: the SDK sees when a robot asks, not how it plays
    its rows."""
    return f"Either the loop takes longer than {ms(1.0 / hz)} a step, or it asks later than step {replan}."


def fix(hz: float, valid: int, replan: int, stands: bool = False) -> str:
    """How to ask on time: at the replan step counted from each act's send, in the background, with nothing in the
    loop that waits - or, of a loop whose arm `stands` still for each answer, counted from when it came; and, where the
    robot cannot step that fast, each row played when the clock says it is due - bounded to the answer, the next asked
    once that row reaches the replan step - never each row for longer. Never a step to ask at, nor a rate to declare."""
    since = "since its answer came" if stands else "since its act was sent"
    ahead = f"Ask at step {replan}, counted from each act's send, in the background; keep camera reads out of the loop."
    after = (f"Ask at step {replan}, counted from when each answer came; keep camera reads out of the loop.",
             "An arm that plays on while act() waits: counted from each act's send, in the background.")
    return lines(*(after if stands else (ahead,)),
                 f"A robot that cannot step every {ms(1.0 / hz)} plays the row the clock says is due, not each row "
                 f"longer:",
                 f"row min(int(elapsed * {hz:g}), {valid - 1}), elapsed {since}; it asks again once "
                 f"that reaches {replan}.")


def held_up(hz: float, valid: int, replan: int, stands: bool = False) -> str:
    """What a warning gives as what it can be and what to do: where macOS runs this process in the background and
    holds its timers back (background(), read as it is said), that alone and how to run it in the foreground - neither
    asking earlier nor anything in the loop changes it; else the two things an ask later than declared can be, and how
    to ask on time."""
    held = background()
    if held is None:
        return lines(causes(hz, replan), fix(hz, valid, replan, stands))
    return lines(f"macOS runs this process in the background ({held}) and holds back its timers, so its loop sleeps "
                 f"longer than it asks.",
                 "Start it from a terminal window or an ssh session.",
                 "Not under a launchd job, another program running in the background, or a tmux server one of those "
                 "started.",
                 "A launchd job of your own: ProcessType Interactive. Started so, this says what else holds it up, if "
                 "anything does.")


def link(tail: str) -> str:
    """A warning's last line: where the docs show the loop, and how often it is said."""
    return f"{DOCS} {tail}"


def late_ask(interval_s: float, hz: float, valid: int, replan: int) -> bool:
    """Whether an ask `interval_s` after the one before is later than the declared numbers have it: replan steps at hz
    over it under ON_TIME, or as late as an answer's valid steps at hz - where, with replan close to valid, ON_TIME
    alone would let a loop that asks once each answer ran out go unsaid."""
    return interval_s > replan / (ON_TIME * hz) or interval_s >= valid / hz


def held_back(interval_s: float, waited_s: float, hz: float, replan: int) -> bool:
    """Whether an ask `interval_s` after the one before was the answer before's to time, not the robot's loop's: that
    answer came `waited_s` after its act, past a step before the replan step, and the ask within two steps of it - the
    docs' loop asks as it sees the answer, within a step - as a robot has one act on its way at a time. stale.py and
    late.py say such an ask as the answer's time, never as a loop's."""
    return waited_s > (replan - 1) / hz and interval_s - waited_s < 2.0 / hz


@dataclass(frozen=True)
class Asks:
    """What an episode's asks were, against its policy's declared numbers: `interval_s` the median time between two of
    them, of the `intervals` counted, `after` of those that came after the answer before had run out by those numbers,
    and `waited_s` the median time those acts' answers took - with the policy's `hz`, `valid` (action_chunk_valid_len)
    and `replan` (action_chunk_replan_at). Of a robot whose arm `stands` still for each answer, `interval_s` is counted
    from when the answer before came. Nothing in it says how the robot plays its rows."""
    interval_s: float
    hz: float
    valid: int
    replan: int
    intervals: int
    after: int = 0
    waited_s: Optional[float] = None
    stands: bool = False

    @property
    def late(self) -> bool:
        """Whether they are later than the declared numbers have them (late_ask)."""
        return late_ask(self.interval_s, self.hz, self.valid, self.replan)

    def measured(self) -> str:
        """What was measured, against where the declared numbers have it: a line."""
        return f"{self._asked()} (the median of its last {self.intervals}); {declared(self.hz, self.replan)}."

    def _asked(self) -> str:
        """When it asked, by what it is counted from."""
        if self.stands:
            return f"this robot asked again {ms(self.interval_s)} after each answer came"
        return f"this robot asked for each answer {ms(self.interval_s)} after the one before"

    def then(self) -> str:
        """What follows by the declared numbers: on_stale may be called before the next answer comes, the time an answer
        had to come shrunk to what is left of the one before; and where asks came after the answer before had run out,
        that by those numbers the arm had nothing left as it asked and waited for those answers, which on_stale does not
        watch at all (stale.py watches only an answer asked for while the one before still plays)."""
        runs = self.valid / self.hz
        ran = (f"By the declared numbers an answer runs out {ms(runs)} after its act was sent ({self.valid} rows at "
               f"{self.hz:g} Hz).")
        early = "on_stale may be called before the next answer comes"
        if not self.after:
            return lines(ran, f"So {early}: {ms(runs - self.interval_s)} left, where "
                              f"{ms((self.valid - self.replan) / self.hz)} were planned.")
        which = "Each of these asks" if self.after == self.intervals else f"{self.after} of these asks"
        waited = f" {ms(self.waited_s)} (the median)" if self.waited_s is not None else ""
        return lines(ran,
                     f"{which} came after that: by those numbers the arm had nothing to play, and waited{waited} for "
                     f"each answer.",
                     f"For the others, {early}." if self.after < self.intervals else "")

    @staticmethod
    def unwatched() -> str:
        """What an answer asked for once the one before ran out has watching it: no on_stale, and act() waiting for it
        until the act's time is up - said first, as nothing else tells a robot whose loop does so that its arm stands
        stopped while an answer does not come. What act() raises then, against a server whose policy hangs: Unavailable
        30 s on, its reason "waited", that the server is still running it (DirectConnection._still_running)."""
        return lines("on_stale does not watch an answer asked for once the one before ran out, not even one that never "
                     "comes.",
                     "Such an act waits in act(), which raises sequence_ai.errors.Unavailable once its time is up: "
                     "connect(timeout_s=), 30 s by default on a server of your own.")

    def short(self) -> str:
        """Its numbers alone, for a warning after the one that explained them."""
        return f"{self._asked()}; {declared(self.hz, self.replan)}, as said before."

    def explained(self) -> str:
        """The warning an episode's asks later than the declared numbers are said in, the one of its loop
        (explain_once): what was measured, what follows by the declared numbers - of on_stale, which an arm that stands
        still for its answers has no use for - the two things it can be, how to ask on time."""
        what = held_up(self.hz, self.valid, self.replan, self.stands)
        if self.stands:
            return lines(self.measured(), what, link(_TAIL))
        if self.after:

            return lines(self.unwatched(), cap(self.measured()), self.then(), what, link(_TAIL))
        return lines(self.measured(), self.then(), what, link(_TAIL))


def plays_of(plays: Any) -> Optional[tuple]:
    """(hz, action_chunk_valid_len, action_chunk_replan_at) as connect answered them, where its asks can be counted by
    them: a rate, a valid length, and a replan step before the last valid one (one at it waits for every answer by its
    declared numbers, as it is meant to, and plays no row between its asks); None else."""
    if not isinstance(plays, dict):
        return None
    hz, valid, replan = plays.get("hz"), plays.get("action_chunk_valid_len"), plays.get("action_chunk_replan_at")
    if isinstance(hz, bool) or not isinstance(hz, (int, float)) or hz <= 0:
        return None

    def whole(n: Any) -> bool:
        return isinstance(n, int) and not isinstance(n, bool) and n > 0

    if not whole(valid) or not whole(replan) or replan >= valid:
        return None
    return float(hz), valid, replan


class Pace:
    """One Policy's robot, its asks read (see the module): asked() as an act goes, answered() as its answer comes,
    failed() as it raises, ended() as its episode ends; late() the episode's asks where they are later than the
    declared numbers have them, seen() the last two asks and last_ask() the last one as they were (what stale.py says
    as an answer runs out), known() whether enough of the episode was counted to say, rows_per_s() replan steps over
    the median time between asks, stands() whether its arm stands still for its answers. Thread-safe: acts and the stale
    watch read it from their own threads. Nothing here moves a deadline."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._kept: deque = deque(maxlen=_KEPT)
        self._standing = False
        self._waits: deque = deque(maxlen=_KEPT)
        self._last: Optional[tuple] = None
        self._came: Optional[float] = None
        self._after = False
        self._plays: Optional[tuple] = None
        self._seen: Optional[tuple] = None
        self._fresh = True
        self._behind = False

        self._still = self._stands = False
        self._soon = False

    def asked(self, playing: bool, plays: Any, stood: float = 0.0, still: bool = False) -> None:
        """An act sent now, with an answer playing (`playing`) or none, its policy playing as `plays` says: the interval
        since the act before counted where the robot's own loop set this send, and kept as the last pair of asks
        wherever both were of the episode; then the episode's asks said where they just fell behind or caught up. An
        episode's first act is sent with nothing playing whatever `playing` says: the interval after it, its answer
        waited for, is no ask of the loop's. `stood`: how long its arm stood still for the answer it plays, where it went
        on from the row it had stopped at (act/policy.py _arm_watched): the answer's time, not the loop's, so it is no
        part of the interval. `still`: whether the robot's own loop asks, on its thread, its arm still till the answer
        comes: after another such act, the interval is counted from when that one's answer came. The second in a row to
        go more than a step before the rows till its replan step can have been played is none: another thread plays
        them. One alone - an answer dropped, a first act to warm up - is no interval of the loop's."""
        now = self._clock()
        read = plays_of(plays)
        said: Optional[tuple] = None
        with self._lock:
            last, came = self._last, self._came
            seen: Optional[tuple] = None
            self._after = False
            soon = still and playing and None not in (read, came) and now - came < (read[2] - 1) / read[0]
            still, self._soon = still and not (soon and self._soon), soon
            self._stands, self._still = still and self._still, still
            if read is not None and self._stands and playing and not soon and None not in (last, came) and read[2] > 1:

                self._keep(now - came, False)
            if read is not None and last is not None and last[1] and came is not None and now > last[0]:
                hz, valid, replan = read
                interval, waited = now - last[0] - stood, came - last[0]
                seen = (interval, waited)



                if replan > 1 and waited <= (replan - 1) / hz and not self._stands:
                    self._after = interval >= valid / hz
                    self._keep(interval, self._after)
            if read is not None and read != self._plays:

                self._kept.clear()
                self._waits.clear()
                self._plays, self._behind, seen, self._after = read, False, None, False
            self._seen = seen
            self._last, self._came = (now, playing and not self._fresh), None
            self._fresh = False
            said = self._turned()
        if said is not None:
            self._say(*said)

    def _keep(self, interval: float, after: bool) -> None:
        """Under the lock: an interval counted. Those of the other kind go: one counted from an act's send and one from
        its answer make no median together."""
        if self._standing is not self._stands:
            self._kept.clear()
            self._waits.clear()
            self._standing, self._behind = self._stands, False
        self._kept.append((interval, after))

    def _asks(self) -> Optional[Asks]:
        """Under the lock: the episode's asks as its counted intervals say them, once _AT_LEAST are in; None before, and
        while it asks the other way than as those were counted."""
        if self._plays is None or len(self._kept) < _AT_LEAST or self._standing is not self._stands:
            return None
        hz, valid, replan = self._plays
        after = sum(1 for _, a in self._kept if a)
        return Asks(statistics.median(i for i, _ in self._kept), hz, valid, replan, intervals=len(self._kept),
                    after=after, waited_s=statistics.median(self._waits) if after and self._waits else None,
                    stands=self._standing)

    def _turned(self) -> Optional[tuple]:
        """Under the lock: whether the episode's asks just fell behind the declared numbers, or caught up again (back at
        CAUGHT_UP, and before an answer ran out) - ("behind" or "caught up", Asks), to be said outside the lock - or
        None: one line a change, never one an act."""
        asks = self._asks()
        if asks is None:
            return None
        if asks.late and not self._behind:
            self._behind = True
            return ("behind", asks)
        caught = asks.interval_s <= asks.replan / (CAUGHT_UP * asks.hz) and asks.interval_s < asks.valid / asks.hz
        if caught and self._behind:
            self._behind = False
            return ("caught up", asks)
        return None

    def _say(self, what: str, asks: Asks) -> None:
        """An episode's asks fell behind or caught up: on the log each time. The first fall in this process is its
        loop's, said in the warning of that loop unless stale.py or late.py said it first (explain_once), its log line
        at INFO then - printed beside that warning, with no logging set up, it would be the same loop told twice. Later
        falls are a line on the log at WARNING alone, so a robot that falls behind episode after episode is not told the
        same at each. Python prints a WARNING record of a logger no handler takes (logging.lastResort), an INFO one
        never."""
        if what == "caught up":
            _log.info("this robot asks again %s after each answer came, within %s" if asks.stands else
                      "this robot asks for its answers %s after the one before again, within %s",
                      ms(asks.interval_s), declared(asks.hz, asks.replan))
            return
        fell = ("this robot asked again after each of its last %d answers came, %s after it this episode, later "
                if asks.stands else
                "this robot asked for each of its last %d answers %s after the one before this episode, later ")
        fell += "than %s - on_stale and late answers are timed by the declared numbers all the same"
        said = (asks.intervals, ms(asks.interval_s), declared(asks.hz, asks.replan))

        with _SAID_LOCK:
            first = not _SAID.is_set()
            _SAID.set()
        if not first:
            _log.warning(fell, *said)
            return
        _log.info(fell, *said)
        if explain_once():
            warn(asks.explained(), line=False)

    def answered(self, began: bool = False) -> None:
        """The act sent last was answered now - its time kept where it was asked after the one before ran out, as how
        long the arm waited for it by the declared numbers (Asks.then). `began`: its rows could begin only as it came
        (act/policy.py _arm_watched), so the robot counts its steps to the next ask from now, as after an episode's
        first: the two are no pair of asks."""
        with self._lock:
            if self._last is not None and self._came is None:
                self._came = self._clock()
                if self._after:
                    self._waits.append(self._came - self._last[0])
                if began:
                    self._last = (self._last[0], False)

    def failed(self) -> None:
        """The act sent last raised: no answer, and the interval after it is no ask of the loop's, nor a pair of
        asks."""
        with self._lock:
            self._last, self._came, self._seen, self._after = None, None, None, False

    def ended(self) -> None:
        """Its episode ended: its intervals go with it - the next episode is measured anew - and its next act is that
        episode's first, sent with nothing playing."""
        with self._lock:
            self._last, self._came, self._seen, self._after = None, None, None, False
            self._kept.clear()
            self._waits.clear()
            self._fresh, self._behind = True, False

    def stands(self) -> bool:
        """Whether its robot's arm stands still for its answers: its own loop asked the last two on its thread."""
        with self._lock:
            return self._stands

    def known(self) -> bool:
        """Whether enough of the episode's intervals were counted to say its asks, late or not."""
        with self._lock:
            return self._asks() is not None

    def rows_per_s(self) -> Optional[float]:
        """action_chunk_replan_at steps over the median time between the episode's counted asks - rows a second only
        for a loop that plays that many rows between two asks, which the SDK cannot see, so never said - once _AT_LEAST
        are in; None before, after an episode's end, and after a new declaration until they are again. Read-only."""
        with self._lock:
            asks = self._asks()
        return asks.replan / asks.interval_s if asks is not None else None

    def late(self) -> Optional[Asks]:
        """The episode's asks where they are later than the declared numbers have them; None where they keep to them,
        or not enough was counted to say."""
        with self._lock:
            asks = self._asks()
        return asks if asks is not None and asks.late else None

    def seen(self) -> Optional[tuple]:
        """The last two asks as they were - (the time between them, the first one's answer time, (hz, valid, replan)) -
        whether or not that answer could have held the second back; None where they are no pair: after an act sent with
        nothing playing, one that raised, an episode's end or a new declaration."""
        with self._lock:
            if self._seen is None or self._plays is None:
                return None
            return self._seen + (self._plays,)

    def last_ask(self) -> Optional[tuple]:
        """The act sent last as it was - (when it went, its answer's time or None, (hz, valid, replan)) - or None: none
        this episode, or it raised, or its policy declares nothing its asks can be counted by."""
        with self._lock:
            if self._last is None or self._plays is None:
                return None
            sent = self._last[0]
            return sent, None if self._came is None else self._came - sent, self._plays
