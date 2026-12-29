"""
A worker its robot was cut from, dialed again: several connections to it, one a moment after another, until one opens.

In one sentence: a dial goes at once and one more every so often while none has opened → those whose TCP connection is
there go on in turn, AT_ONCE on each line and then one every EVERY_S (Dial.turn) → the first to open whole - TLS, the
pinned certificate, the stream's upgrade answered - is the robot's, and the others go no further → what says the worker
is not there to dial (refused, another certificate, its secret turned away) ends it at once.
WHY several: a line that was silent for a second loses the SYN of a dial made meanwhile, and TCP sends it again 1 s on,
then 3, then 7: a robot that dials once waits seconds past the moment its line is back. One every EVERY_S finds it back
within that.
WHY in turn: a line that held what was sent on it lets all of the dials through at once, twenty and more. A worker keeps
a robot 8 streams and an address 16 connections in their handshakes, and an older one ended the oldest for each more: the
one the robot had just opened. One that got through and waits here costs its worker nothing.
WHY the last made first: the system takes the time a line held a connect for the round trip there, and waits half as long
again and more before it sends anew what that connection loses: 1.6 s for an act, on a dial 0.9 s old.
Only openings are here: no act is sent, or sent again, because of a dial.
"""
from __future__ import annotations

import math
import queue
import ssl
import threading
import time
from typing import Any, Callable, Optional

from ..errors import CertPinError
from . import proxy as _proxy
from . import worker_addresses as _addresses
from . import worker_stream as _stream


EVERY_S, OFTEN_S, LATER_S = 0.2, 3.0, 1.0

DIAL_S = 10.0


AT_ONCE = 2


HELD_S, MEET_S = 2 * EVERY_S, 0.02

_THROUGH = object()


def turned_away(why: Optional[BaseException]) -> bool:
    """Whether `why`, what stopped a dial, says that the worker the robot was on is not there to dial again: refused
    where its stream had been open, another certificate shown, its upgrade refused - or, past the handshake that proves
    it was reached, closed unanswered. A dial that ran out of time, met no route or a reset, or a proxy that did not
    make it, says nothing of the worker."""
    if isinstance(why, _addresses.NoneOpened):
        return bool(why.met) and turned_away(why.met[0][1])
    if isinstance(why, _stream.StreamRefused):
        return why.status < 500
    if isinstance(why, _stream.StreamClosed):
        return True
    seen: Optional[BaseException] = why
    for _ in range(8):
        if seen is None or isinstance(seen, _proxy.ProxyFailed):
            return False
        if isinstance(seen, (ConnectionRefusedError, CertPinError, ssl.SSLCertVerificationError)):
            return True
        seen = seen.__cause__ or seen.__context__
    return False


def _next_dial(now: float) -> float:
    return EVERY_S if now < OFTEN_S else LATER_S


class Dial(threading.Event):
    """One of first_dial's dials, as the connections it makes hear of the others: set once another dial is the robot's,
    or nobody waits for any - they go no further then."""

    def __init__(self, race: "_Race") -> None:
        super().__init__()
        self._race = race

    def through(self) -> None:
        """A connection of its got past its TCP connect: first_dial looks at once whether it is waited for still."""
        self._race.came.put(_THROUGH)

    def turn(self, line: Optional[str], trip_s: float = 0.0) -> None:
        """Waits, with a connection by `line` past its TCP connect, till that may go on: AT_ONCE do as they come, then
        one every EVERY_S, the one that got through last - the line was there for it a moment ago. One that the line held,
        by its round trip (`trip_s`, 0: not known), goes behind those it held for less, or not (HELD_S). At once where the
        race is over: this dial is the robot's by another line, or is set."""
        race, me = self._race, _Through(trip_s if trip_s >= HELD_S else 0.0)
        with race.changed:
            waiting = race.waiting.setdefault(line, [])
            waiting.append(me)
            race.changed.notify_all()
            while not race.over:
                now, place = time.monotonic(), race.due.get(line, -math.inf)
                goes = min(reversed(waiting), key=lambda one: one.held_s)
                due = max(place, waiting[0].at + MEET_S) if goes.held_s else place
                if goes is me and now >= due:
                    race.due[line] = max(place, now - (AT_ONCE - 1) * EVERY_S) + EVERY_S
                    break
                race.changed.wait(due - now if now < due else None)
            waiting.remove(me)
            race.changed.notify_all()

    def failed(self, line: Optional[str]) -> None:
        """A connection of its by `line` that had gone on did not open: another may in its place."""
        with self._race.changed:
            self._race.due[line] = self._race.due.get(line, 0.0) - EVERY_S
            self._race.changed.notify_all()


class _Through:
    """A connection that got through at `at`, and waits for its turn; its line held it for `held_s`, 0: it did not."""

    __slots__ = ("held_s", "at")

    def __init__(self, held_s: float) -> None:
        self.held_s, self.at = held_s, time.monotonic()


class _Race:
    """What the dials of one first_dial share, under one lock."""

    def __init__(self) -> None:
        self.changed, self.came, self.over = threading.Condition(), queue.SimpleQueue(), False
        self.dials: set = set()

        self.due: dict = {}
        self.waiting: dict = {}

    def dial(self) -> Dial:
        made = Dial(self)
        with self.changed:
            self.dials.add(made)
        return made

    def end(self, won: Optional[Dial] = None) -> None:
        """None of the dials goes any further, but `won`, whose other lines open yet."""
        with self.changed:
            if not self.over:
                self.over = True
                for dial in self.dials - {won}:
                    dial.set()
                self.changed.notify_all()


def first_dial(dial: Callable[[float, Dial], Any], close: Callable[[Any], None], timeout_s: float,
               ended: Callable[[], bool], every: Callable[[float], float] = _next_dial,
               hold: Callable[[], bool] = lambda: False, stops: Callable[[BaseException], bool] = turned_away) -> Any:
    """What the first of the dials to open made (`dial(bound_s, its Dial)`, each on a thread of its own), within
    `timeout_s` in all; one that opens after it goes to `close`. What stopped the last of them when none opened, at once
    where it `stops` the others too: it says that the worker is not there (turned_away). `ended()`: nobody waits for them
    any more. `every(s)`: how long after a dial made `s` seconds in the next one goes, as it says till then, once
    `hold()` is over."""
    race = _Race()
    won: list = []
    last: list = []
    began, went = time.monotonic(), -math.inf

    def run(bound: float, mine: Dial) -> None:
        made = met = None
        try:
            made = dial(bound, mine)
        except Exception as exc:
            met = exc
        with race.changed:
            race.dials.discard(mine)
            late = race.over
            if met is None and not late:
                won.append(made)
                race.end(mine)
        if not late:
            race.came.put(met)
        elif met is None:
            close(made)
        met = None

    while True:
        now = time.monotonic() - began
        if now >= timeout_s or ended():
            race.end()
            if won:
                return won[0]
            raise last.pop() if last else TimeoutError("not opened in time")
        due = went + every(max(0.0, went))
        if now >= due and not hold():
            went = now
            threading.Thread(target=run, args=(max(0.001, min(DIAL_S, timeout_s - now)), race.dial()), daemon=True,
                             name="seq-stream-dial").start()
            continue
        try:
            met = race.came.get(timeout=min(max(0.05, due - now), timeout_s - now, 0.25))
        except queue.Empty:
            continue
        if met is _THROUGH:
            continue
        last[:], met = [met], None
        if last[0] is None:
            return won[0]
        if stops(last[0]):
            race.end()
            if won:
                return won[0]
            raise last.pop()
