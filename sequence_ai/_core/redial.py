"""
A worker its robot was cut from, dialed again: several connections to it, one a moment after another, until one opens.

In one sentence: a dial goes at once and one more every so often while none has opened → the first to open whole - TLS,
the pinned certificate, the stream's upgrade answered - is the robot's, and any other that opens is closed → what says
the worker is not there to dial (refused, another certificate, its secret turned away) ends it at once.
WHY several: a line that was silent for a second loses the SYN of a dial made meanwhile, and TCP sends it again 1 s on,
then 3, then 7: a robot that dials once waits seconds past the moment its line is back. One every EVERY_S finds it back
within that.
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


def first_dial(dial: Callable[[float, threading.Event], Any], close: Callable[[Any], None], timeout_s: float,
               ended: Callable[[], bool], every: Callable[[float], float] = _next_dial,
               hold: Callable[[], bool] = lambda: False, stops: Callable[[BaseException], bool] = turned_away) -> Any:
    """What the first of the dials to open made (`dial(bound_s, over)`, each on a thread of its own), within `timeout_s`
    in all; one that opens after it goes to `close`. `over` is set once it ended: a dial past its TCP connect then goes
    no further. What stopped the last of them when none opened, at once where it `stops` the others too: it says that
    the worker is not there (turned_away). `ended()`: nobody waits for them any more. `every(s)`: how long after a dial
    made `s` seconds in the next one goes, as it says till then, once `hold()` is over."""
    over, deciding, came = threading.Event(), threading.Lock(), queue.SimpleQueue()


    over.through = lambda: came.put(_THROUGH)
    won: list = []
    last: list = []
    began, went = time.monotonic(), -math.inf

    def run(bound: float) -> None:
        made = met = None
        try:
            made = dial(bound, over)
        except Exception as exc:
            met = exc
        with deciding:
            late = over.is_set()
            if met is None and not late:
                won.append(made)
                over.set()
        if not late:
            came.put(met)
        elif met is None:
            close(made)
        met = None

    while True:
        now = time.monotonic() - began
        if now >= timeout_s or ended():
            with deciding:
                over.set()
            if won:
                return won[0]
            raise last.pop() if last else TimeoutError("not opened in time")
        due = went + every(max(0.0, went))
        if now >= due and not hold():
            went = now
            threading.Thread(target=run, args=(max(0.001, min(DIAL_S, timeout_s - now)),), daemon=True,
                             name="seq-stream-dial").start()
            continue
        try:
            met = came.get(timeout=min(max(0.05, due - now), timeout_s - now, 0.25))
        except queue.Empty:
            continue
        if met is _THROUGH:
            continue
        last[:], met = [met], None
        if last[0] is None:
            return won[0]
        if stops(last[0]):
            with deciding:
                over.set()
            if won:
                return won[0]
            raise last.pop()
