"""
A robot cut from its worker for a moment, or whose lease comes due, while the platform is slow to answer, acts on: its
worker is there, reached directly, and checks the robot's secret, not the platform.

In one sentence: an act its worker left unanswered, with no standby to go to → that worker is dialed again (redial) and,
beside it, the platform is asked on a thread of its own → whichever comes first has the act, sent again under its
request id, which its worker runs once → what the platform says later is taken all the same: its worker's lease at once,
another worker it has the robot on before the robot's next act.
WHY beside: the platform knows that a worker went, and names another; the worker knows that it is there. A robot that
asked the platform alone stood still for as long as that took, for a line silent for a second; one that dialed alone
would never leave a machine that went.
WHY the platform's word decides still: the robot's seat is where the platform last said. An answer to what was asked
before a later answer, or before the act went to a standby, is old news, and dropped. A worker the platform told the
robot to leave, holds it no seat on, or that turned its dial away is not dialed (_may_dial): its robot waits for the
platform, as ever.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any, Optional

from ..errors import InternalError, NewVersion, Unavailable
from . import seat as _seat
from .capacity import SHORTFALL
from .connect_trace import ConnectTrace
from .redial import EVERY_S
from .reporting import error_of
from .worker_transport import _WorkerGone, _WorkerTransport

_log = logging.getLogger("sequence_ai._core.direct")




DIAL_FOR_S = 6.0

ASK_AGAIN_S = 2.0


DIALED_BACK_MOST = 3

UNHEARD_MOST_S = 3600.0


NO_WORKER = frozenset((*SHORTFALL, "worker_failed", "gpu_limit_reached", "container_limit_reached", "containers_busy",
                       "platform_full"))


class _Ask:
    """One POST /v1/act/connect out on a thread of its own - an act's reconnect, or a lease's renewal - and what came of
    it. Its answer carries a worker's secret: nothing of it is ever said."""

    __slots__ = ("n", "renewal", "trace", "lost", "sent_at", "ms", "body", "error", "done", "taken", "made")

    def __init__(self, n: int, trace: Optional[ConnectTrace], lost: Optional[str]) -> None:
        self.n, self.trace, self.renewal = n, trace, trace is None
        self.lost = lost
        self.sent_at, self.ms = time.monotonic(), 0.0
        self.body: Any = None
        self.error: Optional[Exception] = None
        self.done = False
        self.taken = False
        self.made: Optional[_WorkerTransport] = None


class _SameWorker:
    """The half of DirectConnection that goes back to the worker the robot was on, and asks the platform behind its acts
    (module docstring). The connection's lock, worker, seat and episodes are DirectConnection's."""

    def _begin(self) -> None:
        """What this half keeps, as the connection is made."""
        self._asked_n = 0

        self._asks_out, self._told = 0, threading.Event()
        self._told.set()
        self._heard_n = 0
        self._moved: Optional[_Ask] = None
        self._dialing: Optional[queue.SimpleQueue] = None
        self._dialable: Optional[_WorkerTransport] = None
        self._dialed_back = 0
        self._renew_first = False
        self._stays: Optional[tuple[_WorkerTransport, float]] = None
        self._answered_at: Optional[float] = None



    def _heard_to(self, n: int) -> None:
        """Connect `n`'s answer is taken, or the act went elsewhere since: what was asked before it is old news. Under
        _lock."""
        self._heard_n = max(self._heard_n, n)
        if self._moved is not None and self._moved.n < self._heard_n:
            self._drop_moved()

    def _drop_moved(self) -> None:
        """No act goes to the worker the platform named last (_moved), if any: its connection closed - not the one to
        the worker the robot moved off by itself, which its next answer may name again (_drop_left). Under _lock."""
        dropped, self._moved = self._moved, None
        if (dropped is None or dropped.made is None
                or (self._left is not None and dropped.made is self._left[0])):
            return
        dropped.made.close()

    def _names_worker(self, body: Any) -> bool:
        """Whether a connect's answer names the worker the robot is on, or was cut from (`gone`): its address, and the
        version it runs. Never its secret, which the platform signs anew each day: the one held is good as long as it
        says, and a dial turned away for it has the platform's (_dial_again)."""
        try:
            return (self._worker is not None and self._epoch is not None
                    and (body.get("lease") or {}).get("epoch") == self._epoch
                    and self._worker._base == str(body["worker_url"]).rstrip("/"))
        except (KeyError, TypeError, AttributeError):
            return False

    @staticmethod
    def _unsaid(exc: BaseException, renewal: bool = False) -> bool:
        """Whether `exc`, what a connect met, says nothing of where the robot's seat is: the platform not reached,
        erring or busy, or its worker not answering the platform's own look just now - which names no stage of a start.
        Of a `renewal`, any that puts the robot in no line, as ever (_maybe_renew)."""
        if isinstance(exc, InternalError):
            return True
        if not isinstance(exc, Unavailable) or exc.queued:
            return False
        return renewal or (exc.details.get("stage") is None and exc.details.get("reason") not in NO_WORKER)

    def _ask_behind(self, trace: Optional[ConnectTrace] = None, lost: Optional[str] = None) -> _Ask:
        """The platform asked where the robot's seat is, on a thread of its own: an act's reconnect (`trace`, its
        connect's), else the lease's renewal - `lost`, for a robot whose worker is silent and that makes no act
        (direct_observe._ask_unacted): it goes to another the platform names at once (_heard), and any other answer, or
        none, leaves it where it is. Under _lock."""
        renewal = trace is None
        request = self._connect_request(move=False, again=(lost is not None or not renewal) and self._connected_once,
                                        measures=not renewal)
        ask = _Ask(self._asked_n, trace, lost if renewal else self._lost_why)
        self._asks_out += 1
        if renewal:
            self._renewing = True
        threading.Thread(target=self._ask_platform, args=(ask, request), daemon=True, name="seq-ask-platform").start()
        return ask

    def _ask_platform(self, ask: _Ask, request: dict) -> None:
        from .direct import _RENEW_AHEAD_TIMEOUT_S

        try:
            if ask.trace is not None:
                ask.sent_at = ask.trace.attempt()
                ask.body, ask.sent_at = self._timed_again("/v1/act/connect", request, ask.sent_at, ask.trace)
            else:

                anew: dict = {"ended": self._closing} if ask.lost is not None else {}
                ask.body = self._gateway.post("/v1/act/connect", request,
                                              timeout_s=min(float(self._timeout_s), _RENEW_AHEAD_TIMEOUT_S), **anew)
        except Exception as exc:
            ask.error = exc.with_traceback(None)
        ask.ms = (time.monotonic() - ask.sent_at) * 1000.0
        with self._lock:
            if ask.renewal:
                self._renewing = False
            closing = self._closing()
            if not closing:
                self._heard(ask)
            ask.done = True
            if self._dialing is not None:
                self._dialing.put(None)
        if not closing and ask.renewal and self._switched:
            self._report_switch()
        if closing:
            _seat._give_back(self._hold)
        self._asked_out()

    def _asked_out(self) -> None:
        """One of _asks_out ended: the gateway of a connection closed meanwhile closed with the last."""
        with self._lock:
            self._asks_out -= 1
            last = self._closed and not self._asks_out
        if last:
            self._gateway.close()

    def _closing(self) -> bool:
        """Whether the robot gave its seat back for good: closed, or a Policy.close() still waiting for its act and its
        reports."""
        return self._closed or not self._give_back.alive

    def _heard(self, ask: _Ask) -> None:
        """What the platform answered `ask`, taken: the lease of the worker the robot is on now; another worker's
        connection opened, for the next act to go to (_take_moved) - or the one still open to the worker it moved off
        by itself, where its seat did not follow it; a refusal left for the next act to meet - a
        renewal's asked again before it goes, a reconnect's with no worker till the platform names one. Under _lock."""
        moved, unacted = self._moved, ask.renewal and ask.lost is not None
        if ask.n < self._heard_n:
            return
        ask.taken = True
        exc = ask.error
        if exc is not None:
            if unacted:
                self._note_unacted(exc)
            if self._unsaid(exc, ask.renewal):
                if ask.renewal and not unacted:
                    self._missed_renewal(exc)
                return
            self._heard_to(ask.n)
            if isinstance(exc, NewVersion):
                self._ended = exc.details
            if ask.renewal:
                self._renew_first = True
            elif self._worker is not None:
                self._worker.gone, self._dialable, self._lost_last = True, None, exc
                self._worker.replaced = True
            return
        if unacted:
            self._no_worker = None
        try:
            if self._names_worker(ask.body):
                self._heard_to(ask.n)
                self._connect_answer(ask.body, renew=True, move=False, connect_ms=ask.ms)
            elif moved is not None and moved.made.same(ask.body["worker_url"], ask.body["direct_secret"]):

                moved.n, moved.body, moved.lost = ask.n, ask.body, moved.lost or ask.lost
                moved.made.answers_on(ask.body.get("worker_urls"))
                self._heard_to(ask.n)
            else:
                left = self._left[0] if self._left is not None else None
                back = left is not None and left.same(ask.body["worker_url"], ask.body["direct_secret"])
                ask.made = left if back else self._made(ask.body, ask.ms)
                self._heard_to(ask.n)
                self._moved = ask
            if unacted:
                self._go_unacted()
        except Exception as exc:
            _log.debug("a connect's answer was not taken (%s)", type(exc).__name__)

    def _take_moved(self) -> bool:
        """The worker the platform has the robot on by now, gone to (_heard): the robot's connection is that one's from
        here, its episode read back there or begun anew, as after any connect that names another (_carries_on). Whether
        there was one. Under _lock."""
        from . import marked_observe as _marked

        ask, self._moved = self._moved, None
        if ask is None:
            return False
        trace = ask.trace if ask.trace is not None and not ask.trace.done else None
        if trace is not None:
            trace.connected(ask.sent_at, ask.body.get("timing"))
        self._lost_why = ask.lost
        self._connect_answer(ask.body, renew=False, move=False, connect_ms=ask.ms, made=ask.made)
        self._traced(trace)
        _marked.force(self)
        return True



    def _has_place(self, worker: _WorkerTransport) -> bool:
        """Whether the robot's place is on `worker` by the last it was told: the platform holds its seat, and neither it
        nor the worker said the robot is to leave. Under _lock."""
        return (worker is self._worker and self._seat_kept and self._ended is None
                and not isinstance(self._rotate, dict) and worker.leaving_since is None)

    def _may_dial(self, worker: _WorkerTransport) -> bool:
        """Whether the robot may go back to `worker`, which left its act unanswered, by dialing it: its place is there
        (_has_place), on a worker of the platform's whose stream was open before, that turned no dial away; and not gone
        back to DIALED_BACK_MOST times with no act answered. Under _lock."""
        return (self._has_place(worker) and not getattr(self._gateway, "own", False) and bool(worker._opened_at)
                and not worker.turned_away and self._dialed_back < DIALED_BACK_MOST)

    def _none_answers(self, worker: _WorkerTransport) -> bool:
        """Whether the robot's own line is out as far as anything says, its standby as silent as its `worker`, which an act
        waited for: left then for the next act to dial (_dial_again), as an answer is of no use to this one any more."""
        with self._lock:
            if (self._worker is not worker or self._spare() is None or self._failover() is not None
                    or self._moved is not None or not self._may_dial(worker)):
                return False
            self._begins_from_here()
            worker.gone, worker.unanswered, worker.stayed_s, self._dialable = True, True, 0.0, worker
            if self._stream is not None and self._stream_to is worker:
                self._has = worker, self._stream.carry_got()
            return True

    def _dial_again(self, stale: _WorkerTransport, tries: Optional[int]) -> Optional[bool]:
        """An act's reconnect while its worker may be there: `stale` dialed again and the platform asked beside it, the
        lock let go meanwhile as a connect's is (_ask_connect). True once the robot has a worker - this one, or the one
        the platform named; False where there is a standby by now - named, or there again - and this one does not open;
        None where its place there went meanwhile (_has_place), the platform to be asked for another. Raises what the
        platform refused; and, once this one was dialed for DIAL_FOR_S or turned the dial away, what the platform could
        not say, or that this one was not reached though the platform has the robot on it. Under _lock, taken once."""
        from ..act.waits import RUN_WAIT_S

        trace = self._traced_connect()
        came = self._dialing = queue.SimpleQueue()
        fresh, reached = stale.again(), self._port_reached()
        fresh.on_open = lambda worker: (reached(worker), came.put(None))
        fresh.prewarm()
        began = ask_at = time.monotonic()
        until = began + RUN_WAIT_S if self._waits_until is None else self._waits_until
        stayed_s, stale.stayed_s = stale.stayed_s, 0.0
        dial_until = min(began + max(ASK_AGAIN_S, DIAL_FOR_S - stayed_s), until)
        ask = same = unsaid = None
        waited, again_at = False, 0.0
        self._connecting = stale.dialed_anew = True
        try:
            while True:
                if ask is None and ask_at <= time.monotonic() < dial_until:
                    ask = self._ask_behind(trace)
                self._lock.release()
                try:
                    came.get(timeout=0.1)
                except queue.Empty:
                    pass
                finally:
                    self._lock.acquire()
                if self._closing():
                    raise _seat.Closed("connection was closed during reconnect")
                if self._take_moved() or self._worker is not stale:
                    return True
                if ask is not None and ask.done:
                    if not ask.taken:
                        wait_s = 0.0
                    elif ask.error is None:
                        same, unsaid, wait_s = ask, None, ASK_AGAIN_S
                        fresh.answers_on(ask.body.get("worker_urls"))
                    elif self._unsaid(ask.error):
                        unsaid, wait_s = ask.error, max(float(ask.error.retry_after_s or 0.0), ASK_AGAIN_S)
                    else:
                        self._refused_connect(ask.error, trace)
                        raise ask.error
                    ask, ask_at = None, time.monotonic() + wait_s
                    if unsaid is not None and 0.0 <= ask_at - dial_until < 1.0:
                        dial_until = ask_at + 0.2
                if not self._has_place(stale):
                    if ask is not None:
                        waited = True
                        continue
                    if not waited or unsaid is None:
                        return None
                    self._refused_connect(unsaid, trace)
                    raise unsaid
                over = fresh._stream_opening.is_set()
                if fresh.streaming:
                    self._go_back(stale, fresh, trace)
                    return True
                if fresh.turned_away:
                    stale.turned_away = True
                standby = self._failover() is not None and not self._standby.gone
                ended = over and fresh._stream is not None
                if (not over or ended) and time.monotonic() < (began + ASK_AGAIN_S if standby else dial_until):
                    if ended and time.monotonic() >= again_at:
                        fresh.prewarm()
                        again_at = time.monotonic() + EVERY_S
                    continue
                if standby:
                    trace.dropped()
                    return False
                if stale.turned_away and same is not None:

                    trace.connected(same.sent_at, same.body.get("timing"))
                    self._connect_answer(same.body, renew=False, move=False, connect_ms=same.ms)
                    self._traced(trace)
                    return True
                if ask is not None and time.monotonic() < until:
                    continue
                if not stale.turned_away:
                    self._dialable = stale
                if unsaid is not None:
                    if unsaid.retry_after_s:

                        unsaid.retry_after_s = max(1.0, ask_at - time.monotonic())
                    self._refused_connect(unsaid, trace)
                    raise unsaid

                lost = self._worker_unreached(_WorkerGone("the worker did not answer in time"), tries, stale,
                                              same is not None and same.ms < DIAL_FOR_S * 1000.0)
                self._trace = None
                trace.failed(error_of(lost), stage="tcp")
                raise lost
        finally:
            self._connecting = stale.dialed_anew = False
            self._dialing = None
            self._connected.notify_all()
            if self._worker is not fresh:
                fresh.close()

            fresh = ask = same = unsaid = lost = None

    def _go_back(self, stale: _WorkerTransport, fresh: _WorkerTransport, trace: ConnectTrace) -> None:
        """The robot goes on on its worker by `fresh`, the connection a dial opened: the same worker holds its episode,
        its lease and its seat, so nothing of them changes. Under _lock."""
        trace.dropped()
        self._trace = None
        fresh.on_open, fresh.ask = self._port_reached(), self._asker(fresh)
        self._worker, self._dialable, self._lost_why = fresh, None, None



        there = self._has[0] is stale and fresh.says_lost and fresh.switched is None
        self._has = fresh, self._has[1] if there else {}
        if fresh._resumes is None:
            fresh._resumes = stale._resumes
        for episode, (first, _, last) in self._away_from.items():


            self._away_from[episode] = (self._waits_from(episode) if first is None else first, None, last)
        if self._resumed is not None and self._resumed[1] is stale:
            self._resumed = (self._resumed[0], fresh)
        self._dialed_back += 1
        try:



            stale.close(cut=True)
        except Exception:
            pass



    def _missed_renewal(self, exc: Exception) -> None:
        """A renewal the platform could not answer: the robot acts on, and the next waits for its Retry-After, doubling
        while they keep failing. Under _lock."""
        from .direct import _RENEW_AGAIN_MAX_S, _RENEW_AGAIN_S

        self._renew_misses += 1
        wait = max(float(getattr(exc, "retry_after_s", None) or 0.0), _RENEW_AGAIN_S) * 2 ** (self._renew_misses - 1)
        self._renew_again_at = time.monotonic() + min(wait, _RENEW_AGAIN_MAX_S)
        if self._renew_misses == 1:
            _log.warning("the lease renewal was not answered (%s); acting on, and asking again", exc)

    def _asks_first(self) -> bool:
        """Whether an act whose lease came due waits for the platform before it goes: told to move, with no episode
        open; a renewal refused, or its deployment stopped; or - once, a platform that does not answer leaving it on its
        worker - its seat gone, by the platform's word or its own clock, and its worker perhaps too: not heard of for as
        long as a seat lasts, as by a machine that slept, or its stream ended. One whose worker answers acts on there
        while its seat is asked for: a platform that could not be reached for a minute lets go of every seat it holds,
        and takes seconds to answer all those robots at once. Under _lock."""
        if self._moves_or_refused():
            return True
        if self._renew_misses:
            return False
        heard = self._answered_at is not None and time.time() - self._answered_at < self._seat_ttl_s
        if self._seat_kept:
            return not (heard or self._may_hold())
        return not (heard and self._worker is not None and self._worker.streaming)

    def _moves_or_refused(self) -> bool:
        """Whether its lease's renewal is the next act's own: the move it was told to make, no episode open, or one that
        was refused, or its deployment stopped. Under _lock."""
        return self._renew_first or (self._rotate is not None and not self._episode_open)

    def _unheard_s(self) -> float:
        """How long the robot ran since the platform's last word on its seat: a machine that slept did not act on."""
        return time.monotonic() - self._kept_mono if self._kept_mono is not None else 0.0

    def _unheard(self, exc: Exception) -> Unavailable:
        """What an act raises once the robot acted on for UNHEARD_MOST_S with no word of the platform's."""
        said = Unavailable(
            f"the platform has not answered this robot for {self._unheard_s() / 60:.0f} min, so whether its worker is "
            f"still its own is not known, and it acts no further: {exc}", status=503, retryable=True,
            details={"reason": "platform_unheard", "unheard_s": round(self._unheard_s())},
            hint="hold the arm still, then observe() again and act(): the same policy goes on once the platform "
                 "answers")
        said.__cause__ = exc
        return said

    def _renew_behind(self) -> None:
        """From the seat keepalive's thread, after a beat the platform did not answer: the lease's renewal, once it is
        as near as _renew_ahead renews it, asked for on a thread of its own - the beats that keep the seat wait for
        nothing. Never raises."""
        from .direct import _RENEW_AHEAD_BEATS

        with self._lock:
            now, worker = time.monotonic(), self._worker
            ahead = _RENEW_AHEAD_BEATS * (self._keepalive_every_s or 20.0)
            if (self._closed or self._renewing or self._connecting or worker is None or worker.gone
                    or self._lease_deadline is None or now < self._lease_deadline - ahead or now < self._renew_again_at
                    or not self._seat_kept or self._moved is not None or self._moves_or_refused()):
                return
            self._ask_behind()
