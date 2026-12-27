"""
A connected session's seat, from the robot's side (sequence_ai/_core/direct.py's DirectConnection): what gives it back -
at close(), the end of a `with`, the connection's collection, the process's exit, or a signal that ends the process -
and the keepalive that holds it while the robot stays connected.

In one sentence: a DirectConnection holds what its seat needs by a _SeatHold, kept apart from the connection →
weakref.finalize gives the seat back (_give_back, POST /v1/act/release) when the connection is collected or the
process exits → a SIGTERM or SIGHUP that would end the process with no exit hook runs _on_end_signal first: each open
Policy's run reported (on_ending's hooks) and every open connection's seat given back (_LIVE), _GIVE_BACK_WAIT_S at
most - with ROS in the program, 3 s later (told_to_stop) → while it is open, its keepalive's thread (_keep_alive) beats
the platform every every_s by either clock, and again soon after a beat that did not reach it.
WHY a module of its own: it keeps sequence_ai/_core/direct.py under 1,500 lines; these hold a seat and end a process,
and reach a connection only through what it hands them.
"""
from __future__ import annotations

import atexit
import math
import os
import signal
import sys
import threading
import time
import weakref
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

from ..errors import SequencesError
from . import seat_left as _seat_left
from . import told_to_stop as _stop
from . import worker_addresses as _addresses

if TYPE_CHECKING:
    from .direct import DirectConnection
    from .transport import Transport


class Closed(SequencesError):
    """What an act under way ends on where its robot's close() stopped it: act() raises Interrupted in its place, on the
    thread that waits in it (act/waits._watched)."""


class _SeatHold:
    """What a connected session needs to give its seat back, held apart from its connection: the finalizer that gives it
    back when the connection is collected, or when the process exits, must hold no reference to the connection itself
    (one would keep it alive for ever)."""

    __slots__ = ("gateway", "model", "session", "pid", "sent", "until", "kept", "over")

    def __init__(self, gateway: Transport, model: str, session: str) -> None:
        self.gateway, self.model, self.session = gateway, model, session

        self.pid = os.getpid()

        self.sent = False
        self.until = math.inf
        self.kept: Optional[_seat_left.Kept] = None
        self.over: Optional[bool] = None

    def asks(self) -> None:
        """This session is about to ask the platform for a place, or whether it has one: it may hold one from here on. The
        first time, the seats of programs that died on this machine go back before it asks (seat_left): its disk is read
        and written then and as it ends, never while its robot moves."""
        if self.sent:
            return
        self.sent, self.over = True, None
        if not getattr(self.gateway, "own", False):
            aside(self._look, _seat_left.WITHIN_S)

    def holds_none(self) -> None:
        """The platform refused this session's one ask before it looked for a place for it: nothing to give back."""
        self.sent, self.over = False, True
        self._put_away()

    def _look(self) -> None:
        _seat_left.give_back(self.gateway)
        self.kept = _seat_left.keep(self.gateway.base_url, self.model, self.session)
        self._put_away()

    def _put_away(self) -> None:
        """Its file gone with its seat, or left to the next program where its seat was not given back: once it ended."""
        if self.over is not None and self.kept is not None:
            (self.kept.gone if self.over else self.kept.let_go)()








RELEASE_S = 5.0
RELEASE_TRY_S = 3.0
_RELEASE_AGAIN_S = (0.2, 0.5, 1.0, 1.5, 2.0)


def _give_back(hold: _SeatHold, within_s: float = RELEASE_S) -> bool:
    """Give `hold`'s seat back now (POST /v1/act/release) - or its place in line - instead of when it runs out, so the
    next robot in line starts at once. Called by close() and the end of a `with`, and - through weakref.finalize -
    when the connection is collected or the process exits without either: a robot whose program ends, or raises out,
    without close() does not hold its seat until it runs out. Once at most (the finalizer runs once); never in a
    process forked from the one that connected; best effort, never raises. One the platform did not answer just now is
    asked again, within `within_s` of the first ask (RELEASE_S; an act's own, as it reseats, one try's: _reseat); past it
    the seat runs out on its own. Whether the platform answered: it holds none of this session's then."""
    if not hold.sent or os.getpid() != hold.pid:
        return False
    from ..errors import Unavailable

    deadline = time.monotonic() + within_s
    for again in (*_RELEASE_AGAIN_S, None):
        left = deadline - time.monotonic()
        if left <= 0.05:
            return False
        try:
            hold.gateway.post("/v1/act/release", {"model": hold.model, "session": hold.session},
                              timeout_s=min(RELEASE_TRY_S, left))
            return True
        except Unavailable as exc:


            if again is None:
                return False
            pause = max(again, exc.retry_after_s or 0.0)
            time.sleep(max(0.0, min(pause, deadline - time.monotonic() - 0.05)))
        except Exception:
            return False
    return False


def _finally(hold: _SeatHold) -> None:
    """A connection's finalizer: its seat given back within what close(), or the process's exit, has for it
    (hold.until) - a round trip however late it runs. A seat that a connect brings after it has the whole of RELEASE_S
    (DirectConnection._no_seat_left)."""
    given = _give_back(hold, within_s=min(RELEASE_S, max(_END_OPEN_S, hold.until - time.monotonic())))
    if os.getpid() == hold.pid:
        hold.over = given
        if hold.kept is not None:
            aside(hold._put_away, _END_OPEN_S)


def aside(call: Callable[[], Any], within_s: float) -> None:
    """`call()` on a daemon thread of its own, waited for `within_s` at most: giving a seat back may look the platform's
    name up, or read a disk across a network, which no timeout of a request's bounds, and which on a network that is gone
    takes as long as the machine tries. Here where the process makes no more threads, as it ends (Python 3.12 on)."""
    thread = threading.Thread(target=call, daemon=True, name="seq-give-back")
    try:
        thread.start()
    except RuntimeError:
        call()
        return
    thread.join(within_s)




_LIVE: weakref.WeakSet[DirectConnection] = weakref.WeakSet()



_ENDING_SIGNALS = ("SIGTERM", "SIGHUP")


_END_OPEN_S = 0.3




_GIVE_BACK_WAIT_S = 5.0


SPARE_S = 2 * _END_OPEN_S



_ENDING: list[Callable[[str], None]] = []


def on_ending(hook: Callable[[str], None]) -> None:
    """Have `hook(reason)` called first when a signal ends the process (_on_end_signal)."""
    if hook not in _ENDING:
        _ENDING.append(hook)


_guarded = _guarded_exit = False
_guard_lock = threading.Lock()


def end_open() -> None:
    """Each episode open in this process ended on its worker, as the process ends without close() - at its exit
    (act/policy._end_reports, which a signal calls too) - on the streams open now, _END_OPEN_S at most for all of them:
    no connection and no thread made, which Python allows no more as it ends (3.12). Best effort, never raises.
    WHY: its seat goes back as it ends, but its episodes would not end, so a policy of one copy would keep the robot's
    next program waiting until the episode had had no act for 300 s - and a robot that gives its episode the same name
    each time would be answered from the last program's observations (act/episodes._id_for)."""
    until = time.monotonic() + _END_OPEN_S
    asked: list = []
    for conn in list(_LIVE):
        try:
            asked += conn.end_open(until)
        except Exception:
            continue
    for answered in asked:
        answered.wait(max(0.0, until - time.monotonic()))



exits_by: Optional[float] = None


def _exits() -> None:
    """The process's exit begins: what its open connections and Policies ask the network from here on - each seat given
    back by its finalizer, each reporter's last batch (act/policy._end_reports) - has _GIVE_BACK_WAIT_S for all of it,
    as a signal's end has."""
    global exits_by
    exits_by = time.monotonic() + _GIVE_BACK_WAIT_S
    for conn in list(_LIVE):
        conn._hold.until = min(conn._hold.until, exits_by - SPARE_S)


def longer(took_s: float) -> None:
    """The exit waited `took_s` for this machine's disk (act/record._end_all): none of the network's time."""
    global exits_by
    if exits_by is not None:
        exits_by += took_s
        for conn in list(_LIVE):
            conn._hold.until += took_s


def _guard_exit() -> None:
    """Have _exits run first of what this process's exit does: called once a finalizer is made, as exit hooks run last
    made first, and weakref makes its own with a process's first."""
    global _guarded_exit
    if not _guarded_exit:
        _guarded_exit = True
        atexit.register(_exits)


def _guard_signals() -> None:
    """Give back what this process's Policies hold when SIGTERM or SIGHUP ends it, too - not only at close(), the end
    of a `with`, collection or a normal exit: a process stopped by its manager runs no exit hook, and its seat, or its
    place in line, would hold up the robots behind it until it ran out. Installed once, when a Policy first asks for a
    place (a connect, or a ready() poll that names its session), from the main thread, and over a signal's default
    action only: a program that handles a signal itself keeps its own handler."""
    global _guarded
    _stop.look()
    if _guarded or threading.current_thread() is not threading.main_thread():
        return
    with _guard_lock:
        if _guarded:
            return
        _guarded = True
        for name in _ENDING_SIGNALS:
            sig = getattr(signal, name, None)
            if sig is None:
                continue
            try:
                if signal.getsignal(sig) is signal.SIG_DFL:
                    signal.signal(sig, _on_end_signal)
            except (ValueError, OSError):
                continue


def is_ours(signum: int) -> bool:
    return signal.getsignal(signum) is _on_end_signal


def guarded() -> list:
    """The signals that _on_end_signal has now."""
    has = (getattr(signal, name, None) for name in _ENDING_SIGNALS)
    return [sig for sig in has if sig is not None and is_ours(sig)]


def unguard() -> None:
    """In a process forked from this one, whose seats are none of its own (_SeatHold.pid): the signals end it by
    themselves again, until it asks for a place itself."""
    global _guarded, _guard_lock
    _guarded, _guard_lock = False, threading.Lock()
    for sig in guarded():
        signal.signal(sig, signal.SIG_DFL)


def heard_otherwise(signum: int, frame: Any = None, handed_on: bool = False) -> bool:
    """Whether a container's first process heard of `signum` by more than our handler: another's had it first and hands
    it on - in Python (`handed_on`), or in C, as rclpy's does - or it was raised again in the program itself (`frame`),
    as uvicorn does once it has stopped. Linux drops a signal's default action for that process, so it goes on after
    our handler, to stop its arm and end by itself."""
    if os.getpid() != 1:
        return False
    sent = getattr(getattr(frame, "f_code", None), "co_names", ())
    if handed_on or "raise_signal" in sent or "kill" in sent:
        return True
    try:
        import ctypes


        now, pythons = (ctypes.c_void_p * 64)(), (ctypes.c_void_p * 64)()
        libc = ctypes.CDLL(None)
        libc.sigaction(int(signum), None, now)
        libc.sigaction(int(signal.SIGHUP if signum != signal.SIGHUP else signal.SIGTERM), None, pythons)
        return now[0] != pythons[0]
    except Exception:
        return False


def _on_end_signal(signum: int, frame: Any) -> None:
    """SIGTERM / SIGHUP: with ROS in the program, it has its time to end by itself (told_to_stop). Else its open
    Policies are done with (_say_over) and it ends as the signal would have, its default action raised again."""
    _stop.stay()
    by = sys._getframe().f_back
    handed_on = by is not frame
    otherwise = heard_otherwise(signum, frame, handed_on)
    theirs = handed_on and not _stop.is_rospys(getattr(by, "f_globals", {}).get("__name__"))
    if not otherwise and not theirs and _stop.takes(signum):
        return
    _say_over(signum)
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


    if not otherwise:
        os._exit(128 + signum)


def end_now(signum: int) -> None:
    """The program ended as `signum` would have ended it, on a thread of ours (told_to_stop): its open Policies done
    with first, unless its own exit is at that already. Its main thread stands still meanwhile, in _on_end_signal, as
    it does in a program with no ROS."""
    if exits_by is not None:
        time.sleep(max(0.0, exits_by - time.monotonic()))
    _stop.over = True
    try:
        if is_ours(signum) or _stop.rospy_has(signum):
            signal.pthread_kill(threading.main_thread().ident or 0, signum)
        _say_over(signum)
        import ctypes

        ctypes.CDLL(None).signal(int(signum), None)
        os.kill(os.getpid(), signum)
        time.sleep(0.2)
    finally:
        os._exit(128 + signum)


def _say_over(signum: int) -> None:
    """Report each open Policy's run under way, as it stands, and send its reports (_ENDING), and give back what every
    open Policy holds - its seat, the worker its connect started, its place in line. Both on threads of their own,
    waited for _GIVE_BACK_WAIT_S at most, so a lock the interrupted code held can never keep the process from ending; a
    seat it did not reach runs out on its own (seat_ttl_s, 60 s)."""
    def give_back_all() -> None:
        for conn in list(_LIVE):

            try:
                conn._give_back()
            except Exception:
                continue

    def report_all() -> None:
        try:
            name = signal.Signals(signum).name
        except ValueError:
            name = str(signum)
        for hook in list(_ENDING):
            try:
                hook(f"signal:{name}")
            except Exception:
                continue


    workers = [threading.Thread(target=report_all, name="seq-end-report", daemon=True),
               threading.Thread(target=give_back_all, name="seq-give-back", daemon=True)]
    deadline = time.monotonic() + _GIVE_BACK_WAIT_S
    for w in workers:
        w.start()
    for w in workers:
        w.join(max(0.0, deadline - time.monotonic()))




_SEAT_TICK_S = 1.0

_SEAT_RETRY_S = 2.0


_MOVE_ASK_S = 2.0


def _keep_alive(ref: "weakref.ref[DirectConnection]", stop: threading.Event) -> None:
    """The seat keepalive's thread: every `every_s` the platform's connect named (seat_ttl_s / 3, 20 s), tell it this
    Policy is alive (DirectConnection._keep_seat) until the connection closes or is collected. It holds only a weak
    reference between beats, so a Policy dropped without close() is still collected - and gives its seat back.

    A beat is due by either clock - the wall clock, which goes on while a machine sleeps or a process is paused, and the
    monotonic one, which a clock set back does not move - so a robot that wakes beats within _SEAT_TICK_S. A beat that
    does not reach the platform (the network out) is tried again every _SEAT_RETRY_S while the seat may still be held
    (DirectConnection._may_hold: seat_ttl_s of the platform's last word): an outage that ends inside that keeps the
    seat, where the next beat 20 s on could come after it went."""
    due_wall = due_mono = None
    while True:
        conn = ref()
        if conn is None:
            return
        if due_wall is None:
            every = conn._keepalive_every_s or 20.0
            due_wall, due_mono = time.time() + every, time.monotonic() + every
        if conn._move_waits():


            soon = 0.0 if conn._move_ask_now() else _MOVE_ASK_S
            due_wall = min(due_wall, time.time() + soon)
            due_mono = min(due_mono, time.monotonic() + soon)
        conn._look_again()
        del conn
        if stop.wait(max(0.0, min(_SEAT_TICK_S, due_mono - time.monotonic(), due_wall - time.time()))):
            return
        if time.time() < due_wall and time.monotonic() < due_mono:
            continue
        conn = ref()
        if conn is None or conn._closed:
            return
        said = conn._keep_seat()
        if said == "kept":
            conn._renew_ahead()
        elif said == "unreached":
            conn._renew_behind()
        if conn._switched:
            conn._report_switch()
        conn._keep_standby()
        again = _SEAT_RETRY_S if said == "unreached" and conn._may_hold() else (conn._keepalive_every_s or 20.0)
        due_wall, due_mono = time.time() + again, time.monotonic() + again
        del conn


class _KeptSeat:
    """A DirectConnection's seat while its Policy is open, mixed into it as _Episodes is: one beat of the keepalive and
    what its answer means (_keep_seat), how long the platform may still hold the seat (_may_hold), what the robot is told
    when it went (_say_seat_went), the keepalive's start (_seat_alive) and a seat given back to connect again (_reseat).
    The connection, its lock and its worker are DirectConnection's (direct.py).
    WHY here: it keeps direct.py under 1,500 lines."""

    def _reseat(self, worker: Any, attempt: int) -> None:
        """Its worker has no place for its next episode (429 no_place): its seat goes back and it connects again. From
        before that release until the connect answers, however it answers, its keepalive stands aside: the platform
        holds no seat for it in between, and says so to any beat ("held": false) - of a seat the robot gave back itself.
        A beat in that gap, up to 2 s of backoff long, would end its keepalives until the connect and tell the robot its
        seat had gone for want of keepalives, with its beats reaching the platform. One that moved there by itself holds
        its seat on the worker it left still (_move_ahead): it keeps that one, and the platform says where it goes."""
        if self._left is not None:
            return self._reconnect(worker, backoff_attempt=attempt)
        with self._lock:

            self._reseating += 1
            self._given_back += 1
        try:

            _give_back(self._hold, within_s=RELEASE_TRY_S)
            with self._lock:
                self._heard_to(self._asked_n + 1)
            self._reconnect(worker, backoff_attempt=attempt)
        finally:
            with self._lock:
                self._reseating -= 1

    @contextmanager
    def waiting_ready(self) -> Iterator[None]:
        """While wait_until_ready() polls: a seat that goes meanwhile is not said (_say_seat_went)."""
        self._waiting_ready = True
        try:
            yield
        finally:
            self._waiting_ready = False

    def _keep_seat(self) -> str:
        """One keepalive (POST /v1/act/keepalive): the seat this session holds is kept seat_ttl_s more, and a seat holds
        its worker, an act or none, for as long as this client lives. When the platform says the seat is gone ("held":
        false - released, run out, or its worker stopped), keepalives stop, the robot is told (_say_seat_went), and the
        next act renews at once, which seats the robot again or puts it in line - beside the act while its worker
        answers, else before it (_asks_first). Unreached: nothing changes; the seat lasts its seat_ttl_s and the
        keepalive tries again soon (_keep_alive). A kept seat's answer may say its worker is leaving (`rotate`, as a
        renewal does): the robot is told once and moves at its next episode boundary. What it came to - "kept", "gone",
        "unreached" or "off" (none asked for, or the robot gave its seat back itself: _reseat, close(), its program's
        end). Never raises."""
        given_back = self._given_back
        if not self._seat_kept or self._reseating:
            return "off"

        sent_on, left = self._worker, self._left
        self._beat_mono = time.monotonic()
        try:
            body = self._gateway.post("/v1/act/keepalive", {"model": self._model, "session": self._session},
                                      timeout_s=5.0)
        except Exception:
            return "unreached"
        if not isinstance(body, dict):
            return "unreached"
        if body.get("held") is False:
            if self._given_back != given_back or not self._give_back.alive:


                return "off"
            serving = body.get("version")
            with self._lock:
                self._seat_kept = False
                self._drop_moved()

                if self._worker is not None:
                    self._lease_deadline = self._worker.unseated_at = time.monotonic()
                if self._another_version(serving):
                    self._ended = {"reason": "new_version", "version": serving, "on_version": self._epoch}
                if body.get("why") is not None:
                    self._renew_first = True
            self._say_seat_went(body.get("why"), serving)
            return "gone"
        self._kept_at, self._kept_mono = time.time(), time.monotonic()
        if "request_timeout_s" in body:


            self._take_request_timeout(body["request_timeout_s"])
        every, ttl = body.get("every_s"), body.get("seat_ttl_s")
        if isinstance(every, (int, float)) and not isinstance(every, bool) and every > 0:
            self._keepalive_every_s = float(every)
        if isinstance(ttl, (int, float)) and not isinstance(ttl, bool) and ttl > 0:
            self._seat_ttl_s = float(ttl)
        if "standby_retry_s" in body:



            with self._lock:
                self._plan_standby_ask(body["standby_retry_s"])
        rotate = body.get("rotate")
        if isinstance(rotate, dict):




            from .notice_words import _ready
            with self._lock:
                if self._worker is not sent_on or left is not None or self._left is not None:
                    return "kept"
                told, was, self._rotate = self._told_ahead(), self._rotate, rotate
                if not _ready(rotate) and self._standby_moves:
                    self._drop_standby()
                if self._told_ahead():
                    if not told:
                        self._names_none = False
                        self._ask_standby()
                elif (_ready(rotate) and not _ready(was) and not self._episode_open
                        and self._worker is not None):
                    self._lease_deadline = time.monotonic()
            if not was:
                self._say_moving(rotate)
        return "kept"

    def _look_again(self) -> None:
        """Each port this machine's network stopped tried again, once that is due (worker_addresses.look_again): on this
        thread's ticks, as the robot's renewals and polls say where it goes all the while - as it acts, waits for its
        operator, or for a worker. Not while its worker's stream is down: it may be the network that is out, not the
        port. A robot on a server of its own keeps no seat, and has no such thread."""
        worker = self._worker
        if worker is None or worker.streaming:
            at, verify = (worker._base, worker._verify) if worker is not None else (None, None)
            for uplink in self._uplinks():
                _addresses.look_again(uplink, at, verify)

    def _another_version(self, serving: Any) -> bool:
        """Whether `serving`, the version the platform says serves, is another than the one this robot was on - which a
        robot moved to another worker of it has as text, "1" for 1."""
        return self._epoch is not None and isinstance(serving, int) and str(serving) != str(self._epoch)

    def _may_hold(self) -> bool:
        """Whether the platform may still hold this robot's seat: within seat_ttl_s, by the wall clock, of the last time
        it said so. Past it the seat has gone whatever a beat would say, and the keepalive keeps its own pace."""
        return self._kept_at is not None and time.time() - self._kept_at < self._seat_ttl_s

    def _say_seat_went(self, why: Optional[str] = None, serving: Any = None) -> None:
        """The robot's place went while its Policy is open: said once each time, on stderr as the line's notices are,
        so a robot that lost its seat while it could not reach the platform - longer than seat_ttl_s - or whose worker
        stopped knows why its next act waits. A robot in line had no seat: it is told it is no longer in line. `why` is
        the platform's reason when it gives one - "stopped": its deployment was stopped, which the line names instead of
        a lost keepalive.
        A lost keepalive is named only when one was: the platform's last word within seat_ttl_s (_may_hold) means
        nothing ran out. In wait_until_ready() only a stop is said, as its next connect places the robot again.
        `serving`: the version the platform serves now. Another than the one this robot was on: its worker is gone, no
        other of its version takes it, this connection is over (_ended), and that is said."""
        if self._waiting_ready and why != "stopped":
            return
        in_line = self._in_line
        place = (f"this robot is no longer in line for a seat on {self._model}" if in_line
                 else f"the platform no longer holds this robot's seat on {self._model}")
        then = "the next act " + ("puts it in line again" if in_line else "takes a seat again, or waits in line")
        if why == "stopped":
            cause = (f"{self._model} was stopped; its acts are refused until `sequence policy start {self._model}` lets "
                     "robots connect again")
        elif not in_line and self._another_version(serving):
            cause = (f"version {serving} is live, and this robot's connection to version {self._epoch} is over: "
                     "connect() again to use it")
        elif self._may_hold():
            heard = f"the platform heard from it {max(0.0, time.time() - self._kept_at):.0f} s ago"
            cause = (f"{heard} and let its place go; {then}" if in_line
                     else f"{heard}, so its worker stopped or the seat was released; {then}")
        else:
            cause = (f"no keepalive reached it for {self._seat_ttl_s:.0f} s (the network out, or the process paused), "
                     f"or its worker stopped; {then}")
        print(f"[sequences] {place}: {cause}", file=sys.stderr, flush=True)

    def _seat_alive(self, body: dict, *, ready: bool = False) -> None:
        """After a connect, or a ready poll that says what this robot holds (`ready`): keep its place alive as the
        platform asked (`keepalive.every_s`), starting the keepalive's thread on the first such answer. A connect
        always asks (this client asks it to); a ready answer that asks nothing (building, cold: nothing held) leaves
        the keepalives as they were."""
        asked = body.get("keepalive") if ready else body["keepalive"]
        if not isinstance(asked, dict):
            return
        self._keepalive_every_s = float(asked["every_s"])
        self._seat_kept = True
        self._kept_at, self._kept_mono = time.time(), time.monotonic()
        ttl = asked.get("seat_ttl_s")
        if isinstance(ttl, (int, float)) and not isinstance(ttl, bool) and ttl > 0:
            self._seat_ttl_s = float(ttl)
        if self._keepalive_thread is None:
            self._keepalive_thread = threading.Thread(
                target=_keep_alive, args=(weakref.ref(self), self._keepalive_stop), daemon=True,
                name="seq-seat-keepalive")
            self._keepalive_thread.start()
