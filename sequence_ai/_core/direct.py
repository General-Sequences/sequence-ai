"""
Direct-connect transport: control plane (gateway) + data plane (worker), kept apart.

── Why this file exists ───────────────────────────────────────────────
`connect(model)` used to point one kept-alive `httpx.Client` at the gateway and send every
`/v1/act` through it. That put a gateway hop on the hot path of a control loop — the exact cost
the SDK's single reused connection exists to remove (_core/transport.py). Direct-connect splits the two planes:

    control plane   gateway   POST /v1/act/connect   admission/quota, ensure the worker is up,
                                                     hand back worker coords + a pinned cert
                                                     fingerprint (or, `tls: "public"`, the name its
                                                     certificate is issued for) + a per-worker
                                                     secret + a lease
    data plane      worker    POST {worker_url}/act  every steady-state act, direct, reusing one
                                                     checked TLS connection, Bearer <direct_secret>

The gateway is off the hot path: after one connect, N acts ride one worker TLS connection and
the gateway observes none of them. Recovery (401 / worker-gone / lease expiry / warming) folds
back through the gateway transparently, so the caller's loop never has to reconnect by hand.

`DirectConnection` presents the same `post`/`get`/`close` surface `Policy` already drove a
`Transport` through, so the whole control loop in `act/policy.py` is unchanged: `_request`
still does `self._t.post("/v1/act", payload)`, and this class routes that one path to the
worker while `/v1/models` and `/v1/act/ready` stay on the gateway.

The data plane is worker_transport.py's (one kept-alive client to one worker's `/act`), the pin
pinned_tls.py's (the worker's certificate checked by the fingerprint the gateway pinned). A robot's observations between
acts are direct_observe.py's, its episodes direct_episode.py's: DirectConnection mixes both in.

Stdlib `ssl` + `hashlib` only for the pin (no `cryptography`, no `certifi`); httpx-only, Python 3.9-clean (no runtime `X | Y`, no `match`); and none
of the three imports `sequence_ai.base`.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import logging
import math
import random
import sys
import threading
import time
import uuid
import weakref
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Callable, Iterator, NamedTuple, Optional, Union
from urllib.parse import urlsplit

import httpx

from ..errors import (
    NOT_THE_PLATFORM,
    AuthError,
    Conflict,
    InvalidRequest,
    NewVersion,
    InternalError,
    SequencesError,
    Unavailable,
)
from . import act_size
from . import act_wait as _act_wait
from . import asked_anew
from . import outside as _outside
from .transport import DEFAULT_TIMEOUT_S, Transport
from .warn import warn
from .capacity import QUEUE_POLL_MAX_S
from .connect_trace import ConnectTrace
from .reporting import error_of
from . import marked_observe as _marked
from . import observe_stream as _observe
from . import which as _which
from . import worker_addresses as _addresses
from .notice_words import _moving_words, _newer_arm_words
from .printable import shell_word
from .rid import new_rid
from .worker_transport import (_EPISODE_END_S, _REOPEN_S, _STILL_OPENING, _StillOpening, _WorkerGone, _WorkerTransport,
                               _wait_set)
from .direct_episode import _EPISODE_LOST, _ONTO_ANOTHER, _ONTO_STANDBY, _STATE_GONE, _Episodes
from .same_worker import ASK_AGAIN_S, DIAL_FOR_S, UNHEARD_MOST_S, _Ask, _SameWorker
from .climb import GONE_S
from .worker_link import SILENT_S



_ACKS_S = 0.5

_ROSE_S, _ROSE_EVERY_S = 10.0, 0.5


_LEFT_OUT = "observation_left_out"



_COPY_STUCK = "copy_stuck"


_RECONNECT = "reconnect"

_UNREACHED = "could not be reached"
from .direct_observe import _ObservationStream, _called_s, _fresh_s, _no_room_at_all
from . import seat as _seat
from . import told_to_stop as _stop







RECONNECTS_MOST = 10
RECONNECTS_WITHIN_S = 60.0






NO_WORKER_AGAIN_S, NO_WORKER_AGAIN_MOST_S = 1.0, 10.0



_TCP_UNANSWERED_S = 3.0




_SAID_WITHIN_S = 1.0




ASKS_MOST = 5




_LOST_AGAIN_S, _LOST_AGAIN_MOST_S = 1.0, 6.0



_log = logging.getLogger(__name__)







_ANSWER_MARGIN_S = 10.0


class NotOpen(NamedTuple):
    """Why the connection to a worker was not open when DirectConnection.connect_ahead stopped waiting for it."""


    stage: str

    failed: Optional[str]

    waited_s: float

    port: Optional[int] = None

    ports: str = ""
    asks: str = ""


@dataclass
class _Reconnect:
    """One budget entry, timestamped before the retry. Its route is set when the retry takes it."""

    at: float
    route: Optional[str] = None


class _NoWorker(NamedTuple):
    """An act's last reconnect, which gave the robot no worker in place of `lost`: what it met, how long after it began
    the next is made (0: at once, at the platform's own pace, or once a second, the platform not reached), and when that
    is over."""

    lost: "_WorkerTransport"
    met: Exception
    pause_s: float
    until: float


class _ReconnectWindow(NamedTuple):
    """A snapshot of the full reconnect window, paired with the time before its oldest entry expires."""

    again_s: float
    reconnects: int
    standby_switches: int
    gateway_reconnects: int


def _busy_backoff(attempt: int, retry_after_s: Optional[float]) -> float:
    """
    How long to wait before replaying an act that a busy worker (429) refused.

    Exponential from 50 ms with full jitter, capped by the worker's own Retry-After. The cap is the
    server's number; the start is not, because the worker rounds Retry-After up to a whole second (the
    header's resolution) while the slot it waits on frees after one inference — sleeping the full
    second on every collision would stall a 15 Hz loop for fifteen control periods. The jitter keeps
    robots that share a worker from replaying in lockstep and colliding again.



    """
    cap = retry_after_s if retry_after_s and retry_after_s > 0 else 1.0

    return random.uniform(0.5, 1.0) * min(cap, 0.05 * (2 ** min(attempt - 1, 10)))





_SAY_BUSY_AFTER_S = 5.0






_RENEW_AGAIN_S = 2.0
_RENEW_AGAIN_MAX_S = 60.0


_LEAVING_ASK_S = 30.0


_RENEW_AHEAD_BEATS = 2.5

_RENEW_AHEAD_TIMEOUT_S = 10.0





_STANDBY_PING_S = 60.0


_SWITCH_ASK_S = 0.5








_STANDBY_ASK_S = 20.0




_STANDBY_FAST_S = 240.0


_AT_ONCE: contextvars.ContextVar[bool] = contextvars.ContextVar("sequence_ai_placed_at_once", default=False)


@contextlib.contextmanager
def placed_at_once(does: bool) -> Iterator[None]:
    """The connections made within are of a connect() that waits for its policy, where it `does`: that wait begins with
    the robot's connect (Policy._poll_until_ready), which a place asked early (DirectConnection.place) would hold up, as
    one connect goes at a time."""
    kept = _AT_ONCE.set(does)
    try:
        yield
    finally:
        _AT_ONCE.reset(kept)


class DirectConnection(_ObservationStream, _Episodes, _SameWorker, _seat._KeptSeat):
    """
    Control/data-plane split behind the `Transport` surface `Policy` already drives.

    `post("/v1/act", ...)` goes to the worker; `get(...)` (catalogue, readiness) stays on the
    gateway. First use lazily runs one `POST /v1/act/connect`, so a warm session that never
    reconnects makes exactly one control-plane call and every act after it is direct — and a
    caller who only constructs the handle (or whose host is unreachable) pays nothing until the
    first request, exactly as the old lazy `Transport` did.
    """

    def __init__(self, gateway: Transport, model: str, *,
                 timeout_s: Optional[float] = None,
                 max_reconnects: int = 5, lines: Optional[Any] = None, pictures: str = "exact",
                 language_model: Optional[str] = None) -> None:
        self._gateway = gateway
        self._model = model
        self._at_once = _AT_ONCE.get()












        self._language_model = language_model


        self.pictures = pictures



        self._lines = lines




        self._own_timeout_s = timeout_s
        self._timeout_s = DEFAULT_TIMEOUT_S if timeout_s is None else min(timeout_s, DEFAULT_TIMEOUT_S)


        self._request_timeout_s: Optional[float] = None
        self._max_reconnects = max_reconnects

        self._reconnects_at: deque[_Reconnect] = deque()

        self._lost_last: Optional[BaseException] = None

        self._no_worker: Optional[_NoWorker] = None

        self._asked_s = 0.0


        self._act_out: Optional[tuple[float, Optional[float], str]] = None


        self._acting: Any = None
        self.oldest_s: Optional[float] = None




        self.observes_beside = self._outlived = self._paced = False
        self._told_at: Optional[float] = None
        self._called_s = 0.0


        self._vain: Optional[tuple[float, bool]] = None

        self._rose: deque = deque()
        self._rose_on: Any = None



        self.contract: Optional[dict] = None


        self._waits_until: Optional[float] = None






        self._params: Optional[dict] = None


        self._pending_params: Optional[dict] = None







        self._lock = threading.RLock()

        self._connecting = self._renews = False
        self._connected = threading.Condition(self._lock)



        self._seen_at: "OrderedDict[str, tuple]" = OrderedDict()
        self._numbered_seen: Optional[float] = None



        self._copy_stopped: Optional[Union[str, Unavailable]] = None
        self._stuck_unsaid: Optional[Unavailable] = None


        self._answered_by: set = set()


        self._ports_reached: set = set()

        self._asked_addresses: dict = {}

        self._lost_asks: dict = {}


        self._stopped_in_a_row = 0
        self._unanswered = False


        self._trace: Optional[ConnectTrace] = None
        self._connected_once = False



        self._timed_ms: Optional[int] = None
        self._timing_failed = False
        self.on_trace: Optional[Callable[[dict], None]] = None


        self.arm: Optional[str] = None
        self.arm_sha256: Optional[str] = None
        self.arm_local = False
        self._worker: Optional[_WorkerTransport] = None
        self._epoch: Optional[int] = None
        self._ended: Optional[dict] = None




        self._standby: Optional[_WorkerTransport] = None
        self._standby_epoch: Optional[int] = None
        self._standby_ttl_s = 0.0
        self._standby_moves = False
        self._standby_spare = False
        self._names_none = False



        self._left: Optional[tuple[_WorkerTransport, dict, list]] = None
        self._standby_seen = 0.0
        self._standby_ask_at: Optional[float] = None
        self._standby_ask_s = 0.0
        self._standby_ask_from: Optional[float] = None
        self._standby_retry_s = 0.0
        self._switched = False
        self._stuck = False


        self._lost_why: Optional[str] = None
        self._lease_deadline: Optional[float] = None
        self._lease_ttl_s: float = 0.0
        self._renew_again_at = 0.0
        self._renew_misses = 0
        self._renewing = False
        self._begin()
        self._closed = False
        self._no_more = False









        self._session = uuid.uuid4().hex






        self._hold = _seat._SeatHold(gateway, model, self._session)
        self._give_back = weakref.finalize(self, _seat._finally, self._hold)
        _seat._guard_exit()
        _seat._LIVE.add(self)
        self._keepalive_every_s: Optional[float] = None
        self._seat_kept = False
        self._in_line = False
        self._reseating = 0
        self._given_back = 0
        self._waiting_ready = False
        self._kept_at: float | None = None
        self._kept_mono: float | None = None
        self._beat_mono: float | None = None
        self._seat_ttl_s = 60.0
        self._keepalive_stop = threading.Event()
        self._keepalive_thread: Optional[threading.Thread] = None
        self._caller_episode: Optional[str] = None
        self._worker_episode: Optional[str] = None
        self._episode_open = False
        self._acted_in: Optional[str] = None
        self._answered: set = set()



        self._rotate: Optional[dict] = None
        self._not_saved_said = False
        self.episode_resets = 0


        self._aliases: dict = {}



        self._numbers: dict[str, int] = {}


        self._over: OrderedDict[str, None] = OrderedDict()
        self._held: dict[str, list] = {}


        self._away_from: dict[str, tuple[Optional[int], Optional[int], int]] = {}

        self._anew_said: dict[str, tuple[Optional[str], Optional[str]]] = {}

        self._posting_at = self._behind_at = 0.0
        self._last_seen: dict[str, Any] = {}
        self._tables: dict[str, Any] = {}



        self._kept_back: dict[str, Any] = {}
        self._going: dict[str, Any] = {}
        self._keeps_back = False
        self._sending: dict[str, _stop.Turn] = {}



        self._unread: dict[str, tuple[int, int, str]] = {}
        self._unsent: dict[str, tuple[int, str, str, Optional[tuple]]] = {}
        self._stream: Optional[_observe.ObserveStream] = None
        self._stream_to: Optional[_WorkerTransport] = None


        self._has: tuple[Optional[_WorkerTransport], dict[str, set[int]]] = (None, {})

        self._passed: Optional[tuple[str, int]] = None


        self._plays: dict = {}
        self._runs: Any = None
        self._standby_runs: Any = None
        self._said_missing = False
        self._ending = False
        self._close_by: Optional[float] = None


        self._keep = _observe.Keep()



        self._resumed: Optional[tuple[str, _WorkerTransport]] = None
        self._resumed_from = 0

        self._observation_sizes = act_size.Observations(model)



    def post(self, path: str, payload: dict, timeout_s: Optional[float] = None, *,
             rid: Optional[str] = None, metrics: Any = None, waits_until: Optional[float] = None,
             waits_named: Optional[str] = None, robot_waited: Optional[float] = None) -> dict:
        """Route the one act path to the worker, with transparent recovery. Other paths error.

        `rid` is the correlation id for this ONE logical act, minted by the caller. It is held
        constant across the internal 401→reconnect→replay loop below, so a failed attempt and its
        replay land under the same rid on the worker rather than producing an orphan phase per HTTP
        attempt - until its episode goes on anew, from another picture: an act of its own then, whose id
        `metrics.rid` says. `metrics` is filled by the worker transport with the last attempt's round trip.
        `waits_until`: once its robot runs, when what the act waits for - its worker reached again, room on it - ends
        on the monotonic clock: past it no try goes again (_given_up); a try its worker is running,
        the policy's own time on it, is never cut. `waits_named` names that limit in the error.
        `robot_waited`: how long the robot itself waited for its policy, where that left the act's picture too old to
        move by (waits._RobotsWaits): it is refused (refuse_after_wait) - before it goes where its worker is there; else
        once it is answered, as an act is what finds a worker gone, and reaches another.
        The payload's "observed", where act() read the robot itself (connect(observe=)): the number of the observation
        it read, which the act is pinned to - its number one past it, so its worker answers it from that one, never from
        one the robot's loop handed over after it from another thread. Taken out before anything is sent.
        """
        if not path.startswith("/v1/act") or path.startswith("/v1/act/ready"):


            raise SequencesError(f"DirectConnection does not route POST {path}")
        self._waits_until, self._posting_at = waits_until, time.monotonic()
        self._assert_open()
        self._vain = None
        self._acting = metrics
        stands, self._unanswered = self._unanswered, True
        self._raise_refused(payload.get("episode_id"))
        self._raise_unsent(payload.get("episode_id"), connected=False)

        connecting_at, self._asked_s, self._act_out = time.monotonic(), 0.0, None
        connected = self._ensure_connected(acting=True)
        self._wait_for_next(payload.get("episode_id"), metrics)
        self._raise_unsent(payload.get("episode_id"), connected=True)
        renewed = self._maybe_renew()
        first_wait = connecting_at if connected or renewed else None
        own_server = getattr(self._gateway, "own", False)










        own_bound_s = self._own_timeout_s if getattr(self._gateway, "own", False) else None
        bound_s = timeout_s if timeout_s is not None else own_bound_s
        deadline = (time.monotonic() + bound_s) if bound_s is not None else None

        act_s = timeout_s if timeout_s is not None else self._act_timeout_s()




        busy_until: Optional[float] = None
        attempts = busy = 0


        asked = payload.get("episode_id")




        payload["call"] = "act"

        pin = payload.pop("observed", None)

        fresh_at = time.monotonic() if first_wait is not None else None
        own = self._own_act(asked, fresh_at=fresh_at) if asked is not None else None
        if own is not None and isinstance(pin, int) and not isinstance(pin, bool) and pin + 1 < own:

            own = pin + 1


        seen, kept = self._seen_of() if own is not None else (None, False)
        numbered = self._numbered_seen if own is not None else None
        if metrics is not None:
            metrics.seen = numbered
        held_s, lost_since, lost_to, reached = 0.0, first_wait, None, False
        lost_on: Optional[_WorkerTransport] = None
        held_by = ("platform" if renewed else "worker") if first_wait is not None else None
        tried = time.monotonic()
        if kept and self._too_old(seen):

            age = time.monotonic() - seen
            raise self.refuse_after_wait(asked, age, age, held_by="away")

        room_until = deadline if deadline is not None else time.monotonic() + act_s
        resets = self.episode_resets
        resent = 0
        lost = 0
        again = False
        busy_since: Optional[float] = None
        while True:
            if lost_to is not None:

                lost_to.__traceback__ = lost_to.__context__ = lost_to.__cause__ = None
            self._vain = None
            self._assert_current()
            worker = self._current_worker()
            if asked is not None:
                payload["episode_id"] = asked
            self._apply_episode(payload)
            if own is not None and self.episode_resets != resets:


                fresh_at = time.monotonic() if lost_since is not None else None
                own, resets = self._own_anew(asked, fresh_at=fresh_at), self.episode_resets
                seen = self._seen_of()[0]
                numbered = self._numbered_seen
                if metrics is not None:
                    metrics.seen = numbered
                if again and rid is not None:


                    rid = new_rid()
                    if metrics is not None:
                        metrics.rid = rid
            if lost_since is not None:
                resumed_at = fresh_at if fresh_at is not None else time.monotonic()
                if (self._asked_s * 2 > resumed_at - lost_since and self._copy_stopped is None and not own_server
                        and getattr(lost_to, "status", None) != 429):
                    held_by = "platform"
                self._asked_s = 0.0
                if not _no_room_at_all(lost_to):
                    self._act_out = None
                held_s, lost_since, fresh_at = held_s + (resumed_at - lost_since), None, None
                old = self._too_old(seen, now=resumed_at)
                if old or (pin is not None and not _no_room_at_all(lost_to)):



                    unreached = (self._worker_unreached(lost_to, attempts, lost_on, True, stopped=True)
                                 if lost_on is not None and isinstance(lost_to, _WorkerGone) else None)
                    if old:
                        raise self._stale(asked, held_s, seen, held_by, lost_to, now=resumed_at, raised=unreached)

                    if unreached is not None and self._stopped_in_a_row > 1:
                        raise unreached
                    from ..act.waits import _held

                    raise Unavailable(
                        f"{_held(held_by, 'this act')} for {held_s:.1f} s; a new observation is needed before acting",
                        retryable=True, details={"reason": "waited", "held_by": held_by, "waited_s": round(held_s, 1)})





            if seen is None:
                worker.goes_till = None
            else:
                most_s, no_place = _fresh_s(stands), getattr(lost_to, "status", None) == 429
                worker.goes_till = (math.inf if waits_until is None or no_place else
                                    (connecting_at if connecting_at - seen > most_s else seen) + most_s,
                                    payload["episode_id"], own - 1)
            if own is not None:
                if seen is not None:
                    worker.keep_warm()
                self._observed_act(payload, worker, own, asked, room_until, again=again)
                if not again and self._too_old(seen):
                    if robot_waited is None and self._stream.late(payload["episode_id"], payload["seq"] - 1):
                        robot_waited = time.monotonic() - seen
                    if robot_waited is not None and worker.streaming and not self._stream.lost():
                        raise self.refuse_after_wait(asked, robot_waited, time.monotonic() - seen, held_by="robot")
                again = True
                if seen is not None:
                    self._until_let_in(payload, asked, room_until, seen)
                self._raise_kept_out(asked, payload, seen, tried)

            if self._params is not None:
                payload["params"] = self._params
            else:
                payload.pop("params", None)
            try:





                stuck_s = worker.stuck_after()
                if own_server and not worker.streaming:
                    stuck_s = None
                elif stuck_s is None and not own_server and (worker.reopens() or self._dialed_back):
                    stuck_s = _REOPEN_S
                worker.chunk_s = self._chunk_s()
                send = _act_wait.unless_stuck(worker, stuck_s, functools.partial(self._leaves, worker, seen), self._spare)
                tried = time.monotonic()


                fresh_s = _fresh_s(stands and own_server)
                worker.open_till = (None if waits_until is None or pin is not None or seen is None else
                                    (tried if tried - seen > fresh_s else seen) + fresh_s)
                if self._act_out is not None:
                    self._act_out = (self._act_out[0], tried, self._act_out[2])




                ordinary_trip = min(worker.network_probe_budget(),
                                    (_fresh_s() if self.oldest_s is None else self.oldest_s) - held_s)
                self._vain = None if seen is None else (max(tried + ordinary_trip, seen + _fresh_s()), False)
                if metrics is not None:
                    metrics.net_s = None
                if own is not None and self._nothing_to_go_on(asked, payload["episode_id"], own - 1):
                    raise _StillOpening()
                answer = send(payload, timeout_s, rid=rid, metrics=metrics,
                              answer_s=None if timeout_s is not None else act_s)
                self._act_out, self._called_s = None, _called_s(answer)
                worker.goes_till = None
                if own is not None:
                    self._raise_refused_by(asked, payload)
                if self._resumed is not None:
                    self._resumed_answered()
                self._answered_by.add(getattr(worker, "_base", None))
                self._acted_in = payload.get("episode_id")
                self._answered.add(asked)
                self._stopped_in_a_row, self._dialed_back, self._copy_stopped = 0, 0, None
                if self._stuck_unsaid is not None:
                    stuck, self._stuck_unsaid = self._stuck_unsaid, None
                    warn(str(stuck))
                worker.unanswered = False
                self._away_from.pop(asked, None)
                self._answered_at = time.time()
                if worker.resumes and not self._keep.s:


                    self._keep.s = _observe.KEEP_SERVED_S
                if own is not None:
                    self._raise_kept_out(asked, payload, seen, tried)
                if own is not None and payload.get("seq") is not None and self._stream is not None:

                    self._stream.served(payload["episode_id"], payload["seq"] - 1)






                perf = answer.get("perf") if isinstance(answer, dict) else None
                handler = perf.get("handler_ms") if isinstance(perf, dict) else None
                if isinstance(handler, (int, float)) and not isinstance(handler, bool):
                    network_end = time.monotonic() - handler / 1000.0
                    late = network_end - tried
                    if late > ordinary_trip and self._too_old(seen, now=network_end):
                        raise self._stale(asked, held_s + late, seen, "answer", None, now=network_end)
                if robot_waited is not None and self._too_old(seen, now=tried):
                    raise self.refuse_after_wait(asked, robot_waited, time.monotonic() - seen, held_by="robot")

                if numbered is not None and numbered[0] + 1 == payload.get("seq"):
                    _marked.answer_age(self, worker, numbered[1])
                self._unanswered = False
                return answer
            except AuthError as exc:
                if getattr(self._gateway, "own", False):
                    raise self._gateway.stream_refused(exc.status) from None





                attempts += 1
                spent = None
                if (attempts > self._max_reconnects or self._past(deadline)
                        or (spent := self._window_full()) is not None):

                    raise self._spent(self._turned_away(attempts - 1 if spent is None else None), spent) from None
                self._reconnect(worker, backoff_attempt=None)
                lost_since, held_by, lost_to, reached = tried, "worker", exc, True
            except _StillOpening:
                raise self._stale(asked, held_s + time.monotonic() - tried, seen, "answer", None) from None
            except _WorkerGone as exc:
                self._assert_current()




                if exc.waited_s is not None:
                    running_s = worker.act_running(exc.waited_s, rid=rid)
                    if running_s is not None:
                        refused = self._refused(worker)
                        if refused is not None:
                            raise refused from None
                        why = self._stream.no_room(payload["episode_id"]) if self._stream is not None else None
                        raise (self._still_running(exc.waited_s, running_s) if why is None else
                               self._no_room(worker, why)) from None



                attempts += 1
                stopped = self._port_stopped(worker, time.monotonic() - tried)
                self._stopped_in_a_row = self._stopped_in_a_row + 1 if stopped else 0
                spent = self._window_full()
                if (attempts > self._max_reconnects or self._past(deadline) or self._past(waits_until)
                        or spent is not None):

                    tries = attempts - 1 if spent is None else None
                    raise self._spent(self._given_up(
                        self._worker_unreached(exc, tries, worker, reached or spent is not None, stopped=stopped),
                        waits_until, waits_named), spent) from None
                refused = self._refused_since(worker, tried)
                if (refused is not None or self._too_old(seen)) and self._none_answers(worker):

                    raise (refused if refused is not None else
                           self._stale(asked, held_s + time.monotonic() - tried, seen, "answer", exc)) from None
                self._reconnect(worker, backoff_attempt=attempts, standby=_UNREACHED, dials=True)

                lost_on = worker if stopped and not (worker.gone and self.reaches == "443") else None


                lost_since, held_by, lost_to, reached = tried, "network" if stopped else "answer", exc, True
            except InvalidRequest:

                if own is not None:
                    self._raise_refused(asked)
                raise
            except Conflict as exc:



                if own is not None:
                    self._raise_refused(asked)



                lacks = _observe.lacks_block(exc)
                if (exc.details.get("reason") == _observe.FRAMES_MISSING and self._stream is not None and not lacks
                        and self._stream.no_room(payload["episode_id"]) is not None):
                    continue




                reads_none = exc.details.get("cause") == _observe.READS_NONE
                if own is not None and (reads_none or (
                        exc.details.get("reason") == _observe.FRAMES_MISSING and self._resumed is not None
                        and self._unkept(payload["episode_id"], exc.details.get("from")))):

                    with self._lock, contextlib.nullcontext() if self._stream is None else self._stream.together():
                        went = self._resumed[0] if self._resumed is not None else None

                        if payload["episode_id"] == self._worker_episode and (reads_none or went is not None):
                            if reads_none and pin is not None and self._numbers.get(asked) == pin + 1:
                                pin = None
                            self._rotate_episode(standby=went)
                    lost_since, held_by, lost_to = tried, "worker", exc
                    continue




                if (exc.details.get("reason") in (_observe.FRAMES_MISSING, _LEFT_OUT) and own is not None and not lacks
                        and seen is not None and time.monotonic() < room_until and self._stream is not None
                        and self._stream.turned_away(payload["episode_id"], payload["seq"], tried) is not None):
                    continue




                if (exc.details.get("reason") == _observe.FRAMES_MISSING and own is not None and resent < 2
                        and self._stream is not None):
                    first, fresh_till = exc.details.get("from"), None if seen is None else seen + _fresh_s()
                    first = first if isinstance(first, int) else 0
                    self._vain = self._held_up_from(seen, connecting_at, ordinary_trip), True
                    if not lacks and first < payload["seq"] and self._stream.on_its_way(payload["episode_id"], first):


                        _log.debug("act() waits for the observations before it, still on their way from %d on", first)
                        resent += not self._stream.settled(payload["episode_id"], payload["seq"], act_s, or_full=True,
                                                           fresh_till=fresh_till)
                        if metrics is not None and not metrics.first_after_connect:

                            metrics.line_ms += (time.monotonic() - tried) * 1000.0
                        self._raise_held_up(asked, payload, seen, connecting_at, ordinary_trip)
                        continue
                    resent += 1
                    self._say_missing(time.monotonic() - tried, first)
                    _marked.force(self, payload["episode_id"])
                    self._stream.resend(payload["episode_id"], first, act_s, payload["seq"], block=lacks,
                                        fresh_till=fresh_till)
                    self._raise_held_up(asked, payload, seen, connecting_at, ordinary_trip)




                    continue


                if exc.details.get("reason") != _EPISODE_LOST or lost:
                    raise
                lost += 1
                self._lose_episode(worker, exc.details.get("cause"))
                lost_since, held_by, lost_to = tried, "worker", exc
            except Unavailable as exc:





                if exc.details.get("reason") in ("draining", _COPY_STUCK) or exc.hint == _RECONNECT:
                    attempts += 1
                    spent = self._window_full()
                    if (attempts > self._max_reconnects or self._past(deadline) or self._past(waits_until)
                            or spent is not None):
                        raise self._spent(self._given_up(exc, waits_until, waits_named), spent) from None
                    if exc.details.get("reason") == _COPY_STUCK:
                        self._note_stuck(exc)
                    ran = exc.details.get("ran_s")
                    for_good = exc.hint == _RECONNECT and exc.details.get("reason") != "draining"
                    said = str(exc.details.get("reason") or "unknown cause").replace("_", " ")
                    why = (f"stopped ({said})" if for_good
                           else "is going away" if exc.details.get("reason") == "draining"
                           else f"was stuck on an act for {ran:g} s" if isinstance(ran, (int, float))
                           else "was stuck on an act")
                    if for_good and self._failover() is None:

                        warn(f"this robot's worker {why}: it connects again through the platform")
                    self._reconnect(worker, backoff_attempt=attempts, standby=why,
                                    stuck=exc.details.get("reason") == _COPY_STUCK)
                    lost_since, held_by, lost_to, reached = tried, "worker", exc, True
                    continue


                if exc.details.get("reason") in _STATE_GONE and not lost:
                    lost += 1
                    self._lose_episode(worker, exc.details.get("reason"))
                    lost_since, held_by, lost_to = tried, "worker", exc
                    continue




                if exc.status == 429 and exc.details.get("reason") == _observe.NO_PLACE:
                    attempts += 1
                    spent = self._window_full()
                    if (attempts > self._max_reconnects or self._past(deadline) or self._past(waits_until)
                            or spent is not None):
                        raise self._spent(self._given_up(exc, waits_until, waits_named), spent) from None
                    self._reseat(worker, attempts)
                    lost_since, held_by, lost_to, reached = tried, "worker", exc, True
                    continue





                if exc.status != 429:
                    if lost and exc.warming:



                        what = (exc.message if exc.details.get("cause") else
                                f"the copy of the policy holding this episode stopped and is starting again ({exc})")
                        raise Unavailable(
                            f"{what}; the robot was not moved on - observe() again and act(), and it goes on in a new "
                            "episode once the copy is back", status=exc.status, code=exc.code, body=exc.body,
                            retry_after_s=exc.retry_after_s, request_id=exc.request_id, details=exc.details,
                            warming=True, job_id=exc.job_id) from None
                    raise
                busy += 1
                now = time.monotonic()
                if busy_until is None:
                    busy_until = now + act_s if deadline is None else min(now + act_s, deadline)
                    if waits_until is not None:
                        busy_until = min(busy_until, waits_until)
                    busy_since = now
                wait = _busy_backoff(busy, exc.retry_after_s)
                if own is not None and seen is not None:
                    wait = min(wait, max(0.0, seen + _fresh_s() - now))
                if _no_room_at_all(exc):
                    self._act_out = (now if self._act_out is None else self._act_out[0], None, exc.message)
                if now + wait > busy_until:
                    raise self._given_up(Unavailable(
                        f"worker was busy on {busy} attempts in a row ({exc})",
                        status=429, body=exc.body, retry_after_s=exc.retry_after_s,
                    ), waits_until, waits_named, ahead_s=wait) from None
                if busy_since is not None and now + wait - busy_since >= _SAY_BUSY_AFTER_S:

                    busy_since = None
                    warn(f"waiting for an available copy of the policy on its worker: {exc}")
                time.sleep(wait)

                lost_since, held_by, lost_to = tried, "worker", exc
            finally:
                self._stays = None

    def _unkept(self, episode: str, first: Any) -> bool:
        """Whether `first` - the first observation of `episode` a worker lacks - is before every one this robot still
        keeps of it (its stream's): none it could send again."""
        if not isinstance(first, int) or isinstance(first, bool):
            return False
        oldest = self._stream.oldest(episode) if self._stream is not None else None
        return oldest is None or first < oldest

    def _leaves(self, worker: _WorkerTransport, seen: Optional[float], stood_s: float) -> bool:
        """Whether an act on what its robot saw at `seen`, that its `worker` answers nothing about, nothing saying that
        it is there for `stood_s`, goes on elsewhere by now: on the standby, where that is there (at_hand), or where the
        platform has its robot. That is asked for here while the act stays, as often as once it left (_dial_again), and a
        refusal taken.
        It stays through DIAL_FOR_S of nothing at most, as long as its worker is dialed for then - and once an answer is
        of no use to it, for no longer than one beside its line may take to come again (StreamLink._act_beside).
        WHY it stays: its worker is dialed beside its line all along (StreamLink.beside), as it would be then, and its
        line may only have paused, or slowed down."""
        standby, own, stays, now = self._failover(), getattr(self._gateway, "own", False), self._stays, time.monotonic()
        if (self._worker is not worker or self._moved is not None
                or standby is not None and not standby.gone and standby.at_hand(stood_s)
                or stood_s >= (SILENT_S + GONE_S if self._too_old(seen) else DIAL_FOR_S) or self._renew_first
                or self._closing()):
            worker.stayed_s = now - stays[1] if stays is not None else 0.0
            return True
        if stays is None and not own:
            with self._lock:
                self._begins_from_here()
        if not own:
            self._stays = stays or (worker, now)
            self._ask_unacted(ASK_AGAIN_S if stays is not None else 0.0)
        return False

    def handshake(self) -> Optional[dict]:
        """Connect now if not yet connected — the same handshake the first act makes — and return what the deployment
        declares of its inputs: nothing since its observations= went (contract 0.5.34), {} once connected."""
        self._assert_open()
        self._ensure_connected()
        return self.contract

    def place(self, early: bool = False, first: bool = False) -> None:
        """One POST /v1/act/connect now: the robot's ask for a place, as wait_until_ready() sends it when its ready
        poll says the robot holds nothing (`cold`) or waits in line (`queued`) - a poll only looks. Seated on a running
        worker, it returns, the connection to that worker opening behind it (prewarm); a worker started for it,
        or its place in line is raised as a first act's connect raises them (Unavailable warming / queued), as is
        anything else. A worker connection it still has holds no seat on the platform's word: it connects anew, as a
        reconnect does.

        `early`: asked as connect(arm=) is called, before the robot's first frame (sequence-cloud's _place_soon), at
        POST /v1/act/connect/early - which the platform takes for one of its own robot-use agents alone and refuses for
        an account's own deployment (not_early), starting and holding nothing, and which a platform from before it does
        not know (404), starting nothing either: the robot's first act places it then. No connect trace is begun for
        it, so a refusal is no failed connect. None is asked for a robot whose connect() waits (placed_at_once).
        `first`: the robot's first ask of all, sent where a ready poll would only look (connect()'s own wait), so what
        such a poll would have met too is no failed connect - but its owner's stop, which is counted (_refused_connect).
        
"""
        self._assert_open()
        if early and self._at_once:
            return
        with self._lock:
            if self._worker is not None:
                self._worker.gone, self._dialable = True, None
            self._connect(renew=False, early=early, first=first)

    def get(self, path: str) -> dict:
        """Catalogue and readiness stay on the gateway — they are control-plane lookups.

        A ready poll only looks: what places a robot - a seat, a worker started for it, a place in line - is its connect
        (place, or its first act's). A poll that names this session keeps alive what the session holds, so it is given
        back as a connect's seat is: at close(), the end of a `with`, collection, exit and SIGTERM / SIGHUP.
        
When the answer asks it (`keepalive`), the place is kept alive while the Policy
        is open, as a connect's seat is - a robot told ready keeps its seat until its first act, however long."""
        self._assert_open()
        placing = path.startswith("/v1/act/ready") and f"session={self._session}" in path
        if placing:

            self._hold.asks()
            _seat._guard_signals()
        try:
            body = self._gateway.get(path, timeout_s=self._timeout_s)
        except SequencesError as exc:
            _say_its_start(exc, self._model)
            raise
        if placing:
            self._in_line = isinstance(body, dict) and body.get("status") == "queued"
            self._seat_alive(body, ready=True)



            self._trace_ready_poll(body)
        return body

    @property
    def platform_answered(self) -> bool:
        """Whether a word of the platform's has come on this connection (Transport.answered)."""
        return bool(getattr(self._gateway, "answered", True))

    @property
    def session(self) -> str:
        """This client's session: what its connects name it by, and its ready polls too, so the platform answers a poll
        for this robot - queued when its deployment is full - rather than for any robot."""
        return self._session

    @property
    def base_url(self) -> str:
        return self._gateway.base_url

    @property
    def open_episode(self) -> Optional[str]:
        """The caller's episode this connection has open - acts sent under it and no end since - else None."""
        with self._lock:
            return self._caller_episode if self._episode_open else None

    def close(self) -> None:




        by = self._close_by if self._close_by is not None else time.monotonic() + _EPISODE_END_S
        if not self._lock.acquire(timeout=max(_seat._END_OPEN_S, by - time.monotonic())):

            threading.Thread(target=self._close_behind, daemon=True, name="seq-close").start()
            return
        try:
            ending, worker, self._episode_open = self._open_episodes(), self._worker, False



            self._no_more = True
            for episode in ending if self._stream is not None else ():
                self._stream.end(episode)
        finally:
            self._lock.release()
        if worker is not None:
            worker.end_episodes_by(ending, by)

        late = time.monotonic() > by - _seat.SPARE_S
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._asks_out += 1
            if self._stream is not None:
                self._stream.close()
            if self._worker is not None:
                self._worker.close(now=late)
                self._worker = None
            if self._standby is not None:
                self._standby.close(now=late)
                self._standby = None
            self._heard_to(self._asked_n + 1)
            self._drop_left()

        self._keepalive_stop.set()
        self._give_back()
        self._asked_out()

        self._told.wait(max(0.0, by - time.monotonic()))

    def _close_behind(self) -> None:
        """close(), as soon as the connect that held the lock past its time has ended."""
        with self._lock:
            pass
        self.close()

    def _move_waits(self) -> bool:
        """Whether the platform told this robot to move and said nothing has room for it yet (its notice's `ready`
        false): the seat keepalive then asks again within seat._MOVE_ASK_S, so the robot moves at the first episode
        boundary after a worker has room - where it heard of that room only at its next beat, every_s on.
        

"""
        if self._closed:
            return False
        rotate = self._rotate
        if isinstance(rotate, dict):
            return rotate.get("ready") is False



        heard = getattr(self._worker, "leaving_since", None)
        return heard is not None and time.monotonic() - heard < _LEAVING_ASK_S

    def _move_ask_now(self) -> bool:
        """Whether its worker has said it is leaving (X-Seq-Leaving) since the last keepalive was sent: the seat
        keepalive asks at once, not seat._MOVE_ASK_S on - its notice an ask sooner.
"""
        heard = getattr(self._worker, "leaving_since", None)
        return heard is not None and (self._beat_mono is None or self._beat_mono < heard)

    def _say_missing(self, waited_s: float, first: int) -> None:
        """An act its worker answered 409 frames_missing - the observations before it, from number `first`, never
        reached it - which goes again after them: how long it waited and why, on the debug log every time and said once
        a connection (warnings.warn), as the robot would otherwise only see an act that took longer.

"""
        line = (f"act() waited {waited_s:.1f} s: its worker had not received the observations posted before it (from "
                f"number {first}), so they were sent again, then the act")
        _log.debug("%s", line)
        with self._lock:
            said, self._said_missing = self._said_missing, True
        if not said:
            warn(f"{line}. Said once a connection; every time on the debug log of \"sequence_ai\"")

    def _say_moving(self, notice: dict) -> None:
        """The platform said this robot's worker is leaving: why, and the latest it is moved by, so a move that comes
        mid-episode at that time is never a surprise - said once each time its worker begins to leave, on stderr as the
        seat's notices are (_say_seat_went). It was a UserWarning, shown with the library's file and source line.
        

"""
        print(f"[sequences] {self._model}: {_moving_words(notice)}", file=sys.stderr, flush=True)

    def _say_not_saved(self, said: Any) -> None:
        """The platform says this robot's episodes are to be kept and its account has no room for them: said once, on
        stderr as the seat's notices are, and again should it come back after room was made. A person's demonstrations
        are among them, and a robot's act never fails for it, so nothing else tells whoever runs it. Nothing from a
        platform that says none."""
        if not isinstance(said, str) or not said:
            self._not_saved_said = False
        elif not self._not_saved_said:
            self._not_saved_said = True
            print(f"[sequences] {self._model}: {said}", file=sys.stderr, flush=True)

    def _say_newer_arm(self, new: Any) -> None:
        """That this robot's arm has a newer version, which has it do otherwise than the copy its machine keeps: made of
        that copy with nothing asked of the platform, it hears so from this answer alone. On stderr, as the others."""
        said = _newer_arm_words(self.arm, new, self.arm_local, getattr(self._gateway, "base_url", ""))
        if said is not None:
            with contextlib.suppress(OSError, ValueError):
                print(f"[sequences] {said}", file=sys.stderr, flush=True)

    def _say_where(self, where: Any) -> None:
        """How far from this robot the worker it now acts on runs, when it runs far, and, where the platform says so
        (where["close_loop"]), that it still closes the robot's loop by the robot's own network ("network") or the
        default network latency ("default"): said once each time its worker changes, on stderr as the seat's other notices
        are. No region is named, whatever a platform
        sends; nothing of a worker near it, nor from a platform that says nothing.
        

"""
        if not isinstance(where, dict):
            return
        far = where.get("far_km")
        km = f"about {round(float(far), -2):,.0f} km from this robot" if isinstance(far, (int, float)) and far > 0 else ""
        if not km:
            return
        loop = where.get("close_loop")
        if loop in ("network", "default"):
            est = "your network's estimate" if loop == "network" else "the default network latency"
            said = f"its worker runs {km}, and by {est} it still closes the robot's loop"
        else:
            said = f"its worker runs {km}, so each act's network latency is that much longer"
        print(f"[sequences] {self._model}: {said}", file=sys.stderr, flush=True)



    def _connect(self, *, renew: bool, move: bool = False, early: bool = False, first: bool = False,
                 insists: bool = False) -> None:
        """
        One POST /v1/act/connect. Builds (or, on an unchanged secret, keeps) the worker
        transport. Must be called under _lock.

        Warming (503) and OutOfCredit (402) are left to propagate: a cold/zeroed fleet answers
        connect with 503+Retry-After, which the control loop's own warming-wait handles
        (respecting Retry-After, bounded by the startup deadline, resuming when ready); 402 is a
        balance problem the caller must see, not something to retry into a hang. A full deployment
        that queues the robot answers 503 with `details.queue_position`, and the same wait polls it
        (Unavailable.queued); the session id stays the same, so the robot keeps its place in line.
        """








        self._await_connecting()



        trace = self._traced_connect() if not renew and not early else None
        request = self._connect_request(move=move, again=not renew and self._connected_once, measures=True)
        n, on = self._asked_n, self._worker
        t_connect = trace.attempt() if trace is not None else time.monotonic()
        try:


            body, t_connect = self._ask_connect("/v1/act/connect/early" if early else "/v1/act/connect", request,
                                                insists, t_connect, trace, renews=renew and not move)
            if self._closing():

                raise _seat.Closed("connection was closed during reconnect")
        except Exception as exc:
            if self._worker is not on and not self._closing():
                return self._went_elsewhere(trace)
            if not self._unsaid(exc, renew):
                self._heard_to(n)
                if self._worker is not None and not renew:
                    self._worker.replaced = True
            self._refused_connect(exc, trace, first)
            raise
        if self._worker is not on:
            return self._went_elsewhere(trace)
        self._heard_to(n)
        self._in_line = False
        connect_ms = (time.monotonic() - t_connect) * 1000.0
        if trace is not None:
            trace.connected(t_connect, body.get("timing") if isinstance(body, dict) else None)
        try:
            self._connect_answer(body, renew=renew, move=move, connect_ms=connect_ms)
        except Exception as exc:
            if trace is not None:
                self._trace = None
                trace.failed(error_of(exc), stage="gateway")
            raise
        self._traced(trace)

    def _went_elsewhere(self, trace: Optional[ConnectTrace]) -> None:
        """The robot went to another worker, its connection open already, while the platform was asked (_onto_standby):
        what it says of the one the robot left is old news, a refusal too. Under _lock."""
        if trace is not None:
            self._trace = None
            trace.dropped()

    def _traced_connect(self) -> ConnectTrace:
        """The trace of a connect with no worker, begun or gone on with. Under _lock."""
        if self._trace is None or self._trace.done:
            self._trace = ConnectTrace(self._report_trace, reconnect=self._connected_once)
        return self._trace

    def _traced(self, trace: Optional[ConnectTrace]) -> None:
        """The robot has its worker: the trace goes on with the connection to it, ended by its first act (post_act).
        Under _lock."""
        if trace is not None:
            self._trace, self._connected_once = None, True
            if self._worker is not None:
                self._worker.connect_trace = trace

    def _refused_connect(self, exc: Exception, trace: Optional[ConnectTrace], first: bool = False) -> None:
        """What a connect that placed the robot nowhere met, noted: in line or not, over for good, and its trace, which
        goes on while the robot waits for a worker or a seat. `first` (place): one a ready poll would have met too is
        dropped, and its robot holds nothing to give back - but its owner's stop is reported, for its owner to read how
        often a robot came meanwhile (`sequence policy status`). Under _lock."""
        _say_its_start(exc, self._model)
        if isinstance(exc, SequencesError) and exc.details.get("reason") == "only_443":
            _addresses.lets_any(self._uplinks())
        if isinstance(exc, Unavailable):
            self._in_line = exc.queued
        if isinstance(exc, NewVersion):
            self._ended = exc.details
        if trace is not None:
            if isinstance(exc, Unavailable) and (exc.warming or exc.queued):
                trace.wait(queued=exc.queued)
            else:
                self._trace = None
                if first and _as_its_poll(exc):


                    if trace.attempts == 1 and not isinstance(exc, Unavailable) and exc.details.get("state") != "building":
                        self._hold.holds_none()
                    if not (isinstance(exc, Conflict) and exc.details.get("state") == "stopped"):
                        trace.dropped()
                        return
                trace.failed(error_of(exc), stage=_refused_in(exc))

    def _ask_connect(self, path: str, request: dict, insists: bool, sent_at: float, trace: Optional[ConnectTrace] = None,
                     *, renews: bool = False) -> tuple:
        """The gateway's answer to a connect at `path` sent at `sent_at`, and when the connect it answers was sent (one
        told to wait is asked again once: _timed_again; one not answered, where the caller `insists`: _ask_on). Built
        under the lock, sent without it (_aside), taken under it, as _renew_ahead does. Called under the lock."""
        self._asks_out += 1
        try:
            with self._aside(renews):
                try:
                    return (self._ask_on if insists else self._timed_again)(path, request, sent_at, trace)
                finally:
                    self._no_seat_left()
        finally:
            self._asked_out()

    @contextlib.contextmanager
    def _aside(self, renews: bool = False):
        """This lock let go - the caller's hold of it, taken once, not from inside another hold - while the platform, or
        a worker, is waited for: a connect under way (_connecting), so whoever else would connect waits for it
        (_await_connecting, on `_connected`), and observe() goes on: its observation sent to the worker the robot is on
        where the connect only `renews` its lease there, else kept for the next act (direct_observe._reachable).
        WHY: either takes seconds, the platform 30 at most, and a robot's loop, or its camera's, that waits for this
        lock in observe() meanwhile plays nothing and holds nothing: an arm driven by velocities goes on at its last
        one."""
        self._connecting, self._renews = True, renews
        self._lock.release()
        try:
            yield
        finally:
            self._lock.acquire()
            self._connecting = self._renews = False
            self._connected.notify_all()

    def _no_seat_left(self) -> None:
        """A connect ended: the seat it may hold given back too, where the robot gave its own back for good since it was
        asked for."""
        if self._closing():
            _seat._give_back(self._hold)

    def _ask_on(self, path: str, request: dict, sent_at: float, trace: Optional[ConnectTrace]) -> tuple:
        """_timed_again's answer to a connect that an act or observe() waits for, sent and not answered in time asked
        again while the robot's own bound lasts (connect(timeout_s=)), and waited for twice as long each time.
        WHY: that bound was once how long the one answer was waited for: a robot that set it longer than
        DEFAULT_TIMEOUT_S is told no sooner than then that none came, be it lost or only slow."""
        began, waits_s = time.monotonic(), self._timeout_s
        while True:
            try:
                return self._timed_again(path, request, sent_at, trace, waits_s)
            except Unavailable as exc:
                left = (self._own_timeout_s or 0.0) - (time.monotonic() - began)
                if left <= 0 or self._closed or self._ending or not isinstance(exc.__cause__, httpx.ReadTimeout):
                    raise
            waits_s = min(2 * waits_s, left)
            sent_at = trace.attempt() if trace is not None else time.monotonic()

    def _timed_again(self, path: str, request: dict, sent_at: float, trace: Optional[ConnectTrace],
                     waits_s: Optional[float] = None) -> tuple:
        """The gateway's answer to the connect `request` sent at `sent_at` (_ask_connect), waited for `waits_s`
        (_timeout_s where None), and when the connect it answers was sent. One told to wait that names a worker, where
        the connect said it measures (measures): that worker timed (_timed) and asked again at once, once, saying it
        measures no more - with the round trip timed (outside_ms), or with none where the worker did not answer in time
        or no address was named, which the platform then decides without. Any other answer raised as it came, nothing
        asked again. With the lock let go or held, as _ask_connect has it.
        WHY: a robot that says no round trip is seated by a default one, and turned away from a seat a robot as near as
        it is would get; and the platform waits for its timing before it starts a worker for it."""
        waits_s = self._timeout_s if waits_s is None else waits_s

        anew: dict = {"ended": self._closing} if self._connected_once else {}
        try:
            return self._gateway.post(path, request, timeout_s=waits_s, **anew), sent_at
        except Unavailable as told:
            address, queued = getattr(told, "measure", None), told.queued
            if not (request.get("measures") and address and (told.warming or queued)):
                raise
            ms = self._timed(address, sent_at)
            if self._closed:
                raise
        if trace is not None:
            trace.wait(queued=queued)
        sent_at = trace.attempt() if trace is not None else time.monotonic()
        again = {key: value for key, value in request.items() if key != "measures"}
        if ms is not None:
            again["outside_ms"] = ms
        return self._gateway.post(path, again, timeout_s=waits_s, **anew), sent_at

    def _timed(self, address: str, sent_at: float) -> Optional[int]:
        """The round trip to `address`, the worker a connect told to wait names (its answer's outside.MEASURE_HEADER,
        which transport.Transport keeps on it as `measure`), timed by one request to it (outside.timed) - for
        MEASURE_MOST_S at most, never past the connect's own timeout from `sent_at` - and kept for the connects after
        (_timed_ms). None where it is no address, or the worker did not answer in that time: the robot's connects then
        say they measure no more (_timing_failed). Under the lock, or with it let go (_ask_connect)."""
        limit_s = min(_outside.MEASURE_MOST_S, self._timeout_s - (time.monotonic() - sent_at))
        ms = _outside.timed(address, limit_s) if limit_s > 0 else None
        with self._lock:
            if ms is None:
                self._timing_failed = True
            else:
                self._timed_ms = ms
        return ms

    def _await_connecting(self) -> None:
        """Wait - the lock let go meanwhile - for a connect another thread has under way with the lock let go
        (_ask_connect): its answer is this connection's, and a second connect beside it would race it to the gateway.
        Called under the lock, taken once."""
        while self._connecting and not self._closed:
            self._connected.wait(0.25)

    def connect_stopped(self, exc: Optional[BaseException]) -> None:
        """The robot's wait for a worker ended with none - given up (`exc`, what it was told), or stopped by its robot
        (None, interrupt()): the trace of the connect under way ended so, failed in the stage it waited in, or dropped
        unsaid."""
        with self._lock:
            trace, self._trace = self._trace, None
        if trace is None:
            return
        if exc is None:
            trace.dropped()
        else:
            trace.failed(error_of(exc))

    def _trace_ready_poll(self, body: Any) -> None:
        """Begin (or go on with) the connect trace on a ready poll that names this session - the robot's first ask for a
        worker.

        WHY: wait_until_ready() polls /v1/act/ready before its connects - the one that places the robot, the one that
        opens its connection once it is ready - and a trace begun in _connect left the robot's wait for a starting
        worker out of `sequence policy status`'s "how fast to the first answer" - it read the connect and first act alone
        . Begun here, the wait is counted (cold_start /
        queue) while a poll says a worker starts for the robot or it waits in line; _connect (place, connect_ahead, or
        the first act) reuses this same trace (self._trace, not done), so total_ms spans the first ask to the first act.
        A robot that gives up or is interrupted mid-wait ends it in the stage it waited in (connect_stopped,
        waits._gave_up); one already on a worker is not a new connect.

        
"""
        with self._lock:
            if self._closed or (self._worker is not None and not self._worker.gone):
                return
            if self._trace is None or self._trace.done:
                self._trace = ConnectTrace(self._report_trace, reconnect=self._connected_once)



            said = body if isinstance(body, dict) else {}
            if said.get("ready") is not True and said.get("status") != "cold":
                self._trace.wait(queued=said.get("status") == "queued")

    def _report_trace(self, report: dict) -> None:
        """A connect's trace ended: its report to the Policy's reporter (on_trace), best effort."""
        said = self.on_trace
        if said is not None:
            said(report)

    def _connect_request(self, *, move: bool, again: bool = False, measures: bool = False) -> dict:
        """The body of one POST /v1/act/connect, the session marked as having reached it. Under _lock. `again`: a
        connect, not a renewal, of a robot that was connected before - one whose seat went with a worker that went away
        is then seated by the platform as a robot moving off it (a free seat beside robots first), never as a new one.
        Every body names the language model the robot asked its robot-use agent to run on (connect(language_model=)),
        where it asked for one: the first connect, each renewal, a move, a switch and a place asked early are all built
        here, and a body that named none would be run and billed on the agent's default from that connect on.
        `measures`: a connect whose answer is read for a worker to time (_timed_again), which says so while the robot
        has no round trip to say and no timing of its failed."""
        outside_ms = self._outside_ms()
        request = {"model": self._model,
                   "session": self._session, "standby": True, **({"move": True} if move else {}),

                   **({"reaches": self.reaches} if self.reaches is not None else {}),

                   "ahead": True,
                   **({"switched": True} if self._switched else {}),

                   **({"moved": True} if self._left is not None else {}),


                   **({"stuck": True} if self._stuck else {}),
                   **({"again": True} if again else {}),


                   **({"language_model": self._language_model} if self._language_model is not None else {}),



                   **({"arm": self.arm} if self.arm else {}),


                   **({"arm_sha256": self.arm_sha256} if self.arm_sha256 else {}),


                   **({"on_version": self._epoch} if self._epoch is not None else {}),


                   **({"outside_ms": outside_ms} if outside_ms is not None else {}),
                   **({"measures": True} if measures and outside_ms is None and not self._timing_failed else {})}

        self._hold.asks()
        self._asked_n += 1
        _seat._guard_signals()
        return request

    @property
    def reaches(self) -> Optional[str]:
        """What this robot's connects and ready polls say of the ports it goes to (worker_addresses.reaches): None on a
        server of its own, whose port is its user's. One let through to a port no rule names goes to any, whatever another
        robot of the process took its network for since: the platform would take it off the worker it acts on."""
        if getattr(self._gateway, "own", False):
            return None
        if any(port is not None and port not in _addresses.NAMED_PORTS for port in self._ports_reached):
            return "any"
        return _addresses.reaches(self._uplinks())

    def _uplinks(self) -> tuple:
        return tuple(self._lines) if self._lines else (None,)

    def _outside_ms(self) -> Optional[int]:
        """The round trip a connect says: what the robot's acts spend outside the worker it holds, or held last
        (outside.Window, its connection's), else what it timed to a worker a connect told to wait named (_timed); None
        where it measured neither."""
        worker = self._worker
        said = worker.outside.said() if worker is not None else None
        return said if said is not None else self._timed_ms

    def _made(self, body: dict, connect_ms: float) -> _WorkerTransport:
        """The connection to the worker a connect's answer names, its stream opening from now, behind the caller's back,
        so its first observation and act do not wait for the handshake."""
        made = _WorkerTransport(body["worker_url"], body["direct_secret"], body["cert_fingerprint"], self._timeout_s,
                                session=self._session, lines=self._lines, urls=body.get("worker_urls"))
        made.connect_ms = connect_ms
        made.on_open, made.ask = self._port_reached(), self._asker(made)
        made.own = getattr(self._gateway, "own", False)
        was = self._worker
        made.dials = made.own and was is not None
        if was is not None and was._base == made._base:
            made.untold = was.untold
        made.prewarm()
        return made

    def _connect_answer(self, body: Any, *, renew: bool, move: bool, connect_ms: float,
                        made: Optional[_WorkerTransport] = None) -> None:
        """What a connect answered (_connect), taken: its contracts, its word that the worker is leaving, its parameters,
        the seat's keepalive - and the worker connection, kept on an unchanged secret, else built anew (`made`: built as
        the answer came, _heard). Under _lock."""

        lost = None
        if not renew:
            lost, self._lost_why = self._lost_why, None
        self._take_contract(body)

        back = made is not None and self._left is not None and made is self._left[0]
        was, told = self._left[1:] if back else (self._rotate, [])
        self._rotate = body.get("rotate") if isinstance(body, dict) else None
        if isinstance(self._rotate, dict) and not was:
            self._say_moving(self._rotate)
        self._say_not_saved(body.get("not_saved") if isinstance(body, dict) else None)
        self._say_newer_arm(body.get("newer_arm") if isinstance(body, dict) else None)
        self._take_params(dict(body["params"]))
        self._take_request_timeout(body.get("request_timeout_s"))


        try:
            worker_url, _, _ = body["worker_url"], body["direct_secret"], body["cert_fingerprint"]
            lease = body.get("lease") or {}
            epoch = lease.get("epoch")
            ttl_s = float(lease.get("ttl_s") or 0.0)
        except (KeyError, TypeError, ValueError):


            raise SequencesError("malformed /v1/act/connect response") from None



        self._seat_alive(body)
        self._take_standby(body.get("standby"))
        self._plan_standby_ask(body.get("standby_retry_s"))
        self._names_none = self._told_ahead() and not self._standby_moves
        self._switched = self._stuck = False



        secret_unchanged = (renew and self._worker is not None and epoch is not None and epoch == self._epoch
                            and getattr(self._worker, "_base", None) == str(worker_url).rstrip("/"))



        stayed = move and self._names_worker(body)
        if secret_unchanged or stayed:
            self._worker.replaced = False
            self._worker.answers_on(body.get("worker_urls"))
            self._set_lease(ttl_s)
            if self._left is not None:
                self._drop_left()
                self._say_where(body.get("where"))
            elif self._names_none and not move and not self._episode_open:
                self._lease_deadline = time.monotonic()
            if _which.runs(body.get("runs")).get("code") or not _which.runs(self._runs):

                self._runs = body.get("runs")
            return

        self._runs = body.get("runs")
        new_worker = made if made is not None else self._made(body, connect_ms)
        old = self._worker






        kept = (old is not None and epoch is not None and epoch == self._epoch
                and getattr(old, "_base", None) == str(worker_url).rstrip("/"))


        carries_on = old is not None and not kept and self._carries_on(old, new_worker, lost)
        self._ended_first(told)
        if self._closing() or self._worker is not old:
            new_worker.close()
            if self._closing():
                raise _seat.Closed("connection was closed during reconnect")
            return
        self._worker, self._dialable = new_worker, None
        new_worker.unanswered, new_worker.was_reached = (old.unanswered, old.reached) if kept else (False, False)


        new_worker._answers_pings = new_worker._answers_pings or kept and old._answers_pings

        new_worker._says_lost = new_worker._says_lost or kept and old._says_lost


        if kept and new_worker._resumes is None:
            new_worker._resumes = old._resumes
        new_worker.read_each = old is not None and old.reads_each
        if kept and self._resumed is not None and self._resumed[1] is old:


            new_worker.switched, new_worker.switched_acted = old.switched, old.switched_acted
            self._resumed = (self._resumed[0], new_worker)
        self._epoch = epoch
        self._set_lease(ttl_s)
        if not kept:
            self._dialed_back = 0
            self._say_where(body.get("where"))
        if old is not None:
            if carries_on:
                self._resume_episode(new_worker, lost, onto=_ONTO_ANOTHER)
            elif not kept:
                there = self._open_episodes()
                self._rotate_episode(was if isinstance(was, dict) and not back else None, reached=old.reached)
                self._over_there(old, there)
            try:
                old.close()
            except Exception:
                pass
        self._drop_left()

    def _take_standby(self, said: Any) -> None:
        """The standby copy a connect named (`standby`: its worker's address, secret, certificate and lease, as the
        worker's own), its connection opened at once (prewarm) - the one kept is kept on the same address and secret,
        another closed; none named, none kept. A malformed one is none: its body carries a secret, so it is never said.
        Under _lock."""
        old, fresh = self._standby, None
        if isinstance(said, dict):
            try:
                url, secret, fingerprint = said["worker_url"], said["direct_secret"], said["cert_fingerprint"]
                lease = said.get("lease") or {}
                epoch, ttl_s = lease.get("epoch"), float(lease.get("ttl_s") or 0.0)
            except (KeyError, TypeError, ValueError):
                said = None
            else:
                if old is not None and not old.gone and old.same(url, secret) and epoch == self._standby_epoch:
                    fresh = old
                    fresh.answers_on(said.get("worker_urls"))
                else:
                    fresh = _WorkerTransport(url, secret, fingerprint, self._timeout_s, session=self._session,
                                             lines=self._lines, urls=said.get("worker_urls"))
                    fresh.on_open, fresh.ask = self._port_reached(), self._asker(fresh)
                    fresh.prewarm()
                    self._standby_seen = time.monotonic()
                self._standby_epoch, self._standby_ttl_s = epoch, ttl_s
        self._standby = fresh
        self._standby_runs = said.get("runs") if fresh is not None else None
        self._standby_moves = fresh is not None and said.get("for_move") is True
        self._standby_spare = fresh is not None and said.get("spare") is not False
        if self._standby_spare:
            self._keep.s = _observe.KEEP_SERVED_S
        if old is not None and old is not fresh:
            try:
                old.close()
            except Exception:
                pass

    def _plan_standby_ask(self, retry: Any) -> None:
        """When to ask again for the standby a connect could not hold (its `standby_retry_s`, the platform's pace): a
        standby held, or none said - a deployment that keeps no spare worker - no ask, the gap
        over; said, the ask already planned stands (each ask plans the next: _renew_ahead), else one `retry` seconds on,
        the gap begun now unless a let-go began it. Under _lock."""
        if self._standby is not None or isinstance(retry, bool) or not isinstance(retry, (int, float)) or retry <= 0:
            self._standby_ask_at, self._standby_ask_s, self._standby_ask_from = None, 0.0, None
            return
        self._standby_retry_s = float(retry)
        if self._standby_ask_at is None:
            now = time.monotonic()
            self._standby_ask_from = self._standby_ask_from or now
            self._standby_ask_s = self._standby_retry_s
            self._standby_ask_at = now + self._standby_ask_s

    def _ask_standby(self) -> None:
        """A standby asked for at the next beat, not at the lease's renewal, then at the platform's pace (_renew_ahead).
        Under _lock."""
        now = time.monotonic()
        self._standby_retry_s = self._standby_retry_s or _STANDBY_ASK_S
        self._standby_ask_from, self._standby_ask_s, self._standby_ask_at = now, self._standby_retry_s, now

    def _keep_standby(self) -> None:
        """From the seat keepalive's thread: the standby's stream kept open - a /ping each _STANDBY_PING_S, so no
        idle timeout between here and its worker closes it before an act needs it - and one that does not answer, or the
        robot is to move to and whose stream ended, let go (_drop_standby). Never raises."""
        with self._lock:
            standby = self._standby
            if self._closed or standby is None:
                return
            ended = self._standby_moves and standby._stream_opening.is_set() and not standby.streaming
            if not ended and time.monotonic() - self._standby_seen < _STANDBY_PING_S:
                return
        alive = not ended and standby.alive()
        with self._lock:
            if self._standby is not standby:
                return
            if alive:
                self._standby_seen = time.monotonic()
                return
            self._drop_standby()

    def _drop_standby(self) -> None:
        """The standby at hand does not answer: its connection closed, and another asked for (_ask_standby) - of a
        deployment that keeps spare workers, or of a platform that names the one the robot moves to. Under _lock."""
        standby, self._standby = self._standby, None
        if self._standby_spare or self._told_ahead():
            self._ask_standby()
        self._standby_moves = self._standby_spare = False
        standby.close()

    def _onto_standby(self) -> _WorkerTransport:
        """The robot's worker is its standby from here, its connection open already, and the platform is to be told
        (_report_switch): the worker it was on. Under _lock."""
        left, standby = self._worker, self._standby
        self._standby, self._standby_moves, self._standby_spare = None, False, False
        self._worker, self._epoch = standby, self._standby_epoch
        standby.read_each = left is not None and left.reads_each
        self._runs = self._standby_runs
        self._dialable, self._dialed_back = None, 0
        self._heard_to(self._asked_n + 1)
        self._set_lease(self._standby_ttl_s)
        self._switched = True
        return left

    def _switch(self, stale: _WorkerTransport, why: str, reconnect: _Reconnect) -> bool:
        """The worker an act was on (`stale`) stopped answering - `why`, in words that name no machine - so the act goes
        to the standby copy at once, its connection already open: no connect between, the platform told after it, in
        the background (_report_switch). The robot's episode goes on there under its id when the standby reads its state
        back, or was not heard yet (_resumes_on), else in a new one, as after a reconnect to another worker:
        a copy that reads nothing back holds none of this one's state. False when there is no standby to go to, or none
        that is there (_failover): the act's reconnect goes through the platform, as before. True too when another thread
        already moved on from `stale`: the act goes again on what it moved to. A standby that said it reads no episode
        back is asked once more first (/ping, _SWITCH_ASK_S at most): it says so on each answer, and the keepalive asks
        it only each _STANDBY_PING_S, so one whose worker took its deployment's standby setting after the robot took it
        (a deploy's first worker, with buffer_workers raised live) had the episode go on as a new one.

"""
        with self._lock:
            asked = None if self._closed or self._worker is not stale else self._failover()
            asks = (asked is not None and not asked.gone and asked.resumes is not True
                    and not self._resumes_on(asked, stale))
        if asks:
            asked.alive(timeout_s=_SWITCH_ASK_S)
        with self._lock:
            if self._closed:
                return False
            if self._worker is not stale:
                return True
            standby = self._failover()
            if standby is None or standby.gone:
                return False
            self._onto_standby()

            reconnect.route = "standby"
            if self._resumes_on(standby, stale):
                self._resume_episode(standby, why)
            else:
                self._rotate_episode(standby=f"{_ONTO_STANDBY} {why}", reached=stale.reached)
            _marked.force(self)
        try:
            stale.close()
        except Exception:
            pass
        threading.Thread(target=self._report_switch, daemon=True, name="seq-standby-switch").start()
        return True

    def _report_switch(self) -> None:
        """The platform told that this robot's act went to its standby (a connect, `switched`), or that the robot moved
        there between episodes (`moved` too), sent with no lock held: it moves the robot's seat there and names another
        standby. An answer on the worker the robot is on now is taken - its lease, its next standby; any other, or none,
        is left for the next renewal, which says `switched` again until one is taken. A robot that moved goes where the
        answer says instead (_heard): its seat could not follow it. Never raises."""
        with self._lock:
            if self._closed or self._renewing or self._moved is not None or not self._switched:
                return
            worker = self._worker
            request, n = self._connect_request(move=False), self._asked_n
            self._renewing = True
        self._renewed(worker, request, n)

    def _renewed(self, worker: _WorkerTransport, request: dict, n: int,
                 within_s: float = _RENEW_AHEAD_TIMEOUT_S) -> "bool | Exception | None":
        """A renewal, `request`, the `n`th connect, sent with no lock held - its caller set _renewing under the lock -
        and its answer taken where it is on `worker`, the one the robot is on: True. False where the platform named
        another worker: the robot's next act goes there (_heard), but not from the report of a switch its worker's
        failure made, said again until it is taken (_report_switch). An answer it cannot take, or none, is left for the
        act's own renewal at the deadline: what it met, or None. The seat it brings a robot closed meanwhile is given
        back. Never raises."""
        with self._lock:
            if self._closing():
                self._renewing = False
                return None
            self._asks_out += 1
            self._told.clear()
        try:
            return self._renewed_on(worker, request, n, within_s)
        finally:
            self._no_seat_left()
            self._asked_out()
            self._told.set()

    def _renewed_on(self, worker: _WorkerTransport, request: dict, n: int,
                    within_s: float) -> "bool | Exception | None":
        body, connect_ms, met = None, 0.0, None

        timeout_s = min(float(self._timeout_s or within_s), within_s)
        try:
            t_connect = time.monotonic()
            body = self._gateway.post("/v1/act/connect", request, timeout_s=timeout_s)
            connect_ms = (time.monotonic() - t_connect) * 1000.0
        except Exception as exc:
            met = exc.with_traceback(None)
        with self._lock:
            self._renewing = False
            if body is None or self._closed or self._worker is not worker or n < self._heard_n:
                return met
            if not self._names_worker(body):
                if not request.get("switched") or request.get("moved") or self._moved is not None:
                    ask = _Ask(n, None, None)
                    ask.body, ask.ms = body, connect_ms
                    self._heard(ask)
                return False
            self._heard_to(n)
            try:
                self._connect_answer(body, renew=True, move=False, connect_ms=connect_ms)
            except Exception:
                pass
            return True

    def _asker(self, worker: _WorkerTransport) -> Optional[Callable[..., Optional[float]]]:
        """`worker`'s `ask` (_ask_addresses): None where asking tells no more - a server of the robot's own, which has
        one address, and a worker asked about ASKS_MOST times. It holds this connection weakly: a worker kept by its own
        threads keeps no connection alive."""
        if getattr(self._gateway, "own", False) or self._asked_addresses.get(worker._base, 0) >= ASKS_MOST:
            return None
        asks = weakref.WeakMethod(self._ask_addresses)
        return lambda worker, uplink, silent: ask(worker, uplink, silent) if (ask := asks()) is not None else None

    def _ask_addresses(self, worker: _WorkerTransport, uplink: Optional[str], silent: bool) -> Optional[float]:
        """The platform asked again where `worker` answers, whose one address the network behind `uplink` stops: a
        renewal, its answer naming the worker's other address on the connection it keeps (answers_on), the standby's
        too, and that of the one the robot's next act goes to (_next). One it has there still for this robot, seen to
        answer just now, at a port it was given as it started and no other address, is no worker gone: the network lets
        out port 443 alone, which the next one says (`reaches`), and the platform gives the robot one it reaches. One at
        8080 says nothing yet: its machine just started, and its name on 443 comes a moment later. In how long asking
        again may tell more, None: never - once the platform named another worker in its place, or has none for it yet,
        nor past ASKS_MOST for this one.
        One that is `silent` - no answer at all, not even a refusal - is gone as like as not, where the network lets the
        robot through to such a port, or no other address is to come: the robot goes on on the standby it is connected
        to, or the platform is told that it lost that worker, as an act's reconnect tells it, and told again for as long
        as the robot dials it (_lost_again)."""
        asked = self._asked_addresses.get(worker._base, 0)
        lost = silent and (asked >= ASKS_MOST - 1 or len(worker._addresses) > 1
                           or any(_addresses.let_through(address, uplink) for address in worker._addresses))
        if lost and self._leaves_lost(worker):
            return None
        with self._lock:
            current, next_ = self._worker, self._next()
            if self._closed or (asked >= ASKS_MOST and not lost):
                return None
            if self._renewing or self._connecting:
                return _addresses.ASK_EVERY_S
            if (worker not in (current, self._standby, next_) or (worker is current and next_ is not None)
                    or (lost and worker._opened_at)):
                return None
            if current is None or (lost and worker not in (current, next_)):
                return _addresses.ASK_EVERY_S
            again_s = _addresses.ASK_EVERY_S
            if lost:
                wait_s, again_s = self._lost_again(worker)
                if wait_s > 0.0:
                    return wait_s
            else:
                self._asked_addresses[worker._base] = asked + 1
            request, n = self._connect_request(move=False, again=lost and self._connected_once), self._asked_n
            self._renewing = True

        came = self._renewed(current, request, n, **({"within_s": DEFAULT_TIMEOUT_S} if lost else {}))
        self._report_switch()
        told = request["reaches"] == "443"


        none_yet = (told or lost) and isinstance(came, SequencesError) and not self._unsaid(came)
        with self._lock:
            there = worker in (self._worker, self._standby, self._next())
        named = came is True or (came is False and there and worker is next_)
        if (came is not False or named) and not none_yet:
            if (named and there and not lost and len(worker._addresses) == 1
                    and _addresses.port_of(worker._base) not in _addresses.NAMED_PORTS):
                _addresses.lets_443_alone(uplink, worker._base, worker._verify)
            return max(again_s, getattr(came, "retry_after_s", None) or 0.0) if there else None
        if not lost:
            self._asked_addresses[current._base] = ASKS_MOST
        if worker in (current, next_):
            with self._lock:
                worker.gone = True
            worker.give_up_opening()
            if told and (came is False or isinstance(came, Unavailable)):
                _addresses.say_elsewhere(worker._base)
        return None

    def _leaves_lost(self, worker: _WorkerTransport) -> bool:
        """The robot goes on on the standby it is connected to, `worker`, which it was given, never having answered:
        whether it did."""
        with self._lock:
            standby = self._failover()
            if worker is not self._worker or worker._opened_at or standby is None or not standby.streaming:
                return False
        return self._switch(worker, _UNREACHED, self._count_reconnect())

    def _lost_again(self, worker: _WorkerTransport) -> tuple:
        """In how long the platform is next told that nothing answers at `worker`, however often its robot dials it anew
        (_LOST_AGAIN_S): 0 for now, with how long after that again. Under _lock."""
        now = time.monotonic()
        due, pause_s = self._lost_asks.get(worker._base, (now, _LOST_AGAIN_S))
        if now < due:
            return due - now, 0.0
        again_s = random.uniform(1.0, 1.2) * pause_s
        self._lost_asks[worker._base] = (now + again_s, min(2 * pause_s, _LOST_AGAIN_MOST_S))
        return 0.0, again_s

    def _next(self) -> Optional[_WorkerTransport]:
        """The connection to the worker the platform has the robot on by now, which its next act goes to, if any."""
        return self._moved.made if self._moved is not None else None

    def _chunk_s(self) -> Optional[float]:
        """How long one answer plays, its valid steps at hz as connect said them; None when it said neither."""
        hz, valid = self._plays.get("hz"), self._plays.get("action_chunk_valid_len")
        if isinstance(hz, bool) or not isinstance(hz, (int, float)) or hz <= 0:
            return None
        if isinstance(valid, bool) or not isinstance(valid, int) or valid < 1:
            return None
        return valid / float(hz)

    def chunk_ends(self) -> Optional[float]:
        """When the answer the robot plays runs out, on time.monotonic(): its act's send time plus its valid steps at
        hz - what an act sent now tells the worker is left of it (X-Seq-Chunk-Left-Ms); None before an answer on this
        worker, or where the policy declares no valid length or hz (stale.py)."""
        chunk_s = self._chunk_s()
        asked = getattr(self._worker, "_playing_asked", None)
        return None if chunk_s is None or asked is None else asked + chunk_s

    def heartbeat(self, body: dict) -> None:
        """A heartbeat on the stream to the worker this robot holds now (heartbeat.py): none before a worker, nor after
        close."""
        worker = self._worker
        if worker is not None and not self._closed:
            worker.post_heartbeat(body)

    def note_outside(self, ms: float) -> None:
        """An act this robot's worker answered spent `ms` outside it (its time less the worker's handler_ms): into the
        window of the worker's connection, which its next acts tell the worker (outside.Window)."""
        worker = self._worker
        if worker is not None:
            worker.note_outside(ms)

    @property
    def steps_played(self) -> Optional[int]:
        """How many steps the robot plays between asking for an answer and needing it, as the policy declares it - its
        action_chunk_valid_len less its action_chunk_replan_at (capacity.wait_steps) - for the act's report, over hz the
        time the answer must arrive in; None when it declares no valid length, asks at its last valid step (its robot
        waits for every answer), or before the connect that says it."""
        from .capacity import wait_steps

        steps = wait_steps(self._plays.get("action_chunk_valid_len"), self._plays.get("action_chunk_replan_at"))
        return steps or None

    def _take_request_timeout(self, said) -> None:
        """What the deployment allows one act, in seconds, as its connect or a keepalive says it (none: not said): an
        act waits that long and a little more, so the worker's own 504 at that deadline is what the robot reads."""
        try:
            value = float(said or 0.0)
        except (TypeError, ValueError):
            value = 0.0
        self._request_timeout_s = value if value > 0 else None

    def _take_contract(self, body: dict) -> None:
        """Keep what connect returned of the policy's declarations: how its answers play (hz, action_chunk_valid_len,
        action_chunk_replan_at, contract 0.5.35) and how long its robot waits for an answer where it sets that
        (max_wait_for_batch, contract 0.5.45) - what late.py holds an answer to."""
        if not isinstance(body, dict):
            return
        self._plays = {k: body[k] for k in ("hz", "action_chunk_valid_len", "action_chunk_replan_at",
                                            "max_wait_for_batch") if body.get(k)}
        self.contract = {}

    @property
    def runs(self) -> Any:
        """What the robot's worker is said to run (which.runs): by the platform as it connected the robot; by a server of
        your own as the robot's stream to it opened, and by its /ping until one has."""
        opened = getattr(self._worker, "runs", None) if getattr(self._gateway, "own", False) is True else None
        return self._runs if opened is None else opened

    def _ensure_connected(self, *, acting: bool = False) -> bool:
        """Connected, where nothing is or its worker was lost. `acting`: for an act (post) - a connect after its worker
        was lost is one of the reconnects an act makes, counted and held to the window (_window_full); observe() waits for
        its first connect alone (_reachable). Returns whether this call waited for a connect."""
        with self._lock:
            waited = self._connecting and not self._closed
            self._await_connecting()
            if acting and not self._closed and self._take_moved():
                return True
            lost = self._worker
            if self._closed or (lost is not None and not lost.gone):
                return waited
            dials = acting and lost is not None and lost is self._dialable and self._may_dial(lost)
            if lost is not None and acting:

                if (not dials and self._no_worker is not None and self._no_worker.lost is lost
                        and time.monotonic() < self._no_worker.until):
                    raise self._no_worker.met.with_traceback(None)


                spent = self._window_full()
                if spent is not None:
                    raise self._spent(self._lost_last if isinstance(self._lost_last, Unavailable) else Unavailable(
                        "its worker was lost", status=503, retryable=True, details={"reason": "network"}), spent)
            if not dials:
                made = None
                if lost is not None and acting:
                    made = self._count_reconnect()
                    made.route = "gateway"
                asked_at = time.monotonic()
                try:
                    self._connect(renew=False, insists=True)
                except Exception as exc:
                    if made is not None:
                        self._gave_none(made, lost, exc)
                    raise
                self._asked_s = time.monotonic() - asked_at
                return True
        self._reconnect(lost, backoff_attempt=None, standby=_UNREACHED, dials=True)
        return True

    def connect_ahead(self, *, wait: bool = False, wait_s: Optional[float] = None,
                      stop: Optional[threading.Event] = None) -> Optional[NotOpen]:
        """
        Connect now, in the background, when nothing is connected - the platform connect, then the worker's connection
        opened (prewarm) - so a first act after Policy.wait_until_ready() waits for neither: measured, a connect and the
        handshake behind it took 2-4 s. Best effort: what fails here is the first act's to meet, as it would have been;
        an act that comes while this runs waits for it (_lock), never a second connect.



        `wait`: wait until the connection to the worker is open - the platform connect answered, the TLS handshake done
        and the worker's certificate checked - and say whether it is: None once it is, else a NotOpen (which stage, what
        it met or that it was still under way). For at most DEFAULT_TIMEOUT_S, connect(timeout_s=) where that is shorter,
        or `wait_s` when that is shorter still. Nothing is raised and
        nothing is cut short: what failed, the first act meets as it would have (it connects, or opens a connection,
        again); what was still under way goes on, and the first act waits for it. Without `wait` this returns at once.
        `stop` (the robot's interrupt), once set, ends the wait: still under way, which the caller reads as interrupted.
        Before, wait_until_ready() returned as this began, so an act sent at once waited out the rest; now the robot is
        told ready once its connection is open.
        


        """
        if self._closed:
            return None
        t0 = time.monotonic()

        limit = self._timeout_s if wait_s is None else min(wait_s, self._timeout_s)
        worker = self._worker
        if worker is None or worker.gone:

            finished, failed = threading.Event(), []

            def _run() -> None:
                try:
                    self._ensure_connected()
                except Exception as exc:
                    failed.append(exc)
                finally:
                    finished.set()

            threading.Thread(target=_run, daemon=True, name="seq-connect-ahead").start()
            if not wait:
                return None
            if not _wait_set(finished, limit, stop):
                return NotOpen("connect", None, time.monotonic() - t0)
            if failed:


                exc = failed[0]
                said = str(exc) if isinstance(exc, SequencesError) else type(exc).__name__
                return NotOpen("connect", said, time.monotonic() - t0)
            worker = self._worker
            if worker is None:
                return None
        elif not wait:
            return None


        while True:
            waiting = time.monotonic()
            why = worker.wait_open(limit - (waiting - t0), stop)
            with self._lock:
                on = worker

                if not self._closed and not self._connecting and self._worker is worker and self._take_moved():
                    worker = self._worker
                elif worker.gone and not worker._opened_at and not self._closed:
                    return NotOpen("elsewhere", None, time.monotonic() - t0)
            if worker is on:
                break
            if not on._opened_at and self.reaches != "443":

                warn(f"The robot's worker did not answer on {_addresses.ports_said(on._addresses)}, and the platform gave "
                     "it another: waiting for the connection to that one. Nothing to change.")
        if why is None:
            return None
        stopped = self._port_stopped(worker, time.monotonic() - waiting)
        return NotOpen("open", None if why == _STILL_OPENING else why, time.monotonic() - t0,
                       self._port_of(worker) if stopped else None, _addresses.ports_said(worker._addresses),
                       _addresses.asks(worker._addresses))

    def _reconnect(self, stale: _WorkerTransport, *, backoff_attempt: Optional[int],
                   standby: Optional[str] = None, stuck: bool = False, dials: bool = False) -> None:
        """
        Reconnect through the gateway, unless another thread already did it for this worker.

        `stale` is the transport the caller was using when it failed. If it is no longer the
        current one, a concurrent caller has already reconnected and this thread just retries on
        the fresh transport — so a burst of failures from many robots on one dead worker becomes
        one reconnect, not a storm.

        `standby`: why the worker failed, when it stopped answering or is going away - the act then goes to the
        standby copy the platform keeps it, at once and with no backoff, when there is one (_switch). A worker that
        rotated its secret (401) is the same worker: reconnected through the gateway, as before. `stuck`: its copy was
        stuck on an act (503 copy_stuck) - with no standby, its connect says so, and the platform seats it elsewhere.
        `dials`: nothing answered, and it may be there still - with no standby, it is dialed again beside that connect
        (same_worker._dial_again), at once.
        """
        reconnect = self._count_reconnect()
        if standby is not None and self._switch(stale, standby, reconnect):
            return
        if dials:
            with self._lock:
                dials = self._may_dial(stale)
        if backoff_attempt is not None and not dials:
            time.sleep(min(2.0, 0.1 * (2 ** (backoff_attempt - 1))))
        to_standby = False
        with self._lock:
            self._await_connecting()


            if self._closed or (self._ending and getattr(self._gateway, "own", False)):
                stale.unanswered = True
                raise _seat.Closed("connection was closed during reconnect")
            if self._worker is not stale:
                return

            reconnect.route = "gateway"
            self._stuck, stale.unanswered = self._stuck or stuck, True
            self._begins_from_here()
            if standby is not None:
                self._lost_why = standby
            try:
                if self._take_moved():
                    return
                dialed = self._dial_again(stale, backoff_attempt) if dials and self._may_dial(stale) else None
                if dialed is None:
                    self._connect(renew=False, insists=True)
                to_standby = dialed is False
                if not to_standby and self._worker.connect_ms is not None:
                    self._asked_s = time.monotonic() - reconnect.at
                _marked.force(self)
            except BaseException as ended:




                stale.gone = True
                self._lost_last = ended
                if isinstance(ended, Exception):
                    self._gave_none(reconnect, stale, ended)
                if isinstance(ended, NewVersion):



                    raise ended from None
                raise
        if to_standby and not self._switch(stale, standby, reconnect):
            lost = self._worker_unreached(_WorkerGone("the worker did not answer in time"), backoff_attempt, stale,
                                          True)
            with self._lock:
                stale.gone, self._lost_last = True, lost
            try:
                raise lost
            finally:
                del lost

    def _renew_ahead(self) -> None:
        """From the seat keepalive's thread, once the lease's renewal is _RENEW_AHEAD_BEATS beats away: renewed now, its
        connect sent with no lock held, so the act that reaches the deadline finds it done instead of waiting on it,
        held up as long as that connect took - a robot that has not acted for hours too, whose worker its seat holds:
        its next act, a person handing it back to its model or a robot routing back to this policy, is answered at
        once - and, while
        the platform could not hold this robot a standby, or it is told to move and not connected there yet
        (_told_ahead), once its ask is due (_plan_standby_ask), the next one planned
        whatever this one's answer: at the platform's pace while the gap is young (_STANDBY_FAST_S), else twice as far
        on as the last. An answer on the same worker is taken here - the lease moved on, and what the platform says with
        it - and one that names another is where the next act goes (_renewed); anything else (a refusal, the robot put
        in line, no answer) is left for that act's renewal, as before. Between episodes a robot told to move asks for
        the worker it goes to alone: that act's renewal is its move. Never raises.
        

"""
        with self._lock:
            now = time.monotonic()
            ahead = _RENEW_AHEAD_BEATS * (self._keepalive_every_s or 20.0)
            worker = self._worker


            to_move = self._told_ahead() and not self._standby_moves
            asks = ((self._standby is None or to_move) and self._standby_ask_at is not None
                    and now >= self._standby_ask_at - (self._keepalive_every_s or 20.0) / 2)
            if (self._closed or self._renewing or self._connecting or worker is None or self._lease_deadline is None
                    or self._moved is not None
                    or (now < self._lease_deadline - ahead and not asks) or now < self._renew_again_at
                    or (self._rotate is not None and not self._episode_open and not (asks and to_move))):
                return
            if asks:
                if self._standby_ask_from is not None and now - self._standby_ask_from < _STANDBY_FAST_S:
                    self._standby_ask_s = self._standby_retry_s or _STANDBY_ASK_S
                else:
                    self._standby_ask_s = min(self._standby_ask_s * 2, max(self._standby_ask_s, self._lease_ttl_s))
                self._standby_ask_at = now + self._standby_ask_s
            request, n = self._connect_request(move=False), self._asked_n
            self._renewing = True
        self._renewed(worker, request, n)

    def _maybe_renew(self) -> bool:
        """The lease renewed before it runs out, so a long session never blips on a 401: behind the act, which goes on
        on its worker, reached directly, whatever the platform takes to answer (same_worker._ask_behind, _heard).
        Return whether this caller waited for a renewal: a robot told to move, with no episode open, moves on it, and
        one whose renewal was refused, or whose seat went and its worker perhaps too, asks before it acts (_asks_first).

        A renewal the gateway cannot answer just now - unreachable, erring, or warming because the worker this robot
        holds did not answer the gateway's own look - leaves the robot acting on that worker, which answers its acts
        directly and checks the direct secret, not the lease: it is tried again after the answer's Retry-After,
        doubling while it keeps failing (_RENEW_AGAIN_S to _RENEW_AGAIN_MAX_S), for UNHEARD_MOST_S with no word of the
        platform's at all, and then raised. Anything else - out of credit, put in line, refused - raises as ever.
        """
        if self._standby_moves and not self._episode_open:
            self._move_ahead()
        with self._lock:
            self._await_connecting()
            now = time.monotonic()
            if self._lease_deadline is None or self._worker is None or now < self._lease_deadline:
                return False
            unheard = self._unheard_s() >= UNHEARD_MOST_S
            if self._renewing and not unheard:
                return False
            if not unheard:
                if now < self._renew_again_at:
                    return False
                if not self._asks_first():
                    self._ask_behind()
                    return False
            try:
                self._connect(renew=True, move=self._rotate is not None and not self._episode_open)
            except (Unavailable, InternalError) as exc:
                if isinstance(exc, Unavailable) and exc.queued:
                    raise
                if unheard:
                    if not self._unsaid(exc):
                        raise
                    raise self._unheard(exc) from None
                self._missed_renewal(exc)

            return True



    @staticmethod
    def _past(deadline: Optional[float]) -> bool:
        return deadline is not None and time.monotonic() >= deadline

    @staticmethod
    def _given_up(err: BaseException, waits_until: Optional[float], waits_named: Optional[str] = None, *,
                  ahead_s: float = 0.0) -> BaseException:
        """`err`, raised as an act stops trying: where what stopped it is its wait's end - its robot runs, and what it
        waits for went past `waits_until` (`ahead_s` from now) - an Unavailable naming the limit in its
        words, its own beside them; else `err` as it is."""
        if not isinstance(err, Unavailable) or waits_until is None or time.monotonic() + ahead_s < waits_until:
            return err
        from ..act.waits import RUN_WAIT_NAMED


        named = waits_named or RUN_WAIT_NAMED
        said = Unavailable(f"{err.message}; given up at {named}, so the robot is not moved on after a stop no "
                           "one confirmed", status=err.status, code=err.code, retryable=True,
                           request_id=err.request_id, hint=err.hint,
                           details={**(err.details or {}), "given_up": "run_wait"})
        said.__cause__ = err.__cause__
        return said

    def _window_full(self) -> Optional[_ReconnectWindow]:
        """Return the counts and wait for a full reconnect window, or None while another retry is allowed.
        The window is this connection's: a new
        connect() begins one of its own, and wait_until_ready(), a wait the robot's code asks for, places it as ever."""
        now = time.monotonic()
        with self._lock:

            while self._reconnects_at and now - self._reconnects_at[0].at >= RECONNECTS_WITHIN_S:
                self._reconnects_at.popleft()
            if len(self._reconnects_at) < RECONNECTS_MOST:
                return None
            return _ReconnectWindow(RECONNECTS_WITHIN_S - (now - self._reconnects_at[0].at),
                                    len(self._reconnects_at),
                                    sum(entry.route == "standby" for entry in self._reconnects_at),
                                    sum(entry.route == "gateway" for entry in self._reconnects_at))

    def _count_reconnect(self) -> _Reconnect:
        """One reconnect an act makes - a try's, or its connect after its worker was lost - counted (_window_full)."""
        with self._lock:

            entry = _Reconnect(time.monotonic())
            self._reconnects_at.append(entry)
            return entry

    def _gave_none(self, made: _Reconnect, lost: _WorkerTransport, met: Exception) -> None:
        """An act's reconnect `made` gave the robot no worker in place of `lost`, and met `met`: no worker dropped the
        robot, so the window has none of it (_window_full), and the next is made after a pause (NO_WORKER_AGAIN_S) - at
        the platform's own pace where it said that a worker starts or gave a place in line, as an act that waits for
        either asks again (waits._wait_out). WHY: in the window, ten acts on a stopped deployment spent it in a second,
        and the robot stood for a minute after that was started again, no act asking for the worker. Under _lock."""
        if made in self._reconnects_at:
            self._reconnects_at.remove(made)
        last, pause = self._no_worker, 0.0
        in_a_row = last is not None and last.lost is lost
        if isinstance(met, Unavailable) and (met.warming or met.queued):
            own = min(QUEUE_POLL_MAX_S, max(1.0, float(met.retry_after_s or 5.0)))
        elif isinstance(met.__cause__, (httpx.ConnectError, httpx.ConnectTimeout)):


            own = random.uniform(1.0, 1.2) * NO_WORKER_AGAIN_S if in_a_row else 0.0
        else:
            if in_a_row:
                pause = min(max(NO_WORKER_AGAIN_S, last.pause_s * 2.0), NO_WORKER_AGAIN_MOST_S)
            own = pause
        self._no_worker = _NoWorker(lost, met, pause, made.at + own)

    def _reconnect_limit(self, window: _ReconnectWindow, *, stopped: bool, unreached: bool) -> str:
        """Describe the dominant recovery route and when the next act can make another reconnect - with no word to act
        again (`stopped`) where that meets the same: this machine's network stops the worker's port, or the platform
        or the worker itself said why the worker stopped. `unreached`: no worker answered, so the robot's network is one
        thing to check; one that answered it - going away, or not taking it back yet - came over a network that is fine."""

        wait_s = math.ceil(window.again_s)
        standby, gateway = window.standby_switches, window.gateway_reconnects

        other = window.reconnects - standby - gateway
        extra = f", {other} other counted attempts" if other else ""
        advice = (f". Run `sequence policy status {shell_word(self._model)}` to see why its worker stopped, then"
                  if standby > gateway else
                  ". Check this robot's network path to its worker, then" if unreached else ":")
        return (f"this robot reached its worker reconnect limit of {RECONNECTS_MOST} in {RECONNECTS_WITHIN_S:.0f} s: "
                f"{standby} {'switch' if standby == 1 else 'switches'} to standby by the platform, "
                f"{gateway} reconnect {'attempt' if gateway == 1 else 'attempts'} through the gateway{extra}. "
                + (f"No reconnect is made for another {wait_s} s" if stopped else
                   f"act() will not reconnect for another {wait_s} s{advice} observe() again and act() after that wait"))

    def _spent(self, err: BaseException, window: Optional[_ReconnectWindow]) -> BaseException:
        """`err`, what the act met, raised where the window allows no more reconnects: in its
        own words - its details["words"], which a loop that says why it holds says once, kept - with the window beside
        them, and none made. WHY its own: what dropped the connection is what to fix; the count is how long the SDK
        tried. Else `err` as it is - on a server of one's own too, where nothing goes through the platform and the next
        act opens its stream to that address at once, the window full or not."""
        if window is None or not isinstance(err, Unavailable) or getattr(self._gateway, "own", False):
            return err
        from ..act.waits import _network

        reason = err.details.get("reason")
        stopped = (bool(err.details.get("port_stopped")) or reason == "worker_failed"
                   or (err.hint == _RECONNECT and reason != "draining"))
        limit = self._reconnect_limit(window, stopped=stopped, unreached=reason == "network" or _network(err))
        said = Unavailable(f"{err.message}; {limit}",
                           status=err.status, code=err.code, retryable=True,
                           request_id=err.request_id, hint=err.hint,
                           details={**(err.details or {}), "reconnects": RECONNECTS_MOST,
                                    "again_in_s": round(window.again_s, 1),
                                    "standby_switches": window.standby_switches,
                                    "line_reconnects": window.gateway_reconnects})
        said.__cause__ = err.__cause__
        return said

    def _act_timeout_s(self) -> float:
        """How long an act waits for its answer: the caller's connect(timeout_s=), else what its deployment allows one
        act and _ANSWER_MARGIN_S more (the worker answers 504 at that deadline), else DEFAULT_TIMEOUT_S."""
        if self._own_timeout_s is not None:
            return self._own_timeout_s
        if self._request_timeout_s is not None:
            return self._request_timeout_s + _ANSWER_MARGIN_S
        return DEFAULT_TIMEOUT_S

    def _still_running(self, waited_s: float, running_s: float) -> Unavailable:
        """The act got no answer in `waited_s` and its worker still runs it (`running_s` so far): what to say instead of
        sending it again, with what bounds the wait and how to lengthen it - in words with no number of seconds, a number
        the user's rule keeps off everything a user reads; the seconds stay in `details`, for a program.

        Of a server of the robot's own, details.reason "waited", held_by "policy": the reason every loop written as the
        docs have it holds its arm at and goes on."""
        allowed = self._request_timeout_s
        details = {"waited_s": round(waited_s, 1), "running_s": running_s, "request_timeout_s": allowed}
        if getattr(self._gateway, "own", False):
            return Unavailable(
                "the act got no answer in time, and its server is still running it: it was not sent again, which would "
                "run it twice",
                status=504, code="timeout",
                hint="hold the arm still and act on a new observation: that act is answered once this one has ended. "
                     "connect(timeout_s=...) bounds each act: a larger timeout_s waits longer",
                details={"reason": "waited", "held_by": "policy", **details,
                         "words": "its server was still running it as its time ran out"})
        if allowed is not None and self._own_timeout_s is not None and allowed > self._own_timeout_s:
            hint = ("its deployment allows an act longer than connect(timeout_s=...) waited: connect without timeout_s "
                    "waits as long as its deployment allows")
        elif allowed is not None:
            hint = ("its deployment's limit on an act passed, and its worker answers 504 then - the platform's limit, set "
                    "from the slowest acts its version's check measured")
        elif self._own_timeout_s is not None:
            hint = "connect(timeout_s=...) bounds each act: a larger timeout_s waits longer"
        else:
            hint = ("its deployment says no request timeout, so an act waits the SDK's default: connect(timeout_s=...) "
                    "waits longer")
        return Unavailable(
            "the act got no answer in time, and its worker is still running it: it was not sent again, which would "
            "run it twice",
            status=504, code="timeout", hint=hint,
            details={"reason": "act_still_running", **details})

    @staticmethod
    def _too_old(seen: Optional[float], *, now: Optional[float] = None) -> bool:
        """Whether an observation is already past the freshness boundary when a wait ends."""
        return seen is not None and (time.monotonic() if now is None else now) - seen > _fresh_s()

    def _stale(self, asked: str, held_s: float, seen: float, held_by: Optional[str], lost_to: Any,
               *, now: Optional[float] = None, raised: Optional[Unavailable] = None) -> Unavailable:
        """Say how long a wait left the act's observation too old and require a fresh observation for the next act -
        `raised`, where what held it has truer words (a worker this machine's network did not let it reach)."""
        said = lost_to.message if isinstance(lost_to, Unavailable) and lost_to.status == 429 else None
        now = time.monotonic() if now is None else now
        return self.refuse_after_wait(asked, held_s, now - seen, held_by=held_by, raised=raised, said=said,
                                      up=_marked.up(self, now - held_s) if held_by == "answer" else None)

    def _raise_held_up(self, asked: str, payload: dict, seen: Optional[float], began: float,
                       ordinary_trip: float) -> None:
        """Raise where the act, under way since `began`, waited longer than an ordinary trip for its observations to go
        up, and that left the picture it goes on too old: its next try counts from its own send, and would be answered
        from that picture. Not where its robot's own time had made it so, but for a wait that does by itself; nor where
        its policy has yet to read those before them: that is its own pace (_observed_act)."""
        self._raise_kept_out(asked, payload, seen, began)
        now = time.monotonic()
        if now > self._held_up_from(seen, began, ordinary_trip) and self._stream.no_room(payload["episode_id"]) is None:
            raise self.behind_what(self._stale(asked, now - began, seen, "answer", None, now=now))

    def _held_up_from(self, seen: Optional[float], began: float, ordinary_trip: float) -> float:
        """From when on _raise_held_up raises, where the act's observations are not up by then."""
        if seen is None:
            return math.inf
        return max(began + ordinary_trip, (began if self._too_old(seen, now=began) else seen) + _fresh_s())

    def _raise_kept_out(self, asked: str, payload: dict, seen: Optional[float], since: float) -> None:
        """Raise where its worker had no room for one of the act's observations until the picture it goes on was too old
        (ObserveStream.turned_away) - an answer from it would move the robot by a scene that is gone. `since`: when the
        act's last try went, or the act began."""
        stream = self._stream
        kept = stream.turned_away(payload["episode_id"], payload["seq"], since) if stream is not None else None
        if kept is not None and self._too_old(seen, now=kept[1]):
            first, till, said = kept
            raise self.refuse_after_wait(asked, till - first, till - seen, held_by="worker", said=said)

    def no_room_for(self, number: int) -> Optional[tuple[float, str]]:
        """For how long the robot's worker has had no room for observation `number` of its episode, one before it, or
        the act that goes on it, and what it said: what that act waits for. None where it let each in before the last
        moment (_SAID_WITHIN_S)."""


        on, stream = self._stream_to, self._stream
        stream = stream if on is self._worker else None
        now, out = time.monotonic(), self._act_out
        since = now - _SAID_WITHIN_S
        kept = stream.turned_away(self._worker_episode, number + 1, since) if stream is not None else None
        if kept is not None:
            return kept[1] - kept[0], kept[2]
        return (now - out[0], out[2]) if out is not None and (out[1] is None or out[1] >= since) else None

    def _seen_of(self) -> tuple:
        """(when the newest observation the act numbered last is answered from was handed over, None for none; whether
        it was kept for the act while the robot had no connection to its worker) - as _own_anew read them, with its
        number."""
        seen = self._numbered_seen
        return (seen[1], bool(seen[2])) if seen else (None, False)

    @staticmethod
    def _port_of(worker: Any) -> Optional[int]:
        """The port a worker is reached on - what a firewall or a proxy lets through or not - None for none known. Its
        host is never said: a robot is never shown where its worker is (worker_transport._post_act)."""
        parts = urlsplit(getattr(worker, "_at", "") or "")
        try:
            return parts.port or {"https": 443, "http": 80}.get(parts.scheme)
        except ValueError:
            return None

    def _port_reached(self) -> Callable[[_WorkerTransport], None]:
        """A worker's on_open: once its stream opened, its port is one this machine's network lets a connection through
        to. It holds that set alone, never this connection, which a worker kept by its own threads would keep alive."""
        reached = self._ports_reached
        return lambda worker: reached.add(DirectConnection._port_of(worker))

    def _port_stopped(self, worker: _WorkerTransport, waited_s: float = 0.0) -> bool:
        """Whether this machine's network does not let a connection through to the port of `worker`, the platform's: no
        stream of this robot's ever opened to that port, on any worker, nor to one that says every port is let out
        (worker_addresses.lets_out), and this one's last opening stopped in its TCP connect - a proxy that refused
        CONNECT to it, a firewall that dropped or refused it - or, of a worker with more than one, before its
        certificate was seen at any. An opening still under way is judged so once it was waited for `waited_s` past
        _TCP_UNANSWERED_S, or one before it failed. A worker gone before the robot ever reached it reads the same, and
        its reconnect seats the robot on another."""
        opening = worker._stream_opening

        ended = opening is None or opening.is_set() or worker._warm_failed is not None
        port, stopped = self._port_of(worker), worker._stopped_in()
        if (port is None or _addresses.lets_out(port, self._ports_reached) or getattr(self._gateway, "own", False)
                or worker.streaming):
            return False
        if stopped == "tls" and len(worker._addresses) > 1:
            return ended
        return stopped == "tcp" and (ended or waited_s >= _TCP_UNANSWERED_S)

    def act_there_s(self, made: Optional[float] = None) -> Optional[float]:
        """How long the act that waits for its answer has been with its worker, and the observation it goes on - or the
        one `made` then - (WorkerStream.act_there_s); None while no stream to one is open."""
        stream, seen = getattr(self._worker, "_stream", None), getattr(self._acting, "seen", None)
        if stream is None or not stream.alive:
            return None
        if made is None and seen:
            made = seen[1]
        return 0.0 if made is None else stream.act_there_s(made)

    def ask_there(self) -> None:
        """Its worker asked, never waiting, how far it has read: its pong says whether the act that waits is there
        (act_there_s). The stream's own pings go only while its robot sends nothing (worker_transport._keep_warm), as
        one whose camera observes on a thread of its own never does."""
        stream = getattr(self._worker, "_stream", None)
        if stream is not None and stream.alive:
            stream.ping()

    def in_vain(self, metrics: Any, asked: float) -> bool:
        """Whether the act of `metrics`, asked for at `asked`, waits for no answer its robot may move by, as far as is
        known here: any to it is refused by now (post) - as it is not at the other end of its line yet, behind the
        observations before it, or its worker said that it lacks those, which are on their way still. One that is there
        may be answered any moment, and on another connection too, where it goes again: that alone says. Nor on a line
        that stands still, as with the network out: its worker is sought then, and that is what the act says. Or it
        waits for the call of such a one to end, given up on for that, for as long as an observation may be old."""
        now, acting, vain, worker = time.monotonic(), self._acting, self._vain, self._worker
        self._note_rise(now)
        if acting is not metrics:
            return getattr(acting, "in_vain", False) and now - asked > _fresh_s()
        climb = worker.climb(metrics.rid) if worker is not None else None
        metrics.there = metrics.there or (climb is not None and climb.may_be_there())
        if vain is None or now <= vain[0] or self._stream.no_room(self._worker_episode) is not None:
            return False
        return vain[1] or (climb is not None and not metrics.there and now > vain[0] + _ACKS_S and not climb.still())

    def _note_rise(self, now: float) -> None:
        stream, rose = getattr(self._worker, "_stream", None), self._rose
        if rose and now - rose[-1][0] < _ROSE_EVERY_S:
            return
        if self._rose_on is None or self._rose_on() is not stream:
            rose.clear()
        if stream is None:
            return
        self._rose_on = weakref.ref(stream)
        rose.append((now, stream.passed_on()))
        while now - rose[0][0] > _ROSE_S:
            rose.popleft()

    def behind_what(self, error: Unavailable) -> Unavailable:
        """`error`, what an act raises whose observations, or those before them, are not up yet, and what it waits
        behind: how much is yet to go, how fast the line brings it, and what would keep up. As it is where it says
        already what its line carries (waits.told_of_line), or nothing waits."""
        stream, observed = getattr(self._worker, "_stream", None), self._stream
        if "upload_s" in error.details or stream is None or not stream.alive or observed is None:
            return error
        waits = stream.to_bring() + observed.waiting()[0]
        if not waits:
            return error
        rose = list(self._rose)
        (since, first), (till, last) = (rose[0], rose[-1]) if rose else ((0.0, 0), (0.0, 0))
        rate = max(0.0, (last - first) / (till - since)) if till - since >= 2 * _ROSE_EVERY_S else 0.0
        said, keeps_up = _marked.waits_words(self, waits, rate)
        return Unavailable(f"{error.message}. {said}", retryable=True,
                           hint=f"hold the arm still and act() again: it is answered once those are up; {keeps_up}",
                           details={**error.details, "waiting_bytes": waits, "upload_bytes_per_s": round(rate) or None,
                                    "words": "the observations made before it were not up yet as the picture it would "
                                             "be answered from grew too old to move by"})

    def port_stopped(self) -> Optional[Unavailable]:
        """What an act waiting on the robot's worker raises in place of its picture's age (chained._Chained._overdue)
        where this machine's network did not let a whole opening of that worker's stream reach its port (_port_stopped)
        and the one under way has not either: _worker_unreached, in a give-up's words. Else None."""
        worker = self._worker
        if worker is None or worker._warm_failed is None or not self._port_stopped(worker):
            return None
        return self._worker_unreached(_WorkerGone(f"the stream to the worker did not open: {worker._warm_failed}"),
                                      None, worker, True, stopped=True)

    def _worker_unreached(self, exc: Exception, tries: Optional[int], worker: _WorkerTransport,
                          reached: bool, *, stopped: bool = False) -> Unavailable:
        """What an act raises where its worker was not reached through `tries` reconnects (`exc`, the last try's
        failure; `tries` is None if the reconnect window is full): a server of your own - why, in its owner's words
        (own_server.unreached_why); the platform's worker -
        where the platform answered the reconnects (`reached`), the port it is reached on and what to let through, its
        host never said (_port_of); a worker that answered this robot before (_answered_by) told apart: a firewall does
        not explain one that stopped answering. `stopped`: this machine's network does not let it through to that port
        (_port_stopped), details["port_stopped"], which waits.unreached says as such. Unavailable either way, read as
        this machine's network (waits._network, unreached).
        

"""

        count = "" if tries is None else f" after {tries} reconnect {'attempt' if tries == 1 else 'attempts'}"
        unreached = getattr(self._gateway, "unreached", None)
        if getattr(self._gateway, "own", False) and callable(unreached):




            return Unavailable(f"the server at {self._gateway.base_url} could not be reached{count}: {exc}",
                               status=503, hint=unreached())
        port = self._port_of(worker)
        if not reached or port is None:
            return Unavailable(f"worker unreachable{count}: {exc}", status=503,
                               hint="a robot reaches its worker on one WebSocket (wss): check that this machine's "
                                    "network lets it through")
        before = getattr(worker, "_base", None) in self._answered_by
        hint = ("its worker answered this robot before: the same policy goes on once it answers again, or once the "
                "platform places the robot on another" if before else
                "a firewall or a proxy may stop this machine's connections to "
                f"{_addresses.ports_said(worker._addresses)}: ask your network admin to "
                f"{_addresses.asks(worker._addresses)}, or run the robot on a network that reaches it")
        ports = [_addresses.port_of(address) for address in worker._addresses]
        return Unavailable(f"worker unreachable{count}: {exc}", status=503, hint=hint,
                           details={"worker_port": port, "answered_before": before, "port_stopped": stopped,
                                    **({"worker_ports": ports} if len(ports) > 1 else {})})

    @staticmethod
    def _turned_away(tries: Optional[int]) -> Unavailable:
        """What an act raises where the worker the platform placed this robot on turned it away through `tries`
        reconnects (None: the reconnect window is full). The platform took its key at each, and the worker answered: a
        wait for its worker, and nothing of its key or its network to look at. WHY no AuthError: a robot's loop ends at
        one, and this robot is let back by itself, as its budget is raised or its account paid."""
        count = "" if tries is None else f" after {tries} reconnects"
        return Unavailable(f"the platform placed this robot on its worker, which is not taking it back yet{count}",
                           status=503, hint="hold the arm still: the same policy goes on once its worker takes it back",
                           details={"reason": "waited", "held_by": "worker",
                                    "words": "its worker is not taking it back yet"})

    def _refused(self, worker: _WorkerTransport) -> Optional[BaseException]:
        """What the platform said as it took the robot's place on `worker` from it, an act of its waiting there
        (same_worker._heard); None while the robot has it."""
        with self._lock:
            if not (worker is self._worker and worker.gone and worker.replaced) or self._lost_last is None:
                return None
            _say_its_start(self._lost_last, self._model)
            return self._lost_last.with_traceback(None)

    def _refused_since(self, worker: _WorkerTransport, since: float) -> Optional[BaseException]:
        """What the platform answered from `since` on, asked by an act that stayed with a `worker` that answers nothing
        (_leaves), where it has no place for the robot and a wait brings none: its account is out of credit, its deployment
        stopped. None where it said no such thing: it has the robot in line, or could not say."""
        with self._lock:
            last = self._no_worker
            if (last is None or last.lost is not worker or last.until < since
                    or isinstance(last.met, (Unavailable, InternalError))):
                return None
            _say_its_start(last.met, self._model)
            return last.met.with_traceback(None)

    def _current_worker(self) -> _WorkerTransport:
        with self._lock:
            if self._worker is None:
                raise SequencesError("no worker connection")
            return self._worker

    def _set_lease(self, ttl_s: float) -> None:
        self._lease_ttl_s = ttl_s
        self._renew_misses, self._renew_again_at = 0, 0.0
        self._renew_first = False
        if ttl_s > 0:


            lead = min(30.0, max(1.0, ttl_s * 0.2))
            self._lease_deadline = time.monotonic() + max(0.0, ttl_s - lead)
        else:
            self._lease_deadline = None

    def _assert_open(self) -> None:
        if self._closed:
            raise SequencesError("this connection is closed; open a new one with connect()")
        self._assert_current()

    def _assert_current(self) -> None:
        """Raises NewVersion once the platform said that the version this connection is on is over."""
        over = self._ended
        if over is not None:
            raise NewVersion(f"version {over['version']} of {self._model} is live, and this robot's connection to version "
                             f"{over['on_version']} is over: connect() again to use it", status=409, details=over) from None


def _say_its_start(exc: BaseException, model: str) -> None:
    """A stopped deployment's refusal - of a connect or a ready poll of it: 409 conflict, or 402 budget_exhausted where
    its own monthly budget stopped it, details.state "stopped" (the gateway's stopped error) - handed the
    command that starts it again as its hint, which str(exc) and `sequence`'s report say. The platform's words name no
    client's command, so they say "start it again" and no more, and connect(), observe() and act() said no command at
    all. For the budget's stop its setting comes first: started under it, it would be stopped again. The words are
    sequence-cloud's CLI's for its own commands, the name in them; a hint the platform gave is kept.
    

{sequence-cloud seq/cli.py _OWN_FLAGS: "(NONE, "STOPPED"): "SEQUENCE POLICY
    START <NAME>""}"""
    if not isinstance(exc, SequencesError) or exc.hint or exc.details.get("state") != "stopped":
        return
    name = shell_word(model)
    start = f"sequence policy start {name}"

    budget = f"sequence policy set {name} budget.monthly_usd=<usd> (or budget.monthly_usd= to clear it)"
    exc.hint = f"{budget}, then {start}" if exc.details.get("reason") == "budget" else start


def _as_its_poll(exc: BaseException) -> bool:
    """Whether a robot's first ready poll would have met the same as its connect: the platform not answering, or
    refusing it before it looks for a place for it - its key, its requests a minute, its credit, its name, a secret of
    its policy's that is gone, its deployment stopped, failed or building (`state`)."""
    status, details = getattr(exc, "status", None), getattr(exc, "details", None) or {}
    if isinstance(exc, Unavailable):
        return status != 503 or details.get("reason") in (None, NOT_THE_PLATFORM)
    return status in (401, 402, 403, 404, 410, 424) or "state" in details


def _refused_in(exc: BaseException) -> str:
    """The stage a connect the gateway answered with no seat stopped in: `auth` - its key refused, its account out of
    credit or over its requests a minute - `place` - its deployment missing, stopped or refusing it - else `gateway`:
    not reached, or erring."""
    status = getattr(exc, "status", None)
    if (getattr(exc, "details", None) or {}).get("reason") == NOT_THE_PLATFORM:
        return "gateway"
    if status in (401, 402, 403, 429):
        return "auth"
    if status in (404, 409, 422):
        return "place"
    return "gateway"

