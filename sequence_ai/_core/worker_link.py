"""
The robot's stream as its worker transport keeps it (worker_transport._WorkerTransport mixes this in):
opened as the robot connects, its upgrade's answer saying what the worker takes; every request of the robot's waiting for
it while it opens, and for the next one after it breaks; what stopped it said - a network that lets no WebSocket through,
a worker built before it took one, a worker that cannot be reached - and its observation posts queued on it with no thread
waiting (submit_observe), the worker asked which it took when nothing else says it (ask_taken) - and one whose
connection went silent dialed beside it, the robot's requests on the one that opens from there on (_dial_beside); one
that shows no sign of an act sooner than that, the act going up both until either answers it (_act_beside). The
stream itself is worker_stream's; the transport's own state - its lock and what is on its way - is the transport's.
"""
from __future__ import annotations

import functools
import ipaddress
import json
import logging
import math
import socket
import ssl
import threading
import time
from typing import Any, Callable, Mapping, Optional
from urllib.parse import quote, urlencode, urlsplit

import httpx

from ..errors import AuthError, CertPinError, Conflict, InvalidRequest, StreamRefused
from . import compress as _compress
from . import msgpack_io as _msgpack
from . import observe_stream as _observe
from . import proxy as _proxy
from . import redial as _redial
from . import which as _which
from . import worker_addresses as _addresses
from . import worker_stream as _stream
from .climb import GONE_S, PAUSE_KEPT_S, STILL_S
from .transport import Transport






OPEN_TRIES_S = (5.0, 10.0)

_log = logging.getLogger("sequence_ai._core.direct")


ASK_S = 1.0







SILENT_S = 3.0


OUT_S, AGAIN_S, LEFT_S = 1.0, 0.5, 60.0


_RESENT_S = 0.2



_DIAL_S, _DIAL_LATER_S, _DIAL_AGAIN_S = 1.0, 5.0, 0.5
_OTHER = "its robot goes on on another connection"

_LITTLE_BYTES = 64 * 1024

_RACE_S = 0.02




_ACK_WAITS_S, _PART_MOST, _PART_S = 0.05, 64 * 1024, 1.0


QUICKER = 1.5

_NO_WEBSOCKET = ("a robot's requests reach its worker on one WebSocket (wss, GET /stream), and the network between this "
                 "machine and its worker did not let it through")


def _gone_cert(exc: BaseException) -> bool:
    """Whether an opening failed on the TLS check refusing the worker's certificate."""
    seen = 0
    cause: Optional[BaseException] = exc
    while cause is not None and seen < 8:
        if isinstance(cause, ssl.SSLCertVerificationError):
            return True
        cause, seen = cause.__cause__ or cause.__context__, seen + 1
    return False


def why_not_opened(exc: BaseException, given: bool = False) -> str:
    """What stopped the stream from opening, in words that carry no secret. `given`: at a port its worker was given as it
    started, which a proxy's refusal then tells nobody to ask for (worker_addresses.asks says what to)."""
    if _gone_cert(exc):
        return "the worker's certificate was refused"
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "the worker did not answer in time"
    if isinstance(exc, _stream.StreamClosed):
        return str(exc)
    if isinstance(exc, _proxy.ProxyFailed):

        return exc.met if given else str(exc)
    if isinstance(exc, OSError):
        return "the worker could not be reached"
    return f"opening it failed with {type(exc).__name__}"


def why_none_opened(met: Any) -> str:
    """What stopped each of a worker's addresses (NoneOpened.met), by its port - one reason of several said once."""
    said: dict = {}
    for address, why in met:
        what = ("a certificate other than its worker's was shown: a proxy or firewall on the way inspects TLS"
                if isinstance(why, CertPinError) else
                "this network's DNS did not find its name" if isinstance(why, socket.gaierror) else
                why.met if isinstance(why, _proxy.ProxyFailed) else why_not_opened(why))
        said.setdefault(what, []).append(f"port {_addresses.port_of(address)}")
    return "; ".join(f"on {' and '.join(ports)}, {what}" for what, ports in said.items())


def _built_before() -> InvalidRequest:
    """What a robot is told of a worker built before a robot's requests went on its stream alone - never its address."""
    return InvalidRequest("the worker was built before a robot's requests went on one WebSocket alone",
                          hint="`sequence deploy` the same code again")




_PING_STATUS = frozenset(("not-ready", "failed", "draining", "healthy", "error", "loading"))
_PING_BESIDE = ("policy", "load_error", "oldest_act_s")

_WHO_S = 3.0
_RUN_WITH_ONE = ("run it with `sequence serve`; an uvicorn of your own takes one with "
                 "ws=sequence_ai.network.websocket.protocol(), and a proxy has to pass Upgrade on")


def _takes(said: Mapping[str, str]) -> bool:
    """Whether the worker whose answer's headers are `said` says it takes a robot's messages as this side sends them."""
    return _stream.FORMAT in {part.strip().lower() for part in (said.get("x-seq-act-formats") or "").split(",")}


def _ran_out(why: BaseException) -> bool:
    """Whether nothing answered a dial in its time - and none said no."""
    return isinstance(why, (TimeoutError, socket.timeout)) or getattr(why, "ran_out", False)


def _reaches_s(dial: Any, least_s: float = _DIAL_S) -> float:
    """How long a connection that `dial` got to its worker's machine is given to say more: three round trips, each as long
    as TCP's took, `least_s` at least - a network left right after answers nothing on it, and another is dialed."""
    return max(least_s, 3 * (dial.ms("connect_tcp") or 0.0) / 1000.0)


def _says_of(stream: Any, rid: Optional[str], within_s: float, over: Callable[[], bool],
             behind: int = 0, ended: Callable[[], bool] = lambda: False) -> tuple[Optional[str], float]:
    """(What the worker `stream` is open to says there of the act of request id `rid`: "running", "answered", "missing" -
    or "idle", one from before it could say. None with no answer `within_s`, or once `over()`; how much longer it took
    asked once again with `behind` bytes, as fast as the line is now. 0 where it has the act.)
    That is waited for though it is `over()` by then, but not once it `ended()`: they are on their way, and a time cut
    short is that of a quick line."""
    def asks(size: int, ends: Callable[[], bool]) -> tuple[Any, float]:
        began = time.monotonic()
        asked = stream.submit("GET", "/ping" + (f"?act={quote(rid)}" if rid else ""), [], bytes(size), control=True)
        while not asked.done.wait(_RACE_S) and stream.alive and time.monotonic() - began < within_s and not ends():
            pass
        return asked, time.monotonic() - began

    asked, trip_s = asks(0, over)
    if over() or not asked.done.is_set() or asked.answer is None:
        return None, 0.0
    try:
        said = json.loads(asked.answer[2]) if asked.answer[0] == 200 else None
    except ValueError:
        said = None
    act = said.get("act") if isinstance(said, dict) else None
    act = act if isinstance(act, dict) and isinstance(act.get("running"), bool) else None
    if act is not None and (act["running"] or act.get("answered")):
        return "running" if act["running"] else "answered", 0.0
    says = "missing" if act is not None else "idle"
    if not behind:
        return says, 0.0
    asked, took_s = asks(behind, ended)
    return (None, 0.0) if asked.answer is None and took_s < within_s else (says, took_s - trip_s)


def _is_local(host: str) -> bool:
    """Whether `host`, an address's, is this machine's own: localhost, or a loopback address."""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def _no_worker(base: str, verify: Any, *, refused: Optional[int] = None) -> Optional[InvalidRequest]:
    """What a robot is told where a program that is no policy worker of Sequence's answers at `base`: asked its GET
    /ping - with no token, whose answer names a worker: 200 for a platform worker's, whoever asks, 401 from serve() - it
    says neither X-Seq-Server, which serve() says on every answer, nor X-Seq-Act-Formats, which a platform worker's
    harness - and the guard in front of it - says on every answer, nor a worker's status beside what it serves
    (PingAnswer). And where serve()'s App says it takes the stream and its upgrade was `refused` with 404, the App's to
    a request that came to it as no WebSocket: any other status is a proxy's, for now or for good. None where it is a
    worker, or where nothing said who it is: what is said of one then stands. A
    robot's own address, on this machine, is named; one further away never is, as a worker's never is.


 """
    try:

        with _proxy.client(timeout=_WHO_S, verify=verify if verify is not None else True) as asking:
            answer = asking.get(f"{base}/ping")
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        return None





    if refused == 404 and "x-seq-server" in answer.headers and _takes(answer.headers):
        return InvalidRequest("a robot's requests reach this server on one WebSocket, and what runs the server, or a "
                              "proxy in front of it, takes no WebSocket", hint=_RUN_WITH_ONE)
    if "x-seq-server" in answer.headers or "x-seq-act-formats" in answer.headers:
        return None
    try:
        said = answer.json()
    except ValueError:
        said = None
    if (isinstance(said, dict) and said.get("status") in _PING_STATUS and any(key in said for key in _PING_BESIDE)):
        return None
    at = urlsplit(base)
    there = "what answers there"
    if at.hostname and _is_local(at.hostname):
        there = f"what answers at {at.hostname}:{at.port or (443 if at.scheme == 'https' else 80)}"
    return InvalidRequest(f"{there} is not a Sequence policy worker: another program may hold the port",
                          hint="serve the policy on another port, or stop that program")


def _refused(exc: _stream.StreamRefused, base: str, verify: Any) -> Optional[Exception]:
    """What a robot is told when its stream's upgrade was answered `exc.status`: its secret turned away (AuthError: a
    new worker epoch, or a robot it was told to let go of; DirectConnection connects again) - by the worker itself, whose
    certificate the platform pinned, so nothing on the way answers for it; a worker in front of which something answered
    for it (5xx: None - a worker not reached, as any); a program that is no worker of Sequence's (_no_worker); a worker
    built before it took a stream (404); anything else, a network that lets no WebSocket through."""
    if exc.status in (401, 403):
        return AuthError(f"the worker refused this robot's stream ({exc})", status=exc.status)
    if exc.status >= 500:
        return None
    other = _no_worker(base, verify, refused=exc.status)
    if other is not None:
        return other
    if exc.status == 404:
        return _built_before()
    return StreamRefused(f"{_NO_WEBSOCKET}: the answer was \"{exc}\"", status=exc.status or None,
                         hint="let wss to the policy's workers through this network's proxy or firewall")


class StreamLink:
    """The stream's half of a worker transport (module docstring)."""

    def _ensure_stream(self) -> None:
        """Open the robot's stream to this worker in the background (worker_stream.open_stream), unless one is open or
        opening: its TCP connect, TLS handshake and upgrade, with the robot's Authorization and session, within
        OPEN_TRIES_S a try, at the first of its addresses to open (_open_addresses). What it opened to says what the
        worker takes (_learn_formats); what stopped it is kept (_stream_error, _warm_failed) for the request that waits
        for it (_route). On its way as an act is (_on_its_way): a close() meanwhile closes the stream once it ended."""
        with self._sends:
            if (self._closed or self._given_up or (self._stream is not None and self._stream.alive)
                    or (self._stream_opening is not None and not self._stream_opening.is_set())):
                return
            if self._stream is not None:
                self._answers_pings, self._stream = self._answers_pings or self._stream.answers_pings, None
            self._stream_opening = opening = threading.Event()
            self._on_way += 1

        def _open() -> None:
            began, tries = time.monotonic(), 0
            quiet_s, on_quiet = self.quiet if self.quiet is not None else (None, None)
            headers = dict(self._headers)
            while True:
                tries += 1
                left = self._timeout_s - (time.monotonic() - began)
                bound = min(left, OPEN_TRIES_S[tries - 1]) if tries <= len(OPEN_TRIES_S) else left
                trace = self._warm_trace = self._new_trace()
                try:
                    asked = time.monotonic()
                    if self.dials:
                        bound = left
                        dial, held, _ = self._dials_on(headers, [])
                        stream, trace, asked = _redial.first_dial(
                            dial, lambda made: made[0].close("another connection to its worker opened first"),
                            max(0.001, left), lambda: self._closed or self._given_up,
                            **({"every": lambda s: _DIAL_S, "hold": held, "stops": lambda why: not _ran_out(why)}
                               if self.own else {}))
                    else:
                        stream, trace, asked = self._opened(headers, max(0.001, bound), quiet_s, on_quiet, trace)
                    self._warm_trace = trace
                except Exception as exc:
                    trace = self._warm_trace = trace.went

                    self.turned_away = self.dials and not self.own and _redial.turned_away(exc)
                    took = time.monotonic() - began
                    if _ran_out(exc) and bound < left and not (self._closed or self._given_up):
                        continue
                    self._stream_error = (exc if isinstance(exc, CertPinError)
                                          else _refused(exc, self._at, self._verify)
                                          if isinstance(exc, _stream.StreamRefused)
                                          else CertPinError("worker certificate is not valid for the name it was "
                                                            "given; refusing to connect") if _gone_cert(exc) else None)
                    given = not self.own and _addresses.port_of(self._at) not in _addresses.NAMED_PORTS
                    self._warm_failed = (str(self._stream_error) if self._stream_error is not None else
                                         f"{why_not_opened(exc, given)} ({tries} {'try' if tries == 1 else 'tries'} in "
                                         f"{took:.1f} s, the last {trace.stuck()})")
                    _log.debug("the connection to its worker: its stream did not open: %s", self._warm_failed)
                    return
                break
            if not _takes(stream.said):
                stream.close()
                self._stream_error = _no_worker(self._at, self._verify) or _built_before()
                self._warm_failed = str(self._stream_error)
                _log.debug("the connection to its worker: its stream did not open: %s", self._warm_failed)
                return
            self._learn_formats(stream.said.get("x-seq-act-formats"))
            self.runs = _which.opened(stream.said)
            if len(self._addresses) > 1:

                asked = trace.began("connect_tcp") or asked



            opened_ms, tcp_ms = (time.monotonic() - asked) * 1000.0, trace.ms("connect_tcp")
            self.outside.ping_ms = (max(tcp_ms, opened_ms - tcp_ms - (trace.ms("start_tls") or 0.0)) if tcp_ms
                                    else opened_ms)
            past = self._tell_untold(stream) if not self._closed else ()
            with self._sends:
                closed = self._closed
                if not closed:
                    self._tell_since(stream, past)
                    self._stream, self._warm_failed, self._stream_error = stream, None, None
            if closed:
                stream.close()
                return
            stream.ping()
            self._trace_opened(trace)
            self._trace_streamed(began)
            if self.on_open is not None:
                self.on_open(self)

        def run() -> None:
            try:
                _open()
            finally:
                opening.set()
                self._done()

        threading.Thread(target=run, daemon=True, name="seq-stream-open").start()

    def _opened(self, headers: dict, timeout_s: float, quiet_s: Optional[float],
                on_quiet: Optional[Callable[[], None]], trace: Any) -> tuple:
        """The robot's stream opened once, over its lines or at the first of its worker's addresses to open: it, the
        trace that says how it went, and when it was begun."""
        asked = time.monotonic()
        if getattr(self, "_lines", None):
            stream = self._open_lines(headers, timeout_s, quiet_s, trace)
        else:
            stream = self._open_addresses(headers, timeout_s, quiet_s, on_quiet, trace)
        return stream, trace.went, asked

    def _open_addresses(self, headers: dict, timeout_s: float, quiet_s: Optional[float],
                        on_quiet: Optional[Callable[[], None]], trace: Any, bind: Optional[str] = None,
                        base: Optional[str] = None) -> Any:
        """The robot's stream at its worker's address (`base`: a line's own) - or, of several, at the first to open
        (worker_addresses.first_open), which its connections go by from here (_go_by). Of one it was never open at, the
        platform is asked for another where nothing answers there (`ask`). `trace`: this try's, whose `went`
        is left as the one that says how it went - None for a line opened again (_open_lines). Of one of several dials
        each connection goes on past its TCP connect as its line's turn comes (redial.Dial.turn)."""
        dial = trace.dial if trace is not None else None

        def open_at(address: str, bound: float, told: Any) -> Any:
            went_on, fd = False, None

            def goes_on(event: str, info: Any) -> None:
                nonlocal went_on, fd
                if event == "connection.connect_tcp.complete":
                    fd = info["fd"]
                if event in _stream.STOPS_AT:
                    if dial is not None and not went_on:
                        dial.turn(bind, _stream.trip_of(fd))
                    went_on = True
                    if self._closed:
                        raise _stream.StreamClosed(_OTHER)
                if told is not None:
                    told(event, info)

            try:
                return _stream.open_stream(address, self._verify, headers, timeout_s=bound,
                                           options=self._stream_options, quiet_s=quiet_s, on_quiet=on_quiet,
                                           trace=goes_on, bind=bind)
            except Exception:
                if dial is not None and went_on:
                    dial.failed(bind)
                raise

        before, ask = self._opened_at.get(bind), self.ask
        if len(self._addresses) == 1 and (ask is None or before is not None):
            stream = open_at(base or self._base, timeout_s, trace)
            self._opened_at[bind] = self._base
            return stream
        order = ([before, *(a for a in self._addresses if a != before)] if before is not None else
                 _addresses.in_order(self._addresses, bind))
        known = before == self._base or _addresses.let_through_once(self._base, bind)
        traces = {order[0]: trace if trace is not None else self._new_trace()}

        def open_one(address: str, bound: float, over: threading.Event, further: Callable[[], None]) -> Any:
            mine = traces.setdefault(address, self._new_trace(dial))

            def told(event: str, info: Any) -> None:
                if event in _stream.STOPS_AT and over.is_set():
                    raise _stream.StreamClosed("another of its worker's addresses opened first")
                mine(event, info)
                further()

            try:
                return open_at(address, bound, told)
            except _stream.StreamRefused:
                if not over.is_set():
                    self._go_by(address)
                raise

        def failed(address: str, why: Exception, by: str) -> None:

            if address == self._base and traces[address].stopped_in() is not None:
                _addresses.say_stopped(address, why, by, known)
                if not known:
                    _addresses.lets_443_alone(bind, self._base, self._verify)

        def stopped(address: str) -> bool:
            return traces[address].stopped_in() == "tcp"

        def named() -> list:
            return [address for address in self._addresses if address not in order]

        def more(silent: bool) -> tuple:
            if not all(map(stopped, order)):
                return [], None
            again_s = None if named() else ask(self, bind, silent)
            if again_s is None and not named():
                self.ask = None
            return named(), again_s

        try:
            address, stream = _addresses.first_open(order, open_one, timeout_s, failed, uplink=bind,
                                                    again=before is not None, stopped=stopped,
                                                    more=more if ask is not None else None)
        except _addresses.NoneOpened as exc:
            if trace is not None:

                trace.went = next((t for t in traces.values() if t.ms("start_tls") is not None), trace)
            pins = [why for _, why in exc.met if isinstance(why, CertPinError)]
            if len(pins) == len(exc.met):
                raise CertPinError(f"{pins[0].message}: {_addresses.domain_said(self._addresses[1])}") from None
            exc.args = (why_none_opened(exc.met),)
            raise
        self._go_by(address)
        self._opened_at[bind] = address
        if trace is not None:
            trace.went = traces[address]
        return stream

    def _open_lines(self, headers: dict, timeout_s: float, quiet_s: Optional[float], trace: Any) -> Any:
        """The robot's stream over each of its lines (lines_stream.LinesStream): a stream by each, its connection bound
        to the line's interface - to the line's own address of the server, where `lines` gives one -, a line gone silent
        for `quiet_s` closed and opened again; the first line's opening traced."""
        from . import lines_stream as _lines

        lines = self._lines
        names = list(lines)
        to = dict(lines) if isinstance(lines, dict) else {}

        traces = {name: self._new_trace(trace.dial) for name in names}
        traces[names[0]] = trace

        def open_line(name: str, bound: float, on_quiet: Callable[[], None]) -> "_stream.WorkerStream":
            stream = self._open_addresses(headers, max(0.001, bound), quiet_s,
                                          on_quiet if quiet_s is not None else None, traces.pop(name, None), bind=name,
                                          base=(to.get(name) or self._base).rstrip("/"))

            self.runs = _which.opened(stream.said)
            return stream

        return _lines.LinesStream(names, open_line, timeout_s=timeout_s)

    def _open_stream(self, timeout_s: float) -> "_stream.WorkerStream":
        """The open stream: one that ended opened again, and one opening waited for, `timeout_s` at most. Past that, or
        when it did not open: what its opening met - the worker's refusal, a network that lets no WebSocket through -
        else worker_stream.NotOpened, a worker not reached, which DirectConnection meets as it meets any."""
        stream = self._stream
        if stream is not None and stream.alive:
            return stream
        if stream is not None:
            _log.debug("the stream to its worker ended (%s): opened again", stream.why_closed)
        self._ensure_stream()
        opening = self._stream_opening
        if opening is not None and not opening.wait(timeout_s):
            raise _stream.NotOpened(f"the stream to the worker did not open in {timeout_s:.1f} s")
        stream = self._stream
        if stream is not None and stream.alive:
            return stream
        if self._stream_error is not None:
            raise self._stream_error
        raise _stream.NotOpened(f"the stream to the worker did not open: "
                                f"{self._warm_failed or 'it ended as it opened'}")

    def give_up_opening(self) -> None:
        """Let go of whoever waits for a stream that has not opened, and open none again: its robot is closing
        (DirectConnection.end_waits), or is on another worker (_ask_addresses), and what waits for it was never sent.
        The try under way ends by itself, on its own thread, which holds up no program that ends; a stream already open
        is left as it is, with what is on it."""
        with self._sends:
            self._given_up = True
            opening = self._stream_opening
        if opening is not None:
            opening.set()

    def _route(self, request: Any) -> "_stream.WorkerStream":
        """The stream a request goes on (worker_stream.StreamRouted): _open_stream, within the request's own bound
        (_opens_within, an act's). An act that waited there for one to open, or on one that ended, is looked at once more:
        its episode may have ended meanwhile, and its worker would wait for the observations that took back
        (_behind_frames)."""
        within = (request.extensions.get("timeout") or {}).get("connect") or self._timeout_s
        if (ends_by := request.extensions.get(_stream.ENDS_BY)) is not None:
            within = ends_by - time.monotonic()
            if within <= 0:
                raise _stream.NotOpened("no time left to open a stream for the episode's end")
        if _stream.AFTER in request.extensions:
            within = self._opens_within(within)
            if _stream.AGAIN in request.extensions or not self.streaming:
                self._open_stream(within)
                self._behind_frames(request.extensions[_stream.AFTER], 0.0)
            self._opened_late()
        stream = self._open_stream(within)
        if _stream.AFTER in request.extensions:
            self._leaves_waited(request.extensions[_stream.AFTER])
        return stream

    def _reads_none(self, episode: Optional[str]) -> Optional[Conflict]:
        """What refuses `episode`, its id as sent, here: its robot switched to this worker with it (`switched`), and the
        worker, heard by now, reads no episode back. None for any other.
        WHY nothing of it is sent there: that worker would begin it from nothing, and say nothing of it."""
        if self.switched is None or episode != self.switched or self._resumes is not False:
            return None
        return Conflict("this robot's worker reads no episode back", status=409,
                        details={"reason": _observe.EPISODE_LOST, "cause": _observe.READS_NONE})

    def _skipped(self) -> Optional[Exception]:
        """What skips_first() gives, where there is one."""
        return self.skips_first() if self.skips_first is not None else None

    def _leaves_waited(self, episode: Optional[str]) -> None:
        """For an act of `episode`: raises what refuses that here (_reads_none) - and skips_first()'s, once something
        passes to this worker again - an outage of minutes is one new episode."""
        if (refused := self._reads_none(episode)) is not None:
            raise refused
        lost = None if self.out else self._skipped()
        if lost is not None:
            self.leaves_behind()
            raise lost

    def leaves_behind(self, least_s: float = 0.0) -> None:
        """The robot moved off its stream to one opened beside it, where what is on its way there - till its worker said
        that it has it: a proxy takes it before - is more than a little, and more than its line brings in `least_s`.
        None of that is read any more - connect(catch_up=False), or its episode is lost -, and on a line its pictures
        half fill its next act would come behind seconds of it. Where none opens within SILENT_S, it stays."""
        old, until = self._stream, time.monotonic() + SILENT_S
        if (not isinstance(old, _stream.WorkerStream) or not old.alive
                or old.to_come() <= max(_LITTLE_BYTES, old.brings_in(least_s))):
            return
        try:
            fresh = self._dialed(lambda: self._closed or self._given_up or self._stream is not old
                                 or time.monotonic() > until)[0]
        except Exception as exc:
            _log.debug("no other connection for what comes after an outage: %s", why_not_opened(exc))
            return
        went = self._moves(old, fresh)
        (old if went else fresh).close(_OTHER, cut=True)
        if went and self.on_open is not None:
            self.on_open(self)

    def _moves(self, old: Any, fresh: Any) -> bool:
        """`fresh` the robot's stream in place of `old`, whose act goes again on it (_sent_again). Not where `old` is its
        stream no more."""
        past = self._tell_untold(fresh)
        with self._sends:
            if self._closed or self._stream is not old:
                return False
            self._tell_since(fresh, past)
            old.left = True
            self._goes_on(fresh)
            return True

    def _opens_within(self, within_s: float) -> float:
        """How long an act waits for its stream to open again: `within_s` - and no longer, on a server of the robot's own,
        than till its picture is too old to move by (open_till). The platform's worker is asked after meanwhile, and the
        robot goes to another."""
        if not self.own or self.open_till is None or self.streaming:
            return within_s
        return min(within_s, max(0.0, self.open_till - time.monotonic()))

    @property
    def opening(self) -> bool:
        """Whether the robot's stream to this worker is on its way to opening now."""
        opening = self._stream_opening
        return opening is not None and not opening.is_set()

    @property
    def streaming(self) -> bool:
        """Whether the robot's stream to this worker is open now."""
        stream = self._stream
        return stream is not None and stream.alive

    @property
    def streams_since(self) -> float:
        """Since when the robot's stream to this worker is open (monotonic), which tells one from the next: 0 with
        none."""
        stream = self._stream
        return stream.opened_at if stream is not None and stream.alive else 0.0

    @property
    def passed_by(self) -> Optional[tuple[str, int]]:
        """An episode here and the observation its act was to go on, too old for that as the robot's stream opened
        (goes_till): the next act goes on one made since. None for none."""
        till = self.goes_till
        return till[1:] if till is not None and self.streams_since > till[0] else None

    @property
    def reached(self) -> bool:
        """Whether its robot ever had a connection open to this worker: this one, or one before it."""
        return bool(self._opened_at) or self.was_reached

    @property
    def latest_only(self) -> bool:
        """Whether, on the robot's stream, an observation a newer one stood behind before it was posted is left out: the
        worker's policy reads each act's latest observation alone (x-seq-latest/1)."""
        return self._latest is True

    @property
    def takes_diffs(self) -> bool:
        """Whether the server the robot's stream is open to now turns a picture's differences back
        (compress.DIFF_FORMAT), as it said when that stream opened. False with none open: the next to open may reach a
        server started again on an older sequence-ai, which the last one's word says nothing of."""
        stream = self._stream
        return stream is not None and stream.alive and stream.takes(_compress.DIFF_FORMAT)

    @property
    def out(self) -> bool:
        """Whether nothing passes on the robot's stream to this worker now: none open, or one silent for SILENT_S, as
        look_for_silence dials beside it for. Its network is out or its worker gone: no slow line, which is never silent
        (WorkerStream.silent_s)."""
        stream = self._stream
        return stream is None or not stream.alive or (self._answers_pings and stream.silent_s() >= SILENT_S)

    @property
    def reads_each(self) -> bool:
        """Whether its policy is known to read every observation: its stream opened and did not say latest_only - or has
        not opened yet, and the worker its robot had before did (`read_each`)."""
        return self._latest is False or (self._latest is None and self.read_each)

    @property
    def goes_on(self) -> bool:
        """Whether its robot's episode may yet go on with every observation of it once this worker, which answers nothing
        now, is reached again: its policy reads each one, and neither the platform said that it is not the robot's any
        more, nor it did itself - or the one in its place reads back what it kept (resumes)."""
        return self.reads_each and (self.resumes is True
                                    or not (self.replaced or self.turned_away or self._given_up))

    def room(self, timeout_s: float = 0.0) -> bool:
        """Whether the robot's stream has room for another observation post (worker_stream.WorkerStream.room), waited
        for up to `timeout_s`. None while it opens: the observations wait where they were handed over and go as it opens,
        in turn, the act behind them - as a post that opened nothing would. True with none open or opening: the post
        opens it, or meets what stops it (post_observe).

"""
        stream = self._stream
        if stream is not None and stream.alive:
            return stream.room(timeout_s)
        opening = self._stream_opening
        if opening is None or opening.is_set():
            return True
        opening.wait(timeout_s)
        return False

    def submit_observe(self, body: bytes, episode: Optional[str] = None, *,
                       done: Callable[[Optional[BaseException], Optional[float]], None],
                       again: Optional[Callable[[], bytes]] = None, asks: bool = False) -> bool:
        """One observation post queued on the robot's stream now, behind every request handed over before it, never
        waiting (observe_stream queues them under its lock, in the order it picks them): True, and `done(error,
        write_s)` called once it is taken - None - or refused or lost: what post_observe raises; and how long its
        writing took, where it was written. At once, with nothing sent, where that is refused here (_reads_none).
        `again` makes `body` once more (WorkerStream.submit). `asks` whether its episode is lost there
        (observe_stream.ASKS_LOST_HEADER). False while no stream is open, or none this post was made for
        (compress.Diffed): it waits for one by post_observe."""
        stream = self._stream
        if stream is None or not stream.alive:
            return False
        if (refused := self._reads_none(episode)) is not None:
            done(refused, None)
            return True
        headers = [["content-type", _msgpack.MEDIA_TYPE]]
        if self.switched is not None and episode == self.switched:
            headers.append([_observe.SWITCHED_HEADER, "1"])
            if self.switched_acted:
                headers.append([_observe.ACTED_HEADER, "1"])
        if asks:
            headers.append([_observe.ASKS_LOST_HEADER, "1"])
        self._used_at = time.monotonic()

        def finished(pending: Any) -> None:
            took = (pending.sent_at - pending.began_at) if pending.sent_at and pending.began_at else None
            try:
                if pending.error is not None:
                    raise httpx.ReadError(f"the observations' post on the stream did not land: {pending.error}")
                if pending.answer is not None:
                    status, said, content = pending.answer
                    r = httpx.Response(status, headers=said, content=content,
                                       request=httpx.Request("POST", f"{self._base}{_observe.PATH}"))
                    self._learn(r)
                    Transport._unwrap(r)
                done(None, took)
            except Exception as exc:
                done(exc, took)
            finally:
                self._done()

        with self._sends:
            self._on_way += 1
        try:
            stream.submit("POST", _observe.PATH, headers, body, silent=True, on_done=finished, key=episode, again=again)
        except _stream.StreamClosed:
            self._done()
            return False
        return True

    def ask_taken(self, said: Optional[Callable[[bool], None]] = None) -> None:
        """Ask the worker, on the robot's stream, which observation posts it took: a ping behind them, whose answer
        names the last served (worker_stream THROUGH_HEADER) - for a stream that waits on them with no act coming
        (observe_stream.flush), or to learn when they came (video_line): `said(whether it answered)` called once it did,
        from the stream's thread, or once it cannot - at once with no stream open, nothing asked."""
        stream = self._stream
        if stream is not None and stream.alive:
            try:
                stream.submit("GET", "/ping", [], b"",
                              on_done=(lambda pending: said(pending.error is None)) if said is not None else None)
                return
            except _stream.StreamClosed:
                pass
        if said is not None:
            said(False)

    def open_again(self) -> None:
        """A running robot's stream that ended, or never opened, opened again, once a second (_ensure_stream). No request
        of its may do that: what waits for the line has each observation refused, and an act fails for the observation
        before it goes. Not where its worker turned it away: the request that meets that is told."""
        now = time.monotonic()
        if not self.turned_away and self._stream_error is None and now - self._sought_at >= _DIAL_S:
            self._sought_at = now
            self._ensure_stream()

    def look_for_silence(self, stream: Any) -> None:
        """The robot's `stream` asked for a sign of its worker, a ping, once it answered nothing for ASK_S - and its
        worker dialed beside it once it gave none for SILENT_S. Only where its worker answered one before, as its stream
        opened: one that answers none says nothing by it."""
        self._answers_pings = self._answers_pings or stream.answers_pings
        now = time.monotonic()
        if stream.unheard_s() >= ASK_S and now - self._sought_at >= ASK_S:
            self._sought_at = now
            stream.ping()
        if self._answers_pings and stream.silent_s() >= SILENT_S and not self.dialed_anew:
            if self._raced is stream:
                self._raced = None
            elif not self._beside:
                self._beside = True
                threading.Thread(target=self._dial_beside, args=(stream,), daemon=True, name="seq-stream-beside").start()

    def climb(self, rid: Optional[str]) -> Any:
        """The act of request id `rid` on its way up the robot's stream (climb.Climb). None where none is, or no
        stream is open."""
        stream = self._stream
        return stream.climb(rid) if stream is not None and stream.alive else None

    def beside(self, climb: Any, rid: Optional[str], late: bool = False) -> None:
        """The worker of an act whose stream shows no sign of it, `climb`, dialed beside that (_act_beside), once at a
        time: where the act goes on two already, and that stream is the newer, one of them is let go first. Not over
        several lines: an act is on each of them. For one that is only `late` (Climb.late) once, where it goes on one, and
        not where its stream was compared with another within PAUSE_KEPT_S: a line that slowed down itself brings no
        other sooner."""
        if (self._stream is not climb.stream or not isinstance(climb.stream, _stream.WorkerStream)
                or late and (self._beside or climb.timed or time.monotonic() - climb.stream.timed_at <= PAUSE_KEPT_S)):
            return
        climb.timed = climb.timed or late
        if self._raced is climb.stream:
            self._raced = None
        elif not self._beside:
            self._beside = True
            threading.Thread(target=self._act_beside, args=(climb, rid), daemon=True, name="seq-stream-beside").start()

    def _act_beside(self, climb: Any, rid: Optional[str]) -> None:
        """An act's worker dialed beside the stream it went on, and asked there whether it has it. What that stream has
        not brought goes on both from there on - the act alone, where its worker has it, or answered it - and the one
        that answers it first is the robot's, the other cut. A stream that goes on before that, or that its worker
        answers something on, is kept: on a line that is only slow the dial comes behind what it brings. Once both have
        some of it, the one with less of it left is - and so where the newer shows no sign of the act either: its robot
        left its network, and both died with it. The next goes beside the one kept (beside, look_for_silence), and so on
        for as long as the act is waited for.
        WHY both: a line that stood still for a moment, or that others fill, may bring the rest of a picture sooner than
        another connection all of it. And one that lost packets waits before it sends them again, for seconds, where
        another goes at once.
        WHY a sign of the old one does not end it where a proxy on the way has the act on both, or brings it too slowly on
        the old one: nothing is left here then that says which brings it first, and a slow one, kept for its sign, took 10 s
        where the other took 3. By what each was heard to bring, it goes on the new one where that is the quicker.
        WHY the new one is timed where a proxy on the way took all of it, or all it has room for: nothing on the old one
        says whether it brings that on, slowly, and its pictures went up twice for that, or five times. A ping among each
        would, and holds up every quick act's answer. Slow, the new one is kept till the old one had the time it takes."""
        old, fresh, went, neither = climb.stream, None, False, False

        bps, slow = 0.0, False
        began = since = time.monotonic()

        def back() -> bool:
            return (climb.moved() or 0.0) > since and not (
                climb.brought() and sooner_there() or not went and climb.late())

        def ended() -> bool:
            return (self._closed or self._given_up or self.dialed_anew or self._stream is not old or not old.alive
                    or climb.done() or not self.running())

        def over() -> bool:
            return ended() or back()

        def sooner_there() -> bool:
            return bps > 0.0 and (fresh if went else old).to_come() * climb.pace() < old.to_come() * bps

        def surely() -> bool:
            return bps > QUICKER * climb.most()

        try:
            fresh, dials = self._dialed(over)
            if self._skipped() is not None:
                went = self._moves(old, fresh)
                return
            self._beside_till = max(self._given(t, time.monotonic()) for t in dials)

            part, takes = _stream.PART_BYTES, math.inf
            while True:
                part = part if climb.taken() else 0
                says, took_s = _says_of(fresh, rid, max(map(_reaches_s, dials)), over, part, ended) if _takes(
                    fresh.said) else (None, 0.0)
                if says is None:
                    return
                self.there_at = time.monotonic()
                if not part and says in ("missing", "idle") and climb.late():
                    part = _stream.PART_BYTES
                    continue
                once, takes = takes == math.inf, min(takes, took_s)
                if says in ("running", "answered") and (climb.moved() or 0.0) > since and old.silent_s() < STILL_S:
                    return
                if not part or says not in ("missing", "idle"):
                    break

                bps, more = part / max(takes, 1e-3), min(_PART_MOST, old.to_come() // 16 // 1024 * 1024)
                if takes <= _ACK_WAITS_S:

                    if part >= more:
                        break
                    part, takes = more, math.inf
                    continue
                if once and not slow:
                    continue
                slow = True
                if part == _stream.PART_BYTES < more <= _PART_S * bps:
                    part, takes = more, math.inf
                    continue
                if not climb.late() and climb.gives(bps, SILENT_S):
                    while not over() and not climb.lost(True) and not climb.late():
                        self._warm_stop.wait(_RACE_S)
                    if not climb.late():
                        if not climb.gives(bps, 0.0):
                            part = 0
                        continue
                if climb.late() and not surely():
                    heard = old.came_at()
                    while bps > QUICKER * climb.pace() and old.came_at() == heard and not over() and not surely():
                        self._warm_stop.wait(_RACE_S)
                    if not surely():
                        return
                break
            past = self._tell_untold(fresh)
            since = time.monotonic()


            old.hands_over(fresh, functools.partial(self._goes_on, fresh),
                           climb.pending if says in ("running", "answered") else None, past,
                           ([_observe.ASKS_LOST_HEADER, "1"],) if fresh.takes(_observe.LOST_FORMAT)
                           and self.switched is None else ())
            went, self._raced, fresh.timed_at = True, fresh, since
            while (climb.episode not in past and fresh.alive and old.alive and not self._closed and not climb.done()
                   and old.climb(rid) is climb and not back() and self._raced is fresh):
                self._warm_stop.wait(_RACE_S)
            neither = self._raced is not fresh
            more = climb.to_bring() - (fresh.climb(rid) or fresh).to_bring()

            sooner = more < 0 if neither else more <= 0 and back()
            if self._closed:
                fresh.close(_OTHER, cut=True)
            elif old.alive and (climb.pending.by is None if climb.done() else sooner or not fresh.alive):
                went = False
                if self._stream is fresh:
                    fresh.hands_over(old, functools.partial(self._goes_on, old))
            else:
                _log.debug("an act's stream passed none of it on, and its worker answered on another connection: the "
                           "robot goes on there")
                old.left = True
        except Exception as exc:
            _log.debug("an act's worker dialed beside its stream: %s", why_not_opened(exc))
        finally:
            self._beside_till, self._raced = 0.0, None
            if slow and not went and climb.slow() and not surely():
                old.timed_at = time.monotonic()
            if not went and old.alive and back():
                if self._skipped() is None:
                    old.went_on()
                else:
                    self.leaves_behind()
            lost = old if went else fresh
            if lost is not None:
                lost.close(_OTHER, cut=True)
            if went and self.on_open is not None:
                self.on_open(self)
            if not went and not neither and not over():
                self._warm_stop.wait(max(0.0, began + _DIAL_S - time.monotonic()))
            self._beside = False

    def _goes_on(self, stream: Any) -> None:
        """`stream` the robot's from here on."""
        self._stream = stream
        self._learn_formats(stream.said.get("x-seq-act-formats"))
        self.runs = _which.opened(stream.said)

    def ask_if_there(self) -> None:
        """This worker, its robot's standby, asked on the stream open to it whether it is there, as the robot's own answers
        nothing (act_wait): at_hand() says what came of it. With none open nothing is, and it is gone to as ever."""
        stream, said, self._asked_there = self._stream, [], None
        if stream is None or not stream.alive:
            return
        began, soon_s = time.monotonic(), stream.trip_s() + _RESENT_S

        def answered(asked: Any) -> None:
            if asked.answer is not None:
                said.append(time.monotonic())
                if said[0] - began >= soon_s:
                    self._back_at = said[0]
        self._asked_there = stream, began, said
        try:
            stream.submit("GET", "/ping", [], b"", on_done=answered)
        except _stream.StreamClosed:
            self._asked_there = None

    def at_hand(self, stood_s: float = math.inf) -> bool:
        """Whether this worker, its robot's standby, may be gone to now, nothing saying for `stood_s` that the robot's own
        is there: not where it was asked whether it is (ask_if_there) and has not said so - both are behind the robot's one
        line, which is out then -, nor within GONE_S of an answer that came late, held up by that line: it is back since,
        and what each connection has goes on one after another. And not where the robot's own said something since it was
        asked, for SILENT_S."""
        stream, asked, said = self._asked_there or (None, 0.0, ())
        if stream is None or not stream.alive:
            return True
        now = time.monotonic()
        return bool(said) and now - self._back_at >= GONE_S and stood_s >= min(now - asked, SILENT_S)

    def given_beside(self) -> float:
        """Till when a worker that a dial beside the robot's stream reached, its machine or a proxy, has to say more
        there. 0 with none."""
        return max([self._beside_till, *(self._given(t, t.began("connect_tcp") + t.ms("connect_tcp") / 1000.0)
                                         for t in list(self._going) if t.ms("connect_tcp") is not None)])

    def _given(self, dial: Any, since: float) -> float:
        """Three round trips from `since`, each as long as `dial`'s TCP connection took - for TLS, the upgrade, and the
        act asked after there -, and a question's time: a slow line holds each. GONE_S at most."""
        return since + min(GONE_S, 3 * (dial.ms("connect_tcp") or 0.0) / 1000.0 + self.network_probe_budget())

    def _dialed(self, over: Callable[[], bool]) -> tuple[Any, list]:
        """The robot's stream opened once more while the last one is open yet, by dials one after another until `over()`
        (redial.first_dial): it, and each dial's trace."""
        dial, held, dials = self._dials_on(dict(self._headers), self._going)
        return _redial.first_dial(dial, lambda late: late[0].close(_OTHER), math.inf, over, every=self._next_dial,
                                  hold=held)[0], dials

    def _next_dial(self, s: float) -> float:
        """How long after a dial beside the robot's stream, made `s` seconds in, the next one goes. As one given up on
        is dialed (redial) where an act stays with a worker of the platform's that answers it nothing (act_wait)."""
        if self.act_stays and not self.own:
            return _redial.EVERY_S if s < _redial.OFTEN_S + GONE_S else _redial.LATER_S
        return _DIAL_AGAIN_S if s < _DIAL_AGAIN_S else _DIAL_S if s < 60.0 else _DIAL_LATER_S

    def _dials_on(self, headers: dict, going: list) -> tuple[Callable, Callable[[], bool], list]:
        """For redial.first_dial: one dial of the robot's stream; whether those that got to its worker's machine may say
        more yet; and each dial's trace, those not over in `going` too.
        They may for _reaches_s - and for SILENT_S where that machine, or a proxy on the way, has all that was sent it:
        a worker held up whole answers all of them at once, and one of the platform's keeps a robot 8 connections. One
        each SILENT_S, given up at redial.DIAL_S, never come to so many."""
        dials, waits = [], []
        quiet_s, on_quiet = self.quiet if self.quiet is not None else (None, None)

        def dial(bound: float, mine: _redial.Dial) -> tuple:
            trace = self._new_trace(mine)
            for each in (dials, waits, going):
                each.append(trace)
            try:
                return self._opened(headers, bound, quiet_s, on_quiet, trace)
            finally:
                waits.remove(trace)
                going.remove(trace)

        def held() -> bool:
            now, least_s = time.monotonic(), 0.0 if self.act_stays and not self.own else _DIAL_S
            return any(t.ms("connect_tcp") is not None and now - t.began("connect_tcp") - t.ms("connect_tcp") / 1000.0 <
                       max(_reaches_s(t, least_s), SILENT_S if t.taken() else 0.0) for t in list(waits))

        return dial, held, dials

    def _dial_beside(self, silent: Any) -> None:
        """The worker of a robot whose stream is `silent` dialed beside it, and the robot's requests on the connection
        that opens, and answers a ping, from there on: `silent` is ended, and what was on its way there goes again - its
        observations as any that did not land, an act under its request id (_WorkerTransport._send_act). `silent` heard
        of before that is kept, and the other let go.
        WHY beside it: a worker held up whole by one long computation answers no dial either, then both, and its
        connection was never gone. And a robot's seat on its own server goes with the last of its streams
        (engine.serve)."""
        def over() -> bool:
            return (self._closed or self._given_up or self.dialed_anew or self._stream is not silent or not silent.alive
                    or silent.silent_s() < SILENT_S or not self.running())

        began, fresh, went = time.monotonic(), None, False
        try:
            fresh, dials = self._dialed(over)
            until, out = time.monotonic() + AGAIN_S, any(t.took_s("connect_tcp") >= OUT_S for t in dials)
            if not out:
                left = self._left_unseen[0] if began - self._left_unseen[1] < LEFT_S else 0
                until = max(until, began + 2 ** left * AGAIN_S)
            fresh.ping()
            while (not over() and fresh.alive and fresh.silent_s() < SILENT_S
                   and not (fresh.answers_pings and time.monotonic() >= until)):
                self._warm_stop.wait(0.05)
                if fresh.unheard_s() >= ASK_S and not fresh.silent_s():
                    fresh.ping()
            if not over() and fresh.alive and fresh.silent_s() < SILENT_S and _takes(fresh.said):
                past = self._tell_untold(fresh)
                switching = None
                with self._sends:
                    if not self._closed and self._stream is silent:
                        switching = self._stream_opening = threading.Event()
                        silent.left = True
                if switching is not None:
                    try:

                        silent.close(_OTHER, cut=True)
                        with self._sends:
                            went = not self._closed and not self._given_up and self._stream is silent
                            if went:
                                self._tell_since(fresh, past)
                                self._stream = fresh
                    finally:
                        switching.set()
            if went:
                if not out:
                    self._left_unseen = left + 1, time.monotonic()
                self._learn_formats(fresh.said.get("x-seq-act-formats"))
                self.runs = _which.opened(fresh.said)
                _log.debug("nothing came of its worker for %.1f s, and it answered on another connection: the robot "
                           "goes on there", silent.silent_s())
                if self.on_open is not None:
                    self.on_open(self)
        except Exception as exc:
            _log.debug("a silent connection's worker dialed beside it: %s", why_not_opened(exc))
        finally:
            if fresh is not None and not went:
                fresh.close(_OTHER)
            if not went and not over():
                self._warm_stop.wait(_DIAL_S)
            self._beside = False

    def ask_unsaid(self, stream: Any) -> None:
        """Its worker asked which observations it took (ask_taken) once one has been on its way for ASK_S: a post that
        went well is answered nothing, and a robot that asks for no action hears of it by nothing else. Never told, it
        would count each as still on its way - more than its line carries, or than its worker has room for. One question
        at a time: on a slow line the next waits for its answer."""
        if self._asking or stream.unsaid_s() < ASK_S:
            return
        self._asking = True

        def said(_: bool) -> None:
            self._asking = False
        self.ask_taken(said)

    def unwritten_since(self) -> Optional[float]:
        """When the oldest of what the robot's stream has to write was queued (WorkerStream.unwritten_since): None for
        nothing, or with no stream open."""
        stream = self._stream
        return stream.unwritten_since() if stream is not None and stream.alive else None

    def unwritten(self) -> tuple[int, int, float]:
        """What the robot's stream has left to write, and what its socket took of it (WorkerStream.unwritten): nothing
        with none open."""
        stream = self._stream
        return stream.unwritten() if stream is not None and stream.alive else (0, 0, 0.0)

    @property
    def says_room(self) -> bool:
        """Whether its worker says whether it has room for an observation, so it is asked in place of sent one for
        nothing (ask_room)."""
        return self._says_room

    @property
    def takes_texts(self) -> bool:
        """Whether its worker takes a text as a block however short it is (observe_stream.TEXT_FORMAT). False until it
        said so."""
        return self._takes_texts

    @property
    def says_lost(self) -> bool:
        """Whether its worker refuses a post that asks where its episode is lost there (observe_stream.LOST_FORMAT)."""
        return self._says_lost

    def ask_room(self, episode: str, seq: int, size: int, said: Callable[[Optional[bool]], None]) -> bool:
        """Ask the worker, on the robot's stream, whether it has room for observation `seq` of `episode`, `size` bytes
        as it counts it, behind what was handed over before: True, and `said(its answer)` called once it comes, from the
        stream's thread - None where it gave none. False, nothing asked, of a worker that does not say
        (observe_stream.ROOM_FORMAT), or with no stream open."""
        stream = self._stream
        if not self._says_room or stream is None or not stream.alive:
            return False

        def answered(pending: Any) -> None:
            room = None
            if pending.answer is not None and pending.answer[0] == 200:
                try:
                    room = json.loads(pending.answer[2]).get("room")
                except (ValueError, AttributeError):
                    pass
            said(room if isinstance(room, bool) else None)

        path = f"{_observe.ROOM_PATH}?{urlencode({'episode_id': episode, 'seq': seq, 'bytes': size})}"
        try:
            stream.submit("GET", path, [], b"", on_done=answered)
        except _stream.StreamClosed:
            return False
        return True

    def _tell_since(self, stream: Any, past: tuple) -> None:
        """Queue ends handed over while this stream waited for its earlier ends, before making it visible. Under _sends."""
        try:
            for episode in tuple(self.untold):
                if episode not in past:
                    self._end_on(stream, episode)
        except _stream.StreamClosed:
            pass

    def end_episodes(self, episode_ids: list, *, on_way: bool = False) -> list:
        """Each episode's end queued on the robot's stream as it is open now, behind what was handed over before it: what
        is set as each is answered, or cannot be (threading.Event) - for a program that ends (seat.end_open), and for a
        robot that goes on at another worker, `on_way`: its close() of this one waits them out. None with no stream
        open: opening one, its address looked up for it, would wait on a network that may be gone."""
        stream, asked = self._stream, []
        for episode in episode_ids if stream is not None and stream.alive else ():
            if on_way:
                with self._sends:
                    self._on_way += 1
            try:
                asked.append(self._end_on(stream, episode, self._done if on_way else None).done)
            except _stream.StreamClosed:
                if on_way:
                    self._done()
                break
        return asked

    def _end_on(self, stream: Any, episode: str, done: Optional[Callable[[], None]] = None) -> Any:
        """`episode`'s end queued on `stream`: `untold` no more once its worker answered it. `done()` once it is over."""
        untold = self.untold

        def over(end: Any) -> None:
            if end.answer is not None:
                untold.pop(episode, None)
            if done is not None:
                done()
        return stream.submit("POST", "/act/episode_end", [["content-type", "application/json"]],
                             json.dumps({"episode_id": episode}).encode(), on_done=over, key=episode)

    def post_heartbeat(self, body: dict) -> None:
        """The robot's SDK heard from (heartbeat.py): one message on the robot's stream, ahead of everything waiting - no
        request, so nothing it answers and no place among the numbered requests it could take from a frame still
        waiting (X-Seq-Stream-Through). Nothing while no stream is open: a heartbeat not sent is one not heard, which is
        what its worker says of a robot it cannot hear. It is counted in nothing of the acts'."""
        stream = self._stream
        if stream is not None and stream.alive:
            try:
                stream.send_message({"t": "heartbeat", **body})
            except _stream.StreamClosed:
                pass
