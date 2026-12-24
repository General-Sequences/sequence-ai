"""
The robot's stream as its worker transport keeps it (worker_transport._WorkerTransport mixes this in):
opened as the robot connects, its upgrade's answer saying what the worker takes; every request of the robot's waiting for
it while it opens, and for the next one after it breaks; what stopped it said - a network that lets no WebSocket through,
a worker built before it took one, a worker that cannot be reached - and its observation posts queued on it with no thread
waiting (submit_observe), the worker asked which it took when nothing else says it (ask_taken). The stream itself is
worker_stream's; the transport's own state - its lock and what is on its way - is the transport's.
"""
from __future__ import annotations

import ipaddress
import json
import logging
import socket
import ssl
import threading
import time
from typing import Any, Callable, Optional
from urllib.parse import urlencode, urlsplit

import httpx

from ..errors import AuthError, CertPinError, InvalidRequest, StreamRefused
from . import msgpack_io as _msgpack
from . import observe_stream as _observe
from . import proxy as _proxy
from . import redial as _redial
from . import worker_addresses as _addresses
from . import worker_stream as _stream
from .transport import Transport






OPEN_TRIES_S = (5.0, 10.0)

_log = logging.getLogger("sequence_ai._core.direct")

_NO_WEBSOCKET = ("a robot's requests reach its worker on one WebSocket (wss, GET /stream), and the network between this "
                 "machine and its worker did not let it through")
_MAY_BE_THE_NETWORK = ("a robot's key that was not revoked may still meet this: a proxy on the way that refuses the "
                       "WebSocket (wss) a robot reaches its worker on")


def _gone_cert(exc: BaseException) -> bool:
    """Whether an opening failed on the TLS check refusing the worker's certificate."""
    seen = 0
    cause: Optional[BaseException] = exc
    while cause is not None and seen < 8:
        if isinstance(cause, ssl.SSLCertVerificationError):
            return True
        cause, seen = cause.__cause__ or cause.__context__, seen + 1
    return False


def why_not_opened(exc: BaseException) -> str:
    """What stopped the stream from opening, in words that carry no secret."""
    if _gone_cert(exc):
        return "the worker's certificate was refused"
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "the worker did not answer in time"
    if isinstance(exc, _stream.StreamClosed):
        return str(exc)
    if isinstance(exc, _proxy.ProxyFailed):

        return str(exc)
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


def _is_local(host: str) -> bool:
    """Whether `host`, an address's, is this machine's own: localhost, or a loopback address."""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def _no_worker(base: str, verify: Any) -> Optional[InvalidRequest]:
    """What a robot is told where a program that is no policy worker of Sequence's answers at `base`: asked its GET
    /ping - with no token, whose answer names a worker: 200 for a platform worker's, whoever asks, 401 from serve() - it
    says neither X-Seq-Server, which serve() says on every answer, nor X-Seq-Act-Formats, which a platform worker's
    harness - and the guard in front of it - says on every answer, nor a worker's status beside what it serves
    (PingAnswer). None where it is a worker, or where nothing said who it is: what is said of one then stands. A
    robot's own address, on this machine, is named; one further away never is, as a worker's never is.


 """
    try:

        with _proxy.client(timeout=_WHO_S, verify=verify if verify is not None else True) as asking:
            answer = asking.get(f"{base}/ping")
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        return None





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
    new worker epoch, DirectConnection connects again) - or a proxy's refusal, which reads the same; a worker in front of
    which something answered for it (5xx: None - a worker not reached, as any); a program that is no worker of
    Sequence's (_no_worker); a worker built before it took a stream (404); anything else, a network that lets no
    WebSocket through."""
    if exc.status in (401, 403):
        return AuthError(f"the worker refused this robot's stream ({exc})", status=exc.status,
                         hint=_MAY_BE_THE_NETWORK)
    if exc.status >= 500:
        return None
    other = _no_worker(base, verify)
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
                        stream, trace, asked = _redial.first_dial(
                            lambda bound, over: self._opened(headers, bound, quiet_s, on_quiet, self._new_trace(over)),
                            lambda made: made[0].close("another connection to its worker opened first"),
                            max(0.001, left), lambda: self._closed or self._given_up)
                    else:
                        stream, trace, asked = self._opened(headers, max(0.001, bound), quiet_s, on_quiet, trace)
                    self._warm_trace = trace
                except Exception as exc:
                    trace = self._warm_trace = trace.went
                    self.turned_away = self.dials and _redial.turned_away(exc)
                    took = time.monotonic() - began
                    ran_out = isinstance(exc, (TimeoutError, socket.timeout)) or getattr(exc, "ran_out", False)
                    if ran_out and bound < left and not self._closed:
                        continue
                    self._stream_error = (exc if isinstance(exc, CertPinError)
                                          else _refused(exc, self._at, self._verify)
                                          if isinstance(exc, _stream.StreamRefused)
                                          else CertPinError("worker certificate is not valid for the name it was "
                                                            "given; refusing to connect") if _gone_cert(exc) else None)
                    self._warm_failed = (str(self._stream_error) if self._stream_error is not None else
                                         f"{why_not_opened(exc)} ({tries} {'try' if tries == 1 else 'tries'} in "
                                         f"{took:.1f} s, the last {trace.stuck()})")
                    _log.debug("the connection to its worker: its stream did not open: %s", self._warm_failed)
                    return
                break
            said = stream.said.get("x-seq-act-formats")
            if _stream.FORMAT not in {part.strip().lower() for part in (said or "").split(",")}:
                stream.close()
                self._stream_error = _no_worker(self._at, self._verify) or _built_before()
                self._warm_failed = str(self._stream_error)
                _log.debug("the connection to its worker: its stream did not open: %s", self._warm_failed)
                return
            self._learn_formats(said)
            if len(self._addresses) > 1:

                asked = trace.began("connect_tcp") or asked



            opened_ms, tcp_ms = (time.monotonic() - asked) * 1000.0, trace.ms("connect_tcp")
            self.outside.ping_ms = (max(tcp_ms, opened_ms - tcp_ms - (trace.ms("start_tls") or 0.0)) if tcp_ms
                                    else opened_ms)
            with self._sends:
                closed = self._closed
                if not closed:
                    self._stream, self._warm_failed, self._stream_error = stream, None, None
            if closed:
                stream.close()
                return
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
        platform is asked for another where this machine's network stops it (`ask`). `trace`: this try's, whose `went`
        is left as the one that says how it went - None for a line's beside the first (_open_lines)."""
        def open_at(address: str, bound: float, told: Any) -> Any:
            return _stream.open_stream(address, self._verify, headers, timeout_s=bound, options=self._stream_options,
                                       quiet_s=quiet_s, on_quiet=on_quiet, trace=told, bind=bind)

        before, ask = self._opened_at.get(bind), self.ask
        if len(self._addresses) == 1 and (ask is None or before is not None):
            stream = open_at(base or self._base, timeout_s, trace)
            self._opened_at[bind] = self._base
            return stream
        order = ([before, *(a for a in self._addresses if a != before)] if before is not None else
                 _addresses.in_order(self._addresses, bind))
        known = before == self._base or _addresses.let_through(self._base, bind)
        traces = {order[0]: trace if trace is not None else self._new_trace()}

        def open_one(address: str, bound: float, over: threading.Event, further: Callable[[], None]) -> Any:
            mine = traces.setdefault(address, self._new_trace())

            def told(event: str, info: Any) -> None:
                if event == "connection.start_tls.started" and over.is_set():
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

        def stopped(address: str) -> bool:
            return traces[address].stopped_in() == "tcp"

        def named() -> list:
            return [address for address in self._addresses if address not in order]

        def more() -> Optional[list]:
            if not stopped(order[0]):
                return None
            if not named() and not ask(self):
                self.ask = None
                return named() or None
            return named()

        try:
            address, stream = _addresses.first_open(order, open_one, timeout_s, failed, uplink=bind,
                                                    again=before is not None, stopped=stopped,
                                                    more=more if len(order) == 1 and ask is not None else None)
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

        def open_line(name: str, bound: float, on_quiet: Callable[[], None]) -> "_stream.WorkerStream":
            return self._open_addresses(headers, max(0.001, bound), quiet_s,
                                        on_quiet if quiet_s is not None else None,
                                        trace if name == names[0] else None, bind=name,
                                        base=(to.get(name) or self._base).rstrip("/"))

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
            with self._sends:
                if self._stream is stream:
                    self._stream = None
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
        (DirectConnection.end_waits), and what waits for it was never sent. The try under way ends by itself, on its
        own thread, which holds up no program that ends; a stream already open is left as it is, with what is on it."""
        with self._sends:
            self._given_up = True
            opening = self._stream_opening
        if opening is not None:
            opening.set()

    def _route(self, request: Any) -> "_stream.WorkerStream":
        """The stream a request goes on (worker_stream.StreamRouted): _open_stream, within the request's own bound."""
        bounds = request.extensions.get("timeout") or {}
        return self._open_stream(bounds.get("connect") or self._timeout_s)

    @property
    def streaming(self) -> bool:
        """Whether the robot's stream to this worker is open now."""
        stream = self._stream
        return stream is not None and stream.alive

    @property
    def latest_only(self) -> bool:
        """Whether, on the robot's stream, an observation a newer one stood behind before it was posted is left out: the
        worker's policy reads each act's latest observation alone (x-seq-latest/1)."""
        return self._latest is True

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
                       done: Callable[[Optional[BaseException], Optional[float]], None]) -> bool:
        """One observation post queued on the robot's stream now, behind every request handed over before it, never
        waiting (observe_stream queues them under its lock, in the order it picks them): True, and `done(error,
        write_s)` called once it is taken - None - or refused or lost: what post_observe raises; and how long its
        writing took, where it was written. False while no stream is open: the post waits for one by post_observe."""
        stream = self._stream
        if stream is None or not stream.alive:
            return False
        headers = [["content-type", _msgpack.MEDIA_TYPE]]
        if self.switched is not None and episode == self.switched:
            headers.append([_observe.SWITCHED_HEADER, "1"])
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
            stream.submit("POST", _observe.PATH, headers, body, silent=True, on_done=finished, key=episode)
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

    def unwritten_since(self) -> Optional[float]:
        """When the oldest of what the robot's stream has to write was queued (WorkerStream.unwritten_since): None for
        nothing, or with no stream open."""
        stream = self._stream
        return stream.unwritten_since() if stream is not None and stream.alive else None

    @property
    def says_room(self) -> bool:
        """Whether its worker says whether it has room for an observation, so it is asked in place of sent one for
        nothing (ask_room)."""
        return self._says_room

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

    def end_episodes(self, episode_ids: list) -> list:
        """Each episode's end queued on the robot's stream as it is open now, behind what was handed over before it: what
        is set as each is answered, or cannot be (threading.Event) - for a program that ends (seat.end_open). None with
        no stream open: opening one, its address looked up for it, would wait on a network that may be gone."""
        stream, asked = self._stream, []
        if stream is not None and stream.alive:
            try:
                for episode in episode_ids:
                    asked.append(stream.submit("POST", "/act/episode_end", [["content-type", "application/json"]],
                                               json.dumps({"episode_id": episode}).encode()).done)
            except _stream.StreamClosed:
                pass
        return asked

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
