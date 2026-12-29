"""
A policy server of the robot's owner (serve(), sequence serve) as the platform's client reaches it: connect("http://...")
gives the same Policy that connect("name") gives, whose DirectConnection asks this object - not the platform's gateway -
where its worker is. The answer is always the server at the address: its token as the worker's secret, its certificate's
fingerprint where it serves HTTPS, a lease that does not run out, nothing of seats, standbys or moves. Everything
after it - the robot's stream, its observations as it makes them, sequence_ai.Video sent as video, its acts after them,
sending again what the server names missing - is the platform's data plane as it is.

In one sentence: Policy → DirectConnection → OwnGateway.post("/v1/act/connect") answers {worker_url: the address,
direct_secret: the token, cert_fingerprint: the pin, lease} with no request of the platform → _WorkerTransport opens its
stream to the address (plain TCP for http://; for https://, TLS that accepts the certificate connect(fingerprint=) pins
and no other, pinned_tls.py) → every act, post and episode's end goes there; a ready poll (wait_until_ready) asks the
server's GET /ping, naming the robot, which says 503 while it warms up, or while it has no seat for that robot
(serve(hz=...)).
A rented GPU's server at an https:// address may be reached with nothing in between, where DNS says its port is outside
(srv): each ping and each stream is dialled there while the server answers there (ask, way), at its name else - its name
all the same in every header, certificate check, message and episode.

WHY the platform's own client, not a second one: a robot's code, what it can do and the numbers it measures are the same
whether its GPU is its own or the platform's - only what connect() is given changes.

"""
from __future__ import annotations

import contextlib
import queue
import re
import socket
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterator, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

import httpx

from ..errors import (AuthError, InvalidRequest, NotFound, PermissionDenied, SequencesError, StreamRefused,
                      Unavailable)
from . import proxy as _proxy
from . import srv
from .pinned_tls import build_pinned_ssl_context
from .server_token import asked_for
from .transport import error_text


_LEASE_S = 10 * 365 * 24 * 3600.0


_DECLARED = ("hz", "action_chunk_valid_len", "action_chunk_replan_at", "max_wait_for_batch")



_NOT_A_HOST = re.compile(r"[^A-Za-z0-9._:%-]")



PUT_IN = ("put the address of the machine running sequence serve in its place - 127.0.0.1 on that machine itself, its "
          "address on your network from another (sequence serve prints both as it starts)")

STUCK = ("it took this machine's connection and did not answer, so it may be stuck: see what sequence serve prints "
         "there, and start it again if it is")




_SAY_AFTER_S, _SAY_EVERY_S = 3.0, 15.0




TLS_ALONE = True




_FIRST_LOOK_S = 1.5
_LOOK_S = 1.0

_SEEN_S = 5.0


_found: Dict[Tuple[str, int], Tuple[Optional[Tuple[str, int]], float, bool]] = {}
_NOT_YET = (None, float("-inf"), False)


def placeholder(host: Optional[str]) -> bool:
    """Whether a URL's host is a placeholder - something no address or name can be (_NOT_A_HOST), such as
    "<this machine>" - rather than an address that may just not answer."""
    return bool(host) and _NOT_A_HOST.search(host) is not None


def address_wrong(url: str) -> Optional[str]:
    """What is wrong in `url` that no machine can be reached at it as it is written - its brackets, its port, a part of
    its host a name cannot have - in words that follow "<url> is no address: "; None for one that may just not answer.
    Asked before a connection is tried, which would raise Python's own UnicodeError or ValueError for these."""
    if any(c.isascii() and not c.isprintable() for c in url):
        return "it holds a character no address has, such as a line break"
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
    except ValueError:
        return ("its host opens a [ and never closes it" if ("[" in url) != ("]" in url)
                else "what its [ ] hold is no IPv6 address")
    try:
        port = parts.port
    except ValueError:
        port = 0
    if port == 0:
        return "what follows its last colon is no port - a port is a whole number from 1 to 65535"
    if not host:
        return "it names no machine"
    if ":" not in host:
        labels = host.removesuffix(".").split(".")
        if not labels[0]:
            return f"its host, {host}, has nothing before its first dot"
        if not all(labels):
            return f"its host, {host}, has nothing between two of its dots"
        if max(map(len, labels)) > 63:
            return "its host has a part longer than 63 characters, which no name can have"
    try:
        httpx.URL(url)
    except httpx.InvalidURL as e:
        return f"it cannot be read as one ({e})"
    return None


def without_user(url: str) -> str:
    """`url` without the user name and password before its last @, which may hold what no host can: a password's [ is no
    host's. For an address httpx alone reads."""
    return re.sub(r"^(https?://)[^/?#]*@", r"\1", url, flags=re.IGNORECASE)


def here(url: str) -> bool:
    """Whether `url` is an address of this machine's own (127.0.0.1, localhost, ::1): no network is on the way to it."""
    host = (urlsplit(url).hostname or "").lower()
    return host in ("localhost", "::1") or host.startswith("127.")


def finds(url: str) -> bool:
    """Whether this machine finds an address for `url`'s host, looked up as a connection would: no address for it - a
    name mistyped, or one only another network knows - is no server to reach, whatever listens."""
    parts = urlsplit(url)
    try:
        port = parts.port or (443 if parts.scheme.lower() == "https" else 80)
        socket.getaddrinfo(parts.hostname or "", port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError, ValueError):
        return False
    return True


def unreached_why(url: str) -> str:
    """Why a server of your own at `url` had no answer, in words its owner acts on: a host that is a placeholder, or a
    name this machine finds no address for (mistyped, or one only another network knows), is to be put in as the
    address of the machine running sequence serve (PUT_IN); a host that is an address, or resolves to one, is one where
    nothing listens, or that this machine's network does not reach. Never the platform's WebSocket (wss) to let through:
    a server of your own is reached at the address given, over its scheme.
 """
    host = urlsplit(url).hostname or ""
    if placeholder(host):
        return f"{host} is a placeholder, not an address: {PUT_IN}"
    if not finds(url):
        return f"this machine finds no address for {host}: {PUT_IN}"
    if here(url):
        return (f"nothing answers at {url}: check that sequence serve runs on this machine, at the address and port it "
                "printed as it started")
    return (f"nothing answers at {url}, or this machine's network does not reach it: check that sequence serve runs "
            "there and listens on an address this machine reaches - by default it listens on every address of its "
            "machine; with --host 127.0.0.1, on that machine alone")


def ask(url: str, headers: dict, *, verify: Any, timeout_s: float, initial: bool = False) -> httpx.Response:
    """The server at `url` asked its GET /ping, within `timeout_s`: a rented GPU's where its port is outside (_look),
    and where that is no way to it, as any server's, at its address - through the proxy that address has, as the robot's
    stream to it goes (proxy.client). Raises what its address met."""
    gpu, until = _gpu(url), time.monotonic() + timeout_s
    if gpu is not None:
        _, answer = _look(url, gpu, headers, verify, timeout_s, initial=initial)
        if answer is not None:
            return answer
        timeout_s = max(0.05, until - time.monotonic())
    try:
        with _proxy.client(timeout=timeout_s, verify=verify) as asking:
            return asking.get(f"{url}/ping", headers=headers)
    except httpx.HTTPError:
        if gpu is not None:
            _found.pop(gpu, None)
        raise


def look(url: str, headers: dict, verify: Any, timeout_s: float) -> Optional[Tuple[str, int]]:
    """The (address, port) the next stream to `url` is to be dialled at in place of `url`'s own: a rented GPU's port
    outside, where its server answers there; None for any other server. Seen now - within a share of `timeout_s`, the
    wait it is part of (_LOOK_S) - unless a ping just saw it, and never what a stream opened by: the next one opens
    after a break, and that port may have changed."""
    gpu = _gpu(url)
    if gpu is None:
        return None
    at, seen, opened = _found.get(gpu, _NOT_YET)
    if opened or time.monotonic() - seen > _SEEN_S:
        _found.pop(gpu, None)
        at, _ = _look(url, gpu, headers, verify, timeout_s)
    return at


def way(url: str, headers: dict, verify: Any, timeout_s: float) -> Optional[Tuple[str, int]]:
    """look(), for a stream to `url` that opens by it now."""
    at, gpu = look(url, headers, verify, timeout_s), _gpu(url)
    if gpu is not None:
        _found[gpu] = (at, time.monotonic(), True)
    return at


def _gpu(url: str) -> Optional[Tuple[str, int]]:
    """`url`'s host and port where that is a GPU rented on the platform, by its name (srv.ours), and its port outside may
    be gone by (TLS_ALONE); None for any other."""
    parts = urlsplit(url)
    if not srv.ours(parts.hostname) or TLS_ALONE and parts.scheme.lower() != "https":
        return None
    return parts.hostname or "", parts.port or (443 if parts.scheme.lower() == "https" else 80)


def _look(url: str, gpu: Tuple[str, int], headers: dict, verify: Any,
          timeout_s: float, *, initial: bool = False) -> Tuple[Optional[Tuple[str, int]], Optional[httpx.Response]]:
    """Where a rented GPU's port is outside, and its server's answer there to GET /ping: where it just answered, else
    where DNS says now. (None, None) where there is no such place, or the server there is not it. Which it was is kept
    (_found)."""
    within_s = min(_FIRST_LOOK_S, timeout_s / 2) if initial else min(_LOOK_S, timeout_s / 3)
    until = time.monotonic() + within_s
    at, seen, opened = _found.get(gpu, _NOT_YET)
    if time.monotonic() - seen > _SEEN_S:
        at, opened = None if _proxied(url) else srv.direct(*gpu, until - time.monotonic()), False
    elif at is None:
        return None, None
    at, answer = _there(url, at, headers, verify, until - time.monotonic()) if at is not None else (None, None)
    _found[gpu] = (at, time.monotonic(), opened)
    return at, answer


def _there(url: str, at: Tuple[str, int], headers: dict, verify: Any,
           within_s: float) -> Tuple[Optional[Tuple[str, int]], Optional[httpx.Response]]:
    """The server at `url` asked its GET /ping at `at`, within `within_s` in all: the address and port that answered, so
    the stream after it looks none up, and the answer - serve()'s own word (ready, warming up, no seat yet), where the
    certificate is its server's: that number may be another machine's by now (TLS_ALONE). (None, None) else.
    WHY on a thread: this system's lookup of an address keeps to no bound of its caller's."""
    came: queue.SimpleQueue = queue.SimpleQueue()
    within_s = max(0.05, within_s)

    def run() -> None:
        answered: tuple = (None, None)
        try:
            address = socket.getaddrinfo(*at, type=socket.SOCK_STREAM)[0][4][:2]
            with _proxy.client(timeout=within_s, verify=verify) as asking:
                said = asking.get(f"{url}/ping", headers=headers, extensions={_proxy.DIAL: address})
            if said.status_code in (200, 503) and "x-seq-server" in said.headers:
                answered = address, said
        except Exception:
            pass
        came.put(answered)

    threading.Thread(target=run, daemon=True, name="seq-own-look").start()
    try:
        return came.get(timeout=within_s)
    except queue.Empty:
        return None, None


def _proxied(url: str) -> bool:
    """Whether a proxy applies to `url`: its connections go through it to its name, or are refused in its words."""
    try:
        return _proxy.proxy_for(url) is not None
    except _proxy.ProxyFailed:
        return True


class OwnGateway:
    """The control plane a DirectConnection asks, for a server at `url` (module docstring). `token`: serve()'s token,
    sent as the worker's secret (None: the server asks for none); `fingerprint`: the SHA-256 of the certificate an
    https:// server serves (serve(tls=...)), which the connection pins. `pinged`: the server's GET /ping as connect()
    asked it, to know what it serves - its word on how its robots play kept, and not asked again where it gave it."""



    own = True

    def __init__(self, url: str, *, token: Optional[str] = None, fingerprint: Optional[str] = None,
                 timeout_s: float = 10.0, pinged: Any = None) -> None:
        self.base_url = url.rstrip("/")
        self._token, self._fingerprint, self._timeout_s = token, fingerprint, timeout_s
        self.answered = True
        self.poll_s = 0.5
        self._heard = False
        self._plays: dict = {}
        self._runs: Any = None
        self._asked = False
        self._unreached: Optional[str] = None
        self._proxied: Optional[str] = None
        self._status: Optional[str] = None
        self._said_at = float("-inf")



        self.video: Optional[bool] = None
        if pinged is not None:
            self._heard = True
            self._take_play(pinged)
            self._asked = pinged.status_code == 200

    def post(self, path: str, body: Any = None, *, timeout_s: Optional[float] = None, **_: Any) -> dict:
        """The control plane's answers: a connect - the server at the address, and how its robots play an answer where
        it says that (_declared); a seat's keepalive, a release - nothing to keep or give back."""
        if path.startswith("/v1/act/connect"):
            said = {"worker_url": self.base_url, "direct_secret": self._token or "",
                    "cert_fingerprint": self._fingerprint, "lease": {"epoch": 1, "ttl_s": _LEASE_S}, "params": {},
                    "keepalive": None,
                    **self._declared(), "runs": self._runs}

            look(self.base_url, *self._asking(), timeout_s or self._timeout_s)
            return said
        if path.startswith(("/v1/act/keepalive", "/v1/act/release")):
            return {}
        raise NotFound(f"{path} is the platform's: a server of your own at {self.base_url} has no such thing")

    def get(self, path: str, **_: Any) -> dict:
        """A ready poll (/v1/act/ready): the server's GET /ping - 200 ready, 503 while it warms up. Nothing listening
        there is not ready either: not yet (`unreached`), or no longer, where it has answered before (`stopped`) - a
        server restarting, or loading its model before it listens again - which wait_until_ready() waits out to its
        bound, and says once that bound has passed with the server still away. Its 401 or 403 is raised (AuthError,
        PermissionDenied): asking again changes nothing, and the token is the robot's to give.


        The ping names the robot the poll is for (its `session`, X-Seq-Session), so a server that seats its robots
        (serve(hz=...)) says 503 not_seated, with why, while there is no seat for it: not ready either (`no_seat`),
        waited out as the rest.

"""
        if not path.startswith("/v1/act/ready"):
            raise NotFound(f"{path} is the platform's: a server of your own at {self.base_url} has no such thing")
        headers, verify = self._asking()
        session = (parse_qs(urlsplit(path).query).get("session") or [""])[0]
        if session:
            headers["X-Seq-Session"] = session
        try:
            r = ask(self.base_url, headers, verify=verify, timeout_s=self._timeout_s)
        except httpx.HTTPError as exc:



            stopped = self._heard and _refused(exc)
            self._status = "stopped" if stopped else "unreached"


            self._proxied = str(exc) if hasattr(exc, "through") else None



            return {"ready": False, "status": self._status, "eta_s": None, "address": self.base_url,
                    "failed": _failed(exc), **({} if stopped else {"why": self._proxied or (
                        STUCK if isinstance(exc, httpx.ReadTimeout) else self.unreached())})}
        self._heard = True
        self._take_play(r)
        serve_said = "x-seq-server" in r.headers
        if r.status_code == 200 and serve_said:
            self._status = "ready"
            return {"ready": True, "status": "ready", "eta_s": 0}
        if r.status_code in (401, 403):
            refused = AuthError if r.status_code == 401 else PermissionDenied
            raise refused(f"the server at {self.base_url} refused this robot's ping ({r.status_code})",
                          status=r.status_code, retryable=False,
                          hint=f"{asked_for(self._token)}: connect(url, token=...)")
        if not serve_said:
            raise InvalidRequest(f"the server at {self.base_url} is not one serve() runs: its /ping answered "
                                 f"{r.status_code} without saying what it is (X-Seq-Server) - connect() takes the address "
                                 "of a server serve() or sequence serve runs")
        if r.status_code >= 500 and r.status_code != 503:

            raise Unavailable(f"the server at {self.base_url} will not serve: {r.text.strip()[:500]}",
                              status=r.status_code, retryable=False, details={"reason": "worker_failed"})
        why = _not_seated(r)
        if why is not None:
            self._status = "no_seat"
            return {"ready": False, "status": "no_seat", "eta_s": None, "why": why, "address": self.base_url}
        self._status = "loading"
        return {"ready": False, "status": "loading", "eta_s": None}

    @property
    def heard(self) -> bool:
        """Whether a ping of this server has been answered: there is one there, or there was."""
        return self._heard

    @contextlib.contextmanager
    def waited_for(self, answered: Callable[[], bool] = lambda: False) -> Iterator[None]:
        """A robot's wait for this server, said on stderr while it lasts: a line once _SAY_AFTER_S have passed - where it
        waits, what is there, and that Ctrl-C ends it (_waiting) - and one each _SAY_EVERY_S after, whichever wait they
        fall in. Nothing more once `answered` says something has answered there.
        Before, a robot started ahead of its server - or pointed at an address nothing listens at - waited up to 1800 s
        in silence, its owner left to guess at what:
; after, it says so.
        WHY on a thread of its own: one ask of a host that drops what it is sent takes as long as its timeout (10 s a
        ping, 30 s an act's connection), and the line is due well within it.
        
"""
        over = threading.Event()
        self._status = None

        def say() -> None:

            due = max(time.monotonic() + _SAY_AFTER_S, self._said_at + _SAY_EVERY_S)
            while not over.wait(max(0.0, due - time.monotonic())):
                line = None if answered() else self._waiting()
                if line is not None and not over.is_set():
                    self._said_at = time.monotonic()
                    print(f"[sequences] {line}", file=sys.stderr, flush=True)
                due = time.monotonic() + _SAY_EVERY_S

        threading.Thread(target=say, daemon=True, name="seq-own-wait").start()
        try:
            yield
        finally:
            over.set()

    def _waiting(self) -> Optional[str]:
        """What a robot that waits for this server is told (waited_for), by what its latest ready poll answered: one
        line, no time in it - the robot's owner reads none. None where there is nothing to say: it is ready, or it has
        no seat for this robot, which wait_until_ready() says in the server's own words."""
        if self._status in ("ready", "no_seat"):
            return None
        if self._status == "loading":
            return f"the server at {self.base_url} is warming up: waiting for it (Ctrl-C to stop)"
        if self._proxied:
            return f"{self._proxied}: waiting for {self.base_url} meanwhile (Ctrl-C to stop)"


        said = (f"nothing answers at {self.base_url} {'any more' if self._heard else 'yet'}" if finds(self.base_url)
                else f"this machine finds no address for {urlsplit(self.base_url).hostname}")
        return f"{said}: waiting for sequence serve there (Ctrl-C to stop)"

    def unreached(self) -> str:
        """Why nothing answered at its address (unreached_why), looked up once: a name's lookup can take seconds, and a
        ready poll asks every poll_s."""
        if self._unreached is None:
            self._unreached = unreached_why(self.base_url)
        return self._unreached

    def stream_refused(self, status: Optional[int]) -> SequencesError:
        """What a robot is told when its stream's upgrade was refused (`status`, 401 or 403): its ping's refusal, where
        that is refused too - its token, which serve() refuses a stream for with a 403 and a ping with a 401. Where the
        ping is answered the token is right, and something on the way lets no WebSocket through. Said at once either
        way: a connect again would send the same token, where the platform's worker may have changed its secret."""
        try:
            self.get("/v1/act/ready")
        except SequencesError as refused:
            return refused
        return StreamRefused(f"the server at {self.base_url} answers this robot, and its stream was refused ({status}): "
                             "something between them lets no WebSocket through", status=status,
                             hint="let WebSockets (GET /stream) through this network's proxy or firewall")

    def _take_play(self, r: Any) -> None:
        """What a 200 of the server's /ping says of how its robots play an answer, kept (_declared), what it runs, and
        whether they may send video (`video`)."""
        if r.status_code != 200:
            return
        try:
            said = r.json()
            play, video, self._runs = said.get("play"), said.get("video"), said.get("runs")
        except (ValueError, AttributeError):
            play = video = None
        if isinstance(play, dict):
            self._plays = {k: play[k] for k in _DECLARED if play.get(k) is not None}
        if isinstance(video, bool):
            self.video = video

    def _declared(self) -> dict:
        """How the server's robots play an answer, as its GET /ping says it (serve(hz=, action_chunk_valid_len=,
        action_chunk_replan_at=, max_wait_for_batch=)), by the declarations' names the platform's connect answers with:
        each act then says what is left of the answer its robot plays (X-Seq-Chunk-Left-Ms), which that server holds
        and seats its robots by. Where no ready poll has read it, the first connect asks /ping; nothing where the server
        says none."""
        if not self._plays and not self._asked:
            self._asked = True
            headers, verify = self._asking()
            try:
                self._take_play(ask(self.base_url, headers, verify=verify, timeout_s=self._timeout_s))
            except httpx.HTTPError:
                pass
        return dict(self._plays)

    def _asking(self) -> Tuple[dict, Any]:
        """What its pings carry and how its certificate is checked: the token goes only where the connection is checked
        as the stream's is, pinned where a fingerprint is given."""
        return ({"Authorization": f"Bearer {self._token}"} if self._token else {},
                build_pinned_ssl_context(self._fingerprint) if self._fingerprint else True)

    def close(self) -> None:
        """Nothing held: no gateway connection to close."""


def _not_seated(r: Any) -> Optional[str]:
    """Why a ping's 503 says its robot has no seat (serve()'s refusal: unavailable, reason not_seated, its why in
    `detail`), or None for any other 503 - a server warming up."""
    try:
        said = r.json()
    except ValueError:
        return None
    if not isinstance(said, dict) or (said.get("details") or {}).get("reason") != "not_seated":
        return None
    return str(said.get("detail") or "")


def _failed(exc: BaseException) -> str:
    """How a ping failed, in words a wait's give-up says (waits._not_up): "refused" - nothing listens at the address, or
    something on the way refuses the connection; "no answer" - connected, and nothing came back in time; "no connection"
    - none made in time, as where a network drops what it is sent; else the error's own words."""
    if _refused(exc):
        return "refused"
    if isinstance(exc, httpx.ReadTimeout) and not hasattr(exc, "through"):
        return "no answer"
    if isinstance(exc, httpx.TimeoutException):
        return "no connection"
    return error_text(exc) or type(exc).__name__


def _refused(exc: BaseException) -> bool:
    """Whether a connection was refused: nothing listens at the address (ECONNREFUSED), anywhere in its causes."""
    seen = 0
    cause: Optional[BaseException] = exc
    while cause is not None and seen < 8:
        if isinstance(cause, ConnectionRefusedError):
            return True
        cause, seen = cause.__cause__ or cause.__context__, seen + 1
    return "connection refused" in str(exc).lower()

