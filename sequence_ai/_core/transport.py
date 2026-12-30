"""
The HTTP layer. One connection, held open.

One connection, held open: every call reuses a single kept-alive TCP+TLS connection instead of paying a fresh handshake
per call. Any client that opens a new connection per call pays the handshake's round trips each time; the SDK holds one
connection so that every caller is on the fast path by default rather than by remembering to be.


"""

from __future__ import annotations

import functools
import json
import os
import re
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from typing import Any, Optional

import httpx

from . import proxy as _proxy
from .outside import MEASURE_HEADER
from .rid import HEADER as RID_HEADER

DEFAULT_BASE_URL = "https://api.generalsequences.com"



DEFAULT_TIMEOUT_S = 30.0

FROM_IPV4 = "0.0.0.0"

from ..errors import (
    AuthError,
    InvalidRequest,
    Unavailable,
    from_response,
    not_the_platform,
)







_THROUGH: Optional[Callable[..., httpx.BaseTransport]] = None







DATABASE_BUSY = "database_busy"
BUSY_TRIES = 3
BUSY_MAX_S = 5.0


def database_busy_wait(response: httpx.Response) -> Optional[float]:
    """Seconds to wait before asking a read again when `response` is the gateway's database_busy 503; else None. Its
    body read here (`response.read()`), so the caller can still use it."""
    if response.status_code != 503:
        return None
    try:
        body = json.loads(response.read() or b"null")
        details = body.get("details") if isinstance(body, dict) else None
        if not isinstance(details, dict) or details.get("reason") != DATABASE_BUSY:
            return None
        asked = float(response.headers.get("Retry-After") or 1.0)
    except (ValueError, TypeError, httpx.HTTPError):
        return None
    return max(0.0, min(asked, BUSY_MAX_S))


def rate_limited_wait(response: httpx.Response) -> Optional[float]:
    """Seconds to wait before asking a read again when `response` is the gateway's 429 for a key, or all of its
    account's keys together, over their requests a minute, its Retry-After the seconds until the minute frees one (at
    most BUSY_MAX_S); else None - a 429 naming no wait is the caller's.

"""
    if response.status_code != 429:
        return None
    try:
        asked = float(response.headers.get("Retry-After") or "")
    except (ValueError, TypeError):
        return None
    return max(0.0, min(asked, BUSY_MAX_S))




_STRANGER_WAITS = (0.2, 0.8)



_SAID_BY_ITS_STATUS = frozenset({405, 413, 414, 429, 431, 502, 503, 504})


_VARIABLE = "SEQUENCES_BASE_URL"


def platform_address(base_url: Optional[str] = None) -> tuple[str, Optional[str]]:
    """The platform's address - `base_url`, else SEQUENCES_BASE_URL's, else the package's own - and which of the first
    two gave it ("base_url=", "SEQUENCES_BASE_URL"; None: the package's own). InvalidRequest, with nothing sent, for one
    no call reaches the platform at: in quotes, with no https:// or http:// in front, one no machine can have
    (address_wrong), or http:// to a name of the platform's, which answers over https:// alone and sends a call there
    elsewhere."""
    argument, env = (base_url or "").strip(), _in_the_variable()
    named = "base_url=" if argument else _VARIABLE if env else None
    if named is None:
        return DEFAULT_BASE_URL, None
    from .own_server import address_wrong, without_user

    given = argument or env
    bare = given.strip(_KEY_QUOTES).strip()
    scheme = re.match(r"https?://", bare, re.IGNORECASE)
    no_address = address_wrong(without_user(bare)) if scheme else None
    if no_address:
        raise InvalidRequest(f"{named} is {address_said(given)}, which is no address: {no_address}",
                             hint=f"correct it, or {_leave_out(named)}")
    right = bare.rstrip("/")
    over_http = scheme is not None and scheme[0].lower() == "http://" and re.fullmatch(
        r"(.*\.)?generalsequences\.com", httpx.URL(bare).host.lower())
    if scheme is None:
        right = "https://" + re.sub(r"^(https?:)?/*", "", right, flags=re.IGNORECASE)
    elif over_http:
        right = f"https://{right[len('http://'):]}"
    wrong = ("has a quotation mark at its start or its end" if bare != given
             else "has no https:// in front of it" if scheme is None
             else "is http://, and the platform answers over https:// alone" if over_http else None)
    if wrong is None:
        return right, named
    raise InvalidRequest(f"{named} is {address_said(given.rstrip('/'))}, which {wrong}",
                         hint=f"set it to {address_said(right)}, or {_leave_out(named)}")


def address_hint(base: str, named: Optional[str], met: object = None) -> Optional[str]:
    """What a call that did not reach the platform at `base` is told of that address, where a variable or an argument
    set it (`named`, platform_address's): a wrong one fails as a network does. None for the platform's own, and where
    the error it ended in (`met`) is another's: a proxy's, whose words say what to do, or one at another address, where
    the platform sent the call on to."""
    if named is None or base == DEFAULT_BASE_URL or _anothers(met, base):
        return None
    return (f"the platform's address here is set by {named}, now {address_said(base)}: if that is not the address you "
            f"meant, correct it, or {_leave_out(named)}")


def _anothers(met: object, base: str) -> bool:

    if any(getattr(e, "through", None) not in (None, True) for e in (met, getattr(met, "__cause__", None))):
        return True
    try:
        asked = met.request.url
    except (AttributeError, RuntimeError):
        return False
    return _site(asked) != _site(base)




_ANSWERED: set[str] = set()


def command_hint(base: str, met: object) -> Optional[str]:
    """address_hint for a command, which keeps the address alone, and none of who set it."""
    if _site(base) in _ANSWERED:
        return None
    return address_hint(base, _VARIABLE if base == _in_the_variable().rstrip("/") else "base_url=", met)


def another_sites(r: httpx.Response) -> Optional[str]:
    """address_hint of the variable's address, where a command's call at it was answered by something else than the
    platform. None for an answer of the platform's, which is noted (_ANSWERED), and for one from anywhere else, such as
    where a download was sent on to."""
    try:
        asked = _site(r.request.url)
    except (AttributeError, RuntimeError):
        return None
    if r.status_code < 300 or _by_the_platform(r):
        _ANSWERED.add(asked)
        return None
    env = _in_the_variable().rstrip("/")

    another = _a_strangers(r) or r.status_code == 405
    return address_hint(env, _VARIABLE) if another and asked not in _ANSWERED and _at(env, asked) else None


def _site(url: "httpx.URL | str") -> str:
    at = httpx.URL(url)
    return f"{at.scheme}://{at.host}:{at.port}"


def _at(env: str, site: str) -> bool:
    try:
        return bool(env) and _site(env) == site
    except httpx.InvalidURL:
        return False


def _in_the_variable() -> str:
    return (os.environ.get(_VARIABLE) or "").strip()


def _leave_out(named: str) -> str:
    return f"{'unset it' if named == _VARIABLE else 'leave it out'} to use the platform's own, {DEFAULT_BASE_URL}"


def address_said(base: str) -> str:
    """`base` as an error says it, on one line: what is before its last @ - a user name, a password - masked."""
    said = re.sub(r"^((?:https?://)?).*@", r"\1***:***@", base, flags=re.IGNORECASE | re.DOTALL)
    return "".join(c if c.isprintable() else ascii(c)[1:-1] for c in said)


def _by_the_platform(r: httpx.Response) -> bool:
    """Whether a server of ours wrote this answer: its request id, or its error body's own fields."""
    if r.headers.get(RID_HEADER):
        return True
    try:
        body = r.json()
    except Exception:
        return False
    return isinstance(body, dict) and ("code" in body or "detail" in body)


def _a_strangers(r: httpx.Response) -> bool:
    """Whether this answer from the gateway's address is a non-2xx no server of ours wrote (errors.not_the_platform)."""
    return r.status_code >= 300 and r.status_code not in _SAID_BY_ITS_STATUS and not _by_the_platform(r)


def read_again_wait(response: httpx.Response) -> Optional[float]:
    """Seconds to wait before asking a read again - the platform's database busy (database_busy_wait), too many requests
    made in a minute (rate_limited_wait) - else None."""
    wait = database_busy_wait(response)
    return wait if wait is not None else rate_limited_wait(response)


def _no_key(robot_of: Optional[str]) -> str:
    """What a call with no key is told: a robot's (connect(), `robot_of` the policy it connects to), that it connects
    with the account's API key; any other, where a key is set or made. (A robot's own key went with robots: the
    platform says "connect to a policy with your account's API key".)
"""
    if robot_of:
        return ("no API key. A robot connects with your account's API key: set SEQUENCES_API_KEY to it or pass "
                "api_key=.... Create a key at "
                "https://app.generalsequences.com/keys/")
    return "no API key. Set SEQUENCES_API_KEY or pass api_key=.... Create a key at https://app.generalsequences.com/keys/"











_KEY_QUOTES = "\"'"


def account_key(api_key: Optional[str] = None) -> Optional[str]:
    """The account's API key a call is sent with: the one given, else $SEQUENCES_API_KEY, read as clean_key reads a key
    - and refused as well where a straight quote stands at either end of it; None where there is neither.
    WHY: a key set with its line break went out as a header httpx refuses ("Illegal header value b'Bearer <the whole
    key> '"), which a call said as "could not reach the platform" with the whole key in it, and connect() said again
    each round for ten minutes. Spaces around a key are never part of it, so they go without a word; a curly quote a
    page copied with it, or a space inside, is said.
    WHY the straight quotes: printable, they were sent with the key, and the platform's "invalid or revoked api key"
    said nothing of them, where a curly quote was said by its name. Only an end is refused by one: a quote inside is
    sent, for the platform to say whether it knows the key.

    
"""
    given = api_key.strip() if api_key else ""
    return clean_key(given or os.environ.get("SEQUENCES_API_KEY"), "api_key=" if given else "SEQUENCES_API_KEY",
                     "copy the key again from your Keys page (https://app.generalsequences.com/keys/)", _KEY_QUOTES)


def clean_key(raw: Optional[str], where: str, again: str, ends: str = "") -> Optional[str]:
    """A key as it is sent: `raw` without the spaces and line breaks a copied key carries around it; None where nothing
    is left. A key that still holds a character no key has is refused here, before anything is sent - said by `where`
    it was set, the character and its place, and what to do (`again`) - never by the key itself; and so is one that
    starts or ends with a character of `ends`, which a key of its kind never has at either end. Two keys are read
    through here: the account's (account_key, which every call to the platform sends, its `ends` the straight quotes)
    and a chat server's own (chat(server=...), with no `ends`: a server's key is that server's to make). Others are
    sent as they were given - a policy server's token (connect(token=), SEQ_SERVE_TOKEN) and any header a caller
    passes itself - and a value of theirs that cannot be sent is said without it (error_text).
    """
    key = raw.strip() if raw else ""
    if not key:
        return None
    for at, char in enumerate(key, start=1):


        if not "!" <= char <= "~" or (char in ends and at in (1, len(key))):
            import unicodedata

            what = ("a line break" if char in "\r\n" else "a tab" if char == "\t" else "a space" if char.isspace()
                    else f"{unicodedata.name(char, 'a character')} ({char})")
            raise AuthError(f"the API key in {where} has {what} at character {at} of {len(key)}, which no key has: "
                            f"{again} and set it with nothing around it")
    return key





_VALUE_QUOTED = re.compile(r"header value", re.IGNORECASE)
_HEADER_UNSENT = ("a request header has a character no header may have - a space or a line break around a key or "
                  "token set with it? - so nothing was sent")


def error_text(exc: BaseException) -> str:
    """The words an HTTP client's error is said in: its own, but where they quote a header value that could not be sent,
    _HEADER_UNSENT - and the quote is taken out of each error it was raised from as well, as a traceback prints those.
    A header name that could not be sent is said in the error's own words. The messages this package makes of a
    transport's error read it through here; httpcore's own debug log, where a program turns it on, writes the error
    as it was raised, before this sees it.
    WHY: the quoted value is the whole key or token it carried - a key set with a line break after it raised
    "Illegal header value b'Bearer <the whole key>\\n'", and each call put that in what it raised."""
    if not _VALUE_QUOTED.search(str(exc)):
        return str(exc)
    seen, done = exc, set()
    while seen is not None and id(seen) not in done:
        done.add(id(seen))
        if _VALUE_QUOTED.search(str(seen)):
            seen.args = (_HEADER_UNSENT,)
        seen = seen.__cause__ or seen.__context__
    return _HEADER_UNSENT


def _waits(timeout_s: float | None) -> httpx.Timeout:
    """What a call of `timeout_s` waits - the default, where it says none: that long for its answer, and the default at
    most for its connection, so a network that is down is said as soon of a call whose answer takes minutes."""
    answer = DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s
    return httpx.Timeout(answer, connect=min(answer, DEFAULT_TIMEOUT_S))


def send_through(make: Optional[Callable[..., httpx.BaseTransport]]) -> None:
    """Every Transport made from now on in this process sends through `make()`, a transport of its own each - and one
    whose connections all go out over IPv4 (Transport(ipv4=True)) through `make(local_address=FROM_IPV4)`; None puts
    httpx's own back. For a command-line process around its command - never a robot's."""
    global _THROUGH
    _THROUGH = make


def _through(ipv4: bool, local_address: str | None = None, interface: str | None = None,
             limits: httpx.Limits | None = None) -> httpx.BaseTransport:
    """The transport a Transport's client is given: this process's (send_through), made to connect from `local_address`,
    or from FROM_IPV4 where `ipv4`; where the process has none, one that finds each request's way through a proxy or
    directly by the package's one rule (proxy.transport), connecting from it, with `limits` where given. With
    `interface`, each connection - to the platform, or to the proxy that carries it - bound to that network interface
    before it connects (network.bind): one of a robot's uplinks, which it goes out by whatever the default route.
    WHY a transport always, never httpx's own default: a client given none reads the proxy variables by httpx's rules,
    a client given one never does - so before, a robot's REST went through a proxy and its stream and every command did
    not (proxy.py's docstring)."""
    src = local_address or (FROM_IPV4 if ipv4 else None)
    options = {**({"local_address": src} if src else {}), **({"limits": limits} if limits is not None else {})}
    if interface is not None:
        from sequence_ai.network import bind

        return _proxy.transport(make=lambda **made: bind.transport(httpx, interface, **made), **options)
    if _THROUGH is not None:
        return _THROUGH(local_address=src) if src else _THROUGH()
    return _proxy.transport(**options)


class Transport:
    """
    A thin wrapper over one long-lived `httpx.Client`.

    Not a connection pool per call, not a new client per call — one client, created in
    `connect()` and closed when the context manager exits. `httpx` keeps the underlying
    connection alive between requests on its own; the only thing required of us is to stop
    throwing the client away.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float | None = DEFAULT_TIMEOUT_S,
        *,
        require_key: bool = True,
        robot_of: str | None = None,
        ipv4: bool = False,
        local_address: str | None = None,
        interface: str | None = None,
    ) -> None:
        self._base, self._named = platform_address(base_url)




        key = account_key(api_key)








        if not key and require_key:
            raise AuthError(_no_key(robot_of))



        self.answered = False
        self._client = httpx.Client(
            base_url=self._base,



            timeout=_waits(timeout_s),
            headers={



                **({"Authorization": f"Bearer {key}"} if key else {}),
                "Content-Type": "application/json",




                "User-Agent": f"sequence-ai-python/{_version()}",
            },






            transport=(_through(ipv4, local_address, interface)
                       if ipv4 or local_address or interface or _THROUGH is not None


                       else _proxy.transport(limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=300.0))),
        )
        self._by = (ipv4, local_address, interface)

        self._sockets: weakref.WeakSet = weakref.WeakSet()
        self._noting = threading.Lock()

    @functools.cached_property
    def _anew(self) -> httpx.Client:
        """A client that keeps no connection open: what asked_anew dials."""
        return httpx.Client(base_url=self._base, headers=self._client.headers,
                            transport=_through(*self._by, limits=httpx.Limits(max_keepalive_connections=0)))

    def _check_address(self, met: object = None) -> str | None:
        """address_hint, until the platform has answered on this transport (`answered`)."""
        return None if self.answered else address_hint(self._base, self._named, met)

    def _not_reached(self, met: BaseException | str) -> Unavailable:
        why = met if isinstance(met, str) else error_text(met)
        return Unavailable(f"could not reach {address_said(self._base)}: {why}", hint=self._check_address(met))

    def _timed_out(self, exc: httpx.TimeoutException, timeout_s: float | None) -> Unavailable:
        """What a call of `timeout_s` that timed out raises: which of the two did not come, its connection or its
        answer."""
        waits = self._client.timeout if timeout_s is None else _waits(timeout_s)
        if isinstance(exc, httpx.ConnectTimeout):
            return self._not_reached(f"no connection in {waits.connect:g} s")
        return Unavailable(f"request timed out after {waits.read}s")

    def post(self, path: str, payload: dict[str, Any],
             timeout_s: float | None = None, *,
             rid: Optional[str] = None, metrics: Any = None,
             ended: Optional[Callable[[], bool]] = None,
             headers: Optional[dict[str, str]] = None) -> dict[str, Any]:
        """
        POST and translate the outcome into one of our typed errors.

        `timeout_s` overrides the client default for this one call. It exists for exactly one
        situation: a run's first act, whose worker may still compile the batch size it is first
        sent - a first forward at a size it has not run compiles there, past 30 s for pi05-droid
        v19 as measured (p95 31469 ms). Against the 30 s default that is a timeout, so
        `startup_timeout_s` would never get the chance to wait.


        Deliberately per-call and not a new default: a long read timeout in the steady-state
        loop would turn a hung worker into an arm that waits two minutes instead of reporting
        an underrun and holding position.

        `rid` (when given) is sent as the `X-Seq-Request-Id` header so this call can be correlated
        end to end. `metrics` (a `CallMetrics`) is filled with the pure-HTTP `rtt_ms` and the rid the
        server echoed back — measured around the socket call so it is the round trip and nothing else.
        Both are optional and default off, so every existing caller of `post()` is unchanged.

        `ended`: given for what an act waits for, its robot cut off - asked on another connection where the one kept
        open went with the network, until it says that the robot is closed (asked_anew).
        """
        if rid:
            headers = {**(headers or {}), RID_HEADER: rid}
        t0 = time.monotonic()
        try:
            if ended is not None:
                from .asked_anew import Asked

                waits_s, what = DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s, {"json": payload, "headers": headers}
                with self._noting:
                    sockets = tuple(self._sockets)
                r = self._past_strangers(lambda: Asked(self._client, sockets, lambda: self._anew, path, what, waits_s,
                                                       ended).answer())
            elif timeout_s is None:
                r = self._past_strangers(lambda: self._client.post(path, json=payload, headers=headers))
            else:
                r = self._past_strangers(lambda: self._client.post(path, json=payload, timeout=_waits(timeout_s),
                                                                   headers=headers))
        except httpx.TimeoutException as exc:
            raise self._timed_out(exc, timeout_s) from exc
        except httpx.TransportError as exc:



            raise self._not_reached(exc) from exc
        if metrics is not None:


            metrics.rtt_ms = (time.monotonic() - t0) * 1000.0
            metrics.rid_echo = r.headers.get(RID_HEADER)
        return self._answer(r)

    def get(self, path: str, timeout_s: float | None = None) -> dict[str, Any]:
        """GET `path`: its JSON, or its typed error, each try waiting `timeout_s` in place of the client's own where it is
        given. A read the platform's database did not answer in time, or one too
        many in a minute (read_again_wait), is asked again here, up to BUSY_TRIES tries - in a robot's process; a
        command line's reads are asked again by RetryReads, which every client of it sends through (send_through),
        never twice over."""
        waits = {} if timeout_s is None else {"timeout": _waits(timeout_s)}
        for n in range(1, BUSY_TRIES + 1):
            try:
                r = self._past_strangers(lambda: self._client.get(path, **waits))
            except httpx.TransportError as exc:
                raise self._not_reached(exc) from exc
            wait = read_again_wait(r) if _THROUGH is None and n < BUSY_TRIES else None
            if wait is None:
                return self._answer(r)
            time.sleep(wait)
        return self._answer(r)

    def put(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """PUT a settings change (a deployment's scaling) and return what the server now holds."""
        try:
            r = self._past_strangers(lambda: self._client.put(path, json=payload))
        except httpx.TransportError as exc:
            raise self._not_reached(exc) from exc
        return self._answer(r)

    def delete(self, path: str) -> dict[str, Any]:
        """DELETE `path` and return what the server answered (an empty body reads as {})."""
        try:
            r = self._past_strangers(lambda: self._client.delete(path))
        except httpx.TransportError as exc:
            raise self._not_reached(exc) from exc
        return self._answer(r)

    def post_sse(self, path: str, payload: dict[str, Any],
                 timeout_s: float | None = None) -> Iterator[Any]:
        """
        POST and iterate the reply's server-sent events: each `data:` line decoded from JSON, then
        the literal "[DONE]" that ends the stream.

        The request is sent HERE, eagerly, so a refusal before the stream began — 401, 402, 429, 503,
        a bad body — raises the same typed error post() would, at call time, not on the first next().
        Only after a 2xx is the event iterator returned. The connection is released when the iterator
        ends or is closed, so a caller who stops reading early does not leak it. `timeout_s` bounds
        each read (the gap between events), not the whole stream.
        """
        try:
            cm = (self._client.stream("POST", path, json=payload) if timeout_s is None
                  else self._client.stream("POST", path, json=payload, timeout=_waits(timeout_s)))
            r = cm.__enter__()
        except httpx.TimeoutException as exc:
            raise self._timed_out(exc, timeout_s) from exc
        except httpx.TransportError as exc:
            raise self._not_reached(exc) from exc
        if r.status_code >= 300:

            try:
                r.read()
            finally:
                cm.__exit__(None, None, None)
            self._answer(r)
        return self._sse_events(cm, r)

    def _sse_events(self, cm: Any, r: httpx.Response) -> Iterator[Any]:
        """The decoded `data:` payloads of an open event-stream response; closes it on any exit."""
        try:
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[len("data: "):]
                if data == "[DONE]":
                    yield "[DONE]"
                    return
                yield json.loads(data)
        except httpx.TimeoutException as exc:
            raise Unavailable(f"the stream stalled for more than {self._client.timeout.read}s") from exc
        except httpx.TransportError as exc:
            raise Unavailable(f"the stream from {address_said(self._base)} broke: {error_text(exc)}") from exc
        finally:
            cm.__exit__(None, None, None)

    @staticmethod
    def _past_strangers(send: Callable[[], httpx.Response]) -> httpx.Response:
        """`send()`'s answer, sent again while it is a 4xx no server of ours wrote (_STRANGER_WAITS): every robot's call
        to the gateway comes through here - its connect, its ready polls, its keepalives. A 5xx is not: something past
        that may have reached the platform."""
        for wait in _STRANGER_WAITS:
            r = send()
            if not (_a_strangers(r) and r.status_code < 500):
                return r
            time.sleep(wait)
        return send()

    def _answer(self, r: httpx.Response) -> dict[str, Any]:
        """`_unwrap` for a call to the gateway: a non-2xx no server of ours wrote is the platform not having answered
        (errors.not_the_platform); a worker's own answers go to `_unwrap` alone. `answered`: a word of the platform's
        has come on this transport, which says its address is right (Policy._nothing_of_ours_there)."""
        stream = r.extensions.get("network_stream")
        sock = stream.get_extra_info("socket") if stream is not None else None
        if sock is not None:
            with self._noting:
                self._sockets.add(sock)
        if _a_strangers(r):
            raise not_the_platform(r.status_code, text=r.text, headers=r.headers, address=self._check_address())
        if r.status_code < 300 or _by_the_platform(r):
            self.answered = True
        try:
            return self._unwrap(r)
        except Unavailable as exc:

            exc.measure = r.headers.get(MEASURE_HEADER)
            raise

    @staticmethod
    def _unwrap(r: httpx.Response) -> dict[str, Any]:
        """
        The JSON of a 2xx response, or the exception for any other — mapped by `errors.from_response`,
        the one place the SDK does that, so the gateway and a worker answer the same way.

        The server's own message is passed through untouched. It is written for the person
        reading it — replacing it with something generic here would throw away the only part
        of the response that says *why*.
        """
        if r.status_code < 300:
            if (r.headers.get("content-type") or "").startswith("application/x-seq-msgpack"):

                from sequence_ai._core import msgpack_io

                return msgpack_io.unpack(r.content)
            return r.json()
        try:
            body = r.json()
        except Exception:
            body = None
        raise from_response(r.status_code, body, text=r.text, headers=r.headers)

    @property
    def base_url(self) -> str:
        """The host this transport talks to, after the env-var and default fallbacks."""
        return self._base

    def close(self) -> None:
        self._client.close()
        if "_anew" in vars(self):
            self._anew.close()


@functools.lru_cache(maxsize=None)
def _version() -> str:
    """Package version, or 'dev' when running from a source checkout that was never built. Read once a process: each
    read parsed the package's whole METADATA again."""
    try:
        from importlib.metadata import version

        return version("sequence-ai")
    except Exception:
        return "dev"
