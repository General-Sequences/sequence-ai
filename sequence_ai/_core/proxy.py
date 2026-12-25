"""
Proxies: which one each connection this package opens goes through - the platform's REST, a robot's stream to its
worker, a terminal, a tunnel, a download - by one rule (proxy_for), and the two ways through one: httpx's own for a
request (transport, client), a CONNECT tunnel for a socket (connect).

In one sentence: a URL → the proxy for its scheme from the environment alone (https_proxy, then HTTPS_PROXY, for
https://; http_proxy, HTTP_PROXY for http://; then all_proxy, ALL_PROXY) → none for a host NO_PROXY names, for this
machine's own addresses (loopback) and link-local ones, and for a proxy on this machine that nothing listens on (said
once) → a request goes through httpx's proxy transport for that proxy, a socket through `CONNECT host:port` → every
refusal is said with the proxy (no user or password in it), the variable it came from, the step and what to do - a
403 with how to go around it (NO_PROXY), never gone around by itself. A connection made directly that fails, where this
machine's own proxy settings name a proxy or a PAC script, says them beside its failure - never as its cause - and
that HTTPS_PROXY is what sequence-ai goes by. One made directly may be dialled at another address than its host's (DIAL,
connect's `dial`): a rented GPU's port outside (own_server.way), in a connection its host's own in all else.
WHY the environment alone: what a machine's settings name is for its browsers, and a robot's process may not be meant
to go by it; reading it would decide for the user how this package goes out.

WHY one rule, here: httpx reads the proxy variables only for a client given no transport of its own, and every
`sequence` command and a robot's stream bring their own; without one rule, on a network whose way out is a proxy, a
robot connects and then never acts.
WHY strict: a proxy's refusal can be the network's policy (403) or a sign-in it wants (407), and a request it let
through and whose server did not answer (502, 504) is not helped by going around it; so each of those is said, with
how to go around it where the user means to (NO_PROXY), never worked around - a worker's own port, which many company
proxies refuse (Squid's stock rules allow CONNECT to 443 alone), included: its robot asks the same proxy for the
worker's port 443, where it has one (worker_addresses). One exception: a proxy variable left set for a proxy on this
machine that is not running (Clash closed) - commands and streams go directly.
WHY no SOCKS: httpx needs socksio for it, a dependency a robot's install does without; a SOCKS proxy that is the one a
connection would use is said as such, and one that is not (Clash's all_proxy beside its https_proxy) is never read -
httpx alone builds a transport for every proxy variable at once and raises ImportError for an unused SOCKS one.
"""
from __future__ import annotations

import base64
import dataclasses
import functools
import inspect
import ipaddress
import os
import socket
import sys
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.parse import unquote, urlsplit

import httpx


DIRECT = None


_KEPT_S = 30.0

_LOOK_S = 0.25

_HEAD_MOST = 32 * 1024

SYSTEM = "this machine's proxy settings"

_AROUND = "set NO_PROXY=* for this robot's process to make its connections directly"

DIAL = "seq.dial"


ALWAYS_DIRECT = True

_lock = threading.Lock()
_looked: Dict[Tuple[str, int], Tuple[bool, float]] = {}
_system: Optional[Tuple[dict, list, bool, float]] = None
_said: set = set()


class ProxyFailed(ConnectionError):
    """A connection a proxy did not make, or one this package cannot make through the proxy that applies: its text the
    sentence the user is told - the proxy (no user or password in it), the variable it came from, the step, what to
    do; `proxy` the proxy it is of; `met` the sentence with no host or port in it, nor a word to ask for that port
    alone: for a worker tried on more than one (worker_link). A ConnectionError, so whatever handles a connection that
    failed handles this one."""

    def __init__(self, text: str, proxy: "Optional[Proxy]" = None, met: Optional[str] = None) -> None:
        super().__init__(text)
        self.proxy = proxy
        self.met = met or text


@dataclasses.dataclass(frozen=True)
class Proxy:
    """The proxy a connection goes through: `url` as httpx takes it (a user and password kept in it), `shown` as it is
    said (each of them masked, ***), `said` where it came from (a variable's name), and what a CONNECT of this
    package's own needs - its host, port and Proxy-Authorization."""

    url: str
    shown: str
    said: str
    scheme: str
    host: str
    port: int
    auth: Optional[str]




def _environment() -> Dict[str, Tuple[str, str]]:
    """The proxy variables set: {"https"|"http"|"all"|"no"|…: (value, the variable's name)}, a lowercase name over its
    uppercase one and an empty lowercase one unsetting it, HTTP_PROXY dropped in a CGI program - as Python's own
    urllib reads them, and curl."""
    found: Dict[str, Tuple[str, str]] = {}
    for name, value in os.environ.items():
        if value and name.lower().endswith("_proxy"):
            found[name.lower()[:-6]] = (value, name)

    if "REQUEST_METHOD" in os.environ:
        found.pop("http", None)
    for name, value in os.environ.items():
        if name[-6:] == "_proxy":
            if value:
                found[name.lower()[:-6]] = (value, name)
            else:
                found.pop(name.lower()[:-6], None)
    return found


def _settings() -> Tuple[dict, list, bool]:
    """This machine's proxy settings, kept _KEPT_S: ({scheme: proxy URL}, the exceptions it lists, whether names with no
    dot go directly) - macOS's and Windows', none elsewhere. Read here, never by urllib.request.getproxies(): that one
    skips them whenever any *_proxy variable is set, NO_PROXY alone included, and its bypass functions look names up
    in DNS."""
    global _system
    now = time.monotonic()
    with _lock:
        if _system is not None and now - _system[3] < _KEPT_S:
            return _system[0], _system[1], _system[2]
    proxies: dict = {}
    exceptions: list = []
    simple = False
    try:
        if sys.platform == "darwin":
            import _scproxy

            proxies = dict(_scproxy._get_proxies() or {})
            settings = _scproxy._get_proxy_settings() or {}
            exceptions, simple = list(settings.get("exceptions") or ()), bool(settings.get("exclude_simple"))
        elif os.name == "nt":
            import urllib.request

            proxies = dict(urllib.request.getproxies_registry())

            proxies = {k: ("http://" + v[len("https://"):] if v.startswith("https://") else v)
                       for k, v in proxies.items()}
            exceptions, simple = _windows_exceptions()
    except Exception:
        proxies, exceptions, simple = {}, [], False
    with _lock:
        _system = (proxies, exceptions, simple, now)
    return proxies, exceptions, simple


def _windows_exceptions() -> Tuple[list, bool]:
    """Windows' ProxyOverride: its patterns, and whether "<local>" (names with no dot) is one of them."""
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Internet Settings") as key:
            override = str(winreg.QueryValueEx(key, "ProxyOverride")[0] or "")
    except OSError:
        return [], False
    patterns = [p.strip() for p in override.split(";") if p.strip()]
    return [p for p in patterns if p != "<local>"], "<local>" in patterns


def _pac() -> Optional[str]:
    """The PAC script this machine's settings name, its address with no user or password in it; None where they name
    none, or cannot be read. macOS: `scutil --proxy` (CPython's _scproxy does not say it); Windows: AutoConfigURL."""
    url = ""
    try:
        if sys.platform == "darwin":
            import subprocess

            said = subprocess.run(["scutil", "--proxy"], capture_output=True, text=True, timeout=1.0).stdout
            fields = dict(line.strip().partition(" : ")[::2] for line in said.splitlines() if " : " in line)
            if fields.get("ProxyAutoConfigEnable") == "1":
                url = fields.get("ProxyAutoConfigURLString", "")
        elif os.name == "nt":
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                r"Software\Microsoft\Windows\CurrentVersion\Internet Settings") as key:
                url = str(winreg.QueryValueEx(key, "AutoConfigURL")[0] or "")
    except Exception:
        return None
    if not url:
        return None
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.hostname or ''}{f':{parts.port}' if parts.port else ''}{parts.path}"


def _beside(host: str) -> Optional[str]:
    """What a direct connection to `host` that failed says beside its own failure, where no proxy variable is set and
    this machine's own settings name a proxy for it or a PAC script: those settings (no user or password in them) and
    that sequence-ai goes by HTTPS_PROXY alone - never that they are why it failed; None else."""
    env = _environment()
    if any(k in env for k in ("http", "https", "all")) or _own(host):
        return None
    proxies, exceptions, simple = _settings()
    value = proxies.get("https") or proxies.get("http") or proxies.get("all")
    if value and not _excepted(host, exceptions, simple):
        named = f"name a proxy, {_parsed(value, SYSTEM).shown}"
    else:
        pac = _pac()
        if pac is None:
            return None
        named = f"name a PAC script, {pac}"
    return (f"{SYSTEM} {named}; sequence-ai goes through a proxy only where HTTPS_PROXY (HTTP_PROXY for http://) "
            f"names one - set it to the proxy's http:// address if this network's way out is through it")


def _host_port(url: str) -> Tuple[str, str, int]:
    """A URL's (scheme, host, port): its host lowercased and its IPv6 brackets dropped, its port the scheme's where it
    names none."""
    parts = urlsplit(url)
    scheme = (parts.scheme or "https").lower()
    return scheme, (parts.hostname or "").lower(), parts.port or (443 if scheme in ("https", "wss") else 80)


def _ip(host: str) -> Optional[Any]:
    """`host` as an IP address, or None for a name."""
    try:
        return ipaddress.ip_address(host.strip("[]").split("%", 1)[0])
    except ValueError:
        return None


def _own(host: str) -> bool:
    """Whether `host` never goes through a proxy: this machine's own (localhost, loopback addresses) or link-local -
    a proxy elsewhere would reach its own machine or nothing; Go's net/http does not proxy localhost either."""
    if host == "localhost" or host.endswith(".localhost"):
        return True
    ip = _ip(host)
    return ip is not None and (ip.is_loopback or ip.is_link_local)


def _named(host: str, port: int, entries: str) -> bool:
    """Whether NO_PROXY's `entries` name `host` (on `port`), as curl's CURLOPT_NOPROXY and Go's httpproxy read them:
    "*" every host; a name that host or any under it, at a dot ("x.com" is "a.x.com", never "evilx.com"), a leading "."
    or "*." the same; an address or a range of them (10.0.0.0/8, [::1]); any of these with ":port", that port alone."""
    ip = _ip(host)
    for entry in (e.strip().lower() for e in entries.split(",")):
        if not entry:
            continue
        if entry == "*":
            return True
        name, at = entry, None
        if entry.startswith("["):
            name, _, rest = entry[1:].partition("]")
            at = rest[1:] if rest.startswith(":") else None
        elif entry.count(":") == 1:
            name, at = entry.split(":", 1)
        if at is not None and (not at.isdigit() or int(at) != port):
            continue
        try:
            network = ipaddress.ip_network(name, strict=False)
        except ValueError:
            network = None
        if network is not None:
            if ip is not None and ip.version == network.version and ip in network:
                return True
            continue
        name = name[2:] if name.startswith("*.") else name.lstrip(".")
        if name and (host == name or host.endswith("." + name)):
            return True
    return False


def _excepted(host: str, exceptions: list, simple: bool) -> bool:
    """Whether this machine's proxy settings list `host` among their exceptions (macOS's "Bypass proxy settings for
    these hosts", Windows' ProxyOverride): a pattern of names ("*.local"), an address or range ("169.254/16"); and,
    where `simple`, a name with no dot. No DNS asked, unlike urllib's own."""
    import fnmatch

    if simple and "." not in host and _ip(host) is None:
        return True
    ip = _ip(host)
    for pattern in (str(p).strip().lower() for p in exceptions):
        if not pattern:
            continue
        if ip is not None and pattern[0].isdigit():
            base, _, bits = pattern.partition("/")
            parts = base.split(".")

            full = ".".join(parts + ["0"] * (4 - len(parts))) if ip.version == 4 and len(parts) < 4 else base
            try:
                if ip in ipaddress.ip_network(f"{full}/{bits}" if bits else full, strict=False):
                    return True
            except ValueError:
                pass
        elif fnmatch.fnmatch(host, pattern):
            return True
    return False


def _parsed(value: str, said: str) -> Proxy:
    """A proxy variable's value as a Proxy: one with no scheme an http:// one, as curl and httpx take it; its user and
    password %-decoded, as httpx decodes them for its own CONNECT - left encoded, REST through the proxy would answer
    200 while a raw socket's CONNECT failed with 407."""
    url = value.strip() if "://" in value else "http://" + value.strip()
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    host = parts.hostname or ""
    port = parts.port or (443 if scheme == "https" else 1080 if scheme.startswith("socks") else 80)
    netloc = f"[{host}]" if ":" in host else host

    masked = "***:***@" if parts.username is not None else ""
    shown = f"{scheme}://{masked}{netloc}:{port}"
    auth = None
    if parts.username is not None:
        pair = f"{unquote(parts.username)}:{unquote(parts.password or '')}"
        auth = "Basic " + base64.b64encode(pair.encode("utf-8")).decode("ascii")
    return Proxy(url=url, shown=shown, said=said, scheme=scheme, host=host, port=port, auth=auth)


def proxy_for(url: str) -> Optional[Proxy]:
    """The proxy a connection to `url` goes through, or DIRECT (None) - the module's rule. ProxyFailed where the one
    that applies is a kind this package does not use (SOCKS, a proxy reached over https://): only then, so a SOCKS
    all_proxy beside an http:// https_proxy is never read for an https:// URL."""
    scheme, host, port = _host_port(url)
    if ALWAYS_DIRECT and _own(host):
        return DIRECT
    env = _environment()
    exempt = env.get("no")
    if exempt is not None and _named(host, port, exempt[0]):
        return DIRECT


    picked = env.get(scheme) or env.get("all")
    if picked is None:
        return DIRECT
    proxy = _parsed(*picked)
    if proxy.scheme != "http":
        kind = "a SOCKS proxy" if proxy.scheme.startswith("socks") else f"a proxy reached over {proxy.scheme}://"
        said = (f"{_where(proxy)} is {kind}, which sequence-ai does not use: set {_variable(proxy, scheme)} "
                "to the proxy's http:// address (Clash, V2Ray and most VPN clients serve one beside it), or ")
        raise ProxyFailed(f"{said}name {host} in NO_PROXY to go there directly", proxy, said + _AROUND)
    if not _listens(proxy):
        _say_once(("dead", proxy.url), f"{_where(proxy)} is set, but nothing listens there on this machine: "
                                       f"connecting directly - start the proxy, or {_unset(proxy)}")
        return DIRECT
    return proxy


def _listens(proxy: Proxy) -> bool:
    """Whether a proxy on this machine takes connections (looked at once per _KEPT_S); a proxy elsewhere is not looked
    at - whatever it does is said when a connection meets it. Anything but a refusal counts as listening."""
    if not _own(proxy.host):
        return True
    key, now = (proxy.host, proxy.port), time.monotonic()
    with _lock:
        seen = _looked.get(key)
    if seen is not None and now - seen[1] < _KEPT_S:
        return seen[0]
    try:
        socket.create_connection(key, timeout=_LOOK_S).close()
        listens = True
    except ConnectionRefusedError:
        listens = False
    except OSError:
        listens = True
    with _lock:
        _looked[key] = (listens, now)
    return listens




def _where(proxy: Proxy) -> str:
    """The proxy as a sentence names it: "the proxy http://host:port (HTTPS_PROXY)"."""
    return f"the proxy {proxy.shown} ({proxy.said})"


def _variable(proxy: Proxy, scheme: str) -> str:
    """The variable to set for a URL of `scheme`: the one the proxy came from where it is a scheme's own."""
    if proxy.said != SYSTEM and not proxy.said.lower().startswith("all"):
        return proxy.said
    return "HTTPS_PROXY" if scheme in ("https", "wss") else "HTTP_PROXY"


def _unset(proxy: Proxy) -> str:
    """How to stop using it: unset its variable, or turn it off in this machine's settings."""
    return f"turn it off in {SYSTEM}" if proxy.said == SYSTEM else f"unset {proxy.said}"


def _say(text: str) -> None:
    """How a once-a-process line is said: a warning at the caller's line in a robot's program; a command line sets its
    own (say_through) - a line on stderr, as its other lines about the network are (seq/_http.py)."""
    from .warn import warn

    warn(text)


_teller: Callable[[str], None] = _say


def say_through(tell: Optional[Callable[[str], None]]) -> None:
    """Every once-a-process line from now on is said by `tell(text)`; None puts the warning back. For a command line
    around its command, as transport.send_through."""
    global _teller
    _teller = tell or _say


def _say_once(key: Any, text: str) -> None:
    """Say `text` once a process for `key`."""
    with _lock:
        if key in _said:
            return
        _said.add(key)
    _teller(text)


def refused(proxy: Proxy, status: int, reason: str, target: str, port: int, asked: str = "",
            host: Optional[str] = None) -> str:
    """What a proxy's refusal of a CONNECT is told as: the proxy, its variable, its answer, and what to do. `target`
    names what was asked (a worker is never named by its address: "port 8080"); `asked` the proxy's
    Proxy-Authenticate, for a 407; `host` the host to name in NO_PROXY to go around it, None where it is not to be named
    (a worker's)."""
    answer = f"{status} {reason}".strip()
    head = f"{_where(proxy)} refused CONNECT to {target} ({answer})"
    if status == 407:

        if asked and "basic" not in asked.lower():
            return (f"{head}: it signs in by NTLM or Kerberos, which sequence-ai does not speak - run a proxy on this "
                    f"machine that signs in for you (px, cntlm) and point {proxy.said} at it")
        return (f"{head}: it asks for a sign-in - put the user and password in its address, "
                f"{_variable(proxy, 'https')}=http://USER:PASSWORD@{proxy.shown.split('://', 1)[1]}")

    around = f"name {host} in NO_PROXY to go there directly" if host else _AROUND
    if status == 403 and port != 443:

        return (f"{head}: many company proxies let port 443 alone through - ask your network admin to allow CONNECT "
                f"to port {port}, or, where this network lets it out directly, {around}")
    if status == 403:
        return f"{head}: ask your network admin to let it through, or, where this network lets it out directly, {around}"
    if status >= 500:

        return f"{_where(proxy)} could not open a connection to {target} ({answer})"
    return head


def unreached(proxy: Proxy, why: Any) -> str:
    """What a proxy that could not be reached is told as."""
    return f"could not reach {_where(proxy)}: {why} - check its address, or {_unset(proxy)}"






_SOCKET_OPTIONS = "socket_options" in inspect.signature(httpx.HTTPTransport.__init__).parameters


def _made(make: Callable[..., Any], options: dict, proxy: Optional[Proxy]) -> Any:
    """A transport from `make` with `options`, through `proxy` where one is given (an httpx.Proxy: 0.24 takes no
    string)."""
    options = dict(options)
    if not _SOCKET_OPTIONS:
        options.pop("socket_options", None)
    return make(**options, **({"proxy": httpx.Proxy(proxy.url)} if proxy is not None else {}))


@functools.lru_cache(maxsize=None)
def _forgets() -> Callable[[], Any]:
    import ssl


    own = next(made for made in ssl.SSLContext.__mro__ if made.__module__ == "ssl")
    tls = own(ssl.PROTOCOL_TLS_CLIENT)
    tls.check_hostname = False
    return lambda: tls.wrap_bio(ssl.MemoryBIO(), ssl.MemoryBIO())


def _no_error_left() -> None:
    """What broke a TLS connection on this thread, forgotten: TLS begun on no socket, and dropped, clears it (3 us).
    WHY: Python up to 3.14.10 leaves it with the thread, whose next read that has to wait raises it, of whichever
    connection (python/cpython#158313). A robot's call to the platform would so close a good connection and say that its
    network did not reach it - time after time, while other threads keep one open for it to find. Whose connection broke
    makes no difference: the robot's own program has some on the same threads."""
    _forgets()()


def _target(url: httpx.URL) -> str:
    """What a request asked for, as said: its host and port."""
    return f"{url.host}:{url.port or (443 if url.scheme == 'https' else 80)}"


def _in_tls(exc: BaseException) -> bool:
    """Whether a connect error came from TLS inside a tunnel the proxy opened, not from reaching the proxy: httpcore
    says both as ConnectError, its start_tls() after the CONNECT's 200 mapping ssl.SSLError and OSError to it."""
    import ssl

    seen = exc
    while seen is not None:
        if isinstance(seen, ssl.SSLError):
            return True
        seen = seen.__cause__ or seen.__context__
    return False


def _said_as(proxy: Optional[Proxy], exc: Exception, url: httpx.URL) -> Optional[str]:
    """The sentence an httpx error through `proxy` is told as, or None where it is no proxy's to say - made directly, a
    failure to connect is said with this machine's own proxy settings beside it where they name one (_beside)."""
    if proxy is None:
        if not isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
            return None
        beside = _beside(url.host)
        if beside is None:
            return None
        failed = (f"no connection to {_target(url)} within the time allowed" if isinstance(exc, httpx.ConnectTimeout)
                  else f"could not connect to {_target(url)} ({exc})")
        return f"{failed}. {beside[:1].upper()}{beside[1:]}"
    if isinstance(exc, httpx.ProxyError):
        status, _, reason = str(exc).partition(" ")
        return refused(proxy, int(status), reason, _target(url), url.port or 443, host=url.host) \
            if status.isdigit() else f"{_where(proxy)}: {exc}"
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
        if _in_tls(exc):
            return (f"the TLS handshake with {url.host} through {_where(proxy)} failed ({exc}): a proxy that inspects "
                    "TLS shows a certificate of its own - point SSL_CERT_FILE at your company's CA bundle")
        return unreached(proxy, exc)
    return None


def _marked(exc: Exception, proxy: Optional[Proxy]) -> Exception:
    """`exc` marked as said by this module (`.through`, the proxy): whoever says a failed connection in its own words
    (seq.errors.transport_said) says this one as it is - it names the proxy and what to do."""
    exc.through = proxy or True
    return exc


class _Routed(httpx.BaseTransport):
    """A client's transport: each request through the proxy its URL's has (proxy_for), or directly - one transport for
    the direct requests and one for each proxy, made when first needed and kept, so connections are kept alive as
    one transport keeps them; a redirect to another host is a request of its own and finds its own way."""

    def __init__(self, make: Callable[..., Any], options: dict) -> None:
        self._make, self._options = make, options
        self._kept: Dict[Optional[str], Any] = {}
        self._lock = threading.Lock()

    def _for(self, proxy: Optional[Proxy]) -> Any:
        key = proxy.url if proxy is not None else None
        with self._lock:
            made = self._kept.get(key)
            if made is None:
                made = self._kept[key] = _made(self._make, self._options, proxy)
            return made

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        try:
            proxy = proxy_for(str(request.url))
        except ProxyFailed as exc:
            raise _marked(httpx.ProxyError(str(exc), request=request), exc.proxy) from None
        sent, at = request, request.extensions.get(DIAL)
        if at is not None and proxy is None:

            sent = httpx.Request(request.method, request.url.copy_with(host=at[0], port=at[1]), headers=request.headers,
                                 stream=request.stream,
                                 extensions={**request.extensions, "sni_hostname": request.url.host})
        _no_error_left()
        try:
            return self._for(proxy).handle_request(sent)
        except (httpx.ProxyError, httpx.ConnectError, httpx.ConnectTimeout) as exc:
            said = _said_as(proxy, exc, request.url)
            if said is None:
                raise
            raise _marked(type(exc)(said, request=request), proxy) from exc
        finally:
            _no_error_left()

    def close(self) -> None:
        with self._lock:
            kept, self._kept = list(self._kept.values()), {}
        for made in kept:
            made.close()


def transport(make: Optional[Callable[..., Any]] = None, **options: Any) -> httpx.BaseTransport:
    """A client's transport that finds each request's way by the module's rule: `options` httpx.HTTPTransport's
    (verify, limits, local_address, socket_options…), `make` what makes each underlying transport (httpx.HTTPTransport;
    network.bind's for a robot's interface). Given to a client, it stops httpx reading the proxy variables itself, so
    this rule is the only one."""
    return _Routed(make or httpx.HTTPTransport, options)



_OF_TRANSPORT = ("verify", "cert", "limits", "http1", "http2", "trust_env", "local_address", "socket_options")


def client(**kwargs: Any) -> httpx.Client:
    """An httpx.Client whose requests find their way by the module's rule: the arguments of httpx.Client, those of its
    transport (verify, limits…) handed to it. In place of httpx.get(), which reads the variables itself and takes no
    transport."""
    options = {k: kwargs.pop(k) for k in _OF_TRANSPORT if k in kwargs}
    return httpx.Client(transport=transport(**options), **kwargs)




def _open(host: str, port: int, timeout_s: float, bind: Optional[str]) -> socket.socket:
    """A TCP connection to `host`:`port`, by `bind`'s interface where one is given (worker_stream._connect_by)."""
    if bind is None:
        return socket.create_connection((host, port), timeout=timeout_s)
    from .worker_stream import _connect_by

    return _connect_by(bind, host, port, timeout_s)


def _authority(host: str, port: int) -> str:
    """host:port as a CONNECT names it: an IPv6 address in brackets, a name in its ASCII (IDNA) form."""
    if ":" in host:
        return f"[{host}]:{port}"
    try:
        host.encode("ascii")
    except UnicodeEncodeError:
        host = host.encode("idna").decode("ascii")
    return f"{host}:{port}"


def _answer(sock: socket.socket, deadline: float) -> Tuple[int, str, dict]:
    """The proxy's answer to CONNECT up to its blank line, read a byte at a time so that no byte after it - the
    tunnel's first, which TLS or a server speaking first sends - is taken from the socket: (status, reason, headers
    lowercased). Any HTTP/1.x status line, a reason or none."""
    got = bytearray()
    while not got.endswith(b"\r\n\r\n"):
        left = deadline - time.monotonic()
        if left <= 0:
            raise socket.timeout("the proxy did not answer CONNECT in time")
        sock.settimeout(left)
        byte = sock.recv(1)
        if not byte:
            raise ConnectionError("the proxy closed the connection before it answered CONNECT")
        got += byte
        if len(got) > _HEAD_MOST:
            raise ConnectionError("the proxy's answer to CONNECT is longer than any proxy's")
    first, *rest = bytes(got).decode("latin-1").split("\r\n")
    parts = first.split(None, 2)
    if len(parts) < 2 or not parts[0].startswith("HTTP/") or not parts[1].isdigit():
        raise ConnectionError(f"the proxy answered CONNECT with no HTTP status ({first[:60]!r})")
    headers = {}
    for line in rest:
        name, sep, value = line.partition(":")
        if sep:
            headers[name.strip().lower()] = value.strip()
    return int(parts[1]), (parts[2] if len(parts) > 2 else ""), headers


def _through(proxy: Proxy, host: str, port: int, deadline: float, bind: Optional[str]) -> Tuple[Any, int, str, dict]:
    """A connection to `proxy` and its answer to `CONNECT host:port` (with Host, as Envoy, nginx and HAProxy require,
    and the proxy's sign-in where its URL has one): (the socket, status, reason, headers) - the socket open where
    the answer was 2xx, closed otherwise. ProxyFailed where the proxy could not be reached or did not answer."""
    try:
        sock = _open(proxy.host, proxy.port, max(0.001, deadline - time.monotonic()), bind)
    except OSError as exc:
        raise ProxyFailed(unreached(proxy, exc), proxy) from exc
    try:
        asked = _authority(host, port)
        lines = [f"CONNECT {asked} HTTP/1.1", f"Host: {asked}"]
        if proxy.auth:
            lines.append(f"Proxy-Authorization: {proxy.auth}")
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
        status, reason, headers = _answer(sock, deadline)
    except ProxyFailed:
        sock.close()
        raise
    except OSError as exc:
        sock.close()
        raise ProxyFailed(f"{_where(proxy)} did not answer CONNECT: {exc}", proxy) from exc
    if not 200 <= status < 300:
        sock.close()
    return sock, status, reason, headers


def connect(host: str, port: int, timeout_s: float, *, scheme: str = "https", bind: Optional[str] = None,
            dial: Optional[Tuple[str, int]] = None) -> socket.socket:
    """A TCP connection to `host`:`port` - a robot's stream, a terminal, a tunnel - directly, or through the proxy its
    URL has (`scheme`'s): the socket, past the proxy's answer, for the caller's TLS and its own protocol, within
    `timeout_s` in all. What is said of it names its port alone, never its address (a worker's may name the machine
    it runs on). `bind`: the network interface the connection leaves by (network.bind). Anything the proxy refuses - a
    403 to a port other than 443 among them - or a proxy not reached raises ProxyFailed in words that say it and how to go
    around it (NO_PROXY); none is gone around. One made directly that fails raises as it failed, this machine's own proxy
    settings said once beside it where they name one (_beside). `dial`: the (address, port) one made directly is dialled
    at in place of `host`:`port`; that failing, nothing is said here, as its caller goes by `host` next."""
    deadline = time.monotonic() + timeout_s
    proxy = proxy_for(f"{scheme}://{_authority(host, port)}")
    if bind is not None and proxy is not None and _own(proxy.host):

        proxy = DIRECT
    if proxy is not None:
        sock, status, reason, headers = _through(proxy, host, port, deadline, bind)
        if 200 <= status < 300:
            sock.settimeout(timeout_s)
            return sock
        said = refused(proxy, status, reason, f"port {port}", port, headers.get("proxy-authenticate", ""))
        met = (f"{_where(proxy)} refused CONNECT ({f'{status} {reason}'.strip()}) - where this network lets it out "
               f"directly, {_AROUND}" if status == 403 else said.replace(f" to port {port}", ""))
        raise ProxyFailed(said, proxy, met)
    try:
        return _open(*(dial or (host, port)), max(0.001, deadline - time.monotonic()), bind)
    except OSError:
        beside = _beside(host) if dial is None else None
        if beside is not None:

            _say_once(("beside", beside), f"a connection made directly to port {port} failed. "
                                          f"{beside[:1].upper()}{beside[1:]}")
        raise


def route(url: str) -> str:
    """How a connection to `url` goes now, in words - `sequence doctor` and `sequence check` say it: "directly", or
    "through the proxy … (VAR)". Never raises: a proxy this package does not use is said as such."""
    try:
        proxy = proxy_for(url)
    except ProxyFailed as exc:
        return str(exc)
    if proxy is None:
        return "directly"
    return f"through {_where(proxy)}"
