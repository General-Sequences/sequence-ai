"""
A robot's requests to its own worker on one WebSocket (GET /stream): its observations' posts, its acts and its
episodes' ends, written in the order they were handed over - its acts ahead - and answered on the same connection. It
is the one way a robot's requests reach its worker: there is no other to fall back on.

In one sentence: as the robot connects, one TLS connection is opened to its worker and upgraded (GET /stream, the
robot's secret and session on it), the upgrade's answer saying what the worker takes (X-Seq-Act-Formats) → each request
goes in pieces of PIECE_BYTES at most, msgpack {"i": its number, "m", "p", "h" (its first), "b": a part of its body, "more": true (all but its last)},
written by the one thread that owns the socket - an act's ahead of any other but the piece being written, the rest in
the order handed over, and only while the connection's unsent bytes are few (TCP_NOTSENT_LOWAT), so a backlog waits
here, where what is not written yet can still be left out (observe_stream: a policy that reads the latest alone) → the
worker serves each as the HTTP request it carries and answers it in pieces {"i", "s", "h", "b", "more"} - an
observation post that went well, with nothing: every answer names the last it served of them (X-Seq-Stream-Through),
each post up to it taken → an answer is an httpx.Response to its caller (StreamRouted), and a post is done when taken
or answered (observe_stream, which waits for none).

WHY one way alone: a second way is a second thing to go wrong - a robot whose loop observed before its worker's first
answer would stay on connections of its own for good, and nothing would say so.
WHY one connection: with an act and the observations before it on connections of their own, the act often reaches the
worker first and waits - a session's first act about 4.5 round trips, an act seconds for a frame still on its way. On
one connection what the robot handed over first arrives first.
WHY one thread owns the socket: a TLS connection read on one thread and written on another at once is no use OpenSSL
promises; one thread reads whatever comes and writes what is queued, by select, and every other thread only queues and
waits.
WHY written here: the stream needs binary messages and pings, nothing else of WebSocket - no new dependency of the
robot's install for that.
WHY in pieces, an act's first: a camera frame of hundreds of KB on the one connection would hold every act behind it;
in pieces, an act waits for one at most.
WHY no answer to a post that went well: the tunnel in front of a worker holds a small piece of data back until the robot
acknowledged the one before it, so an act answered within a round trip of a post's answer would wait for that
acknowledgment.
"""
from __future__ import annotations

import base64
import functools
import hashlib
import math
import os
import selectors
import socket
import ssl
import struct
import sys
import threading
import time
import weakref
from collections import deque
from typing import Any, Callable, Iterator, NamedTuple, Optional, Tuple
from urllib.parse import urlsplit

import httpx

try:
    import fcntl
    import termios
except ImportError:
    pass

from . import compress as _compress
from . import msgpack_io as _msgpack
from . import own_server as _own
from . import proxy as _proxy
from .climb import PAUSE_KEPT_S, STILL_S, Climb
from .rid import HEADER as _RID_HEADER

PATH = "/stream"



AFTER = "seq.after"

AGAIN = "seq.again"

ENDS = "seq.ends"

ENDS_BY = "seq.ends_by"






AHEAD_BYTES = 0
_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


_NOTSENT_LOWAT = getattr(socket, "TCP_NOTSENT_LOWAT", {"darwin": 0x201, "linux": 25}.get(sys.platform))
_LOWAT_BYTES = 16 * 1024


_ONE_A_TURN = sys.platform == "darwin"

_SO_NWRITE = 0x1024


ROOM_BYTES = 64 * 1024

_WRITE_BYTES = 64 * 1024



PART_BYTES, SLOWEST_BPS = 8 * 1024, 16_000

_CARRIED_S = 10.0

_FEW_BYTES = 1024

_ASKS_S = 0.25


PIECE_BYTES = 16 * 1024







MEASURED_BYTES, MEASURED_MOST, ASKS_BYTES = (2 * 1024, 14 * 1024), 1024 * 1024, 256 * 1024




QUEUED_S = 0.1




SHUT = 0.2




MOST_HELD_BYTES = 64 << 20
MOST_ANSWERS_BEGUN = 1024


_OUTSIDE_S = 2.0

THROUGH_HEADER = "x-seq-stream-through"



FORMAT = "x-seq-stream/3"


_NOT_SENT = frozenset(("host", "connection", "content-length", "transfer-encoding", "accept-encoding", "authorization",
                       "x-seq-session", "user-agent", "keep-alive", "upgrade"))


class StreamClosed(Exception):
    """The stream ended: the worker closed it, the connection broke, or the robot's side closed it."""


class StreamRefused(StreamClosed):
    """The stream was not opened: something answered the upgrade with `status`, not 101 - its worker (401, 403: its
    secret; 404: built before it took one), or a proxy on the way that lets no WebSocket through."""

    def __init__(self, status: int, line: str) -> None:
        super().__init__(line)
        self.status = status


class Ended(Exception):
    """An act whose episode's end was queued on the stream first: it is not sent."""


class NotOpened(httpx.ConnectError):
    """The stream did not open, or not in time, and nothing says more of why than that the worker was not reached. Its
    message carries no secret (worker_link), so it may ride what the robot is told."""


class Unwritten(Exception):
    """A request that never left: given up before the stream wrote it, or the stream ended first - the worker never saw
    it, so it may go on the next stream."""



_XOR = tuple(bytes(b ^ k for b in range(256)) for k in range(256))


def _masked(data: bytes, mask: bytes) -> bytes:
    """`data` XORed with the 4-byte `mask` (RFC 6455 5.3): four bytes at a time by numpy where the robot's process has it
    imported already (a 16 KB piece in about 5 us), else each fourth byte at once by a translation table (about 50 us).
    Every byte the robot sends its worker goes through it, on the stream's one thread and holding the interpreter: as
    one integer, a 16 KB piece takes 150 us, a 100 KB camera frame 1 ms, which the act behind it waits for, and every
    other thread of the robot's with it."""
    n = len(data)
    if not n:
        return b""
    np = sys.modules.get("numpy")
    if np is not None:
        try:
            whole = n - n % 4
            out = (np.frombuffer(data, np.uint32, whole // 4) ^ np.frombuffer(mask, np.uint32)[0]).tobytes()
            return out + bytes(b ^ mask[k] for k, b in enumerate(data[whole:]))
        except Exception:
            pass
    out = bytearray(data)
    for k in range(4):
        out[k::4] = out[k::4].translate(_XOR[mask[k]])
    return bytes(out)


def client_frame(opcode: int, payload: bytes) -> bytes:
    """One whole client frame: FIN, `opcode`, masked as a client's must be - a robot's stream's, a terminal's
    (seq/terminal.py)."""
    n = len(payload)
    if n < 126:
        head = struct.pack(">BB", 0x80 | opcode, 0x80 | n)
    elif n < 1 << 16:
        head = struct.pack(">BBH", 0x80 | opcode, 0x80 | 126, n)
    else:
        head = struct.pack(">BBQ", 0x80 | opcode, 0x80 | 127, n)
    mask = os.urandom(4)
    return head + mask + _masked(payload, mask)




STOPS_AT = ("connection.start_tls.started", "connection.upgrade.started")


def open_stream(base_url: str, context: ssl.SSLContext, headers: dict, *, timeout_s: float,
                options: Optional[list] = None, quiet_s: Optional[float] = None,
                on_quiet: Optional[Callable[[], None]] = None, path: str = PATH,
                on_push: Optional[Callable[[dict], None]] = None,
                on_end: Optional[Callable[[str], None]] = None, trace: Any = None,
                bind: Optional[str] = None) -> "WorkerStream":
    """Open the stream to the worker at `base_url`: its TCP connect with `options` (the worker transport's keepalive and
    BBR) and TCP_NOTSENT_LOWAT, its TLS handshake checked by `context`, then the upgrade - GET `path` (/stream, or a
    recorder's) with `headers` (the robot's secret, its session). StreamRefused when something answers it with
    anything but 101, StreamClosed when no answer came or it does not accept the key, and what the connect or handshake
    raised. `quiet_s`/`on_quiet`: its watch for a line gone silent; `on_push`/`on_end`: what the worker pushes and the
    stream's end (WorkerStream). `trace`: told as its TCP connect and TLS handshake begin and end, by httpcore's names
    (worker_transport._ConnectionTrace), and as its upgrade is to be sent; what it raises ends the opening there
    (STOPS_AT). `bind`: the network interface its connection leaves by (open_websocket). A rented GPU's is dialled where
    its port is outside, where its server answers there (own_server.way) - at its name where no stream opens there,
    which is then all that is said of it."""
    until, opened = time.monotonic() + timeout_s, None
    token = {name: value for name, value in headers.items() if name == "Authorization"}
    at = _own.way(base_url, token, context if context is not None else True, timeout_s)
    if at is not None:
        within_s = min(_OUTSIDE_S, (until - time.monotonic()) / 2)
        try:
            opened = open_websocket(base_url, context, headers, timeout_s=within_s, path=path, options=options,
                                    trace=trace, bind=bind, dial=at)
        except Exception:
            at = None
    if opened is None:
        opened = open_websocket(base_url, context, headers, timeout_s=max(0.001, until - time.monotonic()), path=path,
                                options=options, trace=trace, bind=bind)
    sock, answered, rest = opened
    try:
        stream = WorkerStream(sock, answered, rest, quiet_s=quiet_s, on_quiet=on_quiet, on_push=on_push, on_end=on_end)
    except BaseException:
        sock.close()
        raise
    stream.dialled = at
    return stream


def open_websocket(base_url: str, context: Optional[ssl.SSLContext], headers: dict, *, timeout_s: float, path: str,
                   options: Optional[list] = None, trace: Any = None, bind: Optional[str] = None,
                   dial: Optional[Tuple[str, int]] = None) -> tuple[socket.socket, dict, bytes]:
    """One TLS connection to the machine at `base_url`, upgraded to a WebSocket at GET `path` (with its query) - a robot's
    stream (open_stream), a terminal (seq/terminal.py): its socket, the upgrade's answer's headers lowercased, and what
    came after them. Raised as open_stream says, within `timeout_s` in all. `context` None: a plain TCP connection (port
    80 unless the URL names one) - a policy server of the robot's own at an http:// address. `bind`: the network
    interface its connection leaves by, whatever this machine's default route (network.bind) - one of a robot's uplinks
    (lines_stream). Its TCP connection goes through the proxy the address has where one does (proxy.connect), which
    raises proxy.ProxyFailed, in words that say why, where that proxy does not make it. `dial`: the (address, port) one
    made directly is dialled at in place of the address's own (own_server.way)."""
    def told(event: str, **info: Any) -> None:
        if trace is not None:
            trace(event, info)

    parts = urlsplit(base_url)
    host, port = parts.hostname or "", parts.port or (443 if context is not None else 80)
    deadline = time.monotonic() + timeout_s
    told("connection.connect_tcp.started")


    raw = _proxy.connect(host, port, timeout_s, scheme="https" if context is not None else "http", bind=bind, dial=dial)
    told("connection.connect_tcp.complete", fd=raw.fileno())
    try:
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for option in (options or ()):
            try:
                raw.setsockopt(*option)
            except OSError:
                pass
        if _NOTSENT_LOWAT is not None:
            try:
                raw.setsockopt(socket.IPPROTO_TCP, _NOTSENT_LOWAT, _LOWAT_BYTES)
            except OSError:
                pass
        if context is not None:
            told("connection.start_tls.started")
            sock = context.wrap_socket(raw, server_hostname=host)
            told("connection.start_tls.complete")
        else:
            sock = raw
    except BaseException:
        raw.close()
        raise
    try:
        key = base64.b64encode(os.urandom(16)).decode()
        said = {str(k).lower(): str(v) for k, v in headers.items()}
        lines = [f"GET {path} HTTP/1.1", f"Host: {said.pop('host', f'{host}:{port}')}", "Upgrade: websocket",
                 "Connection: Upgrade", f"Sec-WebSocket-Key: {key}", "Sec-WebSocket-Version: 13",
                 *(f"{k}: {v}" for k, v in said.items() if k not in ("connection", "upgrade", "content-type"))]
        told("connection.upgrade.started")
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))
        got = bytearray()
        while b"\r\n\r\n" not in got:
            sock.settimeout(max(0.001, deadline - time.monotonic()))
            chunk = sock.recv(4096)
            if not chunk or len(got) > 64 * 1024:
                raise StreamClosed("the worker closed the connection before it answered the stream's opening")
            got += chunk
        head, _, rest = bytes(got).partition(b"\r\n\r\n")
        status_line, *header_lines = head.decode("latin-1").split("\r\n")
        answered = {}
        for line in header_lines:
            name, _, value = line.partition(":")
            answered[name.strip().lower()] = value.strip()
        status = status_line.split(" ", 2)[1] if len(status_line.split(" ")) > 1 else ""
        accept = base64.b64encode(hashlib.sha1(key.encode() + _GUID).digest()).decode()
        if status != "101":
            raise StreamRefused(int(status) if status.isdigit() else 0, status_line.strip()[:80])
        if answered.get("sec-websocket-accept") != accept:
            raise StreamClosed(f"the worker did not open the stream ({status_line.strip()[:80]})")
        return sock, answered, rest
    except BaseException:
        sock.close()
        raise


def _connect_by(interface: str, host: str, port: int, timeout_s: float) -> socket.socket:
    """A TCP connection to `host`:`port` that leaves by `interface`: each socket bound to it before it connects, since a
    connection's route is chosen as it connects. OSError naming the interface when no address of `host` answered by
    it."""
    from ..network import bind as _bind

    failed: list = []
    for family, kind, proto, _, address in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
        sock = socket.socket(family, kind, proto)
        try:
            for option in _bind.options(interface, family):
                sock.setsockopt(*option)
            sock.settimeout(timeout_s)
            sock.connect(address)
            return sock
        except OSError as error:
            sock.close()
            failed.append(error)
    last = failed[-1] if failed else OSError(f"no address for {host}")
    try:
        if isinstance(last, socket.timeout):
            raise last
        raise OSError(f"{last} (connecting to {host}:{port} by {interface})") from last
    finally:
        del failed, last


def read_frames(buf: bytearray, most: Optional[int] = None) -> Iterator[tuple[int, int, bytes]]:
    """Each whole frame at the front of `buf`, taken out of it as it is read: (its FIN bit, its opcode, its payload) - a
    server's frames come unmasked; one that is masked, unmasked. What is left is a frame not all here yet. `most`: a
    frame that says it is larger ends the stream (StreamClosed) before its bytes are waited for; None, no bound."""
    while len(buf) >= 2:
        first, second = buf[0], buf[1]
        n, at = second & 0x7F, 2
        if n == 126:
            if len(buf) < 4:
                return
            n, at = struct.unpack(">H", bytes(buf[2:4]))[0], 4
        elif n == 127:
            if len(buf) < 10:
                return
            n, at = struct.unpack(">Q", bytes(buf[2:10]))[0], 10
        if most is not None and n > most:
            raise StreamClosed(f"the worker sent a frame of {n:,} bytes, more than a stream holds ({most:,})")
        mask = b""
        if second & 0x80:
            if len(buf) < at + 4:
                return
            mask, at = bytes(buf[at:at + 4]), at + 4
        if len(buf) < at + n:
            return
        payload = bytes(buf[at:at + n])
        del buf[:at + n]
        yield first & 0x80, first & 0x0F, (_masked(payload, mask) if mask else payload)


class _Pending:
    """One request on the stream: begun, written (sent), answered or counted taken (done), or failed. `control`: an act,
    ahead of everything else; `silent`: an observation post, answered only when it went wrong - counted taken once an
    answer names it served (X-Seq-Stream-Through). `on_done(pending)` is called once it is done, from the stream's own
    thread."""

    __slots__ = ("number", "trace", "control", "silent", "on_done", "sent", "done", "begun", "taken", "dropped",
                 "answer", "error", "queued_at", "began_at", "sent_at", "upto", "measured", "small", "put", "asks", "copy",
                 "of", "first", "by")

    def __init__(self, number: int, trace: Any, control: bool, silent: bool,
                 on_done: Optional[Callable[["_Pending"], None]]) -> None:
        self.number, self.trace, self.control, self.silent, self.on_done = number, trace, control, silent, on_done
        self.sent, self.done = threading.Event(), threading.Event()
        self.begun = False
        self.taken = False
        self.dropped = False
        self.answer: Optional[tuple[int, list, bytes]] = None
        self.error: Optional[BaseException] = None
        self.queued_at = time.monotonic()
        self.began_at: Optional[float] = None
        self.sent_at: Optional[float] = None
        self.upto = 0
        self.measured = False
        self.small = MEASURED_MOST
        self.put = 0


        self.asks: Optional[tuple] = None
        self.copy: Optional["_Pending"] = None
        self.of: Optional["WorkerStream"] = None
        self.first: Optional["_Pending"] = None
        self.by: Optional["WorkerStream"] = None

    def _event(self, phase: str) -> None:
        if self.trace is not None:
            try:
                self.trace(f"http11.send_request_headers.{phase}", {})
            except Exception:
                pass

    def _finish(self) -> None:
        self.asks = self.copy = None
        self.done.set()
        if self.on_done is not None:
            try:
                self.on_done(self)
            except Exception:
                pass


def named(said: dict, name: str) -> bool:
    """Whether a server named `name` in X-Seq-Act-Formats among its opening's headers, `said` (WorkerStream.said)."""
    return name in (part.strip().lower() for part in (said.get("x-seq-act-formats") or "").split(","))


def _refuse_untaken(stream: Any, body: bytes) -> None:
    """StreamClosed for a post that holds pictures' differences (compress.Diffed) on a stream whose server did not say
    it turns them back: the one it was made for is gone, and it goes again, made for this one, as after any that
    ended."""
    if isinstance(body, _compress.Diffed) and not stream.takes(_compress.DIFF_FORMAT):
        raise StreamClosed("the server this post was made for is not the one the stream is open to")


class _Socket:
    """What httpcore's network stream answers for the connection's socket (worker_transport._congestion_of)."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock

    def get_extra_info(self, name: str) -> Any:
        return self._sock if name == "socket" else None


def _kernel_holds(sock: socket.socket) -> int:
    """The bytes written on `sock` that the other end has not said it has: 0 where the system does not tell."""
    try:
        if sys.platform == "darwin":
            return sock.getsockopt(socket.SOL_SOCKET, _SO_NWRITE)
        return struct.unpack("i", fcntl.ioctl(sock.fileno(), termios.TIOCOUTQ, bytes(4)))[0]
    except (NameError, AttributeError, OSError, ValueError):
        return 0


def unsaid(fd: int) -> int:
    """_kernel_holds of the connection `fd` is, one still opening: 0 where that ended."""
    try:
        with socket.socket(fileno=os.dup(fd)) as sock:
            return _kernel_holds(sock)
    except OSError:
        return 0


class _Told(NamedTuple):
    """What this machine's kernel says of a connection, 0 for each it does not tell: Linux tells all of it, one from
    before 4.18 not `came`, from before 4.10 none of the three before `segment`; macOS the first and the last four."""
    trip_us: int = 0
    least_us: int = 0
    takes: int = 0
    busy_us: int = 0
    shut_us: int = 0
    segment: int = 0
    flying: int = 0
    behind: int = 0
    came: int = 0
    shut: bool = False



    held: str = ""
    room: int = 0
    has: int = 0



_TCP_CONNECTION_INFO = 0x106


def _tcp_info(sock: socket.socket) -> _Told:
    mac = sys.platform == "darwin"
    if not mac and sys.platform != "linux":
        return _Told()
    try:
        said = sock.getsockopt(socket.IPPROTO_TCP, _TCP_CONNECTION_INFO if mac else socket.TCP_INFO, 256)
    except OSError:
        return _Told()

    def at(byte: int, kind: str = "I") -> int:
        return struct.unpack_from("=" + kind, said, byte)[0] if len(said) >= byte + struct.calcsize(kind) else 0

    if mac:
        takes, room, has = at(24), at(28), at(32)
        return _Told(at(44) * 1000, shut=room < at(16), room=room, has=has,
                     held="" if has < min(takes, room) / 2 else "line" if takes < room else "end")
    least = at(148)
    of_time = [at(byte, "Q") for byte in (160, 168, 176)] if len(said) >= 184 else (0, 0, 0)
    return _Told(at(68), least if least < 0xFFFFFFFF else 0, *of_time, at(16), at(24), at(28), at(192))



_RECORD_BYTES = 16 * 1024


def _record_adds(sock: Any) -> int:
    """The bytes TLS adds to each record that `sock` writes, 0 without TLS: its header, its seal, and what version 1.2
    sends of its nonce or 1.3 of its kind."""
    version = sock.version() if isinstance(sock, ssl.SSLSocket) else None
    if version == "TLSv1.3":
        return 5 + 1 + 16
    if version == "TLSv1.2":
        return 5 + 16 + (0 if "CHACHA20" in (sock.cipher() or ("",))[0] else 8)
    return 0


def trip_of(fd: int) -> float:
    """How long a round trip takes on the connection `fd` is, one still opening, as its system takes it by its TCP connect -
    held by a line that was out, or not. 0 where that ended, or its system does not tell."""
    try:
        with socket.socket(fileno=os.dup(fd)) as sock:
            return _tcp_info(sock).trip_us / 1e6
    except OSError:
        return 0.0


def _delivered(sock: socket.socket, passed: int) -> int:
    """The segments sent on `sock` that the other end has said it has, those behind a lost one too, which _kernel_holds
    counts as held until that one comes: 0 where the kernel does not tell, on macOS. An older Linux tells of those behind
    a lost one alone, here with the ones of the `passed` bytes that all came."""
    told = _tcp_info(sock)
    return told.came or (passed // told.segment + told.behind if told.segment else 0)


class WorkerStream:
    """One open stream (module docstring): requests in, answers out, one thread on the socket. `quiet_s`/`on_quiet`: the
    stream's watch for a line gone silent - `on_quiet()` is called once, on a thread of its own, when no act's answer
    came for `quiet_s` (from the opening, or the last act's answer), and again only after another came. `on_push`: each
    whole message the worker pushes, {"t": ...} (a recorder's records: network/record.py, _core/recorder.py),
    called on the stream's own thread - it must not wait; `on_end(why)`: once, as the stream ends."""


    dialled: Optional[Tuple[str, int]] = None


    left = False

    timed_at = -math.inf

    def __init__(self, sock: socket.socket, said: dict, rest: bytes = b"", *, quiet_s: Optional[float] = None,
                 on_quiet: Optional[Callable[[], None]] = None, on_push: Optional[Callable[[dict], None]] = None,
                 on_end: Optional[Callable[[str], None]] = None) -> None:

        self.said = said
        self._sock = sock
        self._lock = threading.Lock()
        self._room = threading.Condition(self._lock)
        self._frames: deque = deque()
        self._pong_due: Optional[bytes] = None
        self._control: deque = deque()
        self._acts: dict[str, Climb] = {}
        self._bulk: deque = deque()
        self._last_bulk: dict = {}
        self._ended: deque = deque(maxlen=64)
        self._out_bytes = 0
        self._sent_bytes = 0
        self._sent_last = (0, 0.0)
        self._buf = memoryview(b"")
        self._marks: deque = deque()
        self._buf_sent = 0
        self._waiting: dict[int, _Pending] = {}
        self._answers: dict[int, list] = {}
        self._next = 1
        self._closed: Optional[str] = None
        self._in = bytearray(rest)
        self._parts: list = []

        self._read_wants_write = False
        self.opened_at = self.last_sent = time.monotonic()




        self._heard = self.last_sent
        self._pinged, self._ping_s, self.answers_pings = None, 0.0, False
        self._least = math.inf
        self._took, self._no_room, self._held, self._passed = self.last_sent, False, 0, 0
        self._pause_s, self._paused_at, self._spared_at = 0.0, 0.0, -math.inf



        self._wrote = self._pings = 0
        self._questions: list[_Pending] = []
        self._came: deque = deque([(self.last_sent, 0)])
        self._since, self._asked = self.last_sent, 0
        self._rates: deque = deque(maxlen=2)


        self._put, self._record, self._count = 0, _record_adds(sock), threading.Lock()


        self._held_at, self._held_s, self._widest = 0.0, (0.0, 0.0, 0.0), 0
        self._before: deque = deque(maxlen=1024)
        self._took_to = 0.0




        self.measures = True
        self._measured_from, self._measured_to = (self.last_sent, 0), 0
        self._measured_info = _Told()
        self.brought: list = []
        self._quiet_s, self._on_quiet = quiet_s, on_quiet
        self._on_push, self._on_end = on_push, on_end
        self._last_control, self._quiet_said = time.monotonic(), False
        self._net = _Socket(sock)
        self._wake_r, self._wake_w = socket.socketpair()
        self._wake_r.setblocking(False)
        self._wake_w.setblocking(False)
        self._thread = threading.Thread(target=self._run, daemon=True, name="seq-stream")
        self._thread.start()

    @property
    def alive(self) -> bool:
        return self._closed is None

    @property
    def why_closed(self) -> Optional[str]:
        return self._closed

    def takes(self, name: str) -> bool:
        """Whether its server named `name` as the stream opened (named): the one that reads what goes on it, whatever
        server answers elsewhere."""
        return named(self.said, name)

    def submit(self, method: str, path: str, headers: list, body: bytes, trace: Any = None, *, control: bool = False,
               silent: bool = False, on_done: Optional[Callable[[_Pending], None]] = None, key: Optional[str] = None,
               after: Optional[str] = None, ends: Optional[str] = None,
               again: Optional[Callable[[], bytes]] = None, question: bool = False) -> _Pending:
        """Queue one request behind every one handed over before it - an act (`control`) behind the acts alone, and
        the requests queued before it under `after` (its episode's observation posts, each queued under its `key`) -
        and never wait. `ends`: the episode it is the end of, no act of which is queued behind it (Ended): between an
        act's last look at its episode and here, another thread may have ended it. StreamClosed once the stream ended,
        and for a post made for another server than its own (_refuse_untaken). `again` makes `body` once more, for
        another stream (hands_over): once written, `body` is held here no longer, up to 16 MB of pictures that its robot
        keeps too. `question`: a ping goes right behind it, and it is kept till it is answered, however late
        (asked_there)."""
        _refuse_untaken(self, body)
        asks = method, path, headers, again or body, silent, control, key, after, ends
        body = memoryview(body if isinstance(body, bytes) else bytes(body))
        head = {"m": method, "p": path, "h": headers}
        with self._lock:
            if self._closed is not None:
                raise StreamClosed(self._closed)
            if after is not None and after in self._ended:
                raise Ended()
            if ends is not None:
                self._ended.append(ends)
            pending = _Pending(self._next, trace, control, silent, on_done)
            pending.asks = asks
            self._next += 1
            self._waiting[pending.number] = pending
            if question:
                self._questions = [q for q in self._questions if not q.done.is_set()] + [pending]
            if control:
                self._control.append([pending, head, body, 0, self._last_bulk.get(after) if after else None])
                rid = next((v for k, v in headers if k.lower() == _RID_HEADER.lower()), None) if path == "/act" else None
                if rid is not None:
                    self._acts = {r: climb for r, climb in self._acts.items() if not climb.done()}
                    climb = self._acts.get(rid) or self._acts.setdefault(rid, Climb(self))
                    climb.pending = climb.pending or pending
            else:
                self._bulk.append([pending, head, body, 0, key])
                self._out_bytes += len(body)
                if silent and body:
                    pending.measured, self.measures = self.measures, False
                if key is not None:
                    self._last_bulk[key] = pending
        self._wake()
        return pending

    def drop(self, pending: _Pending) -> None:
        """`pending` is never written, where the stream has not begun it, and what is behind it has its room."""
        with self._lock:
            if not pending.begun and self._waiting.pop(pending.number, None) is not None:
                pending.dropped = True
                self._out_bytes -= sum(len(entry[2]) for entry in self._bulk if entry[0] is pending)
                self._bulk = deque(entry for entry in self._bulk if entry[0] is not pending)
                self._room.notify_all()

    def answer(self, pending: _Pending, *, write_s: float, read_s: Optional[float],
               ends_by: Optional[float] = None) -> tuple[int, list, bytes]:
        """The answer to `pending`: (status, headers, body). Unwritten when it was not begun within `write_s` - then it
        is never written, but where it is a question, which says something however late (asked_there) - or the stream
        ended before it was; StreamClosed when the stream ended after it was written; TimeoutError when, written, it was
        not answered within `read_s` (None: as long as it takes)."""
        if ends_by is not None:
            write_s = min(write_s, ends_by - time.monotonic())
        if not pending.sent.wait(max(0.0, write_s)):
            with self._lock:
                if not pending.begun:
                    if pending not in self._questions:
                        pending.dropped = True
                        self._waiting.pop(pending.number, None)
                    raise Unwritten("the stream did not write it in time")
            pending.sent.wait(read_s if ends_by is None else max(0.0, ends_by - time.monotonic()))
        if pending.error is not None and not pending.begun:
            raise Unwritten(str(pending.error))
        if not pending.done.wait(read_s if ends_by is None else max(0.0, ends_by - time.monotonic())):
            with self._lock:
                if pending not in self._questions:
                    self._waiting.pop(pending.number, None)
            raise TimeoutError("no answer in time")
        if pending.error is not None:
            raise pending.error
        assert pending.answer is not None
        return pending.answer

    def room(self, timeout_s: float = 0.0) -> bool:
        """Whether the backlog not yet written is under ROOM_BYTES - waited for up to `timeout_s`; True once the stream
        ended, so a caller waiting on it goes on to meet that."""
        end = time.monotonic() + timeout_s
        with self._room:
            while self._closed is None and self._out_bytes >= ROOM_BYTES:
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self._room.wait(left)
            return True

    def unwritten_since(self) -> Optional[float]:
        """When the oldest request not yet written whole was queued, the acts' aside: None where each is (video_line)."""
        with self._lock:
            placed = [p for _, p, _, _ in tuple(self._marks) if p is not None and not p.control]
            return placed[0].queued_at if placed else next(
                (entry[0].queued_at for entry in self._bulk if not entry[0].dropped), None)

    def unsaid_s(self) -> float:
        """How long the oldest observation post on its way has waited for its worker to say it took it: 0 for none."""
        with self._lock:
            oldest = next((p.queued_at for p in self._waiting.values() if p.silent), None)
        return time.monotonic() - oldest if oldest is not None else 0.0

    def act_there_s(self, made: float) -> float:
        """How long its worker has had the act that waits for its answer here, and the observation that one goes on,
        `made` then - in the first post queued since, which the act may go ahead of: of the last _CARRIED_S, as its
        answers and pongs said it. 0.0: it has not both, as far as it said."""
        with self._lock:
            needs = [p for p in self._waiting.values() if p.control][:1] or [None]
            if self._took_to < made:
                needs += [p for p in self._waiting.values() if p.silent and p.queued_at >= made][:1] or [None]
            if any(p is None or p.sent_at is None for p in needs):
                return 0.0
            upto = max(p.upto for p in needs)
            at = next((at for at, had in self._came if had >= upto), None)
        return 0.0 if at is None else time.monotonic() - at

    def unwritten(self) -> tuple[int, int, float]:
        """What is left to write of the requests queued, the acts' aside, in bytes; and how many its socket had taken as
        it took the last piece of them, and when (video_line)."""
        with self._lock:
            return (self._out_bytes, *self._sent_last)

    def hands_over(self, other: "WorkerStream", went: Callable[[], None], there: Optional[_Pending] = None,
                   past: tuple = (), begins: tuple = ()) -> None:
        """Each request here not answered yet goes on `other` too, in the order they came, and is ended by the first
        answer to it, on either: none is lost with this stream, nor made again by who made it. `went` is called once all
        of them are there, and before one more is queued here: it makes `other` the robot's stream. `there`: an act its
        worker says it has. What was written here before that is there with it, a stream's bytes coming in their order:
        it goes on no other, and is taken as the act is answered.
        What `other` does not take (_refuse_untaken) stays this stream's alone, as a question of it does, and as what is
        of an episode in `past`: its worker was told on `other` that it is over, and would begin it again.
        `begins`: what the first post of each episode there says besides, in headers."""
        with self._lock:
            with_it = frozenset() if there is None else frozenset(
                n for n, p in self._waiting.items() if p.silent and p.sent.is_set() and p.upto <= there.upto)
        last, begun = 0, set()
        while True:
            with self._lock:
                more = sorted(n for n in self._waiting if n > last)
                if not more:
                    went()
                    return
                requests = [self._waiting[n] for n in more]
            for first in requests:
                last, asks = first.number, first.asks
                if asks is None or asks[1].startswith("/ping") or first.of is other or last in with_it:
                    continue
                method, path, headers, body, silent, control, key, after, ends = asks
                if key in past or after in past:
                    continue
                if begins and silent and key not in begun:
                    begun.add(key)
                    headers = [*headers, *(h for h in begins if h not in headers)]
                again = body if callable(body) else None
                ended = functools.partial(self._ended_there, first, other, with_it if first is there else ())
                try:
                    copy = other.submit(method, path, headers, again() if again is not None else body, control=control,
                                        silent=silent, key=key, after=after, ends=ends, again=again)
                except (StreamClosed, Ended):
                    continue
                copy.of, copy.first, first.copy = self, first, copy
                copy.on_done = ended
                if copy.done.is_set():
                    ended(copy)

    def _ended_there(self, first: _Pending, other: "WorkerStream", with_it: Any, copy: _Pending) -> None:
        """`copy`, the request of `first` handed over to `other`, ended there: so is `first`, but where `other` closed
        before it was answered and this stream is open yet. `with_it`: the numbers of what its worker had with it."""
        with self._lock:
            if copy.error is not None and self._closed is None or self._waiting.pop(first.number, None) is None:
                return
            taken = [self._waiting.pop(n) for n in sorted(with_it) if copy.error is None and n in self._waiting]
        first.answer, first.error, first.begun = copy.answer, copy.error, first.begun or copy.begun
        first.by = other if copy.error is None else None
        first.sent.set()
        first._finish()
        for post in taken:
            post._finish()

    def expects_act(self, rid: str) -> None:
        """The act of request id `rid` waits for the observations before it to be queued here: on its way from now on
        (climb), behind what already is."""
        with self._lock:
            self._acts[rid] = Climb(self)

    def climb(self, rid: Optional[str]) -> Optional[Climb]:
        """The act of request id `rid` on its way here: None for one this stream was not given."""
        return self._acts.get(rid) if rid is not None else None

    def forgets_act(self, rid: str) -> None:
        with self._lock:
            self._acts.pop(rid, None)

    def holds(self) -> bool:
        """Whether the line has any of what was put on it here still to pass on."""
        with self._count:
            return _kernel_holds(self._sock) > 0

    def full(self) -> bool:
        """Whether the other end said that it has all that was sent it: what waits here waits for room there, at a proxy
        that lost its worker or that brings it on slowly - it has room again for a good part at once, seconds apart: 256 KB
        every 4.5 s, one on macOS on a line of 56 KB/s. Not where nothing waits: a robot takes seconds over a picture."""
        told = _tcp_info(self._sock)
        return (told.shut or told.segment > 0 and not told.flying) and self.holds()

    def paused(self, s: float) -> None:
        """Its line passed more on after `s` seconds of none."""
        now = time.monotonic()
        if s >= self._pause_s or now - self._paused_at > PAUSE_KEPT_S:
            self._pause_s, self._paused_at = s, now

    def pauses_s(self) -> float:
        """The longest pause of its line within PAUSE_KEPT_S after which it went on, whatever act looked: 0 with none seen."""
        return self._pause_s if time.monotonic() - self._paused_at <= PAUSE_KEPT_S else 0.0

    def went_on(self) -> None:
        """Another connection was opened beside it as it paused, for nothing: it went on. What it does next is no news for
        PAUSE_KEPT_S (Climb.still)."""
        self._spared_at = time.monotonic()

    def spared(self) -> bool:
        return time.monotonic() - self._spared_at <= PAUSE_KEPT_S

    def to_bring(self) -> int:
        """The bytes queued here that its line has yet to pass on."""
        with self._lock:
            unwritten = self._out_bytes + len(self._buf)
        with self._count:
            return unwritten + _kernel_holds(self._sock)

    def to_come(self, upto: Optional[int] = None) -> int:
        """The bytes handed over here that are not with its worker, as far as that said: what another connection would
        have to bring from the first. Of the first `upto` written here alone, with that."""
        with self._lock:
            queued = self._out_bytes + len(self._buf) + self._wrote if upto is None else upto
            return max(0, queued - self._came[-1][1])

    def went(self, since: float) -> float:
        """The bytes a second that came there `since` then, as far as it was heard to have them. 0 with fewer than PART_BYTES
        of them: a question's, there at once, say how far its worker is and nothing of how fast a picture goes."""
        with self._lock:
            return self._since_then(since)[0]

    def _since_then(self, since: float) -> tuple[float, float, int]:
        """(went(since), when more last came, and how many bytes had come by `since`). Under self._lock."""
        (last, came), had = self._came[-1], next(
            (upto for at, upto in reversed(self._came) if at <= since), self._came[0][1])
        return (came - had) / (last - since) if came - had >= PART_BYTES else 0.0, last, had

    def pace(self, since: float) -> float:
        """The bytes a second that came there `since` then (went): it may have been a quick line before. At most what goes
        before a ping that is STILL_S past its time, by now. 0 where neither says so."""
        due, now = self.silent_s() >= STILL_S, time.monotonic()
        with self._lock:
            went, _, had = self._since_then(since)
            asked = self._before[0][1] - had if due and self._before else 0
        return min((bps for bps in (went, asked / max(1e-3, now - since)) if bps > 0.0), default=0.0)

    def most(self, since: float) -> float:
        """The bytes a second that come there `since` then, at most: as far as it was heard to have them, or what goes
        before the next ping, by now. What came seconds ago says nothing of what a slow line brought since: the pings of
        a large post are twice as far apart each time (_asks_behind)."""
        now = time.monotonic()
        with self._lock:
            went, last, had = self._since_then(since)
            before = self._before[0][1] if self._before else self._wrote + len(self._buf)
        return went if went and last - since >= now - last else max(went, (before - had) / max(1e-3, now - since))

    def loaded(self) -> bool:
        """Whether those are PART_BYTES or more. WHY not how long they take: what the line carried till now says nothing
        of one that slowed down just now."""
        return self.to_come() >= PART_BYTES

    def passed_on(self) -> int:
        """The bytes put on the line here that it has brought to its other end, as the system says."""
        with self._count:
            return self._put - _kernel_holds(self._sock)

    def line_has(self) -> Optional[tuple]:
        """How much the line has yet to bring (to_bring), how much it brought (passed_on), and, in seconds, for how long
        there was some to bring - on macOS by both of _holds_now's counts -, for how long of that the other end had no
        room for more - both since the stream opened on Linux, and on macOS since this was first asked -, and what a
        round trip takes now. None where the kernel does not tell."""
        told = _tcp_info(self._sock)
        *busy_s, shut_s = told.busy_us / 1e6, told.shut_us / 1e6
        if sys.platform == "darwin":
            with self._count:
                *busy_s, shut_s = self._holds_now()
        return (self.to_bring(), self.passed_on(), busy_s, shut_s, told.trip_us / 1e6) if busy_s[0] else None

    def _holds_now(self) -> tuple:
        """macOS: the time since the last look, counted by what is so now (under self._count): as busy while the socket
        has half a window or more to bring, and, a second count, while it has any, as Linux counts it; and as held up by
        the other end only where as much is on its way as that has room for, and it has half the room it ever had, or
        less: it has bytes there that it did not read.
        WHY two (VideoLine.backlog_words): a slow line's socket has less than half of a wide window now and then, and by
        the first alone one of 5.5 MB/s was one of 12. By the second alone a quick line that stalled for a second is a
        slow one for a moment, and its robot is refused what it was not before.
        WHY not wherever as much is on its way as it has room for: so it is on any line whose own buffers take that
        much, to an end that reads all of it at once. A line of 7 MB/s, its round trip 30 ms, then 280 under a camera of
        twice that, was measured never, and a robot's first act waited for half a minute."""
        now, told, (busy_s, any_s, shut_s) = time.monotonic(), _tcp_info(self._sock), self._held_s
        took, self._widest = now - (self._held_at or now), max(self._widest, told.room)
        shut = told.held == "end" and told.room <= self._widest / 2
        self._held_at = now
        self._held_s = busy_s + took * bool(told.held), any_s + took * bool(told.has), shut_s + took * shut
        return self._held_s

    def delivered(self) -> int:
        """The segments its other end has said it has (_delivered)."""
        return _delivered(self._sock, self.passed_on())

    def ping(self) -> None:
        """A ping, ahead of what waits (keep-warm, worker_transport._keep_warm); answered by the worker's WebSocket
        itself, its number with it. Nothing once the stream ended, nor while one waits."""
        with self._lock:
            if self._closed is not None:
                return
            self._pinged = self._pinged or time.monotonic()
            if self._frames:
                return
            self._frames.append(self._ping_behind(self._wrote + len(self._buf)))
        self._wake()

    def _ping_behind(self, upto: int) -> bytes:
        """The next ping, behind the first `upto` bytes written here: one of a stream whose worker answered one before is
        due an answer (silent_s). Under self._lock."""
        now = time.monotonic()
        self._pings, self._asked = self._pings + 1, upto
        if self.answers_pings:
            self._pinged = self._pinged or now
        self._before.append((self._pings, upto, now))
        return client_frame(0x9, struct.pack(">Q", self._pings))

    def _asks_behind(self, upto: int) -> bool:
        """Whether a ping goes behind the first `upto` bytes written here, among those of a large post: twice as many on
        their way as at the last, and _ASKS_S or more of them. Under self._lock.
        WHY: a proxy on the way takes a picture whole at once, so nothing here tells one it is bringing on slowly from
        one it lost its worker with; a pong for each part of it does, and how fast it goes."""
        came = self._came[-1][1]
        return (self.answers_pings and upto - self._asked >= max(PART_BYTES, self._asked - came)
                and upto - came > _ASKS_S * self.carried())

    def unheard_s(self) -> float:
        """How long its worker has answered nothing, no ping either."""
        return time.monotonic() - self._heard

    def trip_s(self) -> float:
        """A round trip on its line as it is now: as the kernel says, else as long as the last ping took, what went before
        it too."""
        return _tcp_info(self._sock).trip_us / 1e6 or self._ping_s

    def least_trip_s(self) -> float:
        """The quickest round trip on its line: as the kernel says, else the least of what one took as each act went."""
        self._least = min(self._least, self.trip_s() or math.inf)
        return _tcp_info(self._sock).least_us / 1e6 or (self._least if self._least < math.inf else 0.0)

    @property
    def pinged(self) -> bool:
        """Whether a ping is on its way."""
        return self._pinged is not None

    @property
    def heard_at(self) -> float:
        """When its worker last answered anything, a ping too: as it opened, before that."""
        return self._heard

    def silent_s(self, has: int = 0) -> float:
        """How long since a ping was due an answer, no pong and nothing of an answer come: 0 with none on its way, and
        while the line goes on taking what the stream or the kernel holds of what goes before it. A slow line's is due
        once it took as long as the last one, and once the bytes before it had time to come, at what the line carries:
        a proxy on the way has them before its worker does - but for the first `has` of them, by its worker's word on
        another connection. What its worker sends of its own, a ping, is no answer: it comes first on a line that is back,
        where what the robot sent is not sent again yet."""
        with self._lock:
            now, held = time.monotonic(), _kernel_holds(self._sock)
            before = self._before[0][1] if self._before else self._wrote + len(self._buf)
            if held < self._held and self._passed <= before:
                self._took = now
            self._held, self._passed = held, self._wrote - held
            if self._pinged is None:
                return 0.0
            last, heard = self._pinged + self._ping_s, max(self._took, self._heard)
            due = max(last, heard + max(0, before - max(has, self._came[-1][1])) / (self.carried() or SLOWEST_BPS))
        return max(0.0, now - due)

    def comes_at(self, bps: float) -> float:
        """When what goes before the ping on its way has come there, on a line that carries `bps` since it began to go."""
        with self._lock:
            before = self._before[0][1] if self._before else self._wrote + len(self._buf)
            return self._since + max(0, before - self._came[-1][1]) / bps

    def line_takes(self) -> float:
        """The bytes a second the line takes of what is written here, as the robot's kernel saw them go, where they wait
        on it: a round trip takes QUEUED_S longer than the shortest did, and the other end had room for them (SHUT)
        since the measured ones on their way began to go. 0 where they do not, and where the kernel does not tell."""
        now, least, takes, busy, shut, *_ = _tcp_info(self._sock)
        busy, shut = busy - self._measured_info[3], shut - self._measured_info[4]
        return float(takes) if least and now - least > QUEUED_S * 1e6 and shut <= SHUT * busy else 0.0

    def carried(self) -> float:
        """The bytes a second the line brings its worker of what is on its way, as the slower of the last two parts of
        it came: 0 while none said so. Under self._lock."""
        return min(self._rates, default=0.0)

    def brings_in(self, seconds: float) -> float:
        """How many bytes its line brings its worker in `seconds` (carried): 0 while nothing said."""
        with self._lock:
            return seconds * self.carried()

    def measure(self) -> None:
        """The next observation post measured, and what is not written yet of those queued."""
        with self._lock:
            self.measures = True
            for pending, *_ in self._bulk:
                pending.measured = pending.measured or pending.silent

    def coming(self) -> Optional[list]:
        """[(when, how many bytes of what was written here its worker had)] since the measured observations on their way
        began to go: [] once all of each is there, None while none has begun."""
        with self._lock:
            if self._measured_there():
                return None if any(pending.measured for pending, *_ in self._bulk) else []
            return self._measured_came()

    def _measured_there(self) -> bool:
        return self._came[-1][1] >= self._measured_to

    def _measured_came(self) -> list:
        return [self._measured_from, *(came for came in self._came if came[1] > self._measured_from[1])]

    def _reached(self, upto: int, ping: int = 0) -> None:
        """Its worker has the first `upto` bytes written here, and each ping up to number `ping` (from the stream's
        thread): those before them are asked after no more."""
        now = time.monotonic()
        with self._lock:
            there = self._measured_there()
            while self._before and (self._before[0][0] <= ping or self._before[0][1] < upto):
                _, before, at = self._before.popleft()
                upto, self._ping_s = max(upto, before), now - at
            self._pinged = self._before[0][2] if self._before else None
            came = self._came[-1][1]
            if upto > came:
                if ping and upto - came >= PART_BYTES:
                    self._rates.append((upto - came) / max(1e-3, now - self._since))
                self._since = now
                self._came.append((now, upto))
                if not there and self._measured_there():
                    self.brought = self._measured_came()
                while now - self._came[0][0] > _CARRIED_S and len(self._came) > 2:
                    self._came.popleft()

    def had(self, upto: int) -> Optional[float]:
        """When its worker was first heard to have the first `upto` bytes written here, in the last _CARRIED_S."""
        with self._lock:
            return next((at for at, came in self._came if came >= upto), None)

    def came_at(self) -> float:
        """When more of what was written here was last heard to be there."""
        with self._lock:
            return self._came[-1][0]

    def asked_there(self) -> Optional[float]:
        """When its worker was first heard to have a question of this stream that it has not answered yet, by its answer to
        the ping behind it: None with none such."""
        with self._lock:
            unanswered = next((q.upto for q in self._questions if q.sent.is_set() and not q.done.is_set()), None)
        return self.had(unanswered) if unanswered is not None else None

    def send_message(self, message: dict) -> None:
        """One whole message to the worker, {"t": ...} - a heartbeat (worker_link.post_heartbeat) - ahead of everything
        waiting: it never waits behind a request. StreamClosed once the stream ended."""
        frame = client_frame(0x2, _msgpack.pack(message))
        with self._lock:
            if self._closed is not None:
                raise StreamClosed(self._closed)
            self._frames.append(frame)
        self._wake()

    def close(self, why: str = "the robot's side closed the stream", *, cut: bool = False) -> None:
        """End the stream: its connection closed, every request still waiting failed. `cut`: what the kernel holds of it
        dropped, which it would go on sending."""
        if cut:
            try:
                self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            except (OSError, ValueError, struct.error):
                pass
        self._end(why, wait=True)

    def handle(self, request: httpx.Request) -> httpx.Response:
        """One httpx request over the stream, answered as an httpx.Response - an act, or a question of whether the
        worker is there, ahead of everything but the piece being written: its timeouts as httpx's - written within its
        pool and write bounds (Unwritten past them: never sent), answered within its read bound - and httpx's own errors
        for the rest."""
        body = request.read()
        headers = [[k, v] for k, v in request.headers.multi_items() if k.lower() not in _NOT_SENT]
        path = request.url.raw_path.decode("latin-1")
        bounds = request.extensions.get("timeout") or {}
        write_s = (bounds.get("pool") or 0.0) + (bounds.get("write") or bounds.get("connect") or 30.0)
        read_s = bounds.get("read")
        route = (request.method, path.split("?", 1)[0])
        control = route in (("POST", "/act"), ("GET", "/ping"))
        try:
            pending = self.submit(request.method, path, headers, body, request.extensions.get("trace"),
                                  control=control, after=request.extensions.get(AFTER),
                                  ends=request.extensions.get(ENDS), question=route[1] == "/ping")
        except StreamClosed as exc:
            raise Unwritten(str(exc)) from None
        try:
            status, said, content = self.answer(pending, write_s=write_s, read_s=read_s,
                                                ends_by=request.extensions.get(ENDS_BY))
        except StreamClosed as exc:
            raise httpx.ReadError(f"the stream to the worker ended: {exc}", request=request) from None
        except TimeoutError:
            raise httpx.ReadTimeout("the worker did not answer on the stream in time", request=request) from None
        return httpx.Response(status, headers=[(k, v) for k, v in said if k.lower() != "transfer-encoding"],
                              content=content, request=request, extensions={"network_stream": self._net})



    def _wake(self) -> None:
        try:
            self._wake_w.send(b"\0")
        except OSError:
            pass

    def _run(self) -> None:
        sock = self._sock
        selector = selectors.DefaultSelector()
        try:
            sock.setblocking(False)
            selector.register(self._wake_r, selectors.EVENT_READ)
            selector.register(sock, selectors.EVENT_READ)
            self._parse()
            while True:
                with self._lock:
                    if self._closed is not None:
                        return
                    writing = bool(self._buf) or bool(self._frames or self._control or self._bulk)
                    writing = writing or self._pong_due is not None
                    writing = writing or self._read_wants_write
                selector.modify(sock, selectors.EVENT_READ | (selectors.EVENT_WRITE if writing else 0))
                ready = selector.select(0)
                if writing and not any(key.fileobj is sock and events & selectors.EVENT_WRITE for key, events in ready):
                    self._no_room = True
                for key, events in ready or selector.select(self._quiet_left()):
                    if key.fileobj is self._wake_r:
                        try:
                            while self._wake_r.recv(4096):
                                pass
                        except (BlockingIOError, OSError):
                            pass
                        continue
                    if events & selectors.EVENT_READ or self._read_wants_write:
                        self._read()
                    if events & selectors.EVENT_WRITE:
                        self._write()
                self._watch_quiet()
        except Exception as exc:
            self._end(f"{type(exc).__name__}: {exc}"[:300])
        finally:
            self._end("the stream ended")
            with self._lock:
                self._control.clear()
                self._bulk.clear()
                self._buf, self._marks = memoryview(b""), deque()
            selector.close()
            for s in (sock, self._wake_r, self._wake_w):
                try:
                    s.close()
                except OSError:
                    pass

    def _quiet_left(self) -> Optional[float]:
        """How long the select may wait before the line's silence is due to be said: None when it is not watched."""
        if self._quiet_s is None or self._on_quiet is None or self._quiet_said:
            return None
        return max(0.0, self._last_control + self._quiet_s - time.monotonic())

    def _watch_quiet(self) -> None:
        if self._quiet_left() == 0.0:
            self._quiet_said = True
            threading.Thread(target=self._say_quiet, daemon=True, name="seq-stream-quiet").start()

    def _say_quiet(self) -> None:
        try:
            self._on_quiet()
        except Exception:
            pass

    def _read(self) -> None:
        self._read_wants_write = False
        while True:
            try:
                data = self._sock.recv(65536)
            except (ssl.SSLWantReadError, BlockingIOError):
                return
            except ssl.SSLWantWriteError:
                self._read_wants_write = True
                return
            if not data:
                raise StreamClosed("the worker closed the connection")
            self._in += data
            self._parse()

    def _parse(self) -> None:
        for fin, opcode, payload in read_frames(self._in, MOST_HELD_BYTES):
            self._frame_in(fin, opcode, payload)

    def _frame_in(self, fin: int, opcode: int, payload: bytes) -> None:
        if opcode == 0x9:



            with self._lock:
                if self._buf or self._frames:
                    self._pong_due = payload
                else:
                    self._frames.append(client_frame(0xA, payload))
            return
        if opcode == 0xA:
            self._heard, self.answers_pings = time.monotonic(), True
            self._reached(0, struct.unpack(">Q", payload)[0] if len(payload) == 8 else 0)
            return
        if opcode == 0x8:
            code = struct.unpack(">H", payload[:2])[0] if len(payload) >= 2 else 1005
            raise StreamClosed(f"the worker closed the stream ({code})")
        self._heard = time.monotonic()
        if opcode in (0x1, 0x2):
            self._parts = [payload]
        elif opcode == 0x0:


            if not self._parts:
                self._parts = [payload]
            else:
                if not isinstance(self._parts[0], bytearray):
                    self._parts[0] = bytearray(self._parts[0])
                self._parts[0] += payload
            if len(self._parts[0]) > MOST_HELD_BYTES:
                raise StreamClosed(f"the worker sent a message in fragments of more than {MOST_HELD_BYTES:,} bytes")
        if fin and self._parts:
            message, self._parts = b"".join(self._parts), []
            self._deliver(message)

    def _deliver(self, message: bytes) -> None:
        """One piece of an answer: once its last came, its request is answered, and every observation post it names
        served counted taken (X-Seq-Stream-Through) - after that, but before an act refused is told; a post's refusal
        has come before any answer that names it."""
        piece = _msgpack.unpack(message)
        if isinstance(piece, dict) and "t" in piece and "i" not in piece:

            if self._on_push is not None:
                try:
                    self._on_push(piece)
                except Exception:
                    pass
            return
        if not isinstance(piece, dict) or not isinstance(piece.get("i"), int) or piece["i"] < 0:
            raise StreamClosed(f"the worker could not read a request on the stream: {str(piece)[:200]}")
        number = piece["i"]
        if number not in self._answers and len(self._answers) >= MOST_ANSWERS_BEGUN:
            raise StreamClosed(f"the worker began more than {MOST_ANSWERS_BEGUN} answers without ending one")
        got = self._answers.setdefault(number, [None, [], []])
        if "s" in piece:
            got[0], got[1] = int(piece.get("s") or 500), list(piece.get("h") or ())
        got[2].append(bytes(piece.get("b") or b""))
        if piece.get("more"):
            return
        del self._answers[number]
        status, headers, parts = got
        said = [(str(k), str(v)) for k, v in headers]
        through = next((v for k, v in said if k.lower() == THROUGH_HEADER), None)
        through = int(through) if through is not None and through.strip().lstrip("-").isdigit() else None
        with self._lock:
            pending = self._waiting.pop(number, None)
        if pending is not None:
            self._reached(pending.upto)




        refused = pending is not None and not pending.silent and (status or 500) >= 400
        if refused and through is not None:
            self._taken(through)
        if pending is not None:
            pending.answer = (status or 500, said, b"".join(parts))
            if pending.control:
                self._last_control, self._quiet_said = time.monotonic(), False
            pending._finish()
        if not refused and through is not None:
            self._taken(through)

    def _taken(self, through: int) -> None:
        """Every observation post up to request `through` the worker served, answered nothing: taken."""
        with self._lock:
            done = sorted((n for n, p in self._waiting.items() if p.silent and n <= through))
            taken = [self._waiting.pop(n) for n in done]
            self._took_to = max([self._took_to, *(p.queued_at for p in taken)])
        self._reached(max((p.upto for p in taken), default=0))
        for pending in taken:
            pending._finish()

    def _control_ready(self) -> bool:
        """Whether the first act waiting may go now (under self._lock): what it follows (AFTER) is placed for writing,
        or what is left to write of it and of what is queued before it is AHEAD_BYTES at most - none: it is written
        whole first."""
        if not self._control:
            return False
        after = self._control[0][4]
        if after is None or after.taken or after.dropped or after.error is not None:
            return True
        left = 0
        for pending, _, body, at, _ in self._bulk:
            if not pending.dropped:
                left += len(body) - at
            if pending is after or left > AHEAD_BYTES:
                break
        return left <= AHEAD_BYTES

    def _piece_of(self, queue: deque) -> Optional[tuple[_Pending, bytes, bool, int, bool]]:
        """The next piece of `queue`'s first request (under self._lock): (its request, its frame, whether it is its
        last, the bulk's bytes it carries, whether a ping goes behind it); None once a request given up before it began
        is passed and none is left."""
        while queue:
            entry = queue[0]
            pending, head, body, at, key = entry
            if at == 0 and pending.dropped:
                queue.popleft()
                if queue is self._bulk:
                    self._out_bytes -= len(body)
                continue
            small = pending.measured and (pending.small > 0 or at % ASKS_BYTES < sum(MEASURED_BYTES))
            most = MEASURED_BYTES[bool(at % sum(MEASURED_BYTES))] if small else PIECE_BYTES
            part = body[at:at + most]
            pending.small -= len(part) if small else 0
            piece: dict = {"i": pending.number, "b": bytes(part)}
            if at == 0:
                piece.update(head)
                pending.begun = True
            entry[3] = at + len(part)
            last = entry[3] >= len(body)
            if last:
                queue.popleft()
                pending.taken = True
                if queue is self._bulk and key is not None and self._last_bulk.get(key) is pending:
                    del self._last_bulk[key]
            else:
                piece["more"] = True
            bulk = len(part) if queue is self._bulk else 0
            self._out_bytes -= bulk
            asks = small or pending.measured and (last or entry[3] % ASKS_BYTES == 0)
            return pending, client_frame(0x2, _msgpack.pack(piece)), last, bulk, asks
        return None

    def _fill(self) -> bool:
        """The next write (under self._lock): WebSocket's own frames first, then an act's piece - once what it follows
        is placed - else the rest's next piece; and behind that piece, in the same write, every act's piece that may go
        then (one following its episode's last observation goes with it). False for nothing to write."""
        frames, marks, size, bulk_piece = [], [], 0, False

        def put(got) -> None:
            nonlocal size
            pending, frame, last, bulk, asks = got
            if pending.measured and self._measured_there():
                self._measured_from = time.monotonic(), self._wrote + size
                self._measured_info = _tcp_info(self._sock)
            frames.append(frame)
            size += len(frame)
            marks.append((size, pending, last, bulk))
            if pending.measured:
                self._measured_to = self._wrote + size
            if asks or last and pending in self._questions:
                pings()

        def pings() -> None:
            nonlocal size
            frames.append(self._ping_behind(self._wrote + size))
            size += len(frames[-1])

        if not self._frames and self._pong_due is not None:
            self._frames.append(client_frame(0xA, self._pong_due))
            self._pong_due = None
        if self._frames:
            frame = self._frames.popleft()
            frames.append(frame)
            size = len(frame)
            marks.append((size, None, False, 0))
        else:
            got = self._piece_of(self._control) if self._control_ready() else None
            if got is None:
                got = self._piece_of(self._bulk)
            if got is None:
                return False
            put(got)
            bulk_piece = got[3] > 0
        while self._control_ready() and size < _WRITE_BYTES:
            got = self._piece_of(self._control)
            if got is None:
                break
            put(got)
        if bulk_piece and self._asks_behind(self._wrote + size):
            pings()
        self._buf, self._buf_sent, self._marks = memoryview(b"".join(frames)), 0, deque(marks)
        return True

    def _write(self) -> None:
        while True:
            if not self._buf:
                with self._lock:
                    filled = self._fill()
                    self._room.notify_all()
                if not filled:
                    return
                for _, pending, _, _ in self._marks:
                    if pending is not None and pending.began_at is None:
                        pending.began_at = time.monotonic()
                        pending._event("started")
            try:
                with self._count:
                    if self._held_at:
                        self._holds_now()
                    sent = self._sock.send(self._buf[:_WRITE_BYTES])
                    self._put += sent + self._record * -(-sent // _RECORD_BYTES)
            except (ssl.SSLWantWriteError, ssl.SSLWantReadError, BlockingIOError):
                self._no_room = True
                return
            if self._no_room:
                self._no_room, self._took = False, time.monotonic()
            if self._wrote - self._came[-1][1] < _FEW_BYTES:
                self._since = time.monotonic()
            self._wrote += sent
            self._buf, self._buf_sent = self._buf[sent:], self._buf_sent + sent
            while self._marks and self._marks[0][0] <= self._buf_sent:
                at, done, last, bulk = self._marks.popleft()
                self.last_sent = time.monotonic()
                if bulk:
                    self._sent_last = (self._sent_bytes, self.last_sent)
                    self._sent_bytes += bulk
                if done is not None and last:
                    done.sent_at, done.upto = self.last_sent, self._wrote - (self._buf_sent - at)
                    done.put = self._put
                    done._event("complete")
                    done.sent.set()
            if _ONE_A_TURN and not self._buf:
                with self._lock:
                    self._room.notify_all()
                return

    def _end(self, why: str, *, wait: bool = False) -> None:
        """The stream ended (`why`): every request not answered is told - one not begun as Unwritten, so it may go on the
        next stream - and nothing more is queued. `wait`: the robot's own close, its thread given a moment to end."""
        with self._lock:
            first = self._closed is None
            if first:
                self._closed = why

            waiting = [p for p in self._waiting.values()
                       if p.copy is None or p.copy.done.is_set() and p.copy.error is not None]
            for pending in waiting:
                del self._waiting[pending.number]
            self._room.notify_all()
        for pending in waiting:
            pending.error = StreamClosed(why) if pending.begun else Unwritten(why)
            pending.sent.set()
            pending._finish()
        if first:
            self._wake()
            if self._on_end is not None:
                try:
                    self._on_end(why)
                except Exception:
                    pass
            if wait and threading.current_thread() is not self._thread:
                self._thread.join(timeout=1.0)


class StreamRouted(httpx.BaseTransport):
    """An httpx transport that sends every request over the robot's stream (`route`: the open one, waited for while it
    opens, what its opening met raised). A request the stream ended before it wrote goes on the next one: the worker
    never saw it. `route`, a method of what holds the client this is the transport of, is held weakly: each would keep
    the other, and a worker a reconnect left, with all it holds, stay till the garbage collector came by."""

    def __init__(self, route: Callable[[httpx.Request], WorkerStream]) -> None:
        self._route = weakref.WeakMethod(route)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        route = self._route()
        for _ in range(2):
            try:
                return route(request).handle(request)
            except Unwritten as exc:
                unwritten, request.extensions[AGAIN] = str(exc), True
        raise httpx.ConnectError(f"the stream to the worker ended before this request was written: {unwritten}",
                                 request=request)

    def close(self) -> None:
        pass
