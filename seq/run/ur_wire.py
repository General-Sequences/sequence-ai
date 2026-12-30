"""
What a Universal Robots controller says and hears over the network, with nothing installed for it.

In one sentence: its dashboard (port 29999) says which arm it is and what state its tablet has it in → its secondary
interface says how long its own bones are (30012, which only talks) and takes a program (30002) → RTDE (30004) sends
where its joints are, 125 times a second, and brings the numbers that program reads.

WHY every connection goes from here to the robot and none comes back: a computer's firewall lets a program call out, and
asks somebody before it lets a robot call in.
WHY two ports for one interface: with its tablet on Local, as an arm is the first time, "the connection to the ports
30001, 30002, and 30003 will be lost". The simulator keeps them, and even runs what is sent there.
WHY no library: ur_rtde has no wheel for Linux on ARM, and what stops the arm has to be our own program on the
controller either way (ur_program.py).

https://www.universal-robots.com/articles/ur/interface-communication/remote-control-via-tcpip/
https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/rtde-guide.html
https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/dashboard-server-guide.html
"""
from __future__ import annotations

import contextlib
import socket
import struct
import threading
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

DASHBOARD, SECONDARY, RTDE = 29999, 30002, 30004
SECONDARY_SAYS = 30012
CONNECT_S = 3.0
_ANSWER_S = 2.0
_RATE = 125.0
_FORMATS = {"DOUBLE": "d", "INT32": "i", "UINT32": "I", "UINT64": "Q", "UINT8": "B", "BOOL": "?",
            "VECTOR6D": "6d", "VECTOR3D": "3d", "VECTOR6INT32": "6i", "VECTOR6UINT32": "6I"}
_VERSION, _ABOUT, _TEXT, _DATA, _OUT, _IN, _START = (ord(c) for c in "VvMUOIS")


class Gone(Exception):
    """The controller does not answer on this port, or closed it."""


class Taken(Exception):
    """Another program writes the registers ours needs."""


class Old(Exception):
    """Its software has none of the registers ours needs: RTDE has them from 5.3 on."""





class Dashboard:
    """A line to it, open from the first question on. It answers one line to each, a question it does not know included.

    within      how long it may take to open, and each answer; as long as any other of its ports without
    """

    def __init__(self, address: str, within: Optional[float] = None) -> None:
        self._address, self._within, self._said = address, within, None

    def ask(self, question: str) -> str:
        """Its answer, or Gone. After that the next question goes out on a line of its own: on this one the answer that
        did not come in time would be read as the next one's."""
        try:
            if self._said is None:
                self._open()
            self._said.write(question + "\n")
            self._said.flush()
            return self._line()
        except (OSError, ValueError) as e:
            self.close()
            raise Gone(str(e)) from e

    def close(self) -> None:
        said, self._said = self._said, None
        if said is not None:
            with contextlib.suppress(OSError, ValueError):
                said.close()

    def _open(self) -> None:
        with socket.create_connection((self._address, DASHBOARD), self._within or CONNECT_S) as line:
            line.settimeout(self._within or _ANSWER_S)
            self._said = line.makefile("rw", encoding="utf-8", errors="replace", newline="\n")
        self._line()

    def _line(self) -> str:
        if not (said := self._said.readline()):
            raise OSError("it closed the connection")
        return str(said).strip()


def ask(address: str, *questions: str) -> List[str]:
    """What the dashboard answers to each question."""
    with contextlib.closing(Dashboard(address)) as dashboard:
        return [dashboard.ask(question) for question in questions]





class Measures(NamedTuple):
    """The arm's own, as its controller has them: angles in radians, lengths in meters."""

    low: np.ndarray
    high: np.ndarray
    fastest: np.ndarray
    a: np.ndarray
    d: np.ndarray
    alpha: np.ndarray


def measures(address: str) -> Measures:
    try:
        return _measures(address, SECONDARY_SAYS)
    except Gone:
        return _measures(address, SECONDARY)


def _measures(address: str, port: int) -> Measures:
    """Read off the first state message, which has its configuration among its parts."""
    try:
        with socket.create_connection((address, port), CONNECT_S) as line:
            line.settimeout(_ANSWER_S)
            until = time.monotonic() + _ANSWER_S
            while time.monotonic() < until:
                size, kind = struct.unpack(">IB", _exactly(line, 5))
                body = _exactly(line, size - 5)
                if kind != 16:
                    continue
                at = 0
                while at + 5 <= len(body):
                    long, part = struct.unpack_from(">IB", body, at)
                    if part == 6 and long >= 5 + 53 * 8:
                        told = np.array(struct.unpack_from(">53d", body, at + 5))
                        return Measures(told[0:12:2], told[1:12:2], told[12:24:2], told[29:35], told[35:41],
                                        told[41:47])
                    at += max(5, long)
    except (OSError, struct.error) as e:
        raise Gone(str(e)) from e
    raise Gone("it never says how it is built")


def play(address: str, program: str) -> None:
    """The program sent to the controller, which starts it. It answers nothing, also where it does not take programs."""
    try:
        with socket.create_connection((address, SECONDARY), CONNECT_S) as line:
            line.sendall(program.encode("ascii"))
            line.settimeout(_ANSWER_S)
            line.recv(1)
    except OSError as e:
        raise Gone(str(e)) from e





def version(address: str) -> Tuple[int, ...]:
    """Its software's, as RTDE says it: (5, 26, 3, 0); 10 and up is PolyScope X, which has no dashboard."""
    try:
        with socket.create_connection((address, RTDE), CONNECT_S) as line:
            line.settimeout(_ANSWER_S)
            _request(line, _VERSION, struct.pack(">H", 2))
            return struct.unpack(">4I", _request(line, _ABOUT, b""))
    except (OSError, struct.error) as e:
        raise Gone(str(e)) from e


class State(NamedTuple):
    at: float
    said: Dict[str, Any]


class Rtde:
    """
    One connection: what is read off it, on a thread of its own, and what is written to it.

    reads       the names of what the controller sends. One it does not have is left out of State.said, where it is
                among `may_lack`
    writes      the names of the registers written. They are this connection's alone: Taken where another has them, Old
                where the controller has none of that name
    heard       told of every state as it comes, on the thread that reads them: it never raises, and never waits
    """

    def __init__(self, address: str, reads: Sequence[str], writes: Sequence[str] = (),
                 may_lack: Sequence[str] = (), heard: Optional[Callable[[State], None]] = None) -> None:
        self._heard = heard or (lambda state: None)
        self.latest: Optional[State] = None
        self.why: Optional[str] = None
        self._writing = threading.Lock()
        self._came = threading.Condition()
        try:
            self._line = socket.create_connection((address, RTDE), CONNECT_S)
        except OSError as e:
            raise Gone(str(e)) from e
        try:
            self._line.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._line.settimeout(_ANSWER_S)
            if _request(self._line, _VERSION, struct.pack(">H", 2)) != b"\x01":
                raise Gone("it speaks an older RTDE")
            names = list(reads)
            types = self._recipe(_OUT, names, struct.pack(">d", _RATE))
            if "NOT_FOUND" in types:
                missing = [n for n, t in zip(names, types) if t == "NOT_FOUND"]
                if strange := sorted(set(missing) - set(may_lack)):
                    raise Gone(f"it does not say {', '.join(strange)}")
                names = [n for n in names if n not in missing]
                types = self._recipe(_OUT, names, struct.pack(">d", _RATE))
            self._reads, self._read = names, struct.Struct(">" + "".join(_FORMATS[t] for t in types))
            self._wide = [int(_FORMATS[t][:-1] or 1) for t in types]
            if writes:
                types = self._recipe(_IN, list(writes))
                if "IN_USE" in types:
                    raise Taken
                if "NOT_FOUND" in types:
                    raise Old
                self._write = struct.Struct(">B" + "".join(_FORMATS[t] for t in types))
            if _request(self._line, _START, b"") != b"\x01":
                raise Gone("it does not start")
        except (OSError, struct.error, KeyError) as e:
            self._line.close()
            raise Gone(str(e)) from e
        except BaseException:
            self._line.close()
            raise
        threading.Thread(target=self._listen, name="ur-rtde", daemon=True).start()
        with self._came:
            self._came.wait_for(lambda: self.latest or self.why, _ANSWER_S)
        if self.latest is None:
            self.close()
            raise Gone(self.why or "it says nothing")

    def write(self, *numbers: Any) -> None:
        """Every register at once, in one package. Never waited for: Gone where it cannot leave."""
        try:
            with self._writing:
                self._line.sendall(_packed(_DATA, self._write.pack(self._written, *numbers)))
        except OSError as e:
            raise Gone(str(e)) from e

    def close(self) -> None:
        self.why = self.why or "closed here"
        with contextlib.suppress(OSError):
            self._line.shutdown(socket.SHUT_RDWR)
        self._line.close()

    def _recipe(self, kind: int, names: List[str], before: bytes = b"") -> List[str]:
        """The type of each name, and with them all known the number this side writes them under."""
        answer = _request(self._line, kind, before + ",".join(names).encode("ascii"))
        if kind == _IN:
            self._written = answer[0]
        return answer[1:].decode("ascii").split(",")

    def _listen(self) -> None:
        try:
            while True:
                size, kind = struct.unpack(">HB", _exactly(self._line, 3))
                body = _exactly(self._line, size - 3)
                if kind == _DATA:
                    numbers, said, at = self._read.unpack_from(body, 1), {}, 0
                    for name, wide in zip(self._reads, self._wide):
                        said[name] = numbers[at] if wide == 1 else np.array(numbers[at:at + wide])
                        at += wide
                    state = State(time.monotonic(), said)
                    self._heard(state)
                    with self._came:
                        self.latest = state
                        self._came.notify_all()
        except (OSError, struct.error, ValueError) as e:
            with self._came:
                self.why = self.why or str(e) or type(e).__name__
                self._came.notify_all()

    def wait(self, until: Any, seconds: float) -> bool:
        """Whether `until(said)` came true of what the controller says, within so many seconds."""
        with self._came:
            return bool(self._came.wait_for(
                lambda: self.why is not None or (self.latest is not None and until(self.latest.said)), seconds)
            ) and self.why is None


def _request(line: socket.socket, kind: int, body: bytes) -> bytes:
    line.sendall(_packed(kind, body))
    while True:
        size, came = struct.unpack(">HB", _exactly(line, 3))
        answer = _exactly(line, size - 3)
        if came == kind:
            return answer


def _packed(kind: int, body: bytes) -> bytes:
    return struct.pack(">HB", len(body) + 3, kind) + body


def _exactly(line: socket.socket, count: int) -> bytes:
    """So many bytes. A second or two without any ends it: this side then hears a robot that is gone."""
    got = bytearray()
    while len(got) < count:
        if not (more := line.recv(count - len(got))):
            raise OSError("it closed the connection")
        got += more
    return bytes(got)
