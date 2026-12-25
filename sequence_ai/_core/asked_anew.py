

"""
What a robot whose worker went asks the platform while its act waits, over a network that may be out.

In one sentence: it is asked as any request is, on the connection kept open → not answered LATER_S on, another is
dialed, and one more each EVERY_S for as long as the platform does not have it → one that opens meanwhile takes it, the
one before cut → once the platform has it, one is dialed each STILL_S, and one that does not open says that the network
may have gone with the answer: it is asked again on the next to open, and the first answer to come on either is taken.
WHY another at all: the network that took the worker away took the connection too, and nothing says so but silence - an
act waited 30 s on it, the network back and another worker ready long before.
WHY not another at once: where only the worker went, a new connection is two round trips more with the arm standing still.
WHY one more a second: a dial made while the network is out is sent again by the system 1, 3, 7 and 15 s on, so one alone
opens as long after the network is back.
WHY cut: what it still holds would come after the request sent again, and a robot asking to be moved be moved twice.
WHY not once the platform has it: one that takes seconds over it answers on the connection it came on, where that came
back with the network, sooner than it answers the same again.
"""
from __future__ import annotations

import contextlib
import queue
import socket
import struct
import threading
import time
from typing import Any, Callable, Iterable, Optional

import httpx

from .redial import DIAL_S
from .worker_stream import _kernel_holds

LATER_S, EVERY_S, STILL_S = 0.25, 1.0, 3.0


class _NotOnThis(Exception):
    """The request does not go on this connection."""


class _Line:
    """A connection the request may go on. `sockets`: its own, or each that is kept open, as their pool does not say which
    it takes; `dialed`: it is none of those; `trip_s`: its round trip; `written`: when the request was, whole, and `took`:
    how long the platform took to have it, at most."""

    __slots__ = ("kept", "sockets", "dialed", "trip_s", "written", "took")

    def __init__(self, sockets: "Optional[Iterable[socket.socket]]" = None) -> None:
        self.kept, self.sockets = sockets is not None, tuple(sockets or ())
        self.dialed = False
        self.trip_s, self.written, self.took = 0.0, 0.0, 0.0

    def delivered(self) -> bool:
        """Whether the platform has the request: none of it is left in this machine's kernel."""
        if self.written and not self.took:
            self.sockets = tuple(sock for sock in self.sockets if _kernel_holds(sock))
            if not self.sockets:
                self.took = max(1e-3, time.monotonic() - self.written)
        return bool(self.took)


class Asked:
    """One POST of `what` (httpx's json and headers) to `path`: by `kept`, a client that has the connections of `sockets`
    open, and on those dialed beside it by `anew()`, a client that keeps none. A connection is waited for `timeout_s`,
    and the answer as long from when the request went. Once `ended()`, nothing more is dialed or sent, and an answer is
    waited for only where the platform has the request: what it gives this robot is to be given back."""

    def __init__(self, kept: httpx.Client, sockets: "Iterable[socket.socket]", anew: Callable[[], httpx.Client], path: str,
                 what: "dict[str, Any]", timeout_s: float, ended: Callable[[], bool]) -> None:
        self._kept, self._sockets, self._anew = kept, tuple(sockets), anew
        self._path, self._what, self._timeout_s, self._ended = path, what, timeout_s, ended
        self._until = time.monotonic() + timeout_s
        self._came: queue.SimpleQueue = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._opening: dict[_Line, float] = {}
        self._out: Optional[_Line] = None
        self._had: list[_Line] = []
        self._went = self._over = False

    def answer(self) -> httpx.Response:
        """The platform's answer. Raises what the connection it was on met, or - where none was open to ask on - what
        says at once that the platform is not reached (refused, no route, no such name); else the timeout: of its
        connection where none opened, or of its answer."""
        self._start(_Line(self._sockets))
        due = time.monotonic() + LATER_S
        try:
            while True:
                now = time.monotonic()
                if self._ended():
                    with self._lock:
                        if self._out is None or not self._out.delivered():
                            raise httpx.ConnectError("the robot's connection was closed")
                    due = float("inf")
                if now >= self._until:
                    raise (httpx.ConnectTimeout if self._out is None else httpx.ReadTimeout)("timed out")
                if now >= due:
                    due = now + self._dial(now)
                try:
                    line, met = self._came.get(timeout=max(0.0, min(due, self._until) - time.monotonic()))
                except queue.Empty:
                    continue
                with self._lock:
                    was_on, opening = line is self._out, self._opening.pop(line, None) is not None
                    if was_on:
                        self._out = None
                    if isinstance(met, httpx.Response) and (was_on or opening or line in self._had):
                        self._over = True
                        if was_on and self._had:
                            self._cut(self._had[-1])
                        return met
                    refused = opening and not isinstance(met, httpx.ConnectTimeout)
                    if refused and self._out is not None:
                        self._went, due = True, min(due, now + EVERY_S)
                        continue
                if was_on and not line.dialed and not isinstance(met, httpx.TimeoutException):
                    self._start(_Line(self._sockets))
                elif was_on or refused:
                    raise met
        finally:
            with self._lock:
                self._over = True
                if self._out is not None and not self._out.delivered():
                    self._cut(self._out)

    def _cut(self, out: _Line) -> None:
        """The network took `out`, and with it each that was kept open: nothing they hold arrives any more. Who waits on
        one wakes and closes it, which now resets it - the robot's keepalive too, else 5 s on each."""
        for sock in (*out.sockets, *self._sockets):
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                socket.socket.shutdown(sock, socket.SHUT_RDWR)

    def _dial(self, now: float) -> float:
        """One more dialed: how long until the next."""
        wait_s = EVERY_S
        by = float("inf")
        with self._lock:
            if self._out is not None and self._out.delivered():
                self._went = self._went or any(now >= late for late in self._opening.values())
                if not self._went:
                    wait_s = max(STILL_S, 3 * self._out.took)
                    by = now + wait_s
        self._start(_Line(), by)
        return wait_s

    def _start(self, line: _Line, by: float = float("inf")) -> None:
        with self._lock:
            self._opening[line] = by
        threading.Thread(target=self._ask, args=(line,), daemon=True, name="seq-ask-anew").start()

    def _ask(self, line: _Line) -> None:
        begun = 0.0

        def seen(event: str, info: dict) -> None:
            nonlocal begun
            if event.endswith(("connect_tcp.started", "start_tls.started")):
                line.dialed, begun = True, time.monotonic()
            elif event.endswith(("connect_tcp.complete", "start_tls.complete")):
                line.trip_s = time.monotonic() - begun
                line.sockets = (info["return_value"].get_extra_info("socket"),)
            elif event == "http11.send_request_headers.started" and info["request"].method != b"CONNECT":
                self._take(line)
            elif event == "http11.send_request_body.complete" and line is self._out:
                line.written = time.monotonic()

        try:
            met: Any = (self._kept if line.kept else self._anew()).post(
                self._path, extensions={"trace": seen}, **self._what,
                timeout=httpx.Timeout(self._timeout_s, connect=min(self._timeout_s, DIAL_S)))
        except _NotOnThis:
            return
        except Exception as exc:
            met = exc.with_traceback(None)
        self._came.put((line, met))

    def _take(self, line: _Line) -> None:
        """The request goes on `line`, open now - unless the platform has it from the one it is on, which is given three
        round trips for that, as `line` just made one."""
        while True:
            with self._lock:
                now, out = time.monotonic(), self._out
                had, left = out is not None and out.delivered(), 0.0
                self._opening.pop(line, None)
                if self._over or self._ended():
                    raise _NotOnThis
                if out is not None and not self._went:
                    if had:
                        raise _NotOnThis
                    left = (out.written or now) + 3 * line.trip_s + 0.1 - now
                if left <= 0.0:
                    if had:
                        self._had.append(out)
                    elif out is not None:
                        self._cut(out)
                    self._out, self._went, self._until = line, False, now + self._timeout_s
                    self._opening.clear()
                    return
            time.sleep(left)
