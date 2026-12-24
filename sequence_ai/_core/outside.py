"""
outside.py - what a robot's acts spend outside its worker, which each act tells the worker.

In one sentence: each act its worker answered - its time from the send it was answered on (reporting.CallMetrics.trip_ms)
less the worker's handler_ms: the upload, the download, the encoding and decoding here, never a try its worker refused
for a moment, nor the wait after it - goes into its connection's window (the latest WINDOW) → each
act on that connection says the window's p90, in whole ms and at most MOST_MS, as the X-Seq-Outside-Ms header → the
worker holds an act for other robots only within what is left of the robot's buffer after that and what its batch takes
in the worker. Before FIRST acts were measured, the most of them and the connection's /ping round trip (ping_ms, its
opening taken out).

WHY the robot says it: its worker cannot see its trip, and one fixed figure for every robot falls short of what many
robots' acts spend outside it, their answers then coming late.

Its connects say it too (outside_ms), which the platform seats it by. One that has measured nothing yet says it measures
(measures): told to wait, it times one request to the worker the answer names (MEASURE_HEADER) and says that (timed),
or, the worker not reached, that it has none.
"""
from __future__ import annotations

import math
import re
import ssl
import threading
import time
from collections import deque
from typing import Any, Optional

from . import proxy as _proxy

HEADER = "X-Seq-Outside-Ms"



LEFT_HEADER = "X-Seq-Chunk-Left-Ms"


WINDOW = 20
FIRST = 3
MOST_MS = 5000


MEASURE_HEADER = "X-Seq-Measure"
MEASURE_MOST_S = 2.0
_PORT = re.compile(r"[0-9]{1,5}")


class Window:
    """One connection's acts' time outside its worker, and its /ping's round trip (ping_ms)."""

    def __init__(self) -> None:
        self._ms: deque = deque(maxlen=WINDOW)
        self._lock = threading.Lock()
        self.ping_ms: Optional[float] = None

    def add(self, ms: float) -> None:
        """An act that spent `ms` outside its worker; a number that is no time (negative, NaN) is left out."""
        if isinstance(ms, (int, float)) and not isinstance(ms, bool) and math.isfinite(ms) and ms >= 0:
            with self._lock:
                self._ms.append(float(ms))

    def said(self) -> Optional[int]:
        """What an act tells its worker: the nearest-rank p90 of the window, rounded up - before FIRST acts, the most of
        them and ping_ms - at most MOST_MS; None when nothing is known."""
        with self._lock:
            ms = sorted(self._ms)
        if len(ms) >= FIRST:
            value = ms[min(len(ms) - 1, max(0, math.ceil(0.9 * len(ms)) - 1))]
        else:
            known = ms + ([self.ping_ms] if self.ping_ms is not None else [])
            if not known:
                return None
            value = max(known)
        return min(MOST_MS, int(math.ceil(value)))


def timed(address: Any, limit_s: float) -> Optional[int]:
    """The round trip to the worker at `address` ("host:port", as MEASURE_HEADER names one), in whole ms rounded up, at
    most MOST_MS: one GET /health - no key in it, the worker's certificate not looked at - until its answer begins, on a
    connection opened for it as the robot's stream is (proxy.connect) and closed. None where `address` is no such
    address, or nothing answered within `limit_s` in all (MEASURE_MOST_S at most).
    WHY not the TCP connect alone: a tunnel or a proxy in front of the worker answers that itself, and a robot far away
    through one would say 0 ms, and be seated as a near one."""
    host, _, port = address.strip().rpartition(":") if isinstance(address, str) else ("", "", "")
    host = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    limit_s = min(float(limit_s), MEASURE_MOST_S)
    if not host or not _PORT.fullmatch(port) or not 0 < int(port) < 65536 or not limit_s > 0:
        return None
    ends = time.monotonic() + limit_s
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    try:
        with _proxy.connect(host, int(port), limit_s) as raw:
            raw.settimeout(max(0.001, ends - time.monotonic()))
            with context.wrap_socket(raw, server_hostname=host) as worker:
                worker.settimeout(max(0.001, ends - time.monotonic()))
                asked = time.perf_counter()
                worker.sendall(f"GET /health HTTP/1.1\r\nHost: {address.strip()}\r\nConnection: close\r\n\r\n".encode())
                if not worker.recv(1):
                    return None
                took = time.perf_counter() - asked
    except (OSError, ValueError):
        return None
    return min(MOST_MS, int(math.ceil(took * 1000.0)))
