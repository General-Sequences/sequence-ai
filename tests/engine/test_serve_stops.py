# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A server of your own told to stop (engine/stopping.py), as Ctrl-C and SIGTERM tell it: an HTTP request in hand is
answered, and a peer that says nothing is waited for 2 s - a connection a client keeps for its next request, a robot
whose network is gone, one that never began its TLS handshake, half a request. Each server here is serve(), whole, in a
process of its own, stopped by a signal.

    python -m pytest -q tests/engine/test_serve_stops.py
"""
from __future__ import annotations

import contextlib
import http.client
import json
import os
import pathlib
import re
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("uvicorn")
pytest.importorskip("sequence_ai.base")

from sequence_ai.network import msgpack_io  # noqa: E402
from tests.network._listener import let_go  # noqa: E402

if os.name == "nt":
    pytest.skip("a process here is stopped by a signal", allow_module_level=True)

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOKEN = {"Authorization": "Bearer token-user"}
SERVER = '''
import socket, sys, time
import numpy as np
from sequence_ai.engine import serve as serving

def policy(observation):
    print("acting", flush=True)
    time.sleep(float(observation["takes_s"]))
    return np.zeros(int(observation["bytes"]), np.uint8)

bind = serving._bind
def narrow(*where, **how):               # its kernel holds little of what is written on it, as over a slow line
    sock = bind(*where, **how)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 15)
    return sock
serving._bind = narrow

serving.serve(policy, host="127.0.0.1", port=0, tls=sys.argv[1] == "https", token="token-user", log_level="info")
'''
ROBOT = '''
import sys, time
import sequence_ai

policy = sequence_ai.connect(sys.argv[1], token="token-user", fingerprint=sys.argv[2] or None, timeout_s=30)
policy.observe({"takes_s": 0.0, "bytes": 8})
policy.act()
print("answered", flush=True)
time.sleep(120)
'''


class _Server:
    """serve() over `scheme`, up and answering."""

    def __init__(self, tmp_path: pathlib.Path, scheme: str) -> None:
        self.scheme = scheme
        self.env = {**os.environ, "HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path / "config"),
                    "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
        self.proc = subprocess.Popen([sys.executable, "-c", SERVER, scheme], env=self.env, cwd=ROOT, text=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.said: list = []
        self.port = int(self._until(r"on https?://127\.0\.0\.1:(\d+)"))
        self.pin = self._until(r"fingerprint is ([0-9a-f]{64})") if scheme == "https" else ""
        threading.Thread(target=self._hear, daemon=True).start()
        until = time.monotonic() + 60
        while True:
            with contextlib.suppress(OSError):
                self.kept().close()
                return
            assert self.proc.poll() is None and time.monotonic() < until, self.said
            time.sleep(0.05)

    def _until(self, said: str) -> str:
        for line in self.proc.stdout:
            self.said.append(line)
            if found := re.search(said, line):
                return found[1]
        raise AssertionError(f"it ended: {self.said}")

    def _hear(self) -> None:
        for line in self.proc.stdout:
            self.said.append(line)

    def secured(self, raw: socket.socket) -> socket.socket:
        if self.scheme == "http":
            return raw
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
        return context.wrap_socket(raw)

    def open(self, reads: "int | None" = None) -> http.client.HTTPConnection:
        """A connection to it; `reads`: what its own kernel takes in ahead of its reader, in bytes."""
        raw = socket.socket()
        raw.settimeout(60)
        if reads is not None:
            raw.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, reads)
        raw.connect(("127.0.0.1", self.port))
        connection = http.client.HTTPConnection("127.0.0.1", self.port)
        connection.sock = self.secured(raw)
        return connection

    def kept(self) -> http.client.HTTPConnection:
        """One a client keeps for its next request: a request answered on it, nobody reading it since."""
        connection = self.open()
        connection.request("GET", "/ping", headers=TOKEN)
        assert connection.getresponse().read()
        return connection

    def asked(self, connection: http.client.HTTPConnection, takes_s: float, size: int) -> None:
        """An act asked for on `connection`, its answer not read: `size` bytes, `takes_s` from now."""
        body = msgpack_io.pack({"episode_id": "e-1", "skipped": [],
                                "frames": [{"seq": 0, "inputs": {"takes_s": takes_s, "bytes": size}}]})
        connection.request("POST", "/observe", body=body, headers={**TOKEN, "Content-Type": msgpack_io.MEDIA_TYPE})
        assert connection.getresponse().read() is not None
        connection.request("POST", "/act", body=json.dumps({"call": "act", "episode_id": "e-1", "seq": 1}),
                           headers={**TOKEN, "Content-Type": "application/json", "Accept": msgpack_io.MEDIA_TYPE})

    def robot(self, port: int) -> subprocess.Popen:
        """A robot on the package's own client, at `port`: one act answered on its stream, then nothing."""
        robot = subprocess.Popen([sys.executable, "-c", ROBOT, f"{self.scheme}://127.0.0.1:{port}", self.pin],
                                 env=self.env, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        heard: list = []
        for line in robot.stdout:
            heard.append(line)
            if line == "answered\n":
                return robot
        raise AssertionError(f"it ended: {heard}")

    def stopped(self, sent: int = signal.SIGINT) -> float:
        """How long it takes to end once it is sent `sent`."""
        began = time.monotonic()
        self.proc.send_signal(sent)
        self.proc.wait(45)
        return time.monotonic() - began


@pytest.fixture
def served(tmp_path):
    started: list = []

    def start(scheme: str) -> _Server:
        started.append(_Server(tmp_path, scheme))
        return started[-1]

    yield start
    for server in started:
        server.proc.kill()
        server.proc.wait()


class _Line:
    """The way a robot reaches its server by: cut, it carries nothing more in either direction, and its connections stay
    as they are - what a server sees of a robot whose network is gone."""

    def __init__(self, to: int) -> None:
        self._to, self._cut = to, threading.Event()
        self._listening = socket.create_server(("127.0.0.1", 0))
        self.port = self._listening.getsockname()[1]
        self._held: list = []
        threading.Thread(target=self._take, daemon=True).start()

    def _take(self) -> None:
        with contextlib.suppress(OSError):
            while True:
                pair = self._listening.accept()[0], socket.create_connection(("127.0.0.1", self._to))
                self._held.append(pair)
                for a, b in (pair, pair[::-1]):
                    threading.Thread(target=self._carry, args=(a, b), daemon=True).start()

    def _carry(self, a: socket.socket, b: socket.socket) -> None:
        with contextlib.suppress(OSError):
            while data := a.recv(1 << 16):
                if self._cut.is_set():
                    return
                b.sendall(data)
            if not self._cut.is_set():
                b.shutdown(socket.SHUT_WR)

    def cut(self) -> None:
        self._cut.set()

    def close(self) -> None:
        let_go(self._listening)
        for pair in self._held:
            for end in pair:
                end.close()


def _half_a_request(server: _Server) -> http.client.HTTPConnection:
    connection = server.open()
    connection.putrequest("POST", "/act")
    connection.putheader("Authorization", TOKEN["Authorization"])
    connection.putheader("Content-Length", "1000")
    connection.endheaders(b"half of it")
    time.sleep(0.3)
    return connection


def _closed_by_the_server(server: _Server) -> http.client.HTTPConnection:
    """One the server has closed already, as the request on it asked, its client still there and reading no goodbye."""
    connection = server.open()
    # by hand: http.client would close its own end with the answer
    connection.sock.sendall(f"GET /ping HTTP/1.1\r\nHost: server\r\nAuthorization: {TOKEN['Authorization']}\r\n"
                            "Connection: close\r\n\r\n".encode())
    assert connection.sock.recv(100).startswith(b"HTTP/1.1 200 ")
    time.sleep(0.3)
    return connection


SILENT = {
    "a connection kept for the next request": ("https", _Server.kept),
    "a client that has not begun its TLS handshake":
        ("https", lambda server: socket.create_connection(("127.0.0.1", server.port))),
    "a connection the server has closed already": ("https", _closed_by_the_server),
    "half a request": ("https", _half_a_request),
    "half a request over plain HTTP": ("http", _half_a_request),
}


@pytest.mark.parametrize("silent", SILENT)
def test_a_server_told_to_stop_waits_for_no_peer_that_says_nothing(served, silent):
    scheme, held = SILENT[silent]
    server = served(scheme)
    peer = held(server)
    took_s = server.stopped()
    peer.close()
    assert took_s < 10.0, server.said


def test_a_server_told_to_stop_waits_for_no_robot_whose_network_is_gone(served):
    server = served("https")
    line = _Line(server.port)
    robot = server.robot(line.port)
    try:
        line.cut()
        took_s = server.stopped(signal.SIGTERM)
    finally:
        robot.kill()
        robot.communicate()
        line.close()
    assert took_s < 10.0, server.said


def test_a_robot_that_connects_as_its_server_stops_does_not_keep_it(served):
    """Its TLS handshake ends once every connection there was has been told: it asks on, and is told as well."""
    server = served("https")
    raw = socket.create_connection(("127.0.0.1", server.port), timeout=30)
    kept = server.kept()                                            # until this one is let go of, the server is there
    took_s: list = []
    stopping = threading.Thread(target=lambda: took_s.append(server.stopped()))
    stopping.start()
    time.sleep(0.5)
    with contextlib.suppress(OSError, http.client.HTTPException):
        late = http.client.HTTPConnection("127.0.0.1", server.port)
        late.sock = server.secured(raw)
        late.auto_open = 0
        until = time.monotonic() + 30
        while time.monotonic() < until:
            late.request("GET", "/ping", headers=TOKEN)
            late.getresponse().read()
    stopping.join(90)
    kept.close()
    raw.close()
    assert took_s and took_s[0] < 7.0, server.said


@pytest.mark.parametrize("scheme", ["https", "http"])
def test_an_act_in_hand_is_answered_however_long_nothing_is_said_meanwhile(served, scheme):
    """5 s of it to go, no byte on its connection till then, and beside it one that is let go of."""
    server = served(scheme)
    kept, asking = server.kept(), server.open()
    server.asked(asking, 5.0, 100)
    until = time.monotonic() + 30
    while "acting\n" not in server.said:
        assert time.monotonic() < until, server.said
        time.sleep(0.01)
    took: list = []
    stopping = threading.Thread(target=lambda: took.append(server.stopped()))
    stopping.start()
    answer = asking.getresponse()
    got = msgpack_io.unpack(answer.read())
    asking.close()
    stopping.join(90)
    kept.close()
    assert answer.status == 200 and len(got["outputs"]) == 100 and 3.0 < took[0] < 15.0, server.said


def _read(answer: http.client.HTTPResponse, rate: float) -> int:
    """How much of it comes, read at `rate` bytes a second by the clock."""
    got, began = 0, time.monotonic()
    with contextlib.suppress(OSError, http.client.HTTPException):
        while part := answer.read1(1 << 16):
            got += len(part)
            time.sleep(max(0.0, began + got / rate - time.monotonic()))
    return got


@pytest.mark.parametrize("scheme", ["https", "http"])
def test_an_answer_on_its_way_over_a_slow_line_arrives_whole(served, scheme):
    """3 MB, written whole by the server and most of it on the server's side yet, read at 750 KB/s: some 4 s more."""
    server = served(scheme)
    asking = server.open(reads=1 << 15)
    server.asked(asking, 0.0, 3_000_000)
    answer = asking.getresponse()
    assert answer.status == 200
    took: list = []
    stopping = threading.Thread(target=lambda: took.append(server.stopped()))
    stopping.start()
    got = _read(answer, 750_000)
    asking.close()
    stopping.join(90)
    assert got == int(answer.headers["content-length"]) > 3_000_000 and took[0] < 15.0, server.said


def test_an_answer_that_takes_longer_is_waited_for_some_10_s(served):
    """3 MB read at 200 KB/s, which would take 15 s: docker stop would have killed the server by then."""
    server = served("https")
    asking = server.open(reads=1 << 15)
    server.asked(asking, 0.0, 3_000_000)
    answer = asking.getresponse()
    reading = threading.Thread(target=_read, args=(answer, 200_000), daemon=True)
    reading.start()
    took_s = server.stopped()
    asking.close()
    reading.join(30)
    assert 5.0 < took_s < 14.0, server.said
