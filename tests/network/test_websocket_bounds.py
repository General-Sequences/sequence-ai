# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
network.websocket holds a bounded amount for a client, whatever it sends: a message in very many frames is read in time
that grows with its bytes, not with its frames squared; pings from a client that reads no pong wait for room, the latest
one's pong sent once there is - the server's buffer does not grow with them.

    python -m pytest -q tests/network/test_websocket_bounds.py
"""
from __future__ import annotations

import os
import struct
import threading
import time

import pytest

uvicorn = pytest.importorskip("uvicorn")

from sequence_ai.network import websocket  # noqa: E402

from .test_websocket import _client_frame, _echo, _read_frame, _upgrade  # noqa: E402


class _Served:
    def __init__(self, **config) -> None:
        self.server = uvicorn.Server(uvicorn.Config(_echo, host="127.0.0.1", port=0, log_level="error",
                                                    lifespan="off", ws=websocket.protocol(), **config))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        for _ in range(500):
            if self.server.started:
                break
            time.sleep(0.01)
        self.port = self.server.servers[0].sockets[0].getsockname()[1]
        return self

    def __exit__(self, *exc) -> None:
        self.server.should_exit = True
        self.thread.join(10)

    def protocol(self):
        return next(c for c in list(self.server.server_state.connections)
                    if isinstance(c, websocket.WebSocketProtocol))


def test_a_message_in_a_hundred_thousand_empty_frames_is_read_in_time():
    with _Served() as served:
        sock, head, rest = _upgrade(served.port, "/echo")
        assert head.startswith(b"HTTP/1.1 101")
        buf = bytearray(rest)
        empty = _client_frame(0x0, b"", fin=False)
        sock.sendall(_client_frame(0x2, b"a", fin=False) + empty * 100_000 + _client_frame(0x0, b"b"))
        sock.settimeout(20)
        began = time.monotonic()
        assert _read_frame(sock, buf) == (0x2, b"ab")
        assert time.monotonic() - began < 10
        sock.close()


def test_pings_from_a_client_that_reads_no_pong_grow_no_buffer_and_the_latest_is_answered_once_it_reads():
    # No ping of the server's own (uvicorn's default is one every 20 s): every frame read below answers the client's.
    with _Served(ws_ping_interval=None) as served:
        sock, head, rest = _upgrade(served.port, "/echo")
        assert head.startswith(b"HTTP/1.1 101")
        # 15 MB of pings, no pong read meanwhile: several times what the two sockets' buffers hold, so the server's own
        # buffer fills. The client's receive buffer stays the size the kernel gave it: at 4096 bytes Linux hands over
        # the pongs already sent 8 KB each 0.2 s, 70 s for the 2.7 MB its send buffer holds.
        pings = [os.urandom(60_000) for _ in range(256)]
        mask = os.urandom(4)
        for p in pings:
            sock.sendall(struct.pack(">BBH", 0x89, 0x80 | 126, len(p)) + mask + websocket._unmasked(p, mask))
        time.sleep(0.5)
        held = served.protocol().transport.get_write_buffer_size()
        assert held < 1 << 20, f"the server holds {held:,} bytes of pongs"
        buf, got = bytearray(rest), []
        sock.settimeout(5)
        while not got or got[-1] != pings[-1]:
            opcode, payload = _read_frame(sock, buf)
            assert opcode == 0xA
            got.append(payload)
        sock.sendall(_client_frame(0x2, b"still here"))
        assert _read_frame(sock, buf) == (0x2, b"still here")
        sock.close()
