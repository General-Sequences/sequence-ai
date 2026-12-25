# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
Each HTTP response leaves a uvicorn server in one write (sequence_ai/network/one_write.py). Written in pieces, as
uvicorn writes one, a tunnel in front of the server held every piece after the first for one round trip: headers then
body took a GET about two TCP connects at the median; the same response in one write, about one.

    python -m pytest -q tests/network/test_one_write.py
"""
from __future__ import annotations

import asyncio
import socket
import ssl

import pytest
import uvicorn
from uvicorn.protocols.http.auto import AutoHTTPProtocol
from uvicorn.server import ServerState

from sequence_ai.network.one_write import OneWriteTransport, one_write_http


class _Transport:
    """What uvicorn's protocol calls on a transport, recording every write and the close."""

    def __init__(self) -> None:
        self.writes: list[bytes] = []
        self.closed = self.aborted = False

    def write(self, data: bytes) -> None:
        self.writes.append(bytes(data))

    def close(self) -> None:
        self.closed = True

    def abort(self) -> None:
        self.aborted = True

    def is_closing(self) -> bool:
        return self.closed or self.aborted

    def get_extra_info(self, name, default=None):
        return default

    def get_write_buffer_size(self) -> int:
        return 0

    def pause_reading(self) -> None:
        pass

    def resume_reading(self) -> None:
        pass


async def _json_app(scope, receive, send):
    """An ASGI app that responds as a policy server's /act does: a start, then the whole body."""
    if scope["type"] != "http":
        return
    body = b'{"actions": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]}'
    await send({"type": "http.response.start", "status": 200,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


def _serve_one(protocol_class) -> list[bytes]:
    """One keep-alive GET through `protocol_class` on uvicorn's own send path; the writes its transport received."""
    async def run() -> list[bytes]:
        config = uvicorn.Config(_json_app, log_level="warning", lifespan="off", http=protocol_class)
        config.load()
        proto = protocol_class(config=config, server_state=ServerState(), app_state={})
        transport = _Transport()
        proto.connection_made(transport)
        proto.data_received(b"GET /ping HTTP/1.1\r\nHost: server\r\n\r\n")
        for _ in range(50):                      # until it is sent: its task and the flush each take an iteration
            await asyncio.sleep(0)
            if any(b"actions" in w for w in transport.writes):
                break
        await asyncio.sleep(0)
        proto.connection_lost(None)
        return transport.writes

    return asyncio.run(run())


def test_a_response_leaves_in_one_write():
    writes = _serve_one(one_write_http())
    assert len(writes) == 1
    assert writes[0].startswith(b"HTTP/1.1 200 OK\r\n") and writes[0].endswith(b'1.0]]}')


def test_uvicorns_own_protocol_writes_a_response_in_pieces():
    """What the tunnel held back: uvicorn by itself writes the status line and headers, then the body. This shows that
    the transport is needed, and that the previous test would fail without it (uvicorn 0.54: h11_impl.send writes the
    headers at http.response.start and the body at http.response.body)."""
    writes = _serve_one(AutoHTTPProtocol)
    assert len(writes) >= 2 and writes[0].startswith(b"HTTP/1.1 200 OK\r\n") and b"actions" not in writes[0]


def test_writes_in_one_iteration_are_sent_together_and_a_later_write_is_sent_alone():
    async def run():
        inner = _Transport()
        t = OneWriteTransport(inner, asyncio.get_running_loop())
        t.write(b"head ")
        t.write(b"")                             # h11's end of a Content-Length body: nothing to send
        t.writelines([b"bo", b"dy"])
        assert inner.writes == []                # nothing is sent within the iteration
        await asyncio.sleep(0)
        assert inner.writes == [b"head body"]
        t.write(b"next")                         # written one iteration later, as a streamed response's next message
        await asyncio.sleep(0)
        assert inner.writes == [b"head body", b"next"]

    asyncio.run(run())


def test_a_close_sends_what_was_written_first_and_an_abort_drops_it():
    async def run():
        inner = _Transport()
        t = OneWriteTransport(inner, asyncio.get_running_loop())
        t.write(b"HTTP/1.1 400 Bad Request\r\n\r\n")
        assert t.get_write_buffer_size() == len(b"HTTP/1.1 400 Bad Request\r\n\r\n")   # flow control counts it
        t.close()
        assert inner.writes == [b"HTTP/1.1 400 Bad Request\r\n\r\n"] and inner.closed
        await asyncio.sleep(0)                   # the flush scheduled by the write finds nothing left
        assert len(inner.writes) == 1

        inner2 = _Transport()
        t2 = OneWriteTransport(inner2, asyncio.get_running_loop())
        t2.write(b"partial")
        t2.abort()
        await asyncio.sleep(0)
        assert inner2.writes == [] and inner2.aborted

    asyncio.run(run())


def test_a_connection_that_closed_meanwhile_is_not_written_to():
    async def run():
        inner = _Transport()
        t = OneWriteTransport(inner, asyncio.get_running_loop())
        t.write(b"late")
        inner.closed = True                      # the peer disconnected before the iteration ended
        await asyncio.sleep(0)
        assert inner.writes == []

    asyncio.run(run())


def test_everything_else_is_the_wrapped_transports():
    inner = _Transport()
    loop = asyncio.new_event_loop()
    try:
        t = OneWriteTransport(inner, loop)
        assert t.get_extra_info("peername", "x") == "x" and t.is_closing() is False
        with pytest.raises(AttributeError):
            t.no_such_method  # noqa: B018
    finally:
        loop.close()                # closed here, never left to the garbage collector to close and warn of


# ── on a real connection, its peer slow or silent ────────────────────────────────────────────────────────────────────
class _Served(asyncio.Protocol):
    """The server's end of one connection, on a OneWriteTransport; `left`: what it had not sent as it was lost."""

    def __init__(self) -> None:
        self.transport, self.left, self.lost = None, None, asyncio.Event()

    def connection_made(self, transport) -> None:
        self.transport = OneWriteTransport(transport, asyncio.get_running_loop())

    def connection_lost(self, exc) -> None:
        self.left = self.transport.unsent()
        self.lost.set()


@pytest.fixture(params=["https", "http"])
def connected(request, tmp_path, monkeypatch):
    """`await connected()`: (the server's end, its client's socket, which nothing reads unless a test does)."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    context = None
    if request.param == "https":
        from sequence_ai.engine import tls

        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(*tls.files(True))
    client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client.check_hostname, client.verify_mode = False, ssl.CERT_NONE
    opened: list = []

    async def connect():
        served, loop = _Served(), asyncio.get_running_loop()
        server = await loop.create_server(lambda: served, "127.0.0.1", 0, ssl=context)

        def dial() -> socket.socket:
            raw = socket.create_connection(server.sockets[0].getsockname(), timeout=30)
            opened.append(client.wrap_socket(raw) if context is not None else raw)
            return opened[-1]

        peer = await loop.run_in_executor(None, dial)
        while served.transport is None:
            await asyncio.sleep(0.01)
        server.close()
        return served, peer

    connect.secure = context is not None
    yield connect
    for one in opened:
        one.close()


def test_a_connection_closed_twice_is_still_ended_by_an_abort(connected):
    """As a robot's stream is, by its server and again as its client answers that: over TLS both wait for a goodbye."""
    async def run():
        served, _ = await connected()
        served.transport.close()
        served.transport.close()
        await asyncio.sleep(0.2)
        assert served.lost.is_set() is not connected.secure
        served.transport.abort()
        await asyncio.wait_for(served.lost.wait(), 5)
        assert served.left == 0

    asyncio.run(run())


def test_what_its_peer_has_not_taken_is_counted_until_it_has(connected):
    async def run():
        served, peer = await connected()
        size, read, loop = 8_000_000, 0, asyncio.get_running_loop()
        served.transport.write(b"x" * size)
        await asyncio.sleep(0.5)
        held = [served.transport.unsent()]
        # more than asyncio's own buffer: the kernel's share too, but for what the peer's took in ahead of its reader
        assert size * 0.7 < held[0] and held[0] > served.transport.get_write_buffer_size()
        while read < size:
            read += len(await loop.run_in_executor(None, peer.recv, 1 << 20))
            held.append(served.transport.unsent())
        while held[-1]:
            await asyncio.sleep(0.01)
            held.append(served.transport.unsent())
        assert held == sorted(held, reverse=True) and len(set(held)) > 5

    asyncio.run(asyncio.wait_for(run(), 60))


# ── an app with middleware layers: they pass a response's start and body on one iteration apart (WholeResponse) ───────


def test_a_held_start_is_sent_with_its_body_and_a_start_never_sent_leaves_room_for_a_500():
    from sequence_ai.network.one_write import WholeResponse

    sent = []

    async def send(message):
        sent.append(message["type"])

    async def streamed(scope, receive, send_):
        await send_({"type": "http.response.start", "status": 200, "headers": []})
        await asyncio.sleep(0)                   # one iteration apart, as the layers pass them on
        assert sent == []                        # the start is held
        await send_({"type": "http.response.body", "body": b"x"})

    asyncio.run(WholeResponse(streamed)({"type": "http"}, None, send))
    assert sent == ["http.response.start", "http.response.body"]

    async def raises(scope, receive, send_):
        await send_({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError("after its start")

    sent.clear()
    with pytest.raises(RuntimeError):
        asyncio.run(WholeResponse(raises)({"type": "http"}, None, send))
    assert sent == []                            # nothing was sent: the server can still send its error response
