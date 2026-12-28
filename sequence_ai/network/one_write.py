# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
Each HTTP response leaves a uvicorn server in one write.

    import uvicorn
    from sequence_ai.network.one_write import WholeResponse, one_write_http

    uvicorn.run(WholeResponse(app), http=one_write_http())

uvicorn writes a response in pieces: the status line and headers when the app sends `http.response.start`, then the
body, then the end of the message. A tunnel or proxy in front of the server can hold back every piece after the first
until the client has acknowledged the first, so each request waits out the network latency (RTT) once more than it has
to: a 2-byte GET took twice the RTT, and a response written whole took it once. Measured behind such a tunnel, at the
median, in TCP connects through it: headers then body, with TCP_NODELAY set, a GET took about two; the same response in
one write, about one. The probes put the same server behind the same tunnel, one write against two, and only the number
of writes changed the time; why the tunnel holds the second piece is inferred from these measurements, not read from
its source.

So the protocol uvicorn runs is given a transport that collects what is written to it during one iteration of the event
loop and sends it as one write at the next: a response's start, body and end are written one after another with nothing
awaited in between, so they are sent together, as one TLS record on a TLS server. A streamed response is still sent one
body message at a time, each one iteration later. Middleware that passes a response on between tasks (Starlette's
BaseHTTPMiddleware) separates its start from its body again: WholeResponse, the outermost middleware, holds the start
until the first body message.

Each connection also has Nagle's algorithm off (TCP_NODELAY), which asyncio leaves on where the listening socket did not
name TCP, and on macOS: with it on, an answer written just after a pong waited a network latency for the pong's ACK.
"""
from __future__ import annotations

import asyncio
import socket
import sys
from typing import Any, Iterable

_SO_NWRITE = 0x1024                     # macOS: what its kernel holds to send on a socket (sys/socket.h)


class OneWriteTransport:
    """An asyncio transport that sends everything written to it within one iteration of the event loop as one write to
    the transport it wraps. Everything else (reading, closing, the peer's address, flow control) is delegated to the
    wrapped transport."""

    def __init__(self, transport: asyncio.Transport, loop: asyncio.AbstractEventLoop) -> None:
        self._transport, self._loop = transport, loop
        self._pending: list[bytes] = []

    def write(self, data: bytes) -> None:
        """Buffer `data` with what this iteration of the event loop already wrote: all of it is sent in one write."""
        # Nothing to send (h11 ends a Content-Length body with b""): no flush is scheduled for it.
        if not data:
            return
        # The first write of an iteration schedules the one flush; later writes only join it.
        if not self._pending:
            self._loop.call_soon(self._flush)
        self._pending.append(bytes(data))

    def writelines(self, chunks: Iterable[bytes]) -> None:
        """Buffer each chunk, as write() does."""
        for chunk in chunks:
            self.write(chunk)

    def _flush(self) -> None:
        """Send what was buffered as one write; it is dropped when the connection is already closing."""
        if not self._pending:
            return
        data, self._pending = b"".join(self._pending), []
        if not self._transport.is_closing():
            self._transport.write(data)

    def close(self) -> None:
        """Send what was written, then close the connection."""
        # A response that closes its connection (Connection: close, a 400) is sent before the connection closes.
        self._flush()
        # Once: asyncio's TLS transport, closed again, lets go of the connection under it, which then stays until its
        # peer says goodbye, abort() reaching nothing.
        if not self._transport.is_closing():
            self._transport.close()

    def abort(self) -> None:
        """Drop what was buffered and abort the connection."""
        # An abort sends nothing more.
        self._pending.clear()
        self._transport.abort()

    def get_write_buffer_size(self) -> int:
        """Bytes waiting to be sent: the wrapped transport's own and what is buffered here."""
        # uvicorn's flow control reads how much is waiting to be sent: what is buffered here counts too.
        return self._transport.get_write_buffer_size() + sum(len(p) for p in self._pending)

    def unsent(self) -> int:
        """About how many of the bytes written to this connection its peer has not taken: what is buffered here, by
        asyncio and by the kernel. It falls as the peer takes them."""
        tls = getattr(self._transport, "_ssl_protocol", None)
        under = getattr(tls, "_transport", None)            # a TLS transport hands them on, encrypted, to the TCP one
        if tls is not None and under is None:
            return 0                                        # the connection is lost, and on 3.10 asking raises
        return (self.get_write_buffer_size() + (under.get_write_buffer_size() if under is not None else 0)
                + _in_the_kernel(self._transport.get_extra_info("socket")))

    def __getattr__(self, name: str):
        # get_extra_info, is_closing, pause_reading, resume_reading, ...: the wrapped transport's own.
        return getattr(self._transport, name)


class WholeResponse:
    """ASGI middleware, the outermost of an app's: a response's start is held until its first body message, and both are
    passed on one after the other in the same iteration of the event loop, so the one-write transport sends them as one
    write.
    WHY: an app's BaseHTTPMiddleware layers pass a response on through a stream between tasks, so its start and its body
    reach uvicorn in two iterations and are sent in two writes; a tunnel then holds the second until the first is
    acknowledged, which costs the wait the transport above was written to save. Measured through a tunnel: an 8-byte
    echo and a bare uvicorn app's GET took the network latency once each, and the same GET through such layers twice; on
    localhost that GET was sent in 2 writes (182 + 79 bytes). The writes were counted, and the times were measured with
    one server against the other on the same tunnel."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)
        held = None

        async def whole(message) -> None:
            nonlocal held
            if message["type"] == "http.response.start":
                held = message
                return
            if held is not None:
                start, held = held, None
                await send(start)               # uvicorn writes it at once: the body joins it in this iteration
            await send(message)

        await self.app(scope, receive, whole)
        if held is not None:                    # a response that ended with no body message: its start is sent alone
            await send(held)


def _in_the_kernel(sock: Any) -> int:
    """The bytes the kernel holds to send on `sock` until its peer has them; 0 where it cannot say (Windows)."""
    try:
        if sys.platform == "darwin":
            return sock.getsockopt(socket.SOL_SOCKET, _SO_NWRITE)
        import fcntl
        import termios

        return int.from_bytes(fcntl.ioctl(sock.fileno(), termios.TIOCOUTQ, bytes(4)), sys.byteorder)
    except (ImportError, AttributeError, OSError, TypeError, ValueError):      # or the socket has closed meanwhile
        return 0


def _nodelay(transport: asyncio.BaseTransport) -> None:
    """Nagle's algorithm off on the transport's TCP connection (the module's docstring); nothing for one that is no TCP
    connection, or one already closed."""
    sock = transport.get_extra_info("socket")
    if sock is None or sock.family not in (socket.AF_INET, socket.AF_INET6):
        return
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass


def one_write_http() -> type[asyncio.Protocol]:
    """The HTTP protocol uvicorn would select by itself (its "auto": httptools when installed, else h11), with each
    connection writing through a OneWriteTransport. Pass it as uvicorn.Config(http=...)."""
    try:
        from uvicorn.protocols.http.auto import AutoHTTPProtocol
    except ImportError as missing:
        raise ImportError("one_write_http() wraps uvicorn's HTTP protocol, and uvicorn is not installed: "
                          'pip install uvicorn') from missing

    try:
        from sequence_ai.network import tcp_link
    except ImportError:              # this file copied alone into a project: nothing there reads a connection's link
        tcp_link = None

    class OneWriteHTTPProtocol(AutoHTTPProtocol):  # type: ignore[misc, valid-type]
        def connection_made(self, transport) -> None:  # type: ignore[override]
            _nodelay(transport)
            # Registered by its peer's address, so that a request on this connection can read its TCP_INFO and time its
            # upload by when its bytes arrived (tcp_link).
            self._sequence_ai_link = tcp_link.register(transport) if tcp_link is not None else None
            # Every write the protocol makes for this connection (its responses, its 400s and 500s) goes through it.
            super().connection_made(OneWriteTransport(transport, asyncio.get_running_loop()))

        def data_received(self, data: bytes) -> None:
            if self._sequence_ai_link is not None:
                self._sequence_ai_link.came()
            super().data_received(data)

    return OneWriteHTTPProtocol
