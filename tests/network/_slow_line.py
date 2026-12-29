# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""A line slower than what its robot sends, between it and a server on this machine."""
from __future__ import annotations

import socket
import threading
import time

from tests.network._listener import free_port, let_go


class _SlowLine:
    """A line to the server at `url` that carries `rate` bytes a second of what the robot sends, and a queue of its own
    behind that, as a modem's or a proxy's: what is read there can be left out no more."""

    def __init__(self, url: str, rate: float) -> None:
        self._to, self.rate = int(url.rsplit(":", 1)[1]), rate
        self._server = socket.create_server(("127.0.0.1", free_port()))              # cut, its robot dials it on
        self.url = f"http://127.0.0.1:{self._server.getsockname()[1]}"
        threading.Thread(target=self._take, daemon=True).start()

    def _take(self) -> None:
        while True:
            try:
                robot, _ = self._server.accept()
            except OSError:
                return
            server = socket.create_connection(("127.0.0.1", self._to))
            threading.Thread(target=self._carry, args=(robot, server, True), daemon=True).start()
            threading.Thread(target=self._carry, args=(server, robot, False), daemon=True).start()

    def _carry(self, source: socket.socket, sink: socket.socket, slow: bool) -> None:
        free = time.monotonic()
        try:
            while data := source.recv(4096):
                if slow:
                    free = max(free, time.monotonic()) + len(data) / self.rate
                    time.sleep(max(0.0, free - time.monotonic()))
                sink.sendall(data)
        except OSError:
            pass
        finally:
            for end in (source, sink):
                end.close()

    def close(self) -> None:
        let_go(self._server)
