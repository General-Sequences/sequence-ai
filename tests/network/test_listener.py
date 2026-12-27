# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A fake server of the tests that was stopped takes no connection of the next one's (_listener.let_go).

    python -m pytest -q tests/network/test_listener.py
"""
from __future__ import annotations

import socket
import threading
import time

from tests.network._listener import let_go


def test_a_listener_let_go_takes_no_connection_and_none_of_the_next_ones():
    """The thread in its accept() has ended before the next server is asked, whose socket most often has its number."""
    took: list = []

    def take(listener: socket.socket) -> None:
        while True:
            try:
                near, _ = listener.accept()
            except OSError:
                return
            took.append(near.getsockname()[1])
            near.close()

    left = socket.create_server(("127.0.0.1", 0))
    port = left.getsockname()[1]
    thread = threading.Thread(target=take, args=(left,), daemon=True)
    thread.start()
    time.sleep(0.1)                                          # in accept() by then
    let_go(left)
    with socket.create_server(("127.0.0.1", 0)) as after:
        for one in (port, after.getsockname()[1]):
            try:
                socket.create_connection(("127.0.0.1", one), timeout=2).close()
            except OSError:
                pass
        thread.join(5)
        assert took == [] and not thread.is_alive()
        after.settimeout(5)
        after.accept()[0].close()
