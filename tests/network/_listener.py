# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""A listening socket whose connections a thread of the test's takes, closed."""
from __future__ import annotations

import socket


def let_go(listener: socket.socket) -> None:
    """`listener` closed, and the thread that waits in its accept() woken. WHY: on Linux that thread waits on, takes one
    connection more, and goes on with the socket's number, which is the next server's of this process by then: it
    answers in its place what that one is asked."""
    try:
        listener.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass                            # a Mac shuts no listener down: there close() alone ends the wait
    listener.close()
