# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""A listening socket whose connections a thread of the test's takes, closed; and a port no other test's server gets."""
from __future__ import annotations

import random
import socket

_given: set[int] = set()


def let_go(listener: socket.socket) -> None:
    """`listener` closed, and the thread that waits in its accept() woken. WHY: on Linux that thread waits on, takes one
    connection more, and goes on with the socket's number, which is the next server's of this process by then: it
    answers in its place what that one is asked."""
    try:
        listener.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass                            # a Mac shuts no listener down: there close() alone ends the wait
    listener.close()


def free_port() -> int:
    """A port nothing listens on, for a server that starts there later, or was there: none of those the system hands out
    by itself, from 32768 on Linux and from 49152 on a Mac. WHY: one it handed out, let go of, is soon the server's of a
    test that runs beside this one - 1 in 60 within 9 s on a busy machine -, which this one's robot then reaches."""
    while True:
        port = random.SystemRandom().randrange(20000, 32000)         # not of a seed: tests set the same one
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
        if port not in _given:
            _given.add(port)
            return port
