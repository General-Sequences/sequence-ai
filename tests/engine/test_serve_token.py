# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
serve()'s token where none is given: as `sequence serve` makes one, one made as it starts and printed whole in the line
that says how a robot connects - unless $SEQ_SERVE_TOKEN gives one, token="" says none, or the server listens on this
machine's loopback alone, which only this machine reaches. Only the rank that serves the robots makes one. Each test
runs serve() to the point where it serves, on a server that answers one ping through the app and returns: its
listening sockets real, nothing left running.

    python -m pytest -q tests/engine/test_serve_token.py
"""
from __future__ import annotations

import asyncio
import re
import socket

import pytest

from sequence_ai.engine import serve as serving

pytest.importorskip("sequence_ai.base")         # serve() takes each robot's stream, which needs the contract

# the line sequence serve prints too, after what it serves: the address a robot on this machine reaches - every address
# of it served, its loopback - and the token whole, to be pasted as it is; the line after it says how a robot on another
# machine connects
LINE = re.compile(r'a robot on this machine connects with sequence_ai\.connect\("http://127\.0\.0\.1:(\d+)", '
                  r'token="([A-Za-z0-9_-]{20,})"\)')


async def _ping(app, headers=()) -> int:
    """The status of one GET /ping through the ASGI app."""
    sent: list = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "GET", "path": "/ping", "query_string": b"",
             "headers": [(k.lower().encode(), v.encode()) for k, v in headers]}
    await app(scope, receive, send)
    return sent[0]["status"]


@pytest.fixture
def started(monkeypatch):
    """serve(**options) run to where it serves, then returned: (the app it built, the status a ping without a token
    got while it served, the port it listened on)."""
    monkeypatch.delenv("SEQ_SERVE_TOKEN", raising=False)
    ran: list = []

    class Server:
        """uvicorn as serve() runs it, answering one ping without a token through the app, then stopping."""

        should_exit = False

        def __init__(self, app):
            self.app = app

        def run(self, sockets):
            ran.append((self.app, asyncio.run(_ping(self.app)), sockets[0].getsockname()[1]))

    monkeypatch.setattr(serving, "_uvicorn", lambda app, log_level, **options: Server(app))

    def start(**options):
        serving.serve(lambda observation: 0, port=0, log_level=None, **options)
        return ran[-1]
    return start


def test_with_no_token_given_one_is_made_and_printed_whole_in_the_line_to_connect_with(started, capsys):
    app, unasked, port = started()
    # the connect line, wherever it falls among what serve() prints: the line after it is a robot's on another machine
    line = next(said for said in capsys.readouterr().out.strip().splitlines() if said.startswith("a robot on this"))
    made = LINE.fullmatch(line)
    assert made, line
    assert int(made.group(1)) == port and app._token == made.group(2).encode()
    assert unasked == 401                                   # a robot without it is refused
    again, _, _ = started()
    assert again._token and again._token != app._token      # a new one each time it starts


def test_the_environments_token_or_one_of_your_own_is_asked_for_and_never_printed(started, capsys, monkeypatch):
    app, unasked, _ = started(token="mine-user")
    assert app._token == b"mine-user" and unasked == 401
    monkeypatch.setenv("SEQ_SERVE_TOKEN", "from-env-user")
    app, unasked, _ = started()
    assert app._token == b"from-env-user" and unasked == 401
    assert "connect(" not in capsys.readouterr().out          # nothing made, nothing to paste


def test_an_empty_token_is_none_at_all(started, capsys):
    app, unasked, _ = started(token="")
    assert app._token is None and unasked == 200
    assert "connect(" not in capsys.readouterr().out


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_a_server_on_this_machines_loopback_alone_makes_none(started, capsys, host):
    if host == "::1" and not socket.has_ipv6:
        pytest.skip("no IPv6 here")
    try:
        app, unasked, _ = started(host=host)
    except OSError as e:                                    # a machine whose loopback has no such address
        pytest.skip(f"cannot listen on {host}: {e}")
    assert app._token is None and unasked == 200
    assert "connect(" not in capsys.readouterr().out


def test_a_rank_that_serves_no_robot_makes_no_token(monkeypatch, capsys):
    """A rank other than 0 of a group (engine.ranks) opens no port: it makes no token, and says nothing."""
    from sequence_ai.engine import ranks

    class Rank:
        leads = False

    monkeypatch.delenv("SEQ_SERVE_TOKEN", raising=False)
    monkeypatch.setattr(ranks, "from_env", lambda environ=None: Rank())
    followed: list = []
    monkeypatch.setattr(serving, "_follow", lambda app, log_level, shutdown: followed.append(app))
    serving.serve(lambda observation: 0, port=0, log_level=None)
    followed[0].close()                                     # as _follow closes it once rank 0 stops
    assert followed[0]._token is None
    assert "connect(" not in capsys.readouterr().out
