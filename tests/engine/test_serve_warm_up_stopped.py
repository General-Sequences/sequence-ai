# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A warm-up whose next call the policy's thread no longer takes - Python is exiting, as a Ctrl+C makes it, and has shut
every executor down; or the thread was shut down - stops, and says it stopped for that: the policy is not said to have
failed on the example, and serve() has no policy error to raise. What the policy itself raises on the example is the
policy's, even one worded as such a refusal is.

WHY: a script that runs serve() on a thread and is stopped by Ctrl+C while its server warms up would else be told "the
policy failed on the example (RuntimeError: cannot schedule new futures after interpreter shutdown): stopping" - the
policy blamed for Python's own exit.

    python -m pytest -q tests/engine/test_serve_warm_up_stopped.py
"""
from __future__ import annotations

import asyncio
import concurrent.futures.thread
import logging
import subprocess
import sys
import textwrap
import time

import pytest

pytest.importorskip("sequence_ai.base")         # serve() takes each robot's stream, which needs the contract

from sequence_ai.engine.serve import FAILED_SAID_S, App  # noqa: E402

EXAMPLE = {"x": 1}


def _warmed(policy, stopped: list | None = None) -> App:
    """`policy` warmed up on EXAMPLE as the server warms it up, until its warm-up returns; `stopped` is told each time
    the warm-up stops the server (App.on_failure, which serve() sets to stop it)."""
    app = App(policy, example=EXAMPLE)
    if stopped is not None:
        app.on_failure = lambda: stopped.append(True)
    try:
        asyncio.run(app._warm_up())
    finally:
        app.close()
    return app


@pytest.mark.parametrize("stopped", ["python exiting", "its thread shut down"])
def test_a_warm_up_its_thread_no_longer_takes_stops_and_says_so(stopped, monkeypatch, caplog):
    calls = []

    def policy_user(observation_user):
        calls.append(observation_user)
        if len(calls) == 1:                    # while its first call runs, the thread is to take no more
            if stopped == "python exiting":    # as concurrent.futures' exit hook leaves it, Ctrl+C or not
                monkeypatch.setattr(concurrent.futures.thread, "_shutdown", True)
            else:
                app_user[0]._thread.shutdown(wait=False)
        return 0

    app_user: list[App] = []
    original = App.__init__

    def kept(self, *args, **kwargs):
        original(self, *args, **kwargs)
        app_user.append(self)

    monkeypatch.setattr(App, "__init__", kept)
    stopped: list = []
    with caplog.at_level(logging.INFO, logger="sequence_ai.serve"):
        app = _warmed(policy_user, stopped)
    said = [r.getMessage() for r in caplog.records if r.name == "sequence_ai.serve"]
    assert app.failure is None and app._state != "failed", said
    # the server stops with it: serve() on a thread of its own returns, and a program whose main thread ended ends
    assert stopped == [True], said
    assert not any("failed on the example" in s for s in said), said
    assert any(s.startswith("warm-up stopped: this server's threads take no more calls (cannot schedule new futures "
                            "after ") and s.endswith("as a Ctrl+C makes it") for s in said), said


def test_what_the_policy_raises_on_the_example_is_still_the_policys(caplog):
    """Its own RuntimeError, worded as a refused call is, is the policy failing on the example."""
    def policy_user(observation_user):
        raise RuntimeError("cannot schedule new futures after shutdown")

    with caplog.at_level(logging.INFO, logger="sequence_ai.serve"):
        app = _warmed(policy_user)
    assert app._state == "failed" and isinstance(app.failure, RuntimeError)
    assert any("failed on the example" in r.getMessage() for r in caplog.records), caplog.text


def test_a_thread_its_executor_could_not_start_is_no_stopped_warm_up(monkeypatch, caplog):
    """A submit refused for anything but a shut-down executor - a thread it could not start, as a container's pids limit
    makes it - fails the warm-up as any error does, and stops its server: never taken for Python exiting, which would
    leave the server warming up for good."""
    apps: list[App] = []
    original = App.__init__

    def kept(self, *args, **kwargs):
        original(self, *args, **kwargs)
        apps.append(self)

    monkeypatch.setattr(App, "__init__", kept)

    def policy_user(observation_user):
        def no_thread(*args, **kwargs):
            raise RuntimeError("can't start new thread")
        monkeypatch.setattr(apps[0]._thread, "submit", no_thread)
        return 0

    stopped: list = []
    with caplog.at_level(logging.INFO, logger="sequence_ai.serve"):
        app = _warmed(policy_user, stopped)
    assert app._state == "failed" and "can't start new thread" in str(app.failure) and stopped == [True], caplog.text


async def _get(app: App, path: str) -> tuple:
    """One GET through the ASGI app, as a robot sends it: (status, body)."""
    sent: list = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    await app({"type": "http", "method": "GET", "path": path, "query_string": b"", "headers": []}, receive, send)
    return sent[0]["status"], b"".join(m.get("body", b"") for m in sent[1:]).decode()


def test_a_policy_thread_the_system_would_not_start_is_said_as_that_not_as_the_policys(monkeypatch, caplog):
    """The thread the policy runs on, refused by the system before the policy ever ran - a container's pids limit -
    is said as that and how to give it one, in the log and on /ping; the policy is not said to have failed, and the
    server stops."""
    def refused(self):   # what ThreadPoolExecutor.submit hits where the system starts no thread: Thread.start raises
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(concurrent.futures.thread.ThreadPoolExecutor, "_adjust_thread_count", refused)
    ran: list = []
    stopped: list = []

    async def go():
        app = App(lambda observation_user: ran.append(observation_user) or 0, example=EXAMPLE)
        app.on_failure = lambda: stopped.append(True)
        try:
            await _get(app, "/ping")              # no lifespan: the first request starts the warm-up
            for _ in range(200):
                if app.failure is not None:
                    break
                await asyncio.sleep(0.01)
            return app, await _get(app, "/ping")
        finally:
            app.close()

    with caplog.at_level(logging.INFO, logger="sequence_ai.serve"):
        app, (status, body) = asyncio.run(go())
    said = [r.getMessage() for r in caplog.records if r.name == "sequence_ai.serve"]
    assert ran == [] and app._state == "failed" and stopped == [True], said
    assert isinstance(app.failure, RuntimeError), app.failure      # serve() raises it once the server stops
    why = ("this server could not start a thread of its own (can't start new thread): the system starts no more "
           "threads for this process")
    assert str(app.failure).startswith(why), str(app.failure)
    assert "--pids-limit" in str(app.failure) and "ulimit -u" in str(app.failure), str(app.failure)
    assert not any("failed on the example" in s for s in said), said
    assert any(s.startswith(why) and s.endswith(": stopping") for s in said), said
    assert status == 500 and body.startswith(why) and "failed on the example" not in body, body
    refused = app._not_ready()                     # and an act a robot sends while the server stops
    assert refused.code.name == "UNAVAILABLE" and str(refused).startswith(why), (refused.code, str(refused))


@pytest.mark.parametrize("refused", ["no thread", "python exiting"])
def test_rank_0_whose_wait_for_its_ranks_gets_no_thread_stops_as_a_server_alone_does(refused, monkeypatch, caplog):
    """Rank 0 of a group of ranks first waits for the others to join, on a thread of the event loop's own, before the
    policy runs at all. Where the system starts no thread for that wait - a container's pids limit - the warm-up fails
    saying so, /ping says it, and the server stops, as where the policy's own thread is refused; where Python is
    exiting, the warm-up stops and says that, and the server with it. The policy is blamed in neither, nor the ranks."""
    from sequence_ai.engine import ranks

    monkeypatch.setenv("WORLD_SIZE", "2")         # rank 0 of two, as torchrun says it
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("MASTER_PORT", "29500")
    monkeypatch.setattr(ranks.Group, "listen", lambda self: None)   # no other rank is started: none to take in

    def no_thread(self):   # what ThreadPoolExecutor.submit hits where the system starts no thread: Thread.start raises
        raise RuntimeError("can't start new thread")

    ran: list = []
    stopped: list = []

    async def go():
        app = App(lambda observation_user: ran.append(observation_user) or 0, example=EXAMPLE)
        assert app._group is not None and app._group.leads, app._group      # rank 0 of a group, not a server alone
        app.on_failure = lambda: stopped.append(True)
        if refused == "no thread":
            monkeypatch.setattr(concurrent.futures.thread.ThreadPoolExecutor, "_adjust_thread_count", no_thread)
        else:                                        # as concurrent.futures' exit hook leaves it, Ctrl+C or not
            monkeypatch.setattr(concurrent.futures.thread, "_shutdown", True)
        try:
            await _get(app, "/ping")              # no lifespan: the first request starts the warm-up
            await asyncio.wait({app._warming}, timeout=10)
            return app, await _get(app, "/ping")
        finally:
            app.close()

    with caplog.at_level(logging.INFO, logger="sequence_ai.serve"):
        app, (status, body) = asyncio.run(go())
    said = [r.getMessage() for r in caplog.records if r.name == "sequence_ai.serve"]
    assert ran == [] and stopped == [True], (said, status, body)
    assert not any("failed on the example" in s or "did not come together" in s for s in said), said
    if refused == "no thread":
        why = ("this server could not start a thread of its own (can't start new thread): the system starts no more "
               "threads for this process")
        assert app._state == "failed" and str(app.failure).startswith(why), (app._state, app.failure)
        assert any(s.startswith(why) and s.endswith(": stopping") for s in said), said
        assert status == 500 and body.startswith(why), (status, body)
    else:
        assert app.failure is None and app._state != "failed", said
        assert any(s.startswith("warm-up stopped: this server's threads take no more calls (cannot schedule new "
                                "futures after ") and s.endswith("as a Ctrl+C makes it") for s in said), said


@pytest.mark.parametrize("started", ["its server's alone", "none"])
def test_a_server_whose_warm_up_failed_stops_with_no_thread_to_start(started):
    """A server whose process the system starts no thread for once it serves - every Thread.start refused, as in a
    container whose pids limit it reached - stops FAILED_SAID_S after its warm-up failed on the one that counts its
    seats, and serve() raises why: its stop needs no thread of its own (a threading.Timer would be refused in turn).
    Where its server's own thread is refused, serve() raises that at once."""
    script = textwrap.dedent(f"""
        import threading
        from sequence_ai.engine.serve import serve

        start = threading.Thread.start

        def refused(self):
            if {started != "none"} and self.name.startswith("sequence_ai-serve"):
                return start(self)
            raise RuntimeError("can't start new thread")

        threading.Thread.start = refused     # every thread from here on, as a container's pids limit refuses one
        serve(lambda observation: [[0.0]] * 10, host="127.0.0.1", port=0, example={{"x": 1}}, hz=20,
              action_chunk_valid_len=10)
    """)
    began = time.monotonic()
    try:
        done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30,
                              check=False)
    except subprocess.TimeoutExpired as e:
        pytest.fail(f"serve() still served 30 s after its warm-up failed: {(e.stderr or b'')[-2000:]!r}")
    took = time.monotonic() - began
    assert done.returncode == 1, done.stderr[-3000:]
    assert (0 if started == "none" else FAILED_SAID_S) <= took < FAILED_SAID_S + 15, (took, done.stderr[-3000:])
    last = done.stderr.strip().splitlines()[-1]
    assert "this server could not start a thread of its own (can't start new thread)" in last, last
    assert "Task exception was never retrieved" not in done.stderr, done.stderr[-3000:]
    assert "failed on the example" not in done.stderr, done.stderr[-3000:]


def test_a_program_that_is_over_while_its_server_on_a_thread_warms_up_ends():
    """serve() on a thread of a program whose main thread ends meanwhile - a Ctrl+C, or its last line: the warm-up's
    next call is taken no more, the server stops and the process ends."""
    script = textwrap.dedent("""
        import threading, time
        from sequence_ai.engine.serve import serve

        called = threading.Event()

        def policy(observation):
            called.set()
            time.sleep(1.0)
            return 0

        threading.Thread(target=serve, args=(policy,), kwargs=dict(host="127.0.0.1", port=0, example={"x": 1})).start()
        called.wait(60)
    """)
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    assert "warm-up stopped: this server's threads take no more calls (cannot schedule new futures after interpreter " \
        "shutdown): it is closing" in done.stderr, done.stderr[-3000:]
