# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A warm-up whose next call the policy's thread no longer takes - Python is exiting, as a Ctrl+C makes it, and has shut
every executor down; or the thread was shut down - stops, and says it stopped for that: the policy is not said to have
failed on the example, and serve() has no policy error to raise. What the policy itself raises on the example is the
policy's, even one worded as such a refusal is.

WHY: a script that ran serve() on a thread and was stopped by Ctrl+C while its server warmed up was told "the policy
failed on the example (RuntimeError: cannot schedule new futures after interpreter shutdown): stopping" - the policy
blamed for Python's own exit.

    python -m pytest -q tests/engine/test_serve_warm_up_stopped.py
"""
from __future__ import annotations

import asyncio
import concurrent.futures.thread
import logging

import pytest

pytest.importorskip("sequence_ai.base")         # serve() takes each robot's stream, which needs sequence-base

from sequence_ai.engine.serve import App  # noqa: E402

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
    """[fails before: "the policy failed on the example (RuntimeError: cannot schedule new futures after ...)"]"""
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
    # [fails before: a serve() thread that is no daemon still served, warming up, 20 s after the program's main left]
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
    makes it - fails the warm-up as any error does, and stops its server: never taken for Python exiting, which left
    the server warming up for good. [fails before: state 'starting', no failure, the server never stopped]"""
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
