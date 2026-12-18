# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
An episode a robot names itself (episode_id=...) is its own, however many programs and robots use that name on one
server, through the platform's own client (connect()) and a server on a real port: a program started again, a name used
again after an end that was lost, and two robots at once each act on what they themselves handed over. The episode's
id on the server begins with the name; the name is what every call takes, and on_stale's word of it.

And a program that ends without close() ends its episodes on the server as it goes, so its copy of the policy is free
at once - and ends all the same, about as fast, where nothing answers it.

    python -m pytest -q tests/network/test_named_episodes.py
"""
from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

pytest.importorskip("uvicorn")
pytest.importorskip("httpx")
pytest.importorskip("sequence_ai.base")

import sequence_ai  # noqa: E402
from sequence_ai.base import SeqFlags  # noqa: E402
from sequence_ai.engine import serve as serving  # noqa: E402
from tests.engine.test_episodes import _copy  # noqa: E402
from tests.network.test_refused import _Keeps  # noqa: E402
from tests.network.test_stream import _serving  # noqa: E402

NAME = "left-arm"


def _latest() -> serving.App:
    """A policy that answers its episode's newest observation."""
    return serving.App(lambda o: [int(o["x"])])


def _all() -> serving.App:
    """A policy that keeps each observation of an episode it is handed, and answers them."""
    copy = _copy(_Keeps, {SeqFlags.INFER: "act", SeqFlags.OBSERVE: "update", SeqFlags.ON_EPISODE: "begin"})
    return serving.App(copy.call, copy=copy)


def _seen(policy, *xs: int, **named) -> list:
    """Each of `xs` handed over, and what the act after them was answered from."""
    for x in xs:
        policy.observe({"x": x}, **named)
    answer = policy.act(**named)
    return answer["seen"] if isinstance(answer, dict) else answer


both = pytest.mark.parametrize("app", [_latest, _all])


# ── one name, more than one episode ─────────────────────────────────────────────────────────────────────────────────
@both
def test_a_program_started_again_under_its_name_acts_on_its_own_observations(app):
    """The first one ended with its episode open on the server, as one killed, or cut off from it, does."""
    with _serving(app()) as url:
        killed, again = sequence_ai.connect(url), sequence_ai.connect(url)
        assert _seen(killed, 0, 1, 2, episode_id=NAME)[-1] == 2
        assert _seen(again, 100, episode_id=NAME) == [100]
        assert _seen(again, 101, episode_id=NAME)[-1] == 101
        again.close()
        killed.close()


@both
def test_a_name_used_again_after_its_end_was_lost_acts_on_what_is_handed_over_now(app):
    with _serving(app()) as url:
        policy = sequence_ai.connect(url)
        assert _seen(policy, 0, 1, 2, episode_id=NAME)[-1] == 2
        worker = policy._t._worker
        told, worker.post_episode_end = worker.post_episode_end, lambda *_: None
        policy.end_episode(NAME)
        worker.post_episode_end = told
        assert _seen(policy, 100, episode_id=NAME) == [100]
        policy.close()


@both
def test_two_robots_that_use_one_name_at_once_each_act_on_their_own_observations(app):
    with _serving(app()) as url:
        a, b = sequence_ai.connect(url), sequence_ai.connect(url)
        assert _seen(a, 1, episode_id=NAME) == [1]
        assert _seen(b, 100, episode_id=NAME) == [100]
        assert _seen(a, 2, episode_id=NAME)[-1] == 2
        assert _seen(b, 101, episode_id=NAME)[-1] == 101
        a.end_episode(NAME)                              # ends its own, and no other's
        assert _seen(b, 102, episode_id=NAME)[-1] == 102
        if app is _all:
            assert _seen(b, episode_id=NAME) == [100, 101, 102]
        a.close()
        b.close()


# ── the name, and the episode's id ──────────────────────────────────────────────────────────────────────────────────
class _Says:
    """A class that answers its episode's id."""

    def act(self, obs, episode):
        return episode.id


def _says() -> serving.App:
    copy = _copy(_Says, {SeqFlags.INFER: "act"})
    return serving.App(copy.call, copy=copy)


def _id(policy, **named) -> str:
    """The id its robot gave its episode: the policy's, less the mark the server tells its robots' episodes apart by."""
    policy.observe({"x": 1}, **named)
    episode, _, mark = policy.act(**named).rpartition(".")
    assert len(mark) == 32
    return episode


def test_an_episodes_id_begins_with_its_name_and_is_one_id_until_it_ends():
    with _serving(_says()) as url:
        policy = sequence_ai.connect(url)
        first = _id(policy, episode_id=NAME)
        assert first.startswith(NAME + "-") and len(first) == len(NAME) + 13
        assert _id(policy, episode_id=NAME) == _id(policy) == first        # and the calls after it that name none
        other = _id(policy, episode_id="right-arm")
        assert other.startswith("right-arm-") and _id(policy, episode_id=NAME) == first
        assert policy.end_episode(NAME) == first                           # what it returns: the id it ended
        second = _id(policy, episode_id=NAME)
        assert second.startswith(NAME + "-") and second != first
        assert policy.end_episode() == second                              # the current one, its name not given
        assert _id(policy, episode_id=NAME) not in (first, second)
        policy.close()


def test_an_open_episodes_own_id_names_it_too_and_never_another():
    """What label() returns and on_stale says of an episode its robot did not name."""
    with _serving(_says()) as url:
        policy = sequence_ai.connect(url)
        unnamed, named = _id(policy), _id(policy, episode_id=NAME)
        assert _id(policy, episode_id=unnamed) == _id(policy) == unnamed
        assert _id(policy, episode_id=named) == _id(policy) == named
        assert policy.end_episode(unnamed) == unnamed and _id(policy) == named
        assert policy.end_episode(named) == named and _id(policy, episode_id=NAME) != named
        for ended in (unnamed, named):                                     # over: a name like any other
            assert _id(policy, episode_id=ended).startswith(ended + "-")
        policy.close()


def test_an_episode_no_one_names_has_an_id_of_its_own_as_before():
    with _serving(_says()) as url:
        policy = sequence_ai.connect(url)
        episode = _id(policy)
        assert len(episode) == 32 and int(episode, 16) >= 0 and _id(policy) == episode
        assert policy.end_episode() == episode and _id(policy) != episode
        policy.close()


def test_each_connection_has_one_session_of_its_own_whatever_it_reconnects_to():
    """What a server tells robots apart by: a program started again, or connected again, is another."""
    with _serving(_latest()) as url:
        a, b = sequence_ai.connect(url), sequence_ai.connect(url)
        said = set()
        for policy in (a, b):
            _seen(policy, 1)
            sessions = {policy._t._worker._headers["X-Seq-Session"]}
            policy._t._worker.gone = True                # its worker given up: the next act connects anew
            policy._t._reconnect(policy._t._worker, backoff_attempt=None)
            _seen(policy, 2)
            sessions.add(policy._t._worker._headers["X-Seq-Session"])
            assert len(sessions) == 1 and "" not in sessions
            said |= sessions
            policy.close()
        assert len(said) == 2


@pytest.mark.parametrize("name", ["", "x" * 244, 3, b"left-arm"])
def test_a_name_no_server_takes_is_refused_at_once_and_never_cut(name):
    with _serving(_latest()) as url:
        policy = sequence_ai.connect(url)
        for call in (lambda: policy.observe({"x": 1}, episode_id=name), lambda: policy.act(episode_id=name)):
            with pytest.raises(sequence_ai.InvalidRequest, match="episode_id is a name of 1 to 243 characters"):
                call()
        assert _seen(policy, 7, episode_id="x" * 243) == [7]               # the longest one
        policy.close()


def test_on_stale_and_on_resume_say_the_name_the_robot_gave():
    said = []
    with _serving(serving.App(lambda o: [int(o["x"])], example={"x": 0}, hz=20, action_chunk_valid_len=10)) as url:
        policy = sequence_ai.connect(url, on_stale=said.append, on_resume=said.append)
        policy.wait_until_ready(30)
        for x in (1, 2):                                 # the second asked for while the first still plays: watched
            _seen(policy, x, episode_id=NAME)
        deadline = time.monotonic() + 5
        while not said and time.monotonic() < deadline:
            time.sleep(0.02)
        _seen(policy, 3, episode_id=NAME)
        policy.close()
    assert len(said) == 2 and {s.episode_id for s in said} == {NAME}


# ── a program that ends ─────────────────────────────────────────────────────────────────────────────────────────────
_PROGRAM = textwrap.dedent("""
    import signal, sys, time

    # Ctrl+C and SIGHUP as at a terminal: a suite run under nohup, or in a shell's background, hands both down
    # ignored, and an ignored signal is one the SDK leaves alone (seat._guard_signals: "OVER A SIGNAL'S DEFAULT ACTION
    # ONLY"), so the program slept on through them. Set back before the SDK is imported, as
    # tests/test_own_server_wait_said.py does.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGHUP, signal.SIG_DFL)
    import sequence_ai

    policy = sequence_ai.connect(sys.argv[1])
    policy.observe({"x": 1}, episode_id="left-arm")
    policy.act(episode_id="left-arm")
    policy.observe({"x": 1}, episode_id="seen-alone")     # one no act opened: its copy is held all the same
    policy._t._stream.flush(5)
    print("up", flush=True)
    sys.stdin.readline()
    if sys.argv[2] == "ends":
        sys.exit(0)
    if sys.argv[2] == "raises":
        raise RuntimeError("the robot's own")
    print("on", flush=True)
    time.sleep(60)
""")
_SIGNALS = {"Ctrl+C": "SIGINT", "SIGTERM": "SIGTERM", "SIGHUP": "SIGHUP"}
_SERVER = textwrap.dedent("""
    from sequence_ai.engine import serve as serving

    server = serving._uvicorn(serving.App(lambda o: [int(o["x"])]), "critical")
    sockets = serving._listen("127.0.0.1", 0)
    print(serving._url(sockets[0]), flush=True)
    server.run(sockets=sockets)
""")


@contextlib.contextmanager
def _program(url: str, how: str):
    """A robot's program that has acted - in an episode it named, another observed alone - and ends `how` once told
    to."""
    program = subprocess.Popen([sys.executable, "-c", _PROGRAM, url, how], stdin=subprocess.PIPE, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        assert program.stdout.readline().strip() == "up"
        yield program
    finally:
        program.kill()
        program.wait()


def _end(program, how: str) -> float:
    """Have `program` end `how`: how long it took."""
    program.stdin.write("\n")
    program.stdin.flush()
    if how in _SIGNALS:
        assert program.stdout.readline().strip() == "on"
        time.sleep(0.2)
    began = time.monotonic()
    if how in _SIGNALS:
        program.send_signal(getattr(signal, _SIGNALS[how]))
    program.wait(30)
    return time.monotonic() - began


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("how", ["ends", "raises", *_SIGNALS])
def test_a_program_that_ends_without_close_ends_its_episodes_as_it_goes(how):
    app = _all()
    with _serving(app) as url:
        with _program(url, how) as program:
            assert len(app._plane.store) == 2
            _end(program, how)
        deadline = time.monotonic() + 2
        while len(app._plane.store) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(app._plane.store) == 0


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("how", ["ends", "raises", *_SIGNALS])
@pytest.mark.parametrize("server_is", ["answers nothing", "gone"])
def test_a_program_ends_soon_where_nothing_answers_it(how, server_is):
    """A line that is out, a server that hangs, one that stopped: it waits 0.3 s at most, and opens no connection. (A
    bound a busy machine keeps, under the 5 s an end is waited for elsewhere.)"""
    server = subprocess.Popen([sys.executable, "-c", _SERVER], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              text=True)
    try:
        with _program(server.stdout.readline().strip(), how) as program:
            if server_is == "gone":
                server.kill()
                server.wait()
            else:
                os.kill(server.pid, signal.SIGSTOP)
            assert _end(program, how) < 3
    finally:
        server.kill()
        server.wait()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_a_second_ctrl_c_ends_it_at_once_while_it_waits_for_a_server_that_answers_nothing():
    server = subprocess.Popen([sys.executable, "-c", _SERVER], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              text=True)
    try:
        with _program(server.stdout.readline().strip(), "Ctrl+C") as program:
            os.kill(server.pid, signal.SIGSTOP)
            program.stdin.write("\n")
            program.stdin.flush()
            assert program.stdout.readline().strip() == "on"
            time.sleep(0.2)
            began = time.monotonic()
            for _ in range(5):                           # pressed again and again, as by one who waits
                if program.poll() is None:
                    program.send_signal(signal.SIGINT)
                time.sleep(0.1)
            program.wait(30)
            assert time.monotonic() - began < 3
    finally:
        server.kill()
        server.wait()
