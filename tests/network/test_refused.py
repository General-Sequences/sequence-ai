# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
An act is never answered from an observation older than the last one its robot handed over, whatever its server did not
take, through the platform's own client (connect()) and a server on a real port:

- an observation the server refuses for good - one that does not read, one too large to take - has every later act of
  its episode raise InvalidRequest, saying which and why, until end_episode(); the next episode is answered;
- where the server has no room for more than its policy has read - a policy that still starts, or runs a long call - no
  observation is left out: each goes again until it is taken, in order, and the act waits until the newest is in. Past
  the connection's timeout_s it raises an error worth another try, never an older answer.

    python -m pytest -q tests/network/test_refused.py
"""
from __future__ import annotations

import asyncio
import socket
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("uvicorn")
pytest.importorskip("httpx")
pytest.importorskip("sequence_ai.base")

import sequence_ai  # noqa: E402
from sequence_ai.base import SeqFlags  # noqa: E402
from sequence_ai.engine import serve as serving  # noqa: E402
from tests.engine.test_episodes import _copy  # noqa: E402
from tests.network._listener import let_go  # noqa: E402
from tests.network.test_stream import _LOOPBACK, _bound, _serving  # noqa: E402

# more than a server whose limit is 1 MiB takes of one request, as no compression makes it less: what observe() itself
# refuses is more than any server takes (tests/test_large_observations.py)
LIMIT, TOO_LARGE = 1 << 20, np.random.default_rng(0).integers(0, 256, 2 << 20, np.uint8)
OVER = f"over this server's limit of {LIMIT} bytes"
# 75 s at 30 Hz, as while a policy starts: more than a server keeps of an episode before its policy reads them (1024),
# and as many again, which its policy may have been handed at once - on a loaded machine, all 1024
BACKLOG = 2250


def _app() -> serving.App:
    return serving.App(lambda o: int(o["x"]), limit=LIMIT)


# ── refused for good ────────────────────────────────────────────────────────────────────────────────────────────────
def test_after_an_observation_its_server_refuses_each_act_raises_until_the_episode_ends():
    with _serving(_app()) as url:
        policy = sequence_ai.connect(url)
        policy.observe({"x": np.int64(1)})
        assert policy.act() == 1
        raised = []
        for x, more in [(2, {"points": TOO_LARGE}), (3, {}), (4, {})]:     # one refused, then two like the first
            policy.observe({"x": np.int64(x), **more})
            with pytest.raises(sequence_ai.InvalidRequest) as refused:
                policy.act()
            raised.append(refused.value)
        policy.end_episode()
        policy.observe({"x": np.int64(5)})
        assert policy.act() == 5
        policy.close()
    assert len({str(e) for e in raised}) == 1                         # said alike by each
    said = raised[0]
    assert (said.status, said.retryable, said.details) == (400, False, {"reason": "observation", "observation": 1})
    assert "observation 1 " in str(said) and OVER in str(said) and "end_episode()" in said.hint


def test_where_an_episodes_first_observation_is_refused_its_act_says_why():
    """Never that it has none, which its robot would answer by acting again."""
    with _serving(_app()) as url:
        policy = sequence_ai.connect(url)
        policy.observe({"x": np.int64(1), "points": TOO_LARGE})
        with pytest.raises(sequence_ai.InvalidRequest) as refused:
            policy.act()
        policy.close()
    assert refused.value.details == {"reason": "observation", "observation": 0}
    assert "no observation yet" not in str(refused.value)


def test_an_episode_whose_observation_was_refused_stops_no_other():
    with _serving(_app()) as url:
        policy = sequence_ai.connect(url)
        policy.observe({"x": np.int64(1), "points": TOO_LARGE}, episode_id="a")
        with pytest.raises(sequence_ai.InvalidRequest):
            policy.act(episode_id="a")
        policy.observe({"x": np.int64(2)}, episode_id="b")
        assert policy.act(episode_id="b") == 2
        policy.observe({"x": np.int64(3)}, episode_id="a")
        with pytest.raises(sequence_ai.InvalidRequest):                # not ended: still refused
            policy.act(episode_id="a")
        policy.end_episode("a")
        policy.observe({"x": np.int64(4)}, episode_id="a")
        assert policy.act(episode_id="a") == 4
        policy.close()


def test_a_policy_never_handed_a_refused_observation_goes_on_in_no_new_episode_until_the_robot_ends_it():
    """A server answers the act of a policy with an observe function 409 episode_lost once an observation was left out,
    after which its robot's client begins another episode with its newest observation, the refused one. Refused for
    good, it is said as what it is instead, until the robot ends the episode."""
    copy = _copy(_Keeps, {SeqFlags.INFER: "act", SeqFlags.OBSERVE: "update", SeqFlags.ON_EPISODE: "begin"})
    with _serving(serving.App(copy.call, copy=copy, limit=LIMIT)) as url:
        policy = sequence_ai.connect(url)
        policy.observe({"x": np.int64(1)})
        assert policy.act()["seen"] == [1]
        for x, more in [(2, {"points": TOO_LARGE}), (3, {})]:
            policy.observe({"x": np.int64(x), **more})
            for _ in range(2):
                with pytest.raises(sequence_ai.InvalidRequest) as refused:
                    policy.act()
                assert refused.value.details == {"reason": "observation", "observation": 1}
        assert policy._t.episode_resets == 0
        policy.end_episode()
        policy.observe({"x": np.int64(4)})
        assert policy.act()["seen"] == [4]
        policy.close()


class _Unpackable:
    """What msgpack cannot carry."""


def test_after_an_observation_that_cannot_be_sent_acts_raise_until_one_is_sent():
    """observe() raises, and a robot that goes on is not answered from the one before: not until one is sent after it,
    in the same episode, or the episode ends."""
    with _serving(_app()) as url:
        policy = sequence_ai.connect(url)
        policy.observe({"x": np.int64(1)})
        assert policy.act() == 1
        for ended in (False, True):
            with pytest.raises(sequence_ai.InvalidRequest, match="cannot be sent"):
                policy.observe({"x": _Unpackable()})
            for _ in range(2):
                with pytest.raises(sequence_ai.InvalidRequest) as refused:
                    policy.act()
            assert refused.value.details == {"reason": "observation", "observation": 1}
            assert "cannot be sent" in str(refused.value) and "observe()" in refused.value.hint
            if ended:
                policy.end_episode()
            policy.observe({"x": np.int64(2)})
            assert policy.act() == 2
            if not ended:                                # one observation of each episode before the refused
                policy.end_episode()
                policy.observe({"x": np.int64(3)})
                assert policy.act() == 3
        policy.close()


def test_one_its_server_refused_is_said_before_one_that_could_not_be_sent_and_ends_with_the_episode_alone():
    with _serving(_app()) as url:
        policy = sequence_ai.connect(url)
        policy.observe({"x": np.int64(1), "points": TOO_LARGE})
        with pytest.raises(sequence_ai.InvalidRequest):
            policy.act()
        with pytest.raises(sequence_ai.InvalidRequest, match="cannot be sent"):
            policy.observe({"x": _Unpackable()})
        policy.observe({"x": np.int64(2)})               # sent: what could not be is passed, its server's refusal not
        with pytest.raises(sequence_ai.InvalidRequest) as refused:
            policy.act()
        assert refused.value.details["observation"] == 0 and OVER in str(refused.value)
        policy.close()


# ── no room for more than its policy has read ───────────────────────────────────────────────────────────────────────
class _Held:
    """A server whose copy of the policy takes no observation until it is let go, as while it starts."""

    def __init__(self, app: serving.App) -> None:
        self.app, self.go, take = app, threading.Event(), app._plane.copy.observe

        async def held(episode, frames, handed):
            while not self.go.is_set():
                await asyncio.sleep(0.01)
            return await take(episode, frames, handed)

        app._plane.copy.observe = held

    def until_full(self) -> None:
        """Wait until it keeps all it does of the episode, and has refused the next."""
        for _ in range(1500):
            if any(len(ep.frames) >= 1024 for ep in self.app._plane.store._eps.values()):
                break
            time.sleep(0.01)
        time.sleep(0.5)


def _picture(k: int) -> np.ndarray:
    picture = np.zeros((48, 64, 3), np.uint8)
    picture[:, : k % 64] = 120
    return picture


@pytest.mark.parametrize("camera", ["video", "picture"])
def test_after_a_backlog_the_act_reads_the_newest_observation(camera):
    """Of 60 s of a 30 Hz camera its policy read none of: its Video, and a picture not marked, by default."""
    pytest.importorskip("av")
    held = _Held(_app())
    with _serving(held.app) as url:
        policy = sequence_ai.connect(url, timeout_s=60)
        for k in range(BACKLOG):
            frame = _picture(k)
            policy.observe({"x": np.int64(k), "cam": sequence_ai.Video(frame) if camera == "video" else frame})
        held.until_full()
        held.go.set()
        assert policy.act() == BACKLOG - 1
        policy.close()


class _Keeps:
    """A class that keeps every observation its observe function is handed, and answers them."""

    def begin(self, episode):
        if episode.phase == "start":
            episode.state["seen"] = []

    def update(self, obs, episode):
        episode.state["seen"].append(int(obs["x"]))

    def act(self, episode):
        return {"seen": list(episode.state["seen"])}


def test_after_a_backlog_a_policy_that_takes_every_observation_has_had_each_in_order():
    copy = _copy(_Keeps, {SeqFlags.INFER: "act", SeqFlags.OBSERVE: "update", SeqFlags.ON_EPISODE: "begin"})
    held = _Held(serving.App(copy.call, copy=copy))
    with _serving(held.app) as url:
        policy = sequence_ai.connect(url, timeout_s=60)
        for k in range(BACKLOG):
            policy.observe({"x": np.int64(k)})
        held.until_full()
        held.go.set()
        assert policy.act()["seen"] == list(range(BACKLOG))
        policy.close()


def test_an_act_whose_newest_observation_finds_no_room_in_time_raises_an_error_worth_another_try():
    copy = _copy(_Keeps, {SeqFlags.INFER: "act", SeqFlags.OBSERVE: "update", SeqFlags.ON_EPISODE: "begin"})
    held = _Held(serving.App(copy.call, copy=copy))
    with _serving(held.app) as url:
        policy = sequence_ai.connect(url, timeout_s=1.0)
        for k in range(BACKLOG):
            policy.observe({"x": np.int64(k)})
        held.until_full()
        began = time.monotonic()
        with pytest.raises(sequence_ai.Unavailable) as late:
            policy.act()
        took = time.monotonic() - began
        held.go.set()
        deadline = time.monotonic() + 30
        while True:                                      # the same act again, and nothing of it was lost
            try:
                seen = policy.act()["seen"]
                break
            except sequence_ai.Unavailable:
                assert time.monotonic() < deadline
        policy.close()
    assert late.value.retryable and late.value.code == "busy" and took < 10
    assert late.value.details.get("reason") == "frames_over_limit" and "1024" in str(late.value)
    assert seen == list(range(BACKLOG))


def test_observations_too_large_together_for_one_post_go_in_smaller_ones_each_of_them():
    """A slow line gathers several in one post, past the most bytes a server takes of one, where each fits alone."""
    copy = _copy(_Keeps, {SeqFlags.INFER: "act", SeqFlags.OBSERVE: "update", SeqFlags.ON_EPISODE: "begin"})
    app = serving.App(copy.call, copy=copy, limit=400_000)
    take, rng = app._plane.observe, np.random.default_rng(0)

    async def slow(raw, kind, **of):
        await asyncio.sleep(0.2)                         # each post's answer late, so the ones behind it gather
        return await take(raw, kind, **of)

    app._plane.observe = slow
    with _serving(app) as url:
        policy = sequence_ai.connect(url, timeout_s=60)
        for k in range(60):
            policy.observe({"x": np.int64(k), "points": rng.integers(0, 255, 100_000, dtype=np.uint8)})
        for made in range(60, 80):              # taken over more than 5 s, the newest is too old to act on: seen again
            try:
                seen = policy.act()["seen"]
                break
            except sequence_ai.Unavailable:
                policy.observe({"x": np.int64(made)})
        assert seen == list(range(made))
        policy.close()


@pytest.mark.parametrize("behind_s", [0.0, 0.005, 0.01, 0.015])
def test_an_episode_whose_first_observations_are_too_large_together_has_each_of_them(behind_s):
    """Made before its stream had room for any, they went in one post, past the most bytes a server takes of one. It was
    refused before anything of it was kept, so the episode began with what went behind it, and its policy had none of
    the observations before, with no error."""
    copy = _copy(_Keeps, {SeqFlags.INFER: "act", SeqFlags.OBSERVE: "update", SeqFlags.ON_EPISODE: "begin"})
    app, rng = serving.App(copy.call, copy=copy, limit=400_000), np.random.default_rng(0)
    with _serving(app) as url:
        policy = sequence_ai.connect(url, timeout_s=30)
        policy._t._ensure_connected()
        worker, go = policy._t._worker, threading.Event()
        room = worker.room
        worker.room = lambda wait_s=0.0: room(wait_s) if go.is_set() else bool(time.sleep(min(wait_s, 0.01)))
        for k in range(8):
            policy.observe({"x": np.int64(k), "points": rng.integers(0, 255, 100_000, dtype=np.uint8)})
        time.sleep(0.2)
        go.set()
        time.sleep(behind_s)
        for k in range(8, 12):
            policy.observe({"x": np.int64(k)})
        assert policy.act()["seen"] == list(range(12))
        policy.close()


class _Ways:
    """The way to the server at `url` of each of a robot's lines, in the order their streams opened: what the robot
    sends goes on at that line's `rate`, in bytes a second. A line may be cut, and none opens while `back` is clear."""

    def __init__(self, url: str) -> None:
        self._to, self._listener = int(url.rsplit(":", 1)[1].split("/")[0]), socket.create_server(("127.0.0.1", 0))
        self.url, self.lines, self.back = f"http://127.0.0.1:{self._listener.getsockname()[1]}", [], threading.Event()
        self.back.set()
        threading.Thread(target=self._take, daemon=True).start()

    def _take(self) -> None:
        while True:
            try:
                robot, _ = self._listener.accept()
            except OSError:
                return
            if not self.back.is_set():
                robot.close()
                continue
            line = SimpleNamespace(rate=1e9, ends=(robot, socket.create_connection(("127.0.0.1", self._to))))
            for source, sink in (line.ends, line.ends[::-1]):
                threading.Thread(target=self._carry, args=(line, source, sink), daemon=True).start()

    def _carry(self, line: SimpleNamespace, source: socket.socket, sink: socket.socket) -> None:
        up, free = source is line.ends[0], 0.0
        try:
            while data := source.recv(4096):
                if up and data.startswith(b"GET /stream"):
                    self.lines.append(line)
                if up:
                    free = max(free, time.monotonic()) + len(data) / line.rate
                    time.sleep(max(0.0, free - time.monotonic()))
                sink.sendall(data)
        except OSError:
            pass
        self.cut(line)

    def cut(self, line: SimpleNamespace) -> None:
        for end in line.ends:
            try:
                end.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            end.close()

    def close(self) -> None:
        let_go(self._listener)
        for line in self.lines:
            self.cut(line)


def _until(there) -> None:
    end = time.monotonic() + 20.0
    while not there():
        assert time.monotonic() < end, "it never came"
        time.sleep(0.005)


@_bound
def test_a_robot_on_two_lines_has_each_observation_read_after_its_server_had_no_room():
    """One goes up its slow line alone, as the fast one is cut for a moment, and takes longer than an act's server waits
    for it. The next was asked about on the fast one, back by then - has it room for it? - and the server, asked past
    one it had not, took that one for given up: its policy never had it, and the robot's episode began anew."""
    copy = _copy(_Keeps, {SeqFlags.INFER: "act", SeqFlags.OBSERVE: "update", SeqFlags.ON_EPISODE: "begin"})
    app = serving.App(copy.call, copy=copy)
    app._plane.store._max_frames, app._plane.store._wait_s = 2, 1.0      # 3 s, as it is: the slow line takes 4 here
    held = _Held(app)
    with _serving(app) as url:
        ways = _Ways(url)
        policy = sequence_ai.connect(ways.url, lines=[_LOOPBACK, _LOOPBACK], timeout_s=30)
        try:
            for k in range(4):
                policy.observe({"x": np.int64(k)})
            stream = policy._t._stream
            _until(lambda: stream._full and len(ways.lines) == 2)         # no room for some of them, as none is read
            held.go.set()
            _until(lambda: not any(stream._pending.values()))
            fast, slow = ways.lines
            ways.back.clear()
            ways.cut(fast)
            slow.rate = 250_000
            policy.observe({"x": np.int64(4), "cam": np.random.default_rng(0).integers(0, 256, 1_000_000, np.uint8)})
            _until(lambda: any(4 in flying for flying in stream._flying.values()))
            ways.back.set()
            _until(lambda: len(ways.lines) == 3 and all(line["open"] for line in policy.stats()["lines"]))
            policy.observe({"x": np.int64(5)})
            assert policy.act()["seen"] == list(range(6))
        finally:
            policy.close()
            ways.close()


@_bound
def test_a_robot_on_two_lines_goes_on_as_soon_as_one_of_them_says_there_is_no_room():
    """A post goes up each line. Its fast one had the server's word at once, and what it had no room for went again only
    once the slow one had brought it there too, to be refused as well: a robot of a fast line and a slow one went at the
    slow one's pace, whenever its server was full."""
    copy = _copy(_Keeps, {SeqFlags.INFER: "act", SeqFlags.OBSERVE: "update", SeqFlags.ON_EPISODE: "begin"})
    app, rng = serving.App(copy.call, copy=copy), np.random.default_rng(0)
    app._plane.store._max_frames = 2                                     # refuses each post of more
    with _serving(app) as url:
        ways = _Ways(url)
        policy = sequence_ai.connect(ways.url, lines=[_LOOPBACK, _LOOPBACK], timeout_s=30)
        try:
            policy.observe({"x": np.int64(0)})
            assert policy.act()["seen"] == [0]
            _until(lambda: len(ways.lines) == 2 and all(line["open"] for line in policy.stats()["lines"]))
            ways.lines[1].rate = 40_000                                  # 8 s for what follows
            began = time.monotonic()
            for k in range(1, 9):
                policy.observe({"x": np.int64(k), "cam": rng.integers(0, 256, 40_000, np.uint8)})
            assert policy.act()["seen"] == list(range(9))
            assert time.monotonic() - began < 4.0
        finally:
            policy.close()
            ways.close()
