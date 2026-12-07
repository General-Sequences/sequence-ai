# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
serve()'s answer to a robot that asks whether there is room for an observation it was refused (GET /observe/room): what
the observation's post would meet, at once and for a few bytes - of the robot's own episodes alone, another's reading as
one not there - and 400 for a question that does not read. A robot's client asks in place of sending the observation
again: while the policy reads nothing, nothing more of it goes up.

    python -m pytest -q tests/engine/test_room.py
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from urllib.parse import urlencode

import pytest

pytest.importorskip("sequence_ai.base")         # serve() takes each robot's stream, which needs sequence-base

import sequence_ai  # noqa: E402
from sequence_ai.engine.serve import ROOM_FORMAT, App  # noqa: E402
from sequence_ai.engine.stream import StreamStore  # noqa: E402
from sequence_ai.network import msgpack_io  # noqa: E402
from tests.engine.test_robots_apart import A, B, _of  # noqa: E402
from tests.engine.test_serve import _OBSERVE, _request, _run  # noqa: E402


class _Reads:
    """An app whose policy reads no observation until it is let go, as while it starts."""

    def __init__(self, app: App, **store) -> None:
        self.app, self.go, take = app, False, app._plane.copy.observe

        async def held(episode, frames, handed):
            while not self.go:
                await asyncio.sleep(0.005)
            return await take(episode, frames, handed)

        app._plane.copy.observe = held
        if store:
            app._plane.store = StreamStore(**store)


async def _ask(app: App, robot: str, episode="pick", seq=0, size=10, **more) -> tuple:
    query = urlencode({"episode_id": episode, "seq": seq, "bytes": size, **more})
    status, headers, body = await _request(app, "GET", f"/observe/room?{query}", headers=_of(robot, []))
    return status, json.loads(body)


async def _post(app: App, robot: str, n: int, size: int = 10, episode: str = "pick") -> int:
    frame = {"seq": n, "inputs": {"x": b"x" * size}}
    body = msgpack_io.pack({"episode_id": episode, "frames": [frame], "skipped": []})
    return (await _request(app, "POST", "/observe", body, headers=_of(robot, _OBSERVE)))[0]


def test_it_says_what_the_observations_post_would_meet():
    async def go():
        held = _Reads(App(lambda o: 1), max_frames=4, max_bytes=100_000)
        app = held.app
        try:
            assert await _ask(app, A) == (200, {"room": True})                # an episode that would begin with it
            for n in range(4):
                assert await _ask(app, A, seq=n) == (200, {"room": True})
                assert await _post(app, A, n) == 200
            assert await _ask(app, A, seq=4) == (200, {"room": False})        # as many as it keeps
            assert await _post(app, A, 4) == 413
            assert await _ask(app, A, seq=3) == (200, {"room": True})         # one it has takes none
            held.go = True
            for _ in range(400):
                if (await _ask(app, A, seq=4))[1]["room"]:
                    break
                await asyncio.sleep(0.005)
            assert await _post(app, A, 4) == 200
            # by its size too: with another behind it, one past what is kept
            held.go = False
            assert await _ask(app, A, seq=6, size=90_000) == (200, {"room": True})
            assert await _post(app, A, 6, 90_000) == 200
            assert await _ask(app, A, seq=7, size=20_000) == (200, {"room": False})
            assert await _post(app, A, 7, 20_000) == 413
            assert await _ask(app, A, seq=7, size=1_000) == (200, {"room": True})
        finally:
            held.go = True
            app.close()
    _run(go())


def test_a_robot_is_told_of_its_own_episodes_alone():
    """Another's full one reads as one not there, whatever names it; so does one that names no robot."""
    async def go():
        held = _Reads(App(lambda o: 1), max_frames=2)
        app = held.app
        try:
            for n in range(2):
                assert await _post(app, A, n) == 200
            assert await _ask(app, A, seq=2) == (200, {"room": False})
            for robot in (B, ""):
                assert await _ask(app, robot, seq=2) == await _ask(app, robot, "none-such", seq=2) == (
                    200, {"room": True})
            kept = next(iter(app._plane.store._eps))
            assert kept != "pick"
            for robot in (A, B):                          # by what it is kept under: a name of the robot's own
                assert await _ask(app, robot, kept, seq=2) == (200, {"room": True})
            assert list(app._plane.store._eps) == [kept]  # and none was kept for having been asked of
        finally:
            held.go = True
            app.close()
    _run(go())


@pytest.mark.parametrize("query", [
    "", "episode_id=pick", "episode_id=pick&seq=0", "episode_id=pick&bytes=1", "seq=0&bytes=1",
    "episode_id=&seq=0&bytes=1", f"episode_id={'x' * 257}&seq=0&bytes=1",
    "episode_id=pick&seq=-1&bytes=1", "episode_id=pick&seq=one&bytes=1", "episode_id=pick&seq=0&bytes=-1",
    "episode_id=pick&seq=0&bytes=1.5", "episode_id=pick&seq=%C2%B2&bytes=1",
    f"episode_id=pick&seq={'9' * 5000}&bytes=1",
    "episode_id=pick&episode_id=place&seq=0&bytes=1", "episode_id=pick&seq=0&seq=1&bytes=1"])
def test_a_question_that_does_not_read_is_refused(query):
    async def go():
        app = App(lambda o: 1)
        try:
            status, _, body = await _request(app, "GET", f"/observe/room?{query}")
            said = json.loads(body)
            assert (status, said["code"], said["details"]) == (400, "invalid_request", {"reason": "room"})
            assert not app._plane.store._eps
        finally:
            app.close()
    _run(go())


def test_it_is_asked_as_an_observation_is_posted_by_who_may():
    async def go():
        app = App(lambda o: 1, token="sesame")
        try:
            query = "/observe/room?episode_id=pick&seq=0&bytes=1"
            assert (await _request(app, "GET", query))[0] == 401
            allowed = [("Authorization", "Bearer sesame")]
            assert (await _request(app, "GET", query, headers=allowed))[0] == 200
            status, headers, body = await _request(app, "POST", query, headers=allowed)
            assert (status, headers["allow"], body) == (405, "GET", b"GET /observe/room")
            assert ROOM_FORMAT in headers["x-seq-act-formats"].split(", ")
        finally:
            app.close()
    _run(go())


@pytest.mark.parametrize(("frames", "size"), [(240, 8), (120, 200_000)])
def test_while_the_policy_reads_nothing_a_robots_client_sends_nothing_again_and_then_all_goes_in(frames, size):
    """Over the robot's stream, to a policy that takes each observation: refused once for want of room, its client asks,
    and posts again once there is some. The large ones are random bytes, which nothing makes smaller: the worst case."""
    pytest.importorskip("uvicorn")
    pytest.importorskip("httpx")
    from sequence_ai.base import SeqFlags
    from tests.engine.test_episodes import _copy
    from tests.network.test_refused import _Keeps
    from tests.network.test_stream import _serving

    copy = _copy(_Keeps, {SeqFlags.INFER: "act", SeqFlags.OBSERVE: "update", SeqFlags.ON_EPISODE: "begin"})
    held = _Reads(App(copy.call, copy=copy), max_frames=100, max_bytes=16 << 20)
    posted, refused, asked, take = [0], [0], [0], held.app._plane.observe
    room = held.app._plane.room

    async def counted(raw, kind, **kw):
        posted[0] += len(raw)
        try:
            return await take(raw, kind, **kw)
        except Exception:
            refused[0] += 1
            raise

    def counted_room(*a, **kw):
        asked[0] += 1
        return room(*a, **kw)

    held.app._plane.observe, held.app._plane.room = counted, counted_room
    said: list = []
    with _serving(held.app) as url:
        policy = sequence_ai.connect(url, timeout_s=60)
        for k in range(frames):
            policy.observe({"x": k, "points": os.urandom(size)})
        act = threading.Thread(target=lambda: said.append(policy.act()), daemon=True)
        act.start()
        deadline = time.monotonic() + 20
        while asked[0] < 3 and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.5)                              # what was on its way as the first was refused came
        before = (posted[0], refused[0], asked[0])
        time.sleep(2.0)
        after = (posted[0], refused[0], asked[0])
        assert not said and refused[0]
        held.go = True
        act.join(30)
        policy.close()
    assert after[:2] == before[:2]                   # nothing again: it asks, four times a second
    assert before[2] < after[2] <= before[2] + 12
    assert [answer["seen"] for answer in said] == [list(range(frames))]
    assert posted[0] <= 2 * frames * (size + 100)
