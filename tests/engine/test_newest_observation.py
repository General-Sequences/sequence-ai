# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
An act on serve() is answered from the newest observation its robot made before it, or from a newer one, and never from
an older one - whatever serves it: a plain function and a @seq.policy class, each alone and batching, and a class with
an observe function.

A robot leaves an observation out (a post's `skipped`) where a newer one stood behind it before it was sent - its SDK,
on a way up slower than it observes (observe_stream.ObserveStream._newest) - and where the server had no room for it
(413). An act asked right after the first waits until the newer one reaches the policy; one asked after the second, and
no newer one, is told to observe again, by an error no client tries again by itself. So is one whose newest observation
the policy could not read, its video following a gap in its stream: it waits for the next keyframe. A class with an
observe function would never be handed what was left out, or what does not decode, and would go on without it: its
episode is lost, and its robot's client starts another.
In 0.67.0 every act here is answered from observation 0, with no error. Three robots of 1.8 MB a second each on 1 MB/s,
so: 20 of 53 acts of a function that batches, 22 of 53 of one that does not.

    python -m pytest -q tests/engine/test_newest_observation.py
"""
from __future__ import annotations

import asyncio
import json
import time

import pytest

pytest.importorskip("sequence_ai.base")         # serve() takes each robot's stream, which needs sequence-base

from sequence_ai.base import SeqFlags  # noqa: E402
from sequence_ai.engine.serve import App  # noqa: E402
from sequence_ai.network import msgpack_io  # noqa: E402
from tests.engine.test_episodes import _copy  # noqa: E402
from tests.engine.test_serve import _ACT, _OBSERVE, _request, _run  # noqa: E402


class _Latest:
    def act(self, obs):
        return {"from": obs["n_user"]}


class _LatestInBatches:
    def act(self, obs):
        return [{"from": o["n_user"]} for o in obs]


class _Seen:
    def see(self, obs, episode):
        episode.state["n_user"] = obs["n_user"]

    def act(self, episode):
        return {"from": episode.state["n_user"]}


class _SeenInBatches(_Seen):
    def act(self, episode):
        return [{"from": e.state["n_user"]} for e in episode]


for _cls in (_LatestInBatches, _SeenInBatches):
    _cls.act.__seq_concurrent__ = {"sizes": [1, 2, 4], "collate": False}
SEES = {SeqFlags.INFER: "act", SeqFlags.OBSERVE: "see"}
KINDS = {"a function": (lambda obs: {"from": obs["n_user"]}, None),
         "a function that batches": (lambda obs: [{"from": o["n_user"]} for o in obs], [1, 2, 4]),
         "a class": (_Latest, {SeqFlags.INFER: "act"}),
         "a class that batches": (_LatestInBatches, {SeqFlags.INFER: "act"}),
         "a class with an observe function": (_Seen, SEES),
         "a class with an observe function that batches": (_SeenInBatches, SEES)}


def _app(kind: str) -> App:
    policy, more = KINDS[kind]
    if not isinstance(policy, type):
        return App(policy, batch=more)
    copy = _copy(policy, more)
    return App(copy.call, copy=copy, batch=copy.batch)


SEEN = [kind for kind in KINDS if "observe function" in kind]
LATEST = [kind for kind in KINDS if kind not in SEEN]


async def _post(app: App, frames: list, skipped: list = (), **more) -> tuple:
    """Observations of "e1" by their numbers, and the numbers it leaves out, as its robot posts them; `more`: a camera
    frame of each, in order, by its key."""
    body = {"episode_id": "e1", "skipped": [*skipped], "frames": [
        {"seq": n, "inputs": {"n_user": n, **{key: values[i] for key, values in more.items()}}}
        for i, n in enumerate(frames)]}
    status, _, said = await _request(app, "POST", "/observe", msgpack_io.pack(body), headers=_OBSERVE)
    return status, json.loads(said)


async def _act(app: App, seq: int, **more) -> tuple:
    call = json.dumps({"call": "act", "episode_id": "e1", "seq": seq, **more}).encode()
    status, _, body = await _request(app, "POST", "/act", call, headers=_ACT)
    return (status, msgpack_io.unpack(body)["outputs"]) if status == 200 else (status, json.loads(body))


async def _lost_until_its_end(app: App, why: str, seq: int, **more) -> None:
    """Each act of "e1" is answered 409 episode_lost, saying `why`, whatever is observed, until its robot ends it."""
    for n in (seq, seq + 1):
        status, said = await _act(app, n)
        assert status == 409, (status, said)
        assert said["details"] == {"reason": "episode_lost", "episode_id": "e1", "cause": "observation_lost"}
        assert said["detail"] == (f"an observation of episode e1 did not reach its policy ({why}); start a new "
                                  "episode, with a new episode_id")
        assert (await _post(app, [n]))[0] == 200
    end = json.dumps({"episode_id": "e1"}).encode()
    assert (await _request(app, "POST", "/act/episode_end", end, headers=_ACT))[0] == 200
    assert (await _post(app, [0], **more))[0] == 200
    assert await _act(app, 1) == (200, {"from": 0})


@pytest.mark.parametrize("kind", LATEST)
def test_an_act_waits_for_the_newer_observation_its_newest_was_left_out_for(kind):
    """Its robot's observation 1 was left out for 2, which the policy has not read yet as the act at 2 comes."""
    async def go():
        app = _app(kind)
        copy, free = app._plane.copy, asyncio.Event()
        read = copy.observe

        async def slow(*args):
            await free.wait()
            return await read(*args)

        copy.observe = slow
        try:
            free.set()
            assert (await _post(app, [0]))[0] == 200
            assert await _act(app, 1) == (200, {"from": 0})
            free.clear()
            assert (await _post(app, [2], skipped=[1]))[0] == 200
            act = asyncio.ensure_future(_act(app, 2))
            await asyncio.sleep(0.2)
            assert not act.done(), act.result()
            free.set()
            assert await act == (200, {"from": 2})
            assert await _act(app, 3) == (200, {"from": 2})
        finally:
            free.set()
            app.close()

    _run(go())


@pytest.mark.parametrize("kind", SEEN)
def test_an_observe_function_is_never_left_an_observation_short(kind):
    """Left out for a newer one, and for want of room: either way it would be handed what came after alone."""
    async def go():
        app = _app(kind)
        store = app._plane.store
        try:
            assert (await _post(app, [0]))[0] == 200
            assert await _act(app, 1) == (200, {"from": 0})
            assert (await _post(app, [2], skipped=[1]))[0] == 200
            await _lost_until_its_end(app, "observation 1 was left out", 2)
            room, store._max_worker = store._max_worker, 1
            status, refused = await _post(app, [1])
            assert status == 413
            store._max_worker = room
            assert (await _post(app, [], skipped=[1]))[0] == 200
            await _lost_until_its_end(app, f"observation 1 was left out: {refused['detail']}", 2)
        finally:
            app.close()

    _run(go())


@pytest.mark.parametrize("kind", LATEST)
def test_an_act_whose_newest_observation_the_server_had_no_room_for_is_not_answered_from_before_it(kind, monkeypatch):
    """Told at once to observe again, once none newer came for a moment - and answered from the newer one as soon as it
    does."""
    monkeypatch.setattr("sequence_ai.engine.stream._NEWER_S", 0.2, raising=False)

    async def go():
        app = _app(kind)
        store = app._plane.store
        try:
            assert (await _post(app, [0]))[0] == 200
            assert await _act(app, 1) == (200, {"from": 0})
            room, store._max_worker = store._max_worker, 1         # what other robots' observations fill
            status, refused = await _post(app, [1])
            assert (status, refused["details"]) == (413, {"reason": "frames_over_limit"})
            store._max_worker = room
            assert (await _post(app, [], skipped=[1]))[0] == 200
            status, said = await _act(app, 2)
            assert status == 409, (status, said)
            assert (said["code"], said["retryable"]) == ("conflict", False)
            assert said["details"] == {"reason": "observation_left_out", "observation": 1}
            assert said["detail"] == (f"observation 1 of episode e1 was not taken ({refused['detail']}), and no newer "
                                      "one came: observe() again, then act()")
            act = asyncio.ensure_future(_act(app, 2))
            await asyncio.sleep(0.1)
            assert not act.done(), act.result()
            assert (await _post(app, [2]))[0] == 200
            assert await act == (200, {"from": 2})
        finally:
            app.close()

    _run(go())


# ── video ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

class _Camera:
    """A robot's camera stream as its SDK encodes it, its clock still: a keyframe first, then where one is asked for."""

    def __init__(self):
        marked = pytest.importorskip("sequence_ai.base.codec.marked")
        pytest.importorskip("av")
        self._np = pytest.importorskip("numpy")
        self._encoder, self._shade = marked.encoder("video", clock=lambda: 0.0), 0

    def frame(self, keyframe: bool = False) -> dict:
        if keyframe:
            self._encoder.force_keyframe()
        self._shade += 5
        out = self._encoder.encode(self._np.full((48, 64, 3), self._shade, self._np.uint8))
        assert out["kf"] is (keyframe or self._shade == 5)
        return out


@pytest.mark.parametrize("kind", LATEST)
def test_an_act_whose_newest_observations_video_follows_a_gap_waits_for_the_next_keyframe(kind, monkeypatch):
    """It cannot be decoded, and the policy's newest is from before it. Where no newer one comes, the act is told to
    observe again - at once, to a robot that sends its newest again by itself."""
    monkeypatch.setattr("sequence_ai.engine.stream._NEWER_S", 0.5, raising=False)

    async def go():
        app, camera = _app(kind), _Camera()
        try:
            assert (await _post(app, [0], cam_user=[camera.frame()]))[0] == 200
            assert await _act(app, 1) == (200, {"from": 0})
            camera.frame()                                         # one the server never got
            assert (await _post(app, [1], cam_user=[camera.frame()]))[0] == 200
            for more, least, most in (({}, 0.4, 2.0), ({"resends": True}, 0.0, 0.3)):
                asked = time.monotonic()
                status, said = await _act(app, 2, **more)
                assert status == 409, (status, said)
                assert least <= time.monotonic() - asked < most
                assert said["details"] == {"reason": "observation_left_out", "observation": 1}
                assert said["detail"] == ("observation 1 of episode e1 was not taken (its video follows a gap in its "
                                          "stream, and is no keyframe), and no newer one came: observe() again, then "
                                          "act()")
            assert await _act(app, 1) == (200, {"from": 0})        # asked before it: from what came before it
            act = asyncio.ensure_future(_act(app, 2))
            await asyncio.sleep(0.1)
            assert (await _post(app, [2], cam_user=[camera.frame()]))[0] == 200     # no keyframe either
            await asyncio.sleep(0.1)
            assert not act.done(), act.result()
            assert (await _post(app, [3], cam_user=[camera.frame(keyframe=True)]))[0] == 200
            assert await act == (200, {"from": 3})
            assert (await _post(app, [4], cam_user=[camera.frame()]))[0] == 200
            assert await _act(app, 5) == (200, {"from": 4})
        finally:
            app.close()

    _run(go())


@pytest.mark.parametrize("kind", SEEN)
def test_an_observe_function_is_never_left_a_frame_of_video_short(kind):
    async def go():
        app, camera = _app(kind), _Camera()
        try:
            assert (await _post(app, [0], cam_user=[camera.frame()]))[0] == 200
            assert await _act(app, 1) == (200, {"from": 0})
            camera.frame()                                         # one the server never got
            assert (await _post(app, [1], cam_user=[camera.frame()]))[0] == 200
            await _lost_until_its_end(app, "frame 1's video follows a gap in its stream and is no keyframe, so the "
                                           "policy's observe function cannot be handed it", 2,
                                      cam_user=[camera.frame(keyframe=True)])
        finally:
            app.close()

    _run(go())


@pytest.mark.parametrize("kind", KINDS)
def test_whole_video_never_has_an_act_wait(kind):
    """Two cameras of different keyframes, posted one frame or several at a time, out of order too: each act is answered
    at once, from its newest."""
    async def go():
        app = _app(kind)
        cameras = {"left_user": _Camera(), "right_user": _Camera()}
        waited = []
        try:
            n = 0
            for size in (1, 1, 3, 2, 1, 5, 1, 1):
                frames = [{key: camera.frame(keyframe=(n + i) % period == 0 and n + i > 0)
                           for (key, camera), period in zip(cameras.items(), (7, 4))} for i in range(size)]
                posts = [([n + i], {key: [one[key]] for key in one}) for i, one in enumerate(frames)]
                for numbers, more in reversed(posts) if n else posts:
                    assert (await _post(app, numbers, **more))[0] == 200
                n += size
                asked = time.monotonic()
                assert await _act(app, n) == (200, {"from": n - 1})
                waited.append(time.monotonic() - asked)
        finally:
            app.close()
        assert max(waited) < 0.5, waited

    _run(go())
