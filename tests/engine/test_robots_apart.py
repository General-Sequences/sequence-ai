# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
Each robot's episodes on serve() are its own, whatever it names them - whatever serves it, a plain function or a
@seq.policy class, each alone and batching, a class with an observe function -: two robots that use one name at once,
and a robot started again under its last run's name, act on their own observations; one ends, and fails, no episode but
its own. A robot is told apart by the session its client makes for each connection (X-Seq-Session): no boundary for
security. One that names none has the name alone, as before. A robot reads the id it gave - in each refusal, its end's
answer and the recorders' window; the policy's episode.id begins with it, and no two robots' are the same.

    python -m pytest -q tests/engine/test_robots_apart.py
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("sequence_ai.base")         # serve() takes each robot's stream, which needs sequence-base

from sequence_ai.base import SeqFlags  # noqa: E402
from sequence_ai.engine.data_plane import kept_id  # noqa: E402
from sequence_ai.engine.serve import App  # noqa: E402
from sequence_ai.network import msgpack_io  # noqa: E402
from tests.engine.test_episodes import _copy  # noqa: E402
from tests.engine.test_newest_observation import KINDS, SEEN, _app  # noqa: E402
from tests.engine.test_serve import _ACT, _OBSERVE, _request, _run  # noqa: E402

A, B = "a" * 32, "b" * 32                    # two robots' sessions, as their clients make them


def _of(robot: str, headers) -> list:
    return [*headers, *([("X-Seq-Session", robot)] if robot else [])]


async def _post(app: App, robot: str, n: int, value=None, name: str = "left-arm") -> tuple:
    """Observation `n` of the robot's episode `name`, which holds `value` (n unless given)."""
    frame = {"seq": n, "inputs": {"n_user": n if value is None else value}}
    body = msgpack_io.pack({"episode_id": name, "frames": [frame], "skipped": []})
    status, _, said = await _request(app, "POST", "/observe", body, headers=_of(robot, _OBSERVE))
    return status, json.loads(said)


async def _act(app: App, robot: str, seq: int, name: str = "left-arm") -> tuple:
    call = json.dumps({"call": "act", "episode_id": name, "seq": seq}).encode()
    status, _, body = await _request(app, "POST", "/act", call, headers=_of(robot, _ACT))
    return (status, msgpack_io.unpack(body)["outputs"]) if status == 200 else (status, json.loads(body))


async def _end(app: App, robot: str, name: str = "left-arm") -> tuple:
    body = json.dumps({"episode_id": name}).encode()
    status, _, said = await _request(app, "POST", "/act/episode_end", body, headers=_of(robot, _ACT))
    return status, json.loads(said)


@pytest.mark.parametrize("kind", list(KINDS))
def test_two_robots_that_use_one_name_each_act_on_their_own_observations_and_end_their_own(kind):
    async def go():
        app = _app(kind)
        try:
            for robot, value in ((A, 1), (B, 100)):
                assert await _post(app, robot, 0, value) == (200, {"through": 0})
                assert await _act(app, robot, 1) == (200, {"from": value})
            for robot, value in ((B, 101), (A, 2)):
                assert (await _post(app, robot, 1, value))[0] == 200
                assert await _act(app, robot, 2) == (200, {"from": value})
            assert await _end(app, A) == (200, {"ok": True, "episode_id": "left-arm"})
            assert await _act(app, B, 2) == (200, {"from": 101})
            assert (await _post(app, A, 0, 3))[0] == 200     # its next of that name
            assert await _act(app, A, 1) == (200, {"from": 3})
        finally:
            app.close()
    _run(go())


@pytest.mark.parametrize("kind", list(KINDS))
def test_a_robot_started_again_under_its_last_runs_name_acts_on_its_own_observations(kind):
    """The last run was killed, its episode of five observations left open."""
    async def go():
        app = _app(kind)
        try:
            for n in range(5):
                assert (await _post(app, A, n))[0] == 200
            assert await _act(app, A, 5) == (200, {"from": 4})
            for n, value in enumerate((100, 101)):
                assert await _post(app, B, n, value) == (200, {"through": n})
                assert await _act(app, B, n + 1) == (200, {"from": value})
        finally:
            app.close()
    _run(go())


@pytest.mark.parametrize("kind", list(KINDS))
def test_an_episode_that_fails_is_its_robots_alone_and_says_the_id_its_robot_gave(kind):
    """A robot's observation that does not read, and one whose newest it left out: nothing said of either names more
    than the robot did."""
    async def go():
        app = _app(kind)
        try:
            for robot in (A, B):
                assert (await _post(app, robot, 0))[0] == 200
                assert await _act(app, robot, 1) == (200, {"from": 0})
            bad = json.dumps({"episode_id": "left-arm", "frames": [{"seq": 1}]}).encode()
            json_kind = [(k, "application/json" if k.lower() == "content-type" else v) for k, v in _OBSERVE]
            status, _, said = await _request(app, "POST", "/observe", bad, headers=_of(A, json_kind))
            refused = [(status, json.loads(said)), await _act(app, A, 2), await _act(app, A, 2)]
            assert [s for s, _ in refused] == [400, 400, 400]
            assert (await _post(app, B, 1, 7))[0] == 200     # the other robot's goes on
            assert await _act(app, B, 2) == (200, {"from": 7})
            missing = await _act(app, B, 9)
            assert missing[0] == 409 and missing[1]["details"] == {"reason": "frames_missing", "from": 2}
            assert "episode left-arm " in missing[1]["detail"]
            none = await _act(app, A, 0, name="right-arm")      # 500 of a class that observes: its own KeyError
            assert kind in SEEN or (none[0] == 400 and "right-arm" in none[1]["detail"])
            marks = [kept_id("", robot) for robot in (A, B)]
            assert not any(mark in json.dumps(said) for mark in marks for _, said in [*refused, missing, none])
        finally:
            app.close()
    _run(go())


@pytest.mark.parametrize("kind", SEEN)
def test_a_lost_episodes_id_in_its_refusal_is_the_one_its_robot_gave(kind):
    async def go():
        app = _app(kind)
        try:
            assert (await _post(app, A, 0))[0] == 200
            assert (await _act(app, A, 1))[0] == 200
            skips = msgpack_io.pack({"episode_id": "left-arm", "skipped": [1],
                                     "frames": [{"seq": 2, "inputs": {"n_user": 2}}]})
            await _request(app, "POST", "/observe", skips, headers=_of(A, _OBSERVE))
            status, said = await _act(app, A, 3)
            assert status == 409 and said["details"]["reason"] == "episode_lost"
            assert said["details"]["episode_id"] == "left-arm" and "of episode left-arm did not reach" in said["detail"]
        finally:
            app.close()
    _run(go())


class _Says:
    """A class that answers its episode's id, and fails naming it where its observation says so."""

    def act(self, obs, episode):
        if obs["n_user"] < 0:
            raise RuntimeError(f"episode {episode.id} went below zero")
        return {"id": episode.id}


def _says() -> App:
    copy = _copy(_Says, {SeqFlags.INFER: "act"})
    return App(copy.call, copy=copy)


def test_the_policys_episode_id_begins_with_its_robots_and_is_no_other_robots():
    async def go():
        app = _says()
        try:
            ids = {}
            for robot in (A, B, ""):
                for name in ("left-arm", "right-arm"):
                    assert (await _post(app, robot, 0, name=name))[0] == 200
                    ids[robot, name] = (await _act(app, robot, 1, name=name))[1]["id"]
            assert len(set(ids.values())) == 6
            assert all(ids[robot, name] == f"{name}{kept_id('', robot)}" for robot, name in ids)
            assert len(kept_id("", A)) == 33 and kept_id("left-arm", "") == "left-arm" == ids["", "left-arm"]
            assert (await _post(app, A, 1, -1))[0] == 200
            status, said = await _act(app, A, 2)             # nor does what its policy raised say more of it
            assert status == 500 and said["details"]["exception"]["message"] == "episode left-arm went below zero"
            assert kept_id("", A) not in json.dumps(said)
        finally:
            app.close()
    _run(go())


@pytest.mark.parametrize("kind", list(KINDS))
def test_robots_that_name_no_session_have_the_name_alone(kind):
    """A client that is not the platform's: one sent again is told from no other's, as before."""
    async def go():
        app = _app(kind)
        try:
            assert (await _post(app, "", 0, 1))[0] == 200
            assert (await _post(app, "", 0, 100))[0] == 200
            assert await _act(app, "", 1) == (200, {"from": 1})
            assert (await _post(app, A, 0, 5))[0] == 200     # and one that names a session is apart from them
            assert await _act(app, A, 1) == (200, {"from": 5})
            assert await _end(app, A) == (200, {"ok": True, "episode_id": "left-arm"})
            assert await _act(app, "", 1) == (200, {"from": 1})
        finally:
            app.close()
    _run(go())


def test_a_client_that_names_its_session_on_its_acts_alone_is_told_to_name_it_on_each_request():
    async def go():
        app = _app("a function")
        app._plane.store._wait_s = 0.2
        try:
            assert (await _post(app, "", 0, 1))[0] == 200
            status, said = await _act(app, A, 1)
            assert status == 409 and said["details"] == {"reason": "frames_missing", "from": 0}
            assert "sends it with each of its requests, or with none" in said["detail"]
            assert await _act(app, "", 1) == (200, {"from": 1})
            status, said = await _act(app, B, 1, name="right-arm")     # no one's: nothing said of sessions
            assert status == 409 and "X-Seq-Session" not in said["detail"]
        finally:
            app.close()
    _run(go())


# An end that names no robot: a client of serve()'s own HTTP that names its robot (X-Seq-Session) on its posts and acts
# and not on POST /act/episode_end. WHY: the end ended the episode kept under the id alone, which no robot that names
# itself has (kept_id), and answered 200 all the same: the robot's next episode of that id acted on the last one's
# observations.
@pytest.mark.parametrize("kind", list(KINDS))
def test_an_end_that_names_no_robot_ends_the_one_robots_episode_of_that_id(kind):
    """Its next episode of that id acts on its own observations. Fails on the end as it was: from 1, the ended one's."""
    async def go():
        app = _app(kind)
        try:
            assert (await _post(app, A, 0, 1))[0] == 200
            assert await _act(app, A, 1) == (200, {"from": 1})
            assert await _end(app, "") == (200, {"ok": True, "episode_id": "left-arm"})
            assert (await _post(app, A, 0, 2))[0] == 200     # its next episode of that name, from observation 0
            assert await _act(app, A, 1) == (200, {"from": 2})
        finally:
            app.close()
    _run(go())


def test_an_end_that_names_no_robot_where_robots_of_two_names_keep_that_id_is_told_to_name_its_robot():
    """Which of theirs it ends is not said: refused, theirs kept, until it names one - or one is left. Fails on the end
    as it was: 200, and neither ended."""
    async def go():
        app = _app("a function")
        try:
            for robot, value in ((A, 1), (B, 100)):
                assert (await _post(app, robot, 0, value))[0] == 200
                assert await _act(app, robot, 1) == (200, {"from": value})
            status, said = await _end(app, "")
            assert (status, said["details"]) == (400, {"reason": "session"}), said
            assert "X-Seq-Session" in said["detail"] and "'left-arm'" in said["detail"], said["detail"]
            assert await _act(app, A, 1) == (200, {"from": 1})
            assert await _act(app, B, 1) == (200, {"from": 100})
            assert await _end(app, A) == (200, {"ok": True, "episode_id": "left-arm"})
            assert await _end(app, "") == (200, {"ok": True, "episode_id": "left-arm"})     # B's, the one left
            assert (await _post(app, B, 0, 101))[0] == 200
            assert await _act(app, B, 1) == (200, {"from": 101})
            assert (await _post(app, "", 0, 7))[0] == 200     # one that names none: its own, by the id alone
            assert (await _post(app, A, 0, 3))[0] == 200
            assert await _end(app, "") == (200, {"ok": True, "episode_id": "left-arm"})
            assert await _act(app, A, 1) == (200, {"from": 3})
        finally:
            app.close()
    _run(go())


def test_a_session_too_long_to_name_a_robot_names_none():
    async def go():
        app = _app("a function")
        try:
            assert (await _post(app, "s" * 129, 0, 1))[0] == 200
            assert await _act(app, "", 1) == (200, {"from": 1})
            assert (await _post(app, "s" * 128, 0, 2))[0] == 200
            assert await _act(app, "s" * 128, 1) == (200, {"from": 2})
        finally:
            app.close()
    _run(go())


def test_the_recorders_window_has_each_step_under_its_robot_and_the_id_it_gave():
    """From its first observation, before any act: each said which robot's it was only once that robot had acted."""
    async def go():
        app = App(lambda obs: {"from": obs["n_user"]}, record=True)
        kept = []
        app._window._keep = kept.append
        try:
            for robot, value in ((A, 1), (B, 100)):
                assert (await _post(app, robot, 0, value))[0] == 200
                assert await _act(app, robot, 1) == (200, {"from": value})
        finally:
            app.close()
        assert [(one["t"], one["robot"], one["episode"], one["step"]) for one in kept] == [
            (what, robot, "left-arm", step) for robot in (A, B) for what, step in (("observe", 0), ("act", 1))]
        assert [one["observation"]["n_user"] for one in kept if one["t"] == "observe"] == [1, 100]
    _run(go())


def test_what_a_server_knows_of_robots_gone_is_bounded():
    async def go():
        app = _app("a function")
        app._plane._WHOSE_MOST = 8
        try:
            for i in range(50):
                assert (await _post(app, f"{i:032d}", 0, i))[0] == 200
                assert await _act(app, f"{i:032d}", 1) == (200, {"from": i})
            assert len(app._plane._known) == 8
            assert await _act(app, f"{0:032d}", 1) == (200, {"from": 0})     # one it knew no more acts as ever
        finally:
            app.close()
    _run(go())
