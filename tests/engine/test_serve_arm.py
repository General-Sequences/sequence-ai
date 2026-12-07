# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
`sequence serve` takes the arm a robot's acts say (connect(arm=), the contract's ActArm) as the platform's workers take
it: an act's arm checked as the contract has one - one that is not an arm refused, 400 with details.reason "arm" - and
set as its episode's episode.arm before the act, with the arm's model files where this machine keeps an arm's
($SEQ_ARMS_ROOT/arms/<id>, else /opt/seq/arms/<id>), at the path its card names and nowhere else; the
episode keeps it on the acts after, a new episode none until its own acts say one.

    python -m pytest -q tests/engine/test_serve_arm.py
"""
from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("sequence_ai.base")         # serve() takes each robot's stream, which needs sequence-base

from sequence_ai.base import SeqFlags  # noqa: E402
from sequence_ai.engine.serve import App  # noqa: E402
from sequence_ai.network import msgpack_io  # noqa: E402
from tests.engine.test_episodes import _copy  # noqa: E402
from tests.engine.test_serve import _ACT, _OBSERVE, _request, _run  # noqa: E402

# a card as a GS arm URDF makes one, which the contract takes
SO101 = {"id": "so101", "name": "SO-101", "maker": "The Robot Studio", "dof": 2,
         "joints": [{"name": f"joint_{k}", "kind": "revolute", "lower": -1.92, "upper": 1.92,
                     "parent": "base" if k == 1 else f"link_{k - 1}", "child": f"link_{k}",
                     "origin": {"xyz": [0.0, 0.0, 0.2], "rpy": [0.0, 0.0, 0.0]}, "axis": [0.0, 0.0, 1.0]}
                    for k in (1, 2)],
         "hand": {"link": "link_2", "xyz": [0.0, 0.0, 0.05]},
         "gripper": {"id": "so101-gripper", "kind": "one-jaw", "drive": "gripper", "closed": 0.0, "open": 1.75},
         "tcp": {"link": "hand", "xyz": [0, 0, 0.1]}, "reach_m": 0.42,
         "models": [{"kind": "urdf", "family": "urdf", "path": "arm.urdf"}]}


class _ReadsArm:
    """A class whose act says the arm its episode is of, and its arm's files here."""

    def see(self, obs, episode):
        pass

    def act(self, episode):
        arm = episode.arm
        if arm is None:
            return {"arm": None}
        urdf = str(arm.model_path("urdf")) if arm.card.get("models") else None
        return {"arm": arm.id, "urdf": urdf, "left": arm.left.id if arm.left is not None else None}


def _app(arm=None) -> App:
    copy = _copy(_ReadsArm, {SeqFlags.INFER: "act", SeqFlags.OBSERVE: "see"}, arm=arm)
    return App(copy.call, copy=copy, batch=copy.batch)


async def _acts(app: App, episode: str, arms: list) -> list:
    """An episode of one observation before each act, each act saying the arm `arms` names for it (None: none):
    each act's (status, its outputs or what its refusal says)."""
    said = []
    for seq, arm in enumerate(arms):
        body = msgpack_io.pack({"episode_id": episode, "frames": [{"seq": seq, "inputs": {"x_user": seq}}],
                                "skipped": []})
        status, _, answer = await _request(app, "POST", "/observe", body, headers=_OBSERVE)
        assert status == 200, answer
        call = {"call": "act", "episode_id": episode, "seq": seq + 1, **({"arm": arm} if arm is not None else {})}
        status, _, answer = await _request(app, "POST", "/act", json.dumps(call).encode(), headers=_ACT)
        said.append((status, msgpack_io.unpack(answer)["outputs"] if status == 200 else json.loads(answer)))
    return said


def test_an_acts_arm_is_its_episodes_arm_with_its_files_here_and_a_new_episode_has_none(tmp_path, monkeypatch):
    placed = tmp_path / "arms" / "so101" / "arm.urdf"
    placed.parent.mkdir(parents=True)
    placed.write_text("<robot name='so101'/>")
    monkeypatch.setenv("SEQ_ARMS_ROOT", str(tmp_path))

    async def go():
        app = _app()
        return await _acts(app, "e-1", [{"arms": 1, "card": SO101}, None]), await _acts(app, "e-2", [None])

    first, second = _run(go())
    assert first == [(200, {"arm": "so101", "urdf": str(placed), "left": None})] * 2
    assert second == [(200, {"arm": None})]


def test_a_file_is_at_the_path_its_card_names_and_nowhere_else(tmp_path, monkeypatch):
    """Not by its name alone, and not by a path inside an archive: what a card of before GS arms named."""
    from seq.arm import placed

    monkeypatch.setenv("SEQ_ARMS_ROOT", str(tmp_path))
    folder = tmp_path / "arms" / "so101"
    folder.mkdir(parents=True)
    (folder / "arm.urdf").write_text("<robot name='so101'/>")
    one = {"kind": "urdf", "family": "urdf"}
    assert placed({**SO101, "models": [{**one, "path": "arm.urdf"}]}) == {"urdf": folder / "arm.urdf"}
    for path in ("model/arm.urdf", "robots.zip!/arm.urdf", "../so101/arm.urdf", "/arm.urdf"):
        assert placed({**SO101, "models": [{**one, "path": path}]}) == {}, path


def test_an_act_of_an_arm_whose_joints_say_no_places_is_refused():
    bare = {**SO101, "hand": None, "joints": [{"name": j["name"], "kind": j["kind"], "lower": -1.0, "upper": 1.0}
                                              for j in SO101["joints"]]}
    (status, body), = _run(_acts(_app(), "e-1", [{"arms": 1, "card": bare}]))
    assert status == 400 and body["details"]["reason"] == "arm"
    assert "arm so101 says its joints and not where each sits in its chain" in body["detail"]


def test_one_arm_twice_is_its_own_left_and_right():
    card = {"id": "so101", "name": "SO-101", "arms": 1, "dof": 6}
    said = _run(_acts(_app(), "e-1", [{"arms": 2, "card": card, "left": card, "right": card}]))
    assert said == [(200, {"arm": "so101", "urdf": None, "left": "so101"})]


def test_an_arm_that_is_not_one_as_the_contract_has_it_is_refused():
    card = {"id": "so101", "name": "SO-101", "arms": 1, "dof": 6}
    (status, body), = _run(_acts(_app(), "e-1", [{"arms": 2, "card": card}]))       # two arms, with no left or right
    assert status == 400 and body["details"]["reason"] == "arm" and "left" in body["detail"]


def test_an_act_of_another_arm_than_the_policys_is_refused_and_the_same_arm_however_named_is_not():
    """A policy runs on the arm it was made for (@seq.policy(arm=...)): an act that says another arm is refused, 400
    with details.reason "arm", nothing converting one arm into another; one arm twice is the same arm said as <id>:2
    or as <id>+<id>, and a policy that names no arm takes any."""
    so = {"id": "so101", "name": "SO-101", "arms": 1, "dof": 6}
    ur = {"id": "ur5e", "name": "UR5e", "arms": 1, "dof": 6}
    (status, body), = _run(_acts(_app(arm="so101"), "e-1", [{"arms": 1, "card": ur}]))
    assert status == 400 and body["details"]["reason"] == "arm"
    assert "arm ur5e: this policy was made for so101" in body["detail"]
    assert _run(_acts(_app(arm="so101"), "e-1", [{"arms": 1, "card": so}])) == [(200, {"arm": "so101", "urdf": None,
                                                                                       "left": None})]
    twice = {"arms": 2, "card": so, "left": so, "right": so}
    made = {"card": 1, "id": "so101+so101", "name": "SO-101 + SO-101", "arms": 2,
            "pair": {"left": "so101", "right": "so101"}}
    for policy_arm in ("so101:2", "so101+so101"):
        for said in (twice, {"arms": 2, "card": made, "left": so, "right": so}):
            assert _run(_acts(_app(arm=policy_arm), "e-1", [said]))[0][0] == 200, (policy_arm, said["card"]["id"])
    (status, body), = _run(_acts(_app(arm="so101"), "e-1", [twice]))              # one arm is not the arm twice
    assert status == 400 and "arm so101+so101: this policy was made for so101" in body["detail"]
    assert _run(_acts(_app(), "e-1", [{"arms": 1, "card": ur}]))[0][0] == 200      # it names none: any arm


def test_a_policy_that_takes_several_arms_answers_each_and_refuses_another_naming_them():
    """@seq.policy(arm=[...]): an act of any arm the policy takes is answered, one of another refused - 400 with
    details.reason "arm", details.made_for the arms it takes, its words naming them and how a policy takes another - by
    sequence-base's takes_arm, the check the platform's worker and the gateway make too. A pair is taken only as a
    pair, never by its two sides each taken alone."""
    six = ["franka-panda", "ur5e", "kinova3", "kuka-iiwa7", "sawyer", "jaco"]
    ur = {"id": "ur5e", "name": "UR5e", "arms": 1, "dof": 6}
    xarm = {"id": "xarm7", "name": "xArm7", "arms": 1, "dof": 7}
    so = {"id": "so101", "name": "SO-101", "arms": 1, "dof": 6}
    assert _run(_acts(_app(arm=six), "e-1", [{"arms": 1, "card": ur}])) == [(200, {"arm": "ur5e", "urdf": None,
                                                                                   "left": None})]
    (status, body), = _run(_acts(_app(arm=six), "e-1", [{"arms": 1, "card": xarm}]))
    assert status == 400 and body["details"]["reason"] == "arm"
    assert body["details"]["arm"] == "xarm7" and body["details"]["made_for"] == six
    assert body["detail"] == ("arm xarm7: this policy was made for franka-panda, ur5e, kinova3, kuka-iiwa7, sawyer and "
                              "jaco, and runs on those arms alone - nothing converts one arm into another; a policy "
                              "that takes xarm7 too names it in @seq.policy(arm=[...])")
    twice = {"arms": 2, "card": so, "left": so, "right": so}
    (status, body), = _run(_acts(_app(arm=["so101", "ur5e"]), "e-1", [twice]))    # each side alone: not the pair
    assert status == 400 and "arm so101+so101: this policy was made for so101 and ur5e," in body["detail"]
    assert _run(_acts(_app(arm=["ur5e", "so101:2"]), "e-1", [twice]))[0][0] == 200


def test_ping_says_the_arms_the_policy_takes():
    """GET /ping says the arms the policy takes, as @seq.policy(arm=...) names them - one, or several in its order -,
    which a local eval reads to pick its arm as the platform does; nothing for a policy that names none."""

    async def go(arm):
        status, _, body = await _request(_app(arm=arm), "GET", "/ping")
        return status, json.loads(body).get("arm")

    six = ["franka-panda", "ur5e", "kinova3", "kuka-iiwa7", "sawyer", "jaco"]
    assert _run(go(six)) == (200, six)
    assert _run(go("so101")) == (200, "so101")
    assert _run(go(None)) == (200, None)


class _Begins:
    """Notes the arm each episode's @seq.on_episode start reads; its act answers the arm its episode is of."""

    began: list = []

    def on_episode(self, episode):
        if episode.phase == "start":
            _Begins.began.append(episode.arm.id if episode.arm is not None else None)

    def see(self, obs, episode):
        pass

    def act(self, episode):
        return {"arm": episode.arm.id if episode.arm is not None else None}


SO = {"id": "so101", "name": "SO-101", "arms": 1, "dof": 6}
SESSION = [("X-Seq-Session", "robot-1")]          # a robot that names its session, as connect() does


def _begins_app(arm=None) -> App:
    copy = _copy(_Begins, {SeqFlags.INFER: "act", SeqFlags.OBSERVE: "see", SeqFlags.ON_EPISODE: "on_episode"},
                 arm=arm)
    return App(copy.call, copy=copy, batch=copy.batch)


def _post(episode: str, arm=None) -> bytes:
    """The first observation of `episode` as a robot posts it, saying `arm` where one is given."""
    return msgpack_io.pack({"episode_id": episode, "frames": [{"seq": 0, "inputs": {"x_user": 0}}], "skipped": [],
                            **({"arm": arm} if arm is not None else {})})


async def _begun(app: App, episode: str, post_arm=None, act_arm=None) -> tuple:
    """A robot that names its session: one observation of `episode` posted, saying `post_arm` where one is given, then -
    once its @seq.on_episode start has run - the act after it, saying `act_arm` where one is given: (the post's status
    and headers, the arm the start read, the act's status and outputs)."""
    _Begins.began.clear()
    status, headers, answer = await _request(app, "POST", "/observe", _post(episode, post_arm),
                                             headers=_OBSERVE + SESSION)
    assert status == 200, answer
    for _ in range(500):                                  # its frame on the copy, no act of it yet
        if _Begins.began:
            break
        await asyncio.sleep(0.01)
    began = list(_Begins.began)
    call = {"call": "act", "episode_id": episode, "seq": 1, **({"arm": act_arm} if act_arm is not None else {})}
    acted, _, answer = await _request(app, "POST", "/act", json.dumps(call).encode(), headers=_ACT + SESSION)
    return (status, headers), began, (acted, msgpack_io.unpack(answer)["outputs"] if acted == 200 else answer)


def test_a_posts_arm_is_its_episodes_from_its_first_frame_and_its_acts_after_read_it():
    """A robot's post may say its episode's arm before any act of it (the contract's ObserveRequest.arm), to a server
    that names x-seq-arm/1 on its answers: checked as an act's is, and set as the episode's episode.arm before the
    post's frames reach the copy - under the robot's session, as its episode is kept - so its @seq.on_episode start
    reads it, and its acts after, which say none, read it too."""
    (status, headers), began, acted = _run(_begun(_begins_app(), "e-1", post_arm={"arms": 1, "card": SO}))
    assert status == 200 and "x-seq-arm/1" in headers["x-seq-act-formats"].split(", ")
    assert (began, acted) == (["so101"], (200, {"arm": "so101"}))


def test_an_acts_arm_is_the_episodes_it_acts_in_for_a_robot_that_names_its_session():
    """An episode no post said an arm of begins with none; the act that says one sets it, before the act, on the
    episode the act is of - kept under the robot's session - and the act reads it."""
    _, began, acted = _run(_begun(_begins_app(), "e-1", act_arm={"arms": 1, "card": SO}))
    assert (began, acted) == ([None], (200, {"arm": "so101"}))


def test_a_posts_arm_that_is_not_one_or_not_the_policys_is_refused_and_its_episode_goes_on():
    """Refused as an act's arm is - 400, details.reason "arm" - and nothing of the post kept, its episode not failed
    for it: the post sent again without it is taken, and the act after it answered."""
    twice = {"arms": 2, "card": SO}                                                   # two arms, no left or right
    ur = {"arms": 1, "card": {"id": "ur5e", "name": "UR5e", "arms": 1, "dof": 6}}

    async def go(app: App, arm) -> tuple:
        said = []
        for post_arm in (arm, None):
            status, _, answer = await _request(app, "POST", "/observe", _post("e-1", post_arm),
                                               headers=_OBSERVE + SESSION)
            said.append((status, json.loads(answer)))
        call = json.dumps({"call": "act", "episode_id": "e-1", "seq": 1}).encode()
        acted, _, answer = await _request(app, "POST", "/act", call, headers=_ACT + SESSION)
        return said, (acted, answer)

    for app, arm, words in ((_begins_app(), twice, "left"), (_begins_app(arm="so101"), ur, "made for so101")):
        (refused, taken), acted = _run(go(app, arm))
        assert refused[0] == 400 and refused[1]["details"]["reason"] == "arm" and words in refused[1]["detail"], refused
        assert taken[0] == 200 and acted[0] == 200, (taken, acted)
