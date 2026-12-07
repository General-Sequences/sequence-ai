"""
seq.robot_description: a robot as data its arm puts into its observations, format 1 - the URDF whole and its sha256,
its root, its moving joints in the file's order with the numbers the file writes, and the effectors its author names,
checked against the file - the keys a policy that reads it, as the platform's robot agents do, takes it by.

    python -m pytest -q tests/arms/test_description.py
"""
from __future__ import annotations

import hashlib
import json

import pytest

# the arm checks need sequence_ai.base, which needs Python 3.10 or later
pytest.importorskip("sequence_ai.base")

import seq  # noqa: E402
from tests.arms.robots import S1, write_arm  # noqa: E402


def test_format_one_says_the_robot_whole(tmp_path):
    folder = write_arm(tmp_path / "s1")
    said = seq.robot_description(folder / "robot.urdf",
                                 effectors=[{"tip": "port_tcp", "gripper": {"joint": "port_grip", "closed": 0,
                                                                            "open": 0.04}},
                                            {"tip": "star_tcp", "gripper": None}])
    assert list(said) == ["version", "urdf", "urdf_sha256", "root", "joints", "effectors"]
    assert said["version"] == 1 and said["urdf"] == S1
    assert said["urdf_sha256"] == hashlib.sha256(S1.encode()).hexdigest() and said["root"] == "chassis"
    # each moving joint, in the file's order: no fixed one
    assert [j["name"] for j in said["joints"]] == ["lift", "pan", "tilt", "port_shoulder", "port_elbow", "port_wrist",
                                                   "port_grip", "port_grip_follow", "star_shoulder", "star_elbow",
                                                   "star_wrist"]
    by = {j["name"]: j for j in said["joints"]}
    assert by["pan"] == {"name": "pan", "type": "revolute", "parent": "torso", "child": "head", "xyz": [0.0, 0.0, 0.6],
                         "rpy": [0.0, 0.0, 1.5707963], "axis": [0.0, 0.0, 1.0], "lower": -1.57, "upper": 1.57,
                         "velocity": 1.0, "effort": 10.0, "mimic": None}
    assert by["port_wrist"]["lower"] is None and by["port_wrist"]["upper"] is None   # continuous: no end
    assert by["star_wrist"]["velocity"] is None and by["star_wrist"]["effort"] is None   # not said
    assert by["port_grip_follow"]["mimic"] == {"joint": "port_grip", "multiplier": 1.0, "offset": 0.0}
    assert by["port_shoulder"]["rpy"] == [0.0, 0.0, 0.0]                                # no rpy written
    assert said["effectors"] == [{"tip": "port_tcp", "gripper": {"joint": "port_grip", "closed": 0.0, "open": 0.04}},
                                 {"tip": "star_tcp", "gripper": None}]
    assert json.loads(json.dumps(said)) == said                       # plain data: it goes in an observation as it is
    assert seq.robot_description(folder / "robot.urdf")["effectors"] == []


@pytest.mark.parametrize("effectors, words", [
    ([{"tip": "nowhere"}], "tip 'nowhere' is no link of the URDF"),
    ([{"tip": "port_tcp", "gripper": {"joint": "port_tcp_joint", "closed": 0, "open": 1}}],
     "gripper joint 'port_tcp_joint' is no moving joint"),
    ([{"tip": "port_tcp", "gripper": {"joint": "port_grip", "closed": 0}}], "gripper is"),
    ([{"tip": "port_tcp", "gripper": {"joint": "port_grip", "closed": float("nan"), "open": 1}}], "a finite number"),
    ([{"tip": "port_tcp", "side": "left"}], "effectors\\[0\\] is"),
])
def test_effectors_the_file_does_not_have_are_refused(tmp_path, effectors, words):
    folder = write_arm(tmp_path / "s1")
    with pytest.raises(ValueError, match=words):
        seq.robot_description(folder / "robot.urdf", effectors=effectors)


def test_a_file_with_no_one_root_is_refused(tmp_path):
    path = tmp_path / "two.urdf"
    path.write_text('<robot name="r"><link name="a"/><link name="b"/></robot>')
    with pytest.raises(ValueError, match="2 root links"):
        seq.robot_description(path)
