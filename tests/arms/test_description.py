"""
seq.robot_description: a robot as data its arm puts into its observations, format 1 - the URDF whole and its sha256,
its root, its moving joints in the file's order with the numbers the file writes, and the effectors its author names,
checked against the file - the keys a policy that reads it, as the platform's robot-use agents do, takes it by. Format 2
is format 1 with each camera's calibration its author gives (cameras=), each number only its author knows refused where
it is missing or cannot be one; without cameras a description is the bytes it was.

    python -m pytest -q tests/arms/test_description.py
"""
from __future__ import annotations

import hashlib
import json
import re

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


EFFECTORS = [{"tip": "port_tcp", "gripper": {"joint": "port_grip", "closed": 0, "open": 0.04}},
             {"tip": "star_tcp", "gripper": None}]
# A camera above the robot, fixed to its root, looking straight down (its z out of the lens along the root's -z), and
# one on the port hand - each as its author writes it from its calibration
TOP = {"size": [640, 480], "intrinsics": {"fx": 615.0, "fy": 615.5, "cx": 319.5, "cy": 239.5},
       "mount": {"link": "chassis", "pos": [0.4, 0.0, 1.2], "quat_wxyz": [0.0, 1.0, 0.0, 0.0]}}
WRIST = {"size": [424, 240], "intrinsics": {"fx": 300.0, "fy": 300.0, "cx": 212.0, "cy": 120.0},
         "mount": {"link": "port_hand", "pos": [0.05, 0.0, 0.04], "quat_wxyz": [0.5, -0.5, 0.5, -0.5]}}


def _with(camera: dict, **changed) -> dict:
    """`camera` with its top keys - or one of its parts', as intrinsics__fx - changed; a value of None leaves it out."""
    out = json.loads(json.dumps(camera))
    for key, value in changed.items():
        where, _, part = key.replace("__", ".").rpartition(".")
        held = out[where] if where else out
        if value is None:
            held.pop(part)
        else:
            held[part] = value
    return out


def test_without_cameras_a_description_is_the_bytes_it_was_and_with_them_format_two(tmp_path):
    """No cameras: format 1 as it was before cameras were said, byte for byte (its JSON's sha256 at b249911c). Cameras
    given: format 2 - format 1's keys and numbers, then `cameras`, each as its author gave it - its size, its pinhole
    intrinsics, the link it is fixed to and where its lens is on it - whole numbers and floats as JSON writes them, a
    quaternion rounded by its author made unit."""
    folder = write_arm(tmp_path / "s1")
    before = seq.robot_description(folder / "robot.urdf", effectors=EFFECTORS)
    assert hashlib.sha256(json.dumps(before).encode()).hexdigest() == \
        "6b45daa8dcda9828894e00df33d3f052886e724dd1aa955942dbeda08d2ead2b"
    assert hashlib.sha256(json.dumps(seq.robot_description(folder / "robot.urdf")).encode()).hexdigest() == \
        "3ba3897fd1b5edada8b0cd15aa560bf76e7a0d9473a4ea5db9b8c023498fd50d"
    rounded = _with(WRIST, mount__quat_wxyz=[0.7071, 0, 0, 0.7071])
    said = seq.robot_description(folder / "robot.urdf", effectors=EFFECTORS,
                                 cameras={"top": TOP, "left_wrist": rounded})
    assert list(said) == ["version", "urdf", "urdf_sha256", "root", "joints", "effectors", "cameras"]
    assert said["version"] == 2
    assert {k: v for k, v in said.items() if k not in ("version", "cameras")} == \
        {k: v for k, v in before.items() if k != "version"}
    assert said["cameras"]["top"] == {"size": [640, 480],
                                      "intrinsics": {"fx": 615.0, "fy": 615.5, "cx": 319.5, "cy": 239.5},
                                      "mount": {"link": "chassis", "pos": [0.4, 0.0, 1.2],
                                                "quat_wxyz": [0.0, 1.0, 0.0, 0.0]}}
    assert list(said["cameras"]) == ["top", "left_wrist"]
    assert said["cameras"]["left_wrist"]["mount"]["quat_wxyz"] == pytest.approx([2 ** -0.5, 0, 0, 2 ** -0.5], abs=1e-12)
    assert json.loads(json.dumps(said)) == said                       # plain data: it goes in an observation as it is


def test_numbers_from_numpy_are_written_as_plain_ones(tmp_path):
    """A size of numpy whole numbers, intrinsics of float32 and a mount of arrays - a calibration read off arrays, a
    quaternion off scipy - are taken and written as JSON's own numbers."""
    np = pytest.importorskip("numpy")
    folder = write_arm(tmp_path / "s1")
    camera = _with(TOP, size=[np.int64(640), np.int32(480)])
    camera["intrinsics"] = {k: np.float32(v) for k, v in TOP["intrinsics"].items()}
    said = seq.robot_description(folder / "robot.urdf", cameras={"top": camera})["cameras"]["top"]
    assert said["size"] == [640, 480] and all(type(v) is int for v in said["size"])
    assert said["intrinsics"] == TOP["intrinsics"] and all(type(v) is float for v in said["intrinsics"].values())
    arrays = _with(TOP, size=np.array([640, 480]), mount__pos=np.array([0.4, 0.0, 1.2]),
                   mount__quat_wxyz=np.array([0.0, 1.0, 0.0, 0.0]))
    said = seq.robot_description(folder / "robot.urdf", cameras={"top": arrays})["cameras"]["top"]
    assert said == TOP and json.loads(json.dumps(said)) == said


@pytest.mark.parametrize("cameras, words", [
    # each number only its author knows, missing: which one, and how it is measured
    ({"top": _with(TOP, intrinsics=None)},
     "robot_description: cameras['top'] has no intrinsics - its focal lengths and centre in pixels at its size, "
     "{\"fx\", \"fy\", \"cx\", \"cy\"}, from the camera's own calibration (a RealSense: its color stream's "
     "get_intrinsics(); ROS: camera_info K; or cv2.calibrateCamera on a checkerboard)"),
    ({"top": _with(TOP, size=None)}, "robot_description: cameras['top'] has no size - [width, height] in pixels"),
    ({"top": _with(TOP, mount=None)}, "robot_description: cameras['top'] has no mount - the link of the URDF it is "
                                      "fixed to ('chassis' for a camera that stays put"),
    ({"top": _with(TOP, intrinsics__cy=None)},
     "robot_description: cameras['top'].intrinsics has no cy - fx, fy, cx, cy are its focal lengths and centre in "
     "pixels at its size"),
    ({"top": _with(TOP, mount__pos=None)},
     "robot_description: cameras['top'].mount has no pos - link, pos, quat_wxyz are the link of the URDF it is fixed "
     "to, its position in meters and its rotation [w, x, y, z] in that link"),
    # what cannot be one
    ({"left_wrist": _with(WRIST, mount__link="flange")},
     "robot_description: cameras['left_wrist'].mount.link 'flange' is no link of the URDF"),
    ({"left_wrist": _with(WRIST, mount__link=["port_hand"])},
     "robot_description: cameras['left_wrist'].mount.link ['port_hand'] is no link of the URDF"),
    ({"top": _with(TOP, mount__quat_wxyz=[0, 0, 0, 0.5])},
     "robot_description: cameras['top'].mount.quat_wxyz [0, 0, 0, 0.5] is no unit quaternion (its length 0.5): w "
     "first, the camera's axes - x right, y down, z out of the lens - in the link's"),
    ({"top": _with(TOP, mount__quat_wxyz=[1.0, 0.0, 0.0])}, "cameras['top'].mount.quat_wxyz is [w, x, y, z]"),
    ({"top": _with(TOP, mount__pos=[0.4, 0.0])}, "cameras['top'].mount.pos is [x, y, z], three numbers in meters"),
    ({"top": {**_with(TOP), "mount": {"link": "chassis", "pos": [0, 0, 1], "quat": [1, 0, 0, 0]}}},
     "robot_description: cameras['top'].mount has no quat_wxyz - link, pos, quat_wxyz are"),
    ({"top": _with(TOP, mount__frame="optical")},
     "robot_description: cameras['top'].mount takes link, pos, quat_wxyz alone, not frame - its axes are always "
     "x right, y down, z out of the lens"),
    ({"top": {**_with(TOP), "mount": ["chassis", [0, 0, 1], [1, 0, 0, 0]]}},
     "cameras['top'].mount is {\"link\", \"pos\", \"quat_wxyz\"}"),
    ({"top": _with(TOP, size=[640.5, 480])}, "cameras['top'].size is [width, height], two whole numbers of pixels"),
    ({"top": _with(TOP, size=[0, 480])}, "cameras['top'].size is [width, height], two whole numbers of pixels"),
    ({"top": _with(TOP, size=[True, 480])}, "cameras['top'].size is [width, height], two whole numbers of pixels"),
    ({"top": _with(TOP, intrinsics__k1=-0.05)},
     "robot_description: cameras['top'].intrinsics takes fx, fy, cx, cy alone, not k1 - a picture is undistorted "
     "before it is sent (cv2.undistort), as no distortion is said"),
    ({"top": _with(TOP, intrinsics=[600.0, 600.0, 319.5, 239.5])},
     "cameras['top'].intrinsics is {\"fx\", \"fy\", \"cx\", \"cy\"} of an undistorted picture"),
    ({"top": _with(TOP, intrinsics__fx=0)}, "cameras['top'].intrinsics.fx is a focal length in pixels, more than 0"),
    ({"top": _with(TOP, intrinsics__fy=float("nan"))}, "cameras['top'].intrinsics.fy is a focal length in pixels"),
    ({"top": _with(TOP, intrinsics__cx=960.0)},
     "cameras['top'].intrinsics' centre (960.0, 239.5) is outside its 640 x 480 picture"),
    ({"top": {**_with(TOP), "distortion": [0.1, 0, 0, 0, 0]}},
     "robot_description: cameras['top'] takes size, intrinsics, mount alone, not distortion - a picture is "
     "undistorted before it is sent (cv2.undistort), as no distortion is said"),
    ({"top": [[640, 480], TOP["intrinsics"], TOP["mount"]]},
     "cameras['top'] is {\"size\", \"intrinsics\", \"mount\"}"),
    ({}, "robot_description: cameras names no camera"),
    ({7: _with(TOP)}, "robot_description: a camera's name is its name in the observation's cameras, not 7"),
])
def test_cameras_the_author_did_not_calibrate_are_refused_saying_what(tmp_path, cameras, words):
    folder = write_arm(tmp_path / "s1")
    with pytest.raises(ValueError, match=re.escape(words)):
        seq.robot_description(folder / "robot.urdf", effectors=EFFECTORS, cameras=cameras)


def test_a_file_with_no_one_root_is_refused(tmp_path):
    path = tmp_path / "two.urdf"
    path.write_text('<robot name="r"><link name="a"/><link name="b"/></robot>')
    with pytest.raises(ValueError, match="2 root links"):
        seq.robot_description(path)
