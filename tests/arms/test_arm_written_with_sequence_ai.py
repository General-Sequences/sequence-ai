"""
An arm written with sequence_ai - `import sequence_ai`, @sequence_ai.arm(...), sequence_ai.robot_description(...) - is
checked as `sequence arm push` checks one, packed and run on the robot as one written with seq: connect(arm="./its
folder") runs it as it is, and what it puts into an observation is what seq's puts there.

WHY: sequence_ai hands on the names a policy and an arm are written with, the same objects seq has, so an arm
written with the one import a robot already has loads like one written with seq; the platform's own arms keep
`import seq`, and nothing of theirs changes.

    python -m pytest -q tests/arms/test_arm_written_with_sequence_ai.py
"""
from __future__ import annotations

import re
import sys

import pytest

if sys.version_info < (3, 10):          # before seq is imported, which needs 3.10 too
    pytest.skip("an arm runs on Python 3.10 or later", allow_module_level=True)

from sequence_ai.arms import robot
from sequence_ai.arms.package import pack
from tests.arms.robots import ARM_PY, write_arm

# the fixture: a robot's machine with its own cache and no key, the platform's arms there to see that none is asked
from tests.arms.test_local_folder import robot_here  # noqa: F401

# The arm of tests/arms/robots.py, written as the release after this one teaches: one import, the robot's package's name
WRITTEN = (ARM_PY.replace("import seq\n", "import sequence_ai\n").replace("@seq.arm(", "@sequence_ai.arm(")
           .replace("seq.robot_description(", "sequence_ai.robot_description("))


def test_an_arm_written_with_sequence_ai_is_checked_and_runs_from_its_folder(tmp_path, robot_here):  # noqa: F811
    """The arm is checked, packed and run from its folder with no key; red where sequence_ai hands on no seq names:
    the push check refuses it, sequence_ai has no attribute 'arm'."""
    assert not re.search(r"\bseq\b", WRITTEN)               # nothing of seq's name left in it
    written = write_arm(tmp_path / "my_s1_user" / "arm", "my-s1-user", arm_py=WRITTEN)
    with pytest.warns(UserWarning, match="running the local folder"):     # told once, as for any local folder
        arm = robot.load("./my_s1_user/arm", base_url=robot_here.url)
    assert arm.name == "my-s1-user" and arm.sha256 == pack(written)[1]
    native = arm.observation({"joints_user": [1.0, 2.0]})
    assert native["state_user"] == [2.0, 4.0]
    assert arm.action({"go_user": 1}, {"joints_user": [1.0]}) == {"command_user": {"go_user": 1},
                                                                    "state_user": {"joints_user": [1.0]}}
    assert robot_here.api.asked == []                       # nothing asked of the platform, no key
    # the robot as data, as seq's own robot_description makes it of the same URDF and effectors
    import seq

    assert native["robot_description"] == seq.robot_description(
        written / "robot.urdf", effectors=[{"tip": "port_tcp", "gripper": {"joint": "port_grip", "closed": 0.0,
                                                                            "open": 0.04}},
                                           {"tip": "star_tcp", "gripper": None}])
