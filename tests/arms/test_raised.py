"""
What an arm raises, caught by the robot's own code as it imports the arm: `from arm import ArmProbeError` (or the arm's
module by its package, or a file beside it) and `except ArmProbeError:` catch what the arm's observation() and action()
raise - whether the robot imports it before its connect or after - while the robot runs the version it connected to.
A local copy that differs from that version is said, never run, and its classes are not the version's.

    python -m pytest -q tests/arms/test_raised.py
"""
from __future__ import annotations

import sys

import pytest

from sequence_ai.arms import robot, shared
from tests.arms.robots import write_arm
from tests.arms.test_robot import _Platform

pytestmark = pytest.mark.skipif(sys.version_info < (3, 10), reason="an arm runs on Python 3.10 or later")

# An arm that raises an exception of its own in observation, and one of the file beside it in action
PROBE_PY = '''import seq

from errors import SiblingError_user


class ArmProbeError(Exception):
    pass


@seq.arm(name="{name}")
class Probe_user:
    def observation(self, raw):
        if raw.get("boom_user"):
            raise ArmProbeError("probe")
        return {"state_user": raw}

    def action(self, native, state):
        if native.get("boom_user"):
            raise SiblingError_user("sibling")
        return native
'''
ERRORS_PY = "class SiblingError_user(Exception):\n    pass\n"
# The robot's own names for the arm's modules, gone after each test
NAMES = ("arm", "errors", "helpers", "my_robot_user", "my_robot_user.arm", "my_robot_user.errors")


@pytest.fixture
def platform(tmp_path, monkeypatch):
    monkeypatch.setattr(robot, "cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setenv("SEQUENCES_API_KEY", "sk-test")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.setattr(shared._FINDER, "versions", [])          # the versions this test's robot runs alone
    for name in NAMES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    p = _Platform()
    yield p
    p.close()
    for name in NAMES:
        sys.modules.pop(name, None)


def _project(folder):
    """A robot's project folder: the arm it pushed, arm.py and errors.py beside the rest."""
    write_arm(folder, "probe-user", arm_py=PROBE_PY)
    (folder / "errors.py").write_text(ERRORS_PY)
    return folder


def test_imported_before_its_connect_what_the_arm_raises_is_caught(tmp_path, platform):
    project = _project(tmp_path / "project")
    platform.push("probe-user", project)
    sys.path.insert(0, str(project))
    from arm import ArmProbeError
    from errors import SiblingError_user

    arm = robot.load("probe-user@v1", base_url=platform.url)
    with pytest.raises(ArmProbeError):
        arm.observation({"boom_user": True})
    with pytest.raises(SiblingError_user):
        arm.action({"boom_user": True}, {})


def test_imported_after_its_connect_what_the_arm_raises_is_caught(tmp_path, platform):
    project = _project(tmp_path / "project")
    platform.push("probe-user", project)
    arm = robot.load("probe-user@v1", base_url=platform.url)
    sys.path.insert(0, str(project))
    from arm import ArmProbeError
    from errors import SiblingError_user

    with pytest.raises(ArmProbeError):
        arm.observation({"boom_user": True})
    with pytest.raises(SiblingError_user):
        arm.action({"boom_user": True}, {})


def test_imported_by_its_package_after_its_connect_what_the_arm_raises_is_caught(tmp_path, platform):
    project = _project(tmp_path / "repo" / "my_robot_user")
    (project / "__init__.py").write_text("")
    platform.push("probe-user", project)
    arm = robot.load("probe-user@v1", base_url=platform.url)
    sys.path.insert(0, str(tmp_path / "repo"))
    from my_robot_user.arm import ArmProbeError
    from my_robot_user.errors import SiblingError_user

    with pytest.raises(ArmProbeError):
        arm.observation({"boom_user": True})
    with pytest.raises(SiblingError_user):
        arm.action({"boom_user": True}, {})


def test_imported_by_its_package_before_its_connect_what_the_arm_raises_is_caught(tmp_path, platform):
    project = tmp_path / "repo" / "my_robot_user"
    write_arm(project, "probe-user", arm_py=PROBE_PY.replace("from errors import SiblingError_user\n", "")
              .replace("raise SiblingError_user", "raise ArmProbeError"))
    (project / "__init__.py").write_text("")
    platform.push("probe-user", project)
    sys.path.insert(0, str(tmp_path / "repo"))
    from my_robot_user.arm import ArmProbeError

    arm = robot.load("probe-user@v1", base_url=platform.url)
    with pytest.raises(ArmProbeError):
        arm.action({"boom_user": True}, {})


def test_a_local_copy_that_differs_is_said_never_run_and_the_running_versions_class_is_at_hand(tmp_path, platform):
    project = _project(tmp_path / "project")
    platform.push("probe-user", project)
    (project / "arm.py").write_text(PROBE_PY.replace("{name}", "probe-user") + "\nEDITED_USER = True\n")
    sys.path.insert(0, str(project))
    import arm as local

    with pytest.warns(UserWarning, match=r"differs from probe-user@v1, which this robot runs"):
        arm = robot.load("probe-user@v1", base_url=platform.url)
    assert not hasattr(arm.module, "EDITED_USER")              # the version runs, never the local file
    with pytest.raises(arm.module.ArmProbeError) as raised:
        arm.observation({"boom_user": True})
    assert not isinstance(raised.value, local.ArmProbeError)


def test_a_file_pushed_with_the_arm_that_it_never_imports_may_change_and_its_classes_are_still_the_arms(tmp_path,
                                                                                                    platform):
    """The robot's own program, pushed in the arm's folder and changed since, is no part of what the arm runs: what
    the robot imported of the arm before its connect is still the arm. A file the arm reads (its URDF, any file but an
    unimported .py) that changed is not, and is said."""
    project = _project(tmp_path / "project")
    (project / "run_robot.py").write_text("print('the robot')\n")
    platform.push("probe-user", project)
    (project / "run_robot.py").write_text("print('the robot, changed')\n")
    sys.path.insert(0, str(project))
    from arm import ArmProbeError

    arm = robot.load("probe-user@v1", base_url=platform.url)
    with pytest.raises(ArmProbeError):
        arm.observation({"boom_user": True})
    (project / "robot.urdf").write_text("<robot name='changed'/>")
    with pytest.warns(UserWarning, match=r"robot.urdf differs from probe-user@v1, which this robot runs"):
        again = robot.load("probe-user@v1", base_url=platform.url)
    assert again.module is not sys.modules["arm"]
