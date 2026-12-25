"""
connect(policy, arm="./my_pi05_user/arm"): an arm by its folder on this machine, run as it is at the connect - with no
push, no key and nothing asked of the platform. A path is one written as a path - a "/" (or this system's own
separator), a "." or a "~" first, or an os.PathLike - and anything else a name; a class or an object of one
is refused, saying to pass its folder. The folder is checked as `sequence arm push` checks it, every problem said at
once; its package - the one a push would make of it - is copied by its sha256 and that copy runs, so an edit after the
connect is never run until the next one; nothing is kept as the copy any name runs. The report says which arm ran and
that it was a local folder, {"name", "sha256", "local": true}, and the robot is told once, at its own line, that it runs
a local folder. On a server of its own and on GS's platform alike.

WHY: `sequence init` writes the template's arm beside its policy, and a robot's owner changes a calibration number in
it and runs it, with no push between; what runs is the copy made at the connect, so the sha256 its report says is the
code that ran, and an edit after it never mixes into it.

    python -m pytest -q tests/arms/test_local_folder.py
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

if sys.version_info < (3, 10):          # before seq is imported, which needs 3.10 too
    pytest.skip("an arm runs on Python 3.10 or later", allow_module_level=True)

import sequence_ai
from seq.errors import SeqAuthoringError
from sequence_ai.arms import robot, shared
from sequence_ai.arms.package import pack
from sequence_ai.errors import InvalidRequest
from tests.arms.robots import ARM_PY, write_arm
from tests.arms.test_raised import ERRORS_PY, NAMES, PROBE_PY
from tests.arms.test_robot import _Platform

# an arm whose observation reads a file of its folder as it runs - imported at its first call, never at its import
LATE_PY = ARM_PY.replace("    def observation(self, raw):\n",
                         "    def observation(self, raw):\n        from late import offset\n").replace(
    '"state_user": [scale(v) for v in raw["joints_user"]]',
    '"state_user": [scale(v) + offset for v in raw["joints_user"]]')


@pytest.fixture
def robot_here(tmp_path, monkeypatch):
    """A robot's machine: its own cache, no key, the platform's arms there to see that nothing is asked of them, its
    working folder tmp_path - and the arm modules a test imports gone after it."""
    monkeypatch.setattr(robot, "cache_dir", lambda: tmp_path / "cache")
    monkeypatch.delenv("SEQUENCES_API_KEY", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.setattr(shared._FINDER, "versions", [])
    for name in NAMES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.chdir(tmp_path)
    p = _Platform()
    yield p
    p.close()
    for name in NAMES:
        sys.modules.pop(name, None)


def _local(arm):
    return {"name": arm.name, "sha256": arm.sha256, "local": True}


def test_a_folder_runs_as_it_is_with_no_key_and_nothing_asked_of_the_platform(tmp_path, robot_here):
    folder = write_arm(tmp_path / "my_pi05_user" / "arm", "my-pi05-user")
    arm = robot.load("./my_pi05_user/arm", base_url=robot_here.url)
    assert arm.name == "my-pi05-user" and arm.sha256 == pack(folder)[1]
    assert arm.said == {"name": "my-pi05-user", "sha256": pack(folder)[1], "local": True}
    assert arm.observation({"joints_user": [1.0, 2.0]})["state_user"] == [2.0, 4.0]
    assert robot_here.api.asked == []                                   # nothing asked, no key
    assert not (tmp_path / "cache" / "kept").exists()                   # no name runs it after


@pytest.mark.parametrize("written", ["./arm", "arm/", "../there/arm", "~/arm", Path("arm"), Path("./arm")])
def test_a_path_is_written_as_one(written):
    assert robot.folder_of(written) == Path(os.path.abspath(os.path.expanduser(os.fspath(written))))


@pytest.mark.parametrize("written", ["my-pi05-user", "arm", "pi05-droid-arm", "Franka", 42, None])
def test_anything_else_is_no_path(written):
    assert robot.folder_of(written) is None


def test_a_path_that_is_no_folder_raises_and_is_never_taken_for_a_name(tmp_path, robot_here):
    with pytest.raises(InvalidRequest, match=r"arm='\./my-arm': .*no folder"):
        robot.load("./my-arm", base_url=robot_here.url)
    assert robot_here.api.asked == []


def test_a_class_or_an_object_of_one_is_refused_saying_to_pass_its_folder(tmp_path, robot_here):
    write_arm(tmp_path / "arm", "my-arm-user")
    sys.path.insert(0, str(tmp_path / "arm"))
    from arm import S1_user

    for given in (S1_user, S1_user()):
        with pytest.raises(InvalidRequest, match="its folder"):
            robot.load(given)
    assert robot_here.api.asked == []


def test_a_folder_the_push_check_refuses_is_refused_at_its_connect_every_problem_said(tmp_path, robot_here):
    folder = write_arm(tmp_path / "arm", "my-arm-user", meshes=())          # the meshes its URDF names: not there
    # and its observation reads a name nothing defines, which raises as it runs
    (folder / "arm.py").write_text((folder / "arm.py").read_text().replace('raw["joints_user"]]',
                                                                           'raw["joints_user"]] + offset_user'))
    with pytest.raises(SeqAuthoringError) as raised:
        robot.load("./arm")
    said = str(raised.value)
    assert "is not an arm to run yet" in said and "offset_user" in said and "meshes/chassis.stl" in said, said


def test_an_edit_after_its_connect_is_run_at_the_next_connect_never_mixed_into_this_one(tmp_path, robot_here):
    folder = write_arm(tmp_path / "arm", "my-arm-user", arm_py=LATE_PY)
    (folder / "late.py").write_text("offset = 0.5\n")
    arm = robot.load("./arm")
    (folder / "late.py").write_text("offset = 100.0\n")                     # changed before its first observation
    assert arm.observation({"joints_user": [1.0]})["state_user"] == [2.5]   # the copy made at its connect runs
    again = robot.load("./arm")
    assert again.sha256 != arm.sha256 and again.sha256 == pack(folder)[1]
    assert again.observation({"joints_user": [1.0]})["state_user"] == [102.0]


def test_a_folder_is_packed_once_for_its_files_however_often_it_connects(tmp_path, robot_here, monkeypatch):
    """Each connect reads the folder's files, and packs them where they are none packed before: an edit is, a file made
    one to run is, and a copy whose files changed is made again."""
    from sequence_ai.arms import package

    real, packed = package.pack, []
    monkeypatch.setattr(package, "pack", lambda folder: packed.append(str(folder)) or real(folder))
    folder = write_arm(tmp_path / "arm", "my-panda-user")
    first = robot.load("./arm")
    del packed[:]
    again = robot.load("./arm")
    assert packed == [] and (again.name, again.sha256, again.folder) == (first.name, first.sha256, first.folder)
    (folder / "helpers.py").write_text((folder / "helpers.py").read_text() + "# edited\n")
    edited = robot.load("./arm")
    assert packed and edited.sha256 != first.sha256 == real(first.folder)[1]
    (folder / "helpers.py").chmod(0o755)
    assert robot.load("./arm").sha256 == real(folder)[1] != edited.sha256
    (edited.folder / "helpers.py").write_text("raise RuntimeError('changed in the cache')\n")
    (folder / "helpers.py").chmod(0o644)
    with pytest.warns(UserWarning, match=f"helpers.py changed in .*To run it, make the change in {folder}"):
        mended = robot.load("./arm")                    # opened from a traceback, which names the copy
    assert mended.sha256 == edited.sha256 and (mended.folder / "helpers.py").read_text().endswith("# edited\n")
    kept, = (tmp_path / "cache" / "changed" / "my-panda-user").glob("*/helpers.py")
    assert kept.read_text() == "raise RuntimeError('changed in the cache')\n"


def test_the_robot_is_told_once_that_it_runs_a_local_folder(tmp_path, robot_here):
    write_arm(tmp_path / "arm", "my-arm-user")
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("default")
        for _ in range(3):                                                 # three connects from one line
            robot.load("./arm")
    told = [w for w in said if "local folder" in str(w.message)]
    assert len(told) == 1 and str(tmp_path / "arm") in str(told[0].message), [str(w.message) for w in said]
    assert told[0].filename == __file__                                    # at the robot's own line


def test_a_robot_that_imported_the_folders_arm_before_its_connect_catches_what_it_raises(tmp_path, robot_here):
    write_arm(tmp_path / "arm", "probe-user", arm_py=PROBE_PY)
    (tmp_path / "arm" / "errors.py").write_text(ERRORS_PY)
    sys.path.insert(0, str(tmp_path / "arm"))
    from arm import ArmProbeError
    from errors import SiblingError_user

    arm = robot.load("./arm")
    with pytest.raises(ArmProbeError):
        arm.observation({"boom_user": True})
    with pytest.raises(SiblingError_user):
        arm.action({"boom_user": True}, {})


def test_connect_takes_a_folder_on_a_server_of_its_own_and_hands_the_platform_it_as_written(tmp_path, robot_here,
                                                                                          monkeypatch):
    write_arm(tmp_path / "my_pi05_user" / "arm", "my-pi05-user")
    monkeypatch.setattr(sequence_ai, "_pinged", lambda url, token, timeout_s, fingerprint=None: None)
    with sequence_ai.connect("http://127.0.0.1:9", arm="./my_pi05_user/arm", wait=False) as policy_user:
        assert policy_user.arm.said == _local(policy_user.arm)
    for bad in ("./nowhere", 42):
        with pytest.raises(InvalidRequest, match="arm"):
            sequence_ai.connect("http://127.0.0.1:9", arm=bad)

    class Api:
        @staticmethod
        def by_name(model, *more, **options):
            return options.get("arm")

    # GS's platform loads it (sequence_ai.arms.robot.load), handed it as it was written
    monkeypatch.setattr(sequence_ai, "first", lambda module: Api if module == "sequence_ai.api" else None)
    assert sequence_ai.connect("my_policy_user", arm="./my_pi05_user/arm") == "./my_pi05_user/arm"


def test_each_connects_report_says_the_local_folder_ran():
    from sequence_ai._core.reporting import connect_record
    from sequence_ai.act.policy import Policy

    records, transport = [], SimpleNamespace(on_trace=None, close=lambda: None)
    reporter = SimpleNamespace(record=records.append, close=lambda within_s: None)
    arm = robot.RobotArm("my-pi05-user", "ab" * 32, Path("/x"), object(), local=Path("/robot/my_pi05_user/arm"))
    policy = Policy(transport, model="p_user", reporter=reporter, arm=arm)
    transport.on_trace({"connect_id": "c" * 32, "outcome": "ok"})
    assert connect_record(records[0]["connect"], "p_user")["arm"] == {"name": "my-pi05-user", "sha256": "ab" * 32,
                                                                      "local": True}
    assert "my_pi05_user" not in repr(connect_record(records[0]["connect"], "p_user"))   # never the folder's path
    policy.close()
