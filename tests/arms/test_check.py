"""
sequence_ai.arms.check: an arm's URDF is held to the four checks any URDF is - it reads, one tree, finite limits where
URDF asks for them, its meshes there - and nothing of how it names its links, how many arms it has or which side is
which; an arm's folder is pushed once its arm.py names one @seq.arm class with its two methods, and every problem is
said at once.

    python -m pytest -q tests/arms/test_check.py
"""
from __future__ import annotations

import pytest

# the arm checks need sequence_ai.base, which needs Python 3.10 or later
pytest.importorskip("sequence_ai.base")

from seq.arm import ArmDeclaration  # noqa: E402
from seq.errors import SeqAuthoringError  # noqa: E402
from sequence_ai.arms.check import NOT_RUN, arm_class, check, check_urdf, checked  # noqa: E402
from tests.arms.robots import ARM_PY, S1, listed_apart, write_arm  # noqa: E402


def _urdf(tmp_path, text: str, name: str = "robot.urdf"):
    path = tmp_path / name
    path.write_text(text)
    return path


def _robot(links: str, joints: str) -> str:
    return f'<robot name="r">{links}{joints}</robot>'


def test_an_s1_shaped_robot_named_as_its_author_likes_passes(tmp_path):
    folder = write_arm(tmp_path / "s1")
    assert check_urdf(folder / "robot.urdf", folder=folder) == []


def test_a_file_that_does_not_read_is_its_one_problem(tmp_path):
    said = check_urdf(_urdf(tmp_path, "<robot><link name='a'>"))
    assert len(said) == 1 and "does not read as a URDF" in said[0]
    assert "does not read as a URDF" in check_urdf(tmp_path / "missing.urdf")[0]


def test_links_that_are_not_one_tree_are_said(tmp_path):
    two_roots = _robot('<link name="a"/><link name="b"/>', "")
    assert any("2 root links (a, b)" in p for p in check_urdf(_urdf(tmp_path, two_roots, "two.urdf")))
    joint = '<joint name="{n}" type="fixed"><parent link="{p}"/><child link="{c}"/></joint>'
    twice = _robot('<link name="a"/><link name="b"/><link name="c"/>',
                   joint.format(n="j1", p="a", c="c") + joint.format(n="j2", p="b", c="c"))
    said = check_urdf(_urdf(tmp_path, twice, "twice.urdf"))
    assert any("link c is moved by 2 joints (j1, j2)" in p for p in said)
    unknown = _robot('<link name="a"/>', joint.format(n="j", p="a", c="ghost"))
    assert any("joint j joins ghost, which is no link" in p for p in check_urdf(_urdf(tmp_path, unknown, "u.urdf")))
    # a loop beside a tree: b and c move each other, so neither is reached from the root a
    loop = _robot('<link name="a"/><link name="b"/><link name="c"/>',
                  joint.format(n="j1", p="b", c="c") + joint.format(n="j2", p="c", c="b"))
    assert any("links b, c are not reached from the root link a" in p for p in
               check_urdf(_urdf(tmp_path, loop, "loop.urdf")))
    named_twice = _robot('<link name="a"/><link name="a"/>', "")
    assert any("names more than one link a" in p for p in check_urdf(_urdf(tmp_path, named_twice, "n.urdf")))


def test_revolute_and_prismatic_joints_have_finite_limits_and_a_continuous_one_needs_none(tmp_path):
    links = '<link name="a"/><link name="b"/><link name="c"/><link name="d"/><link name="e"/>'
    joints = ('<joint name="free" type="revolute"><parent link="a"/><child link="b"/><limit effort="1" velocity="1"/>'
              '</joint>'
              '<joint name="inf" type="prismatic"><parent link="a"/><child link="c"/>'
              '<limit lower="0" upper="inf" effort="1" velocity="1"/></joint>'
              '<joint name="upside" type="revolute"><parent link="a"/><child link="d"/>'
              '<limit lower="1" upper="-1" effort="1" velocity="1"/></joint>'
              '<joint name="wheel" type="continuous"><parent link="a"/><child link="e"/></joint>')
    said = check_urdf(_urdf(tmp_path, _robot(links, joints)))
    assert said == ["joint free (revolute) has no finite lower and upper limit",
                    "joint inf (prismatic) has no finite lower and upper limit",
                    "joint upside has its lower limit 1.0 above its upper -1.0"]


def test_each_mesh_is_on_disk_and_in_the_arms_folder(tmp_path):
    folder = write_arm(tmp_path / "s1", meshes=("meshes/chassis.stl",))
    said = check_urdf(folder / "robot.urdf", folder=folder)
    assert len(said) == 2 and all("link torso's" in p and "is not there" in p for p in said)
    outside = tmp_path / "shared" / "torso.obj"
    outside.parent.mkdir()
    outside.write_bytes(b"x")
    urdf = S1.replace('filename="meshes/torso.obj"', f'filename="{outside}"')
    folder = write_arm(tmp_path / "s2", urdf=urdf, meshes=("meshes/chassis.stl",))
    said = check_urdf(folder / "robot.urdf", folder=folder)
    assert len(said) == 2 and all("is outside the arm's folder" in p for p in said)
    assert check_urdf(folder / "robot.urdf") == []                 # with no folder named, there is all it asks


def test_a_folder_to_push_hands_back_its_declaration(tmp_path):
    folder = write_arm(tmp_path / "s1")
    decl = check(folder)
    assert decl == ArmDeclaration("s1-user", "robot.urdf", folder.resolve())
    assert check(folder, "s1-user").name == "s1-user"


def test_every_problem_of_a_folder_is_said_at_once(tmp_path):
    folder = write_arm(tmp_path / "s1", urdf=S1.replace('lower="-1.57" upper="1.57" ', ""),
                       meshes=("meshes/chassis.stl",))
    (folder / "link").symlink_to(tmp_path)
    with pytest.raises(SeqAuthoringError) as said:
        check(folder, "another-name")
    lines = str(said.value).splitlines()
    assert lines[0].endswith("is not an arm to push yet:")
    assert any("named s1-user, not another-name" in line for line in lines)
    assert any("is a symlink" in line for line in lines)
    assert any("joint pan (revolute) has no finite lower and upper limit" in line for line in lines)
    assert sum("is not there" in line for line in lines) == 2


def test_a_folder_with_its_icon_on_macos_is_pushed_as_it_is(tmp_path):
    # macOS keeps a folder's custom icon in a hidden file named "Icon\r", which the package leaves out
    folder = write_arm(tmp_path / "s1")
    for icon in ("Icon\r", "meshes/Icon\r"):
        (folder / icon).write_bytes(b"")
    assert check(folder).name == "s1-user"


def test_two_names_one_file_on_macos_or_windows_are_said_before_a_push(tmp_path, monkeypatch):
    folder = write_arm(tmp_path / "s1")
    listed_apart(monkeypatch, folder, "notes.txt", "Notes.txt")
    with pytest.raises(SeqAuthoringError, match="'Notes.txt' and 'notes.txt' are one file on macOS"):
        check(folder)


@pytest.mark.parametrize("arm_py, words", [
    (None, "has no arm.py"),
    ("import seq\nraise RuntimeError('calibration missing')\n", "does not import: RuntimeError: calibration missing"),
    ("import seq\n", "names 0 @arm classes"),
    (ARM_PY.replace("{name}", "s1-user") + "\n\n@seq.arm(name='two-user')\nclass Two_user(S1_user):\n    pass\n",
     "names 2 @arm classes \\(S1_user, Two_user\\)"),
    ("import seq\n\n@seq.arm(name='x')\nclass A_user:\n    pass\n", "an arm's name is lowercase letters"),
])
def test_an_arm_py_that_is_not_one_arm_is_said(tmp_path, arm_py, words):
    folder = write_arm(tmp_path / "s1")
    if arm_py is None:
        (folder / "arm.py").unlink()
    else:
        (folder / "arm.py").write_text(arm_py)
    with pytest.raises(SeqAuthoringError, match=words):
        check(folder)


def test_a_hardware_file_the_folder_lacks_is_said(tmp_path):
    folder = write_arm(tmp_path / "s1")
    (folder / "robot.urdf").unlink()
    with pytest.raises(SeqAuthoringError, match="hardware='robot.urdf': .* is not there"):
        check(folder)


def test_an_arm_with_no_urdf_is_one_too(tmp_path):
    folder = tmp_path / "plain"
    folder.mkdir()
    (folder / "arm.py").write_text("import seq\n\n@seq.arm(name='plain-user')\nclass Plain_user:\n"
                                   "    def observation(self, raw):\n        return raw\n"
                                   "    def action(self, native, state):\n        return native\n")
    assert check(folder) == ArmDeclaration("plain-user", None, folder.resolve())


def test_two_folders_arm_py_are_two_modules(tmp_path):
    a, b = write_arm(tmp_path / "a", "a-user"), write_arm(tmp_path / "b", "b-user")
    first, second = arm_class(a), arm_class(b)
    assert first is not second and first.__module__ != second.__module__
    assert (first.__seq_arm__.name, second.__seq_arm__.name) == ("a-user", "b-user")


# A package in an arm's folder, as an author lays out a driver: its modules import each other, and a file beside arm.py,
# by the names Python run in the folder finds them by
PACKAGE_PY = """import seq
from driver_user import units


@seq.arm(name="package-user")
class Package_user:
    def observation(self, raw):
        return {"state_user": units.scaled(raw)}

    def action(self, native, state):
        from driver_user.late import GAIN
        return native, GAIN
"""
DRIVER = {"__init__.py": "", "constants.py": "TWO = 2\n",
          "units.py": "from config import GAIN\nfrom driver_user.constants import TWO\n\n\n"
                      "def scaled(v):\n    return GAIN, TWO * v\n",
          "late.py": "from config import GAIN\n"}


@pytest.mark.parametrize("robots_own", [False, True])
def test_the_modules_of_a_package_of_the_folder_import_the_folders_files(tmp_path, monkeypatch, robots_own):
    """Each finds the arm's config.py and the package it is in, whether or not the robot has a `config` and a
    `driver_user` of its own, which stay the robot's."""
    import sys
    from types import SimpleNamespace

    folder = write_arm(tmp_path / "package", "package-user", arm_py=PACKAGE_PY)
    (folder / "config.py").write_text("GAIN = 'the arm'\n")
    (folder / "driver_user").mkdir()
    for name, text in DRIVER.items():
        (folder / "driver_user" / name).write_text(text)
    for name in ("config", "driver_user"):
        monkeypatch.delitem(sys.modules, name, raising=False)
        if robots_own:
            monkeypatch.setitem(sys.modules, name, SimpleNamespace(GAIN="the robot"))
    assert check(folder).name == "package-user"
    arm = arm_class(folder)()
    assert arm.observation(3) == {"state_user": ("the arm", 6)}
    assert arm.action("go", None) == ("go", "the arm")
    assert [getattr(sys.modules.get(name), "GAIN", None) for name in ("config", "driver_user")] == \
        ["the robot" if robots_own else None] * 2


@pytest.mark.parametrize("name", ["crx-5ia", "franka-fr3", "kuka-iiwa7", "rizon4"])
def test_real_robots_files_pass_as_they_are(name):
    """Four real arms' URDFs, their links and joints alone: each passes the four checks, whatever its names."""
    import pathlib

    import seq

    path = pathlib.Path(__file__).with_name(f"{name}.urdf")
    assert check_urdf(path) == []
    said = seq.robot_description(path)
    assert said["joints"] and all(j["type"] in ("revolute", "continuous", "prismatic") for j in said["joints"])


def test_seq_arm_check_prints_the_arm_or_what_keeps_it_from_being_pushed(tmp_path, capsys):
    """`sequence arm check <folder>` where no plugin has `sequence arm`: the arm and its package as JSON and 0, or each
    problem and 2."""
    import json
    from types import SimpleNamespace

    from seq.arm import check_report
    from sequence_ai.arms.package import pack

    folder = write_arm(tmp_path / "s1")
    assert check_report(SimpleNamespace(folder=str(folder))) == 0
    said = json.loads(capsys.readouterr().out)
    data, sha = pack(folder)
    assert said == {"name": "s1-user", "hardware": "robot.urdf", "sha256": sha, "bytes": len(data),
                    "files": ["arm.py", "helpers.py", "meshes/chassis.stl", "meshes/torso.obj", "robot.urdf"],
                    "notes": [], "ran": NOT_RUN}
    (folder / "meshes" / "torso.obj").unlink()
    assert check_report(SimpleNamespace(folder=str(folder))) == 2
    assert "is not there" in capsys.readouterr().err


# An arm.py whose methods read what is not there: a name nothing defines, a module of its folder that lacks the name
# imported from it - each raises when the method runs, so the check says each with its line, and nothing is pushed.
BROKEN_PY = '''import seq


def helper(v):
    return v * undefined_scale_user


@seq.arm(name="broken-user")
class Broken_user:
    def observation(self, raw):
        return {"state_user": np.asarray(raw["joints_user"])}

    def action(self, native, state):
        from helpers import no_such_helper_user
        return helper(native)
'''


def test_names_the_methods_read_that_nothing_defines_are_said_with_their_lines(tmp_path, capsys):
    from types import SimpleNamespace

    from seq.arm import check_report

    folder = write_arm(tmp_path / "broken", "broken-user", arm_py=BROKEN_PY)
    with pytest.raises(SeqAuthoringError) as refused:
        check(folder)
    said = str(refused.value)
    assert "arm.py:11: observation uses 'np', which nothing defines: it raises NameError when it runs" in said, said
    assert ("arm.py:5: helper uses 'undefined_scale_user', which nothing defines: it raises NameError when it runs"
            in said), said
    assert ("arm.py:14: action imports 'no_such_helper_user' from helpers, which has none: it raises ImportError "
            "when it runs") in said, said
    assert check_report(SimpleNamespace(folder=str(folder))) == 2
    assert "arm.py:11: observation uses 'np'" in capsys.readouterr().err


# An arm whose action imports its robot's driver, installed on the robot alone: no failure here, a note
VENDOR_PY = '''import seq


@seq.arm(name="vendor-user")
class Vendor_user:
    def observation(self, raw):
        return {"state_user": raw}

    def action(self, native, state):
        import vendor_driver_sdk_user
        return vendor_driver_sdk_user.command(native)
'''


def test_a_driver_the_methods_import_that_is_not_installed_here_is_a_note_and_nothing_is_run_without_a_sample(
        tmp_path, capsys):
    import json
    from types import SimpleNamespace

    from seq.arm import check_report

    folder = write_arm(tmp_path / "vendor", "vendor-user", arm_py=VENDOR_PY)
    assert check(folder).name == "vendor-user"
    assert check_report(SimpleNamespace(folder=str(folder))) == 0
    said = json.loads(capsys.readouterr().out)
    assert said["notes"] == ["arm.py:10: action imports vendor_driver_sdk_user, which is not installed here: it is "
                             "not checked, and is imported when action runs"]
    assert said["ran"] == ("not run: its class has no sample() - give it one that returns (raw, native) and the check "
                           "runs observation(raw) and action(native, raw) once")


# An arm that gives the check a sample: observation and action run once on it, and what they raise is said
SAMPLED_PY = '''import seq


@seq.arm(name="sampled-user")
class Sampled_user:
    def sample(self):
        return {"joints_user": [0.1, 0.2]}, {"command_user": [0.5]}

    def observation(self, raw):
        return {"state_user": [2 * v for v in raw["joints_user"]]}

    def action(self, native, state):
        return {"move_user": native["command_user"], "from_user": state["joints_user"]}
'''


def test_with_a_sample_observation_and_action_run_once_and_what_they_raise_is_said_with_its_line(tmp_path, capsys):
    import json
    from types import SimpleNamespace

    from seq.arm import check_report

    folder = write_arm(tmp_path / "sampled", "sampled-user", arm_py=SAMPLED_PY)
    assert check_report(SimpleNamespace(folder=str(folder))) == 0
    said = json.loads(capsys.readouterr().out)
    assert said["ran"] == "observation(raw) and action(native, raw) ran once on sample()"
    assert said["notes"] == []
    (folder / "arm.py").write_text(SAMPLED_PY.replace('"command_user": [0.5]', '"other_user": [0.5]'))
    with pytest.raises(SeqAuthoringError) as refused:
        check(folder)
    assert ("action(native, raw) on sample() raised KeyError: 'command_user' (arm.py:13)" in str(refused.value)), \
        str(refused.value)


RECORDED_PY = '''import seq

MOTORS = ("pan", "lift", "gripper")


@seq.arm(name="recorded-user")
class Recorded_user:
    def observation(self, raw):
        return {"state_user": [raw["motors"][m] for m in MOTORS], "prompt": raw["instruction"]}

    def action(self, native, state):
        return [{"motors": {"pan": row[0], "lift": 90 - row[1], "gripper": row[2]}} for row in native["actions"]]

    def recorded(self, row):
        seen, sent = row["observation.state"], row["action"]
        raw = {"motors": {m: seen[f"{m}.pos"] for m in MOTORS}, "instruction": row["task"]}
        return raw, {"actions": [[sent["pan.pos"], 90 - sent["lift.pos"], sent["gripper.pos"]]]}

    def sample_recorded(self):
        return ({"observation.state": {"pan.pos": 1.0, "lift.pos": 2.0, "gripper.pos": 3.0},
                 "action": {"pan.pos": 4.0, "lift.pos": 5.0, "gripper.pos": 6.0}, "task": "fold the towel"},
                {"motors": {"pan": 4.0, "lift": 5.0, "gripper": 6.0}})
'''


def _ran(tmp_path, capsys, arm_py):
    """What `sequence arm check` says of running the arm `arm_py` is."""
    import json
    from types import SimpleNamespace

    from seq.arm import check_report

    folder = write_arm(tmp_path / "recorded", "recorded-user", arm_py=arm_py)
    assert check_report(SimpleNamespace(folder=str(folder))) == 0
    return json.loads(capsys.readouterr().out)["ran"]


def test_a_recorded_frame_comes_back_as_the_command_it_held_and_how_far_off_is_said(tmp_path, capsys):
    ran = _ran(tmp_path, capsys, RECORDED_PY)
    assert ran == (f"{NOT_RUN}; recorded(row) ran once on sample_recorded(), and action(native, raw) gave its command "
                   "back exactly")
    # the turn action() makes, forgotten on the way back: lift 5 becomes the 85 its policy never meant
    ran = _ran(tmp_path, capsys, RECORDED_PY.replace('90 - sent["lift.pos"]', 'sent["lift.pos"]'))
    assert ran.endswith("and action(native, raw) gave its command back 80 off at motors.lift")
    # a turn there and back that a double rounds, as an angle in degrees made radians is, is the same command
    ran = _ran(tmp_path, capsys, RECORDED_PY.replace('90 - sent["lift.pos"]', '90 - sent["lift.pos"] + 1e-13'))
    assert ran.endswith("gave its command back exactly")
    sampled = RECORDED_PY + '''
    def sample(self):
        return {"motors": dict.fromkeys(MOTORS, 0.0), "instruction": "fold"}, {"actions": [[0.0] * 3] * 4}
'''
    assert _ran(tmp_path, capsys, sampled).startswith("observation(raw) and action(native, raw) ran once on sample(); "
                                                      "recorded(row) ran once on sample_recorded(), and")


def test_an_arms_own_thing_named_recorded_is_checked_as_an_arm_without_one(tmp_path, capsys):
    own = RECORDED_PY.partition("    def recorded")[0] + "    def recorded(self):\n        return 3\n"
    assert _ran(tmp_path, capsys, own) == NOT_RUN


def test_recorded_without_a_sample_of_its_own_is_said_not_to_have_run(tmp_path, capsys):
    ran = _ran(tmp_path, capsys, RECORDED_PY.partition("    def sample_recorded")[0])
    assert ran.endswith("; recorded(row) not run: its class has no sample_recorded() - give it one that returns (row, "
                        "command), a frame as a dataset holds it and what the robot was sent then")


def test_push_check_lists_names_read_from_a_recorded_sample(tmp_path):
    source = RECORDED_PY.replace('seen, sent =', 'wrist = row["observation.images.wrist"]\n        seen, sent =')
    source = source.replace('"task": "fold the towel"',
                            '"task": "fold the towel", "observation.images.wrist": [[[0, 0, 0]]]')
    folder = write_arm(tmp_path / "recorded", "recorded-user", arm_py=source)

    found, notes, _ = checked(folder, recording_reads=True)

    assert notes == []
    assert found.recording_layouts == [{"has": {}, "columns": [
        "action", "action/gripper.pos", "action/lift.pos", "action/pan.pos", "observation.images.wrist",
        "observation.state", "observation.state/gripper.pos", "observation.state/lift.pos", "observation.state/pan.pos",
    ]}]
    assert check(folder).recording_layouts is None


def test_push_check_leaves_dynamic_recording_columns_as_unknown(tmp_path):
    source = RECORDED_PY.replace('seen, sent =', 'names = list(row)\n        seen, sent =')
    folder = write_arm(tmp_path / "recorded", "recorded-user", arm_py=source)

    found, notes, _ = checked(folder, recording_reads=True)

    assert found.recording_layouts is None
    assert any("recorded(row)" in note and "column" in note for note in notes)


def test_push_check_keeps_an_optional_camera_out_of_the_layout_without_it(tmp_path):
    camera = "observation.images.wrist"
    read = f'wrist = row["{camera}"] if "{camera}" in row else None'
    source = RECORDED_PY.replace('seen, sent =', f'{read}\n        seen, sent =')
    source = source.replace('"task": "fold the towel"',
                            f'"task": "fold the towel", "{camera}": [[[0, 0, 0]]]')
    folder = write_arm(tmp_path / "recorded", "recorded-user", arm_py=source)

    found, _, _ = checked(folder, recording_reads=True)

    assert {layout["has"][camera]: camera in layout["columns"] for layout in found.recording_layouts} == {
        True: True, False: False,
    }


def test_push_check_records_a_required_camera_read_with_get(tmp_path):
    wrist = "observation.images.wrist"
    source = RECORDED_PY.replace(
        "seen, sent =",
        f'image = row.get("{wrist}")\n'
        '        if image is None:\n'
        '            raise ValueError("a wrist picture is required")\n'
        '        seen, sent =',
    ).replace('"task": "fold the towel"', f'"task": "fold the towel", "{wrist}": [[[10, 20, 30]]]')
    folder = write_arm(tmp_path / "recorded", "recorded-user", arm_py=source)

    found, notes, _ = checked(folder, recording_reads=True)

    assert notes == []
    assert wrist in found.recording_layouts[0]["columns"]


def test_push_check_keeps_an_alternate_camera_whose_shape_is_checked(tmp_path):
    wrist, front = "observation.images.wrist", "observation.images.front"
    source = RECORDED_PY.replace(
        "seen, sent =",
        f'image = row.get("{wrist}")\n'
        '        if image is None:\n'
        f'            image = row["{front}"]\n'
        '        if image.ndim != 3 or image.shape[-1] != 3:\n'
        '            raise ValueError("the camera must supply RGB pictures")\n'
        '        seen, sent =',
    ).replace('"task": "fold the towel"', f'"task": "fold the towel", "{wrist}": [[[10, 20, 30]]]')
    folder = write_arm(tmp_path / "recorded", "recorded-user", arm_py=source)

    found, notes, _ = checked(folder, recording_reads=True)

    assert notes == []
    assert {layout["has"][wrist]: set(layout["columns"]) & {wrist, front} for layout in found.recording_layouts} == {
        True: {wrist}, False: {front},
    }


@pytest.mark.parametrize("changed, says", [
    (('sent["pan.pos"]', 'sent["main_pan"]'),
     "recorded(row) on sample_recorded() raised KeyError: \"action has no 'main_pan': its numbers are named pan.pos, "
     "lift.pos, gripper.pos\" (arm.py:17)"),
    (('row["task"]', 'row["observation.images.top"]'),
     "recorded(row) on sample_recorded() raised KeyError: \"the dataset has no 'observation.images.top': it has "
     "observation.state, action, task\" (arm.py:16)"),
    (("return raw, {", "return {"), "recorded(row) returns (raw, native), a pair, and it returned dict"),
    (('sent["gripper.pos"]]]', 'sent["gripper.pos"]]] * 2'),
     "recorded(row)'s native holds 2 steps: it is the policy's answer of the one step the frame holds"),
    (('"instruction": row', '"said": row'),
     "observation(raw) on what recorded(row) made raised KeyError: 'instruction' (arm.py:9)"),
    (("for m in MOTORS}, ", "for m in JOINTS}, "), "arm.py:16: recorded uses 'JOINTS', which nothing defines"),
    (('{"motors": {"pan": 4.0, "lift": 5.0, "gripper": 6.0}}', '{"motors": {"pan": 4.0, "lift": 5.0}}'),
     "action(native, raw) gives motors.pan, motors.lift, motors.gripper, and sample_recorded()'s command holds "
     "motors.pan, motors.lift"),
], ids=["a name", "a column", "no pair", "two steps", "observation", "undefined", "another command"])
def test_a_recorded_that_cannot_run_is_no_arm_to_push_yet(tmp_path, changed, says):
    assert changed[0] in RECORDED_PY
    folder = write_arm(tmp_path / "recorded", "recorded-user", arm_py=RECORDED_PY.replace(*changed))
    with pytest.raises(SeqAuthoringError) as refused:
        check(folder)
    assert says in str(refused.value), str(refused.value)
