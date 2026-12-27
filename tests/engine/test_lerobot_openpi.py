# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""A dataset that openpi's own scripts wrote (tests/engine/_openpi_dataset.py), whose columns are not named as LeRobot
names them: `actions`, and no `observation.` before what the robot saw. It is trained on by the names it has.

    python -m pytest -q tests/engine/test_lerobot_openpi.py
"""
import json
import sys

import numpy as np
import pytest

if sys.version_info < (3, 10):          # before seq is imported, which needs 3.10 too
    pytest.skip("training runs on Python 3.10 or later", allow_module_level=True)
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("PIL")

import seq  # noqa: E402
from seq.data_local import column_lines, shown_lines  # noqa: E402
from sequence_ai.arms import robot  # noqa: E402
from sequence_ai.arms.recorded import Recorded, load  # noqa: E402
from sequence_ai.engine.lerobot import Episodes, Together, stats  # noqa: E402
from sequence_ai.engine.lerobot_check import check  # noqa: E402
from sequence_ai.errors import InvalidRequest  # noqa: E402
from tests.arms.robots import write_arm  # noqa: E402
from tests.engine._openpi_dataset import LENGTHS, TASKS, TOTAL, WRITES, value, written  # noqa: E402

BOTH = pytest.mark.parametrize("version", ["v2.1", "v3.0"])
SCRIPTS = pytest.mark.parametrize("script", list(WRITES))

# As the pi05-droid-arm template tells the two DROIDs apart, by the name of their actions' column.
ARM_PY = '''import seq


@seq.arm(name="franka-user")
class Franka_user:
    def observation(self, raw):
        return {"exterior": raw["cameras"]["exterior"], "joints": raw["joints"], "gripper": [raw["gripper"]],
                "prompt": raw["say"]}

    def action(self, native, state):
        return native["actions"]

    def recorded(self, row):
        if "actions" in row:
            raw = {"joints": list(row["joint_position"]), "gripper": 1 - row["gripper_position"][0], "say": row["task"],
                   "cameras": {"exterior": row["exterior_image_1_left"], "wrist": row["wrist_image_left"]}}
            return raw, {"actions": [list(row["actions"])]}
        raise KeyError("this is LeRobot's DROID")
'''


def frame_of(i, features):
    """What frame i's own columns hold, by the names that the script gave them."""
    return {name: value(name, f["shape"], i) for name, f in features.items() if name != "actions"}


def actions_of(i, features):
    return value("actions", features["actions"]["shape"], i)


@BOTH
@SCRIPTS
def test_each_example_is_its_own_frames_by_the_names_the_script_gave_them(tmp_path, script, version):
    fps, features = WRITES[script]
    data = Episodes(written(tmp_path / "d", script, version), hz=fps, horizon=3)
    assert (len(data), data.episodes) == (TOTAL, 2) and data.success.all() and not data.intervention.any()
    for i in range(TOTAL):
        example, episode = data[i], int(i >= LENGTHS[0])
        seen, wanted = example["observation"], frame_of(i, features)
        assert seen.pop("task") == TASKS[episode] and set(seen) == set(wanted)
        for name, held in wanted.items():
            assert seen[name].dtype == held.dtype and np.array_equal(seen[name], held), (name, i)
        last = sum(LENGTHS[:episode + 1]) - 1
        assert np.array_equal(example["actions"], [actions_of(min(i + step, last), features) for step in range(3)])
    numbers = {(name,) for name, f in features.items() if f["dtype"] != "image"}
    assert set(data.columns()) == numbers and {(name,) for name in stats(data)} == numbers


@BOTH
def test_an_arm_is_handed_every_column_by_its_own_name(tmp_path, monkeypatch, version):
    monkeypatch.setattr(robot, "cache_dir", lambda: tmp_path / "cache")
    arm = load(write_arm(tmp_path / "arm", "franka-user", arm_py=ARM_PY))
    fps, features = WRITES["droid"]
    data = Recorded(Episodes(written(tmp_path / "d", "droid", version), hz=fps, horizon=2), arm)
    row = data._row(3, None)
    assert set(row) == {*features, "timestamp", "frame_index", "episode_index", "index", "task_index", "task"}
    assert "action" not in row
    for i in (0, 4, TOTAL - 1):
        example, held = data[i], frame_of(i, features)
        seen = example["observation"]
        assert np.array_equal(seen["exterior"], held["exterior_image_1_left"])
        assert np.allclose(seen["joints"], held["joint_position"])
        assert np.allclose(seen["gripper"], 1 - held["gripper_position"])
        assert seen["prompt"] == TASKS[int(i >= LENGTHS[0])]
        assert np.allclose(example["actions"][0], actions_of(i, features))
    # and a policy's loss a column of the dataset beside what the arm makes of it
    told = data.fingerprint()
    data.hand(["frame_index"])
    assert data[LENGTHS[0] - 1]["columns"]["frame_index"].tolist() == [LENGTHS[0] - 1] * 2
    assert data.fingerprint() != told and data.fingerprint(columns=()) == told


def test_what_counts_the_frames_or_says_how_they_went_is_no_observation(tmp_path):
    more = {"next.reward": ("float32", np.zeros(TOTAL, np.float32)), "next.done": ("bool", np.arange(TOTAL) == 5),
            "is_success": ("bool", np.ones(TOTAL, bool)), "observed_at": ("float32", np.zeros(TOTAL, np.float32)),
            "is_intervention": ("bool", np.arange(TOTAL) > 7), "force": ("float32", np.arange(TOTAL, dtype=np.float32))}
    data = Episodes(written(tmp_path / "d", "libero", more=more), hz=10, horizon=1)
    assert set(data[0]["observation"]) == {"image", "wrist_image", "state", "force", "task"}
    assert data[TOTAL - 1]["intervention"].tolist() == [True] and data.success.all()


def test_a_column_that_no_robot_sends_is_not_read_and_is_said(tmp_path):
    """Names and types of public datasets with no observation. in them: a policy handed one learns from what it has on
    no robot, the answer itself most of all."""
    ones, count = np.ones(TOTAL, np.float32), np.arange(TOTAL)
    no = {"rel_actions": ones, "joint_actions": ones, "actions_commanded": ones, "obs.state.other.last_action": ones,
          "reward": ones, "discount": ones, "value": ones, "sim_timestamp": ones, "success": count > 5,
          "is_last": count > 9, "step_idx": count, "subtask_index": count}
    yes = {"gripper_value": ones, "scene_obs": ones, "interaction_force": ones, "time_of_flight": ones}
    columns = {**no, **yes, "instruction": np.array(["fold"] * TOTAL)}
    folder = written(tmp_path / "d", "libero", more={name: (str(held.dtype), held) for name, held in columns.items()})
    info = json.loads((folder / "meta/info.json").read_text())
    info["features"]["instruction"]["dtype"] = "string"
    (folder / "meta/info.json").write_text(json.dumps(info))
    data = Episodes(folder, hz=10, horizon=1)
    assert set(data[0]["observation"]) == {"image", "wrist_image", "state", "task", *yes}
    assert set(data.unread) == {*no, "instruction"}
    assert data.unread["reward"] == "how its episode goes, and not what its robot saw"
    assert data.unread["rel_actions"] == "another form of its actions, and not what its robot saw"
    assert data.unread["step_idx"] == "numbers of int64, which count or mark its frames, and not what its robot saw"
    first, *others = column_lines("d", data)
    assert first == ("d names no column observation.: what its robot saw is taken to be image, wrist_image, state, "
                     "gripper_value, scene_obs, interaction_force, time_of_flight")
    assert "d: reward is not read: how its episode goes, and not what its robot saw" in others
    assert len(others) == len(no) + 1
    # nor is one that the policy's loss takes said not to be read
    assert column_lines("d", data, handed=["reward", "weight"]) == [first, *(s for s in others if ": reward " not in s)]
    # an arm is handed each of them by its name, and takes what it knows
    assert column_lines("d", data, arm=True) == [
        "d: instruction is not read: words, where a policy is handed its episode's task"]
    assert "  not read: reward (how its episode goes, and not what its robot saw)" in shown_lines(seq.data_show(folder))
    # one that names what its robot saw is read, and spoken of, as before there were others
    rename(folder, {"state": "observation.state"})
    data = Episodes(folder, hz=10, horizon=1)
    assert set(data[0]["observation"]) == {"observation.state", "task"} and not column_lines("d", data)


def test_where_columns_are_named_as_lerobot_names_them_the_others_are_not_handed_on(tmp_path):
    """What was trained on before is still what it was."""
    folder = written(tmp_path / "d", "libero")
    rename(folder, {"state": "observation.state", "image": "observation.images.top"})
    seen = Episodes(folder, hz=10, horizon=1)[2]
    assert set(seen["observation"]) == {"observation.state", "observation.images.top", "task"}
    assert np.array_equal(seen["actions"][0], actions_of(2, WRITES["libero"][1]))


def test_of_both_names_the_action_is_lerobots(tmp_path):
    folder = written(tmp_path / "d", "libero", more={"action": ("float32", np.arange(TOTAL, dtype=np.float32))})
    example = Episodes(folder, hz=10, horizon=1)[4]
    assert example["actions"].tolist() == [[4]] and set(example["observation"]) == {"image", "wrist_image", "state",
                                                                                   "task"}


def test_datasets_of_the_two_names_are_trained_on_together(tmp_path):
    own, theirs = written(tmp_path / "own", "libero"), written(tmp_path / "theirs", "libero")
    rename(own, {"actions": "action"})
    both = Together([Episodes(folder, hz=10, horizon=1) for folder in (own, theirs)])
    assert np.array_equal(both[1]["actions"], both[TOTAL + 1]["actions"])


def test_a_robot_sent_one_velocity_from_the_start_on_does_not_stand_still(tmp_path):
    """What it is sent is as it began, and where it is is not."""
    folder = written(tmp_path / "d", "droid")
    change(folder, "actions", lambda sent: np.full_like(sent, 0.5))
    assert check(folder).idle == {0: 0, 1: 0} and seq.data_show(folder)["idle_start"]["episodes"] == 0
    for name in ("joint_position", "gripper_position"):
        change(folder, name, lambda at: np.where(np.arange(len(at)).reshape(-1, *[1] * (at.ndim - 1)) < 4, at[0], at))
    assert check(folder).idle == {0: 3, 1: 3}


@BOTH
def test_an_episode_whose_columns_are_broken_is_left_out_and_said(tmp_path, version):
    folder = written(tmp_path / "d", "droid", version)

    def broken(joints):
        joints[2, 5] = np.nan
        return joints

    change(folder, "joint_position", broken, files=1)
    (wrong,) = check(folder).wrong
    assert (wrong["episode"], wrong["why"]) == (0, "joint_position is nan at frame 2")
    data = Episodes(folder, hz=15, horizon=1)
    assert (list(data.left_out), len(data)) == ([0], LENGTHS[1])


def test_actions_that_are_no_numbers_are_said_by_their_name(tmp_path):
    folder = written(tmp_path / "d", "libero")
    info = json.loads((folder / "meta/info.json").read_text())
    info["features"]["actions"]["dtype"] = "string"
    (folder / "meta/info.json").write_text(json.dumps(info))
    with pytest.raises(InvalidRequest, match="its column actions holds no numbers"):
        Episodes(folder, hz=10, horizon=1)


def change(folder, name, turn, files=None):
    """The numbers of the column `name`, a file's as an array, turned into others: in the first `files` of the data."""
    for path in sorted((folder / "data").rglob("*.parquet"))[:files]:
        table = pq.read_table(path)
        at, kind = table.column_names.index(name), table.schema.field(name)
        held = turn(np.array(table[name].to_pylist(), np.float32))
        pq.write_table(table.set_column(at, kind, pa.array(list(held), kind.type)), path)


def rename(folder, names):
    """The dataset in `folder` with columns called something else, {now: then}."""
    info = json.loads((folder / "meta/info.json").read_text())
    info["features"] = {names.get(k, k): f for k, f in info["features"].items()}
    (folder / "meta/info.json").write_text(json.dumps(info))
    for path in (folder / "data").rglob("*.parquet"):
        table = pq.read_table(path)
        pq.write_table(table.rename_columns([names.get(k, k) for k in table.column_names]), path)
