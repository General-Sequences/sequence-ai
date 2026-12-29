# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A dataset of a robot's own units, read as its policy's (sequence_ai/arms/recorded.py): each frame through the arm's
recorded(row) and observation(raw), and its actions each frame's own, as the policy answers them.

    python -m pytest -q tests/arms/test_recorded.py
"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytest.importorskip("sequence_ai.base")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("av")

from sequence_ai.arms import robot  # noqa: E402
from sequence_ai.arms.recorded import Recorded, Row, load, needs_recorded  # noqa: E402
from sequence_ai.engine import compiled  # noqa: E402
from sequence_ai.engine.lerobot import Episodes, Together, stats  # noqa: E402
from sequence_ai.errors import InvalidRequest, NotFound  # noqa: E402
from tests.arms.robots import write_arm  # noqa: E402
from tests.arms.test_robot import platform  # noqa: E402,F401
from tests.engine.test_lerobot import FPS, LENGTHS, MAPS, TOTAL, add, lerobot, shade  # noqa: E402

# A robot that counts its lift in degrees from below, and its policy, in radians from above: frame i of the dataset has
# its lift at i and was sent [i, -i].
ARM_PY = '''import numpy as np
import seq
import sequence_ai


@seq.arm(name="bench-user")
class Bench_user:
    def observation(self, raw):
        return {"cameras": {"top": sequence_ai.Video(raw["camera"])}, "lift": [np.deg2rad(90 - raw["lift"])],
                "prompt": raw["say"]}

    def action(self, native, state):
        return [{"lift": 90 - np.rad2deg(lift), "grip": grip} for lift, grip in native["actions"]]

    def recorded(self, row):
        lift, sent = float(row["observation.state"]["lift.pos"]), row["action"]
        raw = {"lift": lift, "camera": row["observation.images.top"], "say": row["task"]}
        return raw, {"actions": [[np.deg2rad(90 - sent["lift.pos"]), sent["grip.pos"]]]}
'''
RADIANS = np.deg2rad(90 - np.arange(TOTAL))


def dataset(folder, version="v3.0", names=("lift.pos", "grip.pos"), **more):
    """tests/engine/test_lerobot.py's two episodes, their numbers named as a robot's recorder names them."""
    lerobot(folder, version, **more)
    info = json.loads((folder / "meta" / "info.json").read_text())
    info["features"]["action"]["names"] = list(names)
    info["features"]["observation.state"]["names"] = {"motors": ["lift.pos"]}
    (folder / "meta" / "info.json").write_text(json.dumps(info))
    return Episodes(folder, hz=FPS, horizon=3)


@pytest.fixture
def made(tmp_path, monkeypatch):
    """The arm `arm_py` is, loaded from its folder."""
    monkeypatch.setattr(robot, "cache_dir", lambda: tmp_path / "cache")

    def arm(arm_py=ARM_PY, **changed):
        for old, new in changed.values():
            assert arm_py.count(old) == 1, old
            arm_py = arm_py.replace(old, new)
        return load(write_arm(tmp_path / "arm", "bench-user", arm_py=arm_py))

    return arm


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_each_example_is_its_frame_through_the_arm(tmp_path, made, version):
    data = Recorded(dataset(tmp_path / "d", version, labels=[True, False]), made())
    assert len(data) == TOTAL and data.episodes == 2 and data.success.tolist() == [True, False]
    for i in (0, LENGTHS[0] - 1, LENGTHS[0], 15, TOTAL - 1):
        x, last = data[i], (LENGTHS[0] if i < LENGTHS[0] else TOTAL) - 1
        seen = x["observation"]
        assert abs(float(seen["cameras"]["top"].mean()) - shade(i)) < 4.5 and seen["cameras"]["top"].dtype == np.uint8
        assert seen["lift"] == pytest.approx([RADIANS[i]]) and seen["prompt"] == ("fold" if i < LENGTHS[0] else "stack")
        at = np.minimum([i, i + 1, i + 2], last)                # each step's own frame, turned by itself
        assert x["actions"] == pytest.approx(np.stack([RADIANS[at], -at], axis=1), abs=1e-5)
        assert x["mask"].tolist() == [t <= last for t in (i, i + 1, i + 2)]


@pytest.mark.parametrize("words", ["", "unspecified"])
def test_what_does_not_say_what_it_was_asked_is_told_of_where_the_arm_reads_it(tmp_path, made, words):
    """A policy that is asked in words learns those frames with none, and no error says so."""
    dataset(tmp_path / "d")
    dataset(tmp_path / "labelled", labels=[True, False])

    def read(arm, *tasks, of="d"):
        pq.write_table(pa.table({"task_index": [0, 1], "task": list(tasks)}), tmp_path / of / "meta" / "tasks.parquet")
        return Recorded(Episodes(tmp_path / of, hz=FPS, horizon=3), arm)

    some = read(made(), "fold", words)
    assert [some[i]["observation"]["prompt"] for i in (0, LENGTHS[0])] == ["fold", ""]
    learns = "The policy learns from them with no instruction"
    assert some.notes == [f"1 of 2 episodes do not say what the robot was asked to do: 1. {learns}"]
    assert read(made(), words, words).notes == [f"no episode says what the robot was asked to do. {learns}"]
    assert read(made(), "fold", "stack").notes == []
    assert read(made(), "fold", words, of="labelled").notes == []           # nothing is learned from a failure
    for own in ('"hold"', 'row["task"] or "hold"'):                         # nor told nothing by an arm that says it
        assert read(made(say=('"say": row["task"]', f'"say": {own}')), "fold", words).notes == []


def test_its_statistics_are_of_the_numbers_the_policy_reads(tmp_path, made):
    held = stats(Recorded(dataset(tmp_path / "d"), made()))
    assert held["lift"]["mean"] == pytest.approx([RADIANS.mean()])
    assert held["lift"]["max"] == pytest.approx([RADIANS[0]])
    assert held["actions"]["min"] == pytest.approx([RADIANS[-1], 1 - TOTAL])
    assert sorted(held) == ["actions", "lift"]                  # none of a picture, nor of the columns it was made from


def test_how_far_each_step_goes_is_in_the_policys_own_units(tmp_path, made):
    joints = '"arm": {"joints": [np.deg2rad(90 - raw["lift"]), 7.0]}'
    data = Recorded(dataset(tmp_path / "d"), made(changed=('"lift": [np.deg2rad(90 - raw["lift"])]', joints)))
    went = np.concatenate([data[i]["actions"] - data[i]["observation"]["arm"]["joints"] for i in range(TOTAL)])
    held = stats(data)["relative_actions"]["arm"]["joints"]
    assert held["min"] == pytest.approx(went.min(0), rel=1e-5) and held["mean"] == pytest.approx(went.mean(0), rel=1e-5)
    assert held["max"] == pytest.approx([0.0, -7.0], abs=1e-6)  # it lifts all along, and each episode ends where it is


@pytest.mark.parametrize("changed, says", [
    (('[[np.deg2rad(90 - sent["lift.pos"])', '[[float("nan") if lift == 12 else 0.0'),
     "episode 1, frame 3: bench-user's recorded(row) made actions[0] nan: "),
    (("[np.deg2rad(90 - raw", "[np.nan if raw['lift'] == 9 else np.deg2rad(90 - raw"),
     "episode 1, frame 0: bench-user's observation(raw) made lift[0] nan: "),
    (('sent["grip.pos"]]]', 'sent["grip.pos"]] + [0.0] * (lift == 4)]'),
     "episode 0, frame 4: bench-user's recorded(row) made actions of shape (3,), and of (2,) from the first frame"),
    (('"lift": [', '"lift": [0.0] * (raw["lift"] == 13) + ['),
     "episode 1, frame 4: bench-user's observation(raw) made lift of shape (2,), and of (1,) from the first frame"),
    (('"prompt": raw["say"]', '**({"more": 1.0} if raw["lift"] == 2 else {})'),
     "episode 0, frame 2: bench-user's observation(raw) made lift (1,), more, and lift (1,) from the first frame"),
    (("lift, sent = ", "assert row['observation.state'][0] != 5, 'stuck'; lift, sent = "),
     "episode 0, frame 5: bench-user's recorded(row) raised AssertionError: stuck (arm.py:16)"),
], ids=["no number", "no number seen", "a wider action", "a longer list", "another key", "raised"])
def test_a_frame_the_arm_cannot_turn_is_named(tmp_path, made, changed, says):
    with pytest.raises(InvalidRequest) as refused:
        Recorded(dataset(tmp_path / "d"), made(changed=changed))
    assert says in str(refused.value), str(refused.value)
    assert str(tmp_path / "d") in str(refused.value)


def test_a_camera_the_dataset_names_otherwise_is_said_with_those_it_has(tmp_path, made):
    with pytest.raises(InvalidRequest) as refused:
        Recorded(dataset(tmp_path / "d"), made(changed=("observation.images.top", "observation.images.up")))
    assert ("episode 0, frame 0: bench-user's recorded(row) raised KeyError: \"the dataset has no "
            "'observation.images.up': its camera is top. Where that is up, say so as you train: --camera up=top, or "
            "cameras={'up': 'top'}\" (arm.py:17)") in str(refused.value), str(refused.value)


@pytest.mark.parametrize("missed, cameras, says", [
    ("observation.images.up", ["left", "right", "wrist"], "its cameras are left, right and wrist. Where one of them is "
     "up, say so as you train: --camera up=<its name>, or cameras={'up': '<its name>'}"),
    # openpi's scripts put nothing before a camera's name, and one of either kind is read as none of the other
    ("image", ["wrist_image"], "its camera is wrist_image. Where that is image, say so as you train: --camera "
     "image=wrist_image, or cameras={'image': 'wrist_image'}"),
    # whoever recorded it named it, and what a shell would run of a name is not there to be pasted
    ("image", ["image'$(touch ran)'"], "its camera is image'$(touch ran)'. Where that is image, say so as you train: "
     "--camera image=<its name>, or cameras={'image': '<its name>'}"),
    ("observation.images.up", ["wrist_image"], None), ("image", ["left"], None),
    ("observation.images.up", [], None), ("gripper_position", ["left"], None)])
def test_what_a_dataset_has_in_place_of_a_column_is_its_cameras_for_a_camera_alone(missed, cameras, says):
    own = [name if "image" in name else f"observation.images.{name}" for name in cameras]
    row = Row([*own, "action", "task"], None, own)
    with pytest.raises(KeyError) as no:
        row[missed]
    has = ", ".join([*own, "action", "task"])
    assert no.value.args[0] == f"the dataset has no {missed!r}: {says or 'it has ' + has}"


def test_a_camera_is_read_by_the_name_the_arm_has_for_it(tmp_path, made):
    """An arm that reads `up`, and a dataset whose recorder called that camera `top`."""
    arm = made(changed=("observation.images.top", "observation.images.up"))
    dataset(tmp_path / "d")
    data = Recorded(Episodes(tmp_path / "d", hz=FPS, horizon=3, cameras={"up": "top"}), arm)
    for i in (0, LENGTHS[0], TOTAL - 1):
        assert abs(float(data[i]["observation"]["cameras"]["top"].mean()) - shade(i)) < 4.5
        assert data[i]["observation"]["lift"] == pytest.approx([RADIANS[i]])
    row = data._row(3, None)
    assert "observation.images.up" in row and "observation.images.top" not in row
    with pytest.raises(KeyError, match="the dataset has no 'observation.images.top': it has observation.images.up, "):
        row["observation.images.top"]


def test_an_arm_with_no_recorded_says_what_to_write(made):
    arm = made(changed=("def recorded", "def turned"))
    with pytest.raises(InvalidRequest, match=r"bench-user has no recorded\(self, row\), .* returns \(raw, native\)"):
        needs_recorded(arm)
    # its own thing of that name: connected as it is (tests/test_seq_arm.py), and no way back from a dataset
    arm = made(changed=("def recorded(self, row):", "def recorded(self):\n        row = {}"))
    with pytest.raises(InvalidRequest, match=r"bench-user has no recorded\(self, row\), "):
        needs_recorded(arm)


def test_an_arm_by_its_name_is_the_one_this_machine_keeps(tmp_path, monkeypatch, platform):  # noqa: F811
    """Downloaded once, and read from this machine after it with no key and nothing asked, as a robot runs it."""
    before = write_arm(tmp_path / "before", "bench-user", arm_py=ARM_PY.replace("def recorded", "def turned"))
    platform.push("bench-user", before)
    with pytest.raises(InvalidRequest, match=r"bench-user has no recorded\(self, row\)") as refused:
        needs_recorded(load("bench-user", base_url=platform.url))
    assert refused.value.hint == "`sequence arm pull bench-user` moves this machine to its newest"
    platform.push("bench-user", write_arm(tmp_path / "now", "bench-user", arm_py=ARM_PY))
    robot.pull("bench-user", base_url=platform.url)
    asked = len(platform.api.asked)
    monkeypatch.delenv("SEQUENCES_API_KEY")
    assert load("bench-user", base_url=platform.url).sha256 == platform.versions["bench-user"][1][1]
    assert len(platform.api.asked) == asked
    with pytest.raises(NotFound, match="set SEQUENCES_API_KEY .* for its first download: this machine keeps it then"):
        load("another-user", base_url=platform.url)


@pytest.mark.parametrize("changed", [
    ('raw["camera"])}', 'raw["camera"][8:40, 8:40].reshape(32, 32, 3))}'),
    ('"prompt": raw["say"]', '"size": list(raw["camera"].shape[:2])'),
    ('"prompt": raw["say"]', '"shade": float(raw["camera"].mean())'),
], ids=["cropped", "its size", "what it shows"])
def test_the_numbers_are_the_ones_its_own_pictures_give(tmp_path, made, changed):
    """The numbers of every frame are read before training, with black in its pictures' place wherever that changes
    none of them - and for these arms it does."""
    data = Recorded(dataset(tmp_path / "d"), made(changed=changed))
    held = stats(data)
    assert held["lift"]["min"] == pytest.approx([RADIANS[-1]])
    if "size" in changed[1]:
        assert held["size"]["mean"].tolist() == [48, 64]
    if "shade" in changed[1]:
        each = np.array([data[i]["observation"]["shade"] for i in range(TOTAL)])
        assert held["shade"]["mean"] == pytest.approx(each.mean()) and held["shade"]["max"] == pytest.approx(each.max())


def test_an_arm_that_resizes_its_pictures_resizes_none_while_the_numbers_are_read(tmp_path, made):
    """Resizing is most of what such an arm takes, and hundreds of thousands of frames are read before training: the
    black in their pictures' place is of the size it makes of them."""
    arm = made(changed=('raw["camera"])}', 'self.fitted(raw["camera"]))}'), also=("    def action(", '''    resized = []

    def fitted(self, picture):
        import time
        if picture.shape != (24, 32, 3):
            time.sleep(0.005)
            self.resized.append(picture.shape)
        return np.resize(picture, (24, 32, 3))

    def action('''))
    data = Recorded(dataset(tmp_path / "d"), arm)
    assert len(arm.instance.resized) < TOTAL
    assert stats(data)["lift"]["mean"] == pytest.approx([RADIANS.mean()])
    assert data[3]["observation"]["cameras"]["top"].shape == (24, 32, 3) and arm.instance.resized[-1] == (48, 64, 3)


@pytest.mark.parametrize("nearest", [False, True], ids=["handed on", "a number read off it"])
def test_a_map_of_numbers_is_the_frames_own_through_the_arm(tmp_path, monkeypatch, made, nearest):
    monkeypatch.setattr(compiled, "CACHE", tmp_path / "cache")
    folder = tmp_path / "d"
    dataset(folder)
    data = Episodes(add(folder, MAPS), hz=FPS, horizon=3)
    more = ', "nearest": float(raw["depth"].min())' if nearest else ""
    arm = made(raw=('"say": row["task"]}', '"say": row["task"], "depth": row["observation.depth"]}'),
               seen=('"prompt": raw["say"]}', '"prompt": raw["say"], "depth": raw["depth"] / 1000' + more + "}"))
    through = Recorded(data, arm)
    numbers = through.columns()
    assert set(numbers) == {("lift",), ("actions",), *([("nearest",)] if nearest else [])}
    if nearest:
        assert np.array_equal(numbers["nearest",], MAPS["observation.depth"].min(axis=(1, 2)))
    for i in (0, TOTAL - 1):
        assert np.array_equal(through[i]["observation"]["depth"], MAPS["observation.depth"][i] / 1000)


def test_a_run_goes_on_with_its_own_arm_alone(tmp_path, made):
    plain = dataset(tmp_path / "d")
    first, again = (Recorded(plain, made()).fingerprint() for _ in range(2))
    other = Recorded(plain, made(changed=("90 - raw", "89 - raw"))).fingerprint()
    assert first == again and len({plain.fingerprint(), first, other}) == 3


def test_each_thread_that_reads_has_an_arm_of_its_own(tmp_path, made):
    """An arm may keep something of the frame it was handed last, as a robot runs one alone."""
    arm = made(changed=("def observation(self, raw):", '''def observation(self, raw):
        import time
        self.last = raw
        time.sleep(0.002)
        raw = self.last'''))
    data = Recorded(dataset(tmp_path / "d"), arm)
    with ThreadPoolExecutor(8) as pool:
        for i, x in enumerate(pool.map(data.__getitem__, range(TOTAL))):
            assert x["observation"]["lift"] == pytest.approx([RADIANS[i]])


def test_it_trains_beside_another_of_the_policys_units(tmp_path, made):
    parts = [Recorded(dataset(tmp_path / v, v), made()) for v in ("v3.0", "v2.1")]
    both = Together(parts)
    assert both[TOTAL + 2]["observation"]["lift"] == pytest.approx([RADIANS[2]])
    assert stats(both)["lift"]["mean"] == pytest.approx([RADIANS.mean()])


def test_a_row_is_the_frames_columns_by_the_datasets_own_names(tmp_path, made):
    """An arm's author reads a number by the name its recorder gave it, or by its place."""
    arm = made(changed=("lift, sent = ", "self.keep(row); lift, sent = "),
               more=("    def action(", "    def keep(self, row):\n        rows.append(row)\n\n    def action("),
               top=("import seq\n", "import seq\nrows = []\n"))
    Recorded(dataset(tmp_path / "d"), arm)
    row = arm.module.rows[-1]
    assert list(row) == ["observation.images.top", "observation.state", "action", "next.success", "task"]
    assert row["action"].names == ("lift.pos", "grip.pos") and row["action"][:1].names == ()
    last = TOTAL - 1
    assert row["action"]["grip.pos"] == row["action"][1] == row["action"][-1] == -last
    assert row["action"][:2].tolist() == [last, -last] and row["action"].dtype == np.float32
    assert row["observation.state"].names == ("lift.pos",) and row["next.success"].tolist() == [False]
    assert row.get("observation.velocity") is None and "observation.velocity" not in row
    with pytest.raises(KeyError, match="action has no 'wrist.pos': its numbers are named lift.pos, grip.pos"):
        row["action"]["wrist.pos"]
    row["action"][0] = 99                                       # a frame's own copy: the dataset is not changed by it
    assert row["action"][0] == last
    given = Row.of({"action": [1.0, 2.0], "task": "fold"})
    with pytest.raises(KeyError, match="the dataset names none of action's numbers"):
        given["action"]["lift.pos"]
