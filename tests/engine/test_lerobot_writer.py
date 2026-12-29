# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""A dataset written an episode at a time (engine/lerobot_writer.py): read back it is what was seen and done, a robot's
own video goes in as it was sent, and what a machine loses with its power is the episode it was in."""
import gc
import json
import os
import signal
import subprocess
import sys
import weakref
from fractions import Fraction

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
av = pytest.importorskip("av")

from sequence_ai.base.codec import marked  # noqa: E402
from sequence_ai.base.contract.robot_io import infer_robot_io  # noqa: E402
from sequence_ai.engine.lerobot import Episodes, stats  # noqa: E402
from sequence_ai.engine.lerobot_writer import Writer, _Camera  # noqa: E402
from sequence_ai.engine.stack import stack  # noqa: E402
from sequence_ai.errors import InvalidRequest  # noqa: E402
from sequence_ai.network import msgpack_io  # noqa: E402

TOP = "observation.images.top"


def scene(i, h=48, w=64):
    """A picture that moves with i, by more than a video codec moves it."""
    yy, xx = np.mgrid[0:h, 0:w]
    return np.clip(np.stack([20 + 5 * i + 0 * xx, 40 + 2 * xx, 200 - 3 * yy], -1), 0, 255).astype(np.uint8)


def seen(i, **more):
    return {"top": scene(i), "q": np.arange(3, dtype=np.float32) + i, "prompt": "fold", **more}


def table(folder, glob):
    return pa.concat_tables([pq.read_table(p) for p in sorted(folder.glob(glob))])


def slices(unit, kinds=(1, 5)):
    """The coded picture of an access unit: its NAL units but the parameter sets, which an MP4 keeps in its header too,
    each whatever way it is marked off. With `kinds` (7, 8) those alone."""
    unit = bytes(unit)
    if unit[:3] == b"\0\0\1" or unit[:4] == b"\0\0\0\1":
        parts = [p.rstrip(b"\0") for p in unit.split(b"\0\0\1")]
    else:
        parts, at = [], 0
        while at < len(unit):
            size = int.from_bytes(unit[at:at + 4], "big")
            parts, at = [*parts, unit[at + 4:at + 4 + size].rstrip(b"\0")], at + 4 + size
    return [p for p in parts if p and p[0] & 31 in kinds]


def held(folder, camera=TOP, episode=0):
    """What an episode's video holds: each frame's coded picture, whether it is a keyframe, and its time."""
    with av.open(str(folder / f"videos/{camera}/chunk-000/file-{episode:03d}.mp4")) as video:
        return [(slices(p), p.is_keyframe, float(p.pts * p.time_base)) for p in video.demux(video=0) if p.size]


def test_what_was_added_is_what_training_reads(tmp_path):
    sent = []
    with Writer(tmp_path / "d", fps=10) as out:
        for e, (length, success) in enumerate(((7, True), (4, False))):
            for i in range(length):
                sent.append(({"cameras": [scene(e + i), scene(e + i + 3, 24, 32)], "closed": i > 2,
                              "robot": {"q": [i, 0.5], "grip": 0.1 * i}, "prompt": f"task {e}"}, [e, i / 2]))
                out.add(*sent[-1], at=100 * e + i / 9.5)
            assert out.end_episode(success=success) == e
        assert (out.episodes, out.frames) == (2, 11)
    data = Episodes(tmp_path / "d", hz=10, horizon=2)
    assert len(data) == 11 and data.success.tolist() == [True, False]
    for i in np.random.default_rng(0).permutation(11):
        (observation, action), got = sent[i], data[int(i)]
        now = got["observation"]
        assert now.keys() == observation.keys() and now["prompt"] == observation["prompt"]
        for was, picture in zip(observation["cameras"], now["cameras"]):
            assert picture.shape == was.shape and np.abs(picture.astype(int) - was).mean() < 4
        assert now["robot"]["q"] == pytest.approx(observation["robot"]["q"])
        assert float(now["robot"]["grip"]) == pytest.approx(observation["robot"]["grip"])
        assert bool(now["closed"]) is observation["closed"]
        assert got["actions"][0].tolist() == action


def test_a_batch_is_shaped_as_a_batch_of_what_the_robot_sends(tmp_path):
    """A number is (B,) of a batch in training as it is where the policy is served, not (B, 1)."""
    sent = [{"grip": 0.25 * i, "np": np.float32(i), "zero": np.array(i, np.float64), "n": i, "closed": i > 1,
             "one": [0.5 * i], "row": np.full((1,), i, np.float32), "q": [1.0, i], "m": np.full((2, 1), i, np.float32),
             "robot": {"width": i / 2}, "prompt": "fold"} for i in range(4)]
    for part in (sent[:2], sent[2:]):                                       # the second gone on with, by a new writer
        with Writer(tmp_path / "d", fps=10) as out:
            for observation in part:
                out.add(observation, [0.0])
            out.end_episode()
    data = Episodes(tmp_path / "d", hz=10, horizon=1)
    handed, trained = stack(sent), stack([data[i]["observation"] for i in range(4)])
    assert trained.keys() == handed.keys() and trained["robot"]["width"].shape == (4,)
    for name in handed.keys() - {"prompt", "robot"}:
        assert (trained[name].shape, trained[name].dtype) == (handed[name].shape, handed[name].dtype), name
        assert np.array_equal(trained[name], handed[name]), name
    assert {at: v.shape[1:] for at, v in data.columns().items()} == \
        {(name,): handed[name].shape[1:] for name in handed.keys() - {"prompt", "robot"}} | \
        {("robot", "width"): (), ("actions",): (1,)}
    for i, observation in enumerate(sent):                                  # each in the type a server hands it on in
        there, here = msgpack_io.unpack(msgpack_io.pack(observation)), data[i]["observation"]
        assert {k: type(v) for k, v in here.items() if k != "zero"} == \
            {k: type(v) for k, v in there.items() if k != "zero"}


def same(got, sent):
    """Whether `got` is what was sent, to the last digit and in its own type."""
    kinds = {np.asarray(x).dtype for x in (got, sent)}
    return len(kinds) == 1 and np.array_equal(got, sent) and isinstance(got, list) == isinstance(sent, list)


def test_every_number_is_handed_back_to_its_last_digit(tmp_path):
    """A float32 holds a timestamp to the minute, and a whole number to 2**24."""
    sent = [{"t": 1798007580.382 + i / 30, "ns": 1798007580382000001 + i, "third": np.full(2, 1 / 3) * (i + 1),
             "ticks": np.array([2 ** 24 + 1 + i, 1 - 2 ** 31], np.int32), "count": np.array([2 ** 53 + 1 + i, -1]),
             "id": np.uint64(2 ** 64 - 1 - i), "mixed": [i, 0.1, 1798007580.382], "map": np.full((2, 3), 0.1 * i),
             "small": np.array([i, 1 - 2 ** 15], np.int16), "byte": np.uint8(200 + i), "half": np.float16(0.1),
             "single": np.full(3, 0.1 * i, np.float32), "flags": np.array([True, i > 1])} for i in range(4)]
    with Writer(tmp_path / "d", fps=10) as out:
        for i, observation in enumerate(sent):
            out.add(observation, [0.0], reward=0.1 * i)
        out.end_episode()
    data = Episodes(tmp_path / "d", hz=10, horizon=1)
    for i, observation in enumerate(sent):
        got = data[i]["observation"]
        assert [name for name in observation if not same(got[name], observation[name])] == [], i
    features = json.loads((tmp_path / "d/meta/info.json").read_text())["features"]
    # no wider than it has to be: a float32 is what LeRobot's own policies are trained on
    assert {name.removeprefix("observation."): f["dtype"] for name, f in features.items() if "." in name} == {
        **dict.fromkeys(("t", "third", "mixed", "map"), "float64"), **dict.fromkeys(("ns", "ticks", "count"), "int64"),
        **dict.fromkeys(("small", "byte", "half", "single", "flags", "state"), "float32"), "id": "uint64",
        "next.done": "bool"}
    rows = table(tmp_path / "d", "data/*/*.parquet")
    assert rows["reward"].to_pylist() == [0.1 * i for i in range(4)]
    assert str(rows.schema.field("observation.third").type) == "list<element: double>"


def test_a_number_a_column_cannot_hold_widens_it_and_what_was_kept_stays(tmp_path):
    """In the same step of an episode, after some of its steps went to the disk, in a later episode, and in a folder
    gone on with."""
    def step(i, grip, q, ticks, edge=2):
        return {"grip": grip, "q": q, "ticks": ticks, "map": np.full((edge, edge), i + 0.5, np.float32)}

    whole = step(0, 0, [0, 7], np.int16(-3))
    after = [step(1, 0.1, [0.1, 7], np.int32(2 ** 30 + 1)), step(2, 1798007580.382, [1, 7], np.int16(5))]
    sent = []
    for folder, parts in (("at once", [[whole, *after]]), ("later", [[whole], after, [whole]])):
        for part in parts:
            with Writer(tmp_path / folder, fps=10) as out:
                for observation in part:
                    out.add(observation, [0.0])
                out.end_episode()
        data = Episodes(tmp_path / folder, hz=10, horizon=1)
        sent = [observation for part in parts for observation in part]
        for i, observation in enumerate(sent):
            got = data[i]["observation"]
            assert [n for n in observation if not np.array_equal(got[n], observation[n])] == [], (folder, i)
        assert data[0]["observation"]["grip"] == 0 and isinstance(data[0]["observation"]["grip"], float)
    # 9 MB a step: four are on the disk and two in memory when the seventh's grip is no whole number
    sent = [step(i, i + 1 if i < 6 else 0.1 * i, [i, 7], np.int16(i), edge=1500) for i in range(8)]
    with Writer(tmp_path / "wide", fps=10) as out:
        for i, observation in enumerate(sent):
            if i == 6:
                assert out._episode.sheet is not None and len(out._episode.rows["index"]) == 2
            out.add(observation, [0.0])
        out.end_episode()
    data = Episodes(tmp_path / "wide", hz=10, horizon=1)
    for i, observation in enumerate(sent):
        got = data[i]["observation"]
        assert [n for n in observation if not np.array_equal(got[n], observation[n])] == [], i


def test_a_number_that_was_whole_at_first_keeps_what_comes_after(tmp_path):
    """A robot's JSON says 0 and then 0.5: read back by the first step's type, every later one would be cut to 0."""
    sent = [{"grip": 0, "q": [0, 0], "a": np.zeros(2, np.uint8)},
            {"grip": 0.5, "q": [0.25, 1], "a": np.array([-1, 2])}]
    for part in (sent, sent[1:]):                                           # the second gone on with, by a new writer
        with Writer(tmp_path / "d", fps=10) as out:
            for observation in part:
                out.add(observation, [0.0])
            out.end_episode()
    data = Episodes(tmp_path / "d", hz=10, horizon=1)
    for i, was in enumerate([*sent, *sent[1:]]):
        now = data[i]["observation"]
        assert (now["grip"], now["q"], now["a"].tolist()) == (was["grip"], was["q"], was["a"].tolist())


def test_a_bool_where_a_number_was_is_a_number_and_a_number_where_a_bool_was_is_refused(tmp_path):
    with Writer(tmp_path / "d", fps=10) as out:
        for i, grip in enumerate((0.5, True, np.bool_(False), 1)):
            out.add(seen(i, grip=grip, closed=bool(i % 2)))
        with pytest.raises(InvalidRequest, match="closed is 1 number at this step and a bool at those before it"):
            out.add(seen(4, grip=0.5, closed=0.5))
        out.end_episode()
    held = table(tmp_path / "d", "data/*/*.parquet").to_pydict()
    assert held["observation.grip"] == [0.5, 1.0, 0.0, 1.0] and held["observation.closed"] == [False, True, False, True]


def test_a_camera_under_a_name_longer_than_a_files_is_read_back_by_its_own(tmp_path):
    names = ["é" * 200 + end for end in ("left", "right")] + ["front"]                      # é is two bytes
    with Writer(tmp_path / "d", fps=10) as out:
        for i in range(3):
            out.add({name: scene(i + 10 * n) for n, name in enumerate(names)}, [0.0])
        out.end_episode()
    with Writer(tmp_path / "d", fps=10) as out:                                             # and gone on with
        out.add({name: scene(3 + 10 * n) for n, name in enumerate(names)}, [0.0])
        out.end_episode()
    videos = {p.name for p in (tmp_path / "d/videos").iterdir()}
    assert len(videos) == 3 and "observation.images.front" in videos and max(len(v.encode()) for v in videos) == 250
    last = Episodes(tmp_path / "d", hz=10, horizon=1)[3]["observation"]
    for n, name in enumerate(names):
        assert abs(int(last[name][0, 0, 0]) - (35 + 50 * n)) < 10


def test_an_observation_that_is_one_array_is_handed_back_as_one(tmp_path):
    with Writer(tmp_path / "d", fps=10) as out:
        for i in range(3):
            out.add(np.arange(4, dtype=np.float32) + i, [0.0])
        out.end_episode()
    data = Episodes(tmp_path / "d", hz=10, horizon=1)
    assert data[2]["observation"].tolist() == [2, 3, 4, 5]
    assert stats(data)["observation.value"]["max"].tolist() == [2, 3, 4, 5]


def test_a_place_in_a_list_that_held_nothing_holds_nothing(tmp_path):
    with Writer(tmp_path / "d", fps=10) as out:
        out.add({"cams": [scene(1), None, scene(9)], "q": [1.0]}, [0.0])
        out.end_episode()
    first, none, last = Episodes(tmp_path / "d", hz=10, horizon=1)[0]["observation"]["cams"]
    assert none is None and all(np.abs(got.astype(int) - scene(i)).mean() < 4 for got, i in ((first, 1), (last, 9)))


def test_each_frame_is_of_what_its_robot_was_asked_by_then(tmp_path):
    """However late it is asked, and however often in one episode: LeRobot has a task at every frame."""
    sent = [[{}, {"prompt": ""}, {"prompt": "fold"}, {}, {"prompt": " stack "}, {"prompt": "fold"}],
            [{"prompt": ""}, {"prompt": "stack"}], [{}, {}]]
    asked = [["", "", "fold", "fold", "stack", "fold"], ["", "stack"], ["", ""]]
    with Writer(tmp_path / "d", fps=10) as out:
        for steps in sent:
            for i, more in enumerate(steps):
                out.add({"q": [float(i)], **more}, [0.0])
            out.end_episode()
    data = Episodes(tmp_path / "d", hz=10, horizon=1)
    assert [data[i]["observation"]["prompt"] for i in range(len(data))] == [words for each in asked for words in each]
    rows = table(tmp_path / "d", "meta/episodes/*/*.parquet").to_pydict()
    assert rows["tasks"] == [["unspecified", "fold", "stack"], ["unspecified", "stack"], ["unspecified"]]
    assert data.unasked == [2]


@pytest.mark.parametrize("first, then, key", [
    ({}, {"prompt": "fold"}, "prompt"), ({"prompt": ""}, {"prompt": "fold"}, "prompt"),
    # words are the instruction wherever they come first, and an empty one says no more than where one may come
    ({"prompt": ""}, {"prompt": "", "task_name": "fold"}, "task_name"),
], ids=["no key at first", "an empty one", "another key"])
def test_where_its_robots_task_is_is_looked_for_until_one_is_said(tmp_path, first, then, key):
    """Over episodes, and by a writer that goes on with a folder where none was."""
    for more in first, then, {}:
        with Writer(tmp_path / "d", fps=10) as out:
            out.add({"q": [0.0], **more}, [0.0])
            out.end_episode()
    capture = json.loads((tmp_path / "d/meta/capture.json").read_text())
    assert capture["sent_as"]["task"] == {"key": [key]} and "empty_task" not in capture
    data = Episodes(tmp_path / "d", hz=10, horizon=1)
    assert [data[i]["observation"][key] for i in range(3)] == ["", "fold", ""]


@pytest.mark.parametrize("sent, keys", [
    ([{"robot": {"prompt": ""}}, {}], ["robot", "prompt"]), ([{"task_name": "", "instruction": " "}], ["instruction"]),
    ([{}, {}], None),
], ids=["an empty one", "two, one of them named so", "none"])
def test_a_robot_that_was_asked_nothing_says_where_its_empty_task_was_and_has_none(tmp_path, sent, keys):
    """Its arm reads it there, as on the robot (arms/taken.py). Beside another dataset it is one with no task."""
    for more in sent:
        with Writer(tmp_path / "d", fps=10) as out:
            out.add({"q": [0.0], **more}, [0.0])
            out.end_episode()
    capture = json.loads((tmp_path / "d/meta/capture.json").read_text())
    assert capture.get("empty_task") == keys and "task" not in capture["sent_as"]
    assert Episodes(tmp_path / "d", hz=10, horizon=1)[0]["observation"].keys() == {"q"}


@pytest.mark.parametrize("again", [False, True], ids=["one writer", "a writer an episode"])
def test_a_text_that_only_holds_a_tasks_word_gives_way_to_the_instruction_as_it_comes(tmp_path, again):
    """A run's number under task_id stands for the instruction only where there is none: a prompt that is empty till its
    robot is asked is kept from then on, as where an observation holds words under both."""
    sent = [[{"prompt": "", "task_id": "17"}, {"prompt": "fold", "task_id": "17"}, {"prompt": "", "task_id": "17"}],
            [{"prompt": "", "task_id": "18"}, {"prompt": "stack", "task_id": "18"}]]
    for steps in (sent if again else [None]):
        with Writer(tmp_path / "d", fps=10) as out:
            for each in ([steps] if again else sent):
                for more in each:
                    out.add({"q": [0.0], **more}, [0.0])
                out.end_episode()
    data = Episodes(tmp_path / "d", hz=10, horizon=1)
    assert [data[i]["observation"]["prompt"] for i in range(5)] == ["17", "fold", "fold", "", "stack"]


def test_a_task_of_blanks_is_none(tmp_path):
    with Writer(tmp_path / "d", fps=10) as out:
        for more, task in ({}, " "), ({"prompt": "fold"}, " "), ({"prompt": "fold"}, "stack"):
            out.add({"q": [0.0], **more}, [0.0], task=task)
        out.end_episode()
    data = Episodes(tmp_path / "d", hz=10, horizon=1)
    assert list(data.tasks.values()) == ["unspecified", "fold", "stack"]


def test_once_its_robot_was_asked_something_that_is_where_its_task_is(tmp_path):
    """What another key says after that is no task: a run's number, beside an instruction that is empty for a while."""
    with Writer(tmp_path / "d", fps=10) as out:
        for more in {"prompt": "fold"}, {"prompt": "", "task_id": "17"}, {"task_id": "18"}:
            out.add({"q": [0.0], **more}, [0.0])
        out.end_episode()
    with Writer(tmp_path / "d", fps=10) as out:
        out.add({"q": [0.0], "prompt": "", "task_id": "19"}, [0.0])
        out.end_episode()
    data = Episodes(tmp_path / "d", hz=10, horizon=1)
    assert [data[i]["observation"]["prompt"] for i in range(4)] == ["fold", "fold", "fold", ""]


def test_the_files_are_lerobots(tmp_path):
    with Writer(tmp_path / "d", fps=10) as out:
        for e, (length, success) in enumerate(((7, True), (4, None), (5, False))):
            for i in range(length):
                out.add(seen(e + i, prompt=f"task {e // 2}"), [e, i / 2], at=100 * e + i / 9.5, by_hand=i == 0)
            out.end_episode(success, episode_id=f"run-{e}")
    said = table(tmp_path / "d", "meta/episodes/*/*.parquet").to_pydict()
    assert said["success"] == [True, None, False] and said["length"] == [7, 4, 5]
    assert said["dataset_from_index"] == [0, 7, 11] and said["dataset_to_index"] == [7, 11, 16]
    assert said["tasks"] == [["task 0"], ["task 0"], ["task 1"]] and said["episode_id"] == ["run-0", "run-1", "run-2"]
    assert said[f"videos/{TOP}/file_index"] == said["data/file_index"] == [0, 1, 2]
    rows = table(tmp_path / "d", "data/*/*.parquet").to_pydict()
    frames = [i for n in (7, 4, 5) for i in range(n)]
    assert rows["frame_index"] == frames and rows["index"] == list(range(16))
    assert rows["timestamp"] == pytest.approx([i / 10 for i in frames])
    assert rows["observed_at"] == pytest.approx([i / 9.5 for i in frames])
    assert rows["episode_index"] == [0] * 7 + [1] * 4 + [2] * 5 and rows["task_index"] == [0] * 11 + [1] * 5
    assert [i for i, d in enumerate(rows["next.done"]) if d] == [6, 10, 15] and "next.success" not in rows
    assert rows["observation.state"][8] == [1 + n + 1 for n in range(3)] and rows["by_hand"] == [i == 0 for i in frames]
    info = json.loads((tmp_path / "d/meta/info.json").read_text())
    assert (info["total_episodes"], info["total_frames"], info["total_tasks"], info["fps"]) == (3, 16, 2, 10)
    assert info["features"][TOP]["dtype"] == "video" and info["features"][TOP]["shape"] == [48, 64, 3]
    assert not (tmp_path / "d/.writing").exists()


def test_its_statistics_are_the_datas(tmp_path):
    frames = [[seen(i) for i in range(20)], [seen(i) for i in range(20, 50)]]
    with Writer(tmp_path / "d", fps=10) as out:
        for steps in frames:
            for i, step in enumerate(steps):
                out.add(step, [i, float("nan") if i == 3 else -i])
            out.end_episode()
    said = json.loads((tmp_path / "d/meta/stats.json").read_text())
    q = np.concatenate([[step["q"] for step in steps] for steps in frames])
    for stat, want in (("mean", q.mean(0)), ("std", q.std(0)), ("min", q.min(0)), ("max", q.max(0))):
        assert said["observation.q"][stat] == pytest.approx(want.tolist())
    assert said["action"]["count"] == [48] and said["action"]["max"] == [29, 0]        # its finite rows
    pictures = np.concatenate([[step["top"] for step in steps] for steps in frames]) / 255
    for stat, want in (("mean", pictures.mean((0, 1, 2))), ("std", pictures.std((0, 1, 2))),
                       ("min", pictures.min((0, 1, 2))), ("max", pictures.max((0, 1, 2)))):
        assert np.ravel(said[TOP][stat]) == pytest.approx(want.tolist(), abs=1e-6)


def test_each_columns_statistics_are_of_what_its_file_holds(tmp_path):
    """An episode's and the dataset's, the mark of an episode's last frame too, which is made as the episode ends."""
    with Writer(tmp_path / "d", fps=10) as out:
        for length in (7, 5):
            for i in range(length):
                out.add(seen(i), [i, -i], by_hand=i == 0)
            out.end_episode()
    rows = table(tmp_path / "d", "data/*/*.parquet")
    said = json.loads((tmp_path / "d/meta/stats.json").read_text())
    parts = [(said, slice(0, 12))]
    for row in table(tmp_path / "d", "meta/episodes/*/*.parquet").to_pylist():
        of = {name: {stat: row[f"stats/{name}/{stat}"] for stat in said[name]} for name in rows.column_names}
        parts.append((of, slice(row["dataset_from_index"], row["dataset_to_index"])))
    for name in rows.column_names:
        held = np.array(rows[name].to_pylist(), np.float64).reshape(12, -1)
        for of, frames in parts:
            got = [np.ravel(of[name][stat]) for stat in ("min", "max", "mean", "std", "count")]
            part = held[frames]
            for one, want in zip(got, (part.min(0), part.max(0), part.mean(0), part.std(0), [len(part)])):
                assert one == pytest.approx(np.ravel(want), abs=1e-6), name
    assert said["next.done"]["mean"] == [pytest.approx(2 / 12)]


def test_a_robots_own_video_goes_in_as_it_was_sent(tmp_path):
    """Every frame of it to the bit, its keyframes where they were; an array beside it is encoded here."""
    now = [0.0]
    sender = marked.encoder("video", clock=lambda: now[0])
    sent = []
    with Writer(tmp_path / "d", fps=15) as out:
        for i in range(34):
            now[0] = i / 15
            sent.append(sender.encode(scene(i, 49, 63)))                     # odd sides, which the encoder makes even
            out.add({"head": sent[-1], "wrist": scene(i, 24, 32)}, [i])
        out.end_episode()
    video = held(tmp_path / "d", "observation.images.head")
    assert [s for s, _, _ in video] == [slices(m["data"]) for m in sent]
    assert [k for _, k, _ in video] == [m["kf"] for m in sent] and [m["n"] for m in sent if m["kf"]] == [0, 15, 30]
    assert [t for _, _, t in video] == pytest.approx([i / 15 for i in range(34)])
    assert [i for i, (_, k, _) in enumerate(held(tmp_path / "d", "observation.images.wrist")) if k] == \
        list(range(0, 34, 2))
    with av.open(str(tmp_path / "d/videos/observation.images.head/chunk-000/file-000.mp4")) as video:
        header, own = video.streams.video[0].codec_context.extradata, slices(sent[0]["data"], (7, 8))
    assert len(own) == 2 and all(one in header for one in own)      # all that a player has that reads them once
    data, streams = Episodes(tmp_path / "d", hz=15, horizon=1), marked.Streams()
    for i, frame in enumerate(sent):
        handed = marked.decode({"head": frame}, streams)["head"]                    # what a policy was handed then
        assert np.array_equal(data[i]["observation"]["head"], handed) and handed.shape == (49, 63, 3)


def test_a_video_that_is_over_holds_no_encoder(tmp_path):
    """An encoder has threads of its own, and memory: 28 threads and 20 MB more with each episode of an arm that works
    for hours, until Python next looks for garbage."""
    camera = _Camera(tmp_path / "front.mp4", Fraction(30))
    for n in range(3):
        camera.add(np.full((64, 96, 3), 40 * n, np.uint8))
    encoder = weakref.ref(camera._encoder)
    gc.disable()
    try:
        camera.close()
        assert encoder() is None
    finally:
        gc.enable()


def test_a_camera_may_change_between_its_own_video_and_pictures(tmp_path):
    sender = marked.encoder("video", clock=lambda: 0.0)
    own = [sender.encode(scene(i)) for i in range(6)]
    fresh = marked.encoder("video", clock=lambda: 0.0)
    again = [fresh.encode(scene(i)) for i in range(9, 12)]
    with Writer(tmp_path / "d", fps=10) as out:
        for picture in (*own, *(scene(i) for i in range(6, 9)), *again):
            out.add({"top": picture}, [0.0])
        with pytest.raises(InvalidRequest, match="frame 5 of a robot's video is decoded from the one before it"):
            out.add({"top": own[5]}, [0.0])
        out.end_episode()
        with pytest.raises(InvalidRequest, match="frame 1 of a robot's video .* begin at a keyframe"):
            out.add({"top": own[1]}, [0.0])
        with pytest.raises(InvalidRequest, match="an episode of no step"):            # it began none
            out.end_episode()
    data = Episodes(tmp_path / "d", hz=10, horizon=1)
    assert len(data) == 12
    for i in range(12):
        assert np.abs(data[i]["observation"]["top"].astype(int) - scene(i)).mean() < 4, i


def test_a_step_unlike_the_others_is_refused_and_the_episode_goes_on(tmp_path):
    force = {"force": np.zeros(2, np.float32)}
    with Writer(tmp_path / "d", fps=10, like=seen(0, **force)) as out:
        out.add(seen(0), [0.0, 1.0])                                                 # a number may be missing at a step
        for observation, action, says in (
                (seen(1, extra=1.0), [0.0, 1.0], "extra is in this observation and not in those before it"),
                ({**seen(1), "q": np.zeros(4)}, [0.0, 1.0], "q is 4 numbers at this step and 3 numbers at those"),
                ({**seen(1), "top": scene(1, 24, 32)}, [0.0, 1.0], "top is a 24x32 picture at this step and a 48x64"),
                ({"q": np.zeros(3)}, [0.0, 1.0], "top is not in this observation: a LeRobot dataset holds a picture"),
                (seen(1), [0.0], "action is 1 number at this step and 2 numbers at those before it"),
                (seen(1), None, "action is not there at this step and 2 numbers")):
            with pytest.raises(InvalidRequest, match=says):
                out.add(observation, action)
        with pytest.raises(InvalidRequest, match="done is a bool at this step and not there at those before it"):
            out.add(seen(1), [0.0, 1.0], done=True)
        out.add(seen(1, **force), [0.0, 1.0])
        out.end_episode()
        with pytest.raises(InvalidRequest, match="an episode of no step"):
            out.end_episode()
        out.add(seen(2, **force), [0.0, 1.0])
        for label, said, says in (("failed", {}, "success='failed': an episode's label is True, False, or None"),
                                  (None, {"length": 3}, "length=3: length is the dataset's own"),
                                  (None, {"policy": "towels"}, "policy='towels' is said of this episode and not of")):
            with pytest.raises(InvalidRequest, match=says):
                out.end_episode(label, **said)
        assert out.end_episode() == 1                                       # which is still there to end
    rows = table(tmp_path / "d", "data/*/*.parquet").to_pydict()
    assert rows["frame_index"] == [0, 1, 0] and rows["observation.force"] == [None, [0, 0], [0, 0]]
    assert rows["observation.state"][0] is None and len(rows["observation.state"][1]) == 5
    assert len(held(tmp_path / "d")) == 2


def test_a_depth_map_goes_to_the_disk_as_it_comes(tmp_path):
    depth = [np.random.default_rng(i).integers(0, 4000, (480, 640)).astype(np.uint16) for i in range(60)]
    with Writer(tmp_path / "d", fps=10) as out:
        for i, d in enumerate(depth):
            out.add({"depth": marked.encoder("depth").encode(d) if i % 2 else d}, [float(i)])
            assert out._episode.pending <= 33 * 2 ** 20
        out.end_episode()
    path = tmp_path / "d/data/chunk-000/file-000.parquet"
    assert pq.ParquetFile(path).num_row_groups > 1
    data = Episodes(tmp_path / "d", hz=10, horizon=1)
    for i in (0, 1, 57, 59):
        got = data[i]["observation"]["depth"]
        assert np.array_equal(got, depth[i]) and got.dtype == np.uint16


CUT = """
import sys, numpy as np
from sequence_ai.engine.lerobot_writer import Writer
out = Writer(sys.argv[1], fps=10)
for e in range(3):
    for i in range(20):
        out.add({"top": np.full((48, 64, 3), 10 * i, np.uint8), "q": [e, i], "prompt": "fold"}, [i], at=9 * e + i / 10)
    if e < 2:
        out.end_episode(True)
print("ready", flush=True)
sys.stdin.read()
"""


def test_a_machine_that_loses_its_power_loses_the_episode_it_was_in(tmp_path):
    """Killed as it writes: the episodes before are a whole dataset, and the next writer goes on after them."""
    writing = subprocess.Popen([sys.executable, "-c", CUT, str(tmp_path / "d")], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, text=True, cwd=os.getcwd())
    assert writing.stdout.readline() == "ready\n"
    writing.send_signal(getattr(signal, "SIGKILL", signal.SIGTERM))
    writing.wait(30)
    writing.stdin.close()
    writing.stdout.close()
    assert (tmp_path / "d/.writing/data.parquet").exists() or (tmp_path / "d/.writing").exists()
    data = Episodes(tmp_path / "d", hz=10, horizon=2)
    assert data.episodes == 2 and len(data) == 40
    with Writer(tmp_path / "d", fps=10) as out:
        assert (out.episodes, out.frames) == (2, 40)
        out.add({"top": scene(0), "q": [9, 9], "prompt": "stack"}, [1.0])
        out.end_episode(False)
    data = Episodes(tmp_path / "d", hz=10, horizon=2)
    assert data.success.tolist() == [True, True, False] and len(data) == 41
    assert [data[i]["observation"]["prompt"] for i in (0, 40)] == ["fold", "stack"]
    info, said = (json.loads((tmp_path / f"d/meta/{n}.json").read_text()) for n in ("info", "stats"))
    assert info["total_episodes"] == 3 and said["index"]["count"] == [41] and said["index"]["max"] == [40]
    assert not (tmp_path / "d/.writing").exists()


def test_an_episode_moved_in_by_halves_is_not_in_the_dataset(tmp_path):
    """Power lost as the third episode's files were moved: its row of meta/episodes, the last to go, is not there."""
    with Writer(tmp_path / "d", fps=10) as out:
        for _ in range(3):
            for i in range(4):
                out.add(seen(i), [float(i)])
            out.end_episode()
    (tmp_path / "d/meta/episodes/chunk-000/file-002.parquet").unlink()
    with Writer(tmp_path / "d", fps=10) as out:
        assert (out.episodes, out.frames) == (2, 8)
    assert not (tmp_path / "d/data/chunk-000/file-002.parquet").exists()
    assert Episodes(tmp_path / "d", hz=10, horizon=2).episodes == 2


def test_what_is_left_of_a_dataset_is_not_written_into(tmp_path):
    """An export that was stopped as it took an old dataset's place leaves some of its files, and no info.json."""
    with Writer(tmp_path / "d", fps=10) as out:
        for e in range(3):
            out.add(seen(e), [0.0])
            out.end_episode()
    (tmp_path / "d/meta/info.json").unlink()
    with pytest.raises(InvalidRequest, match="holds part of a dataset: delete it, or name another folder"):
        Writer(tmp_path / "d", fps=10)
    for path in [*(tmp_path / "d").glob("*/*/*/file-00[12].*"), *(tmp_path / "d").glob("*/*/file-00[12].*")]:
        path.unlink()
    with Writer(tmp_path / "d", fps=10) as out:                 # what a first episode moved in by halves leaves
        out.add(seen(5), [0.0])
        out.end_episode()
    assert table(tmp_path / "d", "data/*/*.parquet").num_rows == 1


def test_what_is_said_of_a_dataset_is_there_before_its_first_episode_and_stays(tmp_path):
    """The arm whose units its numbers are in: with it said after the episode, power lost between the two would leave a
    dataset of nobody's units."""
    def capture():
        return json.loads((tmp_path / "d/meta/capture.json").read_text())

    def write(**more):
        with Writer(tmp_path / "d", fps=10, **more) as out:
            out.add({"q": [0.5]}, [0.0])
            out.about.setdefault("action", [("gripper",)])                  # known from its first step on
            kept = out._keep
            out._keep = lambda first, *then: kept(first[:1])                # and the power goes
            out.end_episode()
            assert not list((tmp_path / "d").rglob("episodes/*/*.parquet"))
            assert (capture()["arm"], capture()["action"]) == ("so101", [["gripper"]])
            out._keep = kept

    write(about={"arm": "so101"})
    for about in ({"about": {"arm": "so101", "action": [("gripper",)]}}, {}):       # gone on with, it stays
        with Writer(tmp_path / "d", fps=10, **about) as out:
            out.add({"q": [0.5]}, [0.0])
            out.end_episode()
        assert (capture()["arm"], capture()["action"]) == ("so101", [["gripper"]]) and "sent_as" in capture()
    for about, says in (({"arm": "piper"}, "a dataset of arm='so101' and these steps are of arm='piper': name another"),
                        ({"table": 3}, "a dataset of table=None and these steps are of table=3: name another folder"),
                        ({"sent_as": 3}, "sent_as is the dataset's own: say it under another name")):
        with pytest.raises(InvalidRequest, match=says):
            Writer(tmp_path / "d", fps=10, about=about)
    with pytest.raises(TypeError, match="not JSON serializable"):           # before a step is added, not after them all
        Writer(tmp_path / "other", fps=10, about={"arm": object()})
    assert not (tmp_path / "other").exists() and Episodes(tmp_path / "d", hz=10, horizon=1).episodes == 2


def test_a_folder_that_holds_another_dataset_is_named_and_left_as_it_is(tmp_path):
    def write(fps, observation, **more):
        with Writer(tmp_path / "d", fps=fps) as out:
            out.add(observation, [0.0], **more)
            out.end_episode()

    write(10, seen(0, grip=0.5))
    before = {p: p.read_bytes() for p in (tmp_path / "d").rglob("*") if p.is_file()}
    another = r" at those before it: .* \(hint: .*d holds a dataset already: name another folder\)"
    for says, fps, observation, more in (
            ("holds 10 steps a second and these are 15: name another folder", 15, seen(0, grip=0.5), {}),
            ("top is a 24x32 picture at this step and a 48x64 picture" + another, 10,
             seen(0, grip=0.5, top=scene(0, 24, 32)), {}),
            ("by_hand is a bool at this step and not there" + another, 10, seen(0, grip=0.5), {"by_hand": True}),
            ("head is in this observation and not in those before it.*name another folder", 10,
             seen(0, grip=0.5, head=scene(0)), {})):
        with pytest.raises(InvalidRequest, match=says):
            write(fps, observation, **more)
    assert {p: p.read_bytes() for p in (tmp_path / "d").rglob("*") if p.is_file()} == before
    write(10, seen(0))                                                     # a number may be missing at a step
    assert table(tmp_path / "d", "data/*/*.parquet")["observation.grip"].to_pylist() == [0.5, None]
    (tmp_path / "d/meta/capture.json").unlink()
    with pytest.raises(InvalidRequest, match="holds a dataset that was not written here: name another folder"):
        write(10, seen(0))


def test_a_dataset_that_is_gone_on_with_touches_no_file_outside_itself(tmp_path):
    """It may be anybody's, downloaded, and what a machine that lost its power left behind is taken away by its name."""
    with Writer(tmp_path / "d", fps=10) as out:
        out.add(seen(0), [0.0])
        out.end_episode()
    theirs = tmp_path / "theirs/chunk-000/file-001.mp4"
    theirs.parent.mkdir(parents=True)
    theirs.write_bytes(b"theirs")
    path = tmp_path / "d/meta/info.json"
    info = json.loads(path.read_text())
    info["features"]["../../theirs"] = info["features"]["observation.images.top"]
    path.write_text(json.dumps(info))
    with pytest.raises(InvalidRequest, match="names a file outside itself"):
        Writer(tmp_path / "d", fps=10)
    assert theirs.read_bytes() == b"theirs"
    path.write_text("{")
    with pytest.raises(InvalidRequest, match="d cannot be read, and the dataset may not be whole"):
        Writer(tmp_path / "d", fps=10)


def test_an_export_that_says_no_shapes_is_read_as_it_was_and_not_gone_on_with(tmp_path):
    with Writer(tmp_path / "d", fps=10) as out:
        out.add(seen(0, grip=0.5), [0.0])
        out.end_episode()
    assert Episodes(tmp_path / "d", hz=10, horizon=1)[0]["observation"]["grip"] == 0.5
    capture = tmp_path / "d/meta/capture.json"
    said = json.loads(capture.read_text())["sent_as"]
    capture.write_text(json.dumps({"sent_as": {column: {k: v for k, v in held.items() if k in ("key", "dtype")}
                                               for column, held in said.items()}}))
    assert Episodes(tmp_path / "d", hz=10, horizon=1)[0]["observation"]["grip"].shape == (1,)
    with pytest.raises(InvalidRequest, match="holds a dataset that was not written here: name another folder"):
        Writer(tmp_path / "d", fps=10)


def test_a_folder_is_one_writers_at_a_time(tmp_path):
    with Writer(tmp_path / "d", fps=10) as out:
        out.add(seen(0), [0.0])
        with pytest.raises(InvalidRequest, match="d is being written by another writer"):
            Writer(tmp_path / "d", fps=10)
        out.add(seen(1), [1.0])
        out.end_episode()
    with Writer(tmp_path / "d", fps=10) as out:
        assert out.episodes == 1
    with Writer(tmp_path / "none", fps=10) as out:
        out.add(seen(0), [0.0])                                            # and no episode of it ended
    assert not (tmp_path / "none").exists()


def test_a_folder_is_let_go_where_the_disk_refuses_the_last_of_an_episode_that_is_not_kept(tmp_path, monkeypatch):
    """What there is of its video is what fills the disk."""
    from sequence_ai.engine import lerobot_writer

    def full(camera):
        raise OSError(28, "No space left on device")

    for closing in full, lerobot_writer._Camera.close:
        monkeypatch.setattr(lerobot_writer._Camera, "close", closing)
        out = Writer(tmp_path / "d", fps=10)
        out.add({"top": np.zeros((16, 16, 3), np.uint8)}, [0.0])
        if closing is full:
            with pytest.raises(OSError, match="No space left"):
                out.close()
            assert not (tmp_path / "d").exists()
    assert out.end_episode() == 0
    out.close()


def test_what_a_folder_says_otherwise_of_its_axes_is_left_as_it_says(tmp_path):
    """A folder gone on with is given what it does not say of the same axes. Of others, by their names or their units,
    nothing is said: they are not the policy's."""
    turns = [{"turn": 360, "from": -180, "robot_from": 0}, None, None]
    state = {"key": "q", "feature": "observation.state", "shape": [3], "names": ["pan", "lift", "jaw"],
             "units": ["degrees", "degrees", "0 to 100"], "wraps": turns}
    for its, given in ((dict(state), True), ({**state, "units": ["radians"] * 3}, False),
                       ({**state, "names": ["lift", "pan", "jaw"]}, False), ({**state, "wraps": None}, True)):
        folder = tmp_path / f"runs-{len(list(tmp_path.iterdir()))}"
        for robot_io in ({"state": {k: v for k, v in its.items() if k != "wraps"}}, {"state": state}):
            with Writer(folder, fps=30, robot_io=robot_io) as writer:
                writer.add(seen(0), [0.0] * 3)
                writer.end_episode()
        held = json.loads((folder / "meta" / "info.json").read_text())["features"]["observation.state"]
        assert (held["names"], held["units"]) == (its["names"], its["units"])
        assert held.get("wraps") == (turns if given else None)


@pytest.mark.parametrize("names, units, begun", [
    (["pan", "jaw"], ["degrees", "percent"], {"names": None}),                    # as sequence-ai did before 0.84
    (None, ["degrees", "percent"], {"names": None}),
    (None, ["degrees", "percent"], {"names": ["axis_1", "axis_2"], "units": ["degrees", "percent"]}),  # and 0.84
    (None, None, {"names": ["axis_1", "axis_2"]}),
])
def test_a_folder_that_an_older_sequence_ai_began_is_given_all_that_the_policy_says(names, units, begun, tmp_path):
    """The platform sends whoever recorded so back to the same folder, to record once more: what it asks for is there
    then, though the policy's own recordings name no joint, which 0.84 numbered."""
    said = {"dtype": "float32", "shape": [2], "names": names, **({"units": units} if units else {}),
            "wraps": [{"turn": 360, "from": -180, "robot_from": 0}, None]}
    its = {"fps": 30, "features": {"observation.state": said, "action": {**said, "mode": "position", "grippers": []}}}
    robot_io, asks = infer_robot_io(its)
    assert not asks
    folder = tmp_path / "runs"
    with Writer(folder, fps=30) as writer:
        writer.add({"state": np.zeros(2, np.float32)}, [0.0] * 2)
        writer.end_episode()
    held = json.loads((folder / "meta" / "info.json").read_text())
    for column in its["features"]:
        held["features"][column].update(begun)
    (folder / "meta" / "info.json").write_text(json.dumps(held))
    with Writer(folder, fps=30, robot_io=robot_io) as writer:
        writer.add({"state": np.zeros(2, np.float32)}, [0.0] * 2)
        writer.end_episode()
    now = json.loads((folder / "meta" / "info.json").read_text())["features"]
    for column, feature in its["features"].items():
        assert {key: now[column].get(key) for key in feature} == {**feature, "names": names or begun["names"]}


@pytest.mark.parametrize("says", [True, False])
def test_a_folder_that_counts_a_joint_from_another_place_is_not_gone_on_with(says, tmp_path):
    """Two policies of one robot, whose recordings start its joint over in two places: -135 of the one is 225 of the
    other, and one that learned from both in one folder would go to neither. `says`: whether the folder says where its
    joint starts over. One that sequence-ai 0.84 began does not, and its numbers show it."""
    def robot_io(start):
        lane = {"shape": [2], "names": ["pan", "lift"], "units": ["degrees"] * 2,
                "wraps": [start is not None and {"turn": 360, "from": start, "robot_from": 0} or None, None]}
        return {"state": {"key": "q", "feature": "observation.state", **lane},
                "action": {"key": "actions", "feature": "action", **lane}}

    def record(start, pan):
        with Writer(folder, fps=30, robot_io=robot_io(start)) as writer:
            writer.add({"q": np.array([pan, 40.0], np.float32)}, [pan - 60, 40.0])
            writer.end_episode()

    folder = tmp_path / "runs"
    record(-180, -135.0)
    record(-180, 180.5)                 # at rest where it starts over, it trembles past it
    held = json.loads((folder / "meta" / "info.json").read_text())
    if not says:
        for column in ("observation.state", "action"):
            del held["features"][column]["wraps"]
        (folder / "meta" / "info.json").write_text(json.dumps(held))
    for other in (-90, None) if says else (-90,):
        with pytest.raises(InvalidRequest, match="counts pan from another place than this policy.*name another folder"):
            record(other, 225.0 if other else 20.0)
    record(-180, 30.0)                  # told to go past the turn, a robot is still where it is
    now = json.loads((folder / "meta" / "info.json").read_text())
    assert now["total_episodes"] == 3 and now["features"]["action"]["wraps"][0]["from"] == -180


def test_axes_that_the_recordings_never_named_are_not_named_here(tmp_path):
    """What a policy's recordings leave unnamed is numbered as they are read, and so are these: the same, and LeRobot
    puts datasets together where their columns say the same."""
    said = {"key": "q", "feature": "observation.state", "shape": [3], "names": ["axis_1", "axis_2", "axis_3"],
            "names_source": "numbered"}
    with Writer(tmp_path / "runs", fps=30, robot_io={"state": said}) as writer:
        writer.add(seen(0), [0.0] * 3)
        writer.end_episode()
    info = json.loads((tmp_path / "runs" / "meta" / "info.json").read_text())
    assert info["features"]["observation.state"]["names"] is None
    assert infer_robot_io(info)[0]["state"] == {**said, "key": "state"}
