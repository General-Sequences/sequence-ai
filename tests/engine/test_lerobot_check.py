# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""What of a LeRobot dataset cannot be trained on (engine/lerobot_check.py): each way an episode can be broken is said
of that episode and of no other, and training reads the others as if it were not there."""
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
av = pytest.importorskip("av")

from sequence_ai._core.dataset import _replaceable  # noqa: E402
from sequence_ai.engine.lerobot import Episodes  # noqa: E402
from sequence_ai.engine.lerobot_check import check, names_in  # noqa: E402
from sequence_ai.engine.lerobot_writer import Writer  # noqa: E402
from sequence_ai.errors import InvalidRequest, MissingPackage  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FPS, LENGTHS = 20, (40, 30, 50)
STARTS = [0, 40, 70, 120]
_TOP = "observation.images.top"
V3 = {"data": "data/chunk-000/file-000.parquet", "video": f"videos/{_TOP}/chunk-000/file-000.mp4",
      "episodes": "meta/episodes/chunk-000/file-000.parquet"}
V2 = {"data": "data/chunk-000/episode_{:06d}.parquet", "video": f"videos/chunk-000/{_TOP}/episode_{{:06d}}.mp4"}
LFS = b"version https://git-lfs.github.com/spec/v1\noid sha256:4d7a214614ab2935c943f9e0ff69d22eadbb8f32\nsize 12345\n"


def shade(i):
    return 20 + (i * 9) % 210


def film(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=FPS)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt, codec.gop_size = 64, 48, "yuv420p", 4
        for i in frames:
            out.mux(stream.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), shade(i), np.uint8), format="rgb24")))
        out.mux(stream.encode())


def png(i):
    from io import BytesIO

    from PIL import Image

    out = BytesIO()
    Image.fromarray(np.full((48, 64, 3), shade(i), np.uint8)).save(out, format="PNG")
    return out.getvalue()


def dataset(folder, version="v3.0", stills=False):
    """Three episodes of 40, 30 and 50 frames, all LeRobot says of them said right: frame i's state is [i, i / 2], its
    action [i, -i], and its picture one shade. v3.0 has them in one file, v2.1 each in its own."""
    folder.mkdir()
    n = np.arange(STARTS[-1])
    episode = np.repeat(np.arange(3), LENGTHS)
    frame = n - np.array(STARTS)[episode]
    table = pa.table({
        "observation.state": pa.array([[i, i / 2] for i in n], pa.list_(pa.float32(), 2)),
        "action": pa.array([[float(i), -float(i)] for i in n], pa.list_(pa.float32(), 2)),
        "timestamp": pa.array(frame / FPS, pa.float32()), "frame_index": frame, "episode_index": episode, "index": n,
        "task_index": episode % 2,
        **({_TOP: pa.array([{"bytes": png(i), "path": None} for i in n])} if stills else {})})
    kinds = {_TOP: ["image" if stills else "video", [48, 64, 3]], "observation.state": ["float32", [2]],
             "action": ["float32", [2]], "timestamp": ["float32", [1]], "frame_index": ["int64", [1]],
             "episode_index": ["int64", [1]], "index": ["int64", [1]], "task_index": ["int64", [1]]}
    said = [{"episode_index": e, "length": LENGTHS[e]} for e in range(3)]
    if version == "v3.0":
        for e, row in enumerate(said):
            row.update({"dataset_from_index": STARTS[e], "dataset_to_index": STARTS[e + 1], "data/chunk_index": 0,
                        "data/file_index": 0, f"videos/{_TOP}/chunk_index": 0, f"videos/{_TOP}/file_index": 0,
                        f"videos/{_TOP}/from_timestamp": STARTS[e] / FPS,
                        f"videos/{_TOP}/to_timestamp": STARTS[e + 1] / FPS})
        write(folder / V3["data"], table)
        write(folder / V3["episodes"], pa.Table.from_pylist(said))
        write(folder / "meta/tasks.parquet", pa.table({"task_index": [0, 1], "task": ["fold", "stack"]}))
    else:
        for e in range(3):
            write(folder / V2["data"].format(e), table.slice(STARTS[e], LENGTHS[e]))
        (folder / "meta").mkdir()
        (folder / "meta/episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in said))
        (folder / "meta/tasks.jsonl").write_text('{"task_index": 0, "task": "fold"}\n'
                                                 '{"task_index": 1, "task": "stack"}\n')
    if not stills:
        for e in range(3) if version == "v2.1" else ():
            film(folder / V2["video"].format(e), n[STARTS[e]:STARTS[e + 1]])
        if version == "v3.0":
            film(folder / V3["video"], n)
    (folder / "meta/info.json").write_text(json.dumps({
        "codebase_version": version, "fps": FPS, "chunks_size": 1000,
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4" if version == "v3.0" else
                      "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {name: {"dtype": dtype, "shape": shape, "names": None} for name, (dtype, shape) in kinds.items()}}))
    return folder


def write(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def put(column, values):
    """What puts `values`, {row: value}, in a column of a parquet file: a null for None."""
    def change(path):
        table = pq.read_table(path)
        kept = table[column].to_pylist()
        for row, value in values.items():
            kept[row] = value
        kind = table.schema.field(column).type if not any(isinstance(v, str) for v in values.values()) else None
        if None in values.values() and kind and pa.types.is_fixed_size_list(kind):
            kind = pa.list_(kind.value_type)            # pyarrow before 26 writes no null among lists of one length
        pq.write_table(table.set_column(table.column_names.index(column), column, pa.array(kept, kind)), path)
    return change


def rows(keep):
    def change(path):
        table = pq.read_table(path)
        pq.write_table(table.take(pa.array(keep(table.num_rows))), path)
    return change


def cut(path):
    path.write_bytes(path.read_bytes()[:-400])


def pointer(path):
    path.write_bytes(LFS)


def shorter(path):
    film(path, range(STARTS[1], STARTS[1] + 23))


def wider(path):
    table = pq.read_table(path)
    column = pa.array([[1.0, 2.0, 3.0]] * table.num_rows, pa.list_(pa.float32(), 3))
    pq.write_table(table.set_column(table.column_names.index("action"), "action", column), path)


def saying(**row):
    """What says something else of episode 1 in a v2.1 dataset's list of episodes."""
    def change(path):
        said = [json.loads(line) for line in path.read_text().splitlines()]
        said[1].update(row)
        path.write_text("".join(json.dumps(each) + "\n" for each in said))
    return change


SPAN = f"videos/{_TOP}/from_timestamp"
BROKEN = {          # episode 1 of three, each in one way: (the form, the file, what is done to it, what is said of it)
    "its rows end where another's are": ("v3.0", V3["episodes"], put("dataset_to_index", {1: 73}),
                                         "meta/episodes says its rows are 40 to 73, and they are 40 to 70"),
    "its data is in another file": ("v3.0", V3["episodes"], put("data/file_index", {1: 1}),
                                    "meta/episodes says it is in this file, and it is in data/chunk-000/file-000"),
    "it says another length": ("v2.1", "meta/episodes.jsonl", saying(length=33),
                               "meta/episodes says it has 33 frames, and its data has 30"),
    "it is not listed": ("v3.0", V3["episodes"], rows(lambda n: [0, 2]), "meta/episodes does not list it"),
    "its rows are not there": ("v3.0", V3["data"], rows(lambda n: [*range(40), *range(70, n)]),
                               "none of its 30 frames is in the data"),
    "its rows are apart": ("v3.0", V3["data"], rows(lambda n: [*range(50), *range(70, n), *range(50, 70)]),
                           "its rows are in 2 places of the data"),
    "its data file is not there": ("v2.1", V2["data"].format(1), lambda p: p.unlink(), "the file is not there"),
    "its data file is cut short": ("v2.1", V2["data"].format(1), cut, "it cannot be read: "),
    "its data file is a pointer": ("v2.1", V2["data"].format(1), pointer, "it is a Git LFS pointer, not the file"),
    "its video is not there": ("v2.1", V2["video"].format(1), lambda p: p.unlink(), "the file is not there"),
    "its video is short": ("v2.1", V2["video"].format(1), shorter, "the video has 23 of its 30 frames"),
    "its video is cut short": ("v2.1", V2["video"].format(1), cut, "it cannot be read: it is cut short, "),
    "its video is a pointer": ("v2.1", V2["video"].format(1), pointer, "it is a Git LFS pointer, not the file"),
    "its video begins late": ("v3.0", V3["episodes"], put(SPAN, {1: 2.25}),
                              r"meta/episodes gives it 1.25 s of the video, and its 30 frames are 1.50 s"),
    "its video is elsewhere": ("v3.0", V3["episodes"], put(SPAN, {1: 60.0}), "the video has none of its 30 frames"),
    "its video is nowhere": ("v3.0", V3["episodes"], put(SPAN, {1: None}), "does not say where its video of .*top is"),
    "a timestamp is wrong": ("v3.0", V3["data"], put("timestamp", {57: 0.95}),
                             r"frame 17 is at 0.950 s by its timestamp, and at 20 frames a second it is at 0.850 s"),
    "its first rows are cut away": ("v2.1", V2["data"].format(1), rows(lambda n: range(5, n)),
                                    r"frame 0 is at 0.250 s by its timestamp"),
    "its rows are out of order": ("v3.0", V3["data"], rows(lambda n: [*range(50), 51, 50, *range(52, n)]),
                                  "frame 11 comes after frame 9"),
    "an action is no number": ("v3.0", V3["data"], put("action", {44: [1.0, float("nan")], 46: [float("inf"), 0.0]}),
                               "action is nan at frame 4, and at 1 more"),
    "an action is not there": ("v3.0", V3["data"], put("action", {45: None}), "frame 5 has no action"),
    "a state is no number": ("v2.1", V2["data"].format(1), put("observation.state", {29: [float("-inf"), 0.0]}),
                             "observation.state is -inf at frame 29"),
    "an action is wider": ("v2.1", V2["data"].format(1), wider,
                           "action is 3 numbers a frame, and meta/info.json says 2"),
    "its task has no words": ("v3.0", V3["data"], put("task_index", {i: 7 for i in range(40, 70)}),
                              "it is of task 7, which meta/tasks.parquet does not name"),
}


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_nothing_is_wrong_of_a_dataset_that_is_as_it_says(tmp_path, version):
    found = check(dataset(tmp_path / "d", version))
    assert (found.wrong, found.suspicious) == ([], [])
    assert found.frames == {0: 40, 1: 30, 2: 50} and found.success == {0: None, 1: None, 2: None}
    assert found.tasks == {0: "fold", 1: "stack"} and found.episode_tasks == {0: [0], 1: [1], 2: [0]}
    assert Episodes(tmp_path / "d", hz=20, horizon=5).left_out == {}


@pytest.mark.parametrize("how", BROKEN)
def test_a_broken_episode_is_said_by_its_number_and_the_others_are_trained_on(tmp_path, how):
    version, name, change, says = BROKEN[how]
    folder = dataset(tmp_path / "d", version)
    whole = Episodes(folder, hz=20, horizon=5)
    change(folder / name)
    found = check(folder)
    assert found.wrong and {each["episode"] for each in found.wrong} == {1}, found.wrong
    assert re.search(says, found.wrong[0]["why"]), found.wrong[0]["why"]
    assert not found.wrong[0]["file"] or found.wrong[0]["file"].startswith(("data/", "videos/"))
    assert found.suspicious == []
    data = Episodes(folder, hz=20, horizon=5)
    assert list(data.left_out) == [1] and found.wrong[0]["why"] in data.left_out[1]
    assert (data.episodes, len(data)) == (2, 90)
    assert data._column("index").reshape(-1).tolist() == [*range(40), *range(70, 120)]      # read as it is asked for
    for i, was in ((0, 0), (39, 39), (40, 70), (63, 93), (89, 119)):                    # beside it, and the ends
        got, want = data[i], whole[was]
        assert np.array_equal(got["observation"][_TOP], want["observation"][_TOP]), i
        assert got["observation"]["observation.state"].tolist() == [was, was / 2]
        assert got["observation"]["task"] == "fold"
        assert got["actions"].tolist() == want["actions"].tolist() and got["mask"].tolist() == want["mask"].tolist()


def test_a_data_file_that_cannot_be_read_is_named_where_nothing_says_whose_it_is(tmp_path):
    folder = dataset(tmp_path / "d")
    listed = pq.read_table(folder / V3["episodes"])
    pq.write_table(listed.select(["episode_index", "length", *(c for c in listed.column_names if "videos" in c)]),
                   folder / V3["episodes"])
    table = pq.read_table(folder / V3["data"])
    write(folder / "data/chunk-000/file-001.parquet", table.slice(STARTS[2]))
    pq.write_table(table.slice(0, STARTS[2]), folder / V3["data"])
    assert check(folder).wrong == []
    cut(folder / "data/chunk-000/file-001.parquet")
    (wrong,) = check(folder).wrong
    assert (wrong["episode"], wrong["file"]) == (2, "data/chunk-000/file-001.parquet")
    assert wrong["why"].startswith("it cannot be read: ")


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_a_dataset_with_no_action_names_the_columns_it_has(tmp_path, version):
    folder = dataset(tmp_path / "d", version)
    info = json.loads((folder / "meta/info.json").read_text())

    def says(**features):
        (folder / "meta/info.json").write_text(json.dumps({**info, "features": features}))
        with pytest.raises(InvalidRequest) as said:
            Episodes(folder, hz=20, horizon=5)
        (why,) = (each for each in check(folder).wrong if each["file"] == "meta/info.json")
        assert why["episode"] is None and str(said.value) == why["why"].replace("it", str(folder), 1)
        return why["why"]

    kept = {k: f for k, f in info["features"].items() if k != "action"}
    none = "it has no column named action or actions to train on, only "
    assert says(**kept) == f"{none}{_TOP} and observation.state"
    assert says(**kept, commands=info["features"]["action"]) == f"{none}{_TOP}, observation.state and commands"
    many = {f"observation.touch.{n}": {"dtype": "float32", "shape": [1]} for n in range(13)}
    assert says(**many) == none + ", ".join(f"observation.touch.{n}" for n in range(10)) + " and 3 more"
    words = dict(info["features"], action={"dtype": "string", "shape": [1]})
    (folder / "meta/info.json").write_text(json.dumps({**info, "features": words}))
    assert {"episode": None, "file": "meta/info.json", "why": "its column action holds no numbers"} in \
        check(folder).wrong
    counts = {k: f for k, f in kept.items() if not k.startswith("observation.")}
    assert says(**counts) == f"{none}timestamp, frame_index, episode_index, index and task_index"


def test_of_many_episodes_that_all_are_broken_the_first_are_named(tmp_path):
    folder = dataset(tmp_path / "d", "v2.1")
    lines = [json.loads(line) for line in (folder / "meta/episodes.jsonl").read_text().splitlines()]
    numbers = [n for n in range(40) if n % 3]               # in twos, with one gone between
    (folder / "meta/episodes.jsonl").write_text("".join(json.dumps({**lines[0], "episode_index": n}) + "\n"
                                                        for n in numbers))
    first = folder / V2["data"].format(0)
    table = pq.read_table(first)
    broken = pa.array([[float("nan"), 0.0]] * table.num_rows, table.schema.field("action").type)
    table = table.set_column(table.column_names.index("action"), "action", broken)
    for path in (folder / "data").rglob("*.parquet"):
        path.unlink()
    for n in numbers:
        pq.write_table(table.set_column(table.column_names.index("episode_index"), "episode_index",
                                        pa.array([n] * table.num_rows)), folder / V2["data"].format(n))
    with pytest.raises(InvalidRequest) as said:
        Episodes(folder, hz=20, horizon=5)
    assert str(said.value) == (
        f"{folder}: none of its 26 episodes (1-2, 4-5, 7-8, 10-11, 13-14, 16-17, 19-20, 22-23, 25-26, 28-29 and 6 "
        "more) can be trained on: episode 1: action is nan at frame 0, and at 39 more "
        "(data/chunk-000/episode_000001.parquet)")


def test_the_one_episode_of_a_dataset_that_is_broken(tmp_path):
    folder = dataset(tmp_path / "d", "v2.1")
    for n in (1, 2):
        (folder / V2["data"].format(n)).unlink()
        (folder / V2["video"].format(n)).unlink()
    path = folder / "meta/episodes.jsonl"
    path.write_text(path.read_text().splitlines()[0])
    put("action", {3: None})(folder / V2["data"].format(0))
    with pytest.raises(InvalidRequest) as said:
        Episodes(folder, hz=20, horizon=5)
    assert str(said.value) == (f"{folder}: its one episode cannot be trained on: episode 0: frame 3 has no action "
                               "(data/chunk-000/episode_000000.parquet)")


def test_a_picture_kept_beside_the_numbers_is_its_own_frames(tmp_path):
    folder = dataset(tmp_path / "d", stills=True)
    put("action", {45: None})(folder / V3["data"])
    data = Episodes(folder, hz=20, horizon=5)
    assert list(data.left_out) == [1]
    for i, was in ((0, 0), (39, 39), (40, 70), (89, 119)):
        assert data[i]["observation"][_TOP].mean() == shade(was)
    put(_TOP, {5: None})(folder / V3["data"])
    assert Episodes(folder, hz=20, horizon=5).left_out[0].startswith(f"frame 5 has no {_TOP}")


def test_what_is_wrong_of_every_episode_is_said_of_the_dataset(tmp_path):
    def whole(name, version, *changes):
        folder = dataset(tmp_path / name, version)
        for file, change in changes:
            change(folder / file)
        found = check(folder)
        with pytest.raises(InvalidRequest) as refused:
            Episodes(folder, hz=20, horizon=5)
        return [each["episode"] for each in found.wrong], str(refused.value)

    words = pa.table({"task_index": [0, 1], "tasks": ["fold", "stack"]})
    nobody, said = whole("words", "v3.0", ("meta/tasks.parquet", lambda p: pq.write_table(words, p)))
    assert nobody == [None] and "it has no column task, the words of each task: it has task_index, tasks" in said
    assert said.endswith("(meta/tasks.parquet)")
    nobody, said = whole("table", "v2.1", ("meta/tasks.jsonl", lambda p: p.unlink()))
    assert nobody == [None] and "the file is not there (meta/tasks.jsonl)" in said
    nobody, said = whole("wide", "v2.1", *((V2["data"].format(e), wider) for e in range(3)))
    assert nobody == [None] and said == (
        f"{tmp_path / 'wide'}: none of its 3 episodes (0-2) can be trained on: episode 0: action is 3 numbers a frame, "
        "and meta/info.json says 2 (data/chunk-000/episode_000000.parquet)")
    nobody, said = whole("gone", "v3.0", (V3["data"], lambda p: pq.write_table(pq.read_table(p).drop(["action"]), p)))
    assert nobody == [None] and "it has no column action (data/chunk-000/file-000.parquet)" in said
    nobody, said = whole("videos", "v2.1", *((V2["video"].format(e), lambda p: p.unlink()) for e in range(3)))
    assert nobody == [None] and "the file is not there (videos/chunk-000/" in said
    # no two in the same words
    nobody, said = whole("each", "v3.0", (V3["data"], put("action", {3: None, 45: None, 77: None})))
    assert nobody == [0, 1, 2] and said == (
        f"{tmp_path / 'each'}: none of its 3 episodes (0-2) can be trained on: episode 0: frame 3 has no action "
        "(data/chunk-000/file-000.parquet)")
    unlisted = dataset(tmp_path / "list")
    shutil.rmtree(unlisted / "meta/episodes")
    for read in (check, lambda folder: Episodes(folder, hz=20, horizon=5)):
        with pytest.raises(InvalidRequest, match="list has no meta/episodes, which says where each episode is"):
            read(unlisted)


def test_many_episodes_each_wrong_in_its_own_way_are_gone_through_once(tmp_path):
    folder, many = dataset(tmp_path / "d", stills=True), 20_000
    info = json.loads((folder / "meta/info.json").read_text())
    del info["features"][_TOP]
    (folder / "meta/info.json").write_text(json.dumps(info))
    n, none = np.arange(many), np.zeros(many, int)
    numbers = pa.array(np.arange(2 * many, dtype=np.float32).reshape(-1, 2).tolist(), pa.list_(pa.float32(), 2))
    write(folder / V3["data"], pa.table({
        "observation.state": numbers, "action": numbers, "timestamp": pa.array(none, pa.float32()),
        "frame_index": none, "episode_index": n, "index": n, "task_index": none}))
    write(folder / V3["episodes"], pa.table({
        "episode_index": n, "length": n + 2, "dataset_from_index": n, "dataset_to_index": n + 1,
        "data/chunk_index": none, "data/file_index": none}))
    began = time.process_time()
    found = check(folder)
    took = time.process_time() - began
    assert found.wrong == [{"episode": e, "file": V3["data"], "why": why} for e, why in enumerate(
        f"meta/episodes says it has {e + 2} frames, and its data has 1" for e in range(many))]
    assert took < 5, took                               # once for each of the reasons, it is four times as long


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_a_label_is_yes_no_or_none(tmp_path, version):
    def labelled(name, labels, column="success"):
        folder = dataset(tmp_path / name, version)
        path = folder / (V3["episodes"] if version == "v3.0" else "meta/episodes.jsonl")
        if version == "v3.0":
            table = pq.read_table(path)
            pq.write_table(table.append_column(column, pa.array(labels)), path)
        else:
            said = [json.loads(line) for line in path.read_text().splitlines()]
            path.write_text("".join(json.dumps({**row, column: label}) + "\n" for row, label in zip(said, labels)))
        return folder

    for name, labels, want in (("bools", [True, False, True], [True, False, True]),
                               ("numbers", [1, 0, 1], [True, False, True]),
                               ("floats", [1.0, 0.0, 0.0], [True, False, False]),
                               ("nothing", [float("nan")] * 3, [None] * 3), ("empty", ["", "", ""], [None] * 3)):
        found = check(labelled(name, labels))
        assert list(found.success.values()) == want and not found.wrong, name
    # Evo-RL's own column, which says it in a word
    assert list(check(labelled("evo", ["success", "failure", "success"], "episode_success")).success.values()) == \
        [True, False, True]
    for name, labels, value in (("other", ["success", "half", None], "'half'"),
                                ("lists", [["success"]] * 3, "['success']")):
        found = check(labelled(name, labels, "episode_success"))
        assert f"success is {value} in meta/episodes" in found.wrong[0]["why"]
    for name, labels, value in (("words", ["success", "failure", "success"], "'success'"),
                                ("text", ["True", "False", ""], "'True'"), ("two", [1, 2, 0], "2"),
                                ("half", [0.5, 1.0, 0.0], "0.5")):
        folder = labelled(name, labels)
        assert [each["episode"] for each in check(folder).wrong][0] is None
        with pytest.raises(InvalidRequest, match=f"success is {value} in meta/episodes: a label is True, False, 1, 0"):
            Episodes(folder, hz=20, horizon=5)


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_a_label_of_the_frames_is_yes_no_or_none(tmp_path, version):
    def won(name, column, values):
        folder = dataset(tmp_path / name, version)
        info = json.loads((folder / "meta/info.json").read_text())
        info["features"][column] = {"dtype": "bool", "shape": [1], "names": None}
        (folder / "meta/info.json").write_text(json.dumps(info))
        for e, path in enumerate(sorted((folder / "data").rglob("*.parquet"))):
            table = pq.read_table(path)
            mine = values if version == "v3.0" else values[STARTS[e]:STARTS[e + 1]]
            pq.write_table(table.append_column(column, pa.array(mine, pa.array(values).type)), path)
        return folder

    last = [i == 39 for i in range(120)]
    assert check(won("one", "next.success", last)).success == {0: True, 1: False, 2: False}
    assert check(won("nobody", "is_success", [False] * 120)).success == {0: None, 1: None, 2: None}
    assert check(won("null", "next.success", [*last[:70], *[None] * 50])).success == {0: True, 1: False, 2: None}
    folder = won("minus", "is_success", [1.0] * 40 + [-1.0] * 80)
    with pytest.raises(InvalidRequest, match=r"is_success is -1.0 at a frame: a label is True, False, 1, 0 or nothing"):
        Episodes(folder, hz=20, horizon=5)


def test_what_is_worth_a_look_is_listed_and_trained_on(tmp_path):
    folder = dataset(tmp_path / "d", "v2.1")
    for e, name in ((3, "again"), (4, "still"), (5, "short"), (6, "another picture")):
        source = 1 if e in (3, 6) else 0
        table = pq.read_table(folder / V2["data"].format(source))
        if name == "still":
            table = table.set_column(0, "observation.state", pa.array([[5.0, 2.5]] * 40, pa.list_(pa.float32(), 2)))
            table = table.set_column(1, "action", pa.array([[5.0, -5.0 - 0.01 * (i % 2)] for i in range(40)],
                                                           pa.list_(pa.float32(), 2)))
        table = table.slice(0, 12 if name == "short" else None)
        table = table.set_column(table.column_names.index("episode_index"), "episode_index",
                                 pa.array([e] * table.num_rows))
        write(folder / V2["data"].format(e), table)
        with (folder / "meta/episodes.jsonl").open("a") as said:
            said.write(json.dumps({"episode_index": e, "length": table.num_rows}) + "\n")
        if name == "again":
            shutil.copy(folder / V2["video"].format(1), folder / V2["video"].format(e))
        else:
            film(folder / V2["video"].format(e), range(100, 100 + table.num_rows))
    found = check(folder)
    assert found.wrong == [] and [(each["episode"], each["why"]) for each in found.suspicious] == [
        (3, "it is episode 1 again, byte for byte"),
        (4, "nothing moves in it: its action and its state stay where they are"), (5, "it is 0.6 s long")]
    data = Episodes(folder, hz=20, horizon=5)
    assert data.episodes == 7 and data.left_out == {}


def asking(folder, version, *words):
    """The dataset's tasks, `words` of each in turn: episodes 0 and 2 are of the first, episode 1 of the other."""
    if version == "v3.0":
        write(folder / "meta/tasks.parquet", pa.table({"task_index": [0, 1], "task": list(words)}))
    else:
        (folder / "meta/tasks.jsonl").write_text("".join(json.dumps({"task_index": i, "task": each}) + "\n"
                                                         for i, each in enumerate(words)))


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
@pytest.mark.parametrize("words", ["", "  ", "unspecified"])
def test_an_episode_that_does_not_say_what_its_robot_was_asked_to_do_is_worth_a_look(tmp_path, version, words):
    """Many public ones hold such; "unspecified" is what our own recorder writes of a robot that sent nothing."""
    folder = dataset(tmp_path / "d", version)
    asking(folder, version, "fold", words)
    found = check(folder)
    assert found.wrong == [] and [(each["episode"], each["why"]) for each in found.suspicious] == [
        (None, "1 of 3 episodes do not say what the robot was asked to do: 1")]
    data = Episodes(folder, hz=FPS, horizon=5)
    assert data.episodes == 3 and [data[i]["observation"]["task"] for i in (0, STARTS[1])] == ["fold", ""]
    # where none says it, no policy that is asked something learns from it: nothing to look into one episode for
    asking(folder, version, words, words)
    assert check(folder).suspicious == []


def test_a_task_that_is_null_says_nothing_and_holds_no_episode_back(tmp_path):
    folder = dataset(tmp_path / "d", "v2.1")
    asking(folder, "v2.1", "fold", None)
    assert check(folder).unasked() == [1]
    assert Episodes(folder, hz=FPS, horizon=5)[STARTS[1]]["observation"]["task"] == ""


def held(folder, column, at, value, episodes, names=None):
    """`value` in the place `at` of a column, at every frame of `episodes`; what the column's numbers are called."""
    path = folder / V3["data"]
    table = pq.read_table(path)
    rows, of = table[column].to_pylist(), table["episode_index"].to_pylist()
    rows = [[value if i == at and e in episodes else n for i, n in enumerate(row)] for row, e in zip(rows, of)]
    pq.write_table(table.set_column(table.column_names.index(column), column,
                                    pa.array(rows, pa.list_(pa.float32(), 2))), path)
    if names:
        info = json.loads((folder / "meta/info.json").read_text())
        info["features"][column]["names"] = names
        (folder / "meta/info.json").write_text(json.dumps(info))


@pytest.mark.parametrize("state, action, still, says", [
    ({"motors": ["pan.pos", "lift.pos"]}, ["lift.pos", "pan.pos"], [1], [
        (1, "observation.state[1] (lift.pos) stays at 0 all along, while action[0] goes from 40 to 69")]),
    (["pan.pos", "lift.pos"], ["lift.pos", "pan.pos"], [0, 1, 2], [
        (None, "observation.state[1] (lift.pos) stays at 0 in every episode, while action[0] goes from 0 to 119")]),
    (["pan.pos", "lift.pos"], ["x", "y"], [1], []),
    (["pos", "pos"], ["pos", "pos"], [1], []),
    (None, None, [1], []),                                       # which number moves which joint is not known then
    (["motor_0", "motor_1"], ["motor_0", "motor_1"], [1], []),   # what LeRobot calls numbers it knows no names of
    ([["pan.pos", "lift.pos"]], [["lift.pos", "pan.pos"]], [1], [       # as ALOHA datasets on the Hub have them
        (1, "observation.state[1] (lift.pos) stays at 0 all along, while action[0] goes from 40 to 69")]),
    ({"lift.pos": 1, "pan.pos": 0}, {"lift.pos": 0, "pan.pos": 1}, [1], [      # and HIL-SERL's, each with its place
        (1, "observation.state[1] (lift.pos) stays at 0 all along, while action[0] goes from 40 to 69")]),
], ids=["one episode", "every episode", "of another name", "one name twice", "of no name", "of their places' names",
        "a list in a list", "with their places"])
def test_a_joint_that_is_read_as_still_while_it_is_told_to_move_is_worth_a_look(tmp_path, state, action, still, says):
    """An encoder that stopped, or a cable that came off: its robot moves, and the policy learns that it does not."""
    folder = dataset(tmp_path / "d")
    held(folder, "observation.state", 1, 0.0, still, state)
    held(folder, "action", 0, 0.0, [], action)
    found = check(folder)
    assert found.wrong == [] and [(each["episode"], each["why"]) for each in found.suspicious] == says
    assert Episodes(folder, hz=FPS, horizon=5).episodes == 3


def test_a_joint_that_is_told_to_stay_where_it_is_read_is_no_worth_a_look(tmp_path):
    folder = dataset(tmp_path / "d")
    held(folder, "observation.state", 1, 0.0, [1], ["pan.pos", "lift.pos"])
    held(folder, "action", 1, -3.0, [1], ["pan.pos", "lift.pos"])
    assert check(folder).suspicious == []


@pytest.mark.parametrize("grip, says", [(0.0879, []), (1.0, [
    (None, "observation.state[2] (arm.right_grip) stays at 0 in every episode, while action[3] goes from 0 to 1")])],
                         ids=["lies there", "is told to grip"])
def test_a_joint_nobody_moves_is_no_worth_a_look_where_what_it_is_told_shakes(tmp_path, grip, says):
    """The other arm of a robot that uses one: its leader lies on the table, a tick up and down. A grip from 0 to 1 is
    told to move, however little that is beside joints in degrees."""
    names, folder = ["left_lift", "left_bend", "right_lift", "right_grip"], tmp_path / "d"
    with Writer(folder, fps=FPS, about={"action": [["arm", name] for name in names]}) as out:
        for episode in range(3):
            for i in range(FPS + 1):
                sent = [6.0 * (episode + i), 90 - 6.0 * i, 30 + 0.0879 * (i % 7 == 0), grip * (i % 5 == 0)]
                out.add({"arm": dict(zip(names, [*sent[:2], 30.0, 0.0]))}, sent)
            out.end_episode()
    assert [(each["episode"], each["why"]) for each in check(folder).suspicious] == says


def test_a_joint_is_told_by_its_name_in_what_a_robot_recorded(tmp_path):
    """connect(record=) writes a state in the order of its names, and an action in the robot's own, which
    meta/capture.json alone says: by their places, a hand at rest would be a wrist that is not read."""
    folder = tmp_path / "d"
    with Writer(folder, fps=FPS, about={"action": [["arm", "wrist"], ["arm", "hand"]]}) as out:
        for episode in range(3):                    # its hand is at rest in the second, its wrist not read in the third
            for i in range(FPS + 1):
                wrist, hand = float(i), 100.0 if episode == 1 else 100.0 - i
                out.add({"arm": {"wrist": 0.0 if episode == 2 else wrist, "hand": hand}}, [wrist, hand])
            out.end_episode()
    assert json.loads((folder / "meta/info.json").read_text())["features"]["observation.state"]["names"] == [
        "arm.hand", "arm.wrist"]
    assert [(each["episode"], each["why"]) for each in check(folder).suspicious] == [
        (2, "observation.state[1] (arm.wrist) stays at 0 all along, while action[0] goes from 0 to 20")]
    (folder / "meta/capture.json").write_bytes(bytes(99))                   # laid out, and not read yet
    found = check(folder)
    assert found.wrong == [] and found.suspicious == []


# --- an action written a row late -------------------------------------------------------------------------------------
JOINTS = [f"joint_{i}.pos" for i in range(6)]


def paths(episodes=6, steps=200):
    """Where a person's hand leads six joints, episode by episode: from rest, and never twice the same."""
    turns = np.random.default_rng(3)
    for _ in range(episodes):
        pace = np.cumsum(turns.normal(0, 0.4, (steps, len(JOINTS))), axis=0)
        yield np.cumsum(pace - pace.mean(axis=0) * np.linspace(0, 1, steps)[:, None], axis=0) * 0.1


def followed(sent, share, noise=0.0):
    """Where a robot is at each step that is sent these targets, each from that step on: it goes `share` of the way
    there by the next."""
    turns, at, seen = np.random.default_rng(5), sent[0].copy(), []
    for target in sent:
        seen.append(at + turns.normal(0, noise, at.shape))
        at = at + share * (target - at)
    return np.array(seen)


def wrote(folder, pairs, names=JOINTS, sent_names=None):
    """A dataset of (the state, the action) of each episode, as another recorder writes one."""
    with Writer(folder, fps=FPS, about={"action": [[name] for name in sent_names or names]}) as out:
        for seen, sent in pairs:
            for state, action in zip(seen, sent):
                out.add(dict(zip(names, map(float, state))), [float(x) for x in action], task="fold")
            out.end_episode()
    return folder


def late(pairs):
    """The same, each action written with the row after its own."""
    return [(seen[1:], sent[:-1]) for seen, sent in pairs]


@pytest.mark.parametrize("share", [0.45, 0.9], ids=["half the way by each step", "nearly all of it"])
def test_an_action_written_a_row_late_is_worth_a_look(tmp_path, share):
    """Its training runs to the end and its loss goes down, and the robot falls short of what it reaches for."""
    pairs = [(followed(sent, share, 0.002), sent) for sent in paths()]
    assert check(wrote(tmp_path / "right", pairs)).suspicious == []
    found = check(wrote(tmp_path / "late", late(pairs)))
    (only,) = found.suspicious
    assert found.wrong == [] and only["episode"] is None and only["why"] == found.late
    assert re.fullmatch(r"action is a row late: what the robot does after a frame is what the next frame's action says "
                        r"\(\d+% off\), not its own \(\d+% off\)\. A policy learns every move a frame late from it, "
                        r"and its robot falls short\. Move each action up one row: "
                        r"the one at frame 1 belongs to frame 0",
                        found.late), found.late
    assert Episodes(tmp_path / "late", hz=FPS, horizon=5).late == found.late


def test_an_action_is_put_in_its_own_row_by_what_the_docs_say(tmp_path, monkeypatch):
    page = (ROOT / "docs/how-do-i-train-a-policy-on-my-own-data.md").read_text()
    puts = next(code for code in re.findall(r"^```python\n(.*?)^```", page, re.S | re.M) if "action[same + 1]" in code)
    monkeypatch.chdir(tmp_path)
    pairs = [(followed(sent, 0.45), sent) for sent in paths()]
    for name, was in (("late", late(pairs)), ("again", [(sent, sent) for _, sent in pairs])):
        folder = wrote(tmp_path / "demos", was)
        assert check(folder).late, name
        exec(compile(puts, "the docs", "exec"), {})
        found = check(folder)
        assert found.wrong == [] and found.suspicious == [], name
        shutil.rmtree(folder)


def test_an_action_that_is_the_state_again_is_worth_a_look(tmp_path):
    pairs = [(sent, sent) for sent in paths()]
    found = check(wrote(tmp_path / "all", pairs))
    says = ("it says where the robot is, not where it goes. A policy learns every move a frame late from it, and its "
            "robot falls short or stands still. Move each action up one row: the one at frame 1 belongs to frame 0")
    assert [each["why"] for each in found.suspicious] == [f"action is observation.state again in every episode: {says}"]
    # of some episodes alone, which
    some = [pair if n in (1, 4) else (followed(pair[1], 0.45), pair[1]) for n, pair in enumerate(pairs)]
    found = check(wrote(tmp_path / "some", some))
    assert found.late == f"action is observation.state again in 2 of 6 episodes (1, 4): {says}"
    # and where it is the state of the frame after, it is where the robot goes
    assert check(wrote(tmp_path / "next", [(sent[:-1], sent[1:]) for sent in paths()])).suspicious == []


def quiet(sent):
    return np.repeat(sent[:1], len(sent), axis=0)


@pytest.mark.parametrize("made, names, sent_names", [
    (lambda sent: (followed(sent, 0.45)[:-1], sent[1:]), JOINTS, None),
    (lambda sent: (followed(sent, 0.05, 0.02)[1:], sent[:-1]), JOINTS, None),
    (lambda sent: (followed(sent, 0.2) - 3.0, sent), JOINTS, None),
    (lambda sent: (quiet(sent), quiet(sent)), JOINTS, None),
    (lambda sent: (quiet(sent), sent), ["a", "b", "c", "d", "e", "f"], ["g", "h", "i", "j", "k", "l"]),
    (lambda sent: (followed(sent, 0.45)[1:], np.diff(sent, axis=0)), JOINTS, None),
    (lambda sent: (followed(sent, 0.45)[1:], sent[:-1]), JOINTS, [f"motor_{i}" for i in range(6)]),
    (lambda sent: (followed(sent, 0.45)[1:], sent[:-1]), [f"gripper_joint_{i}" for i in range(6)], None),
    (lambda sent: (followed(sent, 0.45)[1:], sent[:-1]), ["x", "y", "z", "roll", "pitch", "yaw"], None),
    (lambda sent: (np.hstack([followed(sent, 0.45)[:, :3], sent[:, 3:]]), sent),
     [*JOINTS[:3], "left_eef_pos_x_m", "left_eef_pos_y_m", "left_eef_rot_euler_z_rad"], None),
], ids=["a row early", "a row late, of an arm that hardly follows", "that never gets there", "that stands still",
        "of other joints", "steps, not places", "of no name", "of grippers", "of a hand's pose",
        "with a hand's pose as it was read"])
def test_nothing_is_said_of_an_action_that_is_not_surely_a_row_late(tmp_path, made, names, sent_names):
    """Said of a dataset that is right, it would have its owner put it wrong."""
    assert check(wrote(tmp_path / "d", [made(sent) for sent in paths()], names, sent_names)).late == ""


def test_an_action_put_together_from_where_the_robot_is_belongs_to_its_own_row(tmp_path):
    """As a policy's that answers steps from the state it reads: the arm's own shaking is in the action after it."""
    turns, pairs = np.random.default_rng(9), []
    for path in paths():
        at, seen, sent = path[0].copy(), [], []
        for step in np.diff(path, axis=0):
            seen.append(at)
            sent.append(at + step * 2)
            at = at + (sent[-1] - at) * 0.5 + turns.normal(0, 0.05, at.shape)
        pairs.append((np.array(seen), np.array(sent)))
    assert check(wrote(tmp_path / "d", pairs)).late == ""


def test_a_robot_that_stands_and_is_told_to_be_where_it_is_has_no_action_that_is_its_state_again(tmp_path):
    """As one that a person steps by a key: it goes a little on from where it is, now and then."""
    pairs = []
    for turn in range(4):
        steps = np.zeros((400, len(JOINTS)))
        steps[50 + turn::97] = 0.5
        seen = np.cumsum(np.vstack([np.zeros(len(JOINTS)), steps[:-1]]), axis=0)
        pairs.append((seen, seen + steps))
    assert check(wrote(tmp_path / "d", pairs)).late == ""
    # and one that leaps once, its action where it is at the next frame
    leaps = [np.repeat([[0.0] * 6, [1.0 + n] * 6], [250 + n, 150], axis=0) for n in range(4)]
    assert check(wrote(tmp_path / "leaps", [(at[:-1], at[1:]) for at in leaps])).late == ""


@pytest.mark.parametrize("driven", [[2], [0, 2], []], ids=["one joint", "two joints", "the gripper alone"])
def test_the_joints_that_nobody_steps_are_told_to_be_where_they_are_and_that_is_no_copy(tmp_path, driven):
    """Only joints moved by a stick or a policy are told to go further from where they are.
    In an episode in which none is, each shakes a little, as it does in all of them."""
    turns, pairs = np.random.default_rng(4), []
    for episode in range(8):
        of = driven if episode < 6 else []
        at, seen, sent = np.zeros(len(JOINTS)), [], []
        for step in range(300):
            seen.append(at + turns.normal(0, 1e-3, at.shape))
            goal = seen[-1].copy()
            goal[of] += 0.02 * np.sin((step + 40 * episode) / 30)
            sent.append(goal)
            at = at.copy()
            at[of] += 0.4 * (goal[of] - at[of])
        pairs.append((np.array(seen), np.array(sent)))
    if not driven:                                  # beside one in which all of them are led somewhere
        pairs += [(followed(path, 0.45), path) for path in paths(episodes=2)]
    found = check(wrote(tmp_path / "d", pairs))
    assert found.late == "" and found.late_episodes == ()


def test_an_episode_in_which_one_joint_is_led_is_no_copy_of_its_state_however_many_others_are(tmp_path):
    """Those are told to be where they are read to be, as of an arm that is stepped a joint at a time, and sags."""
    path, *others = paths(episodes=4, steps=300)
    seen = path.copy()
    seen[:, 2] = followed(path, 0.45)[:, 2]
    found = check(wrote(tmp_path / "d", [(seen, path), *((followed(sent, 0.45), sent) for sent in others)]))
    assert found.late == "" and found.late_episodes == ()


def test_frames_missing_from_a_recording_are_not_taken_for_a_late_action(tmp_path):
    """Over a gap the state and the action leap in one row, as if the robot had been there before it was told."""
    pairs = []
    for sent in paths(steps=600):
        seen = followed(sent, 0.2)
        kept = np.ones(len(sent), bool)
        for begin in range(60, 560, 100):
            kept[begin:begin + 40] = False
        pairs.append((seen[kept], sent[kept]))
    assert check(wrote(tmp_path / "d", pairs)).late == ""


def test_nothing_is_said_of_so_few_frames(tmp_path):
    pairs = late([(followed(sent, 0.45), sent) for sent in paths(episodes=2)])
    assert check(wrote(tmp_path / "late", pairs)).late == ""
    assert check(wrote(tmp_path / "again", [(sent, sent) for sent in paths(episodes=1, steps=60)])).late == ""


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_where_the_video_of_each_episode_is(tmp_path, version):
    """The file, from which second of it, and to which where that is said: of an episode that is broken too, which is
    what its owner looks at to see why."""
    folder = dataset(tmp_path / "d", version)
    file = V3["data"] if version == "v3.0" else V2["data"].format(1)
    row = 45 if version == "v3.0" else 5
    put("action", {row: None})(folder / file)
    found = check(folder)
    assert [each["episode"] for each in found.wrong] == [1]
    assert found.videos == {n: {_TOP: (V3["video"], STARTS[n] / FPS, STARTS[n + 1] / FPS) if version == "v3.0" else
                                (V2["video"].format(n), 0.0, None)} for n in range(3)}
    if version == "v3.0":                               # and none where the dataset does not say
        put(SPAN, {1: None})(folder / V3["episodes"])
        assert sorted(check(folder).videos) == [0, 2]


def test_a_dataset_whose_videos_are_not_here_is_read_but_for_them(tmp_path):
    folder = dataset(tmp_path / "d", "v2.1")
    for name in ("data", "video"):                      # episode 3 is episode 1 again, in every number it has
        at = folder / V2[name].format(3)
        shutil.copy(folder / V2[name].format(1), at)
    table = pq.read_table(folder / V2["data"].format(3))
    write(folder / V2["data"].format(3), table.set_column(table.column_names.index("episode_index"), "episode_index",
                                                          pa.array([3] * table.num_rows)))
    with (folder / "meta/episodes.jsonl").open("a") as said:
        said.write(json.dumps({"episode_index": 3, "length": LENGTHS[1]}) + "\n")
    put("action", {5: None})(folder / V2["data"].format(0))
    whole = check(folder)
    assert [each["why"] for each in whole.suspicious] == ["it is episode 1 again, byte for byte"]
    shutil.rmtree(folder / "videos")
    found = check(folder, videos=False)
    assert found.wrong == whole.wrong
    assert found.wrong == [{"episode": 0, "file": V2["data"].format(0), "why": "frame 5 has no action"}]
    assert (found.videos, found.frames, found.episode_tasks) == (whole.videos, whole.frames, whole.episode_tasks)
    assert found.suspicious == []                       # nothing is known of the videos: nor that two are alike


def test_a_dataset_whose_pictures_are_not_here_is_read_but_for_them(tmp_path):
    """Its data files are here but for the bytes of its pictures: nothing asks for them, and two episodes of the same
    numbers are not said to be one again."""
    folder = dataset(tmp_path / "d", stills=True)
    table = pq.read_table(folder / V3["data"])
    again = table.slice(STARTS[1], LENGTHS[1])                                  # episode 3 is episode 1 again
    again = again.set_column(again.column_names.index("episode_index"), "episode_index", pa.array([3] * LENGTHS[1]))
    write(folder / V3["data"], pa.concat_tables([table, again]))
    listed = pq.read_table(folder / V3["episodes"]).to_pylist()
    listed.append({**listed[1], "episode_index": 3, "dataset_from_index": STARTS[3],
                   "dataset_to_index": STARTS[3] + LENGTHS[1]})
    write(folder / V3["episodes"], pa.Table.from_pylist(listed))
    put("action", {5: None})(folder / V3["data"])
    whole = check(folder)
    assert whole.wrong == [{"episode": 0, "file": V3["data"], "why": "frame 5 has no action"}]
    assert [each["why"] for each in whole.suspicious] == ["it is episode 1 again, byte for byte"]
    meta = pq.ParquetFile(folder / V3["data"]).metadata
    with open(folder / V3["data"], "r+b") as file:
        for part in (meta.row_group(0).column(i) for i in range(meta.num_columns)):
            if part.path_in_schema.startswith(_TOP):
                file.seek(part.dictionary_page_offset or part.data_page_offset)
                file.write(bytes(part.total_compressed_size))
    found = check(folder, pictures=False)
    assert found.suspicious == [] and (found.wrong, found.frames, found.tasks, found.episode_tasks, found.idle) == (
        whole.wrong, whole.frames, whole.tasks, whole.episode_tasks, whole.idle)
    with pytest.raises(InvalidRequest, match="cannot be read"):                 # and it is not so of one that asks
        check(folder)


def test_a_column_nobody_filled_in_is_said_and_holds_no_episode_back(tmp_path):
    folder = dataset(tmp_path / "d")
    info = json.loads((folder / "meta/info.json").read_text())
    info["features"]["observation.effort"] = {"dtype": "float32", "shape": [2], "names": None}
    (folder / "meta/info.json").write_text(json.dumps(info))
    table = pq.read_table(folder / V3["data"])
    nothing = pa.array([[float("nan")] * 2] * 120, pa.list_(pa.float32(), 2))
    write(folder / V3["data"], table.append_column("observation.effort", nothing))
    found = check(folder)
    assert found.wrong == [] and [(each["episode"], each["why"]) for each in found.suspicious] == \
        [(None, "observation.effort holds no number in any episode")]
    put("observation.effort", {i: [0.0, 1.0] for i in range(70)})(folder / V3["data"])             # and now some did
    assert [(each["episode"], each["why"]) for each in check(folder).wrong] == \
        [(2, "observation.effort is nan at frame 0, and at 49 more")]


@pytest.mark.parametrize("does", [check, lambda folder: Episodes(folder, hz=FPS, horizon=4),
                                  lambda folder: Writer(folder.parent / "another", fps=FPS),
                                  lambda folder: _replaceable(folder, {})],
                         ids=["checked", "trained on", "written", "exported over"])
def test_a_pyarrow_that_does_not_load_beside_this_machines_numpy_is_not_said_to_be_missing(does, tmp_path, monkeypatch):
    folder = dataset(tmp_path / "towels")
    (tmp_path / "newest" / "pyarrow").mkdir(parents=True)
    (tmp_path / "newest" / "pyarrow" / "__init__.py").write_text(
        "raise ImportError('pyarrow requires NumPy 2.0 or newer, found 1.26.4')\n")
    for name in [m for m in sys.modules if m.split(".")[0] == "pyarrow"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path / "newest"))
    monkeypatch.setattr(np, "__version__", "1.26.4")
    with pytest.raises(MissingPackage) as said:
        does(folder)
    assert (said.value.message, said.value.hint) == (
        "a LeRobot dataset is parquet files, and pyarrow does not load beside numpy 1.26.4: pyarrow requires NumPy 2.0 "
        "or newer, found 1.26.4", "pip install 'pyarrow<26'")


# --- who drove --------------------------------------------------------------------------------------------------------
HANDS = {0: [], 1: [3], 2: range(50)}                   # the frames of each episode that a person drove


def handed(folder, values, dtype="bool", shape=(1,), name="intervention", version="v3.0"):
    """dataset() with a column of who drove each frame: `values`, one of each."""
    dataset(folder, version)
    info = json.loads((folder / "meta/info.json").read_text())
    info["features"][name] = {"dtype": dtype, "shape": list(shape), "names": None}
    (folder / "meta/info.json").write_text(json.dumps(info))
    for e, path in enumerate(sorted((folder / "data").glob("*/*.parquet"))):
        table = pq.read_table(path)
        first = STARTS[e] if version == "v2.1" else 0
        pq.write_table(table.append_column(name, pa.array(values[first:first + table.num_rows])), path)
    return folder


def by_hand(kind=bool):
    return [kind(i in HANDS[e]) for e, n in enumerate(LENGTHS) for i in range(n)]


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
@pytest.mark.parametrize("name, dtype, kind", [
    ("intervention", "bool", bool), ("complementary_info.is_intervention", "float32", float),
    ("is_intervention", "int64", int), ("info.is_intervention", "bool", lambda hand: [bool(hand)])])
def test_each_episode_says_whether_a_person_drove_any_of_it(tmp_path, version, name, dtype, kind):
    found = check(handed(tmp_path / "d", by_hand(kind), dtype, name=name, version=version))
    assert found.driven == {0: False, 1: True, 2: True} and found.wrong == found.suspicious == []


def test_a_dataset_that_does_not_say_who_drove_says_it_of_no_episode(tmp_path):
    assert check(dataset(tmp_path / "d")).driven == dict.fromkeys(range(3))


@pytest.mark.parametrize("values, dtype, shape", [
    ([[hand] * 7 for hand in by_hand(float)], "float32", (7,)), (by_hand(str), "string", (1,)),
    ([2] * STARTS[-1], "int64", (1,)),
    # and what its info.json denies
    ([None, *by_hand(str)[1:]], "bool", (1,)), ([[True, False]] * STARTS[-1], "bool", (1,))])
def test_a_column_that_says_something_else_says_nothing_of_who_drove(tmp_path, values, dtype, shape):
    """And nothing is wrong of the dataset for it: what trains on it says so (engine/lerobot)."""
    found = check(handed(tmp_path / "d", values, dtype, shape))
    assert found.driven == dict.fromkeys(range(3)) and found.wrong == []


@pytest.mark.parametrize("row, driven", [
    (3, {0: None, 1: True, 2: True}),                   # one of an episode that nobody is said to have driven
    (43, {0: False, 1: None, 2: True}),                 # the one that a person drove
    (45, {0: False, 1: True, 2: True})])                # another of that episode
def test_a_frame_that_does_not_say_who_drove_it_is_not_taken_for_the_policys(tmp_path, row, driven):
    values = by_hand()
    values[row] = None
    found = check(handed(tmp_path / "d", values))
    assert found.driven == driven and found.wrong == []


@pytest.mark.parametrize("row, driven", [(55, True), (None, False)])
def test_an_episode_whose_rows_are_apart_says_who_drove_any_of_them(tmp_path, row, driven):
    folder = handed(tmp_path / "d", [i == row for i in range(STARTS[-1])])
    BROKEN["its rows are apart"][2](folder / V3["data"])
    found = check(folder)
    assert found.driven == {0: False, 1: driven, 2: False} and [each["episode"] for each in found.wrong] == [1]


def test_an_episode_whose_frames_are_not_there_does_not_say_who_drove_it(tmp_path):
    folder = handed(tmp_path / "d", by_hand(), version="v2.1")
    (folder / V2["data"].format(1)).unlink()
    found = check(folder)
    assert found.driven == {0: False, 1: None, 2: True} and [each["episode"] for each in found.wrong] == [1]


def test_who_drove_is_read_with_the_rest_of_a_file_in_the_one_read_it_has(tmp_path, monkeypatch):
    folder, opened, read = handed(tmp_path / "d", by_hand()), [], pq.ParquetFile.read
    monkeypatch.setattr(pq.ParquetFile, "read", lambda self, *of, **how: opened.append(how.get("columns") or of) or
                        read(self, *of, **how))
    assert check(folder).driven[1] is True
    frames = [columns for columns in opened if "action" in columns]
    assert len(frames) == 1 and "intervention" in frames[0]


@pytest.mark.parametrize("raw", [
    None, "ab", 3, {}, [], ["a", "b"], ("a", "b"), [["a", "b"]], [["a"], ["b", "c"]],
    ["a", ["b", "c"]], {"motors": ["a", "b"]},
    {"left": ["a"], "right": ["b"]}, {"motors": "a"}, {"b": 1, "a": 0}, {"b": "1", "a": "0"}, {"a": 1}], ids=str)
def test_the_names_of_numbers_are_read_here_as_the_contract_reads_them(raw):
    """The contract, sequence_ai.base, is not importable on a robot's Python 3.9: this is a copy of its names_in."""
    assert names_in(raw) == pytest.importorskip("sequence_ai.base.contract.robot_io").names_in(raw)
