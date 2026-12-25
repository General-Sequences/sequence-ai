# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""What of a LeRobot dataset cannot be trained on (engine/lerobot_check.py): each way an episode can be broken is said
of that episode and of no other, and training reads the others as if it were not there."""
import json
import re
import shutil
import sys

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
av = pytest.importorskip("av")

from sequence_ai._core.dataset import _replaceable  # noqa: E402
from sequence_ai.engine.lerobot import Episodes  # noqa: E402
from sequence_ai.engine.lerobot_check import check  # noqa: E402
from sequence_ai.engine.lerobot_writer import Writer  # noqa: E402
from sequence_ai.errors import InvalidRequest, MissingPackage  # noqa: E402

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
    assert says(**kept) == f"it has no column named action to train on, only {_TOP} and observation.state"
    assert says(**kept, actions=info["features"]["action"]) == (
        f"it has no column named action to train on, only {_TOP}, observation.state and actions")
    many = {f"observation.touch.{n}": {"dtype": "float32", "shape": [1]} for n in range(13)}
    assert says(**many) == "it has no column named action to train on, only " + ", ".join(
        f"observation.touch.{n}" for n in range(10)) + " and 3 more"
    words = dict(info["features"], action={"dtype": "string", "shape": [1]})
    (folder / "meta/info.json").write_text(json.dumps({**info, "features": words}))
    assert {"episode": None, "file": "meta/info.json", "why": "its column action holds no numbers"} in \
        check(folder).wrong
    counts = {k: f for k, f in kept.items() if not k.startswith("observation.")}
    assert says(**counts) == ("it has no column named action to train on, only timestamp, frame_index, episode_index, "
                              "index and task_index")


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
