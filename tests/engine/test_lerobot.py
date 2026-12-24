# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""A LeRobot dataset read to train on (engine/lerobot.py): each example's pictures, numbers and actions are its own
frame's, in both of LeRobot's forms, and a dataset this package wrote gives back what the robot sent."""
import io
import json
import os
import pickle
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
av = pytest.importorskip("av")

from sequence_ai._core.dataset import write_steps  # noqa: E402
from sequence_ai.engine import compiled  # noqa: E402
from sequence_ai.engine import lerobot as reader  # noqa: E402
from sequence_ai.engine.lerobot import Episodes, Together, stats  # noqa: E402
from sequence_ai.errors import InvalidRequest  # noqa: E402

FPS, LENGTHS = 20, (9, 14)                        # two episodes, one after the other
TOTAL = sum(LENGTHS)


def shade(i):
    """Frame i's picture is one shade, 9 from its neighbours': more than a video codec moves it by."""
    return 20 + i * 9 % 230


def video(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=FPS)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt, codec.gop_size = 64, 48, "yuv420p", 4
        for i in frames:
            out.mux(stream.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), shade(i), np.uint8), format="rgb24")))
        out.mux(stream.encode())


def lerobot(folder, version, labels=None, action_width=2, won=None, lengths=LENGTHS):
    """Two episodes as LeRobot lays them out: v3.0 with both in one video and one parquet, v2.1 with files of their own.
    Frame i's state is i, its action [i, -i]. `labels`: each episode's in meta/episodes; `won`: the episodes whose last
    frame says next.success; `lengths`: each episode's, of v2.1's."""
    starts = np.cumsum([0, *lengths])
    wins = {starts[e + 1] - 1 for e in won or ()}
    features = {"observation.images.top": {"dtype": "video", "shape": [48, 64, 3], "names": None},
                "observation.state": {"dtype": "float32", "shape": [1], "names": ["x"]},
                "action": {"dtype": "float32", "shape": [action_width], "names": None},
                "next.success": {"dtype": "bool", "shape": [1], "names": None}}

    def rows(first, last):
        n = range(first, last)
        return pa.table({"observation.state": pa.array([float(i) for i in n], pa.float32()),
                         "action": pa.array([[float(i), -float(i), 0.0][:action_width] for i in n],
                                            pa.list_(pa.float32(), action_width)),
                         "next.success": [i in wins for i in n],
                         "episode_index": [int(np.searchsorted(starts, i, side="right")) - 1 for i in n],
                         "task_index": [(int(np.searchsorted(starts, i, side="right")) - 1) % 2 for i in n]})

    said = [{"episode_index": e, "length": n, **({"success": labels[e]} if labels else {})}
            for e, n in enumerate(lengths)]
    meta = folder / "meta"
    meta.mkdir(parents=True)
    if version == "v3.0":
        where = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
        video(folder / where.format(video_key="observation.images.top", chunk_index=0, file_index=0), range(TOTAL))
        (folder / "data/chunk-000").mkdir(parents=True)
        pq.write_table(rows(0, TOTAL), folder / "data/chunk-000/file-000.parquet")
        key = "videos/observation.images.top"
        for e, start in zip(said, starts):
            e.update({f"{key}/chunk_index": 0, f"{key}/file_index": 0, f"{key}/from_timestamp": start / FPS})
        (meta / "episodes/chunk-000").mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(said), meta / "episodes/chunk-000/file-000.parquet")
        pq.write_table(pa.table({"task_index": [0, 1], "task": ["fold", "stack"]}), meta / "tasks.parquet")
    else:
        where = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        (folder / "data/chunk-000").mkdir(parents=True)
        for e, (first, last) in enumerate(zip(starts, starts[1:])):
            video(folder / where.format(episode_chunk=0, video_key="observation.images.top", episode_index=e),
                  range(first, last))
            pq.write_table(rows(first, last), folder / f"data/chunk-000/episode_{e:06d}.parquet")
        (meta / "episodes.jsonl").write_text("\n".join(json.dumps(e) for e in said))
        (meta / "tasks.jsonl").write_text('{"task_index": 0, "task": "fold"}\n{"task_index": 1, "task": "stack"}\n')
    (meta / "info.json").write_text(json.dumps({"codebase_version": version, "fps": FPS, "features": features,
                                                "video_path": where, "chunks_size": 1000}))
    return folder


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
@pytest.mark.parametrize("hz", [20, 10])
def test_each_example_is_its_own_frames(tmp_path, version, hz):
    data = Episodes(lerobot(tmp_path / "d", version), hz=hz, horizon=3)
    assert len(data) == TOTAL and data.episodes == 2 and data.success.all()
    step = FPS // hz
    for i in [*np.random.default_rng(0).permutation(TOTAL), 0, TOTAL - 1]:       # out of order, as training asks
        x, last = data[int(i)], (LENGTHS[0] if i < LENGTHS[0] else TOTAL) - 1
        seen = x["observation"]
        assert abs(float(seen["observation.images.top"].mean()) - shade(i)) < 4.5, i
        assert seen["observation.state"].tolist() == [i] and seen["task"] == ("fold" if i < LENGTHS[0] else "stack")
        wanted = [i, i + step, i + 2 * step]
        assert x["actions"].tolist() == [[min(t, last), -min(t, last)] for t in wanted]
        assert x["mask"].tolist() == [t <= last for t in wanted]


def test_an_episode_is_a_failure_where_the_dataset_says_so(tmp_path):
    """Not where next.success is False from end to end, as public sets of demonstrations hold it."""
    assert Episodes(lerobot(tmp_path / "none", "v3.0"), hz=20, horizon=2).success.tolist() == [True, True]
    assert Episodes(lerobot(tmp_path / "won", "v2.1", won=[1]), hz=20, horizon=2).success.tolist() == [False, True]
    both = lerobot(tmp_path / "both", "v3.0", labels=[True, False], won=[1])        # an episode's own label is the one
    assert Episodes(both, hz=20, horizon=2).success.tolist() == [True, False]
    for version in ("v3.0", "v2.1"):
        data = Episodes(lerobot(tmp_path / version, version, labels=[False, True]), hz=20, horizon=2)
        assert data.success.tolist() == [False, True]
        assert data.successes().tolist() == list(range(LENGTHS[0], TOTAL))
        assert not data[0]["success"] and data[TOTAL - 1]["success"]
    with pytest.raises(InvalidRequest, match="1 of its 2 episodes are labelled neither .*: label episode 1 too"):
        Episodes(lerobot(tmp_path / "half", "v2.1", labels=[False, None]), hz=20, horizon=2)


def test_a_rate_the_dataset_does_not_hold_is_refused(tmp_path):
    folder = lerobot(tmp_path / "d", "v3.0")
    for hz in (15, 30):
        with pytest.raises(InvalidRequest, match=f"holds 20 frames a second and the policy plays {hz}"):
            Episodes(folder, hz=hz, horizon=3)


def test_a_dataset_is_told_from_another_by_all_it_holds(tmp_path):
    """A run is gone on with on the dataset it was begun with, wherever that is now."""
    whole = lerobot(tmp_path / "d", "v3.0")

    def told(changed=lambda folder: None):
        folder = tmp_path / "other"
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(whole, folder)
        changed(folder)
        return Episodes(folder, hz=20, horizon=3).fingerprint()

    def column(name, made):
        def changed(folder):
            path = folder / "data/chunk-000/file-000.parquet"
            table = pq.read_table(path)
            at, held = table.schema.get_field_index(name), table[name].combine_chunks()
            pq.write_table(table.set_column(at, table.schema.field(name), made(held)), path)
        return changed

    def words(folder):
        pq.write_table(pa.table({"task_index": [0, 1], "task": ["fold", "pour"]}), folder / "meta/tasks.parquet")

    def pictures(folder):
        path = folder / "videos/observation.images.top/chunk-000/file-000.mp4"
        before = path.stat().st_size
        video(path, [0] * TOTAL)
        assert path.stat().st_size != before

    own = Episodes(whole, hz=20, horizon=3).fingerprint()
    assert told() == own
    # what a Mac leaves in a folder it was opened in or copied through is no part of the dataset
    assert told(lambda folder: [(folder / at).write_bytes(b"of the Mac's own") for at in (
        "data/.DS_Store", "data/chunk-000/._file-000.parquet", "videos/.DS_Store")]) == own
    changes = {"state": column("observation.state", lambda held: pa.array(held.to_numpy() + 1)),
               "action": column("action", lambda held: held.take(pa.array([*range(1, TOTAL), 0]))),
               "task": column("task_index", lambda held: pa.array(1 - held.to_numpy())),
               "words": words, "pictures": pictures}
    each = {name: told(changed) for name, changed in changes.items()}
    assert len({own, *each.values()}) == 1 + len(each), each


def test_an_export_at_the_pace_a_late_robot_kept_says_how_to_write_it_again(tmp_path):
    """Its frames a second are what its robot came to, a little under what it was to do; one far off is another robot's
    loop, whose steps are not the policy's."""
    folder = lerobot(tmp_path / "d", "v3.0")
    (folder / "meta/capture.json").write_text("{}")
    info = folder / "meta/info.json"
    held = info.read_text()
    for fps, hz, says in ((9.3, 10, "write it again with sequence data export --fps 10"),
                          (28.8, 15, "write it again with sequence data export --fps 30"),
                          (2, 10, "train on a dataset whose frame rate is a whole multiple of the policy's hz"),
                          (14.7, 10, "train on a dataset whose frame rate is a whole multiple of the policy's hz")):
        info.write_text(held.replace('"fps": 20', f'"fps": {fps}'))
        with pytest.raises(InvalidRequest, match=f"holds {fps} frames a second and the policy plays {hz}: .*{says}"):
            Episodes(folder, hz=hz, horizon=1)


def test_two_datasets_are_one_after_the_other_and_alike(tmp_path):
    parts = [Episodes(lerobot(tmp_path / v, v, labels=labels), hz=20, horizon=2)
             for v, labels in (("v3.0", None), ("v2.1", [False, True]))]
    both = Together(parts)
    assert len(both) == 2 * TOTAL and both.success.tolist() == [True, True, False, True]
    assert both[TOTAL + 3]["actions"].tolist() == parts[1][3]["actions"].tolist()
    assert both.successes().tolist() == [*range(TOTAL), *range(TOTAL + LENGTHS[0], 2 * TOTAL)]
    held = stats(both, both.successes())
    state = np.r_[np.arange(TOTAL), np.arange(LENGTHS[0], TOTAL)]
    assert held["observation.state"]["mean"] == pytest.approx(state.mean())
    assert held["actions"]["min"].tolist() == [0, 1 - TOTAL]
    wide = Episodes(lerobot(tmp_path / "wide", "v3.0", action_width=3), hz=20, horizon=2)
    with pytest.raises(InvalidRequest, match=r"cannot be trained on together: they differ in actions \(\(2,\) and"):
        Together([parts[0], wide])


def test_what_this_package_wrote_is_what_the_robot_sent(tmp_path):
    rng = np.random.default_rng(0)
    sent = [{"cameras": [np.full((24, 32, 3), shade(step + 9 * k), np.uint8) for k in range(2)],
             "robot": {"q": rng.normal(size=6).astype(np.float32), "grip": np.float64(step / 4)},
             "prompt": "fold the towel"} for step in range(4)]
    rows = []
    for step, obs in enumerate(sent):
        rows += [{"kind": "observe", "episode_id": "e", "step": step, "ts": step / 10, "observation": obs},
                 {"kind": "act", "episode_id": "e", "step": step + 1, "ts": step / 10 + 0.01,
                  "outputs": {"actions": [[step, 0.5]]}}]
    write_steps({"e": rows}, {}, str(tmp_path / "d"), hz=10)
    data = Episodes(tmp_path / "d", hz=10, horizon=2)
    for step, obs in enumerate(sent):
        got = data[step]["observation"]
        assert got.keys() == obs.keys() and got["prompt"] == obs["prompt"]
        assert len(got["cameras"]) == 2
        assert all(np.abs(a.astype(int) - b).max() < 4 for a, b in zip(got["cameras"], obs["cameras"]))
        assert np.array_equal(got["robot"]["q"], obs["robot"]["q"]) and got["robot"]["q"].dtype == np.float32
        assert np.asarray(got["robot"]["grip"]).item() == obs["robot"]["grip"]
    assert set(stats(data)) == {"robot", "actions"} and set(stats(data)["robot"]) == {"q", "grip"}


def picture(values):
    """An array as a file of its own: a PNG, or a TIFF for numbers a PNG cannot hold."""
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(values).save(out, format="TIFF" if values.dtype == np.float32 else "PNG")
    return out.getvalue()


def stills(folder, columns, files=1):
    """A v3.0 dataset whose pictures are in its parquet files, as LeRobot keeps them where it makes no video: `columns`,
    {name: a frame's picture each}, over `files` files of an episode each."""
    frames = len(next(iter(columns.values())))
    held = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    whole = pa.table({"action": pa.array([[float(i)] for i in range(frames)], pa.list_(pa.float32(), 1)),
                      "episode_index": [i * files // frames for i in range(frames)], "task_index": [0] * frames,
                      **{k: pa.array([{"bytes": picture(v), "path": None} for v in each], held)
                         for k, each in columns.items()}})
    (folder / "data/chunk-000").mkdir(parents=True)
    (folder / "meta/episodes/chunk-000").mkdir(parents=True)
    each = frames // files
    for file in range(files):
        pq.write_table(whole.slice(file * each, each), folder / f"data/chunk-000/file-{file:03d}.parquet")
    pq.write_table(pa.table({"episode_index": list(range(files))}), folder / "meta/episodes/chunk-000/file-000.parquet")
    pq.write_table(pa.table({"task_index": [0], "task": ["fold"]}), folder / "meta/tasks.parquet")
    features = {"action": {"dtype": "float32", "shape": [1], "names": None},
                **{k: {"dtype": "image", "shape": list(v[0].shape), "names": None} for k, v in columns.items()}}
    (folder / "meta/info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": FPS, "features": features}))
    return folder


def test_a_picture_of_distances_is_the_numbers_it_holds(tmp_path, monkeypatch):
    """A depth camera's, 16 bits or a float a pixel, which as RGB would be 0 or 255 nearly everywhere. A grey picture is
    a picture, three channels as any other."""
    monkeypatch.setattr(compiled, "CACHE", tmp_path / "cache")
    rng = np.random.default_rng(0)
    held = {"observation.images.depth": rng.integers(200, 4000, (3, 24, 32)).astype(np.uint16),
            "observation.images.range": rng.uniform(0.2, 4, (3, 24, 32)).astype(np.float32),
            "observation.images.grey": rng.integers(0, 255, (3, 24, 32)).astype(np.uint8)}
    data = Episodes(stills(tmp_path / "d", held), hz=FPS, horizon=1)
    for i in range(3):
        seen = data[i]["observation"]
        for name in ("observation.images.depth", "observation.images.range"):
            assert seen[name].dtype == held[name].dtype and np.array_equal(seen[name], held[name][i]), name
        grey = held["observation.images.grey"][i]
        assert np.array_equal(seen["observation.images.grey"], np.stack([grey] * 3, axis=2))


def add(folder, columns):
    """The dataset in `folder` with `columns` more, {name: a frame a row}, each as lists in lists."""
    info, at = json.loads((folder / "meta/info.json").read_text()), 0
    for path in sorted((folder / "data").glob("*/*.parquet")):
        table = pq.read_table(path)
        for name, values in columns.items():
            held = values[at:at + len(table)]
            made = pa.array(held.reshape(-1))
            for n in held.shape[:0:-1]:
                made = pa.ListArray.from_arrays(np.arange(0, len(made) + 1, n, np.int32), made)
            table = table.append_column(name, made)
            info["features"][name] = {"dtype": str(values.dtype), "shape": list(values.shape[1:]), "names": None}
        pq.write_table(table, path)
        at += len(table)
    (folder / "meta/info.json").write_text(json.dumps(info))
    return folder


MAPS = {"observation.depth": np.arange(TOTAL * 40 * 30, dtype=np.uint16).reshape(TOTAL, 40, 30),
        "observation.points": np.random.default_rng(0).normal(size=(TOTAL, 500, 3))}


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_a_map_of_numbers_is_read_a_frame_at_a_time(tmp_path, monkeypatch, version):
    """A depth camera's or a cloud of points: more than the memory of a machine, over the frames of a dataset."""
    monkeypatch.setattr(compiled, "CACHE", tmp_path / "cache")
    narrow = np.random.default_rng(1).normal(size=(TOTAL, 32, 32)).astype(np.float32)
    data = Episodes(add(lerobot(tmp_path / "d", version), {**MAPS, "observation.touch": narrow}), hz=20, horizon=2)
    alone = {("observation.state",), ("observation.touch",), ("actions",)}
    assert set(data.columns()) == alone and {(k,) for k in stats(data)} == alone
    assert not (tmp_path / "cache").exists()                            # not one of them is read before it is asked for
    for i in (TOTAL - 1, 0, LENGTHS[0], 3):
        seen = data[i]["observation"]
        for name, held in MAPS.items():
            wanted = held[i].astype(np.float32) if held.dtype == np.float64 else held[i]
            assert seen[name].dtype == wanted.dtype and np.array_equal(seen[name], wanted), (name, i)
            seen[name][:] = 0                                           # a policy may write over what it is handed
        assert np.array_equal(data[i]["observation"]["observation.depth"], MAPS["observation.depth"][i])
        assert np.array_equal(seen["observation.touch"], narrow[i])
    assert len(list((tmp_path / "cache").rglob("*.arrow"))) == 2 * len(data.files)


@pytest.mark.parametrize("mark", [
    {"info": {"is_depth_map": True}}, {"info": {"video.is_depth_map": True}},
    {"video_info": {"video.is_depth_map": True}}, {"info": {"video.pix_fmt": "gray12le"}}])
def test_what_it_does_not_read_is_left_out_and_named(tmp_path, mark):
    """A depth camera's video: LeRobot packs the distances into its shades, and as a picture they would be another
    thing; and a column of words, where a policy is handed the episode's task."""
    folder = lerobot(tmp_path / "d", "v3.0")
    info = json.loads((folder / "meta/info.json").read_text())
    info["features"]["observation.images.depth"] = {"dtype": "video", "shape": [48, 64, 1], "names": None, **mark}
    info["features"]["observation.subtask"] = {"dtype": "string", "shape": [1], "names": None}
    (folder / "meta/info.json").write_text(json.dumps(info))
    data = Episodes(folder, hz=20, horizon=1)
    assert set(data[0]["observation"]) == {"observation.images.top", "observation.state", "task"}
    assert set(data.unread) == {"observation.images.depth", "observation.subtask"}
    assert "depth" in data.unread["observation.images.depth"]
    assert Episodes(lerobot(tmp_path / "plain", "v3.0"), hz=20, horizon=1).unread == {}


@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="counts the files this process has open in /dev/fd")
def test_the_videos_it_keeps_open_have_a_bound_whatever_threads_read_it(tmp_path):
    """A Mac's shell gives a process 256 files, and a dataset has a video an episode and camera."""
    lengths = (2,) * 90
    data = Episodes(lerobot(tmp_path / "d", "v2.1", lengths=lengths), hz=20, horizon=1)
    before = len(os.listdir("/dev/fd"))
    frames = np.random.default_rng(0).integers(0, len(data), 1200).tolist()
    with ThreadPoolExecutor(16) as threads:
        seen = list(threads.map(lambda i: data[i]["observation"]["observation.images.top"].mean(), frames))
    assert [i for i, mean in zip(frames, seen) if abs(mean - shade(i)) >= 4.5] == []
    assert len(os.listdir("/dev/fd")) - before <= 64
    again = pickle.loads(pickle.dumps(data))                    # as another process is handed it: no file goes along
    assert abs(again[5]["observation"]["observation.images.top"].mean() - shade(5)) < 4.5


@pytest.mark.parametrize("kept", ["a video", "its parquet", "a map"])
def test_a_dataset_written_where_another_was_is_the_one_that_is_read(tmp_path, monkeypatch, kept):
    """By a process that read the other: a notebook that trains, writes its runs again and trains again, or goes on in
    another directory, where the same name is another dataset's."""
    monkeypatch.setattr(compiled, "CACHE", tmp_path / "cache")

    def written(n):
        """A dataset, the frame of it that no other of them has, and what is in that."""
        runs = Path("runs")
        if kept == "a video":
            return lerobot(runs, "v2.1", lengths=(5 + n, 4)), 5 + n, "observation.images.top", shade(5 + n)
        if kept == "its parquet":
            pictures = [np.full((24, 32, 3), 50 * n, np.uint8)]
            return stills(runs, {"observation.images.top": pictures}), 0, "observation.images.top", 50 * n
        depth = np.full((TOTAL, 40, 30), 50 * n, np.uint16)
        return add(lerobot(runs, "v2.1"), {"observation.depth": depth}), 0, "observation.depth", 50 * n

    for n, where in enumerate(("bench", "robot", "robot")):
        (tmp_path / where).mkdir(exist_ok=True)
        monkeypatch.chdir(tmp_path / where)
        if n == 2:
            shutil.move("runs", "before")
        folder, i, name, value = written(n)
        assert abs(Episodes(folder, hz=FPS, horizon=1)[i]["observation"][name].mean() - value) < 4.5, n


def test_a_files_pictures_are_unpacked_once_and_one_files_at_a_time(tmp_path, monkeypatch):
    """Whatever threads ask for them: a file's are hundreds of megabytes, and each thread would hold them all."""
    monkeypatch.setattr(compiled, "CACHE", tmp_path / "cache")
    shades = [np.full((24, 32, 3), 7 * i, np.uint8) for i in range(12)]
    data = Episodes(stills(tmp_path / "d", {"observation.images.top": shades}, files=3), hz=FPS, horizon=1)
    new_file, replace, now, together, unpacked = pa.ipc.new_file, os.replace, [], [], []

    def begins(*a, **k):
        now.append(1)
        together.append(len(now))
        time.sleep(0.05)
        return new_file(*a, **k)

    def ends(part, kept):
        unpacked.append(kept)
        now.pop()
        return replace(part, kept)

    monkeypatch.setattr(pa.ipc, "new_file", begins)
    monkeypatch.setattr(os, "replace", ends)
    with ThreadPoolExecutor(8) as threads:
        seen = list(threads.map(lambda i: data[i % 12]["observation"]["observation.images.top"], range(48)))
    assert all((x == 7 * (i % 12)).all() for i, x in enumerate(seen))
    assert len(unpacked) == 3 and max(together) == 1


def test_a_frame_its_video_does_not_hold_is_not_the_one_after_it(tmp_path):
    path, gone = tmp_path / "a.mp4", 6
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=FPS)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt, codec.gop_size = 64, 48, "yuv420p", 4
        for i in range(12):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), shade(i), np.uint8), format="rgb24")
            frame.pts = i
            if i != gone:
                out.mux(stream.encode(frame))
        out.mux(stream.encode())
    held = reader._Video(path)
    for i in (0, gone - 1, gone, gone + 1, gone, 11):                   # read on to it, and sought
        if i == gone:
            with pytest.raises(InvalidRequest, match="a.mp4 has no frame at 0.300 s"):
                held.at(i / FPS, 0.5 / FPS)
        else:
            assert abs(float(held.at(i / FPS, 0.5 / FPS).mean()) - shade(i)) < 4.5, i


def outside(folder):
    """A video and a picture of somebody's, beside the dataset and no part of it."""
    video(folder / "outside/private.mp4", range(TOTAL))
    (folder / "outside/private.png").write_bytes(picture(np.full((24, 32, 3), 77, np.uint8)))
    return folder / "outside"


@pytest.mark.parametrize("where", ["{away}/private.mp4", "../outside/private.mp4", "videos/../../outside/private.mp4",
                                   "http://127.0.0.1:9/private.mp4", "{video_key.__class__}", "{video_key:>900000000}",
                                   None])
def test_a_dataset_names_no_video_outside_itself(tmp_path, monkeypatch, where):
    """It may be anybody's, downloaded: what it names of this machine is not read, nor what it names of another."""
    away = outside(tmp_path)
    folder = lerobot(tmp_path / "d", "v3.0")
    info = json.loads((folder / "meta/info.json").read_text())
    info["video_path"] = where and where.replace("{away}", str(away))
    (folder / "meta/info.json").write_text(json.dumps(info))
    monkeypatch.chdir(folder)
    with pytest.raises(InvalidRequest, match="names a file outside itself|the file is not there|says no video_path"):
        Episodes(".", hz=20, horizon=1)[0]


@pytest.mark.parametrize("where", ["{away}/private.png", "../outside/private.png", "/dev/stdin"])
def test_a_dataset_names_no_picture_outside_itself(tmp_path, monkeypatch, where):
    monkeypatch.setattr(compiled, "CACHE", tmp_path / "cache")
    away = outside(tmp_path)
    folder = stills(tmp_path / "d", {"observation.images.top": [np.zeros((24, 32, 3), np.uint8)] * 2})
    kept = folder / "data/chunk-000/file-000.parquet"
    table = pq.read_table(kept)
    at = table.schema.get_field_index("observation.images.top")
    named = pa.array([{"bytes": None, "path": where.replace("{away}", str(away))}] * 2, table.schema.field(at).type)
    pq.write_table(table.set_column(at, table.schema.field(at), named), kept)
    with pytest.raises(InvalidRequest, match="names a file outside itself"):
        Episodes(folder, hz=20, horizon=1)[0]


def test_a_picture_in_a_file_of_its_own_is_read_from_the_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(compiled, "CACHE", tmp_path / "cache")
    folder = stills(tmp_path / "d", {"observation.images.top": [np.zeros((24, 32, 3), np.uint8)] * 2})
    (folder / "images").mkdir()
    (folder / "images/0.png").write_bytes(picture(np.full((24, 32, 3), 77, np.uint8)))
    kept = folder / "data/chunk-000/file-000.parquet"
    table = pq.read_table(kept)
    at = table.schema.get_field_index("observation.images.top")
    named = pa.array([{"bytes": None, "path": "images/0.png"}] * 2, table.schema.field(at).type)
    pq.write_table(table.set_column(at, table.schema.field(at), named), kept)
    assert (Episodes(folder, hz=20, horizon=1)[1]["observation"]["observation.images.top"] == 77).all()


VIDEO = "videos/observation.images.top/chunk-000/file-000.mp4"
BROKEN = {"no JSON": ("meta/info.json", lambda b: b"{"),
          "no fps": ("meta/info.json", lambda b: b.replace(b"fps", b"f")),
          "no features": ("meta/info.json", lambda b: b.replace(b'"features"', b'"others"')),
          "a parquet cut short": ("data/chunk-000/file-000.parquet", lambda b: b[: len(b) // 2]),
          "a video cut short": (VIDEO, lambda b: b[: len(b) // 2]), "no video": (VIDEO, lambda b: None),
          "words for a video": (VIDEO, lambda b: b"version https://git-lfs.github.com/spec/v1")}


@pytest.mark.parametrize("broken", BROKEN)
def test_a_file_that_is_broken_or_missing_is_named(tmp_path, broken):
    """As a download cut short leaves one, in a line and not in a library's traceback."""
    folder = lerobot(tmp_path / "d", "v3.0")
    name, change = BROKEN[broken]
    left = change((folder / name).read_bytes())
    (folder / name).write_bytes(left) if left is not None else (folder / name).unlink()
    with pytest.raises(InvalidRequest, match=f"{name} cannot be read|(be read|is not there|LFS pointer).*{name}"):
        Episodes(folder, hz=20, horizon=1)[TOTAL - 1]


def test_a_rate_that_is_no_number_is_refused(tmp_path):
    folder = lerobot(tmp_path / "d", "v3.0")
    info = folder / "meta/info.json"
    for rate in ("Infinity", "NaN", "0", "-20"):
        info.write_text(info.read_text().replace('"fps": 20', f'"fps": {rate}'))
        with pytest.raises(InvalidRequest, match="frames a second"):
            Episodes(folder, hz=20, horizon=1)
        info.write_text(info.read_text().replace(f'"fps": {rate}', '"fps": 20'))


@pytest.mark.parametrize("dtype", ["S20000000", "O", "V8", "<c16", "no such type", 7])
def test_a_number_that_was_sent_as_no_number_is_refused(tmp_path, dtype):
    folder = lerobot(tmp_path / "d", "v3.0")
    held = folder / "meta/capture.json"
    for as_sent in ("<f8", dtype):
        held.write_text(json.dumps({"sent_as": {"observation.state": {"key": ["state"], "dtype": as_sent}}}))
        if as_sent == "<f8":
            assert Episodes(folder, hz=20, horizon=1)[0]["observation"]["state"].dtype == np.float64
    with pytest.raises(InvalidRequest, match="meta/capture.json"):
        Episodes(folder, hz=20, horizon=1)
