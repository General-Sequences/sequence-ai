# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A Writer's dataset, a file an episode, made the same dataset with many in a file
(sequence_ai.engine.lerobot_join.joined): what `sequence volume put` sends of one a training could not read.

    python -m pytest -q tests/engine/test_lerobot_join.py
"""
from __future__ import annotations

import errno
import json
import os
import shutil
import signal

import pytest

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
av = pytest.importorskip("av")

from sequence_ai.engine import lerobot_join  # noqa: E402
from sequence_ai.engine.lerobot import Episodes  # noqa: E402
from sequence_ai.engine.lerobot_check import check  # noqa: E402
from sequence_ai.engine.lerobot_writer import Writer  # noqa: E402
from sequence_ai.errors import InvalidRequest  # noqa: E402

CAMERAS = ("observation.images.front", "observation.images.wrist")
ROBOT = {"robot_type": "so101", "state": {"key": "joints", "feature": "observation.state", "names": ["a", "b"]},
         "action": {"names": ["a", "b"]}}


def record(folder, episodes=7, begins=0):
    """Episodes of 4 to 6 frames, no two frames alike; the third asked for a second thing half-way, a number that is
    whole until the fifth."""
    with Writer(folder, fps=10, robot_io=ROBOT, about={"arm": "so101"}) as out:
        for e in range(begins, begins + episodes):
            for i in range(4 + e % 3):
                picture = np.zeros((48, 64, 3), np.uint8)
                picture[:, : 8 + 2 * i], picture[:, 40:] = 40 + (e * 29) % 200, 250 - (e * 13) % 200
                out.add({"front": picture, "wrist": picture[::2, ::2], "joints": np.float32([e, i]),
                         "gripper": 0.5 if e >= 4 else 1, "prompt": "open it" if e == 2 and i > 1 else f"fold {e % 2}"},
                        [float(e), float(i)], at=i / 10)
            out.end_episode(e % 3 != 1, policy="towels")
    return folder


def there(folder) -> dict:
    return {p.relative_to(folder).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in folder.rglob("*") if p.is_file()}


def rows(folder) -> dict:
    """Every number of every frame, its task in words."""
    tasks = pq.read_table(folder / "meta/tasks.parquet").to_pydict()
    words = dict(zip(tasks["task_index"], tasks["task"]))
    out: dict = {}
    for path in sorted((folder / "data").rglob("*.parquet")):
        for name, held in pq.ParquetFile(path).read().to_pydict().items():
            out.setdefault(name, []).extend(held)
    return {**out, "task": [words[i] for i in out["task_index"]]}


def listed(folder) -> list:
    """What its list says of each episode, but for the files it is in and the seconds it begins at there."""
    held = [row for path in sorted((folder / "meta/episodes").rglob("*.parquet"))
            for row in pq.read_table(path).to_pylist()]
    return [{k: v for k, v in row.items() if not k.endswith(("/chunk_index", "/file_index", "_timestamp"))}
            for row in held]


def pictures(folder) -> list:
    data = Episodes(folder, hz=10, horizon=1)
    return [{camera: data[i]["observation"][camera.rsplit(".", 1)[-1]] for camera in CAMERAS} for i in range(len(data))]


def same(a, b) -> None:
    """The one dataset is the other, episode by episode and frame by frame."""
    assert rows(a) == rows(b) and listed(a) == listed(b)
    for one, other in zip(pictures(a), pictures(b), strict=True):
        for camera in CAMERAS:
            assert np.array_equal(one[camera], other[camera])
    for name in ("meta/capture.json", "meta/info.json"):
        assert json.loads((a / name).read_text()) == json.loads((b / name).read_text())
    assert check(b).wrong == []


@pytest.mark.parametrize("bytes_most, lots", [(lerobot_join._FILE_BYTES, 1), (1, 7)])
def test_every_episode_and_frame_is_as_it_was_and_the_recordings_are_not_touched(
        tmp_path, monkeypatch, bytes_most, lots):
    monkeypatch.setattr(lerobot_join, "_FILE_BYTES", bytes_most)
    demos = record(tmp_path / "demos")
    before = there(demos)
    out = lerobot_join.joined(demos, tmp_path / "kept")
    assert there(demos) == before
    assert len(list(out.rglob("*.mp4"))) == 2 * lots and len(list((out / "data").rglob("*.parquet"))) == lots
    same(demos, out)


def test_made_anew_it_is_the_same_to_the_byte_and_one_cut_off_leaves_nothing_to_go_on_from(tmp_path, monkeypatch):
    """One put again a week later, or after its upload stopped, makes no version of files that are the same."""
    monkeypatch.setattr(lerobot_join, "_FILE_BYTES", 1)
    demos, kept, added = record(tmp_path / "demos"), tmp_path / "kept", []
    first = {name: held for name, (held, _) in there(lerobot_join.joined(demos, tmp_path / "other")).items()}
    really = lerobot_join._Lot.add

    def add(self, source, number):
        if len(added) == 4:
            raise KeyboardInterrupt
        added.append(number)
        return really(self, source, number)

    with monkeypatch.context() as cut:
        cut.setattr(lerobot_join._Lot, "add", add)
        with pytest.raises(KeyboardInterrupt):
            lerobot_join.joined(demos, kept)
    for _ in range(2):
        assert {name: held for name, (held, _) in there(lerobot_join.joined(demos, kept)).items()} == first


def test_interrupted_last_episode_group_repairs_manifest(tmp_path, monkeypatch):
    """A local interruption after the final episode listing is published must recover the manifest too."""
    source, kept = tmp_path / "source", tmp_path / "kept"
    with Writer(source, fps=10) as writer:
        for episode in range(2):
            for index in range(3):
                image = np.full((32, 48, 3), episode * 30 + index, dtype=np.uint8)
                writer.add({"front": image, "q": [float(episode), float(index)], "prompt": "move"},
                           [float(index), float(episode)], at=index / 10)
            writer.end_episode(True)

    info = kept / "dataset" / "meta" / "info.json"
    real_replace = lerobot_join.os.replace
    updates = 0

    def interrupt_last_manifest(part, destination):
        nonlocal updates
        if destination == info:
            updates += 1
            if updates == 2:
                raise KeyboardInterrupt
        return real_replace(part, destination)

    monkeypatch.setattr(lerobot_join, "_FILE_BYTES", 1)
    with monkeypatch.context() as step:
        step.setattr(lerobot_join.os, "replace", interrupt_last_manifest)
        with pytest.raises(KeyboardInterrupt):
            lerobot_join.joined(source, kept)
    assert updates == 2

    resumed = lerobot_join.joined(source, kept)
    manifest = json.loads(info.read_text())
    recovered = lerobot_join.Joined(resumed, kept / "work")
    assert (recovered.episodes, recovered.frames) == (2, 6)
    assert (manifest["total_episodes"], manifest["total_frames"]) == (2, 6)


@pytest.mark.parametrize("cut_at", ["stats.json", "info.json"])
def test_red_recordings_cut_off_before_the_sums_say_every_episode_once_gone_on_with(
        tmp_path, monkeypatch, cut_at):
    """What `sequence data convert` goes on with: its last episodes listed, and with none more to join, info.json said
    those before them for good."""
    monkeypatch.setattr(lerobot_join, "_FILE_BYTES", 1)
    demos, out, work, times = record(tmp_path / "demos", episodes=3), tmp_path / "out", tmp_path / "work", []
    work.mkdir()
    really = lerobot_join.os.replace

    def replace(part, path):
        times.extend([1] * (path == out / "meta" / cut_at))
        if len(times) == 3:
            raise KeyboardInterrupt
        return really(part, path)

    with monkeypatch.context() as step:
        step.setattr(lerobot_join.os, "replace", replace)
        with pytest.raises(KeyboardInterrupt):
            list(lerobot_join.Joined(out, work).join((demos, n) for n in range(3)))
    held = lerobot_join.Joined(out, work)
    assert held.episodes == 3 and list(held.join([])) == []
    assert json.loads((out / "meta/info.json").read_text()) == json.loads((demos / "meta/info.json").read_text())
    counts = json.loads((out / "meta/stats.json").read_text())["index"]["count"]
    assert counts == [held.frames]


def test_red_what_its_owner_wrote_there_is_there_after(tmp_path):
    """Splits, a calibration, notes: said of the episodes, and no part of how they lie in files."""
    demos = record(tmp_path / "demos")
    info, stats = (json.loads((demos / f"meta/{name}.json").read_text()) for name in ("info", "stats"))
    info.update(splits={"train": "0:5", "test": "5:7"}, calibration={"a": 1.5})
    stats["torque"] = {"mean": [2.0]}
    (demos / "meta/info.json").write_text(json.dumps(info))
    (demos / "meta/stats.json").write_text(json.dumps(stats))
    others = {"meta/episodes/operator-notes.json": b'{"fixture": true}', "meta/notes/day.txt": b"rain",
              "videos/observation.images.front/chunk-000/poster.jpg": b"jpg", "data/README": b"numbers"}
    for name, held in others.items():
        (demos / name).parent.mkdir(exist_ok=True)
        (demos / name).write_bytes(held)
    out = lerobot_join.joined(demos, tmp_path / "kept")
    same(demos, out)
    assert json.loads((out / "meta/stats.json").read_text()) == stats
    assert (out / "meta/tasks.parquet").read_bytes() == (demos / "meta/tasks.parquet").read_bytes()
    assert {name: (out / name).read_bytes() for name in others} == others


def recorded_after(folder, of=("info", "stats"), **more):
    """One episode more in `folder`, whose meta files `of` are as they were before it: where a power cut leaves them."""
    before = {name: (folder / f"meta/{name}.json").read_bytes() for name in of}
    record(folder, episodes=1, **more)
    for name, held in before.items():
        (folder / f"meta/{name}.json").write_bytes(held)
    return folder


def test_a_dataset_whose_power_went_before_its_sums_is_joined_with_the_episode_it_lists(tmp_path):
    demos = record(tmp_path / "demos", episodes=2)
    stats = json.loads((demos / "meta/stats.json").read_text())
    (demos / "meta/stats.json").write_text(json.dumps({**stats, "torque": {"mean": [2.0]}}))
    recorded_after(demos, begins=2)
    out = lerobot_join.joined(demos, tmp_path / "kept")
    info = json.loads((out / "meta/info.json").read_text())
    assert (info["total_episodes"], info["total_frames"], info["splits"]) == (3, 15, {"train": "0:3"})
    stats = json.loads((out / "meta/stats.json").read_text())
    assert (stats["index"]["count"], stats["torque"]) == ([15], {"mean": [2.0]})
    assert rows(demos) == rows(out) and check(out).wrong == check(demos).wrong
    assert len(Episodes(out, hz=10, horizon=1)) == 15


def test_red_the_split_its_owner_made_stays_where_the_last_episode_was_not_counted(tmp_path):
    demos = record(tmp_path / "demos", episodes=3)
    info, stats = json.loads((demos / "meta/info.json").read_text()), (demos / "meta/stats.json").read_bytes()
    record(demos, episodes=1, begins=3)
    split = {"train": "0:2", "test": "2:3"}
    (demos / "meta/info.json").write_text(json.dumps({**info, "splits": split}))
    (demos / "meta/stats.json").write_bytes(stats)
    said = json.loads((lerobot_join.joined(demos, tmp_path / "kept") / "meta/info.json").read_text())
    assert (said["total_episodes"], said["splits"]) == (4, split)


@pytest.mark.parametrize("left", ["not copied", "not among those named"])
def test_red_a_list_without_its_last_episodes_is_refused(tmp_path, left):
    """Fewer than its meta/info.json says there are, and not one more: that is no machine that lost its power."""
    demos = record(tmp_path / "demos", episodes=4)
    names = {name for name in there(demos) if "file-003" not in name and "file-002" not in name}
    if left == "not copied":
        for name in {*there(demos)} - names:
            (demos / name).unlink()
        names = None
    with pytest.raises(InvalidRequest, match="lists 2 of its 4 episodes: meta/episodes/.*/file-002.parquet is missing"
                       ) as said:
        lerobot_join.joined(demos, tmp_path / "kept", files=names)
    assert "copy it again" in said.value.hint and not (tmp_path / "kept/dataset").exists()


@pytest.mark.parametrize("where", ["in its own file", "in a file of its own"])
def test_red_an_episode_that_is_listed_twice_is_refused(tmp_path, where):
    """The two may say different things of it, and one of them was joined."""
    demos = record(tmp_path / "demos", episodes=3)
    last = demos / "meta/episodes/chunk-000/file-002.parquet"
    if where == "in its own file":
        pq.write_table(pa.concat_tables([pq.read_table(last)] * 2), last)
    else:
        shutil.copyfile(last, last.with_name("file-003.parquet"))
    with pytest.raises(InvalidRequest, match="demos lists episode 2 twice"):
        lerobot_join.joined(demos, tmp_path / "kept")
    assert not (tmp_path / "kept/dataset").exists()


LAST = "meta/episodes/chunk-000/file-003.parquet"


@pytest.mark.parametrize("its", ["all of its files", "its videos", "one file"])
def test_red_an_episode_that_is_not_listed_is_never_left_out(tmp_path, its):
    """Its meta/info.json counts none more than are listed. The power may have gone as it was saved, or it is whole
    where it was recorded and was copied in part: nothing here tells the two apart."""
    demos = recorded_after(record(tmp_path / "demos", episodes=3), begins=3)
    (demos / LAST).unlink()
    for name in sorted(name for name in there(demos) if "file-003" in name)[{"a": 3, "i": 1, "o": 2}[its[0]]:]:
        (demos / name).unlink()
    if its == "its videos":
        (demos / "data/chunk-000/file-003.parquet").unlink()
        shutil.copyfile(demos / f"videos/{CAMERAS[1]}/chunk-000/file-002.mp4",
                        demos / f"videos/{CAMERAS[1]}/chunk-000/file-003.mp4")
    before = there(demos)
    with pytest.raises(InvalidRequest, match=f"lists 3 episodes, and .*file-003.* of none of them: {LAST} is missing"
                       ) as said:
        lerobot_join.joined(demos, tmp_path / "kept")
    assert said.value.hint.startswith(f"copy {LAST} again from where it was recorded")
    assert there(demos) == before and not (tmp_path / "kept/dataset").exists()


@pytest.mark.parametrize("gone", ["its list is not among those named", "two lists were not copied", "another camera"])
def test_red_files_of_an_episode_that_is_not_listed_are_refused(tmp_path, gone):
    demos = record(tmp_path / "demos", episodes=3)
    info = (demos / "meta/info.json").read_bytes()
    if gone == "another camera":
        shutil.copytree(demos / f"videos/{CAMERAS[0]}", demos / "videos/observation.images.third")
        names = None
    else:
        record(demos, episodes=1 if gone.startswith("its") else 2, begins=3)
        (demos / "meta/info.json").write_bytes(info)
        lists = {f"meta/episodes/chunk-000/file-{n:03d}.parquet" for n in (3, 4)}
        names = {*there(demos)} - lists
    with pytest.raises(InvalidRequest, match="lists 3 episodes, and .*/chunk-000/file-00[034].* is of none"):
        lerobot_join.joined(demos, tmp_path / "kept", files=names)
    assert not (tmp_path / "kept/dataset").exists()


@pytest.mark.parametrize("said", [{"total_episodes": 1, "total_frames": 4}, {"total_episodes": None},
                                  {"total_frames": 16}, {"total_episodes": 2, "total_frames": 8}])
def test_red_one_whose_count_is_of_other_episodes_than_are_listed_is_refused(tmp_path, said):
    """A power cut leaves it one behind and no more: any other is of another copy, and there may have been more."""
    demos = record(tmp_path / "demos", episodes=3)
    info = json.loads((demos / "meta/info.json").read_text())
    (demos / "meta/info.json").write_text(json.dumps({**info, **said}))
    with pytest.raises(InvalidRequest, match="counts .* and its meta/episodes lists 3 of 15"):
        lerobot_join.joined(demos, tmp_path / "kept")


def test_red_one_whose_statistics_are_of_more_frames_than_are_listed_is_refused(tmp_path):
    """All that is left of an episode of which nothing else was copied, where its meta/info.json is of before it."""
    demos = recorded_after(record(tmp_path / "demos", episodes=3), of=("info",), begins=3)
    for name in [name for name in there(demos) if "file-003" in name]:
        (demos / name).unlink()
    with pytest.raises(InvalidRequest, match="meta/stats.json is of 19 frames, and its meta/episodes lists 15"):
        lerobot_join.joined(demos, tmp_path / "kept")


@pytest.mark.parametrize("what", ["numbers", "pictures"])
def test_red_frames_no_listed_episode_has_are_refused(tmp_path, what):
    """In a file that one has: they were passed over."""
    demos = record(tmp_path / "demos", episodes=3)
    if what == "numbers":
        path = demos / "data/chunk-000/file-001.parquet"
        its = pq.read_table(path)
        other = its.set_column(its.schema.get_field_index("episode_index"), "episode_index", pa.array([7] * 5))
        pq.write_table(pa.concat_tables([its, other]), path)
    else:
        path = demos / f"videos/{CAMERAS[0]}/chunk-000/file-001.mp4"
        shutil.copyfile(path.with_name("file-002.mp4"), path)
    with pytest.raises(InvalidRequest, match=rf"file-001\.\w+ holds {10 if what == 'numbers' else 6} frames, and the "
                                             "episodes listed in it have 5"):
        lerobot_join.joined(demos, tmp_path / "kept")


@pytest.mark.parametrize("was", ["whole till then", "past what the wider type holds"])
def test_red_no_number_changes_with_its_column_s_type(tmp_path, was):
    """The power went before meta/info.json said that a column is of a wider type: 0.5 was made 0. And a whole number
    past 2**53 was made the next one a float64 has."""
    demos = record(tmp_path / "demos", episodes=4)
    if was == "whole till then":
        recorded_after(demos, begins=4)
        assert rows(demos)["observation.gripper"][-1] == 0.5
    else:
        record(demos, episodes=1, begins=4)
        path = demos / "data/chunk-000/file-001.parquet"
        its = pq.read_table(path)
        pq.write_table(its.set_column(its.schema.get_field_index("observation.gripper"), "observation.gripper",
                                      pa.array([2 ** 53 + 1] * its.num_rows)), path)
    with pytest.raises((InvalidRequest, pa.ArrowInvalid), match="gripper is of double.*int64|9007199254740993"):
        lerobot_join.joined(demos, tmp_path / "kept")


def test_red_what_one_episode_s_list_says_and_the_first_s_does_not_is_not_dropped(tmp_path):
    demos = record(tmp_path / "demos", episodes=3)
    path = demos / "meta/episodes/chunk-000/file-002.parquet"
    pq.write_table(pq.read_table(path).append_column("operator", pa.array(["ann"])), path)
    with pytest.raises(InvalidRequest, match="says operator of episode 2 and not of those before it"):
        lerobot_join.joined(demos, tmp_path / "kept")


def test_red_no_file_is_read_that_is_not_among_those_named(tmp_path):
    """What is put was looked through before: a link out of the folder is left out, and so is what it points to."""
    demos = record(tmp_path / "demos", episodes=4)
    names = {*there(demos)}
    outside = record(tmp_path / "outside", episodes=5)
    its = "meta/episodes/chunk-000/file-004.parquet"
    (demos / its).symlink_to(outside / its)
    out = lerobot_join.joined(demos, tmp_path / "kept", files=names)
    assert [row["episode_index"] for row in listed(out)] == [0, 1, 2, 3]
    with pytest.raises(InvalidRequest, match="file-001.mp4 is .* not among the files"):
        lerobot_join.joined(demos, tmp_path / "kept",
                            files={name for name in names if not name.endswith("front/chunk-000/file-001.mp4")})


def test_a_column_that_is_of_a_wider_type_since_changes_the_numbers_and_no_full_video(tmp_path, monkeypatch):
    """What is sent again of a dataset put before: every file of numbers, which are of one type, and of the videos only
    what is new."""
    monkeypatch.setattr(lerobot_join, "_FILE_BYTES", 1)
    demos = record(tmp_path / "demos", episodes=4)                                  # the gripper whole until the fifth
    before = there(lerobot_join.joined(demos, tmp_path / "before"))
    record(demos, episodes=1, begins=4)
    after = there(lerobot_join.joined(demos, tmp_path / "after"))
    changed = {name for name, (held, _) in before.items() if after[name][0] != held and not name.startswith("meta/")}
    assert changed == {f"data/chunk-000/file-{n:03d}.parquet" for n in range(4)}


def test_a_training_begun_on_the_files_as_recorded_is_not_gone_on_with_on_the_joined_ones(tmp_path):
    """It says so, and what it learned stays: never one from the beginning without a word."""
    torch = pytest.importorskip("torch")
    from sequence_ai.engine import train

    class Policy:
        def __init__(self):
            self.model = torch.nn.Linear(2, 4)

        def loss(self, obs, actions):
            return (self.model(torch.as_tensor(obs["joints"])).reshape(-1, 2, 2) - actions).square().mean()

        def optimizer(self, params):
            return torch.optim.SGD(params, lr=1e-3)

    class Stops(Episodes):
        def __getitem__(self, i):
            self.read = getattr(self, "read", 0) + 1
            if self.read == 9:
                os.kill(os.getpid(), signal.SIGTERM)
            return super().__getitem__(i)

    demos, run = record(tmp_path / "demos"), tmp_path / "run"
    how = {"out": run, "loss": "loss", "optimizer": "optimizer", "steps": 6, "batch_size": 2, "threads": 0}
    with pytest.raises(train.Stopped):
        train.run(Policy(), Stops(demos, hz=10, horizon=2), **how)
    held = (run / train.CHECKPOINT).read_bytes()
    joined = lerobot_join.joined(demos, tmp_path / "kept")
    with pytest.raises(InvalidRequest, match="holds a run that differs in .*--dataset.* name another folder with --ou"):
        train.run(Policy(), Episodes(joined, hz=10, horizon=2), **how)
    assert (run / train.CHECKPOINT).read_bytes() == held
    train.run(Policy(), Episodes(demos, hz=10, horizon=2), **how)                       # and on its own it goes on


def test_a_disk_without_room_for_them_is_said_before_any_is_joined(tmp_path, monkeypatch):
    demos = record(tmp_path / "demos")
    full = shutil.disk_usage(tmp_path)._replace(free=10)
    monkeypatch.setattr(lerobot_join.shutil, "disk_usage", lambda _path: full)
    with pytest.raises(lerobot_join.NoRoom, match=r"needs 0\.0 GB on the disk .* which has 0\.0 GB left") as said:
        lerobot_join.joined(demos, tmp_path / "kept")
    assert said.value.needs > said.value.free == 10
    assert not list((tmp_path / "kept").rglob("*.mp4"))


def encoded_again(path, **options):
    """A video of the same pictures, as another program encodes them."""
    with av.open(str(path)) as held:
        frames = [frame.to_ndarray(format="rgb24") for frame in held.decode(video=0)]
    with av.open(str(path), "w", format="mp4") as sink:
        stream = sink.add_stream("libx264", rate=10, options=options)
        stream.codec_context.height, stream.codec_context.width = frames[0].shape[:2]
        stream.codec_context.pix_fmt = "yuv420p"
        for frame in frames:
            sink.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        sink.mux(stream.encode())


def test_a_video_encoded_another_way_than_those_before_it_begins_a_file_of_its_own(tmp_path):
    """A robot's own camera sends its video as it encodes it; another one, or one set up anew, does it another way."""
    demos = record(tmp_path / "demos", episodes=4)
    encoded_again(demos / "videos/observation.images.wrist/chunk-000/file-002.mp4", bf="0", g="2",
                  **{"x264-params": "cabac=0"})
    out = lerobot_join.joined(demos, tmp_path / "kept")
    assert len(list((out / "videos/observation.images.wrist").rglob("*.mp4"))) == 3
    same(demos, out)


def test_red_a_video_whose_frames_are_kept_in_another_order_than_shown_is_refused(tmp_path):
    """As ffmpeg writes one unless told not to: its packets, numbered as they came, showed them out of order."""
    demos = record(tmp_path / "demos", episodes=3)
    path = demos / "videos/observation.images.front/chunk-000/file-002.mp4"
    encoded_again(path, bf="2", **{"x264-params": "b-adapt=0:scenecut=0"})
    with av.open(str(path)) as held:
        shown = [packet.pts for packet in held.demux(video=0) if packet.pts is not None]
    assert shown != sorted(shown) and check(demos).wrong == []
    with pytest.raises(InvalidRequest, match="file-002.mp4 does not hold a picture for each step, in their order"):
        lerobot_join.joined(demos, tmp_path / "kept")


def test_red_an_episode_that_begins_between_two_keyframes_is_refused(tmp_path, monkeypatch):
    """Of many in a file: alone in one, nothing decodes its first pictures."""
    demos = lerobot_join.joined(record(tmp_path / "demos", episodes=3), tmp_path / "once")
    same(demos, lerobot_join.joined(demos, tmp_path / "twice"))
    encoded_again(demos / "videos/observation.images.front/chunk-000/file-000.mp4", bf="0", g="250", sc_threshold="0")
    monkeypatch.setattr(lerobot_join, "_FILE_BYTES", 1)
    with pytest.raises(InvalidRequest, match="file-000.mp4 does not hold a picture for each step"):
        lerobot_join.joined(demos, tmp_path / "kept")


def test_red_a_video_cut_short_in_its_last_picture_is_refused(tmp_path):
    """Its beginning says how many pictures it has, and each is there but for the end of the last one."""
    demos = record(tmp_path / "demos", episodes=3)
    path = demos / "videos/observation.images.front/chunk-000/file-001.mp4"
    path.write_bytes(path.read_bytes()[:-5])
    with pytest.raises(InvalidRequest, match="file-001.mp4 does not hold a picture for each step"):
        lerobot_join.joined(demos, tmp_path / "kept")


def test_a_disk_that_fills_up_half_way_is_said_so_and_nothing_is_kept(tmp_path, monkeypatch):
    demos, really = record(tmp_path / "demos", episodes=3), lerobot_join._Lot.add

    def add(self, source, number):
        if number == 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        really(self, source, number)

    monkeypatch.setattr(lerobot_join, "_FILE_BYTES", 1)
    monkeypatch.setattr(lerobot_join._Lot, "add", add)
    with pytest.raises(lerobot_join.NoRoom):
        lerobot_join.joined(demos, tmp_path / "kept")
    assert not (tmp_path / "kept/dataset").exists()


def test_red_a_file_that_came_out_short_is_not_kept(tmp_path, monkeypatch):
    demos, really = record(tmp_path / "demos", episodes=3), lerobot_join._Copied.close

    def close(self):
        really(self)
        shutil.copyfile(demos / "videos/observation.images.front/chunk-000/file-000.mp4", self.path)

    monkeypatch.setattr(lerobot_join._Copied, "close", close)
    with pytest.raises(InvalidRequest, match="holds 4 of the 15 frames that were written to it"):
        lerobot_join.joined(demos, tmp_path / "kept")
