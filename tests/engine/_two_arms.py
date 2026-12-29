# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""Datasets of a robot with two arms, for the tests of whose arm each wrist camera is on: a camera on an arm sees a
table go by as its arm moves, and one that stands sees it stay."""
import json

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FPS, HIGH, WIDE = 10, 120, 160
TURNS = ("left", "none", "right", "both")
LEFT, RIGHT, TOP = (f"observation.images.{name}" for name in ("left_wrist", "right_wrist", "top"))
NAMES = [f"{arm}_{joint}.pos" for arm in ("left", "right") for joint in (*(f"joint_{i}" for i in range(6)), "gripper")]


def table(seed):
    """A table with things on it, larger than any camera sees of it."""
    rough = np.random.default_rng(seed).integers(20, 236, (60, 80))
    return np.kron(rough, np.ones((12, 12))).astype(np.uint8)


def turned(turns, seconds=2.0):
    """Which arms move in each frame of an episode: each of `turns` for so many seconds."""
    return [turn for turn in turns for _ in range(round(seconds * FPS))]


def film(path, pictures, codec="libx264"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream(codec, rate=FPS)
        context = stream.codec_context
        context.width, context.height, context.pix_fmt, context.gop_size = WIDE, HIGH, "yuv420p", 6
        for picture in pictures:
            out.mux(stream.encode(av.VideoFrame.from_ndarray(np.stack([picture] * 3, axis=-1), format="rgb24")))
        out.mux(stream.encode())


def recorded(folder, sees, *, version="v3.0", turns=TURNS * 2, episodes=3, names=NAMES, draw=None, codec="libx264"):
    """A dataset of a robot with two arms whose joints go on for as long as each arm moves. `sees`: {a camera: the arm
    it is on, or None for one that stands}, or a list of one for each episode. `draw`: what a camera shows of its part
    of the table, handed that part, the frame's number and which arms move."""
    each_sees, sees = (sees, sees[0]) if isinstance(sees, list) else ([sees] * episodes, sees)
    moves = [turned(turns) for _ in range(episodes)]
    places, rows, commands = {}, [], []
    for e, each in enumerate(moves):
        went = {arm: np.cumsum([turn in (arm, "both") for turn in each]) for arm in ("left", "right")}
        places[e] = {**went, None: np.zeros(len(each), int)}
        states = [[0.05 * went[arm][i] * (1 if k < 6 else 0) for arm in ("left", "right") for k in range(7)]
                  for i in range(len(each))]
        rows.extend(states)
        # A command takes the arm to the next sight, staying within this episode.
        commands.extend(states[1:] + states[-1:])
    episode, lengths = np.repeat(np.arange(episodes), [len(m) for m in moves]), [len(m) for m in moves]
    frame = np.concatenate([np.arange(n) for n in lengths])
    n, kinds = np.arange(len(rows)), {
        "observation.state": ["float32", [14]], "action": ["float32", [14]], "timestamp": ["float32", [1]],
        "frame_index": ["int64", [1]], "episode_index": ["int64", [1]], "index": ["int64", [1]],
        "task_index": ["int64", [1]], **{camera: ["video", [HIGH, WIDE, 3]] for camera in sees}}
    numbers = pa.table({
        "observation.state": pa.array(rows, pa.list_(pa.float32(), 14)),
        "action": pa.array(commands, pa.list_(pa.float32(), 14)), "timestamp": pa.array(frame / FPS, pa.float32()),
        "frame_index": frame, "episode_index": episode, "index": n, "task_index": np.zeros_like(n)})

    def shown(camera, e):
        whole = table(sorted(sees).index(camera))
        for i, at in enumerate(places[e][each_sees[e][camera]]):
            part = whole[100:100 + HIGH, 60 + 7 * at:60 + 7 * at + WIDE]
            yield part if draw is None else draw(part.copy(), i, moves[e][i], camera)

    v3, info = version == "v3.0", {"codebase_version": version, "fps": FPS, "robot_type": "two arms", "features": {
        name: {"dtype": dtype, "shape": shape, "names": names if name in ("observation.state", "action") else None}
        for name, (dtype, shape) in kinds.items()}}
    (folder / "meta").mkdir(parents=True)
    if v3:
        info.update(data_path="data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                    video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")
        starts = np.append(0, np.cumsum(lengths))
        said = [{"episode_index": e, "length": lengths[e], "tasks": ["fold the towel"], "data/chunk_index": 0,
                 "data/file_index": 0, "dataset_from_index": int(starts[e]), "dataset_to_index": int(starts[e + 1]),
                 **{f"videos/{camera}/{k}": v for camera in sees for k, v in (
                     ("chunk_index", 0), ("file_index", 0), ("from_timestamp", starts[e] / FPS),
                     ("to_timestamp", starts[e + 1] / FPS))}} for e in range(episodes)]
        for path, held in (("data/chunk-000/file-000.parquet", numbers),
                           ("meta/episodes/chunk-000/file-000.parquet", pa.Table.from_pylist(said)),
                           ("meta/tasks.parquet", pa.table({"task_index": [0], "task": ["fold the towel"]}))):
            (folder / path).parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(held, folder / path)
        for camera in sees:
            film(folder / f"videos/{camera}/chunk-000/file-000.mp4",
                 (picture for e in range(episodes) for picture in shown(camera, e)), codec)
    else:
        info.update(data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet", chunks_size=1000,
                    video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")
        (folder / "data/chunk-000").mkdir(parents=True)
        for e in range(episodes):
            pq.write_table(numbers.filter(pa.array(episode == e)), folder / f"data/chunk-000/episode_{e:06d}.parquet")
            for camera in sees:
                film(folder / f"videos/chunk-000/{camera}/episode_{e:06d}.mp4", shown(camera, e), codec)
        (folder / "meta/episodes.jsonl").write_text("".join(json.dumps(
            {"episode_index": e, "length": lengths[e], "tasks": ["fold the towel"]}) + "\n" for e in range(episodes)))
        (folder / "meta/tasks.jsonl").write_text('{"task_index": 0, "task": "fold the towel"}\n')
    (folder / "meta/info.json").write_text(json.dumps(info))
    return folder


def on(left, right):
    """The arm each camera is on, by its column; None, the table."""
    return dict(zip((TOP, LEFT, RIGHT), (None, left, right)))


RIGHT_WAY, WRONG_WAY = on("left", "right"), on("right", "left")
