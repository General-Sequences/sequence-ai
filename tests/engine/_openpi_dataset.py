# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""Two episodes as openpi's scripts write them: its examples/droid/convert_droid_data_to_lerobot.py and
examples/libero/convert_libero_data_to_lerobot.py at 215abfb, with every column's name, dtype and shape as they give
them, in the files that the LeRobot openpi pins (0cf8648) keeps them in, v2.1's, or in v3.0's."""
import json
import zlib
from io import BytesIO

import numpy as np

LENGTHS = (6, 5)
TOTAL = sum(LENGTHS)
TASKS = ("put the marker in the cup", "close the drawer")


def _picture(height, width):
    return {"dtype": "image", "shape": [height, width, 3], "names": ["height", "width", "channel"]}


def _numbers(name, n):
    return {"dtype": "float32", "shape": [n], "names": [name]}


# {a script: (its frames a second, its columns)}
WRITES = {
    "droid": (15, {**{name: _picture(180, 320)
                      for name in ("exterior_image_1_left", "exterior_image_2_left", "wrist_image_left")},
                   "joint_position": _numbers("joint_position", 7),
                   "gripper_position": _numbers("gripper_position", 1), "actions": _numbers("actions", 8)}),
    "libero": (10, {"image": _picture(256, 256), "wrist_image": _picture(256, 256), "state": _numbers("state", 8),
                    "actions": _numbers("actions", 7)})}


def value(name, shape, i):
    """Frame i's value of the column `name`: a picture of one shade, or numbers from 0 to 1, no two frames' alike."""
    own = zlib.crc32(name.encode()) % 50
    if len(shape) == 3:
        return np.full(shape, own + 18 * i, np.uint8)
    return ((own + 9 * i + np.arange(shape[0])) / 160).astype(np.float32)


def written(folder, script, version="v2.1", more=None):
    """What `script` writes, in `folder`. `more`: {a column beside its own: (its dtype, a value a frame)}."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    fps, own = WRITES[script]
    episode = np.repeat(np.arange(len(LENGTHS)), LENGTHS)
    starts = np.cumsum([0, *LENGTHS])
    frame = np.arange(TOTAL) - starts[episode]

    def png(name, shape, i):
        out = BytesIO()
        Image.fromarray(value(name, shape, i)).save(out, format="PNG")
        return {"bytes": out.getvalue(), "path": f"frame_{frame[i]:06d}.png"}

    columns = {}
    for name, feature in own.items():
        shape = feature["shape"]
        if feature["dtype"] == "image":
            columns[name] = pa.array([png(name, shape, i) for i in range(TOTAL)])
        elif shape == [1]:                                                      # LeRobot keeps one number as no list
            columns[name] = pa.array([value(name, shape, i)[0] for i in range(TOTAL)], pa.float32())
        else:
            columns[name] = pa.array([value(name, shape, i) for i in range(TOTAL)], pa.list_(pa.float32(), shape[0]))
    columns.update({name: pa.array(values) for name, (_, values) in (more or {}).items()})
    columns.update({"timestamp": pa.array((frame / fps).astype(np.float32)), "frame_index": pa.array(frame),
                    "episode_index": pa.array(episode), "index": pa.array(np.arange(TOTAL)),
                    "task_index": pa.array(episode)})
    features = {**own, **{name: {"dtype": dtype, "shape": [1], "names": None} for name, (dtype, _) in
                          (more or {}).items()},
                "timestamp": {"dtype": "float32", "shape": [1], "names": None},
                **{name: {"dtype": "int64", "shape": [1], "names": None}
                   for name in ("frame_index", "episode_index", "index", "task_index")}}
    table, meta = pa.table(columns), folder / "meta"
    listed = [{"episode_index": e, "tasks": [TASKS[e]], "length": n} for e, n in enumerate(LENGTHS)]
    (folder / "data/chunk-000").mkdir(parents=True)
    meta.mkdir()
    if version == "v2.1":
        for e, (first, n) in enumerate(zip(starts, LENGTHS)):
            pq.write_table(table.slice(first, n), folder / f"data/chunk-000/episode_{e:06d}.parquet")
        (meta / "episodes.jsonl").write_text("".join(json.dumps(each) + "\n" for each in listed))
        (meta / "tasks.jsonl").write_text("".join(json.dumps({"task_index": n, "task": task}) + "\n"
                                                  for n, task in enumerate(TASKS)))
    else:
        pq.write_table(table, folder / "data/chunk-000/file-000.parquet")
        (meta / "episodes/chunk-000").mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(listed), meta / "episodes/chunk-000/file-000.parquet")
        pq.write_table(pa.table({"task_index": [0, 1], "task": list(TASKS)}), meta / "tasks.parquet")
    (meta / "info.json").write_text(json.dumps({
        "codebase_version": version, "robot_type": "panda", "total_episodes": len(LENGTHS), "total_frames": TOTAL,
        "chunks_size": 1000, "fps": fps, "features": features,
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"}))
    return folder
