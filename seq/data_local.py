

"""
`sequence data show` and `sequence data label`: what a LeRobot dataset holds, and its episodes labelled a success or a
failure, on this machine - as `sequence train` reads them both.

In one sentence: a dataset's folder, or an hf:// one downloaded -> engine.lerobot_check reads all of it but its pictures
(and engine.wrists a few, where a robot has two arms) -> what it holds, and by its number each episode that cannot be
trained on or is worth a look (data_show) -> an episode's label is `success` in the dataset's own list of its episodes,
and that value alone is what data_label writes.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from seq.train_local import called, dataset_dir
from sequence_ai._core.printable import shell_word
from sequence_ai.errors import InvalidRequest

__all__ = ["data_label", "data_show", "episodes_named", "left_out_lines", "shown_lines", "still_lines"]

_LINES = 10


def data_show(folder: str | os.PathLike, *, say: Callable[[str], Any] = print) -> dict:
    """What a LeRobot dataset holds, as `sequence data show` prints it: how many `episodes`, `frames` and `seconds` at
    what `fps`, the `cameras` ({name: [height, width]}) and the `numbers` of a frame ({name: shape}, but for those that
    observation.state holds too), what of a frame no policy is handed (`unread`, {name: why}), how many episodes
    `succeeded`, `failed` or are `unlabelled`, how many are of each of the `tasks`, and how many begin with the robot
    standing still for half a second or more (`idle_start`: how many `episodes`, and for how many `seconds` the middle
    one of them).

    `wrong` and `suspicious` list [{"episode", "file", "why"}]: the episodes that cannot be trained on, which
    `sequence train` leaves out, and those worth a look, which it does not. An "episode" of None is all of them: of a
    robot with two arms, that the cameras on its wrists look swapped.
    `folder`: a folder here, or hf://org/name, which is downloaded."""
    from sequence_ai.base.contract.robot_io import recorded_sizes
    from sequence_ai.engine.lerobot_check import action_of, check, names_of, observed, read_capture
    from sequence_ai.engine.wrists import swapped

    here = dataset_dir(folder, say=say)
    with called(folder, here):
        found = check(here)
    look = swapped(found)
    wrists = [{"episode": None, "file": "", "why": swapped_said(look)}] if look else []
    labels = list(found.success.values())
    frames, features = sum(found.frames.values()), found.info["features"]
    parts = names_of(features.get("observation.state") or {})
    action, seen = action_of(features), observed(features)
    held = {k: f for k, f in features.items() if k == action or k in seen and k not in found.unread and
            not any(f"{name}.".startswith(k.removeprefix("observation.") + ".") for name in parts)}
    sizes = {k: _size(f) for k, f in held.items() if f["dtype"] in ("video", "image")}
    sizes.update((k, size) for k, size in recorded_sizes(features, read_capture(here)).items() if k in sizes)
    of_task = [found.tasks.get(t, f"task {t}") for n in found.episode_tasks for t in found.tasks_of(n)]
    return {"folder": os.fspath(folder), "version": found.info["codebase_version"], "episodes": len(found.frames),
            "frames": frames, "seconds": round(frames / found.info["fps"], 3), "fps": found.info["fps"],
            "cameras": {k: list(size) for k, size in sizes.items()},
            "numbers": {k: list(f["shape"]) for k, f in held.items() if k not in sizes}, "unread": found.unread,
            "succeeded": labels.count(True), "failed": labels.count(False), "unlabelled": labels.count(None),
            "tasks": {t: of_task.count(t) for t in dict.fromkeys(of_task)},
            "idle_start": found.idle_start(),
            "wrong": found.wrong,
            "suspicious": wrists + found.suspicious}


def data_label(folder: str | os.PathLike, episodes: Iterable[int], *, success: bool) -> dict:
    """Label `episodes`, by their numbers, of a LeRobot dataset here: a success, or with success=False a failure, as
    `sequence data label` does. Each episode's label as the dataset then has it: {episode: True, False, or None for
    none}.

    The label is `success` in the dataset's list of its episodes (meta/episodes): no other value of it is changed, and
    a file is written whole beside itself before it takes its place. InvalidRequest, with nothing written, for an
    episode the dataset does not have."""
    from sequence_ai.engine.lerobot_check import _LABELS, _WON, _label, _said_of, check, listed, read_info

    if os.fspath(folder).startswith("hf://"):
        raise InvalidRequest(f"{folder} is not on this machine: download it, and label its folder")
    if not isinstance(success, bool):
        raise InvalidRequest(f"success={success!r}: a label is True or False")
    here = dataset_dir(folder)
    info, files = read_info(here), listed(here)
    was = {int(row["episode_index"]): _said_of(row) for rows in files.values() for row in rows}
    chosen = set()
    for n in episodes:
        if n not in was:
            raise InvalidRequest(f"{folder} has no episode {n}: it has {_ranges(was)}")
        chosen.add(int(n))
    labels = {}
    for n, value in was.items():
        try:
            labels[n] = success if n in chosen else _label(value)
        except ValueError as exc:
            raise InvalidRequest(f"{folder}: episode {n}'s success is {exc} in meta/episodes: {_LABELS}") from None
    if all(value is None for value in was.values()) and any(column in info["features"] for column in _WON):

        labels = {**check(here).success, **{n: success for n in chosen}}
    for path, rows in files.items():
        (_label_lines if path.suffix == ".jsonl" else _label_table)(path, rows, labels)
    return {n: labels[n] for n in sorted(was)}


def episodes_named(words: Sequence[str]) -> Iterable[int]:
    """The numbers that a command's `3 7 12-20` names, one after another. InvalidRequest for a word that names none."""
    for word in words:
        first, dash, last = word.partition("-")
        if not first.isdecimal() or dash and not last.isdecimal() or int(last or first) < int(first):
            raise InvalidRequest(f"{word!r} names no episode: write their numbers, and ranges of them: 3 7 12-20")
        yield from range(int(first), int(last or first) + 1)


def shown_lines(shown: Mapping) -> list:
    """What data_show returns, in the lines `sequence data show` prints."""
    from sequence_ai.act.waits import _span
    from sequence_ai.engine.lerobot_check import idle_said, says_nothing

    start = idle_said(shown["idle_start"], shown["episodes"])
    numbers = {k: "x".join(map(str, shape)) for k, shape in shown["numbers"].items()}
    counts = (("succeeded", "succeeded"), ("failed", "failed"), ("unlabelled", "not labelled"))
    of_task: Counter = Counter()
    for task, n in shown["tasks"].items():
        of_task["none said" if says_nothing(task) else task] += n
    tasks = [f"{task} ({n:,})" for task, n in of_task.most_common()]
    lines = [f"{shown['folder']}: LeRobot {shown['version']}, {shown['episodes']:,} episodes, {shown['frames']:,} "
             f"frames, {_span(shown['seconds'])} at {shown['fps']:g} frames a second",
             "  cameras: " + (", ".join(f"{k} {h}x{w}" for k, (h, w) in shown["cameras"].items()) or "none"),
             "  numbers: " + (", ".join(f"{k} {n}" for k, n in numbers.items()) or "none"),
             *(f"  not read: {k} ({why})" for k, why in shown["unread"].items()),
             "  labels: " + ", ".join(f"{shown[k]:,} {said}" for k, said in counts if shown[k]),
             *[f"  start: {start}"] * bool(start),
             "  tasks: " + ", ".join(tasks[:_LINES])
             + (f", and {len(tasks) - _LINES:,} more" if len(tasks) > _LINES else "")]
    more = "sequence --json data show says why of each"
    for head, key in (("cannot be trained on:", "wrong"), ("worth a look:", "suspicious")):
        if shown[key]:
            lines += [head, *_listed([(each["episode"], f"{each['why']} ({each['file']})" if each["file"] else
                                       each["why"]) for each in shown[key]], more)]
    return lines


def swapped_said(wrists: Mapping) -> str:
    """What engine.wrists.swapped() tells of a dataset's two wrist cameras, in words: how it shows, and what to do."""
    left, right, moves = wrists["left"], wrists["right"], wrists["seen"][0]["moves"]
    when = [f"episode {each['episode']} at {int(each['from']) // 60}:{int(each['from']) % 60:02d}"
            for each in wrists["seen"] if each["moves"] == moves]
    typed = f"--camera {shell_word(f'{left}={right}')} --camera {shell_word(f'{right}={left}')}"
    return (f"{left} and {right} look swapped: when only the robot's own {moves} arm moves, "
            f"{right if moves == 'left' else left} moves with it ({', '.join(when)}). If they are, train with "
            f"{typed}, and have your robot send them as that training says when it starts")


def column_lines(dataset: Any, data: Any, *, arm: bool = False, handed: Iterable[str] = ()) -> list:
    """What `sequence train` says of the columns of `dataset`, which `data` (engine.lerobot.Episodes) read: each that is
    not read, and, where none is named observation., what is taken for what its robot saw. An `arm` is handed every
    column by its name, whatever it is taken for, and the policy's loss those of its arguments `handed`."""
    from sequence_ai.engine.lerobot_check import columns_named, passed_by

    features = data.info["features"]
    others, seen = passed_by(features), [*data.cameras, *data.numbers, *data.maps]
    own = {column for name in handed for column in columns_named(features, name)}
    lines = [f"{dataset}: {column} is not read: {why}" for column, why in data.unread.items()
             if not (arm and column in others) and column not in own]
    if arm or not seen or any(k.startswith("observation.") for k in features):
        return lines
    more = [f"{len(seen) - _LINES:,} more"] * (len(seen) > _LINES)
    return [f"{dataset} names no column observation.: what its robot saw is taken to be "
            f"{', '.join([*seen[:_LINES], *more])}", *lines]


def left_out_lines(dataset: Any, data: Any) -> list:
    """What `sequence train` says of the episodes it leaves out of `dataset`, which `data` (engine.lerobot.Episodes)
    read."""
    if not data.left_out:
        return []
    return [f"{dataset}: left out {len(data.left_out):,} of its {data.episodes + len(data.left_out):,} episodes, which "
            "cannot be trained on:", *_listed(list(data.left_out.items()), f"sequence data show {shell_word(dataset)}")]


def still_lines(dataset: Any, data: Any) -> list:
    """What `sequence train` says of the episodes it learns from of `dataset`, which `data` (engine.lerobot.Episodes)
    read, though a joint's reading never changes in them while it is told to move."""
    lines = [f"{dataset}: {each['why']}" for each in data.still if each["episode"] is None]
    some = sorted((each["episode"], each["why"]) for each in data.still if each["episode"] is not None)
    if some:
        lines += [f"{dataset}: a joint's reading never changes in {len(dict(some)):,} of its "
                  f"{data.episodes + len(data.left_out):,} episodes. To leave one out, label it a failure with "
                  "`sequence data label`:", *_listed(some, f"sequence data show {shell_word(dataset)}")]
    return lines


def _listed(said: list, more: str) -> list:
    """A line for each of the first (an episode, why), and one for the others, which `more` says of too."""
    lines = [f"  {why}" if n is None else f"  episode {n}: {why}" for n, why in said[:_LINES]]
    others = dict.fromkeys(n for n, _ in said[_LINES:] if n is not None)
    return [*lines, f"  and {len(others):,} more: {_ranges(others)} ({more})"] if others else lines


def _ranges(numbers: Iterable[int]) -> str:
    """Episodes by their numbers, some of them for many: 3, 7, 12-20."""
    from sequence_ai.engine.lerobot_check import _named

    said, others = _named(numbers, _LINES)
    return ", ".join(said) + " ..." * bool(others)


def _size(feature: Mapping) -> tuple:
    """(height, width) of a camera, by what its dataset says of it: 0 for what it does not say."""
    shape, names = feature.get("shape") or (), [str(n).lower() for n in feature.get("names") or ()]
    colours = len(shape) == 3 and shape[0] in (1, 3) and shape[2] not in (1, 3)
    first = names[0].startswith("channel") if names else colours
    return tuple(int(n) for n in (*shape[1 if first else 0:], 0, 0)[:2])



def _changed(rows: list, labels: Mapping) -> dict:
    """{a row's place among `rows`: the label it is to have}, of each whose own is another."""
    from sequence_ai.engine.lerobot_check import _label

    out = {}
    for i, row in enumerate(rows):
        try:
            same = _label(row.get("success")) is labels[int(row["episode_index"])]
        except ValueError:
            same = False
        if not same:
            out[i] = labels[int(row["episode_index"])]
    return out


def _label_lines(path: Path, rows: list, labels: Mapping) -> None:
    """LeRobot v2.1's list, a line of JSON an episode: the lines of the episodes labelled, as the others are written."""
    changed = _changed(rows, labels)
    if not changed:
        return
    lines, i = path.read_bytes().splitlines(keepends=True), -1
    for at, line in enumerate(lines):
        if not line.strip():
            continue
        i += 1
        if i in changed:
            styles = [{"ensure_ascii": a, "separators": s} for a in (False, True) for s in (None, (",", ":"))]
            style = next((s for s in styles if json.dumps(rows[i], **s).encode() == line.strip()), styles[0])
            lines[at] = json.dumps({**rows[i], "success": changed[i]}, **style).encode() + line[len(line.rstrip()):]
    _put_in_place(path, lambda part: part.write_bytes(b"".join(lines)))


def _label_table(path: Path, rows: list, labels: Mapping) -> None:
    """A file of LeRobot v3.0's list, a table with a row an episode. The column is in every file once it is in one, as
    LeRobot reads them together."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    changed = _changed(rows, labels)
    if not changed and all("success" in row for row in rows):
        return
    file = pq.ParquetFile(path)
    schema, there = file.schema_arrow, "success" in file.schema_arrow.names
    kind = schema.field("success").type if there else pa.bool_()
    if not (pa.types.is_boolean(kind) or pa.types.is_integer(kind) or pa.types.is_floating(kind)):
        kind = pa.bool_()
    said = dict(schema.metadata or {})
    if b"huggingface" in said:
        own = json.loads(said[b"huggingface"])
        own.get("info", {}).get("features", {})["success"] = {"dtype": str(kind), "_type": "Value"}
        said[b"huggingface"] = json.dumps(own).encode()
    field = pa.field("success", kind)
    schema = (schema.set(schema.get_field_index("success"), field) if there else schema.append(field)
              ).with_metadata(said)
    values = [labels[int(row["episode_index"])] for row in rows]
    column = pa.array([v if v is None or pa.types.is_boolean(kind) else int(v) for v in values], kind)

    def write(part: Path) -> None:
        at, packed = 0, file.metadata.row_group(0).column(0).compression
        with pq.ParquetWriter(part, schema, compression="none" if packed == "UNCOMPRESSED" else packed) as out:
            for group in map(file.read_row_group, range(file.num_row_groups)):
                own = column.slice(at, group.num_rows)
                group = group.set_column(group.column_names.index("success"), field, own) if there else \
                    group.append_column(field, own)
                out.write_table(group.replace_schema_metadata(said))
                at += group.num_rows

    _put_in_place(path, write)


def _put_in_place(path: Path, write: Callable[[Path], Any]) -> None:
    """A file written again: whole and on the disk beside itself, and then in its own place."""
    from sequence_ai.engine.lerobot_writer import _to_disk

    part = path.with_name(f"{path.name}.part")
    try:
        write(part)
        _to_disk(part)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
