

"""
What a LeRobot dataset holds, in the form that is kept beside its files where it is stored: what is said of the whole,
and its episodes a page at a time, each with the seconds of the videos it is in. `sequence volume put` sends both.

In one sentence: a folder that says it is a LeRobot dataset (is_lerobot) -> engine.lerobot_check reads it -> whole()
counts it, its cameras, its labels and what is wrong of it, recorded() says which policies it was recorded with, ran()
how each training's weights did on the robot, wrists() whether its two wrist cameras have each other's name, and pages()
lists its episodes, broken ones among them.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import re
from collections.abc import Callable, Collection, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from seq.data_local import _size
from sequence_ai._core.printable import shell_word
from sequence_ai.base.contract.volumes import parse_vol
from sequence_ai.errors import InvalidRequest

if TYPE_CHECKING:
    from sequence_ai.engine.lerobot_check import Found

__all__ = ["is_lerobot", "pages", "ran", "recorded", "rows_late", "whole", "wrists"]

EPISODES_MOST = 200_000
PAGE = 1_000
_PAGE_BYTES = 900_000
_CAMERAS, _PROBLEMS, _POLICIES, _VOLUMES = 16, 100, 50, 50

_NAME, _TASK, _WHAT, _WHOLE = 100, 1_000, 300, 700


def is_lerobot(folder: str | os.PathLike) -> bool:
    """Whether a folder holds a LeRobot dataset, v2.x or v3.x, by its own meta/info.json."""
    try:
        info = json.loads((Path(folder) / "meta" / "info.json").read_text())
        return str(info["codebase_version"]).startswith(("v2.", "v3."))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def whole(found: Found) -> dict:
    """What a dataset that engine.lerobot_check.check() read holds: its form and rate, how many episodes, frames and
    seconds, its robot, its cameras, how many numbers an action and a state are, how many episodes are labelled a
    success or a failure, and what of it is not trained on: the whole of it first, where that is so, then each of its
    episodes that is broken, _PROBLEMS in all, and how many of those there are. InvalidRequest for one of more than EPISODES_MOST."""
    from sequence_ai.engine.lerobot_check import action_of

    listed, features, fps = _episodes(found), found.info["features"], float(found.info["fps"])
    if len(listed) > EPISODES_MOST:
        raise InvalidRequest(f"it holds {len(listed):,} episodes, and {EPISODES_MOST:,} of a dataset at most are "
                             "listed")
    frames, labels = sum(found.frames[n] for n in listed), [found.success.get(n) for n in listed]
    robot = _cut(found.info.get("robot_type") or "", _NAME)
    sizes = {name: _size(features[key]) for key, name in _cameras(found).items()}
    action, state = (None if k not in features or k in found.unread else math.prod(features[k].get("shape") or [1])
                     for k in (action_of(features), "observation.state"))
    refused = _refused(found)
    said = [{"episode": None, "what": _cut(refused, _WHOLE)}] * bool(refused) + [
        {"episode": each["episode"], "what": _cut(f"{each['why']} ({each['file']})" if each["file"] else each["why"],
                                                  _WHAT)}
        for each in found.wrong if each["episode"] is not None and each["episode"] >= 0]
    return {"format": re.match(r"v\d+\.\d+|", found.info["codebase_version"])[0],
            "fps": int(fps) if fps.is_integer() else fps, "episodes": len(listed), "frames": frames,
            "seconds": round(frames / fps, 3), "robot": robot if robot not in ("", "unknown") else None,
            "cameras": [{"name": name, "width": w, "height": h} for name, (h, w) in sizes.items()],
            "action": action or 0, "state": state, "success": labels.count(True), "failed": labels.count(False),
            "problems": said[:_PROBLEMS],
            "broken": len({each["episode"] for each in said} - {None})}


def recorded(found: Found) -> list[dict] | None:
    """Which policies a robot ran as its episodes were recorded, by the name connect(record=) keeps beside each:
    {"policy", "episodes", "failed"}, how many episodes each has and how many of them are labelled a failure. None for a
    dataset that names none, or more than _POLICIES. Apart from whole(), all of which an older client sends as it is."""
    out: dict[str, dict] = {}
    for n in _episodes(found):
        name = _cut(found.said.get(n, {}).get("policy") or "", _NAME)
        if name:
            its = out.setdefault(name, {"policy": name, "episodes": 0, "failed": 0})
            its["episodes"] += 1
            its["failed"] += found.success.get(n) is False
    return list(out.values()) if 0 < len(out) <= _POLICIES else None


def rows_late(found: Found) -> dict | None:
    """The episodes whose action stands a row late and is right one row up, as the check has it; None for none, and of a
    dataset that no training takes."""
    if not found.late_episodes or any(problem["episode"] is None for problem in found.wrong):
        return None
    return {"column": "action", "episodes": sorted(found.late_episodes)}


def ran(found: Found) -> list[dict] | None:
    """How each volume of weights did on a robot, by what connect(record=) keeps beside each episode: {"weights":
    "vol://towels-v3@v1", "episodes", "succeeded", "helped", "failed", "recording"}, how many episodes it answered every
    act of, and of those how many are labelled a success that no person drove a step of, a success that one did, and a
    failure; the others nobody labelled, or nothing says who drove. One that cannot be trained on counts too: the robot
    ran it; and one that is there twice counts once. `recording`, its first run that is told from every other, is the
    same of a folder however often it is put, gone on with or not, under whatever name; None where none is. None for a
    dataset that names no volume, or more than _VOLUMES, or says of no episode who drove it."""

    runs = {found.runs.get(n) or n: n for n in reversed(_episodes(found))}
    listed = sorted(runs.values())
    if not {True, False} & {found.driven.get(n) for n in listed}:
        return None
    recording = next((found.runs[n] for n in listed if found.runs.get(n)), None)
    out: dict[str, dict] = {}
    for n in listed:
        won, hand, said = found.success.get(n), found.driven.get(n), found.said.get(n, {})
        for weights in _volumes(said.get("weights"), said.get("weights_revision")):
            its = out.setdefault(weights, {"weights": weights, "episodes": 0, "succeeded": 0, "helped": 0, "failed": 0,
                                           "recording": recording})
            its["episodes"] += 1
            its["succeeded"] += won is True and hand is False
            its["helped"] += won is True and hand is True
            its["failed"] += won is False
    return list(out.values()) if 0 < len(out) <= _VOLUMES else None


def wrists(found: Found, *, seconds: float = 20.0, bring: Callable[[dict], object] | None = None) -> dict | None:
    """The two wrist cameras of a robot with two arms where they look swapped, by the names whole() gives them, and the
    moments that show it, three at most: {"left": "left_wrist", "right": "right_wrist", "seen": [{"episode": 12,
    "from": 7.1, "to": 9.0, "moves": "left"}]}, from which second of the episode to which its left arm alone moves, and
    the camera named right with it. None where they do not, or it cannot be told: it never fails, nor takes longer than
    `seconds`. `bring`, of a dataset whose videos are not all here: what puts the parts of them there that this reads,
    handed {a video's file: [(from which byte, how many)]}. Apart from whole(), as recorded() is."""
    from sequence_ai.engine.wrists import _CAMERA, swapped

    its = swapped(found, seconds, bring)
    shown = {column.removeprefix(_CAMERA): name for column, name in _cameras(found).items()} if its else {}
    return {**its, **{arm: shown[its[arm]] for arm in ("left", "right")}} if its and {its["left"], its["right"]} <= \
        shown.keys() else None


def _volumes(weights: Any, revisions: Any) -> list[str]:
    """The platform's volumes among the weights that answered an episode, each at the version it was read at where that
    is said: "vol://towels-v3@v1" of "vol://towels-v3" at "v1", and of a policy's in parts, "weights=hf://org/towels,
    trained=vol://towels-v3" at "weights=9f2c..., trained=v1". None of them where either changed on the way, "... then
    ..." (sequence_ai _core/which.row): what a training learned is a volume as it stops, and that volume's next version
    once it has gone on."""
    said = [str(each or "") for each in (weights, revisions)]
    if any(" then " in each for each in said):
        return []
    parts, read = ([part.rpartition("=")[2] for part in each.split(", ")] for each in said)
    names: dict[str, None] = {}
    for part, at in zip(parts, read if len(read) == len(parts) else [""] * len(parts)):
        with contextlib.suppress(ValueError):
            name, pinned = parse_vol(part)
            version = f"v{pinned}" if pinned else at
            names[f"vol://{name}" + (f"@{version}" if re.fullmatch(r"v[0-9]{1,9}", version) else "")] = None
    return list(names)


def _refused(found: Found) -> str:
    """Why a training takes nothing of it (Found.left_out), as it is read where this machine's folder is nobody's; ""
    for one it trains on."""
    try:
        found.left_out()
    except InvalidRequest as exc:
        folder, label = str(found.folder), "sequence data label"
        said = exc.message.replace(f"{label} {shell_word(folder)} ", f"{label} FOLDER ")
        return said.removeprefix(folder).lstrip(": ")
    return ""


def pages(found: Found, files: Collection[str]) -> Iterator[list]:
    """The dataset's episodes, a page after another: of each its number, task, frames, seconds and label (True, False,
    or None for none), and by camera [the file its video is in, from which second of it, to which], where that file is
    among `files`, the ones that are stored. InvalidRequest for more pages than are kept."""
    fps, cameras, page, size, sent = float(found.info["fps"]), _cameras(found), [], 0, 0
    for n in _episodes(found):
        frames, videos = found.frames[n], {}
        for key, name in cameras.items():
            path, begin, end = found.videos.get(n, {}).get(key) or ("", 0.0, None)
            end = begin + frames / fps if end is None else end
            if path in files and 0 <= begin <= end < math.inf:
                videos[name] = [path, round(begin, 6), round(end, 6)]

        tasks = [found.tasks.get(t) for t in found.tasks_of(n)] or found.said.get(n, {}).get("tasks") or ()
        each = {"episode": n, "task": _cut("; ".join(str(t) for t in tasks if t), _TASK) or None, "frames": frames,
                "seconds": round(frames / fps, 3), "success": found.success.get(n), "video": videos}
        held = len(json.dumps(each, ensure_ascii=False).encode()) + 2
        if page and (len(page) == PAGE or size + held > _PAGE_BYTES):
            yield page
            page, size, sent = [], 0, sent + 1
        if (sent + 1) * PAGE > EPISODES_MOST:
            raise InvalidRequest(f"its episodes are more than the {EPISODES_MOST // PAGE} pages that are kept of a "
                                 "dataset")
        page.append(each)
        size += held
    if page:
        yield page


def _episodes(found: Found) -> list:
    """The numbers of its episodes: a row with none is of no episode."""
    return [n for n in sorted(found.frames) if n >= 0]


def _cameras(found: Found) -> dict:
    """{a column of pictures: its camera's name}: observation.images.front is front."""
    from sequence_ai.engine.lerobot_check import observed

    out: dict = {}
    for key, feature in observed(found.info["features"]).items():
        if feature["dtype"] in ("video", "image") and key not in found.unread:
            short = key.removeprefix("observation.").removeprefix("images.")
            name = key if short in ("", *out.values()) else short

            out[key] = _cut(name if len(name) <= _NAME else f"{name[:_NAME - 10]}…{name[-9:]}", _NAME)
    return dict(list(out.items())[:_CAMERAS])


def _cut(text: Any, most: int) -> str:
    """Words of a dataset as they are kept and shown: text alone, and no more of it than `most` letters."""
    text = " ".join(str(text).encode("utf-8", "replace").decode().replace("\0", " ").split())
    return text if len(text) <= most else f"{text[:most - 1]}…"
