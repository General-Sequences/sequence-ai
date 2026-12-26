

"""
What a LeRobot dataset holds, in the form that is kept beside its files where it is stored: what is said of the whole,
and its episodes a page at a time, each with the seconds of the videos it is in. `sequence volume put` sends both.

In one sentence: a folder that says it is a LeRobot dataset (is_lerobot) -> engine.lerobot_check reads it -> whole()
counts it, its cameras, its labels and what is wrong of it, and pages() lists its episodes, broken ones among them.
"""
from __future__ import annotations

import json
import math
import os
import re
import shlex
from collections.abc import Collection, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from seq.data_local import _size
from sequence_ai.errors import InvalidRequest

if TYPE_CHECKING:
    from sequence_ai.engine.lerobot_check import Found

__all__ = ["is_lerobot", "pages", "whole"]

EPISODES_MOST = 200_000
PAGE = 1_000
_PAGE_BYTES = 900_000
_CAMERAS, _PROBLEMS = 16, 100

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
    episodes that is broken. InvalidRequest for one of more than EPISODES_MOST."""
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
            "problems": said[:_PROBLEMS]}


def _refused(found: Found) -> str:
    """Why a training takes nothing of it (Found.left_out), as it is read where this machine's folder is nobody's; ""
    for one it trains on."""
    try:
        found.left_out()
    except InvalidRequest as exc:
        folder, label = str(found.folder), "sequence data label"
        said = exc.message.replace(f"{label} {shlex.quote(folder)} ", f"{label} FOLDER ")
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

        tasks = [found.tasks.get(t) for t in found.episode_tasks.get(n, ())] or found.said.get(n, {}).get("tasks") or ()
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
