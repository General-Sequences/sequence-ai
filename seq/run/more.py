"""
What to do about the jobs a policy missed: the table as it stood each time, on one picture, and the line that records
more of the job into the folder it learned from.

In one sentence: the first picture of each try it missed (tries.py) → sheet(), a numbered place each → recorded(), the
folders of this computer that LeRobot recorded this robot into → line(), lerobot-record with every word filled in.

WHY LeRobot's own command, going on in its own folder: whoever runs this recorded with it before, and both halves then
call the robot, each joint and each camera the same, without which they are not learned from together.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from seq.run.needs import DEGREES, Needs

MORE = 30
_ENOUGH = 100
RESET_S = 60
_BESIDE = "_more"
_WIDE = 400
_SO = {"so100_follower", "so101_follower", "so_follower"}


@dataclass(frozen=True)
class Recorded:
    """A folder that LeRobot recorded into."""

    at: Path
    name: str
    robot: str
    count: int
    seconds: float
    files: str
    video: bool
    tasks: Tuple[str, ...]

    def goes_on(self, release: Tuple[int, ...]) -> bool:
        """Whether the LeRobot of that release records into it: from 0.4 on it lays the files out in another way, and
        from 0.4.4 on it has one name for an SO-100 and an SO-101, and refuses a folder of the other."""
        return (self.files.startswith("v3" if release >= (0, 4) else "v2")
                and (self.robot == "so_follower") == (release >= (0, 4, 4)))


def recorded(needs: Needs, task: Optional[str], home: Path) -> List[Recorded]:
    """The folders under LeRobot's `home` of this robot doing this, seen by the same cameras, the newest first."""
    there = [folder(info.parent.parent, needs, home) for depth in ("*", "*/*")
             for info in home.glob(f"{depth}/meta/info.json")]
    fit = [one for one in there if one is not None and (task is None or not one.tasks or task in one.tasks)
           and folder(one.at.with_name(one.at.name.removesuffix(_BESIDE)), needs, home) in (None, one)]
    return sorted(fit, key=lambda one: -(one.at / "meta" / "info.json").stat().st_mtime)


def folder(at: Path, needs: Needs, home: Path) -> Optional[Recorded]:
    """The recordings in `at`. None for a folder of none, and for those of another robot or of other cameras."""
    try:
        info = json.loads((at / "meta" / "info.json").read_text(encoding="utf-8"))
        features, robot = info["features"], str(info["robot_type"])
        for lane, column in ("state", "observation.state"), ("action", "action"):
            said = needs.said[lane]
            if _names(features[said.get("feature") or column]["names"]) != list(said["names"]):
                return None
        eyes = [features[camera["feature"]] for camera in needs.said["cameras"]]
        same = all(list(eye["shape"]) == list(camera["shape"]) for eye, camera in zip(eyes, needs.said["cameras"]))
        if not same or float(info["fps"]) != needs.hz or not {robot, needs.robot} <= _SO and robot != needs.robot:
            return None
        name, count = at.relative_to(home).as_posix() if home in at.parents else at.name, int(info["total_episodes"])
        return Recorded(at, name if "/" in name else f"local/{name}", robot, count,
                        int(info["total_frames"]) / max(count, 1) / needs.hz, str(info.get("codebase_version")),
                        any(eye["dtype"] == "video" for eye in eyes), _tasks(at))
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        return None


def into(one: Recorded, needs: Needs, home: Path, release: Tuple[int, ...]) -> Tuple[Path, bool]:
    """Where the LeRobot of that release records more of `one`, and whether it goes on with what is there: in its own
    folder, or, where it refuses that, in one beside it."""
    at, there = one.at, one
    while there is not None and not there.goes_on(release):
        at = at.with_name(at.name + _BESIDE)
        there = folder(at, needs, home)
    return at, there is not None


def hears(release: Tuple[int, ...]) -> bool:
    """Whether the LeRobot of that release hears the arrow keys here. Before 0.6 it listens to the whole desktop, which a
    Linux without one, or with Wayland, does not let it; from then on, to its own terminal."""
    return (release >= (0, 6) or not sys.platform.startswith("linux")
            or bool(os.environ.get("DISPLAY")) and not os.environ.get("WAYLAND_DISPLAY"))


def longest(one: Recorded, release: Tuple[int, ...]) -> int:
    """After how many seconds that LeRobot ends a recording of `one` by itself. Where no key ends it sooner, the rest of
    it is an arm that stands still, and is learned."""
    return max(60, round(3 * one.seconds)) if hears(release) else max(5, round(1.5 * one.seconds))


def _names(said: Any) -> List[str]:
    return list(next(iter(said.values())) if isinstance(said, Mapping) else said)


def _tasks(at: Path) -> Tuple[str, ...]:
    try:
        if (lines := at / "meta" / "tasks.jsonl").is_file():
            return tuple(json.loads(line)["task"] for line in lines.read_text(encoding="utf-8").splitlines() if line)
        from pyarrow import parquet

        columns = parquet.read_table(at / "meta" / "tasks.parquet").to_pydict().values()
        return tuple(word for column in columns for word in column if isinstance(word, str))
    except Exception:
        return ()


def line(one: Recorded, at: Path, goes_on: bool, many: int, needs: Needs, task: Optional[str], units: str,
         cameras: Mapping[str, Mapping[str, Any]], arm: Any, leader: Any, release: Tuple[int, ...]) -> List[str]:
    """What records `many` more of `one` into `at` (into()), row by row. `cameras`: kept.Answers' word of each; `arm`
    and `leader`: arms.Found, None for a leader that is not plugged in."""
    so = "so100" if one.robot == "so100_follower" else "so101"
    lead = [f"--teleop.port={shlex.quote(leader.port)}" if leader else "--teleop.port=PORT",
            *([f"--teleop.id={shlex.quote(leader.name)}"] if leader and leader.name else [])]
    eyes = ", ".join(_eye(camera, cameras[camera.key], needs.hz) for camera in needs.cameras)

    other = [] if (units == DEGREES) == (release >= (0, 4, 4)) else [str(units == DEGREES).lower()]
    rows = [
        ["lerobot-record", *(["--resume=true"] if goes_on else [])],
        [f"--robot.type={so}_follower", f"--robot.port={shlex.quote(arm.port)}",
         *([f"--robot.id={shlex.quote(arm.name)}"] if arm.name else []),
         *(f"--robot.use_degrees={said}" for said in other)],
        ["--robot.cameras=" + shlex.quote(f"{{{eyes}}}")],
        [f"--teleop.type={so}_leader", *lead, *(f"--teleop.use_degrees={said}" for said in other)],
        [f"--dataset.repo_id={shlex.quote(one.name + at.name[len(one.at.name):])}"],
        [f"--dataset.root={shlex.quote(str(at))}"],
        [f"--dataset.single_task={shlex.quote(task or (one.tasks or ('',))[0])}", f"--dataset.fps={needs.hz:g}",
         f"--dataset.num_episodes={many}"],
        [f"--dataset.episode_time_s={longest(one, release)}", f"--dataset.reset_time_s={RESET_S}"],
        ["--dataset.push_to_hub=false", *([] if one.video else ["--dataset.video=false"]), "--play_sounds=false"],
    ]
    return [("    " if n == 0 else "        ") + " ".join(words) + (" \\" if n < len(rows) - 1 else "")
            for n, words in enumerate(rows)]


def _eye(camera: Any, kept: Mapping[str, Any], hz: float) -> str:
    turned = {1: ", rotation: 90", 2: ", rotation: 180", 3: ", rotation: -90"}.get(kept["turns"] % 4, "")
    return (f"{camera.name}: {{type: opencv, index_or_path: {kept['where']}, width: {camera.width}, "
            f"height: {camera.height}, fps: {hz:g}{turned}}}")


def most(one: Optional[Recorded], needs: Needs, home: Path) -> int:
    """How many more of `one` the line records, counting those already beside it: as many as the docs say to record."""
    count = 0
    while one is not None:
        count, one = count + one.count, folder(one.at.with_name(one.at.name + _BESIDE), needs, home)
    return max(MORE, min(count, _ENOUGH - count))


def small(picture: np.ndarray) -> Any:
    """`picture` as sheet() shows it: a day's hundred misses are held."""
    from PIL import Image

    image = Image.fromarray(picture)
    return image.resize((_WIDE, max(1, round(_WIDE * image.height / image.width))), Image.LANCZOS)


def sheet(places: Sequence[Any]) -> Any:
    """The table as it stood each time, small(), numbered from 1: a PIL image."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(28)
    except (TypeError, ImportError):
        font = ImageFont.load_default()
    across = next(n for n in range(1, len(places) + 2) if n * n >= len(places))
    gap, over, high = 16, 40, max(place.height for place in places)
    page = Image.new("RGB", (gap + (_WIDE + gap) * min(across, len(places)),
                             gap + (over + high + gap) * -(-len(places) // across)), "white")
    draw = ImageDraw.Draw(page)
    for n, place in enumerate(places):
        left, top = gap + (_WIDE + gap) * (n % across), gap + (over + high + gap) * (n // across)
        draw.text((left, top), str(n + 1), fill="black", font=font)
        page.paste(place, (left, top + over))
    return page


def script(line: Sequence[str], folders: Sequence[Path], says: Sequence[str]) -> str:
    """`line` as a file for sh. Once all of it is recorded `folders` are shown, and the last word is `says`. Where the
    arm they move by hand was not plugged in, its port is the one word this takes."""
    port = '--teleop.port="${1:?give it the port of the arm you move by hand: lerobot-find-port finds it}"'
    ends = "; ".join([*map(shlex.join, shows(*folders)), "printf '%s\\n' '' " + shlex.join(says)])
    return "\n".join(line).replace("--teleop.port=PORT", port, 1) + " \\\n        && { " + ends + "; }\n"


def shows(*folders: Path) -> List[List[str]]:
    """The commands that have `folders` in a window, to be dragged out of it: LeRobot keeps its own where no window
    shows them. None on a computer with no screen."""
    if sys.platform == "darwin":
        return [["open", "-R", *map(str, folders)]]
    screen = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    return [["xdg-open", at] for at in dict.fromkeys(str(folder.parent) for folder in folders)] if screen else []


def shown(folder: Path) -> bool:
    """`folder` in a window, now. False where there is none to show it."""
    commands = shows(folder) if folder.exists() else []
    try:
        for command in commands:
            subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return False
    return bool(commands)
