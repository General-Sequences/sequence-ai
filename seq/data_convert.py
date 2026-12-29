

"""
A robot's recordings made a LeRobot v3.0 dataset, for `sequence train` to learn from: `sequence data convert`, and what
any other command makes one by.

In one sentence: the recordings named are looked through (engine.hdf5) -> which of what they hold is the action, the
state and the cameras, what is not taken, and which of them are left out is said before any is converted (Found) -> each
new one is written as a dataset of one episode, several at once (_part) -> and joined to those before it in the order of
their numbers (engine.lerobot_join), so a run cut off goes on where it was, and one after more were recorded adds those
alone.

WHY only two things are ever asked for, and both at once: what the robot was asked to do and how many frames a second
were kept are what a file may not say and nobody but its owner knows. A guess at either trains a policy that is wrong
and raises no error.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shlex
import shutil
import statistics
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from sequence_ai._core.printable import printable, shell_word
from sequence_ai.engine import hdf5
from sequence_ai.errors import InvalidRequest

__all__ = ["Found", "command", "converted", "data_convert", "found", "holds", "whole", "written"]

_LINES = 10
_SAID_EVERY_S = 30.0
_AT_ONCE = 8

_NOTE = "meta/converted.json"
_CAMERA = "observation.images."
_ALOHAS = 50


@dataclass
class Found:
    """What the recordings named hold and what becomes of it: `good`, each to be an episode, with what tells it from any
    other and its task, `left`, [(a recording, why it is left out)], and `lines`, all of it said."""

    named: str
    plan: hdf5.Plan
    fps: float
    good: list = field(default_factory=list)
    left: list = field(default_factory=list)
    lines: list = field(default_factory=list)


def data_convert(recordings: str | os.PathLike | Sequence, out: str | os.PathLike, *, task: Optional[str] = None,
                 fps: Optional[float] = None, action: Optional[Sequence[str]] = None,
                 state: Optional[Sequence[str]] = None, cameras: Optional[Mapping[str, str]] = None, bgr: bool = False,
                 say: Callable[[str], Any] = print) -> dict:
    """Make a LeRobot v3.0 dataset in `out` of a robot's recordings: files, or folders of them, in HDF5 as ALOHA's and
    ACT's recorders and robomimic, MimicGen, LIBERO and Isaac Lab write it, or those your own policy server saved
    (sequence_ai.network.record.save).

    `task`, what the robot was asked to do, and `fps`, how many frames a second were kept, are for files that do not
    say so themselves. `action` and `state` name the arrays each is made of, joined in that order, and `cameras` {the
    name a camera is to have: its array}, in files that name them another way than those recorders do. `bgr`: red and
    blue of the pictures are the other way round. What was converted there before is kept, and only what is new added.
    Returns {"folder", "episodes", "frames", "seconds", "fps", "new", "left_out": [{"recording", "why"}]}."""
    named = [recordings] if isinstance(recordings, (str, os.PathLike)) else list(recordings)
    if not hdf5.files(named):
        return _own(named, out, fps, say, only=(task, action, state, cameras))
    it = found(named, task=task, fps=fps, action=action, state=state, cameras=cameras, bgr=bgr)
    return written(it, out, say=say)


def command(args: Any) -> int:
    """`sequence data convert`."""
    how = {"task": args.task, "fps": args.fps, "action": args.action, "state": args.state,
           "cameras": dict(args.camera or ()), "bgr": args.bgr}
    if not hdf5.files(args.recordings):
        _own(args.recordings, args.out, args.fps, print, only=(args.task, args.action, args.state, args.camera))
    else:
        typed = shlex.join(["sequence", "data", "convert", *args.recordings, "-o", args.out])
        for line in whole(args.out, written(found(args.recordings, command=typed, **how), args.out)):
            print(line)
    print(f"next: sequence volume put {shell_word(_name(args.out))} {shell_word(args.out)}")
    return 0


def whole(name: str, done: Mapping) -> list:
    """What came of a conversion `done`, in lines: the dataset, which its owner calls `name`, and what is not in it."""
    from sequence_ai.act.waits import _span

    left = [(each["recording"], each["why"]) for each in done["left_out"]]
    return [f"{name}: {done['episodes']:,} episode{'s' * (done['episodes'] != 1)}"
            + ("" if left else ", all read to the end")
            + f": {_span(done['seconds'])} at {done['fps']:g} frames a second"
            + (f"; {len(left):,} left out:" if left else ""), *left_out_lines(left)]


def holds(folder: str | os.PathLike) -> bool:
    """Whether `folder` holds recordings that a dataset is made of, and is none itself: what a command that is given
    one where it wants a dataset converts first (converted)."""
    from seq.data_facts import is_lerobot

    return not is_lerobot(folder) and hdf5.known([folder])


def converted(folder: str | os.PathLike, *, command: Optional[str] = None, say: Callable[[str], Any] = print,
              each: Optional[Callable[[list], Any]] = None, **how: Any) -> dict:
    """The dataset that the recordings in `folder` are, by `how`, data_convert's arguments, kept on this machine for the
    next command that asks for it: the recordings there now and no others, and only those that are new converted."""
    key = hashlib.sha256(json.dumps([str(Path(folder).resolve()), how], sort_keys=True).encode()).hexdigest()[:16]
    kept = Path.home() / ".cache" / "sequence-ai" / "converted" / f"{_name(folder)}-{key}"
    return written(found([folder], command=command, **how), kept, say=say, each=each, only=True)


def _name(folder: str | os.PathLike) -> str:
    """A volume's name for what is in `folder`: its own, of the letters a volume's has."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", Path(folder).resolve().name).strip("-._")[:64] or "demos"


def _own(named: list, out: str | os.PathLike, fps: Optional[float], say: Callable, only: tuple) -> dict:
    """Recordings of ours, which say all but their rate themselves, as `sequence data export` writes them."""
    from sequence_ai._core import dataset, recorder

    where = " ".join(map(str, named))
    if not any(recorder.begins(str(path)) for given in map(Path, named)
               for path in ([given] if given.is_file() else given.rglob("*")) if path.is_file()):
        raise InvalidRequest(f"no recording in {where}: HDF5 files are read (.hdf5, .h5), as ALOHA, robomimic, LIBERO "
                             "and Isaac Lab write them, and what sequence_ai.network.record saved")
    if any(value for value in only):
        raise InvalidRequest(f"the recordings in {where} say themselves what each robot was asked to do and what it "
                             "sent: convert them with no more than fps=")
    done = dataset.export([str(each) for each in named], str(out), fps=fps, echo=say)
    return {"folder": os.fspath(out), "episodes": done["episodes"], "frames": done["frames"], "fps": done["fps"],
            "seconds": round(done["frames"] / done["fps"], 3), "new": done["episodes"],
            "left_out": [{"recording": each, "why": ""} for each in done["left_out"]]}



def found(named: Iterable, *, task: Optional[str] = None, fps: Optional[float] = None,
          action: Optional[Sequence[str]] = None, state: Optional[Sequence[str]] = None,
          cameras: Optional[Mapping[str, str]] = None, bgr: bool = False,
          command: Optional[str] = None) -> Found:
    """The recordings `named` looked through, none converted yet. `command`: what their owner typed, for the line to run
    where something is to be said with it; without one, as from Python, how the argument is written there."""
    named = [os.fspath(each) for each in named]
    where = " ".join(named)
    if task is not None and not task.strip(' ."\u2026'):
        raise InvalidRequest("the task is what the robot was asked to do, in words: \"open the cabinet\"")
    if fps is not None and not fps > 0:
        raise InvalidRequest(f"{fps:g} frames a second: say how many were kept, such as 50")
    all_ = hdf5.look(named)
    good = [one for one in all_ if not one.wrong]
    if not good:
        raise InvalidRequest(f"none of the {len(all_)} recordings in {where} can be read: "
                             + "; ".join(f"{one.name}: {one.wrong}" for one in all_[:3]))
    try:
        plan = hdf5.chosen(good, action=action, state=state, cameras=cameras, swap=bgr)
    except hdf5.Unnamed as exc:
        asked = {**dict.fromkeys(exc.lacks, "NAME,NAME"), **({} if fps or exc.like.fps else {"fps": "FPS"}),
                 **({} if task or exc.like.task else {"task": '"..."'})}
        raise _which(where, exc.like, exc.lacks, _with(command, asked)) from None
    like = hdf5.most(good)
    out = Found(where, plan, 0.0)
    seen: dict = {}
    moved: dict = {name: 0 for name in like.arrays if name.rsplit("/", 1)[-1] == "base_action" and
                   name not in plan.action}
    rates: list = []
    for one in all_:
        why, its = hdf5.unlike(one, like, plan), ""
        if why is None:
            try:
                with hdf5.steps(one, plan) as read:
                    its = read.id
                    for name in moved:
                        moved[name] += bool(np.abs(read.numbers(name)).max(initial=0) > 1e-6)
                    if len(rates) < 5 and plan.state == ("observations/qpos",):
                        speeds = read.numbers("observations/qvel")
                        if speeds is not None and speeds.shape == read.state.shape:
                            rates.append(hdf5.rate(read.state, speeds))
            except ValueError as exc:
                why = str(exc)
        if why is None and its in seen:
            why = f"the same recording as {seen[its]}"
        if why is not None:
            out.left.append((one.name, why))
            continue
        seen[its] = one.name
        out.good.append((one, its, " ".join((task or one.task or "").split())))
    if not out.good:
        raise InvalidRequest(f"none of the {len(all_)} recordings in {where} can be converted: "
                             + "; ".join(f"{name}: {why}" for name, why in out.left[:3]))
    first = {one.fps: one.name for one, _, _ in reversed(out.good)}
    if fps is None and len(first) > 1 and None not in first:
        raise InvalidRequest("a dataset is of one rate, and " + " and ".join(
            f"{name} was recorded at {rate:g} frames a second" for rate, name in list(first.items())[:2])
            + ": convert each into its own")
    out.fps = fps or (next(iter(first)) if len(first) == 1 else None)
    _unsaid(out, command)
    out.lines = _lines(out, like, moved, [r for r in rates if r], from_files=fps is None)
    return out


def _unsaid(it: Found, command: Optional[str]) -> None:
    """InvalidRequest, all at once, for what the recordings do not say and their owner did not."""
    rate, words = it.fps is None, any(not task for _, _, task in it.good)
    if not rate and not words:
        return
    lacks = [*["how many frames a second it was recorded at"] * rate, *["what the robot was asked to do"] * words]
    aloha = it.plan.state == ("observations/qpos",)
    known = f". ALOHA's own recorder keeps {_ALOHAS}, which makes these {_each(it, _ALOHAS)}" if rate and aloha else ""
    asked = {"fps": str(_ALOHAS) if aloha else "FPS"} if rate else {}
    asked.update({"task": '"..."'} if words else {})
    raise InvalidRequest(f"{it.named} does not say {', nor '.join(lacks)}{known}", hint=_with(command, asked))


def _which(where: str, like: hdf5.Recording, lacks: list, hint: str) -> InvalidRequest:
    """The refusal of recordings whose names are none that is known: what one holds, and how its owner says which is
    which."""
    pictures = [key for key, (_, kind) in like.arrays.items() if kind == "picture"]
    numbers = [f"{key} ({hdf5.size(like, [key])})" for key, (_, kind) in like.arrays.items()
               if kind not in ("picture", "text", "unread")]
    return InvalidRequest(
        f"which of what {where} holds is the robot's {' and which its '.join(lacks)}? {like.name} has "
        + _some(numbers, 40) + (f", and pictures: {_some(pictures, 40)}" if pictures else ", and no pictures"),
        hint=hint)


def _with(command: Optional[str], asked: Mapping) -> str:
    if command is None:
        return "say it with " + ", ".join(f"{name}={value}" for name, value in asked.items())
    return " ".join([command, *(f"--{name} {value}" for name, value in asked.items())])


def _lines(it: Found, like: hdf5.Recording, moved: Mapping, rates: list, *, from_files: bool) -> list:
    plan, n = it.plan, len(it.good)
    tasks = list(dict.fromkeys(task for _, _, task in it.good))
    sizes = {name: _by(size) for name, size in _sizes(like, plan).items()}
    shown = f"{', '.join(sizes)} ({next(iter(sizes.values()))})" if len(set(sizes.values())) == 1 else \
        ", ".join(f"{name} ({size})" for name, size in sizes.items())
    lines = [f"{n:,} recording{'s' * (n != 1)}, " + (f'"{tasks[0]}"' if len(tasks) == 1 else f"{len(tasks)} tasks"),
             f"  {it.fps:g} frames a second{', as the files say' * from_files}: {_each(it, it.fps)}",
             f"  action: {hdf5.size(like, plan.action)} numbers, from {', '.join(plan.action)}" if plan.action else
             f"  action: {hdf5.size(like, plan.state)} numbers, the state one frame later: the files hold none",
             f"  state: {hdf5.size(like, plan.state)} numbers, from {', '.join(plan.state)}",
             "  cameras: " + (shown or "none in these files")]
    if like.packed and plan.state == ("observations/qpos",) and not plan.swap:
        lines.append("  colours: red and blue changed over, as ALOHA's recorder leaves them in its JPEGs. If yours "
                     "does not, what is red comes out blue: add --bgr")
    if left := _not_taken(like, plan, moved, n):
        lines.append(f"  not taken: {left}")
    if rates and not 0.65 < statistics.median(rates) / it.fps < 1.3:
        lines.append(f"  look: the joint speeds in them fit some {statistics.median(rates):.0f} frames a second, not "
                     f"{it.fps:g}")
    return [printable(line) for line in lines]


def _not_taken(like: hdf5.Recording, plan: hdf5.Plan, moved: Mapping, n: int) -> str:
    """What of a recording is in no episode, with why where it is known: whoever reads it is to see what they lose."""
    taken = {*plan.action, *plan.state, *plan.cameras.values()}
    left = [key for key, (_, kind) in like.arrays.items() if key not in taken and kind != "text"]
    readings = [key for key in left if key.rsplit("/", 1)[-1] in ("qvel", "effort", "joint_vel", "joint_effort")]
    said = []
    for name, times in moved.items():
        with_it = shell_word(",".join([*plan.action, name]))
        said.append(f"{name}, which is not zero in {times:,} of {n:,}: --action {with_it} adds it" if times else
                    f"{name} (all zero)")
    if readings:
        said.append(f"{', '.join(readings)} (readings, not actions)")
    others = [key for key in left if key not in moved and key not in readings]
    if others:
        lots = Counter("/".join(key.split("/")[:2]) if key.count("/") > 1 else key for key in others)
        said.append(_some([key if key in others else f"{key}/... ({n})" for key, n in lots.items()]))
    return "; ".join(said)


def _some(names: Sequence, most: int = 12) -> str:
    return ", ".join(names[:most]) + (f" and {len(names) - most:,} more" if len(names) > most else "")


def _each(it: Found, fps: float) -> str:
    """How long the recordings are at `fps`: 30 s each, or 9 s to 31 s each."""
    from sequence_ai.act.waits import _span

    lasts = sorted(one.length / fps for one, _, _ in it.good)
    short, long = lasts[0], lasts[-1]
    said = [_span(s) if s >= 10 else f"{s:.1f} s" for s in (short, long)]
    return f"{said[0]} each" if long - short <= 0.05 * long else f"{said[0]} to {said[1]} each"


def left_out_lines(left: Sequence) -> list:
    """[(a recording, why)] a line each, the first of them."""
    lines = [f"  {name}: {why}" for name, why in left[:_LINES]]
    return lines + ([f"  and {len(left) - _LINES:,} more"] if len(left) > _LINES else [])



def written(it: Found, out: str | os.PathLike, *, say: Callable[[str], Any] = print,
            each: Optional[Callable[[list], Any]] = None, only: bool = False) -> dict:
    """The recordings `it` found in the dataset in `out`, those it holds already as they are. `each` is told the files
    that have come into it and will not change again, as they do. `only`: with none that `it` did not find, as one its
    owner deleted is to teach nothing."""
    from sequence_ai.engine.lerobot_join import Joined
    from sequence_ai.engine.lerobot_writer import _claimed

    out = Path(out)
    _ours(out)
    made, work = not out.exists(), out / ".converting"
    lock = _claimed(work)
    try:
        held = Joined(out, work)
        gone = {row["recording_id"] for row in held.rows} - {its for _, its, _ in it.good} if only else ()
        other = _other(it, out, held) if held.episodes else None
        if other and not only:
            raise InvalidRequest(f"{out} {other}: name another folder")
        if gone or other or not held.episodes:
            _emptied(out)
            held = Joined(out, work)
        kept = {row["recording_id"] for row in held.rows}
        new = [one for one in it.good if one[1] not in kept]
        for line in it.lines:
            say(line)
        if other and not gone:
            say(f"  all of them are converted again: what was kept of them {other}")
        if gone:
            one = len(gone) == 1
            say(f"  {len(gone):,} converted before {'is' if one else 'are'} no longer in {it.named}: the others are "
                f"converted again without {'it' if one else 'them'}")
        if it.left:
            say(f"  left out, {len(it.left):,}:")
            for line in left_out_lines(it.left):
                say(f"  {line}")
        if there := len(it.good) - len(new):
            others = held.episodes - there
            say(f"  {there:,} of them {'is' if there == 1 else 'are'} in {out} already" + (
                f", with {others:,} that {'is' if others == 1 else 'are'} not in {it.named}" if others else ""))
        (out / _NOTE).parent.mkdir(exist_ok=True)
        (out / _NOTE).write_text(json.dumps({**_arrays(it.plan), "sent_as": _sent_as(it)}, indent=2))
        left = _joined(it, new, held, work, say, each)
    except OSError as exc:
        if exc.errno != errno.ENOSPC:
            raise
        raise InvalidRequest(f"no room is left on the disk {out} is on",
                             hint="make room, then run the same again: it goes on from what is there") from None
    finally:
        lock.close()
        if not any(work.glob("*/meta/info.json")):
            shutil.rmtree(work, ignore_errors=True)
            if made and not (out / "meta" / "info.json").is_file():
                shutil.rmtree(out, ignore_errors=True)
    if not held.episodes:
        raise InvalidRequest(f"none of the {len(it.good) + len(it.left)} recordings in {it.named} can be converted: "
                             + "; ".join(f"{name}: {why}" for name, why in left[:3]))
    return {"folder": str(out), "episodes": held.episodes, "frames": held.frames, "fps": held.fps,
            "seconds": round(held.frames / held.fps, 3), "new": len(new) - len(left) + len(it.left),
            "left_out": [{"recording": name, "why": why} for name, why in left]}


def _emptied(out: Path) -> None:
    """`out` without its dataset: what says there is one goes first, so that a run cut off here finds none."""
    with suppress(FileNotFoundError):
        os.remove(out / "meta" / "info.json")
    for part in ("meta", "data", "videos"):
        shutil.rmtree(out / part, ignore_errors=True)


def _ours(out: Path) -> None:
    """InvalidRequest for a folder that holds anything but what was converted there."""
    if out.exists() and not (out / _NOTE).is_file() and not (out / ".converting").is_dir() and any(out.iterdir()):
        dataset = (out / "meta" / "info.json").is_file()
        raise InvalidRequest(f"{out} holds {'a dataset that was not converted from recordings' if dataset else 'files'}"
                             ": name another folder")


def _arrays(plan: hdf5.Plan) -> dict:
    return {"action": list(plan.action), "state": list(plan.state), "cameras": dict(plan.cameras), "bgr": plan.swap}


def _sizes(one: hdf5.Recording, plan: hdf5.Plan) -> dict:
    """{a camera: [the height, the width] of its pictures} in a recording."""
    return {name: list(one.arrays[key][0]) for name, key in plan.cameras.items()}


def _sent_as(it: Found) -> dict:
    """{a camera's column: how its pictures were in the recordings}, as the meta/capture.json of a robot's own steps
    says it: a video's sides are even, so of an odd size the column's is a line more than the robot's camera gives."""
    from sequence_ai.engine.lerobot_writer import _layout, _Names

    one = {_CAMERA + name: np.broadcast_to(np.uint8(0), (*size, 3))
           for name, size in _sizes(it.good[0][0], it.plan).items()}
    return _layout(one, it.fps, _Names(None)).sent_as


def _other(it: Found, out: Path, held: Any) -> Optional[str]:
    """How what `out` holds was made another way than `it` is to be, in words; None where it was not."""
    from sequence_ai.engine.lerobot_check import read_info

    was, now = json.loads((out / _NOTE).read_text()), _arrays(it.plan)
    for name, said in now.items():
        if was.get(name) != said:
            return f"was converted with {name} {_shown(was.get(name))}, and this is with {_shown(said)}"
    video, sizes = read_info(out)["features"], was.get("sent_as") or {}
    for column, sent in _sent_as(it).items():
        its, size = sizes.get(column, video[column])["shape"][:2], sent["shape"][:2]

        if its != size and (sizes or its != [n + n % 2 for n in size]):
            return f"was converted with {column.removeprefix(_CAMERA)} {_by(its)}, and this is with {_by(size)}"
    if float(held.fps) != float(it.fps):
        return f"was converted at {held.fps:g} frames a second, and this is at {it.fps:g}"
    there = {row["recording_id"]: row["tasks"] for row in held.rows}
    for one, its, task in it.good:
        if there.get(its, [task]) != [task]:
            return f"holds {one.name} as \"{there[its][0]}\", and this says \"{task}\""
    return None


def _by(size: Sequence) -> str:
    return "x".join(map(str, size))


def _shown(said: Any) -> str:
    if isinstance(said, dict):
        return ", ".join(f"{name}={key}" for name, key in said.items()) or "none"
    return ", ".join(said) or "none" if isinstance(said, list) else str(said).lower()


def _joined(it: Found, new: list, held: Any, work: Path, say: Callable, each: Optional[Callable]) -> list:
    """`new` converted, several at once, and joined to `held` in their order: [(a recording, why)] of all that is left
    out, with those found broken as their pictures were read."""
    left, used, stop = list(it.left), [], threading.Event()
    pool = ThreadPoolExecutor(max(1, min(_AT_ONCE, os.cpu_count() or 1, len(new))), "convert")
    try:
        clock = _Clock(new, say)
        parts = [(one, work / its, pool.submit(_part, one, it.plan, task, it.fps, its, work / its, stop, clock.at))
                 for one, its, task in new]

        def whole() -> Iterable:
            for one, folder, done in parts:
                if why := clock.wait(done):
                    left.append((one.name, why))
                    continue
                if not used and not held.episodes:
                    _room(it, folder, one, new)
                used.append(folder)
                yield folder, 0

        for files in held.join(whole()):
            if each is not None:
                each(files)
            for folder in used:
                shutil.rmtree(folder, ignore_errors=True)
            used.clear()
    finally:
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
    return left


def _room(it: Found, folder: Path, one: hdf5.Recording, new: Sequence) -> None:
    """InvalidRequest where the disk has no room for all of `new`, by what the first of them, in `folder`, takes: known
    now and not after an hour."""
    took = sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())
    needs, free = took / one.length * sum(each.length for each, _, _ in new), shutil.disk_usage(folder).free
    if needs > free + took:
        raise InvalidRequest(f"the {len(new):,} recordings will take some {needs / 1e9:,.1f} GB, and the disk {folder} "
                             f"is on has {free / 1e9:,.1f} GB left",
                             hint="make room, or convert them onto another disk: sequence data convert ... -o FOLDER")


class _Stopped(Exception):
    """The run is over before this recording is converted."""


def _part(one: hdf5.Recording, plan: hdf5.Plan, task: str, fps: float, its: str, folder: Path, stop: Any, at: dict
          ) -> Optional[str]:
    """One recording as a dataset of one episode in `folder`; why it cannot be one, else None. One that a run before
    this converted is there whole, or not at all: its info.json is written last."""
    from sequence_ai.engine.lerobot_writer import Writer

    about = {"task": task, "fps": fps, **_arrays(plan), "sizes": _sizes(one, plan)}
    if (folder / "meta" / "info.json").is_file():
        with suppress(OSError, ValueError):
            if {"sizes": about["sizes"], **json.loads((folder / "about.json").read_text())} == about:
                at[its] = one.length
                return None
    shutil.rmtree(folder, ignore_errors=True)
    try:
        with hdf5.steps(one, plan) as read, Writer(folder, fps=fps) as out:
            for i, pictures in enumerate(read.pictures()):
                if stop.is_set():
                    raise _Stopped
                out.add({**{_CAMERA + name: picture for name, picture in pictures.items()},
                         "observation.state": read.state[i], "task": task}, read.action[i], at=i / fps)
                at[its] = i + 1
            (folder / "about.json").write_text(json.dumps(about))
            out.end_episode(one.success, recording=one.name, recording_id=its)
    except (ValueError, InvalidRequest) as exc:
        shutil.rmtree(folder, ignore_errors=True)
        return str(exc)
    return None


class _Clock:
    """How far the converting is, said as it is waited for. `at` is {a recording's id: how many of its frames are
    done}, which each writes as it goes."""

    def __init__(self, new: Sequence, say: Callable) -> None:
        self._total, self._many, self._say = sum(one.length for one, _, _ in new), len(new), say
        self.at: dict = {}
        self.done = 0
        self._began = self._last = time.monotonic()

    def wait(self, part: Future) -> Optional[str]:
        while not part.done():
            wait([part], timeout=1.0)
            self._tell()
        self.done += 1
        return part.result()

    def _tell(self) -> None:
        now = time.monotonic()
        frames = sum(self.at.copy().values())
        if now - self._last < _SAID_EVERY_S or not frames:
            return
        self._last = now
        minutes = round((now - self._began) / frames * (self._total - frames) / 60)
        self._say(f"  ... {self.done:,} of {self._many:,}, " + (f"{minutes:,} min left" if minutes else
                                                                "less than a minute left"))
