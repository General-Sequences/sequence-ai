# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
Robots' recordings kept in HDF5: ALOHA's and ACT's, a file an episode, and robomimic's, many in a file, which MimicGen,
LIBERO and Isaac Lab write too.

In one sentence: a folder's files are opened in the order of their numbers -> each episode in one is a recording, with
what it holds and what it says of itself (look) -> which of its arrays are the action, the state and the cameras is told
by the names those recorders give them, or by the ones its owner says (chosen) -> one unlike the others is told apart
(unlike) -> its steps are read a few at a time, each picture the array its recorder was handed (steps).

WHY nothing is turned round, scaled or put in another order: the robot's own program hands its policy the same arrays as
it runs, so what looks wrong to an eye - a simulator's pictures upside down, the left arm's numbers before the right
one's - is what the policy will see.
WHY a compressed picture is opened as BGR in ALOHA's layout: its recorders gave cv2.imencode the camera's RGB array,
which it takes for BGR, so any other program shows red and blue swapped. Opened as it was written, it is the same array.
A recorder that names its arrays the same and had BGR in hand (openpi's asks its cameras for bgr8) writes them the right
way round, and nothing in the file tells the two apart: it is said (packed), and its owner says so (swap).
WHY nothing is read that another file holds: a link, a virtual dataset or bytes kept apart can point at anything on this
machine, its owner named only the file, and what is converted is uploaded.

Needs h5py (pip install 'sequence-ai[data]') and, for compressed pictures, PyAV.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .._core.printable import printable
from ..errors import InvalidRequest, MissingPackage

__all__ = ["Plan", "Recording", "Unnamed", "chosen", "files", "known", "look", "most", "rate", "size", "steps",
           "unlike"]

_SUFFIXES = (".hdf5", ".h5", ".hdf")
_MAGIC = b"\x89HDF\r\n\x1a\n"
# the robot's own readings that make its state where a simulator's recorder keeps them apart: the first of these a
# recording has all of. What only a simulator knows - where the object is - is in none: a real robot has no such reading
_STATES = (("obs/ee_states", "obs/gripper_states"),                                         # LIBERO
           ("obs/robot0_eef_pos", "obs/robot0_eef_quat", "obs/robot0_gripper_qpos"),        # robomimic, MimicGen
           ("obs/eef_pos", "obs/eef_quat", "obs/gripper_pos"),                              # Isaac Lab's arms,
           ("obs/robot_joint_pos",), ("obs/joint_pos",),                                    # its humanoids,
           ("states/articulation/robot/joint_position",))                                   # and what it always keeps
_TASK = ("language_instruction", "language_raw", "instruction", "lang", "prompt", "task")
_FPS = ("fps", "control_freq", "frequency", "frame_rate")
_BLOCK = 8 * 2 ** 20                # bytes of one array read at a time
_NUMBERS = 2 ** 28                  # as many as a recording's action or state may be: two days at 50 a second of 28
_SIDE, _PACKED = 8192, 2 ** 26      # a picture's longest side, and the bytes of a compressed one
_CAMERAS = "observations/images/"   # ALOHA's and ACT's
_PICTURED = re.compile(r"image|rgb|cam|colou?r", re.I)
_MOVED = re.compile(r"action|command|cmd|target|leader|master", re.I)       # what may be the action by another name


@dataclass(frozen=True)
class Recording:
    """One episode in a file, and what it says of itself; `wrong`, why it cannot be read."""

    path: Path
    group: str                                          # where in its file: "" all of it, or data/demo_3
    name: str                                           # as its owner is told of it
    length: int = 0
    arrays: Mapping = field(default_factory=dict)       # {name: (the shape of a step of it, its kind)}, as _array says
    task: Optional[str] = None
    fps: Optional[float] = None
    success: Optional[bool] = None
    wrong: Optional[str] = None
    packed: bool = False                                # its cameras' pictures are JPEG or PNG


@dataclass(frozen=True)
class Plan:
    """Which arrays of a recording are what: `action` and `state` the ones joined, in their order, `cameras` {the name
    each is given: the array}. With no `action`, a step's is the state of the step after it. `swap`: red and blue of
    every picture exchanged once it is read."""

    action: tuple
    state: tuple
    cameras: Mapping
    swap: bool = False


class Unnamed(Exception):
    """Which arrays of `like`, a recording as most of them are, its owner has to say: `lacks`, "action", "state"."""

    def __init__(self, like: Recording, lacks: list) -> None:
        super().__init__(like, lacks)
        self.like, self.lacks = like, lacks


# --- which recordings there are ---------------------------------------------------------------------------------------
def files(paths: Iterable[str | os.PathLike]) -> list:
    """[(an HDF5 file, its name to its owner)] of those `paths` name, files or folders of them at any depth: in the
    order of the numbers in their names, episode_2 before episode_10."""
    out: dict = {}
    for given in map(Path, paths):
        if given.is_file():
            out.setdefault(given.resolve(), (given, given.name))
            continue
        for folder, inner, names in os.walk(given):
            inner[:] = [n for n in inner if not n.startswith(".")]
            for name in names:
                path = Path(folder) / name
                if name.lower().endswith(_SUFFIXES) and not name.startswith("."):
                    out.setdefault(path.resolve(), (path, str(path.relative_to(given))))
    return sorted(out.values(), key=lambda each: _by_number(os.path.splitext(each[1])[0]))


def is_hdf5(path: str | os.PathLike) -> bool:
    """Whether a file is HDF5, by how it begins: whatever it is called, and False for one that cannot be read."""
    try:
        with open(path, "rb") as f:
            return f.read(len(_MAGIC)) == _MAGIC
    except OSError:
        return False


def look(paths: Iterable[str | os.PathLike]) -> list:
    """Every Recording in the files that `paths` name, in the order of their numbers; one that cannot be opened with
    what is wrong of it."""
    out: list = []
    for path, name in files(paths):
        try:
            with _opened(path) as held:
                groups = _episodes(held)
                out += [_recording(held, path, group,
                                   printable(f"{name} {group.rsplit('/', 1)[-1]}" if group else name))
                        for group in groups]
        except (OSError, RuntimeError, KeyError) as exc:
            out.append(Recording(path, "", name, wrong=_broken(exc)))
    return out


def known(paths: Iterable[str | os.PathLike]) -> bool:
    """Whether what `paths` name are recordings, by the first file that opens: names a recorder gives, or pictures. A
    network's weights are HDF5 too (Keras's), and have neither: they are told apart with no h5py too, which nobody needs
    to put them. One that is not read is a recording all the same: whoever converts it is told why."""
    for path, _ in files(paths):
        try:
            one = next(iter(look([path])), None)
        except MissingPackage:
            with open(path, "rb") as f:                         # the names of a file's first groups are at its start
                if re.search(rb"observations|qpos|actions?\0|demo_\d", f.read(2 ** 20)):
                    raise
            return False
        if one and (one.arrays or one.group):
            did, was, seen = _known(one.arrays)
            return bool(did or was or seen or one.group and one.wrong
                        or any(kind == "picture" for _, kind in one.arrays.values()))
    return False


def _opened(path: Path) -> Any:
    try:
        import h5py
    except ImportError:
        hint = ("pip install 'sequence-ai[data]'" if sys.version_info < (3, 15) else
                "h5py is not out for Python 3.15 yet: run this in an environment of Python 3.14 or older")
        raise MissingPackage(f"{path} is HDF5, which h5py reads", hint=hint) from None
    return h5py.File(path, "r", locking="best-effort")          # a disk of recordings may be one that keeps no locks


def _broken(exc: Exception) -> str:
    said = " ".join(str(exc).split())
    if "truncated" in said:
        return "cut short: the end of the file is missing"
    return "not an HDF5 file" if "signature not found" in said else f"cannot be read ({said[:120]})"


def _episodes(held: Any) -> list:
    """The groups of a file that are each an episode: data/<each>, as robomimic keeps them, or the whole file. One that
    is a link to another file is among them, and is not opened."""
    inside = None if _linked(held, "data") else held.get("data")
    if inside is not None and hasattr(inside, "keys"):
        found = [f"data/{name}" for name in inside
                 if _linked(inside, name) or hasattr(inside[name], "keys") and len(inside[name])]
        if found:
            return sorted(found, key=_by_number)
    return [""]


def _by_number(name: str) -> list:
    return [(0, int(part), "") if part.isdecimal() else (1, 0, part.lower()) for part in re.split(r"(\d+)", name)
            if part]


def _recording(held: Any, path: Path, group: str, name: str) -> Recording:
    other = _linked(held["data"], group.split("/", 1)[1]) if group else None
    top = held[group] if group and not other else held
    if other or top.file.filename != held.filename:
        return Recording(path, group, name, wrong=_apart_said("it", other or top.file.filename))
    found: dict = {}
    top.visititems(lambda key, item: found.update({key: item}) if hasattr(item, "dtype") else None)
    apart = _apart(top, found)
    found = {key: d for key, d in found.items() if key not in apart}
    main = next((key for key in ("action", "actions", "observations/qpos") if key in found and found[key].shape), None)
    lengths = Counter(d.shape[0] for d in found.values() if d.shape)
    length = found[main].shape[0] if main else lengths.most_common(1)[0][0] if lengths else 0
    arrays = {key: _array(d) for key, d in found.items() if d.shape and d.shape[0] == length} if length else {}
    says = _Says(held, top, found)
    wrong = next((_apart_said(key, file) for key, file in apart.items()), None) or \
        (_uneven(found, main, length) if arrays else "no step in it")
    return Recording(path, group, name, length, arrays, says.task(), says.fps(), says.success(), wrong,
                     any(kind == "picture" and found[key].ndim != 4 for key, (_, kind) in arrays.items()))


def _linked(group: Any, name: str) -> Optional[str]:
    """The other file that `name` in `group` is a link to, told without opening it; None where it is none."""
    import h5py

    links, name = group.id.links, os.fsencode(name)
    if links.exists(name) and links.get_info(name).type == h5py.h5l.TYPE_EXTERNAL:
        return os.fsdecode(links.get_val(name)[0])
    return None


def _apart(top: Any, found: Mapping) -> dict:
    """{what of an episode another file holds: that file}: links to it, datasets made of others (virtual ones), and
    those whose bytes are in a file of their own."""
    import h5py

    links: list = []
    top.id.links.visit(lambda name, info: links.append(os.fsdecode(name))
                       if info.type == h5py.h5l.TYPE_EXTERNAL else None, info=True)
    out = {name: _linked(top, name) for name in links}
    for name, data in found.items():
        for file in (*(file for file, _, _ in data.external or ()),
                     *(source.file_name for source in (data.virtual_sources() if data.is_virtual else ()))):
            if file != ".":                                     # a virtual one of its own file's
                out[name] = file
    return out


def _apart_said(what: str, file: str) -> str:
    return printable(f"{what} is kept in another file, {file}, and only what a recording's own file holds is read")


def _uneven(found: Mapping, main: Optional[str], length: int) -> Optional[str]:
    """Why an episode's steps cannot be told, where its pictures or its joints are not as many as its actions: which
    picture belongs to which step is nowhere in it. None where they are."""
    for key, data in found.items() if main else ():
        if data.shape and data.shape[0] not in (1, length) and not key.startswith("next_obs/") and (
                key == "observations/qpos" or _array(data)[1] in ("picture", "unread")):
            return printable(f"{key} has {data.shape[0]:,} steps, and {main} {length:,}")
    return None


def _array(data: Any) -> tuple:
    """((height, width), "picture") for pictures, raw or compressed, (the shape of a step, "unread") for those kept in a
    form that is not read - channels first, four of them, fractions, several cameras in one, another compression - and
    (the shape of a step, its kind) for numbers."""
    step = tuple(data.shape[1:])
    if data.dtype == np.uint8 and len(step) == 3 and step[2] == 3 and 1 < min(step[:2]) and max(step[:2]) <= _SIDE:
        return step[:2], "picture"
    if len(step) > 2 and data.dtype.kind in "uif" and {step[-3], step[-1]} & {3, 4} and sorted(step)[-2] > 8:
        return step, "unread"
    if data.shape[0] and (data.dtype == np.uint8 and len(step) == 1 and step[0] <= _PACKED
                          or data.dtype.kind in "SO" and not step):
        first = data[0]
        if isinstance(first, (bytes, np.ndarray)) and bytes(first[:4]).startswith((b"\xff\xd8\xff", b"\x89PNG")):
            with contextlib.suppress(ValueError):                   # an empty one is said when its recording is read
                return _Encoded()(first).shape[:2], "picture"
        if isinstance(first, (bytes, np.ndarray)) and len(first) > 256 and _PICTURED.search(data.name):
            return step or (len(first),), "unread"
    return step, data.dtype.kind if data.dtype.kind in "uifb" else "text"


class _Says:
    """What an episode says of itself: in its own attributes, its data group's or its file's, or as an array of one."""

    def __init__(self, held: Any, top: Any, found: Mapping) -> None:
        self._of: dict = {}
        for key, item in found.items():
            if item.size == 1 and key.rsplit("/", 1)[-1] in (*_TASK, *_FPS):
                self._of.setdefault(key.rsplit("/", 1)[-1], item[()] if not item.shape else item[(0,) * item.ndim])
        for each in {id(g): g for g in (top, top.parent, held)}.values():
            for key, value in each.attrs.items():
                self._of.setdefault(key, value)
        for whole in ("problem_info", "ep_meta", "env_args"):
            said = _text(self._of.get(whole))
            with contextlib.suppress(ValueError, TypeError):
                self._of[whole] = json.loads(said)

    def task(self) -> Optional[str]:
        nested = [each for each in (self._of.get("problem_info"), self._of.get("ep_meta")) if isinstance(each, dict)]
        for held in (*nested, self._of):
            for key in _TASK:
                said = held.get(key)
                said = "".join(said) if isinstance(said, list) and all(isinstance(s, str) for s in said) else said
                if text := " ".join((_text(said) or "").split()):
                    return text
        return None

    def fps(self) -> Optional[float]:
        env = self._of.get("env_args")
        env = env if isinstance(env, dict) else {}
        run, sim = (env.get(k) if isinstance(env.get(k), dict) else {} for k in ("env_kwargs", "sim_args"))
        for held in (self._of, run):
            for key in _FPS:
                if value := _number(held.get(key)):
                    return value
        step, every = _number(sim.get("dt")), _number(sim.get("decimation"))
        return round(1 / (step * every), 3) if step and every else None

    def success(self) -> Optional[bool]:
        said = self._of.get("success")
        return bool(said) if isinstance(said, (bool, np.bool_)) else None


def _text(value: Any) -> Optional[str]:
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.reshape(-1)[0]
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return str(value) if isinstance(value, str) else None


def _number(value: Any) -> Optional[float]:
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.reshape(-1)[0]
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        return None
    return float(value) if np.isfinite(value) and value > 0 else None


# --- what of a recording is what --------------------------------------------------------------------------------------
def chosen(found: Sequence, *, action: Optional[Sequence] = None, state: Optional[Sequence] = None,
           cameras: Optional[Mapping] = None, swap: bool = False) -> Plan:
    """The Plan for the recordings `found`, by what most of them hold: as their recorder's names say it, but for what
    their owner said, each array by its name or the last part of it. Unnamed, whose `lacks` says which, where neither
    says what the action or the state is; InvalidRequest for a name that is not there."""
    like = most(found)
    did, was, seen = _known(like.arrays)
    unread = [f"{key} is {'x'.join(map(str, step))} a step" for key, (step, kind) in like.arrays.items()
              if kind == "unread" and not key.startswith("next_obs/")]
    if unread and not cameras and not seen:                 # without its cameras a dataset teaches a blind robot
        raise InvalidRequest(f"{like.name} has pictures in a form that is not read: {', '.join(unread[:4])}",
                             hint="keep them as height x width x 3 of uint8, or as JPEG or PNG")
    did = did if action is None else tuple(_named(like, key) for key in action)
    was = was if state is None else tuple(_named(like, key) for key in state)
    if did is None or was is None:
        raise Unnamed(like, [*["action"] * (did is None), *["state"] * (was is None)])
    return Plan(did, was, {name: _named(like, key, pictures=True) for name, key in cameras.items()} if cameras else
                seen, swap)


def most(found: Sequence) -> Recording:
    """A recording that holds what most of `found` do: one odd file is not what the others are held to."""
    kinds = Counter(frozenset(r.arrays.items()) for r in found)
    most = kinds.most_common(1)[0][0]
    return next(r for r in found if frozenset(r.arrays.items()) == most)


def _known(arrays: Mapping) -> tuple:
    """(the action's arrays, the state's, the cameras) that the names of a known recorder tell; None for what they do
    not."""
    cameras = {name: key for key, name in _camera_names(arrays).items()}
    if "observations/qpos" in arrays:                                                       # ALOHA's, ACT's
        did = next(((name,) for name in ("action", "actions") if name in arrays), None)
        if did is None and not any(_MOVED.search(name) for name in arrays):
            did = ()                                                                        # it kept none, by any name
        return did, ("observations/qpos",), {n: k for n, k in cameras.items() if k.startswith(_CAMERAS)}
    did, was = ("actions",) if "actions" in arrays else None, None
    for names in _STATES:
        if all(name in arrays for name in names):
            both = [name.replace("robot0", "robot1") for name in names if "robot0" in name]
            was = (*names, *(both if both and all(n in arrays for n in both) else ()))
            break
    return did, was, cameras


def _camera_names(arrays: Mapping) -> dict:
    """{each array of pictures: the last part of its name}, the whole of it where two end the same. What a simulator
    shows after the step (robomimic's next_obs) is no camera's of its own."""
    held = [key for key, (_, kind) in arrays.items() if kind == "picture" and not key.startswith("next_obs/")]
    last = Counter(key.rsplit("/", 1)[-1] for key in held)
    out = {}
    for key in held:
        short = key.rsplit("/", 1)[-1]
        # RoboTwin's pictures are vision/<camera>/colors: the camera's name is the part before
        out[key] = short if last[short] == 1 and short not in ("colors", "rgb", "color") else \
            key.rsplit("/", 2)[-2] if key.count("/") else short
    return out if len(set(out.values())) == len(out) else {key: key.replace("/", ".") for key in held}


def _named(like: Recording, name: str, *, pictures: bool = False) -> str:
    """The array of `like` that its owner calls `name`: by the whole of its name, or the last part where one ends so."""
    held = [key for key, (_, kind) in like.arrays.items()
            if (kind == "picture") == pictures and kind not in ("text", "unread")]
    match = [name] if name in held else [key for key in held if key.endswith("/" + name)]
    if len(match) == 1:
        return match[0]
    raise InvalidRequest(f"{like.name} has {'more than one' if match else 'no'} {name}"
                         + (f": {', '.join(match)}" if match else
                            f" among its {'pictures' if pictures else 'numbers'}: {', '.join(held) or 'it has none'}"))


def size(one: Recording, names: Sequence) -> int:
    """How many numbers the arrays `names` of a recording are, joined."""
    return sum(int(np.prod(one.arrays[name][0], dtype=int)) for name in names)


def unlike(one: Recording, like: Recording, plan: Plan) -> Optional[str]:
    """Why the recording `one` cannot be in a dataset with the others, which are as `like` is; None where it can."""
    if one.wrong:
        return one.wrong
    for name in (*plan.action, *plan.state, *plan.cameras.values()):
        now, was = one.arrays.get(name), like.arrays[name]
        if now is None:
            return f"no {name}"
        if now != was:
            sizes = ["x".join(map(str, held)) or "1" for held, _ in (now, was)]
            return f"{name} is {sizes[0]}, and {sizes[1]} in the others"
    return None


# --- its steps --------------------------------------------------------------------------------------------------------
class Steps:
    """A recording open to be read: `action` and `state`, a row a step, and pictures()."""

    def __init__(self, held: Any, one: Recording, plan: Plan) -> None:
        self._top, self._one, self._plan = held[one.group] if one.group else held, one, plan
        self.state = self._rows(plan.state)
        # what was never commanded is taken for where the robot was next, and at the last step for where it stayed
        self.action = self._rows(plan.action) if plan.action else np.concatenate([self.state[1:], self.state[-1:]])

    def _rows(self, names: Sequence) -> np.ndarray:
        self._sized(names)
        parts = [np.asarray(self._top[name][()], np.float32).reshape(self._one.length, -1) for name in names]
        rows = np.concatenate(parts, axis=1) if parts else np.zeros((self._one.length, 0), np.float32)
        bad = np.flatnonzero(~np.isfinite(rows).all(axis=1))
        if bad.size:
            raise ValueError(f"a NaN in {' or '.join(names)}, at frame {bad[0]}")
        return rows

    def _sized(self, names: Sequence) -> None:
        """ValueError for more numbers than a recording has: a file of a few kB can say that it holds any many."""
        many = sum(self._top[name].size for name in names)
        if many > _NUMBERS:
            raise ValueError(f"{' and '.join(names)} say they hold {many:,} numbers, more than a recording has")

    @property
    def id(self) -> str:
        """What tells this recording from any other, wherever its file is put and whatever it is called: its numbers."""
        return hashlib.sha256(self.state.tobytes() + self.action.tobytes()).hexdigest()[:32]

    def numbers(self, name: str) -> Optional[np.ndarray]:
        """Another of its arrays, a row a step; None where it has none of that name."""
        there = name in self._one.arrays
        self._sized([name] * there)
        return np.asarray(self._top[name][()], np.float64).reshape(self._one.length, -1) if there else None

    def pictures(self) -> Iterator[dict]:
        """{camera: an RGB picture, or whatever the robot's program had in its place} of each step."""
        cameras = {name: _pictures(self._top[key], key) for name, key in self._plan.cameras.items()}
        for at in range(self._one.length):
            shown = {}
            for name, each in cameras.items():
                try:
                    picture = next(each)
                except (ValueError, OSError) as exc:
                    raise ValueError(f"frame {at} of {self._plan.cameras[name]} cannot be read: {exc}") from None
                shown[name] = np.ascontiguousarray(picture[..., ::-1]) if self._plan.swap else picture
            yield shown


@contextlib.contextmanager
def steps(one: Recording, plan: Plan) -> Iterator[Steps]:
    """The recording `one` open, as Steps. ValueError, saying what, for what of it cannot be read."""
    try:
        held = _opened(one.path)
    except OSError as exc:
        raise ValueError(_broken(exc)) from None
    with held:
        try:
            read = Steps(held, one, plan)
        except (OSError, RuntimeError, KeyError) as exc:
            raise ValueError(_broken(exc)) from None
        yield read                              # what goes wrong of the one who reads it is not this file's


def _pictures(data: Any, key: str) -> Iterator[np.ndarray]:
    raw = data.ndim == 4
    opened = None if raw else _Encoded("bgr24" if key.startswith(_CAMERAS) else "rgb24")
    row = int(np.prod(data.shape[1:], dtype=np.int64)) or 1
    many = max(1, _BLOCK // row)
    if data.chunks:                                                 # whole chunks: each is read from the disk once
        many = max(data.chunks[0], many // data.chunks[0] * data.chunks[0])
    for at in range(0, data.shape[0], many):
        for held in data[at:at + many]:
            yield held if raw else opened(held)


class _Encoded:
    """A camera's JPEG or PNG pictures as arrays, one decoder for all: a new one a picture takes ten times as long."""

    def __init__(self, order: str = "rgb24") -> None:
        self._order, self._codecs = order, {}

    def __call__(self, held: Any) -> np.ndarray:
        try:
            import av
        except ImportError:
            raise MissingPackage("compressed pictures are read with av, which is not installed",
                                 hint="pip install -U sequence-ai, on Python 3.10 or later") from None
        # padded with zeros to the longest, which neither format ends in. The lengths ALOHA's recorder keeps beside them
        # are in the order it was given its cameras in, not in that of their names
        data = bytes(held).rstrip(b"\0")
        kind = "png" if data.startswith(b"\x89PNG") else "mjpeg" if data.startswith(b"\xff\xd8\xff") else None
        if kind is None:
            raise ValueError("it is no JPEG or PNG" if data else "it is empty")
        if kind == "mjpeg" and not data.endswith(b"\xff\xd9"):
            raise ValueError("the end of its JPEG is missing")
        codec = self._codecs.get(kind)
        if codec is None:
            codec = self._codecs[kind] = av.CodecContext.create(kind, "r")
        try:
            return codec.decode(av.Packet(data))[0].to_ndarray(format=self._order)
        except (av.error.FFmpegError, IndexError) as exc:
            raise ValueError(f"its picture is broken ({type(exc).__name__})") from None


def rate(state: np.ndarray, speeds: np.ndarray) -> Optional[float]:
    """The steps a second at which the joints' positions `state` move as fast as their own `speeds` say; None where they
    hardly move, or the two do not belong together."""
    moved, said = (state[2:] - state[:-2]).astype(np.float64) / 2, speeds[1:-1].astype(np.float64)
    moving = np.abs(said) > 0.05
    if moving.sum() < 100 or not np.isfinite(said).all():
        return None
    moved, said = moved[moving], said[moving]
    if np.corrcoef(moved, said)[0, 1] < 0.8:
        return None
    return float((moved * said).sum() / (moved ** 2).sum())
