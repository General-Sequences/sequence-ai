"""Read and describe the raw training frames of a policy that declares use_robot_io()."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from sequence_ai.base.contract.robot_io import infer_robot_io, limit_training_cameras
from sequence_ai.errors import InvalidRequest

from .lerobot import _CAMERA, Episodes, trades
from .lerobot_check import VECTOR_FIELDS as _VECTOR_FIELDS
from .lerobot_check import read_capture, read_info, says_nothing

SO_ARMS = ("so_follower", "so100_follower", "so101_follower")   # LeRobot 0.4.3 and newer: the first, for either
_PROFILE_ENV = "SEQ_TRAINING_ROBOT_IO"
SAMPLES_FILE = "robot-samples.json"
_SAMPLES_MAX = 1 << 20


def platform_profile() -> dict | None:
    """The platform's resolved contract, when the launcher gives one."""
    raw = os.environ.get(_PROFILE_ENV)
    if raw is None:
        return None
    try:
        profile = json.loads(raw)
    except (ValueError, RecursionError):
        profile = None
    if not isinstance(profile, dict):
        raise InvalidRequest(f"{_PROFILE_ENV} must hold a robot I/O contract.")
    return profile


def line_up_numbered_axes(profiles: list[dict]) -> list[dict]:
    """Build the local training contract from the recordings' shared axis order."""
    if len(profiles) < 2:
        return profiles
    lined = [{**profile, **{lane: dict(profile[lane]) for lane in _VECTOR_FIELDS}} for profile in profiles]
    anonymous = False
    for lane in _VECTOR_FIELDS:
        axes = [profile[lane] for profile in lined]
        numbered = [axis for axis in axes if axis.get("names_source") == "numbered"]
        if not numbered or any(axis["shape"] != axes[0]["shape"] for axis in axes):
            continue
        named = {tuple(axis["names"]) for axis in axes if axis.get("names_source") != "numbered"}
        if len(named) > 1:
            continue
        names = list(next(iter(named))) if named else numbered[0]["names"]
        for axis in axes:
            axis.update(names=names, names_source="numbered")
        if lane == "action":
            grippers = {tuple(axis["grippers"]) for axis in axes if "grippers" in axis}
            if len(grippers) == 1:
                for axis in numbered:
                    axis.setdefault("grippers", list(next(iter(grippers))))
        anonymous = True
    if anonymous:
        known = {profile["robot_type"] for profile in lined if profile.get("robot_type")}
        hide_type = len(known) <= 1 and any(not profile.get("robot_type") for profile in lined)
        for profile in lined:
            # A match by position leaves the physical arm mapping to its owner.
            profile["arms"] = None
            if hide_type:
                profile["robot_type"] = None
    return lined


def one_robot(one: Mapping, other: Mapping) -> bool:
    """Whether two recordings' contracts are of one robot, recorded the same way, by whichever name LeRobot had for
    it then. Its new one is of two arms, whose old names are not each other's. Units that one of an SO arm's alone
    says are held against the other's own numbers (seq/recorded_units.one_unit), not here."""
    if one.get("robot_type") in SO_ARMS:
        one, other = ({**its, **{lane: {k: v for k, v in its[lane].items() if k != "units" or "units" in beside[lane]}
                                 for lane in _VECTOR_FIELDS}} for its, beside in ((one, other), (other, one)))
    return all(_same(key, one.get(key), other.get(key)) for key in {*one, *other})


def _same(key: str, one: Any, other: Any) -> bool:
    return one == other or (key == "robot_type" and one in SO_ARMS and other in SO_ARMS and SO_ARMS[0] in (one, other))


def roles_and_trades(folder: Path, cameras: Mapping[str, str]) -> tuple[dict, dict]:
    """What `cameras` says of the recording in `folder`: {a role of the policy's: the camera that has it}, and {a
    camera's column: the other's}, of two of its own that trade names. Those are each other's from then on, whatever
    they were, and no role is meant by them."""
    own = {name.removeprefix(_CAMERA): name for name, feature in read_info(folder)["features"].items()
           if feature.get("dtype") in ("video", "image")}
    both = trades({name: other for name, other in cameras.items() if name != other and {name, other} <= own.keys()})
    return ({role: name for role, name in cameras.items() if role not in both},
            {own[name]: own[other] for name, other in both.items()})


def with_names_traded(profile: dict, traded: Mapping[str, str]) -> dict:
    """`profile` once two of its cameras have each other's name (roles_and_trades): how large its pictures are goes with
    each."""
    shapes = {camera["feature"]: camera["shape"] for camera in profile["cameras"]}
    return {**profile, "cameras": [{**camera, "shape": shapes[traded.get(camera["feature"], camera["feature"])]}
                                   for camera in profile["cameras"]]}


def said_of(policy: type) -> Mapping:
    """What `policy`'s module says of it in TRAINING_ROBOT_IO, which the platform reads too; {} where it says nothing.
    "task": False, it is told no instruction; "cameras_any_order": True, it tells none of its cameras from another;
    "most_pixels": 307_200, a picture of more is read as its own shrunk(picture) makes it, here as it is trained
    (shrinking) and by itself as it answers. "max_cameras": 3, its local training takes up to three recorded views."""
    says = getattr(sys.modules.get(policy.__module__), "TRAINING_ROBOT_IO", None)
    return says if isinstance(says, Mapping) else {}


def profile_for(folder: Path, *, cameras: Mapping[str, str] | None = None, supplied: dict | None = None,
                says: Mapping | None = None, keep_robot_type: bool = False) -> dict:
    """Resolve the contract from local metadata. A platform selection must still fit that metadata. `says`: said_of the
    policy it is for. `keep_robot_type` keeps the recording's identity for local compatibility checks."""
    says = says or {}
    info = read_info(folder)
    overrides = {}
    chosen = {}
    pinned = None
    if supplied is not None:
        overrides, chosen, pinned = _selection(supplied, folder)
    for role, name in (cameras or {}).items():
        full = f"observation.images.{name}"
        chosen[role] = full if name not in info["features"] and full in info["features"] else name
    profile, unresolved = infer_robot_io(info, cameras=chosen, overrides=overrides, capture=read_capture(folder))
    if says.get("task") is False:
        del profile["task"]
    if pinned is not None:
        available = {view["feature"]: view for view in profile["cameras"]}
        profile["cameras"] = [{**available[feature], "role": None} if role is None else available[feature]
                              for feature, role in pinned.items() if feature in available]
    elif (maximum := says.get("max_cameras")) is not None:
        if type(maximum) is not int or maximum < 0:
            raise InvalidRequest("TRAINING_ROBOT_IO max_cameras must be a non-negative integer.")
        if len(chosen) > maximum:
            raise InvalidRequest(f"{folder}: this policy accepts up to {maximum} cameras. "
                                 f"You selected {len(chosen)}.")
        if chosen:
            profile["cameras"] = [view for view in profile["cameras"] if view["feature"] in chosen.values()]
        else:
            profile["cameras"] = limit_training_cameras(profile["cameras"], maximum)
    keys = [camera["key"] for camera in profile["cameras"]]
    if len(keys) != len(set(keys)) or {"state", "task", "prompt"}.intersection(keys):
        raise InvalidRequest(f"{folder}: give each camera a distinct name apart from state, task and prompt.")
    if unresolved:
        issues = " ".join(f'{one["message"]}' + (
            f' Choose from {", ".join(one["choices"])}.' if one.get("choices") else "") for one in unresolved)
        raise InvalidRequest(f"{folder}: {issues}")
    if supplied is not None:
        if supplied.get("robot_type") is None:
            profile = checkpoint_profile(profile)
        _check_profile(folder, supplied, profile, info)
    elif not keep_robot_type:
        profile = checkpoint_profile(profile)
    # of the policy, and not of the recording, which was checked above: as the platform read it, where it did
    said = says if supplied is None else supplied
    if said.get("cameras_any_order") is True:
        profile["cameras_any_order"] = True
    if said.get("most_pixels"):
        profile["most_pixels"] = said["most_pixels"]
    return profile


def checkpoint_profile(profile: dict) -> dict:
    """Numbered axes lack the physical mapping older `sequence run` clients assumed from the robot type."""
    if any(profile[lane].get("names_source") == "numbered" for lane in _VECTOR_FIELDS):
        return {**profile, "robot_type": None}
    return profile


def _selection(supplied: dict, folder: Path) -> tuple[dict, dict[str, str], dict[str, str | None]]:
    cameras = supplied.get("cameras")
    if (type(supplied.get("version")) is not int or supplied["version"] != 1
            or not all(isinstance(supplied.get(lane), dict) for lane in _VECTOR_FIELDS)
            or not isinstance(cameras, list) or not all(isinstance(camera, dict) for camera in cameras)):
        raise InvalidRequest(f"{folder}: its platform robot I/O contract has an unknown shape or version.")
    overrides = {lane: {key: value for key, value in supplied[lane].items()
                        if key in fields and key not in ("key", "shape")}
                 for lane, fields in _VECTOR_FIELDS.items()}
    if "arms" in supplied:
        overrides["arms"] = supplied["arms"]
    chosen, pinned = {}, {}
    for camera in cameras:
        role, feature = camera.get("role"), camera.get("feature")
        if not isinstance(feature, str) or feature in pinned:
            raise InvalidRequest(f"{folder}: its platform robot I/O contract must name distinct camera columns.")
        if role is not None:
            if not isinstance(role, str) or role in chosen:
                raise InvalidRequest(f"{folder}: its platform robot I/O contract has an ambiguous camera role.")
            chosen[role] = feature
        pinned[feature] = role
    return overrides, chosen, pinned


def _check_profile(folder: Path, supplied: dict, profile: dict, info: dict) -> None:
    seen = {key: supplied.get(key) for key in profile}
    if "task" not in supplied:
        seen["task"] = profile.get("task")
    for lane, fields in _VECTOR_FIELDS.items():
        seen[lane] = {key: value for key, value in supplied[lane].items() if key in fields}
    seen["cameras"] = [{key: camera.get(key) for key in ("key", "feature", "role", "shape")}
                       for camera in supplied["cameras"]]
    if seen["cameras"] != profile["cameras"]:
        # A job selected before capture dimensions were read still carries the sizes of the encoded video.
        encoded, _ = infer_robot_io(info)
        padded = {camera["feature"]: camera["shape"] for camera in encoded["cameras"]}
        logical = {camera["feature"]: camera["shape"] for camera in profile["cameras"]}
        for camera in seen["cameras"]:
            feature = camera["feature"]
            if feature in logical and camera["shape"] == padded.get(feature):
                camera["shape"] = logical[feature]
    different = [key for key, value in profile.items() if not _same(key, seen[key], value)]
    if different:
        raise InvalidRequest(f"{folder}: the local recording disagrees with its platform robot I/O contract in "
                             f"{', '.join(different)}. Re-select the recording before training.")


@contextlib.contextmanager
def shrinking(policy: Any, data: Any, profile: Mapping | None) -> Iterator[None]:
    """While a run goes on, its data's pictures of more pixels than `policy` reads (most_pixels), each as its own
    shrunk makes it: they are kept so, of 1080p nearly seven in the room of two. Whole again after it, as a robot
    sends them."""
    most, parts = (profile or {}).get("most_pixels"), getattr(data, "parts", (data,))
    large = [one["key"] for one in profile["cameras"]                           # the fewest are its colors
             if math.prod(one["shape"]) // min(one["shape"]) > most] if most else []

    def of(part: RobotEpisodes, camera: str) -> Callable:
        size = part._sizes.get(camera)                      # a video's of an odd size has a line more than was sent
        return policy.shrunk if not size else lambda picture: policy.shrunk(picture[:size[0], :size[1]])

    if large:
        for part in parts:
            part.shrinks = {camera: of(part, camera) for camera in (part._images[key] for key in large)}
    try:
        yield
    finally:
        if large:
            for part in parts:
                del part.shrinks


class RobotEpisodes(Episodes):
    """LeRobot's raw units, under the observation keys the trained policy will declare. `traded`: the columns of its
    cameras that have each other's name (roles_and_trades)."""

    def __init__(self, folder: Path, *, profile: dict, horizon: int, videos: bool = True,
                 traded: Mapping[str, str] | None = None) -> None:
        state, action, self._traded = profile["state"], profile["action"], dict(traded or {})
        names = {one["key"]: self._traded.get(one["feature"], one["feature"]) for one in profile["cameras"]}
        super().__init__(folder, hz=profile["fps"], horizon=horizon,
                         state_column=state["feature"], action_column=action["feature"],
                         camera_columns=set(names.values()), videos=videos)
        example = self.numbers.get(state["feature"])
        if example is None:
            raise InvalidRequest(f"{folder}: its state column {state['feature']} did not yield numeric frames.")
        if tuple(action["shape"]) != self.action.shape[1:]:
            raise InvalidRequest(f"{folder}: its action column does not fit the robot I/O contract.")
        if missing := set(names.values()) - set(self.cameras):
            raise InvalidRequest(f"{folder}: these cameras did not yield images: {', '.join(sorted(missing))}.")
        self._state = example.reshape(len(self), *state["shape"])
        self._images = names
        self._task_key = profile["task"]["key"] if "task" in profile else None
        self._profile = profile

    def _observation(self, i: int) -> dict:
        episode = int(self.episode[i])
        return {"state": self._state[i].copy(), "task": self.asked(i),
                **{key: self._picture(source, episode, i) for key, source in self._images.items()}}

    def for_serving(self, observation: dict) -> dict:
        """A training frame as a robot hands it to the served checkpoint."""
        frame = observation.copy()
        task = frame.pop("task")
        if self._task_key is not None:
            frame[self._task_key] = task
        return frame

    def columns(self) -> dict:
        """The state and the actions of every frame, a frame a row, by where an example has them (Episodes.columns)."""
        return {("state",): self._state, ("actions",): self.action}

    def fingerprint(self, **kwargs) -> str:
        """What tells these recordings, read as their contract says, from others (Episodes.fingerprint)."""
        identity = [super().fingerprint(**kwargs), self._profile, *([self._traded] if self._traded else [])]
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:32]


def statistics(data: Any, profile: dict, among: np.ndarray | None, *, action_chunk_start: int = 0) -> dict:
    """Fill ranges and task frequencies from the exact examples offered to the loss."""
    columns = data.columns()
    frames = np.arange(len(data)) if among is None else among
    shift = {"action_chunk_start": action_chunk_start} if action_chunk_start else {}
    acted = frames if among is None else data.acted(frames, **shift)
    episodes = data.episode
    first = np.flatnonzero(np.r_[True, episodes[1:] != episodes[:-1]])
    start = columns[("state",)][first[np.unique(episodes[frames])]]
    state, action = columns[("state",)][frames], columns[("actions",)][acted]
    if not all(np.isfinite(values).all() for values in (start, state, action)):
        raise InvalidRequest("The robot's recorded state or actions contain non-finite numbers.")
    consecutive = (np.diff(acted) == 1) & (episodes[acted[1:]] == episodes[acted[:-1]])
    steps = _action_steps(action, consecutive)
    return {
        **profile,
        "state": {**profile["state"], "start": {**_bounds(start), "mean": start.mean(0, dtype=np.float64).tolist()},
                  **_bounds(state), "step": _resolution(state)},
        "action": {**profile["action"], **_bounds(action), "step": _resolution(action), "max_step": steps},
        "tasks": _tasks(data, frames),
    }


def save_samples(data: Any, among: np.ndarray | None, out: Path) -> None:
    """Save the first frames of up to three training episodes separately from the checkpoint header."""
    from .thumbnails import _image, _jpeg

    first = []
    offset = 0
    for part in getattr(data, "parts", (data,)):
        end = offset + len(part)
        if isinstance(part, RobotEpisodes) and part._images:
            own = slice(None) if among is None else among[(among >= offset) & (among < end)] - offset
            first.extend((part, int(part.start[episode])) for episode in np.unique(part.episode[own]))
        offset = end
    if not first:
        return

    cameras: dict[str, list[str]] = {}
    sample = {"version": 1, "cameras": cameras}
    size = len(json.dumps(sample, separators=(",", ":")))
    picks = np.linspace(0, len(first) - 1, min(len(first), 3)).round().astype(int)
    for pick in picks:
        part, frame = first[pick]
        observation = part._observation(frame)
        for key in part._images:
            if not _image(observation[key]):
                continue
            jpeg, _, _ = _jpeg(observation[key])
            extra = len(jpeg) + 3                             # quotes and separator
            if key not in cameras:
                extra += len(json.dumps(key)) + 4              # new key and list delimiters
            if size + extra > _SAMPLES_MAX:
                continue
            cameras.setdefault(key, []).append(jpeg)
            size += extra
    if not cameras:
        return
    file = tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=out, delete=False)
    temp = Path(file.name)
    try:
        with file:
            json.dump(sample, file, separators=(",", ":"))
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, out / SAMPLES_FILE)
    finally:
        temp.unlink(missing_ok=True)


def _bounds(values: np.ndarray) -> dict:
    return {"min": values.min(0).tolist(), "max": values.max(0).tolist()}


def _action_steps(action: np.ndarray, consecutive: np.ndarray) -> list:
    if not consecutive.any():
        return [None] * action.shape[1]
    with np.errstate(over="ignore", invalid="ignore"):
        steps = np.abs(np.diff(action.astype(np.float64), axis=0)[consecutive])
        limits = [_furthest(axis[axis > 0]) for axis in steps.T]
    return [float(step) if np.isfinite(step) else None for step in limits]


def _furthest(moves: np.ndarray) -> float:
    """How far one step of an axis goes, but for a gap in a recording, which can put several movements between two
    adjacent rows. Of the steps it moved in alone: a gripper shut at once moves in fewer than one row of a thousand."""
    return min(moves.max(), 1.5 * np.quantile(moves, 0.999)) if len(moves) else 0.0


def _resolution(values: np.ndarray) -> list[float | None]:
    """A consistent, observed per-axis increment. This never identifies a physical unit."""
    epsilon = np.finfo(values.dtype).eps if np.issubdtype(values.dtype, np.floating) else 0.0
    out = []
    for axis in values.T:
        unique = np.unique(axis).astype(np.float64)
        if len(unique) < 8:
            out.append(None)
            continue
        floor = 8 * epsilon * max(1.0, abs(unique[0]), abs(unique[-1]))
        with np.errstate(over="ignore"):
            steps = np.diff(unique)
        smallest = float(steps.min())
        if not _fits_interval(smallest, steps, floor):
            out.append(None)
            continue
        multiples = np.rint(steps / smallest)
        with np.errstate(over="ignore", invalid="ignore"):
            step = (unique[-1] - unique[0]) / multiples.sum()
            positions = (unique - unique[0]) / step
        reliable = np.isfinite(positions).all() and (np.abs(positions - np.rint(positions)) <= 0.02).all()
        out.append(float(step) if reliable else None)
    return out


def _fits_interval(smallest: float, gaps: np.ndarray, floor: float) -> bool:
    if smallest <= floor or not np.isfinite(gaps).all():
        return False
    with np.errstate(over="ignore", invalid="ignore"):
        multiples = gaps / smallest
        return bool((np.abs(multiples - np.rint(multiples)) <= 0.02).all())


def _tasks(data, frames: np.ndarray) -> list[str]:
    counts: Counter[str] = Counter()
    begin = 0
    for part in getattr(data, "parts", (data,)):
        end = begin + len(part)
        selected = frames[(frames >= begin) & (frames < end)] - begin
        ids, uses = np.unique(part._task_index[selected], return_counts=True)
        for task, count in zip(ids, uses):
            if not says_nothing(words := part.tasks.get(int(task))):
                counts[words] += int(count)
        begin = end
    return [words for words, _ in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))]
