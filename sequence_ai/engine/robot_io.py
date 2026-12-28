"""Read and describe the raw training frames of a policy that declares use_robot_io()."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from sequence_ai.base.contract.robot_io import infer_robot_io
from sequence_ai.errors import InvalidRequest

from .lerobot import Episodes
from .lerobot_check import read_info, says_nothing

_PROFILE_ENV = "SEQ_TRAINING_ROBOT_IO"
SAMPLES_FILE = "robot-samples.json"
_SAMPLES_MAX = 1 << 20
_VECTOR_FIELDS = {
    "state": ("key", "feature", "shape", "names", "units"),
    "action": ("key", "feature", "shape", "names", "units", "mode", "grippers"),
}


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


def said_of(policy: type) -> Mapping:
    """What `policy`'s module says of it in TRAINING_ROBOT_IO, which the platform reads too; {} where it says nothing.
    "task": False, it is told no instruction; "cameras_any_order": True, it tells none of its cameras from another."""
    says = getattr(sys.modules.get(policy.__module__), "TRAINING_ROBOT_IO", None)
    return says if isinstance(says, Mapping) else {}


def profile_for(folder: Path, *, cameras: Mapping[str, str] | None = None, supplied: dict | None = None,
                says: Mapping | None = None) -> dict:
    """Resolve the contract from local metadata. A platform selection must still fit that metadata. `says`: said_of the
    policy it is for."""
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
    profile, unresolved = infer_robot_io(info, cameras=chosen, overrides=overrides)
    if says.get("task") is False:
        del profile["task"]
    if pinned is not None:
        available = {view["feature"]: view for view in profile["cameras"]}
        profile["cameras"] = [{**available[feature], "role": None} if role is None else available[feature]
                              for feature, role in pinned.items() if feature in available]
    keys = [camera["key"] for camera in profile["cameras"]]
    if len(keys) != len(set(keys)) or {"state", "task", "prompt"}.intersection(keys):
        raise InvalidRequest(f"{folder}: give each camera a distinct name apart from state, task and prompt.")
    if unresolved:
        issues = " ".join(f'{one["message"]}' + (
            f' Choose from {", ".join(one["choices"])}.' if one.get("choices") else "") for one in unresolved)
        raise InvalidRequest(f"{folder}: {issues}")
    if supplied is not None:
        _check_profile(folder, supplied, profile)
    # of the policy, and not of the recording, which was checked above: as the platform read it, where it did
    if (says if supplied is None else supplied).get("cameras_any_order") is True:
        profile["cameras_any_order"] = True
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


def _check_profile(folder: Path, supplied: dict, profile: dict) -> None:
    seen = {key: supplied.get(key) for key in profile}
    if "task" not in supplied:
        seen["task"] = profile.get("task")
    for lane, fields in _VECTOR_FIELDS.items():
        seen[lane] = {key: value for key, value in supplied[lane].items() if key in fields}
    seen["cameras"] = [{key: camera.get(key) for key in ("key", "feature", "role", "shape")}
                       for camera in supplied["cameras"]]
    different = [key for key, value in profile.items() if seen[key] != value]
    if different:
        raise InvalidRequest(f"{folder}: the local recording disagrees with its platform robot I/O contract in "
                             f"{', '.join(different)}. Re-select the recording before training.")


class RobotEpisodes(Episodes):
    """LeRobot's raw units, under the observation keys the trained policy will declare."""

    def __init__(self, folder: Path, *, profile: dict, horizon: int) -> None:
        state, action = profile["state"], profile["action"]
        names = {camera["key"]: camera["feature"] for camera in profile["cameras"]}
        super().__init__(folder, hz=profile["fps"], horizon=horizon,
                         state_column=state["feature"], action_column=action["feature"],
                         camera_columns=set(names.values()))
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
        seen = {"state": self._state[i].copy(), "task": self.asked(i)}
        for key, source in self._images.items():
            image = self._picture(source, episode, i)
            shape = self._sent.get(source, {}).get("shape")
            seen[key] = image[:shape[0], :shape[1]] if shape else image
        return seen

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
        identity = [super().fingerprint(**kwargs), self._profile]
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:32]


def statistics(data: Any, profile: dict, among: np.ndarray | None) -> dict:
    """Fill ranges and task frequencies from the exact examples offered to the loss."""
    columns = data.columns()
    frames = np.arange(len(data)) if among is None else among
    acted = frames if among is None else data.acted(frames)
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
