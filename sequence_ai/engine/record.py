# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The robot's record in its episode: episode.state["seq.observations"] - {step: the observation as the robot sent it,
its video, depth and tactile still compressed} - and episode.state["seq.actions"] - {step: what the act after that
step's observation answered} - kept as the episode goes, for a policy whose functions are handed `episode`: about its
last minute. A policy reads its own robot's recent history there, and what it reads of it is a copy of its own
(engine.owned): what it writes into one reaches neither the record nor any later read - but for the compressed `data`
of its video, depth and tactile items, handed as it is kept, which is to be decoded and never written into. A frame of
it is decoded with sequence_ai.base.codec.marked.frames. A deployment's worker and a policy server of your own keep it
alike, this one module in both.

In one sentence: a frame reaches the server (an observation streamed) → frame() keeps it at its step and notes when → an
act's answer → answer() keeps it at the step of the newest observation before it → trim() lets the steps kept longer
than RECORD_S go, oldest first, and the steps after them up to their video's next keyframe (a frame there has nothing to
decode from) → what a server saves of an episode takes the rest of episode.state as state_of() makes it storable - what
the policy kept, and seq.plans, neither of them cut.

WHY the record lives in episode.state: the observations are the robot's state, and each answer is appended to it as it
leaves, so a policy and its plan read the robot's recent history where they read everything else of the episode.
Compressed, not decoded: a minute of decoded camera frames is hundreds of megabytes, and a policy decodes the frames it
reads. The policy's own keys are made storable once, at the episode's end: copying them off a GPU every step would hold
up the act.

WHY a minute, counted in time: the record keeps only the recent past - a recorder that wants every step reads each as it
comes - and neither the machine's memory nor a size decides it.
"""
from __future__ import annotations

import sys
import time
from collections import Counter, OrderedDict, defaultdict
from typing import Any

import numpy as np

from .owned import Steps

OBSERVATIONS, ACTIONS, PLANS = "seq.observations", "seq.actions", "seq.plans"
# How long a step stays in the record: about the episode's last minute, its oldest steps going first.
RECORD_S = 60.0
# How many steps past those the record lets go at most while it looks for a keyframe to begin at.
_ANCHOR_STEPS = 120
# torch's float types numpy has no dtype for: stored as float32 (torch is looked up, never imported, here)
_NARROW_FLOATS = ("bfloat16", "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")


class Record:
    """One episode's record kept count of: its steps in order, each with when it was first kept (time.monotonic()), and
    the newest observation's step."""

    __slots__ = ("kept_at", "last_step")

    def __init__(self) -> None:
        self.kept_at: OrderedDict = OrderedDict()
        self.last_step: int | None = None


# What a key of the server's starts with: seq.observations, seq.actions, seq.plans and any it adds. An observation
# holding one would read as the server's.
RESERVED_PREFIX = "seq."


def reserved_refused(value: Any) -> str | None:
    """Why an observation cannot be taken, holding a top-level key of the platform's, or None."""
    if isinstance(value, dict):
        for key in value:
            if isinstance(key, str) and key.startswith(RESERVED_PREFIX):
                return (f'"{key}" is the platform\'s: keys that start with "{RESERVED_PREFIX}" cannot be observed, '
                        "so name it something else")
    return None


def servers_of(episode: Any) -> dict:
    """What the server keeps in an episode's state, beside what its policy keeps there: the robot's record, its plans
    and any key it adds."""
    return {key: value for key, value in episode.state.items()
            if isinstance(key, str) and key.startswith(RESERVED_PREFIX)}


def _steps(episode: Any, key: str) -> Steps:
    """The record at `key` of the episode's state - made, where it holds none or its policy's code put another there."""
    kept = episode.state.get(key)
    if type(kept) is not Steps:
        kept = episode.state[key] = Steps(kept if isinstance(kept, dict) else ())
    return kept


def frame(episode: Any, rec: Record, step: int, value: Any) -> None:
    """An observation of the episode at `step`, as the robot sent it; a step sent again (the robot resends what a worker
    missed) keeps the newer, in its place."""
    _steps(episode, OBSERVATIONS).put(step, value)
    rec.kept_at.setdefault(step, time.monotonic())
    rec.last_step = step if rec.last_step is None else max(rec.last_step, step)
    trim(episode, rec)


def answer(episode: Any, rec: Record, value: Any) -> None:
    """What an act of the episode answered, at the step of the newest observation before it (0 before any); a second act
    at one step keeps the newer answer."""
    step = rec.last_step if rec.last_step is not None else 0
    _steps(episode, ACTIONS).put(step, storable(value)[0])
    rec.kept_at.setdefault(step, time.monotonic())
    trim(episode, rec)


def restored(episode: Any, rec: Record, observations: dict, actions: dict) -> None:
    """The record of an episode that began on another server, as it was saved there (a standby's checkpoint): each
    step's observation and answer back in place, in order, kept from now - its minute counted again from here."""
    now = time.monotonic()
    for step in sorted(set(observations) | set(actions)):
        if step in observations:
            _steps(episode, OBSERVATIONS).put(step, observations[step])
            rec.last_step = step if rec.last_step is None else max(rec.last_step, step)
        if step in actions:
            _steps(episode, ACTIONS).put(step, actions[step])
        rec.kept_at.setdefault(step, now)


def from_keyframe(observations: dict, through: int) -> list:
    """The steps of `observations` a decoder begins at to stand where it stood after `through`: from the newest at or
    before it whose video frames are all keyframes, in order - all of them up to it when none is."""
    steps = sorted(s for s in observations if s <= through)
    for i in range(len(steps) - 1, -1, -1):
        if not _mid_stream(observations[steps[i]]):
            return steps[i:]
    return steps


def trim(episode: Any, rec: Record) -> None:
    """The steps kept longer than RECORD_S let go, oldest first - never the newest - then the steps after them whose
    video starts mid-stream, until one begins at a keyframe (at most _ANCHOR_STEPS more)."""
    now, old = time.monotonic(), 0
    while len(rec.kept_at) > 1 and now - next(iter(rec.kept_at.values())) > RECORD_S:
        _drop(episode, rec, next(iter(rec.kept_at)))
        old += 1
    if not old:
        return
    for _ in range(_ANCHOR_STEPS):
        if len(rec.kept_at) <= 1:
            return
        first = next(iter(rec.kept_at))
        if not _mid_stream(_steps(episode, OBSERVATIONS).kept(first)):
            return
        _drop(episode, rec, first)


def _mid_stream(value: Any) -> bool:
    """Whether an observation holds a video frame that is no keyframe: one a decoder cannot begin at."""
    if isinstance(value, dict):
        if value.get("codec") == "h264" and "kf" in value:
            return not value.get("kf")
        return any(_mid_stream(v) for v in value.values())
    if isinstance(value, list):
        return any(_mid_stream(v) for v in value)
    return False


def _drop(episode: Any, rec: Record, step) -> None:
    _steps(episode, OBSERVATIONS).drop(step)
    _steps(episode, ACTIONS).drop(step)
    rec.kept_at.pop(step, None)


def storable(value: Any, path: str = "") -> tuple[Any, list[str]]:
    """`value` as storage carries it - JSON values, numpy arrays and bytes, none of them in its memory - and the paths
    of what it cannot carry, left out: a torch tensor as a numpy array of its dtype (copied once, wherever it is;
    bfloat16 and the float8 types as float32, complex32 as complex64), a model's fields as a dict, a map's keys as
    strings; a model object, an open file or anything else that is no data is skipped and named."""
    said = _Said()
    kept, _ = _stored(value, path, said)
    return (None if kept is _LEFT_OUT else kept), said.skipped


class _Said:
    """Of a value made storable, the paths of what is left out of it, and of what as_it_was cannot make what it was."""

    __slots__ = ("skipped", "changed")

    def __init__(self) -> None:
        self.skipped: list[str] = []
        self.changed: list[str] = []


_LEFT_OUT = object()
_MAPS = {"OrderedDict": OrderedDict, "Counter": Counter, "defaultdict": defaultdict}
# What a defaultdict makes a missing item of, by its name: another, a function of the policy's, is not told
_FACTORIES = {made.__name__: made for made in (bool, dict, float, int, list, set, str, tuple)}


def _stored(value: Any, path: str, said: _Said) -> tuple[Any, dict | None]:
    """(`value` as storable has it, _LEFT_OUT for one it cannot carry; its type, where what it is made is of another -
    {"is", ...}, JSON itself, which as_it_was reads - None where it is its own)."""
    kind = type(value)
    if isinstance(value, np.generic):
        return value.copy(), {"is": "scalar", "dtype": value.dtype.str}
    if value is None or isinstance(value, (bool, int, float, str)):
        if kind not in (type(None), bool, int, float, str):             # an Enum's member: read back its value alone
            said.changed.append(path or ".")
        return value, None
    if isinstance(value, (bytes, bytearray, memoryview)):
        if kind not in (bytes, bytearray):
            said.changed.append(path or ".")
        # bytes(value) of bytes is value itself, which torch writes into
        return bytes(memoryview(value)), {"is": "bytearray"} if kind is bytearray else None
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            said.skipped.append(path or ".")
            return _LEFT_OUT, None
        if kind is not np.ndarray or value.dtype.names:
            said.changed.append(path or ".")
        return np.array(value, copy=True), {"is": "array", "dtype": value.dtype.str} if value.ndim == 0 else None
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        t = value.detach()
        if any(t.dtype == getattr(torch, n, None) for n in _NARROW_FLOATS):
            t = t.float()
        elif t.dtype == getattr(torch, "complex32", None):
            t = t.to(torch.complex64)
        elif t.device.type == "cpu":
            t = t.clone()           # .cpu() of one already there is the same memory: a policy may answer in it again
        try:
            array = t.cpu().numpy()
        except (NotImplementedError, RuntimeError, TypeError):           # a sparse or quantized one, or one of no data
            said.skipped.append(path or ".")
            return _LEFT_OUT, None
        return array, {"is": "tensor", "dtype": str(value.dtype).removeprefix("torch."), "device": str(value.device)}
    dump = getattr(value, "model_dump", None)
    if callable(dump) and hasattr(kind, "model_fields"):
        said.changed.append(path or ".")
        return _stored(dump(mode="python"), path, said)
    if isinstance(value, dict):
        out, keys, types = {}, {}, {}
        for k, v in value.items():
            at, name = f"{path}.{k}" if path else str(k), str(k)
            kept, its = _stored(v, at, said)
            if kept is _LEFT_OUT:
                continue
            if type(k) is not str:
                keys[name] = _key_told(k)
            if name in out or name in keys and keys[name] is _LEFT_OUT:  # 1 beside "1", or a key of a class of its own
                said.changed.append(at)
                keys.pop(name, None)
            out[name] = kept
            types.pop(name, None)
            if its:
                types[name] = its
        its = {**({"keys": keys} if keys else {}), **_alike(types, len(out))}
        if kind.__name__ in _MAPS and kind is _MAPS[kind.__name__]:
            its["is"] = kind.__name__
            made = getattr(value, "default_factory", None)
            if made is not None and _FACTORIES.get(getattr(made, "__name__", "")) is made:
                its["makes"] = made.__name__
            elif made is not None:
                said.changed.append(path or ".")
        elif kind is not dict:
            said.changed.append(path or ".")
        return out, its or None
    if isinstance(value, (list, tuple)):
        out, types = [], {}
        for i, v in enumerate(value):
            kept, its = _stored(v, f"{path}[{i}]", said)
            out.append(None if kept is _LEFT_OUT else kept)
            if its:
                types[str(i)] = its
        if kind not in (list, tuple):
            said.changed.append(path or ".")
        its = {**({"is": "tuple"} if kind is tuple else {}), **_alike(types, len(out))}
        return out, its or None
    said.skipped.append(path or ".")
    return _LEFT_OUT, None


def _alike(types: dict, items: int) -> dict:
    """The types of a list's or a map's items, said once where all of them are alike: {"each"}, else {"of"} by place."""
    if not types:
        return {}
    first = next(iter(types.values()))
    if len(types) == items and all(its == first for its in types.values()):
        return {"each": first}
    return {"of": types}


def _key_told(key: Any) -> Any:
    """A map's key as JSON says it - a number, a bool, None, or a tuple of those and of strings as a list - or
    _LEFT_OUT."""
    if isinstance(key, np.generic) and key.dtype.kind in "biuf":
        key = key.item()                                                 # which finds the same item in a map
    if key is None or type(key) in (bool, int, float, str):
        return key
    if type(key) is tuple:
        told = [_key_told(k) for k in key]
        return _LEFT_OUT if any(k is _LEFT_OUT for k in told) else told
    return _LEFT_OUT


def _key_read(told: Any) -> Any:
    return tuple(_key_read(k) for k in told) if isinstance(told, list) else told


def as_it_was(kept: Any, types: dict | None) -> Any:
    """What storable made of a value, that value again: of the types said beside it (state_of), a tensor on the
    device it was on."""
    if not types:
        return kept
    what = types.get("is")
    if what == "tensor":
        import torch

        return torch.tensor(kept).to(device=types["device"], dtype=getattr(torch, types["dtype"]))
    if what in ("scalar", "array"):
        array = np.asarray(kept, dtype=types["dtype"])
        return array[()] if what == "scalar" else array
    if what == "bytearray":
        return bytearray(kept)
    each, of = types.get("each"), types.get("of") or {}
    if isinstance(kept, list):
        items = [as_it_was(v, each or of.get(str(i))) for i, v in enumerate(kept)]
        return tuple(items) if what == "tuple" else items
    keys = types.get("keys") or {}
    read = {_key_read(keys[k]) if k in keys else k: as_it_was(v, each or of.get(k)) for k, v in kept.items()}
    if what == "defaultdict":
        return defaultdict(_FACTORIES.get(types.get("makes")), read)
    return _MAPS[what](read) if what in _MAPS else read


def state_of(episode: Any) -> dict:
    """What storage keeps of an episode: {"state": every key of episode.state but the record's own two - what the user's
    code kept, and seq.plans - made storable, none of it cut, "skipped": the paths of what could not be} - and, where
    there is any, "types", what as_it_was makes each part of it the type it was by, and "changed", the paths of what
    comes back as another all the same. The record's observations and answers were stored step by step already."""
    said = _Said()
    own = {k: v for k, v in list(episode.state.items()) if k not in (OBSERVATIONS, ACTIONS)}
    kept, types = _stored(own, "", said)
    return {"state": kept, "skipped": said.skipped, **({"types": types} if types else {}),
            **({"changed": said.changed} if said.changed else {})}
