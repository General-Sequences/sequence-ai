# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
One robot's act never fails another's in its batch (sequence_ai/engine/adapter.py infer_batch): what each act of a batch
is handed is read before the policy is called for any, so one whose frame was refused, that has no observation yet,
whose observe function or on_episode raised, or whose inputs its infer does not take fails alone, with its own error,
and the rest are answered by the same call - their episodes one step on, none run twice. Acts that do not stack together
go in calls of their own, each in a size infer is called with, and a call that raises fails its own acts alone. A
picture is handed to the policy as its robot sent it, whatever shares its batch: robots whose pictures differ in any way
are answered as each is alone, to the byte. Then the same through serve(): its robots each get their own answer, and the
policy runs once.

    python -m pytest -q tests/engine/test_batch_acts.py
"""
from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import io
import json
import threading
import types

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("sequence_ai.base")

from sequence_ai.base import SeqFlags  # noqa: E402
from sequence_ai.base.contract.policy import ImageSpec, PolicyRegistration, PolicySpec  # noqa: E402
from sequence_ai.engine.adapter import RegisteredAdapter  # noqa: E402
from sequence_ai.engine.batcher import Failed  # noqa: E402
from sequence_ai.engine.convert import ConversionError  # noqa: E402
from sequence_ai.engine.episodes import PolicyCopy, _Act  # noqa: E402
from sequence_ai.engine.serve import App  # noqa: E402
from sequence_ai.engine.stack import Unstackable, shape  # noqa: E402
from sequence_ai.engine.stream import EpisodeFailed  # noqa: E402
from sequence_ai.network.frames import PictureRefused, screen  # noqa: E402

RESERVED = {"seq.observations": 1}                      # a key of the platform's: a frame holding one is refused


class _Counts:
    """Answers each act with its episode's own count of acts, and keeps the batch of each call: its inputs' rows and its
    episodes. Raises on a call that holds an act saying `break_user`."""

    def __init__(self):
        self.calls = []

    def infer(self, obs, *, episode, seed=None):
        self.calls.append((np.shape(obs["front"]), [e.id for e in episode]))
        if np.any(obs.get("break_user", 0)):
            raise RuntimeError("this call does not run")
        out = []
        for e in episode:
            e.state["acts_user"] = e.state.get("acts_user", 0) + 1
            out.append({"id": e.id, "acts": e.state["acts_user"], "steps": e.steps})
        return out


def _adapter(cls=_Counts, *, sizes=(1, 2, 4), collate=True, bindings=None, episodes="shared") -> RegisteredAdapter:
    spec = PolicySpec(name="p", gpu="cpu", image=ImageSpec(base="python:3.11-slim"), episodes=episodes)
    bound = bindings or {SeqFlags.INFER: "infer"}
    getattr(cls, bound[SeqFlags.INFER]).__seq_concurrent__ = {"sizes": list(sizes), "collate": collate}
    reg = PolicyRegistration(spec=spec, handler_ref=f"{__name__}:{cls.__name__}", bindings=bound)
    a = RegisteredAdapter(cls, types.SimpleNamespace(registration=reg, cls=cls))
    a.load(None)
    return a


def _frame(i: int = 0, size=(4, 6), **more) -> dict:
    return {"front": np.full((*size, 3), i, np.uint8), "step": i, **more}


def _seen(a, **frames) -> None:
    """Each episode's frames, in order: `e1=frame`, or `e1=[frame, ...]`."""
    for eid, given in frames.items():
        for frame in given if isinstance(given, list) else [given]:
            a.observe(frame, episode_id=eid, seq=a._last_seq.get(eid, -1) + 1)


def _batch(a, *ids, params=None) -> list:
    return a.infer_batch(seeds=[None] * len(ids), episode_ids=list(ids), params=params or [None] * len(ids))


def _said(outcomes: list) -> list:
    return [f"{type(o.error).__name__}: {o.error}" if isinstance(o, Failed) else o for o in outcomes]


# ── one act's own failure, before the policy is called ────────────────────────────────────────────────────────────────

def test_an_act_whose_frame_was_refused_fails_alone_and_the_rest_are_answered_by_one_call():
    a = _adapter()
    _seen(a, e1=_frame(1), bad=[_frame(2), RESERVED], e3=_frame(3))
    first, refused, third = _batch(a, "e1", "bad", "e3")
    assert (first, third) == ({"id": "e1", "acts": 1, "steps": 0}, {"id": "e3", "acts": 1, "steps": 0})
    assert isinstance(refused, Failed) and not refused.together
    assert isinstance(refused.error, ConversionError) and refused.error.reason == "reserved_key"
    assert "frame 1 was refused" in str(refused.error)
    assert a._inst.calls == [((2, 4, 6, 3), ["e1", "e3"])]                    # one call, of the two it could answer
    # nothing of the others moved twice: each is one step on, and their next batch is their second
    assert [a._episodes[e].steps for e in ("e1", "bad", "e3")] == [1, 0, 1]
    assert _batch(a, "e1", "e3") == [{"id": "e1", "acts": 2, "steps": 1}, {"id": "e3", "acts": 2, "steps": 1}]


def test_an_act_with_no_observation_yet_fails_alone():
    a = _adapter()
    _seen(a, e1=_frame(1))
    refused, answered = _batch(a, "new", "e1")
    assert answered == {"id": "e1", "acts": 1, "steps": 0} and len(a._inst.calls) == 1
    assert isinstance(refused.error, ConversionError) and refused.error.reason == "no_observation"
    assert "new" not in a._episodes                                           # nothing of it begun by the refused act


def test_an_act_whose_observe_function_raised_fails_alone_beside_one():
    class Observes:
        def __init__(self):
            self.calls = []

        def see(self, obs, *, episode):
            if obs.get("boom"):
                raise KeyError("wrist_user")
            episode.state["seen_user"] = episode.state.get("seen_user", 0) + 1

        def infer(self, *, episode):
            self.calls.append([e.id for e in episode])
            return [e.state["seen_user"] for e in episode]

    a = _adapter(Observes, bindings={SeqFlags.INFER: "infer", SeqFlags.OBSERVE: "see"})
    _seen(a, e1=[{}, {}], bad=[{}, {"boom": True}], e3={})
    outcomes = _batch(a, "bad", "e1", "e3")
    assert outcomes[1:] == [2, 1] and a._inst.calls == [["e1", "e3"]]
    assert _said(outcomes)[0] == "RuntimeError: observe raised at frame 1: KeyError: 'wrist_user'"
    assert not outcomes[0].together and a._episodes["bad"].steps == 0


def test_an_act_whose_camera_the_policy_refused_is_its_robots_error_when_it_goes_alone():
    """In a call of several nobody knows whose picture it was, so the server runs each again alone: there the one
    refused is its robot's to put right, and the other is answered."""
    class Opens:
        def infer(self, obs):
            for camera in obs:
                try:
                    screen(camera["front"])
                except PictureRefused as why:
                    raise ValueError(f"camera `front` is refused: {why}") from None
            return ["acted"] * len(obs)

    a = _adapter(Opens, collate=False)
    picture = io.BytesIO()
    Image.new("RGB", (8, 6)).save(picture, "PNG")
    _seen(a, good={"front": picture.getvalue()}, bad={"front": b"GIF89a" + bytes(32)})
    said = "ConversionError: camera `front` is refused: not a JPEG or PNG image"
    together = _batch(a, "good", "bad")
    assert _said(together) == [said, said] and all(o.together for o in together)
    assert _said(_batch(a, "good")) == ["acted"]
    (alone,) = _batch(a, "bad")
    assert _said([alone]) == [said] and not alone.together and alone.error.reason == "observation"


def test_an_act_whose_episode_could_not_begin_fails_alone():
    class Hooked(_Counts):
        def on_episode(self, episode):
            if episode.phase == "start" and episode.id == "bad":
                raise ValueError("no gripper")

    a = _adapter(Hooked, bindings={SeqFlags.INFER: "infer", SeqFlags.ON_EPISODE: "on_episode"})
    _seen(a, e1=_frame(1))
    a._obs.take("bad", 0, _frame(2))                # observed on this copy with its episode not begun by it
    outcomes = _batch(a, "e1", "bad")
    assert outcomes[0] == {"id": "e1", "acts": 1, "steps": 0} and len(a._inst.calls) == 1
    assert _said(outcomes)[1] == "RuntimeError: @on_episode raised as the episode began: ValueError: no gripper"
    assert "bad" not in a._episodes


@pytest.mark.parametrize("wrong, said", [
    ({"front": np.zeros((4, 6, 3), np.uint8)}, "lack 'state'"),
    ({"front": np.zeros((4, 6, 3), np.uint8), "state": np.zeros(3), "wrist": 1}, "hold 'wrist', which it takes no"),
])
def test_an_act_whose_keys_infer_does_not_take_by_name_fails_alone(wrong, said):
    """Stacked, its missing key would come as a list with None in it, and its extra one would be every act's."""
    class ByName:
        def __init__(self):
            self.calls = []

        def infer(self, front, state):
            self.calls.append((np.shape(front), np.shape(state)))
            return {"first": state[:, 0]}

    a = _adapter(ByName, episodes=None)
    _seen(a, e1={"front": np.zeros((4, 6, 3), np.uint8), "state": np.ones(3)}, bad=wrong,
          e3={"front": np.zeros((4, 6, 3), np.uint8), "state": np.full(3, 3.0)})
    outcomes = _batch(a, "e1", "bad", "e3")
    assert [float(o["first"]) for o in (outcomes[0], outcomes[2])] == [1.0, 3.0]
    assert a._inst.calls == [((2, 4, 6, 3), (2, 3))]
    assert isinstance(outcomes[1].error, ConversionError) and said in str(outcomes[1].error)


def test_a_server_that_could_not_read_an_acts_observation_says_so_in_its_place():
    """A robot-arm preset's server reads each act's latest as its Observation first: one it could not read is handed on
    as Failed, with why."""
    a = _adapter()
    _seen(a, e1=_frame(1), e2=_frame(2))
    unread = ConversionError("inputs are not a robot-arm Observation")
    outcomes = a.infer_batch(seeds=[None] * 2, episode_ids=["e1", "e2"], params=[None] * 2,
                             latest=[Failed(unread), _frame(5)])
    assert outcomes[0].error is unread and outcomes[1] == {"id": "e2", "acts": 1, "steps": 0}


def test_every_act_failing_calls_the_policy_for_none():
    a = _adapter()
    _seen(a, b1=RESERVED, b2=RESERVED)
    outcomes = _batch(a, "b1", "b2", "new")
    assert [o.error.reason for o in outcomes] == ["reserved_key", "reserved_key", "no_observation"]
    assert a._inst.calls == []


def test_an_act_alone_raises_its_own_error_as_before():
    a = _adapter()
    with pytest.raises(ConversionError, match="has no observation yet") as refused:
        a.infer(episode_id="new")
    assert refused.value.reason == "no_observation"
    _seen(a, e1=_frame(1, break_user=1))
    with pytest.raises(RuntimeError, match="this call does not run"):
        a.infer(episode_id="e1")


def test_a_list_handed_infer_holds_the_acts_it_can_answer_in_the_sizes_it_lists():
    """collate=False: infer is called with lists of the sizes it lists alone, so three of a batch of four go as two,
    then one - and a batch none of whose acts failed goes whole, as its server sent it."""
    class Listed:
        def __init__(self):
            self.calls = []

        def infer(self, obs, *, seed, gain=0.5):
            self.calls.append(([o["step"] for o in obs], seed, gain))
            return [o["step"] * 10 for o in obs]

    a = _adapter(Listed, collate=False, episodes=None)
    _seen(a, e1=_frame(1), e2=_frame(2), bad=RESERVED, e4=_frame(4))
    params = [{"gain": 0.9}, None, {"gain": 0.1}, None]
    outcomes = a.infer_batch(seeds=[1, 2, 3, 4], episode_ids=["e1", "e2", "bad", "e4"], params=params)
    assert outcomes[:2] + outcomes[3:] == [10, 20, 40] and isinstance(outcomes[2], Failed)
    assert a._inst.calls == [([1, 2], [1, 2], [0.9, 0.5]), ([4], [4], [0.5])]
    a._inst.calls.clear()
    assert _batch(a, "e1", "e2", "e4") == [10, 20, 40] and a._inst.calls == [([1, 2, 4], [None] * 3, 0.5)]


# ── acts that do not stack together ───────────────────────────────────────────────────────────────────────────────────

def test_acts_whose_cameras_differ_in_size_go_in_calls_of_their_own_each_padded_to_a_listed_size():
    a = _adapter()
    _seen(a, s1=_frame(1), b1=_frame(2, size=(5, 7)), s2=_frame(3), s3=_frame(4))
    assert [o["id"] for o in _batch(a, "s1", "b1", "s2", "s3")] == ["s1", "b1", "s2", "s3"]
    # the three that stack in one call of four rows (the last again), the other alone
    assert a._inst.calls == [((4, 4, 6, 3), ["s1", "s2", "s3"]), ((1, 5, 7, 3), ["b1"])]
    assert [a._episodes[e].steps for e in ("s1", "b1", "s2", "s3")] == [1, 1, 1, 1]


def test_acts_that_stack_by_padding_stay_together_whatever_else_is_in_their_batch():
    class Windows(_Counts):
        def infer(self, obs, *, episode):
            masks = {k: v.tolist() for k, v in obs.items() if k.endswith("_mask")}
            self.calls.append((np.shape(obs["window"]), masks, [e.id for e in episode]))
            return [e.id for e in episode]

    a = _adapter(Windows)
    _seen(a, short={"window": np.ones((1, 2))}, other={"window": np.ones((3, 5))}, long={"window": np.ones((3, 2))})
    assert _batch(a, "short", "other", "long") == ["short", "other", "long"]
    assert a._inst.calls == [((2, 3, 2), {"window_mask": [[True, False, False], [True] * 3]}, ["short", "long"]),
                             ((1, 3, 5), {}, ["other"])]


def test_windows_go_apart_where_infer_takes_no_mask_by_name():
    """Alone each is answered; together the padding's mask is a key infer has no argument for, which refused them
    all."""
    class ByName:
        def __init__(self):
            self.calls = []

        def infer(self, window, state):
            self.calls.append(np.shape(window))
            return {"rows": window.sum(axis=(1, 2))}

    a = _adapter(ByName, episodes=None)
    _seen(a, e1={"window": np.ones((1, 2)), "state": 1}, e2={"window": np.ones((3, 2)), "state": 2},
          e3={"window": np.ones((3, 2)), "state": 3})
    assert [float(o["rows"]) for o in _batch(a, "e1", "e2", "e3")] == [2.0, 6.0, 6.0]
    assert a._inst.calls == [(1, 1, 2), (2, 3, 2)]


def test_an_act_that_stacks_with_nothing_fails_alone_with_why():
    a = _adapter()
    _seen(a, e1=_frame(1, points=[1.0]), bad=_frame(2, points=[]), e3=_frame(3, points=[3.0]))
    first, bad, third = _batch(a, "e1", "bad", "e3")
    assert (first["id"], third["id"]) == ("e1", "e3") and [ids for _, ids in a._inst.calls] == [["e1", "e3"]]
    assert isinstance(bad.error, Unstackable) and "points, one act's list is empty" in str(bad.error)


def test_acts_no_two_of_which_can_go_together_go_one_at_a_time():
    """A mask's key already there refuses the padding of any two, and a call of one each is what is left: no act waits
    for a split that never ends."""
    a = _adapter()
    acts = {f"e{n}": _frame(n, history=np.ones((n, 2)), history_mask=n) for n in (1, 2, 3)}
    _seen(a, **acts)
    assert [o["id"] for o in _batch(a, "e1", "e2", "e3")] == ["e1", "e2", "e3"]
    assert [ids for _, ids in a._inst.calls] == [["e1"], ["e2"], ["e3"]]


def test_acts_that_set_other_parameters_go_apart_and_each_set_splits_by_what_stacks():
    class Gained(_Counts):
        def infer(self, obs, *, episode, gain: float = 1.0):
            self.calls.append((np.shape(obs["front"]), gain, [e.id for e in episode]))
            return [gain] * np.shape(obs["front"])[0]

    a = _adapter(Gained)
    _seen(a, e1=_frame(1), e2=_frame(2), e3=_frame(3, size=(5, 7)), e4=_frame(4))
    outcomes = _batch(a, "e1", "e2", "e3", "e4", params=[{"gain": 2.0}, None, None, {"gain": 2.0}])
    assert outcomes == [2.0, 1.0, 1.0, 2.0]
    assert a._inst.calls == [((2, 4, 6, 3), 2.0, ["e1", "e4"]), ((1, 4, 6, 3), 1.0, ["e2"]),
                             ((1, 5, 7, 3), 1.0, ["e3"])]


def test_what_one_shape_is():
    """Acts of one shape stack, whatever they hold; a camera's size, a key, a list's length and a number in an array's
    place each make another."""
    assert shape(_frame(1)) == shape(_frame(9)) and hash(shape(_frame(1)))
    for other in (_frame(1, size=(5, 7)), _frame(1, prompt="go"), {"front": 1, "step": 1}, {"step": 1}, [1], 1):
        assert shape(_frame(1)) != shape(other)
    assert shape([1.0, 2.0]) != shape([1.0]) and shape("a") == shape("b") != shape(1)


# ── a picture as its robot sent it ────────────────────────────────────────────────────────────────────────────────────

def _handed(value, i):
    """What act `i`'s row of a batch holds: each array's type, its shape and a digest of its bytes, and any other as it
    is - with the names of every key beside them, a mask's too."""
    if isinstance(value, dict):
        return {k: _handed(v, i) for k, v in value.items()}
    if isinstance(value, list):
        return value[i] if not hasattr(value[i], "dtype") else _handed(value[i][None], 0)
    row = np.ascontiguousarray(value[i])
    return [str(row.dtype), list(row.shape), hashlib.sha256(row.tobytes()).hexdigest()[:16]]


class _Handed:
    """Answers each act with what its row of the batch held (_handed), and keeps how many acts each call had."""

    def __init__(self):
        self.calls = []

    def infer(self, obs):
        n = len(next(iter(obs.values())) if not isinstance(next(iter(obs.values())), dict) else obs["step"])
        self.calls.append(n)
        return [_handed(obs, i) for i in range(n)]


def _noise(*shape, dtype=np.uint8, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(1, 256, shape, np.uint8) if dtype == np.uint8 else (rng.random(shape) * 255 + 1).astype(dtype)


HEIGHTS = (180, 224, 240, 200)
PICTURES = {
    "color": lambda i: {"front": _noise(HEIGHTS[i], 224, 3, seed=i)},
    "color, float32": lambda i: {"front": _noise(HEIGHTS[i], 224, 3, dtype=np.float32, seed=i)},
    "color, uint16": lambda i: {"front": _noise(HEIGHTS[i], 224, 3, dtype=np.uint16, seed=i)},
    "small": lambda i: {"front": _noise(8 + i, 8, 3, dtype=np.float32, seed=i)},
    "one channel": lambda i: {"front": _noise(HEIGHTS[i], 224, 1, seed=i)},
    "two cameras' channels": lambda i: {"front": _noise(HEIGHTS[i], 224, 6, dtype=np.float32, seed=i)},
    "gray": lambda i: {"front": _noise(HEIGHTS[i], 224, seed=i)},
    "depth, uint16": lambda i: {"front": _noise(HEIGHTS[i], 224, dtype=np.uint16, seed=i)},
    "depth, float32": lambda i: {"front": _noise(HEIGHTS[i], 224, dtype=np.float32, seed=i)},
    "a person's mask, bool": lambda i: {"front": _noise(HEIGHTS[i], 224, seed=i) > 100},
    "channels first, heights": lambda i: {"front": _noise(3, HEIGHTS[i], 224, seed=i)},
    "channels first, color, gray and with alpha": lambda i: {"front": _noise((3, 1, 4, 3)[i], 96, 128, seed=i)},
    "channels first, float32": lambda i: {"front": _noise((3, 1, 4, 3)[i], 96, 128, dtype=np.float32, seed=i)},
    "inside a dict": lambda i: {"images": {"front": _noise(96, 128, 3, seed=i),
                                           "wrist": _noise(HEIGHTS[i], 224, 3, seed=10 + i)}},
    "in a list of cameras": lambda i: {"images": [_noise(HEIGHTS[i], 224, 3, seed=i + 10 * c) for c in (0, 1)]},
    "as lists of numbers": lambda i: {"front": _noise(4 + i, 5, 3, seed=i).tolist()},
    "beside a mask of its own": lambda i: {"front": _noise(HEIGHTS[i], 224, 3, seed=i),
                                           "front_mask": _noise(HEIGHTS[i], 224, seed=i) > 100},
    "uint8 and float32 of one size": lambda i: {"front": _noise(96, 128, 3, dtype=(np.uint8, np.float32)[i % 2],
                                                               seed=i)},
    "depth, one shorter than a picture's side": lambda i: {"front": _noise((120, 60, 96, 100)[i], 224, seed=i,
                                                                        dtype=np.float32)},
    "small depth, uint16": lambda i: {"front": _noise(24 + i, 32, dtype=np.uint16, seed=i)},
    "a small mask, bool": lambda i: {"front": _noise(24 + i, 32, seed=i) > 100},
    "small depth, float32, its channel an axis": lambda i: {"front": _noise(24 + i, 32, 1, dtype=np.float32, seed=i)},
    "depth, uint16 and float32": lambda i: {"front": _noise(96, 128, dtype=(np.uint16, np.float32)[i % 2], seed=i)},
    "color, float32 and float64": lambda i: {"front": _noise(96, 128, 3, dtype=(np.float32, np.float64)[i % 2],
                                                             seed=i)},
    "a mask, bool and uint8": lambda i: {"front": (_noise(96, 128, seed=i) > 100).astype((bool, np.uint8)[i % 2])},
    "as lists of whole numbers and not": lambda i: {"front": (_noise(4, 5, 3, seed=i) * (1, 0.5)[i % 2]).tolist()},
    "a window, uint8 and float32": lambda i: {"front": _noise(2, 96, 128, 3, dtype=(np.uint8, np.float32)[i % 2],
                                                              seed=i)},
    "a window, heights": lambda i: {"front": _noise(2, HEIGHTS[i], 224, 3, seed=i)},
}


@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("of", PICTURES)
def test_each_act_is_handed_the_pictures_it_is_handed_alone(of, n):
    a = _adapter(_Handed, episodes=None)
    frames = {f"e{i}": {**PICTURES[of](i), "step": i} for i in range(n)}
    _seen(a, **frames)
    alone = [_batch(a, episode)[0] for episode in frames]
    assert not any(isinstance(one, Failed) for one in alone)
    a._inst.calls.clear()
    assert _batch(a, *frames) == alone


def test_acts_whose_pictures_are_alike_still_go_in_one_call_beside_others():
    """Three pictures of one size go together and the taller one apart, a window beside them padded as ever: what does
    not go as one call is never more than what differs."""
    a = _adapter(_Handed, episodes=None)
    frames = {f"e{i}": {"front": _noise(240 if i == 2 else 224, 224, 3, seed=i), "step": i,
                        "state": np.ones((1 + i % 2, 7), np.float32)} for i in range(4)}
    _seen(a, **frames)
    out = _batch(a, *frames)
    assert a._inst.calls == [4, 1]                                  # three, the last again up to a listed size
    assert [one["front"][1] for one in out] == [[224, 224, 3], [224, 224, 3], [240, 224, 3], [224, 224, 3]]
    assert all("front_mask" not in one for one in out)
    assert [one["state"][1] for one in out] == [[2, 7], [2, 7], [1, 7], [2, 7]]
    assert ["state_mask" in one for one in out] == [True, True, False, True]


def test_a_window_of_pictures_is_padded_in_time_alone():
    """Frames first, an episode's first window is shorter: padded with frames of zeros, its mask saying which are
    real."""
    a = _adapter(_Handed, episodes=None)
    frames = {f"e{i}": {"front": _noise(1 + 2 * i, 96, 128, 3, seed=i), "step": i} for i in range(2)}
    _seen(a, **frames)
    short, long = _batch(a, *frames)
    assert a._inst.calls == [2] and short["front"][1] == long["front"][1] == [3, 96, 128, 3]
    assert long["front"] == _handed(frames["e1"]["front"][None], 0)                      # the longest, as it was sent
    assert short["front_mask"][1] == [3]


def test_a_list_handed_infer_holds_each_picture_as_it_was_sent():
    class Listed:
        def __init__(self):
            self.calls = []

        def infer(self, obs):
            self.calls.append(len(obs))
            return [_handed(o["front"][None], 0) for o in obs]

    a = _adapter(Listed, collate=False, episodes=None)
    frames = {f"e{i}": {"front": _noise(h, 224, 3, seed=i)} for i, h in enumerate(HEIGHTS)}
    _seen(a, **frames)
    assert _batch(a, *frames) == [_handed(f["front"][None], 0) for f in frames.values()] and a._inst.calls == [4]


# ── a call that raises ────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_call_that_raises_fails_its_own_acts_and_those_of_the_other_calls_are_answered():
    """The large cameras' call raises: both its acts come back failed together, neither a step on, while the small ones'
    answers stand."""
    a = _adapter()
    _seen(a, s1=_frame(1), b1=_frame(2, size=(5, 7), break_user=1), s2=_frame(3),
          b2=_frame(4, size=(5, 7), break_user=0))
    s1, b1, s2, b2 = _batch(a, "s1", "b1", "s2", "b2")
    assert (s1["id"], s2["id"]) == ("s1", "s2")
    assert b1.together and b2.together and b1.error is b2.error and str(b1.error) == "this call does not run"
    assert [a._episodes[e].steps for e in ("s1", "b1", "s2", "b2")] == [1, 0, 1, 0]


def test_a_call_of_one_act_that_raises_is_that_acts_own_failure():
    a = _adapter()
    _seen(a, s1=_frame(1), b1=_frame(2, size=(5, 7), break_user=1))
    s1, b1 = _batch(a, "s1", "b1")
    assert s1["id"] == "s1" and str(b1.error) == "this call does not run" and not b1.together


def test_a_whole_batch_whose_call_raises_comes_back_failed_together():
    a = _adapter()
    _seen(a, e1=_frame(1), e2=_frame(2, break_user=1))
    outcomes = _batch(a, "e1", "e2")
    assert [o.together for o in outcomes] == [True, True] and outcomes[0].error is outcomes[1].error
    assert [a._episodes[e].steps for e in ("e1", "e2")] == [0, 0]


def test_an_infer_that_answers_the_wrong_number_fails_its_call():
    class Short:
        def infer(self, obs):
            return ["only one"]

    a = _adapter(Short, collate=False, episodes=None)
    _seen(a, e1=_frame(1), e2=_frame(2))
    outcomes = _batch(a, "e1", "e2")
    assert _said(outcomes) == ["TypeError: a @concurrent infer returns one ActionChunk per observation: 2 in, "
                               "list of 1 out"] * 2 and outcomes[0].together


def test_two_acts_of_one_episode_are_still_refused_as_a_whole():
    a = _adapter()
    _seen(a, e1=_frame(1))
    with pytest.raises(RuntimeError, match="a batch holds two acts of episode e1"):
        _batch(a, "e1", "e1")
    assert a._inst.calls == []


# ── through serve() ───────────────────────────────────────────────────────────────────────────────────────────────────

async def _post(app: App, path: str, body: bytes, kind: str):
    sent, parts = [], [body]

    async def receive():
        if parts:
            return {"type": "http.request", "body": parts.pop(), "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    headers = [(b"content-type", kind.encode()), (b"content-length", str(len(body)).encode())]
    await app({"type": "http", "method": "POST", "path": path, "headers": headers}, receive, send)
    return sent[0]["status"], json.loads(b"".join(m.get("body", b"") for m in sent[1:]))


async def _answers(copy: PolicyCopy, robots: dict, entered: threading.Event, gate: threading.Event, refused=0):
    """Each robot's act after its `robots` frames, all but the first gathered behind it, held in the policy until every
    one of them waits, less the `refused`, which wait for none: what each was answered, (status, body), each one
    answered a second act, and the batcher."""
    from sequence_ai.network import msgpack_io

    app = App(copy.call, batch=copy.batch, copy=copy)

    async def act(episode):
        body = json.dumps({"call": "act", "episode_id": episode, "seq": len(robots[episode])}).encode()
        return await _post(app, "/act", body, "application/json")

    try:
        for episode, frames in robots.items():
            body = {"episode_id": episode, "frames": [{"seq": i, "inputs": f} for i, f in enumerate(frames)],
                    "skipped": []}
            assert (await _post(app, "/observe", msgpack_io.pack(body), msgpack_io.MEDIA_TYPE))[0] == 200
        for episode, frames in robots.items():          # read, before the act that holds up those not yet read
            with contextlib.suppress(EpisodeFailed):
                await app._plane.store.before(episode, len(frames))
        held, *rest = robots
        acts = [asyncio.ensure_future(act(held))]
        while not entered.is_set():
            await asyncio.sleep(0.005)
        acts += [asyncio.ensure_future(act(episode)) for episode in rest]
        while len(app._batcher._open) < len(rest) - refused:
            await asyncio.sleep(0.005)
        gate.set()
        answers = dict(zip(robots, await asyncio.gather(*acts)))
        again = {episode: await act(episode) for episode, (status, _) in answers.items() if status == 200}
        return answers, again, app._batcher
    finally:
        gate.set()
        app.close()


def _held(cls):
    """`cls`, its first call held until `gate`: (the class, entered, gate)."""
    entered, gate = threading.Event(), threading.Event()

    class Held(cls):
        @functools.wraps(cls.infer)               # what it takes, read off its signature, stays the policy's own
        def infer(self, *args, **kwargs):
            if not entered.is_set():
                entered.set()
                gate.wait(10)
            return cls.infer(self, *args, **kwargs)

    return Held, entered, gate


def test_through_serve_robots_whose_cameras_differ_in_size_are_each_answered_and_run_once():
    """Three robots' acts gather behind one held in the policy, one's camera larger: the policy is called once for each
    size, and each robot goes on with the state its one act left - the batch is never run again."""
    cls, entered, gate = _held(_Counts)
    a = _adapter(cls)
    robots = {"held": [_frame(0)], "e1": [_frame(1)], "large": [_frame(2, size=(5, 7))], "e3": [_frame(3)],
              "e4": [_frame(4)]}
    answers, again, batcher = asyncio.run(asyncio.wait_for(_answers(PolicyCopy(a), robots, entered, gate), 30))
    assert {e: (s, b["outputs"]["acts"]) for e, (s, b) in answers.items()} == dict.fromkeys(robots, (200, 1))
    assert [b["outputs"]["acts"] for _, b in again.values()] == [2] * 5        # each went on from its one act
    assert a._inst.calls[:3] == [((1, 4, 6, 3), ["held"]), ((4, 4, 6, 3), ["e1", "e3", "e4"]),
                                 ((1, 5, 7, 3), ["large"])]
    assert batcher.reruns == 0 and batcher.sent[4] == 1


def test_through_serve_robots_whose_pictures_differ_in_height_alone_are_each_answered_as_they_are_alone():
    """Four robots' acts gather behind one held in the policy, every picture of one width and another height."""
    cls, entered, gate = _held(_Handed)
    a = _adapter(cls, episodes=None)
    robots = {f"e{i}": [{"front": _noise(h, 224, 3, seed=i), "step": i}] for i, h in enumerate((96, *HEIGHTS))}
    answers, again, batcher = asyncio.run(asyncio.wait_for(_answers(PolicyCopy(a), robots, entered, gate), 30))
    assert {e: (status, body["outputs"]["front"]) for e, (status, body) in answers.items()} == {
        e: (200, _handed(frame["front"][None], 0)) for e, (frame,) in robots.items()}
    assert {e: body["outputs"] for e, (_, body) in again.items()} == {
        e: body["outputs"] for e, (_, body) in answers.items()}
    assert batcher.sent[4] == 1 and batcher.reruns == 0
    assert a._inst.calls[:5] == [1] * 5                             # each alone, in turn, once


def test_through_serve_a_robot_whose_observation_was_refused_leaves_the_others_answered_and_run_once():
    """The robot whose frame its observe function refused is answered that, its act joining no batch, and the others'
    acts their one call's answers."""
    class Observes:
        def __init__(self):
            self.calls = []

        def see(self, obs, *, episode):
            if obs.get("refuse_user"):
                raise ConversionError("`robot` is 'so101', not 'arx_x5'")
            episode.state["frames_user"] = episode.state.get("frames_user", 0) + 1

        def infer(self, *, episode):
            self.calls.append([e.id for e in episode])
            for e in episode:
                e.state["acts_user"] = e.state.get("acts_user", 0) + 1
            return [{"acts": e.state["acts_user"], "frames": e.state["frames_user"]} for e in episode]

    cls, entered, gate = _held(Observes)
    a = _adapter(cls, bindings={SeqFlags.INFER: "infer", SeqFlags.OBSERVE: "see"})
    robots = {"held": [{}], "e1": [{}, {}], "bad": [{}, {"refuse_user": True}], "e3": [{}], "e4": [{}]}
    answers, again, batcher = asyncio.run(asyncio.wait_for(_answers(PolicyCopy(a), robots, entered, gate, refused=1),
                                                           30))
    status, said = answers.pop("bad")
    assert (status, said["code"], said["details"]) == (400, "invalid_request", {"reason": "observation"})
    assert said["detail"] == "frame 1 was refused: `robot` is 'so101', not 'arx_x5'"
    assert {e: b["outputs"] for e, (_, b) in answers.items()} == {
        "held": {"acts": 1, "frames": 1}, "e1": {"acts": 1, "frames": 2}, "e3": {"acts": 1, "frames": 1},
        "e4": {"acts": 1, "frames": 1}}
    assert [b["outputs"]["acts"] for _, b in again.values()] == [2] * 4
    assert a._inst.calls[:2] == [["held"], ["e1", "e3"]] and batcher.reruns == 0       # sizes [1, 2, 4]: 2, then 1


def test_an_act_the_policy_fails_on_the_example_stops_the_server_saying_why():
    """The warm-up's acts are the example's: one that fails, alone as it may be, is the policy's failure."""
    class Refuses(_Counts):
        def infer(self, obs, *, episode):
            raise ValueError("no such camera")

    copy = PolicyCopy(_adapter(Refuses, sizes=(1, 2)))

    async def go():
        app = App(copy.call, batch=copy.batch, copy=copy, example=_frame(1), cuda_graphs=False, whole_graph=False)
        failed = asyncio.Event()
        app.on_failure = failed.set
        try:
            app._start()
            await failed.wait()
            return str(app.failure), app.ready
        finally:
            app.close()

    assert asyncio.run(asyncio.wait_for(go(), 30)) == ("no such camera", False)


def test_a_batch_that_failed_an_act_is_no_time_of_its_size():
    """Robots are held and seated by what a batch of each size takes: one that answered fewer acts than its size, or
    none, is left out of those times."""
    copy = PolicyCopy(_adapter())
    a = copy._adapter
    _seen(a, e1=_frame(1), e2=_frame(2), bad=RESERVED)

    async def go():
        app = App(copy.call, batch=copy.batch, copy=copy, example=_frame(1), hz=10, action_chunk_valid_len=8)
        added = []
        app._fleet.table.ran = lambda n, ms: added.append(n)
        try:
            handles = [copy.latest(e) for e in ("e1", "e2")]
            assert all(not isinstance(one, Failed) for one in await app._run(handles))
            mixed = await app._run([*handles, _Act("bad")])      # its frame failed after its act joined the batch
            return added, [isinstance(one, Failed) for one in mixed], len(mixed[0])
        finally:
            app.close()

    assert asyncio.run(asyncio.wait_for(go(), 30)) == ([2], [False, False, True], 4)
