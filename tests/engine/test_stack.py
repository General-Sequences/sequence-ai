# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A @seq.concurrent policy's batch stacked by the server (sequence_ai/engine/stack.py): arrays along a new first axis,
numbers too, text a list; a window whose first axis differs padded, its mask beside it, and pictures of different sizes
or types never one batch; a key not every act sends a list with None where one sent none; and the answer split back one
an act - a list taken as one an act, never one object handed to every act. What a policy is then handed of each act is
test_batch_acts.py's.

    python -m pytest -q tests/engine/test_stack.py
"""
from __future__ import annotations

import numpy as np
import pytest

from sequence_ai.engine import stack


def _act(i, history=2):
    """One act's inputs as infer is handed them: two cameras, a state vector, its instruction, its step, a history."""
    return {"front": np.full((4, 6, 3), i, np.uint8), "wrist": np.full((4, 6, 3), 10 + i, np.uint8),
            "state": np.arange(3, dtype=np.float32) + i, "prompt": f"pick {i}", "step": i,
            "history": np.ones((history, 2), np.float32) * i}


def test_arrays_stack_along_a_new_first_axis_numbers_too_and_text_stays_a_list():
    b = stack.stack([_act(i) for i in range(3)])
    assert b["front"].shape == (3, 4, 6, 3) and b["front"].dtype == np.uint8 and b["front"][2, 0, 0, 0] == 2
    assert b["state"].shape == (3, 3) and b["state"].dtype == np.float32
    assert b["step"].tolist() == [0, 1, 2] and b["prompt"] == ["pick 0", "pick 1", "pick 2"]
    assert "history_mask" not in b                 # every history as long: nothing padded, no mask


def _front(shape, dtype=np.uint8):
    return {"front": np.full(shape, 7, dtype)}


SIZES = "cannot be one batch, as a picture is never padded: send pictures of one size"
TYPES = "cannot be one batch, as a picture's type says what its values are: send pictures of one type"


@pytest.mark.parametrize("one, other, said", [
    (_front((180, 224, 3)), _front((224, 224, 3)),
     rf"front, arrays of shapes \(180, 224, 3\), \(224, 224, 3\) {SIZES}"),
    (_front((180, 224, 3), np.float32), _front((224, 224, 3), np.float32), SIZES),
    (_front((8, 8, 3), np.float32), _front((9, 8, 3), np.float32), SIZES),                 # small ones too
    (_front((224, 224, 6), np.float32), _front((180, 224, 6), np.float32), SIZES),         # any count of channels
    (_front((3, 224, 224)), _front((4, 224, 224)), SIZES),                                 # channels first, one more
    (_front((10, 20)), _front((11, 20)), SIZES),                                           # gray
    (_front((24, 32), np.uint16), _front((30, 32), np.uint16), SIZES),                     # depth, small
    (_front((24, 32), bool), _front((30, 32), bool), SIZES),                               # a mask, small
    (_front((64, 64), np.float32), _front((65, 64), np.float32), SIZES),                   # depth
    (_front((60, 96), np.float32), _front((100, 96), np.float32), SIZES),                  # only one tall enough
    (_front((1, 5, 3), np.float32), _front((4, 5, 3), np.float32), SIZES),                 # a window of three axes
    (_front((96, 96, 3)), _front((96, 96, 3), np.float32), f"arrays of float32, uint8 {TYPES}"),
    (_front((96, 96), np.uint16), _front((96, 96), np.float32), f"arrays of float32, uint16 {TYPES}"),
    (_front((2, 96, 96, 3)), _front((2, 96, 96, 3), np.float32), TYPES),                   # a window of pictures
    (_front((1, 96, 96, 3)), _front((2, 96, 96, 3), np.float32), TYPES),
], ids=["height", "float32", "small", "six channels", "channels first", "gray", "uint16", "bool", "depth",
        "a shorter depth", "three axes",
        "uint8 and float32", "uint16 and float32", "a window's types", "a shorter window's types"])
def test_pictures_of_different_sizes_or_types_are_never_one_batch(one, other, said):
    """Never padded, and never made another type's: each is answered as it is alone, or the error names what to do."""
    for acts in ([one, other], [other, one, one]):
        with pytest.raises(stack.Unstackable, match=f"{said}, or declare .*collate=False"):
            stack.stack(acts)
        with pytest.raises(stack.Unstackable, match=said.split("front, ")[-1]):
            stack.stack([{"images": act} for act in acts])
    assert stack.shape(one) != stack.shape(other)                  # so the acts of each are answered together
    for act in (one, other):
        alike = stack.stack([act, act])
        assert alike["front"].dtype == act["front"].dtype and alike["front"].shape == (2, *act["front"].shape)
        assert list(alike) == ["front"]                            # no mask


@pytest.mark.parametrize("one, other", [
    (_front((5,)), _front((7,))),                                  # a picture's encoded bytes
    (_front((2, 7), np.float32), _front((3, 7), np.float32)),      # a history of states
    (_front((50, 32), np.float32), _front((8, 32), np.float32)),   # what is left of a chunk
    (_front((12, 4096), np.float32), _front((63, 4096), np.float32)),                      # a sentence's embeddings
    (_front((1, 96, 96, 3)), _front((4, 96, 96, 3))),              # frames, the first of an episode fewer
], ids=["bytes", "states", "actions", "embeddings", "frames"])
def test_a_window_is_still_padded_and_masked(one, other):
    lengths = [one["front"].shape[0], other["front"].shape[0]]
    b = stack.stack([one, other])
    assert b["front"].shape == (2, max(lengths), *one["front"].shape[1:]) and b["front"].dtype == one["front"].dtype
    assert b["front_mask"].sum(axis=1).tolist() == lengths and b["front"][0, 0].min() == 7


def test_numbers_of_different_types_that_are_no_picture_are_still_one_batch():
    b = stack.stack([{"state": np.ones(7, np.float32), "gripper": 1, "history": np.ones((2, 7), np.float32)},
                     {"state": np.ones(7), "gripper": 0.5, "history": np.ones((2, 7))}])
    assert b["state"].dtype == b["history"].dtype == np.float64 and b["gripper"].tolist() == [1.0, 0.5]


def test_tensors_are_held_to_the_same():
    torch = pytest.importorskip("torch")
    tall, short = torch.ones(224, 224, 3, dtype=torch.uint8), torch.ones(180, 224, 3, dtype=torch.uint8)
    with pytest.raises(stack.Unstackable, match=SIZES):
        stack.stack([{"front": tall}, {"front": short}])
    with pytest.raises(stack.Unstackable, match=SIZES):
        stack.stack([{"mask": torch.ones(24, 32, dtype=torch.bool)}, {"mask": torch.ones(30, 32, dtype=torch.bool)}])
    for other in (tall.float(), np.ones((224, 224, 3), np.float32)):       # a tensor, or an array beside one
        with pytest.raises(stack.Unstackable, match=f"arrays of float32, uint8 {TYPES}"):
            stack.stack([{"front": tall}, {"front": other}])
    b = stack.stack([{"front": tall, "window": torch.ones(1, 7)}, {"front": tall, "window": torch.ones(3, 7).double()}])
    assert b["front"].dtype == torch.uint8 and b["front"].shape == (2, 224, 224, 3) and "front_mask" not in b
    assert b["window"].dtype == torch.float64 and b["window_mask"].tolist() == [[True, False, False], [True] * 3]
    assert stack.shape({"front": tall}) != stack.shape({"front": tall.float()})


def test_a_first_axis_that_differs_is_padded_with_zeros_and_its_mask_says_what_is_real():
    b = stack.stack([_act(1, history=1), _act(2, history=3), _act(3, history=2)])
    assert b["history"].shape == (3, 3, 2)
    assert b["history_mask"].tolist() == [[True, False, False], [True, True, True], [True, True, False]]
    assert b["history"][0, 1:].tolist() == [[0, 0], [0, 0]] and b["history"][1].tolist() == [[2, 2]] * 3


def test_a_key_not_every_act_sends_comes_as_a_list_with_none_where_one_sent_none():
    """pi05-droid-qwen's robots send a prompt connected to it, none through its planner, and share a batch: the prompt
    comes as a list, None for the act that sent none - and an array no act's own is never made up."""
    b = stack.stack([_act(0), {k: v for k, v in _act(1).items() if k not in ("prompt", "wrist")}])
    assert b["prompt"] == ["pick 0", None] and b["wrist"][0].shape == (4, 6, 3) and b["wrist"][1] is None
    assert b["front"].shape == (2, 4, 6, 3)                          # what both sent, stacked as ever


def test_an_answer_splits_back_one_an_act_and_one_object_is_never_every_acts():
    acts = [_act(i) for i in range(3)]
    b = stack.stack(acts)
    answers = stack.unstack({"actions": b["state"] * 2, "gripper": b["front"][:, 0, 0, 0], "note": "ok"}, 3)
    assert [a["actions"].tolist() for a in answers] == [(r["state"] * 2).tolist() for r in acts]
    assert [int(a["gripper"]) for a in answers] == [0, 1, 2] and [a["note"] for a in answers] == ["ok"] * 3
    assert stack.unstack([{"a": 1}, {"a": 2}], 2) == [{"a": 1}, {"a": 2}]       # a list: one an act already
    with pytest.raises(stack.Unstackable, match="2 rows for a batch of 3 acts"):
        stack.unstack(np.zeros((2, 4)), 3)
    with pytest.raises(stack.Unstackable, match="a list of 1 for a batch of 2 acts"):
        stack.unstack([{"a": 1}], 2)

    class Chunk:                                    # a robot-arm preset's ActionChunk: one act's answer
        pass

    with pytest.raises(stack.Unstackable, match="one Chunk for a batch of 2 acts: answer a list of 2"):
        stack.unstack(Chunk(), 2)


def test_what_cannot_be_one_batch_says_why_and_names_collate_false():
    with pytest.raises(stack.Unstackable,
                       match=r"front, arrays of shapes \(4, 6, 3\), \(5, 7, 3\) cannot be one batch"):
        stack.stack([_act(0), {**_act(1), "front": np.zeros((5, 7, 3), np.uint8)}])
    with pytest.raises(stack.Unstackable, match="one act has int where another has a dict.*collate=False"):
        stack.stack([_act(0), 1])
    with pytest.raises(stack.Unstackable, match="history_mask is a key of the acts already"):
        stack.stack([{**_act(0, history=1), "history_mask": 1}, {**_act(1, history=2), "history_mask": 1}])
