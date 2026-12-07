# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
episode.arm: the arm an episode's observations are of, a seq.ArmCard, as the platform says it to the copy that serves
the episode (sequence_ai/engine/adapter.py, set_arm) - for every episode made on the copy, an eval's copy serving one
arm, or for one episode alone, a robot's own - before its first frame or act there, so its @seq.on_episode start reads
it; None where none was said, as for a robot that names no arm. A policy reads it and never sets it.

    python -m pytest -q tests/engine/test_episode_arm.py
"""
from __future__ import annotations

import types

import pytest

pytest.importorskip("sequence_ai.base")

import seq  # noqa: E402
from sequence_ai.base import SeqFlags  # noqa: E402
from sequence_ai.base import episode as contract  # noqa: E402
from sequence_ai.base.contract.policy import ImageSpec, PolicyRegistration, PolicySpec  # noqa: E402
from sequence_ai.engine import adapter, obs_format  # noqa: E402

PANDA = seq.ArmCard({"id": "franka-panda"})
UR5E = seq.ArmCard({"id": "ur5e"})
HOOKED = {SeqFlags.INFER: "act", SeqFlags.OBSERVE: "update", SeqFlags.ON_EPISODE: "on_episode"}


class _Arms:
    """Notes the arm of each episode as its hook and its observe function are handed it; its act function answers its
    id."""

    def __init__(self):
        self.seen = []

    def on_episode(self, episode):
        self.seen.append((episode.phase, episode.id, episode.arm))

    def update(self, obs, episode):
        self.seen.append(("frame", episode.id, episode.arm))

    def act(self, episode):
        return {"arm": episode.arm.id if episode.arm is not None else None}


class _Each:
    """No observe function and no hook, its episodes kept nowhere: each act handed an Episode of its own."""

    def act(self, obs, episode):
        return {"arm": episode.arm.id if episode.arm is not None else None}


def _adapter(cls=_Arms, bindings=None, *, episodes="own") -> adapter.RegisteredAdapter:
    spec = PolicySpec(name="a", gpu="cpu", image=ImageSpec(base="python:3.11-slim"), episodes=episodes)
    reg = PolicyRegistration(spec=spec, handler_ref=f"{__name__}:{cls.__name__}", bindings=bindings or HOOKED)
    a = adapter.RegisteredAdapter(cls, types.SimpleNamespace(registration=reg, cls=cls))
    a.load(None)
    return a


def test_an_episode_says_no_arm_until_the_platform_says_one_and_a_policy_never_sets_it():
    episode = seq.Episode("e1")
    assert episode.arm is None
    assert isinstance(episode, contract.Episode)                  # the contract's Episode, its arm beside
    with pytest.raises(AttributeError, match=r"^Episode\.arm is the platform's: read it, never set it$"):
        episode.arm = PANDA
    with pytest.raises(AttributeError, match=r"episode\.state\['gripper'\]"):
        episode.gripper = "open"                                    # what a policy keeps goes in its state, as ever
    assert seq.Episode("e2", PANDA).arm is PANDA


def test_the_arm_said_for_a_copy_is_every_episodes_there_from_its_start_to_its_end():
    a = _adapter()
    a.set_arm(PANDA)
    a.observe({"x": 1}, episode_id="e1", seq=0)
    assert a.infer(episode_id="e1") == {"arm": "franka-panda"}
    a.episode_reset("e1")
    assert a._inst.seen == [("start", "e1", PANDA), ("frame", "e1", PANDA), ("end", "e1", PANDA)]


def test_the_arm_said_for_one_episode_is_its_alone_and_every_other_has_the_copys():
    a = _adapter()
    a.set_arm(PANDA)
    a.set_arm(UR5E, "robot-2")
    for eid in ("robot-1", "robot-2"):
        a.observe({"x": 1}, episode_id=eid, seq=0)
    assert [a.infer(episode_id=e)["arm"] for e in ("robot-1", "robot-2")] == ["franka-panda", "ur5e"]


def test_an_episode_no_arm_was_said_for_reads_none():
    a = _adapter()
    a.observe({"x": 1}, episode_id="e1", seq=0)
    assert a.infer(episode_id="e1") == {"arm": None}
    assert a._inst.seen[0] == ("start", "e1", None)


def test_an_arm_said_after_its_episode_began_is_read_from_its_next_act():
    a = _adapter()
    a.observe({"x": 1}, episode_id="e1", seq=0)
    a.set_arm(UR5E, "e1")
    assert a.infer(episode_id="e1") == {"arm": "ur5e"}
    assert a._inst.seen[0] == ("start", "e1", None)                 # its start had none


def test_an_episode_taken_on_from_its_saved_state_has_the_arm_said_for_it():
    a = _adapter()
    a.set_arm(UR5E, "e1")
    assert a.restore_episode("e1", state={}, steps=3) is True
    assert a.infer(episode_id="e1") == {"arm": "ur5e"}


def test_an_episode_pushed_out_keeps_its_arm_and_its_robots_end_drops_it():
    a = _adapter(episodes="shared")
    a.set_arm(PANDA)
    a.set_arm(UR5E, "e1")
    a.observe({"x": 1}, episode_id="e1", seq=0)
    for eid in ("e2", "e3"):
        a.observe({"x": 1}, episode_id=eid, seq=0)
        a.infer(episode_id=eid, keep=2)
    assert "e1" not in a._episodes                                   # pushed out: it may go on
    a.observe({"x": 2}, episode_id="e1", seq=1)
    assert a.infer(episode_id="e1", keep=2) == {"arm": "ur5e"}
    a.episode_reset("e1")                                            # its robot's end
    a.observe({"x": 1}, episode_id="e1", seq=0)                      # its id again: an episode of the copy's arm
    assert a.infer(episode_id="e1", keep=2) == {"arm": "franka-panda"}


def test_the_arms_said_are_kept_for_as_many_episodes_as_a_copy_keeps_observations_of():
    a = _adapter()
    a.set_arm(PANDA)
    for n in range(obs_format.EPISODES_KEPT + 1):
        a.set_arm(UR5E, f"e{n}")                                      # their ends never reached the copy
    for eid, arm in (("e0", "franka-panda"), ("e1", "ur5e")):
        a.observe({"x": 1}, episode_id=eid, seq=0)
        assert a.infer(episode_id=eid) == {"arm": arm}


def test_an_act_handed_an_episode_of_its_own_has_the_arm_said_for_it():
    a = _adapter(_Each, {SeqFlags.INFER: "act"}, episodes=None)
    a.set_arm(PANDA)
    a.set_arm(UR5E, "e2")
    for eid in ("e1", "e2"):
        a.observe({"x": 1}, episode_id=eid, seq=0)
    assert [a.infer(episode_id=e)["arm"] for e in ("e1", "e2")] == ["franka-panda", "ur5e"]
