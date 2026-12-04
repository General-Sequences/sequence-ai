# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
seq.Episode: an episode as its policy's functions are handed it - the contract's Episode (sequence_base.episode: its
id, steps, phase, state and local) and `arm`, the arm its observations are of, a seq.ArmCard.

    def act_user(self, obs, episode):
        if "ik_user" not in episode.local and episode.arm is not None:          # the arm comes with the first act
            episode.local["ik_user"] = solver_user(episode.arm.model_path("urdf"))   # .id, .card, its model files

In one sentence: the platform says an episode's arm with its acts (the act's `arm`), its server handing it to the
copy that serves the episode (engine.adapter's set_arm) → the episode's Episode holds it from its first act on → its
act function reads episode.arm, and its observe function from then on. An @seq.on_episode start, run as the episode's
first frame comes - before its first act, as a robot observes before it acts - may read None: what a policy readies
for its arm it readies in its first act, in episode.local.

WHY here and not in sequence-base: what an arm is to a policy, a seq.ArmCard, is the SDK's - its JSON and its model
files on the machine that serves the episode - and the copy that makes the Episode is the SDK's engine, so the
contract's Episode stays as it is and this one adds the arm.
WHY the platform's, read and never set: it is which arm the episode's observations come from - the robot's own, or
the one the benchmark built - which is the policy's own arm where the policy names one: an act whose arm is another is
refused, nothing converting one arm into another. None where the platform knows none, as for a robot that names no
arm.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from sequence_base import episode as _contract

if TYPE_CHECKING:
    from seq.arm import ArmCard

__all__ = ["Episode", "answered", "at"]

answered, at = _contract.answered, _contract.at


class Episode(_contract.Episode):
    """One episode, as its policy's functions see it: what sequence_base's Episode holds - `id`, `steps`, `phase`,
    `state` and `local` - and `arm`, the arm its observations are of (a seq.ArmCard), None where the platform knows
    none. `arm` is the platform's, as `id`, `steps` and `phase` are: read, never set."""

    __slots__ = ("_arm",)

    def __init__(self, id: str, arm: Optional[ArmCard] = None) -> None:  # noqa: A002 - the episode's id
        super().__init__(id)
        object.__setattr__(self, "_arm", arm)

    @property
    def arm(self) -> Optional[ArmCard]:
        return self._arm

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "arm":
            raise AttributeError("Episode.arm is the platform's: read it, never set it")
        super().__setattr__(name, value)
