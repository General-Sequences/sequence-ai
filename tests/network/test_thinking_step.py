# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A step a policy answers with "thinking": true - one of the platform's robot-use agents holding the arm still while its
model thinks - comes back to the robot's act() as it was answered: the key kept, nothing refused or dropped, as every
key of an answer is the policy's own.

    python -m pytest -q tests/network/test_thinking_step.py
"""
from __future__ import annotations

import pytest

pytest.importorskip("uvicorn")
pytest.importorskip("httpx")
pytest.importorskip("sequence_ai.base")

import sequence_ai  # noqa: E402
from sequence_ai.engine import serve as serving  # noqa: E402
from tests.network.test_stream import _serving  # noqa: E402

HOLD = {"joints": [0.0] * 6, "gripper": 1.0, "thinking": True}
MOVE = {"joints": [0.1] * 6, "gripper": 0.5}


def test_a_step_held_while_the_model_thinks_comes_back_to_act_as_it_was_answered():
    with _serving(serving.App(lambda o: [HOLD, MOVE])) as url:
        policy = sequence_ai.connect(url)
        try:
            policy.observe({"x": 1})
            assert policy.act() == [HOLD, MOVE]
        finally:
            policy.close()
