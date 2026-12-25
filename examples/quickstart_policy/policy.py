# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
Quickstart, GPU side: a policy as a class. Put your model where `infer_user` returns. In its place, a stand-in that
turns each of the arm's 7 joints 0.01 further a step from where the robot says it is, so a robot that plays its answers
moves on and on.

    sequence serve examples/quickstart_policy        # every address of this machine, port 8000

@sequence_ai.policy says how its answers play: hz, the steps a second; action_chunk_valid_len, the steps of an answer
the robot plays; action_chunk_replan_at, the step at which it asks for the next. @sequence_ai.sample is an episode as
the robot plays it, which the server warms the model up on before it says it is ready. @sequence_ai.infer answers the
latest observation with its actions, one a step: an array, its first dimension time. docs/quickstart.md walks through it
with examples/quickstart_robot.py.
"""
import numpy as np

import sequence_ai


@sequence_ai.policy(hz=15, action_chunk_valid_len=8, action_chunk_replan_at=5)
class QuickstartPolicy_user:
    @sequence_ai.sample
    def sample_user(self):
        observation_user = {"image": np.zeros((224, 224, 3), dtype=np.uint8), "state": np.zeros(7, dtype=np.float32)}
        return [("observe", observation_user), ("act",)] * 3          # an observation, then an act, three times

    @sequence_ai.infer
    def infer_user(self, observation_user):
        joints_user = observation_user["state"]                     # your model here: the next 10 steps, 7 joints each
        steps_user = np.arange(1, 11, dtype=np.float32)[:, None]    # 1 to 10 steps from now, one a row
        return joints_user + 0.01 * steps_user                       # each joint 0.01 further a step: the arm turns
