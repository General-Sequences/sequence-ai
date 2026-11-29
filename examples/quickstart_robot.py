# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
Quickstart, robot side: the robot's own loop. Each answer is played a step at a time at the policy's hz, and the next is
asked for in the background a few steps after the last one was, so the robot need not wait for it. As soon as it is in,
the robot goes on with it from the step it has reached; and it is held still while the server cannot answer.

    export SEQ_SERVE_TOKEN=my-token_user             # on both sides: the token the server asks for
    python quickstart_robot.py                       # against `sequence serve examples/quickstart_policy` here
    python quickstart_robot.py http://YOUR_GPU:8000  # against the same policy on your GPU

An answer's first dimension is time: its row i is the step to play i steps after the observation it answers.
docs/quickstart.md walks through it.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import sequence_ai

HZ_USER = 15            # the policy's hz: the steps a second
VALID_USER = 8          # its action_chunk_valid_len: the steps of an answer the robot plays
REPLAN_AT_USER = 5      # its action_chunk_replan_at: the step at which the robot asks for the next answer

url_user = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def observation_now_user() -> dict:
    """Your robot here: its camera's frame and its joints."""
    return {"image": np.full((224, 224, 3), 128, dtype=np.uint8), "state": np.zeros(7, dtype=np.float32)}


def move_user(step_user: np.ndarray) -> None:
    """Your robot here: one step's 7 joint targets."""


def hold_user() -> None:
    """Your robot here: hold still where it is."""


def ask_user(policy_user) -> np.ndarray:
    """The next answer's valid steps."""
    return policy_user.act()["actions"][:VALID_USER]


with sequence_ai.connect(url_user) as policy_user, ThreadPoolExecutor(1) as background_user:
    policy_user.wait_until_ready()                                         # once, before the robot moves
    policy_user.observe(observation_now_user())
    chunk_user = ask_user(policy_user)
    print(f"the first answer: {len(chunk_user)} steps of {chunk_user.shape[1]} joints, the first {chunk_user[0, :3]}")
    row_user, since_user, played_user = 0, 0, 0            # the row to play next; steps since the last request; in all
    next_user, asked_user = None, 0.0                      # the next answer, and when it was asked for
    tick_user = time.monotonic()                           # when the next step is played
    while played_user < 3 * HZ_USER:                                       # 3 s of steps
        if next_user is None and row_user >= min(REPLAN_AT_USER, len(chunk_user)):
            next_user = background_user.submit(ask_user, policy_user)      # 1. ask early, in the background
            asked_user, since_user = time.monotonic(), 0
        time.sleep(max(0.0, tick_user - time.monotonic()))                 # 2. until the next step's time
        if next_user is not None and (next_user.done() or row_user >= len(chunk_user)):
            try:
                chunk_user, row_user = next_user.result(), since_user      # 3. it is in: on from the step reached
                late_user = time.monotonic() - asked_user >= len(chunk_user) / HZ_USER
            except Exception:                      #    (a dropped link, a restarted server, the policy raising)
                late_user = True
            if late_user:                          # 5. none, or one whose steps' time has passed:
                hold_user()                        #    hold still,
                policy_user.wait_until_ready()     #    wait until the server answers,
                policy_user.observe(observation_now_user())
                chunk_user, row_user = ask_user(policy_user), 0            #    and go on from a fresh answer
            next_user, tick_user = None, max(tick_user, time.monotonic())  #    (after a wait, no hurry to catch up)
            continue
        move_user(chunk_user[row_user])
        row_user, since_user, played_user = row_user + 1, since_user + 1, played_user + 1
        tick_user += 1 / HZ_USER
        policy_user.observe(observation_now_user())                        # 4. the newest observation, each step
    acts_user = policy_user.stats()["latency_us"]["act_us"]
    print(f"{played_user} steps played at {HZ_USER} a second; {acts_user['n']} answers, the slowest in "
          f"{acts_user['max'] / 1000:.1f} ms")
