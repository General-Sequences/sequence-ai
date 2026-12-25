# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""A user-written robot loop for the quickstart, with a pretend seven-joint arm."""
import itertools
import sys
import time

import numpy as np

import sequence_ai
from sequence_ai.errors import Unavailable

url_user = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
joints_user = np.zeros(7, dtype=np.float32)
frames_user = itertools.count()                         # the pretend camera's frame numbers: 0, 1, 2, ...
# what your arm's joints take: move() writes no row outside low and high, nor one that moves a joint past max_step
limits_user = {"unit": "rad", "low": [-3.14] * 7, "high": [3.14] * 7, "max_step": 0.1}


def read_obs_user():
    """Read the camera and joints where your robot is each time it asks for an answer."""
    image_user = np.full((224, 224, 3), 128, dtype=np.uint8)    # the pretend camera: a gray picture with a
    image_user[:, next(frames_user) % 224] = 255                 # white line one pixel further along each frame
    return {"image": image_user, "state": joints_user.copy()}


def move_user(command_user):
    """Write a joint target to your motors: move() calls it with each row it checked. The pretend arm moves there."""
    joints_user[:] = command_user
    print("joints", " ".join(f"{joint_user:.2f}" for joint_user in joints_user))


def hold_user():
    """Keep the arm still while your loop waits to try again, and as it ends. The pretend arm stays where it is."""
    print("hold")


# Seconds the arm may hold with no answer before the loop stops.
wait_user = 300

with sequence_ai.connect(url_user, observe=read_obs_user, move=move_user, limits=limits_user) as policy_user:
    # The step of each answer at which this loop asks for the next one, as your policy declares it.
    replan_user = policy_user.action_chunk_replan_at
    if replan_user is None:
        raise SystemExit("This policy declares no action_chunk_replan_at: declare it on @sequence_ai.policy, or set "
                         "replan_user here to the step of each answer at which your loop asks for the next one.")
    policy_user.reset(joints_user)                      # where the arm is: the first row is measured from here
    try:
        played_user, again_user, answered_user = 0, False, time.monotonic()
        while played_user < 45:
            asked_user = time.monotonic()
            try:
                rows_user = policy_user.act()
            except Unavailable as error_user:
                # Put your robot into its hold state before deciding whether to try another act.
                hold_user()
                if time.monotonic() - answered_user >= wait_user:
                    raise
                print(error_user, file=sys.stderr)
                time.sleep(1)                           # an act can raise at once: ask once a second
                continue
            answered_user = time.monotonic()
            # An answer that took as long as its rows play is for moments gone by: hold, and play
            # the answer to a fresh observation instead, however long that one takes.
            if not again_user and time.monotonic() - asked_user >= len(rows_user) / policy_user.hz:
                hold_user()
                again_user = True
                continue
            again_user = False
            # This loop chooses how many rows to use before asking again and when to send them.
            count_user = min(replan_user, len(rows_user), 45 - played_user)
            tick_user = time.monotonic()
            for command_user in rows_user[:count_user]:
                policy_user.move(command_user)          # checked, then move_user(command_user)
                # The next row's time is counted from this one's, so a sleep that ends late does not slow the rows.
                tick_user = max(tick_user + 1 / policy_user.hz, time.monotonic())
                time.sleep(max(0, tick_user - time.monotonic()))
            played_user += count_user
    finally:
        # Ctrl+C, an error, or the 45 rows played: whatever ends the loop, the arm holds first.
        hold_user()
    # The 45 rows played and the arm holding: the episode ends. Ctrl+C or an error has left the loop already.
    policy_user.end_episode()
