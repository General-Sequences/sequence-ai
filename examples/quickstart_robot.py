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


def read_obs_user():
    """Read the camera and joints where your robot is each time it asks for an answer."""
    image_user = np.full((224, 224, 3), 128, dtype=np.uint8)    # the pretend camera: a gray picture with a
    image_user[:, next(frames_user) % 224] = 255                 # white line one pixel further along each frame
    return {"image": image_user, "state": joints_user.copy()}


def move_user(command_user):
    """Send a joint target at your robot's cadence. The pretend arm moves there immediately."""
    joints_user[:] = command_user
    print("joints", " ".join(f"{joint_user:.2f}" for joint_user in joints_user))


def hold_user():
    """Keep the arm still while your loop waits to try again, and as it ends. The pretend arm stays where it is."""
    print("hold")


# Acts in a row that may reach their wait limit before the loop stops.
tries_user = 10

with sequence_ai.connect(url_user, observe=read_obs_user) as policy_user:
    try:
        played_user, again_user, failed_user = 0, False, 0
        while played_user < 45:
            asked_user = time.monotonic()
            try:
                rows_user = policy_user.act()
            except Unavailable as error_user:
                # Put your robot into its hold state before deciding whether to try another act.
                hold_user()
                failed_user += 1
                if failed_user >= tries_user:
                    raise
                print(error_user, file=sys.stderr)
                time.sleep(1 / policy_user.hz)
                continue
            failed_user = 0
            # An answer that took as long as its rows play is for moments gone by: hold, and play
            # the answer to a fresh observation instead, however long that one takes.
            if not again_user and time.monotonic() - asked_user >= len(rows_user) / policy_user.hz:
                hold_user()
                again_user = True
                continue
            again_user = False
            # This loop chooses how many rows to use before asking again and when to send them.
            count_user = min(policy_user.action_chunk_replan_at, len(rows_user), 45 - played_user)
            for command_user in rows_user[:count_user]:
                move_user(command_user)
                time.sleep(1 / policy_user.hz)
            played_user += count_user
    finally:
        # Ctrl+C, an error, or the 45 rows played: whatever ends the loop, the arm holds first.
        hold_user()
    # The 45 rows played and the arm holding: the episode ends. Ctrl+C or an error has left the loop already.
    policy_user.end_episode()
