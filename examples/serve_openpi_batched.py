# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
π0.5 on DROID served by `sequence serve`, the actions robots ask for together answered in one forward pass, faster:
openpi_fast.py beside this file, imported in place of openpi's own create_trained_policy.

    pip install sequence-ai                                      # in openpi's environment, beside openpi
    mkdir my_policy_user
    cp examples/openpi_fast.py examples/serve_openpi_batched.py my_policy_user/
    sequence serve my_policy_user

create_trained_policy loads the checkpoint as openpi's own does, and its policy answers sooner; infer_batch answers
the observations @sequence_ai.concurrent hands over together, each with what `policy.infer` answers it, in the sizes
listed (openpi_fast.py says how, and what it changes). One observation at a time needs no infer_batch:
@sequence_ai.infer returns `self.policy_user.infer(observation)`.
"""
from openpi.policies import droid_policy
from openpi.shared import download
from openpi.training import config as openpi_config

import sequence_ai
from openpi_fast import create_trained_policy, infer_batch  # beside this file, in place of openpi's own

SIZES_USER = (1, 2, 4, 8)         # the batch sizes the model runs at: each compiled once, in the warm-up on the sample


@sequence_ai.policy(hz=15, action_chunk_valid_len=15, action_chunk_replan_at=8)
class Pi05DroidBatched_user:
    def __init__(self):
        # openpi's checkpoint, fetched once into ~/.cache/openpi, from the address openpi's README gives
        checkpoint_dir_user = download.maybe_download("gs://openpi-assets/checkpoints/pi05_droid")
        self.policy_user = create_trained_policy(openpi_config.get_config("pi05_droid"), checkpoint_dir_user)

    @sequence_ai.sample
    def sample_user(self):     # two 224x224 pictures, 7 joint positions, a gripper, a prompt: an act after each
        return [("observe", droid_policy.make_droid_example()), ("act",)] * 3

    @sequence_ai.concurrent(sizes=list(SIZES_USER), collate=False)
    @sequence_ai.infer
    def infer_user(self, observations_user):     # the acts that run together, as a list
        return infer_batch(self.policy_user, observations_user, sizes=SIZES_USER)
