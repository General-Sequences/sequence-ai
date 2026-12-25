# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A policy trained on demonstrations and then served, one class for both: @sequence_ai.loss and @sequence_ai.optimizer
beside @sequence_ai.infer. It pushes a T across a table from one camera, and trains on LeRobot's 206 demonstrations on a
CPU.

    pip install 'sequence-ai[train]' torch
    sequence train examples/train_policy --dataset hf://lerobot/pusht
    sequence serve examples/train_policy --weights ./pusht-trained
"""
import numpy as np
import torch
from torch import nn

import sequence_ai

DEVICE_user = "cuda" if torch.cuda.is_available() else "cpu"
STEPS_user = 16                                        # the steps of an answer, each an x and a y on a table 512 wide


class Model_user(nn.Module):
    """A stand-in for your model: a 96x96 picture and where the hand is in, where it moves next out."""

    def __init__(self) -> None:
        super().__init__()
        self.see_user = nn.Sequential(
            nn.Conv2d(3, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(), nn.Conv2d(64, 64, 3, 2), nn.ReLU(),
            nn.Flatten(), nn.Linear(1024, 256), nn.ReLU())
        self.head_user = nn.Sequential(nn.Linear(256 + 2, 256), nn.ReLU(), nn.Linear(256, STEPS_user * 2))

    def forward(self, picture_user: torch.Tensor, hand_user: torch.Tensor) -> torch.Tensor:
        seen_user = self.see_user(picture_user.movedim(-1, 1).float() / 127.5 - 1)
        moved_user = self.head_user(torch.cat([seen_user, hand_user / 256 - 1], dim=1)).view(-1, STEPS_user, 2)
        return hand_user[:, None] + 100 * moved_user


@sequence_ai.policy(name="pusht", hz=10, action_chunk_valid_len=STEPS_user, action_chunk_replan_at=8,
                    image=sequence_ai.Image.debian_slim().uv_pip_install("torch"))  # what GS's platform installs for it
class PushT_user:
    def __init__(self):
        self.model_user = Model_user().to(DEVICE_user)

    @sequence_ai.sample
    def sample_user(self):
        observation_user = {"observation.image": np.zeros((96, 96, 3), dtype=np.uint8),
                            "observation.state": np.full(2, 256, dtype=np.float32)}
        return [("observe", observation_user), ("act",)] * 3

    @sequence_ai.concurrent(sizes=[1, 2, 4, 8])            # a batch of observations in, as the loss is handed them
    @sequence_ai.infer
    @torch.inference_mode()
    def infer_user(self, observations_user: dict[str, torch.Tensor]):
        return self.model_user(observations_user["observation.image"], observations_user["observation.state"])

    @sequence_ai.loss(steps=1_000, batch_size=64)
    def loss_user(self, observations_user: dict[str, torch.Tensor], actions, mask):
        planned_user = self.model_user(observations_user["observation.image"], observations_user["observation.state"])
        off_user = ((planned_user - actions) / 100).square().mean(-1)
        return (off_user * mask).sum() / mask.sum()        # past an episode's end there is nothing to learn

    @sequence_ai.optimizer
    def optimizer_user(self, params):
        return torch.optim.AdamW(params, lr=1e-3)
