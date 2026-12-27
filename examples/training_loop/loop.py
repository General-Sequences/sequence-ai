# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
Your own training loop, whole: deploy a policy, let the robot work and record it, label each try, train on all of it,
and again. On this computer, with no GPU, no account and nothing to download, in about 2 minutes:

    pip install 'sequence-ai[train]' torch
    python examples/training_loop/loop.py

    round 0: it reached 0 of 40 cups
    round 1: it reached 8 of 40 cups
    round 2: it reached 30 of 40 cups
    round 3: it reached 38 of 40 cups

The policy begins untrained. Each round the arm tries 40 cups it has not seen, and a person shows it 8 of those it
missed. Your robot goes in the place of Arm_user, your model in that of Reach_user. `--gpu L4` trains and deploys on
GS's platform instead, billed by the second.
"""
import argparse
import contextlib
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import sequence_ai

NAME_user = "loop-example"
CUPS_user, SHOWN_user = 40, 8                           # a round: the cups it tries, and how many a person shows it
STEPS_user = 10                                         # the steps of an answer; a try is two answers long
DEVICE_user = "cuda" if torch.cuda.is_available() else "cpu"


class Arm_user:
    """In the place of your robot: an arm of two joints, and a cup somewhere it can reach."""

    def __init__(self, seed_user: int) -> None:
        self.random_user = np.random.default_rng(seed_user)

    def begin_user(self, same_cup_user: bool = False) -> None:
        self.joints_user = np.array([0, 1.5], dtype=np.float32)
        if not same_cup_user:
            far_user, angle_user = self.random_user.uniform([0.8, -1.6], [1.6, 1.6])
            self.cup_user = np.array([far_user * np.cos(angle_user), far_user * np.sin(angle_user)], dtype=np.float32)

    def read_user(self) -> dict:                        # what the policy is handed: connect(observe=)
        return {"joints": self.joints_user, "cup": self.cup_user}

    def move_user(self, step_user: np.ndarray) -> None:  # where the joints go next: connect(move=)
        self.joints_user = self.joints_user + np.clip(step_user - self.joints_user, -0.2, 0.2)
        time.sleep(1 / 50)

    def reached_user(self) -> bool:
        links_user = np.cumsum(self.joints_user)
        hand_user = np.array([np.cos(links_user).sum(), np.sin(links_user).sum()])
        return bool(np.linalg.norm(hand_user - self.cup_user) < 0.1)

    def person_user(self) -> np.ndarray:                # where a person who sees the cup would take the joints
        x_user, y_user = self.cup_user
        elbow_user = np.arccos((x_user ** 2 + y_user ** 2) / 2 - 1)
        return np.array([np.arctan2(y_user, x_user) - elbow_user / 2, elbow_user], dtype=np.float32)


@sequence_ai.policy(name=NAME_user, hz=50, action_chunk_valid_len=STEPS_user, action_chunk_replan_at=STEPS_user,
                    image=sequence_ai.Image.debian_slim().uv_pip_install("torch"))  # what GS's platform installs for it
class Reach_user:
    """In the place of your model: the joints and the cup in, where the joints go for the next 10 steps out."""

    def __init__(self) -> None:
        torch.manual_seed(0)                            # the same untrained weights each time
        self.model_user = nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                                        nn.Linear(128, STEPS_user * 2)).to(DEVICE_user)

    def answer_user(self, seen_user: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.model_user(torch.cat([seen_user["joints"], seen_user["cup"]], dim=1)).view(-1, STEPS_user, 2)

    @sequence_ai.sample
    def sample_user(self):
        return [("observe", {"joints": np.zeros(2, np.float32), "cup": np.ones(2, np.float32)}), ("act",)]

    @sequence_ai.concurrent(sizes=[1])                  # a batch of observations in, as the loss is handed them
    @sequence_ai.infer
    @torch.inference_mode()
    def infer_user(self, seen_user: dict[str, torch.Tensor]):
        return self.answer_user(seen_user)

    @sequence_ai.loss(steps=2_000, batch_size=64)
    def loss_user(self, seen_user: dict[str, torch.Tensor], actions, mask):
        off_user = (self.answer_user(seen_user) - actions).square().mean(-1)
        return (off_user * mask).sum() / mask.sum()

    @sequence_ai.optimizer
    def optimizer_user(self, params):
        return torch.optim.AdamW(params, lr=1e-3)


def work_user(policy_user: sequence_ai.Policy, arm_user: Arm_user) -> int:
    """A round on the robot, every step of it recorded: how many cups it reached on its own."""
    reached_user = shown_user = 0
    for _ in range(CUPS_user):
        arm_user.begin_user()
        for _ in range(2):
            for step_user in policy_user.act():
                policy_user.move(step_user)
        won_user = arm_user.reached_user()
        # the try's label: training leaves the failures out. To label it later: sequence_ai.data_label(run, [3, 7], ...)
        policy_user.end_episode(success=won_user)
        reached_user += won_user
        if not won_user and shown_user < SHOWN_user:
            shown_user += 1
            arm_user.begin_user(same_cup_user=True)
            for _ in range(2 * STEPS_user):
                policy_user.move(arm_user.person_user(), intervention=True)     # a step that a person drives
            policy_user.end_episode(success=True)
    return reached_user


def train_user(runs_user: list[Path], gpu_user: str | None) -> str | Path:
    """The policy trained on all that was recorded so far: its weights."""
    if gpu_user:
        sequence_ai.volume_put(runs_user[-1].name, runs_user[-1])
        return sequence_ai.train(Reach_user, dataset=[run_user.name for run_user in runs_user], gpu=gpu_user, max_usd=1)
    out_user = runs_user[-1].with_name(f"trained-{len(runs_user)}")
    return sequence_ai.train(Reach_user, dataset=runs_user, out=out_user, say=lambda line_user: None)


@contextlib.contextmanager
def deployed_user(weights_user: str | Path | None, gpu_user: str | None, log_user: Path):
    """The policy with these weights, for as long as the robot works: what connect() takes."""
    if gpu_user:
        print(f"deploying {NAME_user}: the first time, its image is built, a few minutes", flush=True)
        sequence_ai.deploy(Reach_user, gpu=gpu_user, weights=weights_user)
        yield NAME_user
        return
    serve_user = ["sequence", "serve", __file__, "--host", "127.0.0.1", "--port", "8123", "--token", ""]
    with log_user.open("a") as said_user, subprocess.Popen(
            serve_user + (["--weights", weights_user] if weights_user else []), stdout=said_user,
            stderr=said_user) as server_user:
        try:
            yield "http://127.0.0.1:8123"
        finally:
            server_user.terminate()


def main_user(seed_user: int, gpu_user: str | None) -> None:
    arm_user, folder_user = Arm_user(seed_user), Path(tempfile.mkdtemp(prefix="training-loop-"))
    print(f"recording and training in {folder_user}", flush=True)
    runs_user, weights_user = [], None                  # what the robot recorded, and what the policy learned from it
    for round_user in range(4):
        if round_user:
            weights_user = train_user(runs_user, gpu_user)
        runs_user.append(folder_user / f"{NAME_user}-round-{round_user}")
        with deployed_user(weights_user, gpu_user, folder_user / "serve.log") as where_user, \
                sequence_ai.connect(where_user, observe=arm_user.read_user, move=arm_user.move_user,
                                    record=runs_user[-1]) as policy_user:
            reached_user = work_user(policy_user, arm_user)
        print(f"round {round_user}: it reached {reached_user} of {CUPS_user} cups", flush=True)


if __name__ == "__main__":
    asked_user = argparse.ArgumentParser()
    asked_user.add_argument("--gpu", help="train and deploy on this card of GS's platform, L4 (default: this computer)")
    asked_user.add_argument("--seed", type=int, default=0, help="other cups, in another order (default 0)")
    given_user = asked_user.parse_args()
    import loop  # this file by its name, as the platform imports its policy

    loop.main_user(given_user.seed, given_user.gpu)
