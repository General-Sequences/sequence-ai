# How do I train a policy on my own data?

Add a loss and an optimizer to the class you serve, `@seq.loss` and `@seq.optimizer`, and run `sequence train` on a
LeRobot dataset. One class trains and serves, so the policy learns from observations as it will be handed them. Below,
a small network learns to push a T across a table from LeRobot's 206 demonstrations of it.

## Train it, then serve it

`pip install 'sequence-ai[train]' torch`. Then, as `pusht/policy.py`:

```python
import numpy as np
import torch
from torch import nn

import seq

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


@seq.policy(name="pusht", hz=10, action_chunk_valid_len=STEPS_user, action_chunk_replan_at=8)
class PushT_user:
    def __init__(self):
        self.model_user = Model_user().to(DEVICE_user)

    @seq.sample
    def sample_user(self):
        observation_user = {"observation.image": np.zeros((96, 96, 3), dtype=np.uint8),
                            "observation.state": np.full(2, 256, dtype=np.float32)}
        return [("observe", observation_user), ("act",)] * 3

    @seq.concurrent(sizes=[1, 2, 4, 8])                    # a batch of observations in, as the loss is handed them
    @seq.infer
    @torch.inference_mode()
    def infer_user(self, observations_user: dict[str, torch.Tensor]):
        return self.model_user(observations_user["observation.image"], observations_user["observation.state"])

    @seq.loss(steps=1_000, batch_size=64)
    def loss_user(self, observations_user: dict[str, torch.Tensor], actions, mask):
        planned_user = self.model_user(observations_user["observation.image"], observations_user["observation.state"])
        off_user = ((planned_user - actions) / 100).square().mean(-1)
        return (off_user * mask).sum() / mask.sum()        # past an episode's end there is nothing to learn

    @seq.optimizer
    def optimizer_user(self, params):
        return torch.optim.AdamW(params, lr=1e-3)
```

```bash
sequence train pusht --dataset hf://lerobot/pusht
sequence serve pusht --weights ./pusht-trained
```

It is [`examples/train_policy/policy.py`](../examples/train_policy/policy.py). The training took 6 minutes on the CPU
of an Apple M5 Pro that was busy with other work, and printed:

```text
downloading lerobot/pusht from Hugging Face
training 413K numbers in 12 weights on 25,650 frames, 1,000 steps of 64
step 1 of 1,000  loss 0.5179
step 35 of 1,000  loss 0.3641  3.34 steps/s  5 min left
...
step 1,000 of 1,000  loss 0.1122  3.26 steps/s
trained: `sequence serve pusht --weights pusht-trained` serves it
```

Trained on 191 of the demonstrations, its answers to 152 frames of the other 15 were off by 32.5 on average, on a
table 512 wide; a hand that never moves is off by 50.

## On the robot

The robot sends what the dataset holds, by the same names:

```python
import sequence_ai

policy_user = sequence_ai.connect("http://YOUR_GPU:8000", token="...")
policy_user.wait_until_ready()
policy_user.observe({"observation.image": frame_user, "observation.state": hand_user})
chunk_user = policy_user.act()                              # (16, 2): 16 steps, an x and a y each
```

## The loss

`@seq.loss(steps=1_000, batch_size=64)` trains on 1,000 batches of 64 frames. The method takes:

- **The observations**, its first argument, as `@seq.infer` is handed a batch of them: each array with one more axis in
  front, text a list. Annotated `dict[str, torch.Tensor]`, the arrays are tensors, on the GPU where there is one.
- **`actions`**, a torch tensor, `(batch_size, steps, numbers a step)`: what was done from each observation on, for
  `action_chunk_valid_len` steps. For a model that answers more than are played, say how many:
  `@seq.loss(steps=..., batch_size=..., action_chunk_len=50)`.
- **`mask`**, where it has it: `(batch_size, steps)`, False past an episode's end, where the last action is repeated.
- **`success`**, where it has it: `(batch_size,)`, whether each comes from [a success](#failures).

It returns one number, or that and more to log: `return loss_user, {"pixels": pixels_user}`.

## LoRA

With `@seq.lora`, the policy's weights stay as they are and two small matrices on each linear layer are trained.
Without that line, every weight that takes a gradient is.

```python
import seq


class Towels_user:
    def __init__(self, weights_dir):
        self.model_user = load_model_user(weights_dir)

    @seq.lora(rank=16, whole="action_head")                # the action head trained whole, the other layers by a LoRA
    @seq.loss(steps=20_000, batch_size=64)
    def loss_user(self, observations_user, actions):
        return self.model_user.loss_user(observations_user, actions)
```

- `rank=`: the size of the two matrices. `alpha=`: they are scaled by `alpha / rank`, 1 unless you say.
- `on="expert"`: a LoRA on the layers whose name holds it, in place of all.
- `whole="action_head"`: the weights whose name holds it are trained themselves.

`on` and `whole` are regular expressions, and a name is where the weight is on the policy:
`model_user.action_head.0.weight` for `self.model_user.action_head[0]`. One that matches nothing stops the run, which
says how the names begin.

## The optimizer

`@seq.optimizer` is handed the weights that are trained and returns any torch optimizer, or a tuple of several and
their learning rate schedulers, each stepped once a step. One that takes `steps` is handed how many there are.

```python
import torch

import seq


class PushT_user:
    @seq.optimizer(clip_norm=1.0)                          # the gradients scaled down where their norm is above 1
    def optimizer_user(self, params, steps):
        matrices_user = [weight_user for weight_user in params if weight_user.ndim == 2]
        rest_user = [weight_user for weight_user in params if weight_user.ndim != 2]
        muon_user, adamw_user = torch.optim.Muon(matrices_user, lr=1e-3), torch.optim.AdamW(rest_user, lr=1e-3)
        return muon_user, adamw_user, torch.optim.lr_scheduler.CosineAnnealingLR(adamw_user, steps)
```

## Normalize by the data

`@seq.stats` is handed the statistics of the data before the training, and the same again wherever the trained policy
is built to serve: `mean`, `std`, `min`, `max`, `q01` and `q99`, numpy arrays, of `actions` and of each of the
observation's numbers.

```python
import torch

import seq


class PushT_user:
    mean_user, std_user = 0, 1                             # until it is trained

    @seq.stats
    def stats_user(self, stats):
        self.mean_user = torch.as_tensor(stats["actions"]["mean"], device=DEVICE_user)
        self.std_user = torch.as_tensor(stats["actions"]["std"], device=DEVICE_user)

    @seq.infer
    def infer_user(self, observations_user: dict[str, torch.Tensor]):
        return self.model_user(observations_user) * self.std_user + self.mean_user

    @seq.loss(steps=1_000, batch_size=64)
    def loss_user(self, observations_user: dict[str, torch.Tensor], actions):
        wanted_user = (actions - self.mean_user) / self.std_user
        return (self.model_user(observations_user) - wanted_user).square().mean()
```

## What only the training needs

A constructor that takes `training` is handed True by `sequence train`, and nothing by `sequence serve`:

```python
class Towels_user:
    def __init__(self, weights_dir, *, training=False):
        self.model_user = load_model_user(weights_dir)
        if training:
            self.model_user.gradient_checkpointing_enable()     # less memory, and slower
```

## Datasets

`--dataset` takes a LeRobot dataset, v3.0 or v2.1: a folder, or `hf://org/name`, `hf://org/name@revision` for one of
its revisions.

- **Names.** An observation holds what the dataset does, by the same names: `observation.state`, an array;
  `observation.images.top`, `(height, width, 3)` uint8 RGB; and `task`, the episode's instruction. Depth saved as
  16-bit or float images comes as it was saved, `(height, width)`.
- **Rate.** Its frames a second are a whole multiple of the policy's `hz`: 30 train a policy at 30, 15 or 10.
- **Several.** Repeat `--dataset` to train on them together. Two whose names or shapes differ are refused, with what
  differs.
- **Your robot's own runs.** A dataset `sequence data export` wrote has the names your robot sent. The robot has to
  observe at every step it plays: with one frame an act, the dataset's rate is below the policy's and it is refused.

`sequence data show ./demos` says what a dataset holds, a folder or `hf://org/name`:

```text
./demos: LeRobot v3.0, 206 episodes, 25,650 frames, 42 min 45 s at 10 frames a second
  cameras: observation.image 96x96
  numbers: observation.state 2, action 2
  labels: 206 not labelled
  tasks: Push the T-shaped block onto the T-shaped target. (206)
cannot be trained on:
  episode 12: action is nan at frame 5 (data/chunk-000/file-000.parquet)
```

A training leaves such an episode out, by its number, and learns from the others. A column no policy is handed, a depth
video or one of words, is named here and as a training begins, with why.

## Your robot's own units

A teleoperated recording, or a public dataset, is in your robot's own units. Your robot's arm turns it into the
policy's, by a `recorded(self, row)` that returns `(raw, native)`:

```python
import numpy as np

import seq

MOTORS_user = ["shoulder_pan", "shoulder_lift", "elbow_flex",
               "wrist_flex", "wrist_roll", "gripper"]


@seq.arm(name="towels-arm-user")
class TowelsArm_user:
    # what the robot sends -> what the policy reads
    def observation(self, raw_user):
        return {"state": np.radians(raw_user["degrees"]), "top": raw_user["picture"]}

    # what the policy answers -> what the robot is sent
    def action(self, native_user, raw_user):
        return np.degrees(native_user)

    # a frame of the dataset -> what the robot sends, what the policy answers
    def recorded(self, row_user):
        seen_user, sent_user = row_user["observation.state"], row_user["action"]
        raw_user = {"degrees": [seen_user[f"{name_user}.pos"] for name_user in MOTORS_user],
                    "picture": row_user["observation.images.up"]}
        degrees_user = [sent_user[f"{name_user}.pos"] for name_user in MOTORS_user]
        return raw_user, np.radians([degrees_user])
```

`row` is one frame by the dataset's own column names, `raw` that frame as `observation(raw)` takes it, and `native` its
action as the policy answers it. With the arm in `./arm`, a folder, or an arm's name in its place:

```bash
sequence train towels --dataset hf://lerobot/svla_so101_pickplace --arm ./arm
```

What `sequence data export` wrote is in the policy's units already and is read as it is, so both train together. An
SO-101 dataset must hold degrees (`use_degrees=True`).

## Failures

An episode is a failure where the dataset says so: `success` is false in its `meta/episodes`, or a column of its frames,
`next.success`, `is_episode_successful` or `is_success`, is true in other episodes and never in that one. Failures are
left out, and the run says how many. A loss that takes `success` is handed them too, and is where you say what a
failure teaches.

A dataset that labels no episode is all demonstrations. One that labels only some is refused. `sequence data label`
labels them, by their numbers:

```bash
sequence data label ./demos 0-205 --success
sequence data label ./demos 3 7 12-20 --failed
```

## Stop, and go on

Ctrl-C, or a machine told to stop, ends a run with what it has learned, to serve or to go on with:

```text
stopped at step 172 of 1,000, written in pusht-trained
`sequence train pusht --dataset hf://lerobot/pusht` goes on from there
`sequence serve pusht --weights pusht-trained` serves it as it is
```

A checkpoint is written as it trains too, a minute apart or more, for a machine that is gone without a word. A folder
that holds a finished run, or one of another recipe, dataset or weights, is refused: `--out` names another.

## What it writes

The folder is `./<the policy's name>-trained`, or the one `--out` names:

- `trained.safetensors`: the weights training changed, and what `@seq.stats` was handed. The policy above has every
  weight in it, 1.7 MB; with a LoRA it holds the LoRA's matrices and what `whole=` names.
- `log.jsonl`: `step`, `loss`, what else your loss returned, `lr`, `steps_s` and the time `at`, about 1,000 lines a run.
- `checkpoint.pt`, until the run is finished: what the same command goes on from.

The policy is built from the weights it began from, and these go over them. Those the class's `weights=` names are
downloaded; a folder of your own is named beside:

```bash
sequence serve towels --weights ./base --weights ./towels-trained
```

To train on from there, name the folder, and another to write. The new run begins with its weights, by the same
`@seq.lora`, and normalizes by its statistics:

```bash
sequence train pusht --dataset ./more --weights ./pusht-trained --out ./pusht-trained-2
```

## Deploy it

Uploaded to [General Sequences](https://generalsequences.com/docs/deploy/), the folder goes over the policy's own
weights there as it does here:

```bash
sequence volume put towels-v1 ./towels-trained
sequence deploy towels --weights towels-v1 --gpu L4
```

A later deploy without `--weights` keeps it, and says so.

## What it does not train

- **A policy in JAX.** What is trained is a torch module the policy holds, `self.model_user = ...`; one with none is
  refused.
- **What `@seq.observe` keeps.** A policy with it trains on single frames: its loss is handed observations as the robot
  sends them, without the ones before.
