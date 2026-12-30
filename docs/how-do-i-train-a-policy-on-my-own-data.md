# How do I train a policy on my own data?

Add a loss and an optimizer to the class you serve, `@sequence_ai.loss` and `@sequence_ai.optimizer`, and run
`sequence train` on a LeRobot dataset. One class trains and serves, so the policy learns from observations as it will be
handed them. Below, a small network learns to push a T across a table from LeRobot's 206 demonstrations of it.

## Train it, then serve it

`pip install 'sequence-ai[train]' torch`. Then, as `pusht/policy.py`:

```python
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
table 512 wide; a hand that never moves is off by 50. [`--hold-out`](#test-it-on-episodes-it-did-not-learn-from) says
how far yours is.

On a GPU you added with `sequence gpu add`, copy `pusht-trained` off it and remove it once training ends: it is billed
until you do.

## On the robot

The robot sends what the dataset holds, by the same names:

```python
import sequence_ai

policy_user = sequence_ai.connect("http://YOUR_GPU:8000", token="...")
policy_user.observe({"observation.image": frame_user, "observation.state": hand_user})
chunk_user = policy_user.act()                              # (16, 2): 16 steps, an x and a y each
```

## An official template

[act](https://generalsequences.com/templates/act/) learns one task on any robot arm, from your recordings alone. It reads
their cameras and joints as your dataset has them. Install
[what its image installs](how-do-i-run-a-template-on-my-own-gpu.md#install-what-the-image-installs) first:

```bash
# your key: it downloads the network its eyes begin from
export SEQUENCES_API_KEY=...
sequence init act my_act_user
sequence train my_act_user --dataset ./demos
sequence serve my_act_user --weights my_act_user-trained
```

These two start from a model that has learned from many robots, and learn yours: they read its joints, cameras and
frame rate from your recordings, and answer in the same units. Each episode needs its task in words.

- [pi05-base](https://generalsequences.com/templates/pi05-base/): Physical Intelligence's π0.5, for recordings of up to
  32 numbers a step, with one to three cameras
- [gr00t-base](https://generalsequences.com/templates/gr00t-base/): NVIDIA's GR00T N1.7, for up to 132 numbers a step

These larger templates learn from recordings of the robots listed below. Each README gives its training command and
the cameras and control units it reads.

- [molmoact2-so101](https://generalsequences.com/templates/molmoact2-so101/): Ai2's MolmoAct2, for an SO-100 or SO-101
- [molmoact2-droid](https://generalsequences.com/templates/molmoact2-droid/): Ai2's MolmoAct2, for a Franka Panda with
  DROID's cameras
- [molmoact2-yam](https://generalsequences.com/templates/molmoact2-yam/): Ai2's MolmoAct2, for two YAM arms
- [flex-pi-yam](https://generalsequences.com/templates/flex-pi-yam/): the University of Washington's Flex-π, for two YAM
  arms
- [flux-3-action-so101](https://generalsequences.com/templates/flux-3-action-so101/): Black Forest Labs' FLUX 3 Action,
  for an SO-101
- [flux-3-action-droid](https://generalsequences.com/templates/flux-3-action-droid/): Black Forest Labs' FLUX 3 Action,
  for a Franka Panda with DROID's cameras
- [praxis-1-droid](https://generalsequences.com/templates/praxis-1-droid/): Runway's Praxis-1, for a Franka Panda with
  DROID's cameras
- [gr00t-droid](https://generalsequences.com/templates/gr00t-droid/): NVIDIA's GR00T N1.7, for a Franka Panda with
  DROID's cameras
- [pi05-droid](https://generalsequences.com/templates/pi05-droid/): Physical Intelligence's π0.5, for a Franka Panda
  with DROID's cameras
- [pi05-droid-qwen](https://generalsequences.com/templates/pi05-droid-qwen/): the same π0.5, told each robot's next step
  by Qwen, which is not trained

```bash
sequence init molmoact2-so101 my_molmoact2_user
sequence train my_molmoact2_user --dataset ./demos --arm ./my_molmoact2_user/arm
sequence serve my_molmoact2_user --weights my_molmoact2_user-trained
```

Install what the template's image installs. The MolmoAct2 example uses its arm to read the recording. The two bases, the
two FLUX templates, Praxis-1 DROID and Flex-π read their dataset's columns directly, so their training commands omit
`--arm`.

## The loss

`@sequence_ai.loss(steps=1_000, batch_size=64)` trains on 1,000 batches of 64 frames. The method takes:

- **The observations**, its first argument, as `@sequence_ai.infer` is handed a batch of them: each array with one more
  axis in front, text a list. Annotated `dict[str, torch.Tensor]`, the arrays are tensors, on the GPU where there is
  one, and each batch is there before your loss asks for it.
- **`actions`**, a torch tensor, `(batch_size, steps, numbers a step)`: what was done from each observation on, for
  `action_chunk_valid_len` steps. For a model that answers more than are played, say how many:
  `@sequence_ai.loss(steps=..., batch_size=..., action_chunk_len=50)`.
- **`mask`**, where it has it: `(batch_size, steps)`, False past an episode's end, where the last action is repeated.
- **Earlier frames**, for a policy that reads several: with `observation_offsets=(-10, -5, 0)` in the same line, the
  observations have one more axis after the batch's, of the frames 10 and 5 steps before each one and its own. Before an
  episode begins its first frame is repeated: a loss may take `observation_mask`, `(batch_size, 3)`, False there. For
  actions that begin before the observation too, `action_chunk_start=-10`: `mask` is False there as well.
- **`success`**, where it has it: `(batch_size,)`, whether each comes from [a success](#failures).
- **`intervention`**, where it has it: `(batch_size, steps)`, whether a person drove each step.
- **A column of your dataset**, by its name: [one you added](#a-column-you-added), `advantage` say, at the same steps.

It returns one number, or that and more to log: `return loss_user, {"pixels": pixels_user}`.

## A column you added

An advantage, a reward or a weight of your own for each frame: name the column as one more argument of the loss.

```python
import torch

import sequence_ai


class Towels_user:
    @sequence_ai.loss(steps=20_000, batch_size=64)
    def loss_user(self, observations_user: dict[str, torch.Tensor], actions, mask, advantage):
        off_user = (self.model_user(observations_user) - actions).square().mean(-1)     # (batch_size, steps)
        return (off_user * advantage * mask).sum() / mask.sum()
```

- **What it holds.** A torch tensor, the column at each step of `actions`: `(batch_size, steps)`, or `(batch_size, steps,
  3)` for three numbers a frame. Past an episode's end the last frame's is repeated, where `mask` is False. Fractions are
  float32, whole numbers int64, True and False bool. A fraction that is nan is handed as it is, and the run says so.
- **Its name.** `reward` is the column `reward`, or else the one that ends in it, `next.reward`. Every column of numbers
  can be taken but those the observation holds, `frame_index` too. The first argument is always the observation. In a
  dataset with no name that begins `observation.`, call yours `next.weight`: `weight` would be taken for what the robot
  saw.
- **No default.** An argument with one, `advantage=None`, keeps it, whatever columns there are.
- **Where a dataset has none** the run stops before your policy is built, and says which columns there are. Of several
  datasets, each has it.
- **[Failures](#failures) are left out** all the same: to learn from them too, take `success` as well.

This writes one into a dataset's folder, or writes it anew, with pyarrow, which `pip install 'sequence-ai[train]'`
brings:

```python
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

dataset_user = Path("./demos")
for file_user in sorted(dataset_user.glob("data/*/*.parquet")):
    frames_user = pq.read_table(file_user)                      # a frame a row: its episode_index, its frame_index
    advantage_user = pa.array(advantages_user(frames_user), pa.float32())       # yours: a number for each row
    others_user = [name_user for name_user in frames_user.column_names if name_user != "advantage"]
    pq.write_table(frames_user.select(others_user).append_column("advantage", advantage_user), file_user)

info_user = json.loads((dataset_user / "meta/info.json").read_text())
info_user["features"]["advantage"] = {"dtype": "float32", "shape": [1], "names": None}
(dataset_user / "meta/info.json").write_text(json.dumps(info_user))
```

## LoRA

With `@sequence_ai.lora`, the policy's weights stay as they are and two small matrices on each linear layer are trained.
Without that line, every weight that takes a gradient is.

```python
import sequence_ai


class Towels_user:
    def __init__(self, weights_dir):
        self.model_user = load_model_user(weights_dir)

    @sequence_ai.lora(rank=16, whole="action_head")        # the action head trained whole, the other layers by a LoRA
    @sequence_ai.loss(steps=20_000, batch_size=64)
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

`@sequence_ai.optimizer` is handed the weights that are trained and returns any torch optimizer, or a tuple of several
and their learning rate schedulers, each stepped once a step. One that takes `steps` is handed how many there are.
On a GPU, `torch.optim.AdamW(params, lr=1e-3, fused=True)` takes less memory: without `fused`, each step of torch's
AdamW makes a copy of the weights it moves.

```python
import torch

import sequence_ai


class PushT_user:
    @sequence_ai.optimizer(clip_norm=1.0)                  # the gradients scaled down where their norm is above 1
    def optimizer_user(self, params, steps):
        matrices_user = [weight_user for weight_user in params if weight_user.ndim == 2]
        rest_user = [weight_user for weight_user in params if weight_user.ndim != 2]
        muon_user, adamw_user = torch.optim.Muon(matrices_user, lr=1e-3), torch.optim.AdamW(rest_user, lr=1e-3)
        return muon_user, adamw_user, torch.optim.lr_scheduler.CosineAnnealingLR(adamw_user, steps)
```

## A training step of your own

Each step is one batch: its loss, `backward()`, and each optimizer once. With `@sequence_ai.step` a method of yours takes
it, for several batches a step, two networks in turn, a target network or a moving average:

```python
import copy

import torch

import sequence_ai


class PushT_user:
    def __init__(self):
        self.model_user = Model_user().to(DEVICE_user)
        self.average_user = copy.deepcopy(self.model_user).requires_grad_(False)    # what infer_user answers with

    @sequence_ai.step
    def step_user(self, batches, optimizers):
        for _ in range(4):                                 # four batches, then the optimizer once
            loss_user = self.loss_user(**next(batches))
            (loss_user / 4).backward()
        torch.nn.utils.clip_grad_norm_(self.model_user.parameters(), 1.0)
        optimizers.step()
        with torch.no_grad():
            for slow_user, fast_user in zip(self.average_user.parameters(), self.model_user.parameters()):
                slow_user.lerp_(fast_user, 0.01)
        return loss_user
```

- **`next(batches)`** is the next batch, a dict by the names your loss takes, so `self.loss_user(**batch_user)` is its
  loss. Take any number of them a step, or use one for two losses: `batch_user["actions"]`. They do not end.
- **`optimizers`** is what your `@sequence_ai.optimizer` method returned, a tuple where that is several. Its schedulers
  move once after each step.
- **`n`**, where it takes it, is which step this is, from 1: `n % 2` trains two networks in turn.
- **It returns** what the log says as the loss: a number, or that and more to log, as a loss does.
- **Gradients** are cleared after each step. Call `optimizers.zero_grad()` between two of its own, and clip in it:
  `clip_norm=` is refused beside it.
- **In half precision** `self.loss_user` is computed as it is without a step. What else yours computes goes under a
  `torch.autocast` of its own. Keep an average in float32, `copy.deepcopy(self.model_user).float()`: a small move of a
  number in half precision rounds to none.
- **A target network** is in training mode as a run begins, as each of the policy's modules is. Where it has dropout,
  call `self.target_user.eval()` in your step.

A run that was stopped goes on to the same weights with it too. What your step keeps for the next one is kept in the
policy's torch modules, or on `self`, in tensors, arrays, numbers, text, lists and dicts of them, and objects that hold
them. Anything else, such as an iterator, a `deque` or a random generator of its own, begins anew. Only a weight or a
buffer of a torch module is there where the policy serves.

## Normalize by the data

`@sequence_ai.stats` is handed the statistics of the data before the training, and the same again wherever the trained
policy is built to serve: `mean`, `std`, `min`, `max`, `q01` and `q99`, numpy arrays, of `actions` and of each of the
observation's numbers.

```python
import torch

import sequence_ai


class PushT_user:
    mean_user, std_user = 0, 1                             # until it is trained

    @sequence_ai.stats
    def stats_user(self, stats):
        self.mean_user = torch.as_tensor(stats["actions"]["mean"], device=DEVICE_user)
        self.std_user = torch.as_tensor(stats["actions"]["std"], device=DEVICE_user)

    @sequence_ai.infer
    def infer_user(self, observations_user: dict[str, torch.Tensor]):
        return self.model_user(observations_user) * self.std_user + self.mean_user

    @sequence_ai.loss(steps=1_000, batch_size=64)
    def loss_user(self, observations_user: dict[str, torch.Tensor], actions):
        wanted_user = (actions - self.mean_user) / self.std_user
        return (self.model_user(observations_user) - wanted_user).square().mean()
```

A policy that answers how far to move from where the robot is, as π0.5 does, normalizes by
`stats["relative_actions"]["observation.state"]`: the same six, of every step of `actions` less the `observation.state`
it was answered from. There is one for each of the observation's numbers that has the shape of an action. Past an
episode's end its last action counts again, as the loss is handed it.

`stats["relative_actions_by_step"]["observation.state"]` has the same six for each step of an answer apart, as GR00T
normalizes: arrays with a row for each step, of the examples that have all their steps before the episode's end. It is
not there where no episode is as long as an answer. Where your observation has a key of its own named
`relative_actions` or `relative_actions_by_step`, the statistics under that name are that key's.

```python
import torch

import sequence_ai


class PushT_user:
    low_user, high_user = -1, 1                            # until it is trained

    @sequence_ai.stats
    def stats_user(self, stats):
        moved_user = stats["relative_actions"]["observation.state"]
        self.low_user = torch.as_tensor(moved_user["q01"], device=DEVICE_user)
        self.high_user = torch.as_tensor(moved_user["q99"], device=DEVICE_user)

    @sequence_ai.infer
    def infer_user(self, observations_user: dict[str, torch.Tensor]):
        part_user = (self.model_user(observations_user) + 1) / 2                # 0 at the low end, 1 at the high
        moved_user = self.low_user + part_user * (self.high_user - self.low_user)
        return observations_user["observation.state"][:, None] + moved_user

    @sequence_ai.loss(steps=1_000, batch_size=64)
    def loss_user(self, observations_user: dict[str, torch.Tensor], actions):
        moved_user = actions - observations_user["observation.state"][:, None]
        wanted_user = (moved_user - self.low_user) / (self.high_user - self.low_user) * 2 - 1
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

A network that the training changes, such as a critic or a target network, is made in both: `sequence serve` refuses the
trained policy where one of them has no place. A teacher that nothing changes can be made there.

A policy that starts its own inference engine can declare `pending_trained_weights=False` on its constructor.
When `sequence serve` will apply a training checkpoint on top of the base weights, it passes `True`. The policy can
then start its engine at the end of `@sequence_ai.trained`, once those weights are ready. A checkpoint that already
contains the full model starts in the constructor.

## A policy that answers in JAX

What is trained is a torch module. A policy that answers with something else, in JAX, TensorFlow or an engine of its
own, holds a torch module of the same model where it is built to be trained, and `@sequence_ai.trained` is how it takes
what that one learned. In JAX, which such a policy has installed already (`pip install jax`):

```python
import jax

import sequence_ai


class Towels_user:
    def __init__(self, weights_dir, *, training=False):
        if training:
            self.model_user = load_in_torch_user(weights_dir)       # what your loss trains
        else:
            self.params_user = load_in_jax_user(weights_dir)        # what your infer answers with

    @sequence_ai.trained
    def trained_user(self, changed):
        for name_user, change_user in changed.items():
            key_user = name_user.removeprefix("model_user.")
            self.params_user[key_user] = jax.device_put(change_user(self.params_user[key_user]))
```

It is called once, where the trained policy is built to serve, after its constructor. `changed` holds a function for
each weight training changed, by its name in the torch module, `model_user.layers.0.weight`. `change_user` takes that
weight as your policy has it, an array whose axes are in the torch module's order, and returns it as it is now, in the
same precision, a LoRA added. Where yours keeps a matrix the other way round, turn it both ways:
`change_user(kept_user.T).T`.

A `jax.jit` function that reads `self.params_user` itself, and that your constructor has already run, goes on answering
with the weights as they were: hand it them as an argument.

An error says so where a weight is not the one the training began from, turned the wrong way round or of another
checkpoint, and where one that was trained is left out.

## Datasets

`--dataset` takes a LeRobot dataset, v3.0 or v2.1: a folder, or `hf://org/name`, `hf://org/name@revision` for one of
its revisions.

- **Names.** An observation holds what the dataset does, by the same names: `observation.state`, an array;
  `observation.images.top`, `(height, width, 3)` uint8 RGB; and `task`, the episode's instruction. Depth saved as
  16-bit or float images comes as it was saved, `(height, width)`.
- **What the robot is asked.** Where a dataset says it in other words than you will, such as `so101_test`,
  `--task "fold the towel"` has the policy learn every episode as that. Have your robot send the same words.
- **A dataset openpi's scripts wrote** is read as it is, by the names it has: `image`, `wrist_image`, `state`, and
  `actions` in the place of `action`. So is any other with no name that begins `observation.`: its pictures and its
  floats, and no reward, no counter and no other form of the action, which your robot does not send. The run says which
  columns it takes for what the robot saw, and which it does not read.
- **Rate.** Its frames a second are a whole multiple of the policy's `hz`: 30 train a policy at 30, 15 or 10.
- **Memory.** The pictures a run has decoded stay in memory until it ends, in up to a quarter of the machine's, and its
  next pass over the dataset does not decode them again.
- **Several.** Repeat `--dataset` to train on them together. Two whose names or shapes differ are refused, with what
  differs. One with no `task`, as a recording whose robot sent none, trains beside one that has it where your loss reads
  no task. A loss that reads it stops, and says what your robot is to send.
- **Your robot's own runs.** A dataset `sequence data export` wrote has the names your robot sent. The robot has to
  observe at every step it plays: with one frame an act, the dataset's rate is below the policy's and it is refused.
  One that [`connect(record=)`](#record-your-robot) wrote has a frame at every step.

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

Under `worth a look` it lists what a training does learn from: an episode in which a joint's reading never changes while
the action of the same name does, from an encoder that stopped or a gripper that held one thing all along, and those
that do not say what the robot was asked to do. A training names the former as it begins. A policy that reads its task
is given none for the latter, and a training through an arm says so. To leave episodes out, label them a failure with
[`sequence data label`](#failures); in a dataset with no labels, label all of it a success first.

It says so too where an action stands a row late: beside the frame that was seen after it was sent, or where the action
is only the robot's own state again. A training on that runs to its end and its loss goes down, and the robot falls short
of what it reaches for. Its log says it as it begins. Where it cannot tell, as of an arm that follows slowly, it says
nothing: that is no word that the dataset is right. This puts each action beside the frame it was sent from:

```python
import pathlib

import numpy as np
import pyarrow as pa                                            # pip install "sequence-ai[data]"
import pyarrow.parquet as pq

for path in pathlib.Path("demos/data").glob("*/*.parquet"):
    rows = pq.read_table(path)
    action, episode = np.stack(rows["action"].to_numpy()), rows["episode_index"].to_numpy()
    same = np.flatnonzero(episode[1:] == episode[:-1])          # every row but the last of an episode
    action[same] = action[same + 1]
    kind = rows.schema.field("action")
    put = rows.set_column(rows.column_names.index("action"), kind, pa.array(list(action), kind.type))
    pq.write_table(put, path)
```

There too it says when the wrist cameras of a robot with two arms look swapped: only the robot's own left arm moves, and
the camera named for its right one moves with it. It says in which episodes and when, for you to look. If they are, name
each as the other to train:

```bash
sequence train towels --dataset ./demos --camera left_wrist=right_wrist --camera right_wrist=left_wrist
```

As it starts, the training says by which name your robot must send each of them. Of several datasets, it swaps the two
names only in those that look swapped, and says which. Where none looks swapped, it swaps them in all.

`sequence volume put demos ./demos` keeps a dataset on [General Sequences](https://generalsequences.com/docs/datasets/),
where its episodes are listed and played.

## Your robot's own units

A teleoperated recording, or a public dataset, is in your robot's own units. Your robot's arm turns it into the
policy's, by a `recorded(self, row)` that returns `(raw, native)`:

```python
import numpy as np

import sequence_ai

MOTORS_user = ["shoulder_pan", "shoulder_lift", "elbow_flex",
               "wrist_flex", "wrist_roll", "gripper"]


@sequence_ai.arm(name="towels-arm-user")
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
                    "picture": row_user["observation.images.top"]}
        degrees_user = [sent_user[f"{name_user}.pos"] for name_user in MOTORS_user]
        return raw_user, np.radians([degrees_user])
```

`row` is one frame by the dataset's own column names, `raw` that frame as `observation(raw)` takes it, and `native` its
action as the policy answers it. With the arm in `./arm`, a folder, or an arm's name in its place:

```bash
sequence train towels --dataset hf://isabelle248/so101_gear_20260623_113237 --arm ./arm
```

Where a dataset has a camera under another name than the arm reads it by, say both, the arm's first:

```bash
sequence train towels --dataset ./demos --arm ./arm --camera top=front
```

For cloud training with your own arm, give it a `sample_recorded()` that returns `(row, command)` and then run
`sequence arm push ./arm`. The push includes the column names your arm reads in that sample, so the training plan can
check camera names before starting a machine. Push again after changing the names your arm reads.

What `sequence data export` wrote is in the policy's units already and is read as it is, so both train together. An
SO-101 dataset must hold degrees (`use_degrees=True`).

What your robot [recorded](#record-your-robot) with its arm, `connect(arm="./arm", record="./towels-runs")`, needs no
`recorded`: the arm's own `action()` says which answer each step came from. Without that arm, or with another, it is
refused. If you calibrated the robot again since, use the arm as it was: a line says that its files have changed.

```bash
sequence train towels --dataset ./towels-runs --arm ./arm
```

Some steps do not say it: a rotation the arm sends as angles, or a gripper it only opens or closes and a person held
halfway. The run then stops and asks for one more method on the arm, `answered(self, command, state)`, which returns
the `native` behind one step, `command`. What it returns is checked against `action()`.

## Record your robot

`connect(record=)` writes what your robot saw and did as a LeRobot dataset on its own disk. It needs `observe=`, the
function that reads the robot, `move=`, the one that writes a step to its motors, and
`pip install 'sequence-ai[data]'` on the robot's computer:

```python
import sequence_ai

policy_user = sequence_ai.connect("http://YOUR_GPU:8000", token="...", record="./towels-runs",
                                  observe=read_user, move=move_user)

step_user = policy_user.act()[0]                  # an episode begins with its first act() or observe()
policy_user.move(step_user)                       # a frame: what the robot saw, and the step its motors took
policy_user.move(step_user, intervention=True)    # the same, for a step that a person drove
policy_user.end_episode(success=True)             # or False; without it, the episode has no label
```

```bash
sequence train towels --dataset ./towels-runs
```

- **Your [loop](quickstart.md#5-run-the-robots-loop) stays as it is.** Each `move()` reads the robot once more, before
  it writes the step, which waits as long as `read_user` takes: have it hand back a camera's newest frame, not wait for
  the next one. Hold no lock around `move()` that `read_user` takes.
- **Moving the arm home is not recorded**, and needs no label: an episode is what moves from its first `act()` or
  `observe()`, or from the first step with `intervention=True`, to its `end_episode()`. A camera on a thread of its own
  that goes on calling `observe()` begins the next one at once: stop it until the arm is home.
- **Each frame keeps what your robot was asked to do by then**, the text under `prompt`, `task` or `instruction`. It may
  be asked after its episode began, and something else later in the same one.
- **Again into the same folder**, it goes on with that dataset, which is whole after each episode. Nothing of it leaves
  the robot.
- **The motors never wait for the disk.** An episode that is written slower than the robot makes it is not kept, and a
  warning says so: record smaller pictures, or to a faster disk.
- **With `arm=`**, it holds the robot's own units, and [trains with the same arm](#your-robots-own-units).

### Which version answered

Each episode says which version of your policy answered it, in the dataset's `meta/episodes` beside its label. While the
robot is connected, `policy_user.version` reads the same:

```text
{'policy': 'towels', 'version': 3, 'code': '5104c53be1aed787...', 'weights': 'vol://towels-v3',
 'weights_revision': 'v1', 'settings': 'hz=50, action_chunk_valid_len=8'}
```

| | Deployed on the platform | Served by `sequence serve` |
|---|---|---|
| `code` | The `tree sha256` that `sequence deploy` printed of your files. `sequence deploy --dry-run` prints a folder's and deploys nothing | The same hash, of the folder or the file it serves |
| `version` | A number, the next one each time a deploy builds it anew. A change put in place keeps it, and has another `code` | `None` |
| `weights` | Where they are from, as `--weights` or your class names it | The same. A folder is its path as you gave it, which goes wherever you send the dataset |
| `weights_revision` | The commit or the version they were read at | A Hugging Face repo's commit, or the hash of the `trained.safetensors` that `sequence train` wrote |
| `settings` | How its answers play: its `hz`, its chunk lengths and `max_wait_for_batch` | The same |

- **`None`** is what is not known: the `weights_revision` of a folder of your own, and of weights changed in place; the
  `code` and the weights while a change is being put in place on your robot's worker, and up to five minutes after; all
  but the name and the settings of a function you give to `serve()` and of a policy the platform runs itself,
  `system-pi05-droid`. An episode in which one became known says so, `not said then 5104c53be1aed787...`.
- **An episode that two versions answered**, its server started again on other code before the episode ended, says
  both in their order, `5104c53be1aed787... then 9d9a997541bd64c0...`, and a warning names the episode.
- **An episode a person drove whole** has the policy's name alone.
- **`sequence data export`** writes the same six with each episode of a recording.

## Before the robot moves

A person often takes a second or two to begin, and the dataset holds them: a policy can learn from those steps to stand
still, and then never sets off on your robot. `sequence data show` says how many episodes begin with the robot standing
for half a second or more, and for how long, and so does a training whose `@loss` does not say whether to learn from
them. This leaves out the steps before each episode's robot moves:

```python
import sequence_ai


class Towels_user:
    @sequence_ai.loss(steps=20_000, batch_size=64, skip_idle_start=True)
    def loss_user(self, observations_user, actions):
        ...
```

It moves once a number of its action or of its `observation.state`, or any number read of a dataset openpi's scripts
wrote, is 3% as far from where it began as it goes in that episode. A robot that goes as slowly all along is not standing.
`skip_idle_start=False` learns from those steps too, and the training says no more of them.

## Failures

An episode is a failure where the dataset says so: in its `meta/episodes`, `success` is false or `episode_success` is
`failure`; or a column of its frames, `next.success`, `is_episode_successful` or `is_success`, is true in other
episodes and never in that one. Failures are
left out, and the run says how many. A loss that takes `success` is handed them too, and is where you say what a
failure teaches.

Where a person took over, `policy.move(step_user, intervention=True)` records the steps they drove, in the column
LeRobot's own recordings have, `intervention`. In a dataset others recorded, `is_intervention`,
`complementary_info.is_intervention` and `info.is_intervention` say the same. Only the steps from which they drove a
whole chunk are learned; an episode nobody took over, or one that a person drove from end to end, is learned whole. The
run counts them before its first step. A loss that takes `success` or `intervention` is handed every step, and says what
each teaches:

```python
import torch

import sequence_ai


class Towels_user:
    @sequence_ai.loss(steps=20_000, batch_size=64)
    def loss_user(self, observations_user: dict[str, torch.Tensor], actions, mask, intervention):
        off_user = (self.model_user(observations_user) - actions).square().mean(-1)     # (batch_size, steps)
        weight_user = mask * torch.where(intervention, 1.0, 0.1)
        return (off_user * weight_user).sum() / weight_user.sum()
```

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

A number kept as a plain attribute, such as how many updates an average of the weights has had, begins again at what
the constructor gave it: keep it in a buffer.

## Test it on episodes it did not learn from

`--hold-out 15` keeps 15 episodes out of the training, evenly spaced over the dataset. Once it is trained, the policy is
built as `sequence serve` builds it and asked what to do at frames of those, 100 at the most, and so is the one it
began from:

```bash
sequence train pusht --dataset hf://lerobot/pusht --hold-out 15
```

```text
training 413K numbers in 12 weights on 23,723 frames, 1,000 steps of 64
holding out 15 of 206 episodes, which it does not learn from: 6, 20, 34, 48, 61, 75, 89, 103, 116, 130, 144, 157, 171, 185, 199
...
testing it on the 15 episodes held out: 100 answers, after the training and as it was before
off from what was done, on average     before    trained
  motor_0                                35.6       27.7
  motor_1                                34.5       28.4
```

Each line is a number of an action: how far the policy's is from what was done there, on average over the steps a robot
plays of each answer. Untrained, this one has the hand stay about where it is. With `--arm` they are the numbers your
robot is sent, by its own names and in its own units.

Of an SO-100 or an SO-101 it says one thing more: `as it grasps, its hand is 1.2 cm from where yours was, on average`. It
is asked 1.5, 1 and 0.5 seconds before the first grasp of each episode, and measured to the side.

This shows a training that went wrong: a number no nearer than before, or one far behind the others. It does not say how
often your robot will finish the task. It takes a few minutes more, on a GPU that is billed too. Without `--hold-out`
the policy learns from every episode, and nothing is tested.

- The episodes are of those it learns from end to end: none labelled a failure, none a person took over, and none your
  data holds twice, whose copy it would learn from.
- With `skip_idle_start=True` it is asked from where the robot moves.
- A run that was stopped is tested once it is done, and goes on only with the same `--hold-out`.
- Where `--weights` names an earlier training, this one is tested on the episodes that one held out, wherever they are in
  your data by now, and `before` is that one. If you deleted any of those episodes, the comparison uses the ones still
  available. If none are left, training finishes without a test. If you explicitly ask for more episodes, the run says
  when the earlier policy may have learned from some of them.

## What it writes

The folder is `./<the policy's name>-trained`, or the one `--out` names:

- `trained.safetensors`: the weights training changed, and what `@sequence_ai.stats` was handed. The policy above has every
  weight in it, 1.7 MB; with a LoRA it holds the LoRA's matrices and what `whole=` names.
- `log.jsonl`: `step` and `of` how many, `loss`, what else your loss returned, `lr`, `steps_s`, the time `at`, in
  `timing` the seconds a step waited for its batch, `data_s`, and how much of its time the run waits for them,
  `data_share`, and in `gpu` the most of its GPU's memory it held, `gib`; about 1,000 lines a run, each of all steps
  since the one before. The run's first five steps, which make ready what the others go by, are left out of `steps_s`
  and `data_share` once it took as many more, and so is the time its checkpoints take. A run of 2,000 steps or more
  writes one line more, marked `first`, as it takes its first step and each time it goes on; the next line counts that
  step too. With `--hold-out`, one more: `held_out`, how many `answers` were asked for, how far each number was `before`
  and once `trained`, in `range` how far it went in what was done there, its 1st percentile to its 99th, `null` where it
  stood still, in `of` which episodes those were, each by a digest of what was recorded in it, in `apart`, where it
  began from an earlier training, whether that one is known to have learned from none of them, and in `hand_m`, of an
  SO-100 or an SO-101, how many meters its hand is beside where yours was as it grasps, on average and in `each` episode
  held out.
- `checkpoint.pt`, until the run is finished: what the same command goes on from. `checkpoint.step` beside it is the step
  it was written after.

The policy is built from the weights it began from, and these go over them. Those the class's `weights=` names are
downloaded; a folder of your own is named beside:

```bash
sequence serve towels --weights ./base --weights ./towels-trained
```

To train on from there, name the folder, and another to write. The new run begins with its weights, by the same
`@sequence_ai.lora`, and normalizes by its statistics:

```bash
sequence train pusht --dataset ./more --weights ./pusht-trained --out ./pusht-trained-2
```

## Deploy it

Uploaded to [General Sequences](https://generalsequences.com/docs/deploy/), the folder goes over the policy's own
weights there as it does here:

```bash
sequence volume put towels-trained ./towels-trained
sequence deploy towels --weights towels-trained --gpu L4
```

A later deploy without `--weights` keeps it, and says so.

## Train on the platform

With `--gpu`, it trains on a card of [General Sequences](https://generalsequences.com/docs/training/) instead of your
machine, on a dataset you put there or `hf://org/name`:

```bash
sequence volume put demos ./demos
sequence train towels --dataset demos --gpu RTX-PRO-6000 --max-usd 50
sequence deploy towels --weights towels-v1 --gpu L4
```

For an official template as it is, or with only its steps changed, `--gpu auto` picks the card for you: of the cards that
can be had now, the fastest of those that cost at most a fifth, or $0.25, more than the cheapest. As it begins, the
command says which card that is, about how long the whole training takes and what it costs.

There, `--method` and `--steps` take the place of what its code says: `--method lora`, or `full` for all of its weights,
and `--steps 30000`. `auto`, for either, leaves it to the platform: an official template trains for the steps it is
published with, or for more where your datasets hold more frames than those see once, five times as many at most, and any
other policy as its code says. `--budget 20`, in place of `--steps`, is about the most that all of it may cost, its
machine's start and end counted in: an official template trains for no more steps than it needs, and any other policy
for as many as $20 pays for.

With `--online`, what it learned is deployed by itself once it is trained, for a robot to connect to: as `towels`, or as
`towels-v1` where you have a `towels` deployed. No machine of it is on, or billed, until a robot connects.

What it learned is kept there as `towels-v1`, the next training's as `towels-v2`. Ctrl-C only stops following it:

- `sequence training ls`, `status towels-v1` and `logs towels-v1` say how it goes.
- `sequence training stop towels-v1` stops it and keeps what it has learned; `start towels-v1` goes on from there.
- `sequence training gpu towels-v1 A100` gives one that still waits for its first card another, the same training. With
  no card named, it says what the training takes on each.
- `sequence training rm towels-v1` deletes one that is over; the volume `towels-v1` stays.

Its machine builds the policy's image, which may take an hour at most, reads the dataset, trains, and goes off by itself
when the training ends. It is billed by the second all that time, at the prices `sequence gpus` lists, and never more
than `--max-usd`; waiting for a card is not billed.

## What it does not train

- **A model with no torch module of it.** What is trained is one the policy holds, `self.model_user = ...`; one with
  none is refused. [A policy that answers in JAX](#a-policy-that-answers-in-jax) holds one to be trained.
- **What `@sequence_ai.observe` keeps.** The loss of a policy with it is handed observations as the robot sends them:
  single frames, and [the earlier ones you name](#the-loss) beside them.
