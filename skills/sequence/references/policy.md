# Write the policy

[In and out](#what-goes-in-and-out) · [LeRobot](#a-lerobot-checkpoint) · [The three numbers](#the-three-numbers) ·
[Past frames](#a-model-that-reads-past-frames) · [Check its answer](#check-its-answer) · [Several robots](#several-robots-on-one-gpu)

## What goes in and out

- The robot's newest `observe(x)` reaches `infer` as it was sent: a dict of arrays, numbers and strings, the task among
  them. Nothing resizes, converts or checks it, so raise an error at the top of `infer` that names a missing key.
- A camera picture (an HxWx3 uint8 array) reaches `infer` with every pixel as it was sent. The robot shrinks it first to
  the size the model reads: `sequence_ai.resize_image(frame_user, 320, 240, mode="pad", filter="bilinear")`, width then
  height, with the mode and filter the model was trained with. `infer` reads it as a [240, 320, 3] uint8 array.
- What `infer` returns reaches the robot as it is. Return every row of the answer, one a step, with no batch dimension.
  A method that returns one action a call, as `select_action` does, has the robot wait for the network at every step.

## A LeRobot checkpoint

Use a checkpoint with `"n_obs_steps": 1`. The robot sends the real inputs in `input_features`.

```python
IMAGE_user = (
    sequence_ai.Image.debian_slim(python="3.12")         # LeRobot 0.7 needs 3.12
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .uv_pip_install("lerobot[<type>]==<version>")        # config.json's "type"; its training's version or later
)

@sequence_ai.policy(name="<name>", hz=30, action_chunk_valid_len=50, image=IMAGE_user,
                    weights="hf://<org>/<checkpoint>@<commit>", init={"checkpoint": "{weights}"})
class LeRobot_user:
    def __init__(self, checkpoint):
        import torch
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies import get_policy_class, make_pre_post_processors
        config_user = PreTrainedConfig.from_pretrained(checkpoint)
        config_user.device = "cuda" if torch.cuda.is_available() else "cpu"
        config_user.pretrained_backbone_weights = None       # ACT: its backbone is in the checkpoint, not downloaded
        self.policy_user = get_policy_class(config_user.type).from_pretrained(checkpoint, config=config_user).eval()
        self.pre_user, self.post_user = make_pre_post_processors(
            config_user, pretrained_path=checkpoint,
            preprocessor_overrides={"device_processor": {"device": config_user.device}})

    @sequence_ai.infer
    def infer_user(self, obs, *, seed=None):
        import torch
        if seed is not None:
            torch.manual_seed(seed)
        config_user, batch_user = self.policy_user.config, {"task": [obs.get("task", "")]}
        empty_user = {f"observation.images.empty_camera_{i}" for i in range(getattr(config_user, "empty_cameras", 0))}
        for key_user in config_user.input_features:
            if key_user in empty_user and key_user not in obs:  # LeRobot pads and masks these slots.
                continue
            value_user = torch.from_numpy(obs[key_user].copy()).float()
            batch_user[key_user] = (value_user.permute(2, 0, 1) / 255 if key_user in config_user.image_features
                                    else value_user)[None]
        with torch.inference_mode():
            rows_user = self.post_user(self.policy_user.predict_action_chunk(self.pre_user(batch_user)))
        return rows_user[0].float().cpu().numpy()
```

`action_chunk_valid_len` is `n_action_steps`. For `hz`, read `fps` in the dataset's `meta/info.json` (`train_config.json` names the dataset).
Include any Hub backbone named in `config.json` in [`weights=`](image-and-weights.md#code-that-downloads-as-it-loads).

## The three numbers

| | What it is | Where it is written |
|---|---|---|
| `hz` | the steps a second the actions were recorded at | the dataset's `fps`, the eval's control rate |
| `action_chunk_valid_len` | the rows of one answer a robot may play | the rows the model predicts, less padding |
| `action_chunk_replan_at` | the row at which the robot asks again | the rows the repository's loop plays |

A repository that plays 8 of 16 rows: 16 and 8, and the other 8 keep the arm moving while the next answer comes. One
that plays every row: leave `action_chunk_replan_at` out, and the arm stands still for each answer. The last two change
without a deploy: `sequence policy set <name> action_chunk_replan_at=8`.

## A model that reads past frames

```python
    @sequence_ai.observe                   # every observation, in the order the robot sent it
    def keep_user(self, obs, episode):
        past_user = episode.local.setdefault("past_user", [])
        past_user.append(obs)
        del past_user[:-8]                 # the last 8

    @sequence_ai.infer
    def infer_user(self, episode, *, seed=None):
        images_user = np.stack([obs_user["image"] for obs_user in episode.local["past_user"]])
        return self.model_user(images_user)
```

Keep them in `episode.local`, and what is small in `episode.state`, which a standby has too: on `self` they would reach
the next episode. The robot sends one at every step, and calls `policy_user.end_episode()` at each episode's end.

## Check its answer

The mistakes that matter raise no error: cameras swapped, BGR, a picture upside down, the state in another order or
unit, normalization left out. Where this machine can run the model, call the class itself. It costs nothing:

```python
from seq_policy import MyPolicy_user

policy_user = MyPolicy_user("<the weights' folder>")
obs_user = policy_user.sample_user()[0][1]
print(policy_user.infer_user(obs_user, seed=0))
```

Have the repository's own script answer that observation on the same device, with `torch.manual_seed(0)` just before its
call: the two are equal, to rounding. One seed draws other noise on a CPU than on a GPU, so between those two compare
the average of five answers each, which should be nearer to each other than single answers are. Where they differ:

| The difference | Look at |
|---|---|
| all of it, whatever the picture | the state's order and units, normalization, how the task is worded |
| small, and only with real pictures | cameras swapped, BGR, upside down, the resize's mode or filter |
| one column | the gripper: 0 to 1 or -1 to 1, and which end is open |

## Several robots on one GPU

Deploy for one robot first. Then `@sequence_ai.concurrent(sizes=[1, 2, 4])` above `@sequence_ai.infer` hands it the acts
that wait together: arrays stacked on a new first axis, strings and seeds as lists. It returns one answer a row, and
needs `@sequence_ai.sample`. The rest is at https://generalsequences.com/docs/policy/#batching.
