---
name: sequence
description: Deploy a robot policy to a cloud GPU with General Sequences and connect a robot to it. Use when the user wants to deploy, host or serve a robot policy, a VLA, or any model that turns camera frames and robot state into actions; wants one trained or fine-tuned on their own demonstrations; mentions General Sequences, sequence-ai or SequenceLink; writes or fixes seq_policy.py or a @sequence_ai.policy class; runs sequence deploy, sequence serve, sequence train or sequence_ai.connect(); or asks what a deployed policy costs, why it failed, or how to stop or delete it.
license: Apache-2.0
compatibility: Needs Python 3.10 or later and the internet; deploying needs a General Sequences API key.
---

# Deploy a robot policy with General Sequences

You write two files. `seq_policy.py` is a class around the model's own inference code: the platform builds its image,
copies its weights, checks it on a GPU and serves it. `robot_user.py` is the robot's loop: it sends what the robot sees
with `observe()` and gets its next actions from `act()`. Below, `<...>` and names in `_user` are yours to replace.

## Rules

1. **Ask before anything that costs money**: a `sequence deploy` without `--dry-run`, a training with `--gpu`, or
   connecting to a deployed policy, which starts a machine. "Deploy it" is no yes: nobody knew the price. Step 4 asks.
2. **Never move a robot.** What `act()` returns is model output, not a safe command. The user runs the robot's loop.
3. **Never handle the API key.** It is in `SEQUENCES_API_KEY`. If it is not set, the user makes one at
   https://app.generalsequences.com/keys/ and sets it: never ask for it in chat, print it or save it.
4. **Never deploy over a name you did not make.** That replaces the deployment for good. Read `sequence policy ls`
   before you choose a name.
5. **Run the model's own code.** Call the repository's inference function, with its own preprocessing and
   normalization. Do not rewrite them.

## 1. Read the repository

In the user's virtual environment, never the system's Python, run `pip install -U sequence-ai`, then
`sequence init --list`. If one of those templates is this model, start from it: `sequence init <template> <folder>`,
with the user's checkpoint in its `weights=`. Either way find these in the code, and show the user what you found, with
file and line. Ask only what the code does not say. To train it first: [references/train.md](references/train.md).

| Find | Look at |
|---|---|
| the call that makes actions of one observation | the eval or server script: `predict_action_chunk`, `get_action` |
| every file it loads | `from_pretrained`, `hf_hub_download`, `torch.load`: backbone, tokenizer, statistics |
| what goes in | each camera's name, size, RGB or BGR, which way up; the state's order and units; the task |
| what comes out | rows x numbers; absolute or delta; what the gripper's number means |
| rows played before it asks again | `n_action_steps`, `replan_steps`. Not `chunk_size`, which may be padding |
| steps a second | the eval's control rate, or the dataset's `fps` |

## 2. Write seq_policy.py

Make a new folder for it inside the folder you were started in, never above it: the user finds it there. A deploy
uploads that folder whole, 64 MiB at most: no weights or datasets in it.

```python
"""In: {"image": HxWx3 uint8 RGB, "state": [7] float32, "task": str}. Out: [16, 7] joint targets in radians."""
import pathlib
import numpy as np
import sequence_ai

IMAGE_user = (
    sequence_ai.Image.debian_slim(python="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .run_commands("git clone https://github.com/<org>/<repo> /opt/model", "git -C /opt/model checkout <commit>")
    .uv_pip_install("torch==<version>", "-e /opt/model")  # one step, at the versions the repository pins
)


@sequence_ai.policy(
    name="<name>",
    hz=15,                         # the steps a second its actions are for
    action_chunk_valid_len=16,     # the rows of an answer that are worth playing
    action_chunk_replan_at=8,      # the row at which the robot asks for its next answer
    image=IMAGE_user,
    weights="hf://<org>/<model>@<commit>",
    init={"weights_dir": "{weights}"},
)
class MyPolicy_user:
    def __init__(self, weights_dir):
        import torch
        from model_user import load_user
        self.model_user = load_user(weights_dir, device="cuda" if torch.cuda.is_available() else "cpu")

    @sequence_ai.sample            # an episode as the robot sends it: the check on the GPU plays it
    def sample_user(self):
        frame_user = np.load(pathlib.Path(__file__).with_name("sample.npz"))
        return [("observe", {**frame_user, "task": "pick up the cup"}), ("act",)] * 2

    @sequence_ai.infer             # the robot's newest observation in, its next actions out
    def infer_user(self, obs, *, seed=None):
        import torch
        if seed is not None:
            torch.manual_seed(seed)
        with torch.inference_mode():
            rows_user = self.model_user(obs["image"], obs["state"], obs["task"])     # [1, 16, 7], a batch of one
        return rows_user[0].float().cpu().numpy()
```

- **Import torch and the model inside methods**, as here: `sequence deploy` imports this file on this machine.
- **Name everything the model loads in `weights=`.** What `__init__` downloads by name, every new worker downloads
  again. Two or more: `weights={"policy": "hf://...", "vlm": "hf://..."}`, `init={"vlm_dir": "{weights.vlm}", ...}`.
- **Clone only what is public and pushed.** The image never sees a change that is only on this machine.
- **Put a real frame in `sample.npz`**, from the repository's examples or its dataset.

Read [references/policy.md](references/policy.md) for a LeRobot checkpoint or a model that needs past frames, and
[references/image-and-weights.md](references/image-and-weights.md) for private or changed code, or other weights.

## 3. Check it, free

Choose the cheapest card in `sequence gpus` whose memory holds the model: about 2 GB for each billion parameters, and
4 GB more. `sequence deploy <folder> --name <name> --gpu <card> --dry-run` then checks the class, resolves the image's
packages and prices it, with nothing built. Fix what it says until it exits 0. If this machine can run the model,
compare its answer with the repository's now: [references/policy.md](references/policy.md#check-its-answer).

## 4. Stop and ask

End your turn with this question. Its price is the dry run's `estimate:` line, such as `$0.80/h + CPU and memory`:

> Ready to deploy `<name>` on one <card>: **<price>**, billed by the second while it builds, while a robot is connected
> and for 5 minutes after, and not otherwise. Building and testing it now takes less than an hour of that. Go ahead?

The yes covers one hour of that card, every build, test and retry. Ask again before it runs out, or for another card.

## 5. Deploy, and check the answer

```bash
sequence deploy <folder> --name <name> --gpu <card> --timeout 1800 --no-wait
sequence policy status <name> --wait --timeout 540
```

The build runs on the platform, whatever happens here; `--timeout` ends it after 30 minutes. The second line waits for
it: allow it 10 minutes. It exits 0 when ready, 5 when failed, 7 when still building: run it again. Then get an action:

```python
import sequence_ai
with sequence_ai.connect("<name>", pictures="exact") as policy_user:   # "exact" and the seed: for this check only
    policy_user.wait_until_ready()                                     # the first start takes minutes
    policy_user.observe(obs_user)                                      # seq_policy.py's own sample
    answer_user = policy_user.act(seed=0)
```

Compare it with the answer of step 3, or of the repository's own script. If neither could run here, tell the user so.

## 6. Hand it over

Write `robot_user.py` beside `seq_policy.py`, as [references/robot-loop.md](references/robot-loop.md) has it. Tell the
user the name, the card and its price, whether the answers matched, and how to:

- **Run it** on the robot, slowly at first: `pip install sequence-ai`, set `SEQUENCES_API_KEY`, `python robot_user.py`.
- **Stop it**: `sequence policy stop <name>`; `sequence policy start <name>` lets robots connect again.
- **Delete it**, for good: `sequence policy rm <name>`.

## When something fails

Every `sequence` error ends in what to do: do that. `sequence policy logs <name> --build` is a build's log; without
`--build`, it is what the policy printed and raised. Fix it and deploy again under the same name. After two failures
with one cause, show the user the error and stop. [references/errors.md](references/errors.md) has the errors that do
not say, and [references/costs.md](references/costs.md) what is billed and how to leave nothing running.
