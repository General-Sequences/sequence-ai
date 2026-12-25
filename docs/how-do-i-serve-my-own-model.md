# How do I serve my own model?

Write a class around it: load the model in `__init__` the way its own README does, call it in `@sequence_ai.infer`, and
serve the class with `sequence serve`. Nothing in the model changes. Below is Octo (`octo-base-1.5`, under JAX), written
from Octo's README alone.

## On the GPU

Install Octo as its README says - JAX comes with it - and `pip install sequence-ai` beside it. Then, as `policy.py`
in a folder of its own:

```python
import jax
import numpy as np
from PIL import Image
from octo.model.octo_model import OctoModel

import sequence_ai


# your robot's numbers: Octo returns 4 steps
@sequence_ai.policy(hz=5, action_chunk_valid_len=4, action_chunk_replan_at=2)
class Octo_user:
    def __init__(self):
        self.model_user = OctoModel.load_pretrained("hf://rail-berkeley/octo-base-1.5")   # as Octo's README loads it
        self.calls_user = 0

    @sequence_ai.sample
    def sample_user(self):
        observation_user = {"image": np.zeros((224, 224, 3), np.uint8),
                            "prompt": "pick up the black block and put it in the box"}
        return [("observe", observation_user), ("act",)] * 3

    @sequence_ai.infer
    def infer_user(self, observation_user):
        self.calls_user += 1
        image_user = np.asarray(Image.fromarray(observation_user["image"]).resize((256, 256)))   # this model's size
        task_user = self.model_user.create_tasks(texts=[observation_user["prompt"]])
        actions_user = self.model_user.sample_actions(
            {"image_primary": image_user[None, None], "timestep_pad_mask": np.array([[True]])},  # a history of one
            task_user, rng=jax.random.PRNGKey(self.calls_user))
        return np.asarray(actions_user, dtype=np.float32)[0]                 # 4 actions of 7, one a step
```

```bash
# in your policy folder
sequence serve
```

`@sequence_ai.sample` is played before the server answers its first robot, so JAX compiles the model then, not on a
robot's first request. The observation is the one Octo's README names: `image_primary` with a history of one, and
`timestep_pad_mask`. The actions are what `sample_actions` returns, their first dimension time.

## On the robot

```python
import sequence_ai

policy_user = sequence_ai.connect("http://YOUR_GPU:8000", token="...")
policy_user.wait_until_ready()
prompt_user = "pick up the black block and put it in the box"
policy_user.observe({"image": frame_user, "prompt": prompt_user})  # frame_user: the camera's
chunk_user = policy_user.act()
```

`chunk_user` is the 4 x 7 chunk the policy returned. The picture goes as it is: the policy reads the very pixels, as
[What is on by default](what-is-on-by-default.md) says.

## Return an action chunk

The robot plays a chunk while it asks for the next one, so a round trip can pass while the arm moves. A policy that
returns one step at a time leaves the arm waiting for each step:
[How do I serve a robot policy from my own GPU?](how-do-i-serve-a-robot-policy-from-my-own-gpu.md#your-model-in-a-class)

## A PyTorch model

The same class, with the model's PyTorch call in `@sequence_ai.infer`:
[How do I serve a robot policy from my own GPU?](how-do-i-serve-a-robot-policy-from-my-own-gpu.md#your-model-in-a-class)
has a PyTorch module, LeRobot's policies among them, and [How do I make a PyTorch robot policy faster without
changing its outputs?](how-do-i-make-a-pytorch-robot-policy-faster-without-changing-its-outputs.md) has GR00T.
