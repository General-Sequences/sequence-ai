# How do I serve a robot policy from my own GPU?

Write the policy as a class, serve it with `sequence serve`, and call it from the robot with `connect()`. Everything
here is open source and runs on a GPU you already have: no account and no service of ours is involved.

On the GPU, `policy.py` in a folder of its own:

```python
import sequence_ai


@sequence_ai.policy(hz=15, action_chunk_valid_len=8, action_chunk_replan_at=5)
class MyPolicy_user:
    def __init__(self):
        self.model_user = load_model_user()                       # your model, loaded once

    @sequence_ai.sample
    def sample_user(self):
        return [("observe", observation_user), ("act",)] * 3     # an episode as your robot plays it

    @sequence_ai.infer
    def infer_user(self, observation_user):                       # the latest observation in, its actions out
        return self.model_user(observation_user["image"], observation_user["state"])   # one a step, time first
```

```bash
# in your policy folder: port 8000, every address
sequence serve
# first, if you like: how fast each act runs here, serving nothing
sequence serve --time
```

On the robot:

```python
import sequence_ai

policy_user = sequence_ai.connect("http://YOUR_GPU:8000", token="...")
policy_user.wait_until_ready()                                    # once, before the robot moves
policy_user.observe({"image": frame_user, "state": state_user})
actions_user = policy_user.act()
```

Both sides' defaults are on: the robot sends each picture as it is, every pixel, and compresses it and other large
arrays losslessly where that saves time, and keeps its one connection warm with pings; the server runs the policy on a
thread of its own, answers pings at once, warms the policy up on its sample, and sends torch and JAX outputs back as
numpy arrays.
[What is on by default, and how do I turn each part off?](what-is-on-by-default.md) lists every part with its switch,
and `python -m sequence_ai.check http://YOUR_GPU:8000` says which are on between your robot and your server.

The [Quickstart](quickstart.md) runs both sides on one machine first, with the robot's own loop and the output of each
step. Run between two addresses of one machine, its robot - a pretend arm, which prints its joints at each step -
printed:

```text
joints 0.01 0.01 0.01 0.01 0.01 0.01 0.01
joints 0.02 0.02 0.02 0.02 0.02 0.02 0.02
...
joints 0.45 0.45 0.45 0.45 0.45 0.45 0.45
hold
```

## Your model, in a class

`__init__` loads the model once. `@sequence_ai.infer` is called with the observation the robot sent, a dict with numpy
arrays as arrays, and returns what the robot gets back: a dict, an array or a list, with numpy arrays, torch tensors or
JAX arrays in it. `@sequence_ai.sample` is an episode as your robot plays it, observations and acts in order: the server
warms the model up on it before it says it is ready, so the first robot does not wait for a model compiled on its first
inference.

Return an action chunk, its first dimension time: the steps the robot plays while it asks for the next one. A policy
that returns one step at a time, a network round trip away, leaves a 30 Hz arm waiting for each step: OpenVLA, which
returns one step, held a simulated arm still for all 1,200 steps of a 40 s run. `@sequence_ai.policy` says how the chunk
plays: `hz` steps a second, the first `action_chunk_valid_len` steps of each, the next asked for at
`action_chunk_replan_at`.

A PyTorch module, LeRobot's, GR00T's or your own, is called in `@sequence_ai.infer` on the inputs it takes, as
[`examples/pytorch_policy/policy.py`](../examples/pytorch_policy/policy.py) does, PyTorch installed beside sequence-ai
(`pip install torch sequence-ai`):

```python
import torch

import sequence_ai


@sequence_ai.policy(hz=15, action_chunk_valid_len=8, action_chunk_replan_at=5)
class TorchPolicy_user:
    def __init__(self):
        self.model_user = load_model_user().to(DEVICE_user).eval()

    @sequence_ai.sample
    def sample_user(self):
        return [("observe", observation_user), ("act",)] * 3

    @sequence_ai.infer
    @torch.inference_mode()
    def infer_user(self, observation_user):
        image_user = torch.as_tensor(observation_user["image"], device=DEVICE_user).permute(2, 0, 1)[None].float() / 255
        state_user = torch.as_tensor(observation_user["state"], device=DEVICE_user)[None]
        return self.model_user(image_user, state_user)[0]   # a tensor: it reaches the robot as numpy
```

An openpi policy, its checkpoint downloaded by openpi's own `download.maybe_download` (once, into `~/.cache/openpi`, from
the address openpi's README gives), runs in openpi's environment with sequence-ai installed beside it
(`pip install sequence-ai`). Copy [`openpi_fast.py`](../examples/openpi_fast.py) beside the policy to load the model and
answer waiting acts together with `infer_batch`. [The OpenPI guide](how-do-i-run-pi0-openpi-on-a-remote-gpu.md) gives the
measured speed and output differences.

```python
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
```

**Batching.** `@sequence_ai.concurrent(sizes=[1, 2, 4, 8])` on the `@sequence_ai.infer` method hands it the observations
of the acts that wait while the policy runs, together: each array stacked along a new first axis, in the largest listed
size they fill. It returns one batch, a row an act, and each robot gets its own row back. With `collate=False`, as in
the openpi policy above, it hands them as a list instead, each act's observation as its robot sent it, and returns a
list, an answer an act. List the sizes your model is compiled
or graphed for: a batch of an unlisted size is never sent to it. Batching serves several robots in fewer forward
passes; one robot's request is no faster for it.
[How many robots can one GPU serve?](how-many-robots-can-one-gpu-serve.md) has what it gained on one model.

**The same actions, alone or shared.** List one size alone, `@sequence_ai.concurrent(sizes=[4])`, and `infer` gets 4
rows at every call. The rows no robot sent are copies, and their answers go to nobody. On one kind of GPU, the same
observation and seed then give a robot the same bytes, whoever acts with it. Every answer takes as long as 4 do. Draw
each row's noise from its own seed, and pad text and windows to a fixed length, never to the longest of the batch. An
`infer` that takes `episode` gets one for each robot's row, none for the copies.

Robots need not all send the same sizes:

- **Pictures are never padded or converted.** Acts whose pictures differ in size or in type (`uint8` beside `float32`)
  run in separate calls, with each picture kept at its own size and type. Separate calls take longer than one batch, so send
  pictures of one size and type where you can. An array counts as a picture when it has three axes. One with two axes
  counts when it is unsigned (`uint8`, `uint16`) or `bool`, or when both sides are at least 64. To make a smaller
  `float32` picture count, add a channel axis: `depth[..., None]`.
- **Windows are padded.** A history of states, or of frames (four axes, time first), can be shorter at an episode's
  start. It is padded with zeros to the longest, and `<key>_mask`, `(batch, length)`, is `True` where a row is real.
- **`collate=False`** hands your method the acts as a list instead, each as its robot sent it, to batch in your own
  code.

A server or a client you already run keeps its code: its parts are one file each, in
[Parts for a server you already run](parts-for-a-server-you-already-run.md).

## Which components help on your link

A component saves time only on a link that has the cost it removes. Measure before you add:

| On your link | Add | Measured |
|---|---|---|
| A short round-trip time (RTT, about 21 ms) and pauses between requests | `connect()`, or `window` on your own client | 40 of 40 requests took one extra round trip without BBR, none with it |
| A long RTT, no loss | nothing for the pauses | 0 or 1 of 40 requests took an extra round trip with the default settings |
| A tunnel or proxy in front of the server | `one_write` | a GET in about two round trips at the median with headers and body written apart, about one in one write |
| Large raw arrays on a slow uplink | compression, on by default in `connect()` | 172,800-byte DROID camera frames came out about 1.9 times smaller by zstd-1, in 0.37 ms |
| A new connection for each call | keep one open, as `connect()` does | about two and a half times as long per call with a new connection as reusing one |

The conditions behind the other rows are in [Components](components.md) and [Why does my robot's upload get slow
after a pause?](why-does-my-robots-upload-get-slow-after-a-pause.md).
[How do I measure the link between my robot and my GPU?](how-do-i-measure-the-link-between-my-robot-and-my-gpu.md)
shows how to get the same numbers for your own link.

## Before a robot depends on it

- **A token of your own.** `sequence serve` makes one each time it starts and prints it: a server started again asks for
  another. Start it with one that stays, `SEQ_SERVE_TOKEN=... sequence serve`, and set the same `SEQ_SERVE_TOKEN` on the
  robot, or connect with `sequence_ai.connect(url, token="...")`; open the port only to your robot's address as well.
- **Encryption across the internet.** Over `http://` the token, the observations and the actions cross the network as
  they are, and `connect()` warns once where the address is a public one. Start the server with `sequence serve --tls`
  and connect to its `https://` address with the fingerprint it prints,
  `sequence_ai.connect(url, token="...", fingerprint="...")`: the robot accepts that certificate alone. It is kept in
  `~/.config/sequence-ai/tls`, so a server started again has the same fingerprint. Connect to a GPU you rent this way
  too: once you remove it, its address can pass to somebody else's machine, and a robot still running sends your token
  to your own server or to nobody.
- **The first answer.** A model compiled on its first inference takes tens of seconds. `@sequence_ai.sample` runs it
  before the server says it is ready, `wait_until_ready()` waits for that on the robot, and an act waits 30 s for its
  answer unless `connect(timeout_s=...)` says longer. With `connect(observe=)`, as the
  [Quickstart's loop](quickstart.md#5-run-the-robots-loop) connects, it is 5 s and `timeout_s` does not lengthen it: no
  arm moves on an older picture. For a robot that can hurt someone, `connect(max_observation_age_s=...)` makes it
  shorter.
- **Several robots on one GPU.** `@sequence_ai.concurrent(sizes=[1, 2, 4, 8])`, above. One replica of a model per GPU:
  [How many robots can one GPU serve?](how-many-robots-can-one-gpu-serve.md)
- **No GPU near the robot.** [How do I get a GPU near my robot?](how-do-i-get-a-gpu-near-my-robot.md)

## Plans and episodes

`@sequence_ai.plan` (one that declares no `models=`), `@sequence_ai.observe` and `@sequence_ai.on_episode` run on
`sequence serve` as on a deployment: each robot's episodes are its own, `on_episode` gets `phase="end"` when one ends,
and a plan never holds up an act.

## See also

- [What is on by default, and how do I turn each part off?](what-is-on-by-default.md)
- [Quickstart](quickstart.md)
- [FAQ](faq.md), for the errors a first run can print
- [Comparison with openpi's and LeRobot's remote inference](comparison.md)
