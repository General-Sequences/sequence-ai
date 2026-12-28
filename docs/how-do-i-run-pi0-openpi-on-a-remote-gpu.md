# How do I run π0 (openpi) on a remote GPU?

Write the policy as a class in openpi's environment on the GPU, serve it there with `sequence serve`, and connect the
robot with `sequence_ai.connect()`. π0 and π0.5 are the models; openpi is the repository that loads them. openpi's own
policy server and client still work as openpi's guide describes; this package adds nothing to them. A robot that runs
openpi-client already: [Your robot already runs openpi-client](#your-robot-already-runs-openpi-client).

On the GPU, in openpi's environment, with sequence-ai installed beside openpi (`pip install sequence-ai`), put
[`openpi_fast.py`](../examples/openpi_fast.py) beside your policy's file and import from it in place of openpi's own
`create_trained_policy`: it loads the checkpoint as openpi's own does, from the same arguments, and the policy it returns
answers sooner; its `infer_batch` answers the acts that wait together, each with what `policy.infer` answers it.
openpi's `download.maybe_download` fetches the `pi05_droid` checkpoint once, from the address openpi's README gives for
it, into `~/.cache/openpi` (`OPENPI_DATA_HOME` moves it); `droid_policy.make_droid_example()` makes a random observation
with DROID's keys and shapes, for the warm-up. [`examples/serve_openpi_batched.py`](../examples/serve_openpi_batched.py)
is all of it:

```bash
mkdir my_policy_user && cd my_policy_user
curl -O https://raw.githubusercontent.com/General-Sequences/sequence-ai/main/examples/openpi_fast.py
```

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

```bash
# in your policy folder
sequence serve
```

On the robot, the observation keeps openpi's keys, and `act()` returns what openpi's `infer()` returns:

```python
import sequence_ai

policy_user = sequence_ai.connect("http://YOUR_GPU:8000", token="...")
# observation["observation/exterior_image_1_left"]: the frame
policy_user.observe(observation_user)
action_chunk_user = policy_user.act()["actions"]
```

```bash
# on the robot
pip install sequence-ai
```

`action_chunk_replan_at=8` is for a robot that asks for its next answer while it plays this one, as the
[Quickstart's loop](quickstart.md#5-run-the-robots-loop) does. One that plays its rows and then asks, as openpi-client's
`ActionChunkBroker` does, leaves it out, and declares the rows it plays: `action_chunk_valid_len=8` for
`action_horizon=8`.

`@sequence_ai.concurrent` hands the acts that wait to `@sequence_ai.infer` together, as a list, and `infer_batch`
answers them in one forward pass:
[How do I use the inference components with openpi, LeRobot or GR00T?](how-do-i-use-the-inference-components-with-openpi-lerobot-or-gr00t.md#openpi-and-lerobot-more-than-one-robot-on-a-gpu)
says what it does. One observation at a time needs no `infer_batch`: `@sequence_ai.infer` returns
`self.policy_user.infer(observation_user)`. The policy's JAX model compiles each listed batch size once, in the warm-up
on its sample. A PyTorch checkpoint runs its observations one by one. Every default of [What is on by
default](what-is-on-by-default.md) applies: the robot sends each 224×224 picture as it is, every pixel, and the policy
reads that very array; `connect(url, pictures="keyframes")` sends each as a lossy video keyframe instead, to save upload.

## What openpi_fast.py changes

It runs the model openpi loads, with the same operations, and answers sooner:

- **Each network's layers run on weights of their own.** openpi keeps the weights of all of a network's layers stacked
  and runs the layers as a loop that copies each layer's weights out of the stack first; here they are taken apart once,
  as the checkpoint is loaded.
- **openpi's type check of each observation is left out** once the policy is loaded: it reads the process's whole call
  stack each time. The actions are the same, bit for bit, without it.
- **A batch leaves out what no token attends to:** an image masked out in every observation of it (DROID's third
  camera) and the padding of the prompts, when several run together. A lone observation keeps its whole prompt, and so
  does each observation of a batch where one prompt is longer, run alone.
- **The weights are read faster** where a contiguous `params.load` is beside the checkpoint (`sequence_ai.engine.load`).

Measured on an NVIDIA L4 with π0.5-DROID, one action at a time: with `openpi_fast.py` 1.45 times faster (medians of 16
and of 19 actions) than with openpi's own loading and a batch function that already left out the unseen camera.

The actions are not the same bits. The operations are the same, but XLA compiles them with other kernels: measured on
the same L4 against the code before, the actions differed by at most 0.0015 for one action, 0.0023 for two together and
0.0077 for four (an action's values are about 0.04 in the median), where openpi's own code, compiled a second time,
differs from itself by 0.0015 for one and 0.0022 for two.

It changes nothing when it is imported, and only openpi when it loads: another flax model in your process runs as
before. Where your openpi is not the one it reads - a `gemma.py` or `siglip.py` you changed, another version - it raises
`OpenpiMismatch`, saying where, what it expected and what it found, and runs nothing differently; openpi's own import in
its place loads as before.

## Tested

- **Verified:** `examples/openpi_fast.py` against stand-ins of openpi's model and transforms: one call to the model per
  batch, each observation's own transforms and answer, the prompts' padding and the unseen image left out, openpi's
  type check left out for its observations alone; and on flax and jax themselves, its layers apart against openpi's
  loop over the stacked weights, bit for bit, after a retrace at other batch sizes too, another flax model of the
  process unchanged (`tests/engine/test_openpi.py`).
- **Measured:** the numbers above, π0.5-DROID on an NVIDIA L4.

## What openpi already does

openpi's client and server already do several things a remote policy needs:

- **One connection, kept open.** The client connects once and reuses the WebSocket for every `infer()`.
- **Arrays as raw bytes.** Observations and responses are sent as msgpack with numpy arrays as raw bytes.
- **Images resized on the robot.** openpi's guide resizes each image on the client with
  `image_tools.resize_with_pad(img, 224, 224)` before sending it, as an array.
- **Action chunks executed open-loop.** `ActionChunkBroker` requests a new chunk only when the current one is
  exhausted.

If you write your own server or client for an openpi model, `msgpack_io` reads openpi's array layout,
`frames.resize_image(..., mode="pad", filter="bilinear")` is openpi's `resize_with_pad`, byte for byte, and
`frames.decode` turns a picture sent as JPEG back into its array. [The comparison page](comparison.md) sets the two
side by side.

## Your robot already runs openpi-client

`sequence serve` does not speak openpi's WebSocket protocol, so a robot that calls `WebsocketClientPolicy` cannot
connect to it as it is. Two ways to move the server:

- **openpi's own server in a container, the robot's code unchanged.** On General Sequences, your server's image runs as
  it is ([Containers](https://generalsequences.com/docs/container/)): `sequence connect` on the robot opens its port at
  `localhost:8000`, and `WebsocketClientPolicy("localhost", 8000)` connects there. The image has to be public, and so has
  the checkpoint its server loads: an image that needs a login is refused, and a container is given no secret.
- **The policy above, one call changed on the robot.** Where your code calls `client_user.infer(observation_user)`, call
  `policy_user.observe(observation_user)` and then `policy_user.act()`: the same keys go in, and what openpi's `infer()`
  returns comes back. Where it calls `reset()`, or starts a new episode, call `policy_user.end_episode()`.

Where openpi-client's `ActionChunkBroker` or `Runtime` makes that call for you, `pip install sequence-ai` in the Python
that has `openpi_client`, and change the line that makes the `WebsocketClientPolicy`:

```python
from openpi_client import action_chunk_broker, base_policy

import sequence_ai


class SequencesPolicy_user(base_policy.BasePolicy):     # in WebsocketClientPolicy's place
    def __init__(self, address_user, **options_user):
        self.policy_user = sequence_ai.connect(address_user, **options_user)

    def infer(self, obs):
        self.policy_user.observe(obs)
        return self.policy_user.act()

    def reset(self):
        self.policy_user.end_episode()


robot_user = action_chunk_broker.ActionChunkBroker(
    SequencesPolicy_user("http://YOUR_GPU:8000", token="..."), action_horizon=8)
```

## Where the GPU comes from

Any GPU the robot can reach on port 8000. [How do I get a GPU near my robot?](how-do-i-get-a-gpu-near-my-robot.md)
covers the case where you have none nearby. The robot connects to that GPU's address.

On General Sequences, `sequence deploy` run in your openpi checkout makes the policy's image from the checkout's
`uv.lock`. lerobot brings `evdev`, which reads a keyboard and has no wheel, so the build stops at it: leave it out with
`image=sequence_ai.Image.from_project(exclude=["evdev", "pynput"])` in `@sequence_ai.policy`.
