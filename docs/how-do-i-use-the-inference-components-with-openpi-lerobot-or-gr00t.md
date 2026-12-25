# How do I use the inference components with openpi, LeRobot or GR00T?

Keep the model and the server you have, and add the component that fits where your model spends its time. Which
component applies depends on the framework the policy runs in, not on its name:

| Your policy | `optimize` | `batcher` and `slack` | `replicas` |
|---|---|---|---|
| A PyTorch policy with a denoising loop: GR00T, LeRobot's diffusion and flow policies, or your own | Tried: CUDA graphs of what repeats, kept only where acts are at least 10% faster. Of these, only GR00T N1.7 has a measured gain so far | Apply where your model takes a batch | One replica per GPU |
| openpi's models under JAX (π0, π0.5) | Tried when you ask, `cuda_graphs=True, whole_graph=True`: XLA already compiles each jitted function whole, and π0.5 keeps its GPU 98% busy | Apply. Measured on π0.5's batched call, and `slack` in a test server around it | One replica per GPU |

What follows is where each component goes and what was measured on the models themselves.

## GR00T, and other PyTorch policies: a faster forward pass

```python
import sequence_ai

# infer_user(observation) -> its output: your policy's call, as your code makes it
fast_user = sequence_ai.engine.optimize(infer_user, examples_user)    # 32 or more of your robot's observations
print(fast_user.report["on"])                                          # for example ["cuda_graphs", "whole_graph"]
```

`serve(infer_user, ...)` runs the same during its warm-up. Measured with `sequence serve`: GR00T N1.7 on an L4, its
diffusion transformer and the action encoder and decoder graphed, acts from 149.9 ms to 117.5 ms, with exactly the same
outputs. The report says which modules were graphed and why any switch stayed off, and
[`examples/check_on_a_gpu.py`](../examples/check_on_a_gpu.py) compares every output with eager mode's on your GPU. [How do I make a PyTorch robot policy faster without changing its
outputs?](how-do-i-make-a-pytorch-robot-policy-faster-without-changing-its-outputs.md)

## openpi and LeRobot: more than one robot on a GPU

openpi's policy server calls the model once for each request, with no batching across connections, and LeRobot 0.7's
policy server holds one robot session (both verified in their source code:
[the comparison page](comparison.md)). To
serve several robots in one forward pass, the requests must reach the model as a batch. With `sequence serve` that is
one decorator, `@sequence_ai.concurrent`. For an openpi policy, copy [`openpi_fast.py`](../examples/openpi_fast.py)
beside your policy and use its `infer_batch(policy, observations)` in openpi's environment with sequence-ai installed
beside openpi (`pip install sequence-ai`):

```python
from openpi.policies import droid_policy

import sequence_ai
from openpi_fast import create_trained_policy, infer_batch     # openpi_fast.py, beside your policy


@sequence_ai.policy(hz=15, action_chunk_valid_len=15, action_chunk_replan_at=8)
class Pi05DroidBatched_user:
    def __init__(self):
        self.policy_user = create_trained_policy(config_user, checkpoint_dir_user)   # openpi's arguments

    @sequence_ai.sample
    def sample_user(self):
        return [("observe", droid_policy.make_droid_example()), ("act",)] * 3

    @sequence_ai.concurrent(sizes=[1, 2, 4], collate=False)
    @sequence_ai.infer
    def infer_user(self, observations_user):                        # the acts that run together, as a list
        return infer_batch(self.policy_user, observations_user, sizes=(1, 2, 4))   # an answer for each
```

`config_user` and `checkpoint_dir_user` are openpi's config and its downloaded checkpoint, as
[How do I run π0 (openpi) on a remote GPU?](how-do-i-run-pi0-openpi-on-a-remote-gpu.md) shows;
[`examples/serve_openpi_batched.py`](../examples/serve_openpi_batched.py) is this class with them.

In a server of your own, a handler around the model's batched call does the same:

```python
from sequence_ai.engine.batcher import Batcher

# infer_a_batch_user(observations: list) -> list
batcher_user = Batcher(infer_a_batch_user, sizes=[1, 2, 4], wait_ms=2.0)


async def handle_user(observation_user):  # each connection's handler
    return await batcher_user(observation_user)
```

`infer_a_batch_user` stacks the observations, calls the model once, and splits the output. For an openpi policy that is
`infer_batch(policy, observations)`: each observation through the policy's input transform, the results stacked, one
call of the model's `sample_actions`, and each row through the output transform, the dict `infer()` returns for it. It
also leaves out of the batch what no token attends to - an image masked out in every observation, and the prompts'
padding where several run together - and pads the batch to the smallest listed size that holds it. Each action draws
its own noise, or takes the one you pass for it (`noises=`, as `infer(observation, noise=...)` takes it). The
[FAQ's output comparison](faq.md#does-any-of-this-change-my-policys-outputs) gives measured differences by batch size.
Under JAX each batch size compiles on its first call. Compilation can take tens of seconds, so `@sequence_ai.sample`
runs it before the server says it is ready.

A server that holds a batch by each robot's slack runs its own loop with `slack` in place of `Batcher`:
[How many robots can one GPU serve?](how-many-robots-can-one-gpu-serve.md#measured) has what one GPU answered in time.

## Any of them: the model off the server's event loop

```python
from sequence_ai.engine.replicas import ReplicaPool

pool_user = ReplicaPool(load_user, replicas=1)                     # load_user() builds the policy in its own process


async def handle_user(observation_user):                           # each request's handler
    return await pool_user.run(observation_user)
```

Run one replica per GPU: one copy of the model answers all its robots in one pass.

## The connection to the robot

The inference components run on the server. For the link between the robot and the GPU, serve the policy with
`sequence serve` and connect the robot with `sequence_ai.connect()`, and [what is on by
default](what-is-on-by-default.md) is on that connection ([How do I run π0 (openpi) on a remote
GPU?](how-do-i-run-pi0-openpi-on-a-remote-gpu.md)).

## When it applies

- `optimize`'s graphs apply to PyTorch models; a JAX model compiles its own kernels, and gets XLA's command buffers.
