# How do I run a template on my own GPU?

`sequence init` the template, install what its image installs, and run `sequence serve` in its folder. The policy is
built as a deployment builds it, with the template's own weights, and a robot connects to your GPU's address instead of
the deployment's name.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install sequence-ai
# your key: it downloads the weights of the template
export SEQUENCES_API_KEY=...
sequence init pi05-droid my_pi05_user
cd my_pi05_user
# once you have what its image installs, by the lines below: on port 8000, until Ctrl-C
sequence serve
```

On the robot, only the address changes:

```python
import sequence_ai

policy_user = sequence_ai.connect("http://my-gpu:8000", token="...")
policy_user.observe(observation_user)
answer_user = policy_user.act()
```

## What `sequence serve` does

- Before it downloads anything, it names the packages the template's image installs and your machine lacks, and stops if
  torch or JAX is one of them.
- It builds the folder's `@sequence_ai.policy` class as a deployment does: its `init=` filled, `{weights}` with the
  folder its weights are in.
- It downloads a template's weights with your key (an inference key is enough) into
  `~/.cache/sequence-ai/weights/<template>/<version>`, each file checked by its sha256. A second run downloads nothing;
  `sequence weights get <template>` downloads them alone.
- It serves the class's `@sequence_ai.infer`: a `@sequence_ai.concurrent` policy's acts in its listed batch
  sizes, stacked into one batch as on the platform.
- It runs the class's `@sequence_ai.shutdown` when you stop it, with Ctrl-C or, as `docker stop` and systemd do, with a
  `SIGTERM`. It ends within 9 s of that `SIGTERM`, the act it is in and `@sequence_ai.shutdown` done or not, and says
  which was not; a second signal ends it at once.

## What it keeps for the next start

`sequence serve` keeps what takes longest to work out, so a second start does not work it out again:

| Folder | What it keeps | At most |
|---|---|---|
| `~/.cache/sequence-ai/jax` | The programs a JAX policy compiled. | 4 GiB |
| `~/.cache/sequence-ai/compiled` | What a policy compiled itself, such as a TensorRT engine, and put in the folder `$SEQ_COMPILED_DIR` names. | 4 GiB of each policy's older ones |
| `~/.cache/sequence-ai/optimize` | Which speed-ups a PyTorch policy's checks turned on: `cuda_graphs` and `whole_graph`. | 8 MiB |

- **It is worked out again when something changes.** JAX compiles again when the computation, the GPU or its own version
  changes. The checks run again when your policy's modules, their code, its weights, what it compiles itself with
  `torch.compile`, its `@sequence_ai.sample` observations, its batch sizes or its switches change, or the GPU, its
  driver, or the version of torch, CUDA or sequence-ai does.
- **It never stops a start.** A file that is damaged or does not fit is compiled, or checked, again, and a folder that
  cannot be written only means nothing is kept. A check that turned nothing on is kept for a week, and one that failed
  is not kept.
- **To clear it, delete the folder.** As a server starts, files past the limit go, what was unused longest first.
- **Your own folder for JAX.** Set `JAX_COMPILATION_CACHE_DIR` and JAX keeps its programs there, with no limit of ours.
  Set it to nothing, and JAX keeps none.
- **What JAX runs on the CPU compiles at each start** with jaxlib 0.5.1 to 0.6.0, in your own folder too. Read back from
  the disk, a loop whose length is not known as it compiles does not run there: your own `jax.lax.while_loop`, or one
  inside JAX, as `jax.random.gamma` has. In a process your policy starts itself, set
  `JAX_ENABLE_COMPILATION_CACHE=false`.
- **What your policy compiles itself.** `$SEQ_COMPILED_DIR` is an empty folder at first, and again when a file of your
  policy or its weights, an installed package or the GPU changes. Read it in `__init__`: what your file reads as it is
  imported is a folder of that start alone. Set it to a folder of your own to keep one whatever changes.

The CUDA graphs themselves are captured again at each start. `--torch-compile`, `--tensorrt` and `--precision fp8` keep
what they build in `compile`, `tensorrt` and `fp8` beside those folders, and are checked at every start, because they
change the outputs.

## Install what the image installs

The template's `policy.py` names its image: a base, the packages `requirements-policy.lock` pins, and the steps after
them. Install the same on your machine before `sequence serve`; where the template's README has the lines for it, as
gr00t-droid's has, use those. For pi05-droid, which deploys on an L4 and holds about 17 GiB of memory while it loads,
on a Linux machine with an NVIDIA GPU:

```bash
uv venv --python 3.11 && . .venv/bin/activate
uv pip install sequence-ai "uv>=0.12.22"
sequence init pi05-droid my_pi05_user && cd my_pi05_user
# as its image does: opencv-python is its cv2, and hf-xet stays at the version that sends your files at a deploy
printf 'opencv-python-headless\nhf-xet\n' > left_out_user.txt
uv pip install --excludes left_out_user.txt --no-deps --require-hashes -r requirements-policy.lock
uv pip install --no-deps -e third_party/openpi/packages/openpi-client -e third_party/openpi
uv pip install --no-deps "lerobot @ git+https://github.com/huggingface/lerobot@0cf864870cf29f4738d3ade893e6fd13fbd7cdb5"
# the check its frozen.toml names
python -c "import openpi.policies.policy_config, openpi_client, lerobot, cv2"
# your key: it downloads the weights of the template
export SEQUENCES_API_KEY=...
sequence serve
```

The same lines install pi05-droid-qwen. Another template's `policy.py` names the Python its lock is made for, mostly
`python="3.12"`: give `uv venv` that one. Where the lock's `torch` ends in `+cu128` or `+cu130`, it is a build PyPI does
not have, and the line that installs the lock names PyTorch's own two pages. For abc-vla-yam, whose image installs its
lock and nothing after it:

```bash
uv venv --python 3.12 && . .venv/bin/activate
uv pip install sequence-ai "uv>=0.12.22"
sequence init abc-vla-yam my_vla_user && cd my_vla_user
echo hf-xet > left_out_user.txt
uv pip install --excludes left_out_user.txt --no-deps --require-hashes -r requirements-policy.lock \
    --find-links https://download.pytorch.org/whl/torch/ --find-links https://download.pytorch.org/whl/torchvision/
export SEQUENCES_API_KEY=...
sequence serve
```

Leave the two pages out for any other lock, such as pi05-droid's: uv would take a build for another card from them, and
stop at its hash.

The first `sequence serve` downloads the weights; the template's README says how large they are, under Weights. The
server is ready when it prints `ready`: the robot's `connect()` waits for that, 10 minutes at most.

## On a Mac

toy-policy, act and smolvla run on a Mac too, on its CPU; the others need an NVIDIA GPU. Each answer takes longer there
than on a GPU, smolvla's by a second or more, and an arm may stand still until it comes. The lock also pins what a Linux
machine's `torch` brings for a GPU, which has no build for a Mac: leave that out.

```bash
uv venv --python 3.12 && . .venv/bin/activate
uv pip install sequence-ai "uv>=0.12.22"
sequence init act my_act_user && cd my_act_user
(echo hf-xet; grep -oE '^(nvidia-|cuda-|triton)[a-z0-9-]*' requirements-policy.lock) > left_out_user.txt
uv pip install --excludes left_out_user.txt --no-deps --require-hashes -r requirements-policy.lock
```

The template's README goes on from there: act is trained on your recordings first, then served.

## Try it on a CPU

toy-policy has no weights and runs on a CPU, so the whole loop runs on one laptop:

```bash
sequence init toy-policy toy_user
cd toy_user
sequence serve --port 8000
```

```python
import sequence_ai

policy_user = sequence_ai.connect("http://127.0.0.1:8000", token="...")
policy_user.observe({"state": [0.0], "target": [0.5]})
print(policy_user.act())                                       # {'actions': [[0.1]]}
```

## Your own weights

`--weights <folder>` reads a folder instead of downloading, such as your own fine-tune of the template's checkpoint. A
policy whose weights come in named parts takes `--weights <part>=<folder>` for each.

`sequence serve` serves a policy whose `@sequence_ai.infer` takes the observation, and one that keeps each episode's
state (`@sequence_ai.observe`) as a deployment does, handing it each robot's episode.
