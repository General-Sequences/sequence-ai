# For coding assistants

SequenceLink is an open-source framework for serving robot policies from remote GPUs over wide-area networks. Three
parts of it are developed in this repository: the inference layer in `sequence_ai/engine/` and the network layer in
`sequence_ai/network/`, independent components of one file each that work with any policy server, and an arm's package
and URDF reader in `sequence_ai/arms/`. A change here is almost always a change to one of those files.
[`llms.txt`](llms.txt) maps the files; each module's docstring is its reference.

The rest of the package, `seq/` and the modules of `sequence_ai/` outside those three directories, holds what a policy is
written with, `sequence init`, `sequence train`, `sequence serve` and `sequence weights get`, `chat(server=...)`,
`check` and the code under the connection. It is developed in General Sequences' own repository and published here, as
it ships, at each release: its files carry no comments and its tests are not here. Do not edit it in a pull request;
propose the change in an issue. The client of General Sequences' hosted service is `sequence-cloud`, which is not in
this repository.

## Set up and test

```bash
uv venv --python 3.11
uv pip install -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/ruff check sequence_ai/engine sequence_ai/network sequence_ai/arms tests examples bench tools
```

The suite is the components' own. It runs in about a minute and needs no network and no GPU: the `cuda_graphs` and
`optimize` tests substitute a fake graph for the GPU's, and the `replicas` tests start real processes. `examples/check_on_a_gpu.py` runs
the capture on a real GPU. One test reads Linux's `TCP_INFO` and skips itself elsewhere.

## Layout

- `sequence_ai/engine/<component>.py` and `sequence_ai/network/<component>.py`: one component, one file. Its tests are
  `tests/engine/test_<component>.py` or `tests/network/test_<component>.py`, and its runnable example is
  `examples/components/<component>.py`.
- `sequence_ai/engine/serve.py` and `sequence_ai/engine/optimize.py` combine components. `optimize`'s switches are
  `cuda_graphs.py`, `xla.py`, `compiled.py`, `fused.py`, `fp8.py`, `cfg_parallel.py` and `pipeline_parallel.py`, the last
  three on `fused.py`'s patches. What `serve.py` keeps of a robot's episodes is in files of its own beside it
  (`data_plane.py`, `episodes.py`, `stream.py` and the ones they import).
- `sequence_ai/engine/train.py`, `lerobot.py` and `trained.py` are `sequence train`'s: the run, the dataset it reads
  and the file of weights it writes. `lerobot_check.py` (with `mp4.py`) and `lerobot_writer.py` are `sequence data`'s:
  what a dataset holds, and a robot's recordings written as one, `connect(record=)`'s (`sequence_ai/act/record.py`) too.
- `bench/`: the tool that measures a link. Standard library only; it imports nothing from the package.
- `examples/`: `first_action.py` is one action from the toy policy; `quickstart_policy/` and `quickstart_robot.py` are
  the quickstart, a policy served with `sequence serve` and the robot's own loop; `quickstart_batching.py` batches five
  robots; `pytorch_policy/` is a PyTorch model in a policy class; `train_policy/` is one trained by `sequence train`
  and served; `training_loop/` serves one, records and labels what its robot did, and trains it again, round after
  round; `openpi_fast.py` is openpi's loading and `infer()` for a batch, faster, a file a user puts beside an
  openpi policy, and `serve_openpi_batched.py` serves with it;
  `serve_with_replicas.py` uses three inference components together; `graph_a_module.py` and `check_on_a_gpu.py` run
  `optimize()`; `fleet_on_a_clock.py` prints what `slack` runs on a simulated clock to compute a capacity;
  `fleet_on_serve.py` runs four robots in front of `serve(hz=...)`; `components/` has a file for each component.
- `seq/`, `seq_launch.py` and the rest of `sequence_ai/`: published here as they ship, not edited here.

## Rules for a change

- **Never change a model's outputs to make it faster unless the user asked.** `optimize` keeps a switch that is on by
  default only when the outputs equal eager mode's byte for byte, and one that changes them only within the user's
  `tolerance`; a change that weakens either check is not accepted. Nothing in the network layer changes
  a policy's outputs or a machine's settings.
- A component that can be used alone stays one file that imports none of the others. Standard library first; an optional dependency is
  imported where it is used (torch and JAX inside the functions that use them).
- A number in a docstring or in the README states what it was measured with: the model and the GPU, or the payload and
  the link's RTT, and how many samples. A number you did not measure is not written. Document what a component does,
  when it applies and what it requires, next to the component; results go in the component's own documentation.
- No silent fallback: a component that cannot do its job reports it.
- No cloud's name, internal address or customer's name anywhere.
- A new component includes its test, its example in `examples/components/`, a row in the README's table and a line
  in `llms.txt`.
- Lines are at most 120 columns. Every commit is signed off: `git commit -s`.

[`CONTRIBUTING.md`](CONTRIBUTING.md) has the full rules for a pull request.

## A policy written with this package

`sequence serve` replays a PyTorch module a policy calls again and again from CUDA graphs only where a graph can capture
it. Write a policy's model as the CUDA graph checklist says
([docs/quickstart.md](docs/quickstart.md#cuda-graph-checklist)):

- Read nothing back to the CPU in a module called again and again: no `.item()`, `.tolist()`, `.cpu()`, `if t.any()`
  or `if t.all()`, `nonzero`, or boolean indexing. On a GPU, `"text_mask": None if text_valid.all() else text_valid`
  reads a value back to the CPU at every call, and a CUDA graph cannot capture it.
- Make checks and mask decisions at the start of each act, outside the denoising loop.
- Keep each step's shapes the same.
- Hand what changes between two acts to the call as an argument: a graph sees no change to the model itself, such as
  another LoRA, a number set on it, or an instruction's features kept until the next one, and goes on answering as
  before the change. A call that keeps pictures for its next acts is looked for as it is checked, and is not graphed;
  one that writes them over in place, or begins to keep them only some acts into an episode, may not be found. Where
  yours is one of those, serve with `--no-cuda-graphs --no-whole-graph`.
- Draw noise from a generator with a seed.
- Run `sequence serve . --time` on your own machine first, and read its optimize lines.

Where a capture fails, its optimize line says which line of the policy's code read a value back, and links to the list:

```text
optimize: cuda_graphs off - <module>: it reads a value on the GPU back to the CPU at <file>:<line> (<code>), which a CUDA graph cannot capture - see https://generalsequences.com/docs/policy/#cuda-graph-checklist
```

A deployment's build log says the same after `speed-ups: off -`, and `sequence policy status` after
`CUDA graphs: off -`.
