# How do I make a PyTorch robot policy faster without changing its outputs?

Replay the module your policy calls many times per run, its denoiser, from CUDA graphs captured from its own eager
kernels. `sequence serve` does that by default while it warms the policy up: it finds the modules, captures them, and
keeps the graphs only when the outputs on its `@sequence_ai.sample` episode equal eager mode's byte for byte and acts
are at least 10% faster. On GR00T N1.7 on an L4, `sequence serve` graphed its diffusion transformer and the action
encoder and decoder beside it, and acts were 1.27 times faster with exactly the same actions. It gains nothing on a
model that already fuses and graphs its kernels.

```bash
# its warm-up prints a line for each switch it tries: on or off, the modules, why
sequence serve my_policy_user
```

Nothing else in your code changes. Each graphed module stays where it is in your model, the same object of the same
class, with its weights, its `state_dict` and its hooks unchanged. Only its `forward` is replaced.
[How do I make a policy faster without changing its outputs, and what does each switch change?](how-do-i-make-a-policy-faster-without-changing-its-outputs.md)
has every switch and what its line says.

## Why this is faster

A vision-language-action policy with a diffusion or flow action head calls its denoiser several times per inference.
In eager PyTorch at batch 1, each of those calls launches many small kernels one by one, and launch overhead
dominates: on GR00T N1.7 on an L4 the GPU was busy 41% of the time. A CUDA graph replays the same kernels as one
launch.

## Why the outputs do not change

A graph replays the same kernels that eager mode ran, in the same order, so its arithmetic is identical. A compiler
that fuses kernels changes the order of the arithmetic, and with it the outputs. The three were measured on the same
model and GPU:

| Approach | Speed | Outputs |
|---|---|---|
| `torch.compile(backend="cudagraphs")` | 1.00× | unchanged |
| `torch.compile`, inductor | 1.45× | changed: 0.0051 apart on average |
| `cuda_graphs` | 1.54× | exactly the same, on inputs it was not captured on |

GR00T N1.7 on one L4, 2026-11-01: its DiT alone captured by hand, each approach timed against eager mode in the same
process.

`sequence serve` verifies the equality instead of assuming it. It runs the `@sequence_ai.sample` episode's observations
with fixed random states, in eager mode and then with the graphs, and keeps them only if every output is equal byte for
byte. Each act of the sample is checked as the sample's episode reaches it: a policy that keeps its episodes has the
sample's acts played in their order, one episode after another - its observations handed over before each act - so
every act starts from the state a robot's episode gives it, and each pass plays each act once. Its timing goes in
rounds of one episode each, every act timed where it comes, with the graphs and without in turn. An act the policy
answers without running the model, from a queue an earlier act filled, is neither counted nor timed.

After that, each new shape is run in eager mode once, captured, and replayed on the same inputs; its graph is kept only
if the two outputs are equal. A shape whose capture fails or differs runs in eager mode from then on, which is reported
once. A call takes 8 shapes at the most, graphed or not: each new shape after that runs in eager mode, reported once.

## Which modules it graphs

Each module called more than once per run with the same shapes, on the GPU: a module that runs on the CPU, such as one
that resizes your camera's frames, is never graphed. `sequence serve` counts the calls each module gets while
the episode runs, graphs those that repeat, the outermost and slowest first, and then tries `whole_graph`: the
run's whole call into the model as one graph, its denoising loop and the noise it draws included. Its `cuda_graphs`
line names the modules, and its `whole_graph` line the call.

[`examples/graph_a_module.py`](../examples/graph_a_module.py) runs it on a small flow-style model, and runs on a
machine with no GPU, where it prints that nothing was captured and leaves the model unchanged.

## CUDA graph checklist

A module is graphed only when a graph can capture it. Write your model so that one can:

- **Read nothing back to the CPU in a module called again and again:** no `.item()`, `.tolist()`, `.cpu()`,
  `if t.any()` or `if t.all()`, `nonzero`, or boolean indexing. On a GPU,
  `"text_mask": None if text_valid.all() else text_valid` reads a value back to the CPU at every call, and a CUDA graph
  cannot capture it.
- **Make checks and mask decisions at the start of each act, outside the denoising loop.**
- **Keep each step's shapes the same.**
- **Hand what changes between two acts to the call as an argument.** A graph sees no change to the model itself:
  another LoRA, a number set on it, an instruction's features kept until the next one, and it goes on answering as
  before the change. A call that keeps pictures for its next acts is looked for as it is checked, and is not graphed;
  one that writes them over in place, or begins to keep them only some acts into an episode, may not be found.
  Where yours is one of those, serve with `--no-cuda-graphs --no-whole-graph`.
- **Draw noise from a generator with a seed.**
- **Run `sequence serve . --time` on your own machine first,** and read its optimize lines.

Where a capture fails, its optimize line says which line of your code read a value back, and links to this list:

```text
optimize: cuda_graphs off - <module>: it reads a value on the GPU back to the CPU at <file>:<line> (<code>), which a CUDA graph cannot capture - see https://generalsequences.com/docs/policy/#cuda-graph-checklist
```

On General Sequences' platform, a deployment's build check tries CUDA graphs for an official template's code as
published. For your own code it tries them when you ask, with `sequence deploy --speedups trial`, and at each deploy
after that while the version that serves has them on. Where a capture failed, its build log says the same after
`speed-ups: off -`, and `sequence policy status` after `CUDA graphs: off -`.

## Check it on your GPU

Its warm-up lines are the check: each switch that is on was compared with eager mode on every observation, byte for
byte, and timed against it. A server's `/ping` lists the switches on, and
`python -m sequence_ai.check http://<gpu>:8000 --token "..."` prints them on the robot.

[`examples/check_on_a_gpu.py`](../examples/check_on_a_gpu.py) runs `optimize()` on a real GPU and compares every output
with eager mode's: on inputs it never saw, the model's random noise unchanged, a new batch size captured on its first
call. On an L4, its small flow-style model went from 12.09 ms to 1.22 ms per run, with every check passing.

## What it is safe against

- **A graph whose output differs is never used.**
- **A failed capture does not change your model's random noise.** Each capture is tried on a clone of the GPU's
  random generator, and the generator is put back as it was if a capture fails.
- **What your model checks about its module still holds:** `isinstance`, its type, its methods and its hooks, which
  fire around a replayed call too.

## When it applies

- **A PyTorch model that launches many small kernels.** A model that already fuses and compiles its kernels, such as
  π0.5 under JAX at 98% GPU-busy, has no launch overhead to remove.
- **A module called many times per run.** A module called once has one launch sequence to save.
- **Shapes that repeat.** Each new shape is captured and checked once, so a module gains from a shape's second call
  on. A prompt of a new length is a new shape, captured the first time it occurs, up to 8 shapes a call.
- **A CUDA GPU.** Without one, nothing is graphed, the report says so, and the model runs as before.
- **torch 2.4 or later,** which lets a capture swap the GPU's random generator; with an earlier torch, nothing is
  captured.
