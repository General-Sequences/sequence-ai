# FAQ: errors you may see, and what to do next

Each entry starts with what to do. The error text under it is the code's own, as of sequence-ai 0.71.2 (macOS on Apple
silicon, Python 3.12).

Network layer (`sequence_ai.network`):

- [Installing](#installing)
- [Connecting](#connecting)
- [Sending and reading](#sending-and-reading)
- [On the server](#on-the-server)
- [What a component reports about your machine](#what-a-component-reports-about-your-machine)
- [A network component made nothing faster](#a-network-component-made-nothing-faster)

Inference layer (`sequence_ai.engine`):

- [`optimize`](#optimize)
- [`batcher`](#batcher)
- [`replicas`](#replicas)
- [`slack`](#slack)

[General](#general)

## Installing

### `ModuleNotFoundError: No module named 'numpy'` or `'uvicorn'`

The quickstart's two files import numpy, and its server runs under uvicorn. Both are dependencies of `sequence-ai`, so
`pip install sequence-ai` installs them. The error appears where the files were copied into a project that has neither:
`pip install numpy uvicorn`.

```text
ModuleNotFoundError: No module named 'numpy'
ModuleNotFoundError: No module named 'uvicorn'
```

numpy is optional for the components themselves. Without it, `connect()` and `msgpack_io` carry plain values, and an
array the server sent comes back as nested lists:

```text
{'state': [0.0, 1.0], 'prompt': 'pick'}
```

### `ImportError: resizing a frame requires Pillow, which is not installed`

Pillow is a dependency of `sequence-ai`. The error appears where `frames.py` was copied into a project that has no
Pillow: `pip install pillow`. `frames.resize_image`, `frames.encode` and `frames.decode` use Pillow; no other component does.

```text
ImportError: resizing a frame requires Pillow, which is not installed: pip install pillow
ImportError: encoding an array or PIL image requires Pillow, which is missing or broken: pip install pillow. Pass a base64 str or encoded bytes to avoid it.
```

The first line is what `frames.resize_image` raises, the second what `frames.encode` raises.

### What do I install?

| You use | Install |
|---|---|
| `connect()` on the robot, `frames`, `window`, `ping`, `tcp_link`, `one_write` under uvicorn, `wifi_power`, `msgpack_io`, `latency_stats`, every inference component, numpy arrays in observations or responses | `sequence-ai`, nothing more |
| `sequence serve`, and the quick start's server | `sequence-ai`, on Python 3.10 or later |
| `sequence_ai.Video`, `Depth` and `Tactile`, and pictures sent as video keyframes, `connect()`'s default | `sequence-ai`, on Python 3.10 or later; on 3.9, pictures go as they are |
| `bench/`, the measuring tool | a checkout of the repository; `client.py` and `server.py` are standard library only, `ws_bench.py` needs `websockets` and `zenoh_bench.py` `eclipse-zenoh` |

Python 3.9 or later on the robot; 3.10 or later for `sequence serve` and for video.

## Connecting

### `Unavailable: ... had no answer from http://...:8000 (nothing listens there, or this machine's network does not reach it)`

`wait_until_ready()` reached nothing at that address before its bound. Check, in this order:

1. The server is running, and its log shows the port you gave `connect()`.
2. The server listens on an address the robot can reach. `127.0.0.1` is reachable from the same machine only.
   `sequence serve` listens on every address unless it is given `--host`.
3. The URL starts with `http://`, has the port, and its host name resolves: `connect("http://YOUR_GPU:8000")`. A
   misspelled name gives the same line.
4. The GPU's firewall lets the robot's address in on that port: a closed one drops the robot's packets, and nothing
   answers.

```text
sequence_ai.errors.Unavailable: 127.0.0.1-8000 had no answer from http://127.0.0.1:8000 (nothing listens there, or this machine's network does not reach it) after 3s (wait_until_ready timeout_s)
```

Without `wait_until_ready()`, the first act meets the same thing as it opens the robot's stream:

```text
sequence_ai.errors.Unavailable: worker unreachable after 5 reconnect attempts: the stream to the worker did not open: the worker could not be reached (1 try in 0.0 s, the last in its TCP connect) (hint: a robot reaches its worker on one WebSocket (wss): check that this machine's network lets it through)
```

### `UserWarning: connect(): http://... is a public address, and nothing sent over http:// is encrypted`

The server's address is one the internet routes to, and over `http://` the token, the observations and the actions
cross it as they are: any network on the way can read them, or change an action. Start the server with
`sequence serve --tls` (`serve(policy, tls=True)` in Python) and connect to its `https://` address with the
fingerprint it prints: the robot then accepts that server's certificate alone, and everything between them is
encrypted. An address of this machine or of a private network is not warned of.

```python
policy_user = sequence_ai.connect("https://YOUR_GPU:8000", token="...", fingerprint="...")   # the two it printed
```

### `CertPinError: the server at https://... presented another certificate than fingerprint= pins`

What answered at the address serves another certificate than the one whose fingerprint the robot gave, so nothing was
sent to it. Either the server's certificate was made again - it is kept in `~/.config/sequence-ai/tls`, and made anew
only once that file is gone - or something between the robot and the server answers in its place. The server prints
its fingerprint each time it starts: compare it with the one the robot passes.

## Sending and reading

### `AuthError: the server at ... refused this robot's ping (401)`

The robot sent no token, or another than the server's. `sequence serve` asks for one by default: the one it printed as
it started (a new one each time), or the one it was given with `--token` or as `SEQ_SERVE_TOKEN` on the GPU. Connect
with it, `sequence_ai.connect(url, token="...")`, or set `SEQ_SERVE_TOKEN` on the robot. `wait_until_ready()` and
`act()` raise it at once: asking again changes nothing.

```text
sequence_ai.errors.AuthError: the server at http://127.0.0.1:8000 refused this robot's ping (401) (hint: it asks for its token, the one it printed as it started or was given: connect(url, token=...))
```

### `the policy raised ...`

The policy raised on the observation the act was answered from. The error carries what it raised: its type, its
message and its traceback, on `.remote_traceback` - the policy's own frames, down to the line that raised, from
`sequence serve` and from a deployed policy alike. `sequence serve` names them by their paths on your machine, and the
terminal it runs in prints them as well; a deployed policy names the files you deployed by their paths in that folder
(`policy.py`), the platform's frames and the libraries' left out, and `sequence policy logs <name>` has the whole of
it, under the request id the message names. The server goes on answering the next acts. A built-in exception, such as
`KeyError`, comes back as itself; any other as `PolicyError`, whose `exception_type` names it with its module:
`policy.GripperStuck`.

```text
KeyError: "the policy raised KeyError: 'camera' (its traceback: this error's remote_traceback, and the log of the server that answered)"
```

```python
try:
    action_user = policy_user.act()
except KeyError as error_user:
    print(error_user.remote_traceback)      # the policy's frames, down to the line that raised
```

### `InvalidRequest: ... takes its inputs by name (...), and these lack ...`

The observation is not what the policy reads, and the message says how: change what the robot sends. The next act after
an observation the policy reads is answered. A policy refuses an observation the same way by raising
`sequence_ai.engine.convert.ConversionError`, as one that drives another robot does. An act before any observation is
refused too: `observe()` before `act()`.

```text
sequence_ai.errors.InvalidRequest: MyPolicy_user.get_action takes its inputs by name (camera, state), and these lack 'camera'
sequence_ai.errors.InvalidRequest: this policy drives an arx_x5, and the observation's robot is 'so101'
sequence_ai.errors.InvalidRequest: episode cdd5eef451264f4a975ed7712a1e7fa3 has no observation yet: observe(x) before act()
```

`frame 3 was refused: ...` names an observation that did not read, or that the policy's `@seq.observe` function refused.
The server takes no observation of that episode after it, so every act says so until the robot calls `end_episode()`.

To a client that is not the SDK, each of these is a 400 whose `details.reason` is `observation`, `reserved_key` or
`no_observation`. Before 0.67.1, an observation the policy does not read was a 500, and an act before any observation a
409.

### `PolicyError: the policy's answer cannot go back as msgpack: ...`

The policy returned something msgpack cannot carry. Return JSON-like values, bytes and numpy arrays; torch tensors and
JAX arrays are turned into numpy arrays for you.

```text
sequence_ai.errors.PolicyError: the policy's answer cannot go back as msgpack: object cannot be sent as msgpack (JSON values, bytes and numpy arrays can)
```

### `InvalidRequest: observe(): this observation cannot be sent - ...`

The observation contains something msgpack cannot carry, and nothing was sent. Send JSON-like values, bytes and numpy
arrays: convert a set to a list, and an object to a dict of its fields. An array of Python objects (dtype object) is
refused on purpose: reading one back would run code the sender chose.

```text
sequence_ai.errors.InvalidRequest: observe(): this observation cannot be sent - set cannot be sent as msgpack (JSON values, bytes and numpy arrays can)
sequence_ai.errors.InvalidRequest: observe(): this observation cannot be sent - a numpy array of dtype object is not carried: only plain numeric, bool and string dtypes are
```

An observation of more than about 64 MiB, before compression, is refused too: no server takes one. The message gives
its size and the most. Send less at once, such as fewer frames of a window or fewer points.

```text
sequence_ai.errors.InvalidRequest: observe(): this observation cannot be sent - it is 70.0 MB, and a server takes at most 63.9 MB of one
```

On a hosted deployment, every dict key in an observation must also be a string. The message names the key and what to
write: `{"0": 0.1}` for `{0: 0.1}`. A server of your own takes int and bytes keys too.

```text
sequence_ai.errors.InvalidRequest: observe(): this observation cannot be sent - note_user has a key 0 (int); keys are strings: write "0"
```

### `observation 1 of this episode was refused ...`, or `was not sent ...`

`act()` raises this when it would act on an older observation than the newest one your robot made. What clears it
depends on why that observation did not reach the policy:

- **`observe()` refused it**: `observe()` the next one, or call `end_episode()`.
- **The connection was down when you called `observe()`** (`was not sent`, an `Unavailable`): call `observe()` again.
- **The server refused it**, such as one it could not read, or one larger than a smaller `limit=` you gave `serve()`:
  call `end_episode()`. No later act of that episode is answered.

```text
sequence_ai.errors.InvalidRequest: observation 1 of this episode was refused (it cannot be sent: note_user has a key 0 (int); keys are strings: write "0"), so its acts are not answered: each would be answered from an older observation (hint: observe() one without what was refused, or end_episode())
```

### `Conflict: observation ... of episode ... was not taken ...`

The server could not take your robot's newest observation, or could not read it after a gap in its video, so it refused
the act rather than answer from an older one. Call `observe()` again, then `act()`. Over HTTP, this is a 409 whose
`details.reason` is `observation_left_out`.

```text
sequence_ai.errors.Conflict: observation 1100 of episode cdd5eef451264f4a975ed7712a1e7fa3 was not taken, and no newer one came: observe() again, then act()
```

### `UserWarning: episode was reset: the server it is on has none of what the policy kept of it ...`

The server was started again in the middle of the episode, so the policy there has nothing it kept of it: what its
observe function saw, its `episode.state`, its plans. Your robot goes on in a new episode, with its newest observation
as the first one, and acts as before. A policy that reads the newest observation alone, handed no `episode`, goes on
in the same episode. Over HTTP, this is a 409 whose `details.reason` is `episode_lost` and `details.cause` is
`not_saved`. A client of your own numbers an episode's observations from 0: where a server never had the episode, a
first one past 0 is taken for one begun elsewhere, and the episode is lost in the same way.

```text
UserWarning: episode was reset: the server it is on has none of what the policy kept of it - the server was started again, or could not read the episode back - so the robot goes on in a new episode, its newest observation the first
```

### My policy's `episode.id` is not the `episode_id` my robot gave

It begins with it. Each episode a robot opens under a name gets characters of its own after the name, and the server
adds a mark of the robot after that, so two robots that use the same name, or a program that starts again, never share
an episode. Never compare `episode.id` for equality: `episode.id == "left-arm"` is never true. `end_episode()` returns
the id the episode went under, the one `episode.id` begins with.

## On the server

### `error[conflict]: port 8000 is taken: a server already answers at 127.0.0.1:8000 on this machine`

Another program has the port, often an earlier `sequence serve` still running: `lsof -nP -iTCP:8000 -sTCP:LISTEN` names
it. Stop it, or give the server and the robot another port:

```bash
sequence serve --port 8001                               # in the policy's folder
python quickstart_robot.py http://127.0.0.1:8001
```

`sequence serve` prints, and exits with 5:

```text
error[conflict]: port 8000 is taken: a server already answers at 127.0.0.1:8000 on this machine (an earlier sequence serve still running?); stop it, or give sequence serve another --port
```

A uvicorn server of your own prints:

```text
ERROR:    [Errno 48] error while attempting to bind on address ('127.0.0.1', 8000): [errno 48] address already in use
```

### `ERROR: the policy failed on the example (KeyError: 'camera'): stopping`

`sequence serve` ran the policy on its sample's first observation before saying it is ready, and the policy raised: the
server stops, and the traceback it raises is the policy's own. Give `@seq.sample` the keys and shapes your robot sends,
or fix the policy. With a policy that reads a key its sample does not have:

```text
ERROR:    the policy failed on the example (KeyError: 'camera'): stopping
INFO:     Shutting down
...
KeyError: 'camera'
```

### Can the server ping instead, so the robot's code does not change?

Only over a WebSocket. A server that answers one HTTP request with one response cannot send anything unsolicited. See
[How do I keep a WebSocket policy server's connection warm?](how-do-i-keep-a-websocket-policy-servers-connection-warm.md)

## What a component reports about your machine

### `UserWarning: this machine restarts a connection's send window after each pause`

Do one of the two things it names, once, on the robot. Both need root. `warnings.filterwarnings("ignore", "this machine restarts")`
silences the warning without changing anything. The text below is the package's own, printed on a Mac with the Linux state
simulated; it is issued on Linux only.

```text
UserWarning: this machine restarts a connection's send window after each pause (net.ipv4.tcp_slow_start_after_idle is 1), so an upload of 0.3 MB sent after one takes several round trips. `sudo sysctl -w net.ipv4.tcp_slow_start_after_idle=0` keeps the window through pauses (a line in /etc/sysctl.d/ keeps it after a reboot), as does loading BBR (`sudo modprobe tcp_bbr`), which window.socket_options() then sets on your connections
```

[Why does my robot's upload get slow after a pause?](why-does-my-robots-upload-get-slow-after-a-pause.md) explains it.

### `Wi-Fi power saving is on for wlan0`

Run the command it gives on the robot. The text is the package's own, printed here for an interface named `wlan0`; it
is issued on Linux only, when the robot's default route is a Wi-Fi interface with power saving enabled.

```text
Wi-Fi power saving is on for wlan0, so its adapter can delay this robot's packets while it sleeps; `sudo iw dev wlan0 set power_save off` disables it until the next reboot, and `wifi.powersave = 2` under [connection] in a file in /etc/NetworkManager/conf.d/ keeps it disabled
```

### `UserWarning: this robot's observations take about ... a second at full quality and its connection carries ...`

The robot's cameras make more than its connection sends, so `sequence_ai.Video` items, `Tactile` images and the pictures
it did not mark go compressed harder, every camera alike. Nothing needs doing: they are at full quality again once the connection carries it. It is said
once a connection, after the quality has been lower for eight seconds; `policy.stats()["gauges"]["video_crf"]` says the
one in use at any time, from 23, full quality, to 33 (28 for a picture under 100,000 pixels, such as 224×224). A robot that
observes once for each act may read `this robot's largest observation is about ...` instead: one alone takes too long.

```text
UserWarning: this robot's observations take about 457 KB a second at full quality and its connection carries about 102 KB, so its video is sent compressed harder, at crf 33 (full quality: 23), until the connection carries more; where that is still too much, the newest observation goes and those before it are left out
```

Smaller pictures, fewer cameras or fewer frames a second take less. Where even the lowest quality is too much, a policy
with no `@seq.observe` is sent the newest observation and the ones before it are left out; one with `@seq.observe` is
still sent every one, and `act()` waits for them.

### `window.keep(sock)` returns `False`, `tcp_link.read(sock)` and `wifi_power.check()` return `None`

Expected off Linux: those three read or set things only the Linux kernel has. Nothing fails, and the rest works. On
this Mac:

```text
window.keep(sock): False | window.congestion_of(sock): None
window.restarts_after_idle(): False | window.check(): False
tcp_link.read(sock): None
wifi_power.check(): None
```

On Linux, `window.keep(sock)` is `False` until the kernel's BBR module is loaded (`sudo modprobe tcp_bbr`).

## A network component made nothing faster

What a network component saves depends on the link:

- On two long links, a robot sending a request every 0.53 s took no extra round trip
  after its pauses with the default settings, so there was nothing for BBR or a ping to save.
- On loopback, or between two machines on one switch, a round trip costs almost nothing, so saving one saves almost
  nothing.

The README has the [results](../README.md#results).
[Measure your own link](how-do-i-measure-the-link-between-my-robot-and-my-gpu.md) before and after.

## `optimize`

`sequence serve` tries the speed-ups during the warm-up and prints one line for each switch it tries. A switch that
stays off says why; the model keeps running as it was.

### `optimize: nothing turned on - this machine has no CUDA GPU`

The switches that keep the outputs exactly the same need a CUDA GPU that torch, or JAX, can use. That is the expected
line on a laptop. On a machine that has a GPU, check `torch.cuda.is_available()`: a CPU-only build of torch prints the
same line.

### `optimize: nothing turned on - no observation to check the outputs on: give examples=, or the policy a @seq.sample method`

The checks run the policy on the observations of its `@seq.sample` episode. Give it one, preferably of 32 or more of
your robot's own observations.

### `optimize: not tried - the policy raised on an observation with nothing turned on: ...`

The policy raised its own error, after the colon, on an observation of its `@seq.sample` episode, before any switch was
tried. Nothing was changed. Give `@seq.sample` the observations your robot sends, with the same keys and shapes.

### `optimize: cuda_graphs off - no module is called more than once a run with the same shapes`

A module called once per run has no launches to save across calls, so no module was graphed. `whole_graph` can still
cover the run's whole call; its line says whether it did.

### `optimize: cuda_graphs off - the policy's modules compute nothing on the GPU: they run on the CPU, ...`

This machine has a GPU and the policy's torch modules are on the CPU, so there is nothing for a graph to replay. Move
the model to the GPU as you load it: `model.to("cuda")`.

### `optimize: cuda_graphs off - <module>: it reads a value on the GPU back to the CPU at <file>:<line> (<code>), which a CUDA graph cannot capture - see ...`

The line it names reads a tensor on the GPU back to the CPU - `if mask.all():`, `x.item()`, `.cpu()`, `.tolist()` -
which a CUDA graph cannot capture, so the module was never captured and runs as it did. Keep the decision on the GPU
(`torch.where(mask.all(), a, b)` in place of an `if`), or do the read outside the module's call. The checklist at
https://generalsequences.com/docs/policy/#cuda-graph-checklist has the usual ones. `whole_graph` says the same of a
whole call where it finds one.

### `optimize: cuda_graphs off - its outputs differed from eager mode's on run ...`

A graph replayed an output that is not eager mode's byte for byte, so it was taken out and the model runs as it did.
The check is working as intended.

### `optimize: whole_graph off - <call>: the policy raised with it on: ...`

The policy's own code refused its call once it was replayed from a graph, with its own error after the colon: code
that reads a value back from the GPU in the middle of a run cannot be captured whole. The modules `cuda_graphs` graphs
are unaffected.

### `optimize: cuda_graphs off - 1% faster (act ... ms), under the 10% it needs`

A switch stays on only when acts are at least 10% faster with it, so it was taken out and the model runs as it did. A
switch that changes the outputs is timed as it will run, with `cuda_graphs` on in both turns, and the times on its
line say `with cuda_graphs on in both`.

### `ValueError: torch_compile changes the policy's outputs: give tolerance=...`

`torch_compile`, `fused_kernels`, `tensorrt`, `precision`, `cfg_parallel` and `pipeline_parallel` change the
outputs, so each runs only with the difference you accept: `sequence serve --tolerance 1e-3`, or
`--tolerance max_abs=0.02,cosine=0.999`.

### Every switch stayed off: no faster

In order of likelihood:

1. **The model was not launch-bound.** A model whose GPU is already busy nearly all the time has no launch overhead
   to remove: π0.5 under JAX was 98% GPU-busy.
2. **Every call has a new shape.** Each new shape is captured once; a run of new shapes is a run of captures.
3. **The sample episode was not the robot's.** Make the `@seq.sample` episode's observations as your robot sends them,
   so the shapes checked are the shapes served.

[How do I make a policy faster without changing its outputs, and what does each switch
change?](how-do-i-make-a-policy-faster-without-changing-its-outputs.md)

## `batcher`

### `ValueError: sizes [2, 4] must include 1: a call that waits alone is a batch of 1, and a batch in which the model raised is re-run call by call`

Include 1 in the sizes: `Batcher(run, sizes=[1, 2, 4])`. A call that arrives alone must be dispatched as a batch of
one.

### `ValueError: the model returned 3 outputs for a batch of 4`

Your function must return one output for each input, in order. It is given a list and returns a list of the same
length.

### My batches are all of size 1

Calls are batched only while they wait. With an idle model and `wait_ms=0`, each call is dispatched as soon as it
arrives. Raise `wait_ms` slightly (the examples use 2 ms), or expect batches only when the model is busy.

## `replicas`

### `TypeError: load must be a function a new process can import: defined at a module's top level, not a lambda and not a function inside another`

Each replica starts in its own process and imports `load_user` by name. Move it to the top of a module:

```python
def load_user():                       # at the top of a module, not inside main() and not a lambda
    model_user = build_model_user()
    return model_user.infer            # what one call runs
```

### `ReplicaStartFailed: the model's load raised: ...`

Your `load_user` raised in the replica's process; the text after the colon is its error, and the exception's `traceback`
is the replica's. Run `load()` once in a plain script to see it directly.

### `ReplicaStartFailed: the model did not load within 900 s`

The replica did not finish loading in time. For a model that takes longer: `ReplicaPool(load, start_timeout=1800)`.

### `ReplicaDied: the replica died mid-call (exit code -9)`

The process has exited: killed, or out of memory (an exit code of -9 is SIGKILL, which is also what the Linux
out-of-memory killer sends). The pool replaces it, and the call that was running gets this error. `ReplicaError`, by
contrast, is your model's own exception: the replica is alive and takes the next call.

### `ReplicaDied: the call exceeded its ... s deadline: the replica was terminated`

A call took longer than the deadline you gave it. The replica is terminated and replaced, since a model stuck in a call
cannot be interrupted any other way.

### `PoolHalted: ...`

The pool stopped replacing replicas after three consecutive deaths (`deaths_in_a_row`), or it was closed; the text
after the colon states which. A model that dies on every call is not reloaded indefinitely. Fix the cause, and create
a new pool.

### `ValueError: 1 replicas and 2 devices: one device per replica, at least one replica`

`devices` has one entry for each replica: `ReplicaPool(load, replicas=2, devices=[0, 1])`.

### One replica per GPU

One replica uses the whole card. To serve more robots from it, batch their requests (`@seq.concurrent`) rather than
start a second replica.

## `slack`

### `SizeFailed`

`slack.measure` could not run your forward pass at one of the batch sizes you listed, for example a batch that does
not fit in GPU memory. The exception carries the size, the timings measured so far, and your forward pass's own
error. List only the sizes that run.

### A replica serves only one robot

The policy leaves no slack: its robot requests the next chunk only when the current one is fully executed, so there
is no time in which to wait for a batch. See "Rules and requirements" in [`docs/slack.md`](slack.md#rules-and-requirements).

### `503 ... this server cannot answer this robot within the 350 ms left of each answer`

The policy declares `action_chunk_valid_len` or `action_chunk_replan_at`, so its server seats only the robots it
answers in time, each by its own round trip. The message says how long an answer may take and what a batch takes
there. Serve the robot from a GPU nearer it, or act again once another robot has stopped: a robot gives its place up as
it closes its connection (the end of its `with`), or a few seconds after its last act. Meanwhile `wait_until_ready()` waits for a seat and, at its
`timeout_s`, raises `Unavailable` with this message. `GET /ping` shows the robots seated, the seats, and each batch
size's time.

## General

### Does any of this change my policy's outputs?

No. `cuda_graphs` keeps a graph only when its output equals eager mode's byte for byte. `batcher` returns to each
call the output your model produced for it. `replicas` and `slack` do not modify the model. No network component
touches the model, and `compress` is lossless: the server gets back the bytes the robot built.
`frames.resize_image` and `frames.encode` do change pixels, which is their purpose, and only where you call them: the
resize mode and filter have no default, so you name the ones your policy was trained with. Sent as JPEG at quality 95
(`frames.encode`), a picture's pixels moved a π0.5 policy's actions by 5.9% on average over 50 real observations, about a
tenth of what the policy's own sampling noise moves them.

### Do I need a GPU to try it?

No. The tests and every example except `examples/check_on_a_gpu.py` run on a machine with no GPU.

### Does it work on Windows?

It is tested on Linux and macOS. `replicas` starts its processes with `spawn`, which is available on all three, but
nothing here is tested on Windows.

### Something else

Open an issue at <https://github.com/General-Sequences/sequence-ai/issues> with a minimal script that reproduces it,
the full error text and the output of `python -c "import sys, platform; print(sys.version, platform.platform())"`.
