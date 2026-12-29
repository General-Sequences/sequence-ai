# Quickstart: a policy and a robot

Serve a policy in one short file, get an action from it, then write a robot loop that sends its answers to the arm. No GPU and no model are needed. The output shown is from macOS
on Apple silicon with Python 3.12; Linux behaves the same way.

## 1. Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install sequence-ai
```

The package brings httpx, which `connect()` uses for its connection, uvicorn, which runs the server, numpy and
zstandard for arrays, Pillow and (on Python 3.10 or later) PyAV for pictures, and what the `sequence` command needs (pydantic).

## 2. Write a policy

Save this as `policy.py`, in a folder of its own. It is
[`examples/quickstart_policy/policy.py`](../examples/quickstart_policy/policy.py).

```python
import numpy as np
import sequence_ai


@sequence_ai.policy(hz=15, action_chunk_valid_len=8, action_chunk_replan_at=5)
class QuickstartPolicy_user:
    @sequence_ai.sample
    def sample_user(self):
        observation_user = {"image": np.zeros((224, 224, 3), dtype=np.uint8), "state": np.zeros(7, dtype=np.float32)}
        return [("observe", observation_user), ("act",)] * 3          # an observation, then an act, three times

    @sequence_ai.infer
    def infer_user(self, observation_user):
        joints_user = observation_user["state"]                     # your model here: the next 10 steps, 7 joints each
        steps_user = np.arange(1, 11, dtype=np.float32)[:, None]    # 1 to 10 steps from now, one a row
        return joints_user + 0.01 * steps_user                       # each joint 0.01 further a step: the arm turns
```

- **`@sequence_ai.policy`** says how its answers play: 15 steps a second (`hz`), the first 8 steps of each answer
  (`action_chunk_valid_len`), and the next answer asked for at step 5 (`action_chunk_replan_at`), so that it arrives
  before the 8 are played.
- **`@sequence_ai.sample`** is an episode as your robot plays it: observations and acts, in order. The server warms the
  model up on its first observation before it says it is ready; without a sample, the first robot's act is the model's
  first.
- **`@sequence_ai.infer`** answers the latest observation with its actions, one a step: an array whose first dimension
  is time, row `i` the step to play `i` steps after the observation it answers. Without the decorator, a method named
  `infer` is used.

## 3. Serve it

If the toy policy of the quick start is still being served in another terminal, stop it there first, with Ctrl+C: both
serve on port 8000. Then, in the policy's folder:

```bash
sequence serve
```

It prints:

```text
serving quickstart-policy-user on port 8000, each robot held and seated by its time at 15 Hz: a robot on this machine connects with sequence_ai.connect("http://127.0.0.1:8000", token="b2Kq9vX0sLwT7yRzN4hPgA")
a robot on another machine connects with this machine's address on your network in place of 127.0.0.1: 192.168.1.20 is the one this machine's traffic leaves from; ifconfig on a Mac, ip addr on Linux and ipconfig on Windows list them all
INFO:     serving QuickstartPolicy_user.infer_user on http://0.0.0.0:8000 and http://[::]:8000 (GET /stream, POST /observe, POST /act, GET /ping, GET /example, GET /record); one observation per call
INFO:     holds and seats each robot by its own time: 15 Hz, 8 valid steps, the next asked for at step 5
INFO:     a robot needs the token: connect(url, token=...)
INFO:     Started server process [32800]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     optimize: nothing turned on - the policy holds no torch module
INFO:     warm-up: one observation took 10.6 ms, then 0.2 ms at the median of 10
INFO:     seats about 1 robot (an estimate: a default network latency, the warm-up's batch times); it changes as robots connect, each seated by the network latency it reports
INFO:     ready
```

It listens on every address of this machine, and ran the policy on the sample's first observation before it said
`ready`. It asks every robot for the token it made and printed, so nobody else who can reach the port runs the policy:
the robot sends it, `connect(url, token="...")`, or `connect()` reads it from `SEQ_SERVE_TOKEN`, as below. A server started again
makes another; one of your own stays the same, `SEQ_SERVE_TOKEN=... sequence serve` or `--token`, which
[Put your own model and robot in](#put-your-own-model-and-robot-in) has for a robot that depends on it.

## 4. Get an action

In a second terminal, with the same environment active, save this as `robot.py`, outside the policy's folder, with the
token the server printed:

```python
import numpy as np

import sequence_ai

# the token it printed, in place of "..."
with sequence_ai.connect("http://127.0.0.1:8000", token="...") as policy_user:   # waits until it can answer
    policy_user.observe({"image": np.zeros((224, 224, 3), dtype=np.uint8), "state": np.zeros(7, dtype=np.float32)})
    print(policy_user.act().shape)        # (10, 7): 10 steps of 7 joints
```

```bash
python robot.py
```

`connect()` returns once the policy can answer: it waits for a policy that is starting, at most 10 minutes, and says
every 30 s how long it has waited; `connect(..., wait=False)` returns at once.

The robot's frame goes as it is, every pixel, so the robot loads no video encoder for it. On a Mac, `sequence serve`
once it says `ready`, and a robot's program as it connects, have the video library, PyAV, loaded in the background by a
process of its own. The first time after installing that takes a while, as macOS checks its libraries once; nothing
waits for it.

## 5. Run the robot's loop

This loop plays your policy's answers at the cadence your robot's code chooses. Save it as
[quickstart_robot.py](../examples/quickstart_robot.py).

```python
import itertools
import sys
import time

import numpy as np

import sequence_ai
from sequence_ai.errors import Unavailable

url_user = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
joints_user = np.zeros(7, dtype=np.float32)
frames_user = itertools.count()                         # the pretend camera's frame numbers: 0, 1, 2, ...
# what your arm's joints take: move() writes no row outside low and high, nor one that moves a joint past max_step
limits_user = {"unit": "rad", "low": [-3.14] * 7, "high": [3.14] * 7, "max_step": 0.1}


def read_obs_user():
    """Read the camera and joints where your robot is each time it asks for an answer."""
    image_user = np.full((224, 224, 3), 128, dtype=np.uint8)    # the pretend camera: a gray picture with a
    image_user[:, next(frames_user) % 224] = 255                 # white line one pixel further along each frame
    return {"image": image_user, "state": joints_user.copy()}


def move_user(command_user):
    """Write a joint target to your motors: move() calls it with each row it checked. The pretend arm moves there."""
    joints_user[:] = command_user
    print("joints", " ".join(f"{joint_user:.2f}" for joint_user in joints_user))


def hold_user():
    """Keep the arm still while your loop waits to try again, and as it ends. The pretend arm stays where it is."""
    print("hold")


# Seconds the arm may hold with no answer before the loop stops.
wait_user = 300

with sequence_ai.connect(url_user, observe=read_obs_user, move=move_user, limits=limits_user) as policy_user:
    # The step of each answer at which this loop asks for the next one, as your policy declares it.
    replan_user = policy_user.action_chunk_replan_at
    if replan_user is None:
        raise SystemExit("This policy declares no action_chunk_replan_at: declare it on @sequence_ai.policy, or set "
                         "replan_user here to the step of each answer at which your loop asks for the next one.")
    policy_user.reset(joints_user)                      # where the arm is: the first row is measured from here
    try:
        played_user, again_user, answered_user = 0, False, time.monotonic()
        while played_user < 45:
            asked_user = time.monotonic()
            try:
                rows_user = policy_user.act()
            except Unavailable as error_user:
                # Put your robot into its hold state before deciding whether to try another act.
                hold_user()
                if time.monotonic() - answered_user >= wait_user:
                    raise
                print(error_user, file=sys.stderr)
                time.sleep(1)                           # an act can raise at once: ask once a second
                continue
            answered_user = time.monotonic()
            # An answer that took as long as its rows play is for moments gone by: hold, and play
            # the answer to a fresh observation instead, however long that one takes.
            if not again_user and time.monotonic() - asked_user >= len(rows_user) / policy_user.hz:
                hold_user()
                again_user = True
                continue
            again_user = False
            # This loop chooses how many rows to use before asking again and when to send them.
            count_user = min(replan_user, len(rows_user), 45 - played_user)
            tick_user = time.monotonic()
            for command_user in rows_user[:count_user]:
                policy_user.move(command_user)          # checked, then move_user(command_user)
                # The next row's time is counted from this one's, so a sleep that ends late does not slow the rows.
                tick_user = max(tick_user + 1 / policy_user.hz, time.monotonic())
                time.sleep(max(0, tick_user - time.monotonic()))
            played_user += count_user
    finally:
        # Ctrl+C, an error, or the 45 rows played: whatever ends the loop, the arm holds first.
        hold_user()
    # The 45 rows played and the arm holding: the episode ends. Ctrl+C or an error has left the loop already.
    policy_user.end_episode()
```

```bash
# the token the server printed
export SEQ_SERVE_TOKEN=...
python quickstart_robot.py
```

The pretend arm prints its seven joint targets from 0.01 through 0.45, then `hold`. On your robot, supply the camera and
joints in `read_obs_user()`, write each row to your motors in `move_user()`, set `limits_user` to what your arm's
joints take, and put your robot into its hold state in `hold_user()`.
Whatever ends the loop - its 45 rows played, Ctrl+C, an error - it holds the arm first. An arm driven by velocities or
torques needs a stop command or its own watchdog.

The pretend camera's white line moves a pixel each frame because a real camera's frames are never the same twice, byte
for byte: when `read_obs_user()` hands `act()` the same picture twice in a row, `act()` warns, once, of a camera that is
stuck.

An answer that took as long as its rows play, or longer (after a dropped link, say), is a plan for moments gone by, so
the loop holds and asks again. It plays the answer to that fresh observation even if it is slow too, so the arm still
moves when every answer is that slow.

`policy_user.move(command_user)` checks each row before `move_user()` writes it: seven numbers, each finite, within
`low` and `high`, and within `max_step` of the row written before it, the first measured from `reset()`. For your arm,
take `max_step` from your own dataset: the biggest step in it at your policy's `hz`, and some room. A row that fails is
not written: `move()` raises `sequence_ai.errors.StepRefused`, saying which joint is off and by how much, and the loop
ends, holding the arm. Look at the arm, then run it again.

`connect(observe=read_obs_user)` lets each `act()` read the robot on the calling thread. After a wait it can read once
more. If the wait reaches its limit or the picture ages out, `act()` raises `sequence_ai.errors.Unavailable` and hands
back no rows. Your loop decides when to hold and when to ask again. This one holds the arm, asks again a second later,
and stops with the error once `wait_user` seconds have passed with no answer. With a manual `observe()`, hand over a new
observation before retrying, and count seconds, not tries: with no connection, `act()` can then raise at once. See
[what sequence-ai does on its own](what-does-sequence-ai-do-on-its-own.md).

## 6. Check what is on

In the robot's terminal, which has the token:

```bash
python -m sequence_ai.check http://127.0.0.1:8000
```

It prints:

```text
sequence-ai check: http://127.0.0.1:8000

  ok  server              sequence-ai 0.81.0, pid 17651, up 8 s, policy QuickstartPolicy_user.infer_user, no speed-up on; it answers /ping with 200 and takes the robot's stream (x-seq-stream/3)
  ok  network             10 pings answered on a kept connection, the middle one within the 3 steps at 15 Hz this policy leaves for an answer, and a TCP connect
  ok  route               the robot's stream goes directly
  ok  send window         macOS keeps a connection's send window through pauses
  --  BBR                 macOS has no BBR, and needs none for the window
  --  Wi-Fi power saving  not checked: macOS gives nothing to read it from; this machine's requests go over Wi-Fi (en1), and a wired connection takes the question away
  ok  pings when idle     connect() pings on the robot's stream after each 100.0 ms of idle time, from its first observation until 60 s after its last observation or act, which keeps the connection, and the Wi-Fi radio, from going idle
  ok  pings in inference  answered while the model ran (3 pings in 3 acts)
  ok  server time         the server says it took 0.3 ms of a 1.8 ms act; the rest was outside it, on the network and in this machine
  ok  first act           4.7 ms, the next ones 1.8 ms (observation from GET /example)
  ok  answers in time     3 of 3 acts were answered within the 3 steps at 15 Hz this policy leaves for one: the arm keeps moving
```

Each `ok` is a part that is on; `--` is one this machine does without, or one this run could not tell; `no` would say
what is off and why, and `slow` that answers take longer than your policy leaves for them, and what to do.
[What is on by default, and how do I turn each part off?](what-is-on-by-default.md) has each part.

## What just ran

On the robot, `connect()` did what your code would otherwise have to do:

| What | Why | Component |
|---|---|---|
| Kept one stream open: each observation sent as it was made, each act after them | A new connection for each call costs a handshake each time | [`connect`](../sequence_ai/__init__.py) |
| Requested BBR and enabled TCP keepalive, where the machine allows | Linux restarts a connection's congestion window after a pause; BBR keeps it | [`window`](../sequence_ai/network/window.py) |
| Pinged the stream whenever it was idle for 100 ms | So the connection is never idle between requests | [`window`](../sequence_ai/network/window.py) |
| Sent the frame as it is, every pixel, compressed losslessly (zstd level 1) | The policy is handed the very bytes your code made, and they take less: the quickstart's frame, 224×224 of one color, took 102 bytes instead of 150,528; a real camera's 224×224 picture about 111-132 KB, about 0.6 of that as the differences between its pixels | [`marked_observe`](../sequence_ai/_core/marked_observe.py) |
| Sent the rest as msgpack, its bytes as they are | JSON carries bytes as base64, a third larger on the wire | [`msgpack_io`](../sequence_ai/network/msgpack_io.py) |
| Timed every act | `policy.stats()` gives p50, p95 and p99 once there are enough samples | [`latency_stats`](../sequence_ai/network/latency_stats.py) |

On the server, `sequence serve` built the class, warmed it up on its sample and ran it, all on one thread; on another it
answered each ping at once, turned the frame back into the array the policy reads, put each response in one write
([`one_write`](../sequence_ai/network/one_write.py)) and told the robot in each answer how long it took (`perf`). It
names the robot's stream (`X-Seq-Act-Formats`) and what it is (`X-Seq-Server`) on every response.

On this machine, a Mac, BBR is not available, so the connection got TCP keepalive only. On loopback none of
these components saves time: there is no network between the two programs. What each one saves on a real link is in
the README's [results](../README.md#results).

## Put your own model and robot in

1. **Your model.** Load it in the class's `__init__` and call it in `infer_user`, which takes the observation the robot
   sent and returns what the robot needs, its first dimension time. A small weights file can stay beside `policy.py`:
   open it as `Path(__file__).parent / "model.pt"`. A PyTorch model or an openpi policy goes in the
   same way: [How do I serve a robot policy from my own GPU?](how-do-i-serve-a-robot-policy-from-my-own-gpu.md)
   Write a PyTorch model as the [CUDA graph checklist](#cuda-graph-checklist) below says.
2. **Your robot.** Put it in the pretend arm's place in `read_obs_user`, `move_user` and `hold_user` in
   `quickstart_robot.py`, say what a row is (`actions`), send the keys your model reads, and put one real observation
   in the sample.
3. **Its numbers.** Set `hz`, `action_chunk_valid_len` and `action_chunk_replan_at` to your robot's, on your policy: the
   loop reads them from it.
4. **Two machines.** The server already listens on every address; on the robot, give the GPU's address:

   ```bash
   # on the GPU, in your policy folder
   sequence serve
   # on the robot
   python quickstart_robot.py http://YOUR_GPU:8000
   ```
5. **A token of your own.** The one it prints changes each time it starts. Before a robot depends on it, start the
   server with one that stays, `SEQ_SERVE_TOKEN=... sequence serve`, and set the same `SEQ_SERVE_TOKEN` on the robot, or
   connect with `sequence_ai.connect(url, token=...)`. Open the port only to your robot as well.
6. **Measure the link.**
   [How do I measure the link between my robot and my GPU?](how-do-i-measure-the-link-between-my-robot-and-my-gpu.md)
   tells you which components help on it.

### CUDA graph checklist

`sequence serve` replays a PyTorch module your policy calls again and again from CUDA graphs, with the same outputs,
when a graph can capture it. Write your model so that one can:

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

## Where to go next

- An SO-100, an SO-101 or a Universal Robots arm, and a policy trained on its recordings:
  [one line runs it](https://generalsequences.com/docs/run/arm/).
- No GPU of your own: [deploy this policy to one of ours](https://generalsequences.com/docs/deploy/), from the same
  folder.
- [How do I serve a robot policy from my own GPU?](how-do-i-serve-a-robot-policy-from-my-own-gpu.md)
- [How do I run π0 (openpi) on a remote GPU?](how-do-i-run-pi0-openpi-on-a-remote-gpu.md)
- [How do I get a GPU near my robot?](how-do-i-get-a-gpu-near-my-robot.md)
- A step failed: [FAQ](faq.md)
