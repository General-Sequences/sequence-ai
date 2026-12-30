# What is on by default, and how do I turn each part off?

Everything on this page is on as soon as the GPU runs `sequence serve` and the robot runs `sequence_ai.connect(url)`:
nothing needs to be added. The last column of each table is how to change a part.

```bash
# on the GPU, in your policy folder
sequence serve
```

```python
import sequence_ai

policy_user = sequence_ai.connect("http://YOUR_GPU:8000", token="...")  # on the robot
```

## On the GPU: `sequence serve`

| Part | What it does by default | To change it |
|---|---|---|
| The policy's thread | The policy runs on the thread that built it, one call at a time. Acts that arrive meanwhile wait their turn, in order; pings and uploads, on another thread, are not held behind it | always on |
| Batching | Off: one observation per call | `@sequence_ai.concurrent(sizes=[1, 2, 4, 8])` on `@sequence_ai.infer`: it takes the observations waiting, stacked, and returns a row for each |
| Seats | With `action_chunk_valid_len` or `action_chunk_replan_at` on `@sequence_ai.policy`, and a `@sequence_ai.sample` to time it on: a robot is let in at its first act only where every robot let in is still answered in time; another robot's act is refused `503`, saying why | leave both out: off |
| Addresses | Every address of the machine: `0.0.0.0`, and `::` where it has IPv6 | `sequence serve --host 127.0.0.1`: this machine only |
| The robot's stream | Each robot's observations and acts on one WebSocket (`GET /stream`), each message answered as a request; `X-Seq-Act-Formats` names it on every response | always on |
| Observations | Kept by episode, in order; a robot's `Video`, `Depth` and `Tactile` items turned back into the arrays they were. One that did not come is asked for again, and the act waits for it | always on |
| Ping | `GET /ping` is answered at once: `503` with `Retry-After` until the warm-up is done, then `200` with what the server is, as JSON (`server`, `version`, `up_s`, `pid`, `policy`, `optimized`). Like every request, it carries the server's token, else `401` | always on |
| Identity | `X-Seq-Server: sequence-ai/<version>` on every response, so a robot can tell `sequence serve` from another program at its address | always on |
| Warm-up | With `@sequence_ai.sample`, the policy runs on its first observation twice at each batch size, before `/ping` says ready. Where it seats robots, eleven times, and no size past the first that no robot could wait for; `GET /example` hands it out | leave out `@sequence_ai.sample` |
| Kept for the next start | What a JAX policy compiled (`~/.cache/sequence-ai/jax`, at most 4 GiB), what any policy put in `$SEQ_COMPILED_DIR` (`~/.cache/sequence-ai/compiled`) and which speed-ups a PyTorch policy's checks turned on (`~/.cache/sequence-ai/optimize`, at most 8 MiB): a second start compiles and checks none of it again ([what it keeps](how-do-i-run-a-template-on-my-own-gpu.md#what-it-keeps-for-the-next-start)) | JAX's: `JAX_COMPILATION_CACHE_DIR`, a folder of your own, or empty for none. The checks': delete the folder |
| Inputs | The observation as the robot made it, numpy arrays as arrays, each the policy's own to write into | always on |
| Outputs | torch tensors and JAX arrays are sent as numpy arrays (bfloat16 as float32), copied on the policy's thread | always on |
| One write | Each response leaves the server in one write | always on |
| Server time | Each act's answer says how long the server took (`perf`: `handler_ms` from the act's last byte to its answer, `inference_ms` the policy call's), so the robot does not count it as the link's | always on |
| Recording | The last minute of the robots' steps kept in memory, for a recorder to read as they come (`GET /record`, `python -m sequence_ai.network.record`) | always on |
| Token | `sequence serve` asks for `$SEQ_SERVE_TOKEN`, else for one it makes each time it starts and prints; `connect()` sends the one it is given, else `$SEQ_SERVE_TOKEN` (`serve()` in Python does the same, but asks for none where it listens on this machine alone, `host="127.0.0.1"`) | `sequence serve --token …` for one of your own, `--token ""` for none: every request and every robot's stream must carry `Authorization: Bearer …` |
| TLS | Off: plain HTTP | `sequence serve --tls` (`serve(tls=True)`): HTTPS on a certificate made once for you and kept in `~/.config/sequence-ai/tls`; it prints the certificate's SHA-256 fingerprint, which the robot passes to `connect()` |
| Idle connections | Kept open 5 minutes | always on |
| Size | A request's body, or a message of a robot's stream, up to 128 MiB, as on the platform; what a post's compressed pictures turn back into, as much; what its robots' streams hold at once, eight times as much, or 1 GiB if that is more: an observation or act past it is answered `429` and the robot sends it again | `limit=` |

## On the robot: `connect()`

| Part | What it does by default | To change it |
|---|---|---|
| The stream | Every observation and act on one WebSocket to the server, kept open: each observation sent as it is made, each act naming how many came before it | always on |
| Video | A `sequence_ai.Video` item goes as low-latency video (H.264), a keyframe every second and after anything lost, at crf 23 for every size ([how](#why-each-part-is-on)) | `pictures="auto"` uses the same crf 23 for a marked Video |
| Pictures | A picture you did not mark (a numpy array H×W×3 of uint8, each side 32 pixels or more, under any key) goes as it is: the policy is handed the very bytes `observe()` was, compressed losslessly on the way (zstd level 1), as the differences between its pixels where the server reads those and that saves time. Nothing compresses it harder: where the connection cannot carry it, you are told once ([how](#why-each-part-is-on)) | `pictures="auto"`: as they are where the connection carries them, else a video keyframe of its own at QP 17, 23 or 28, never coarser. `pictures="keyframes"`: a video keyframe of its own, lossy, at the QP its size sets, whatever the connection |
| A slow connection | A policy that reads each act's newest observation is sent the newest: one observation on its way at a time and the newest waiting, those between left out. A policy with `@sequence_ai.observe` is sent every one, none left out: where what waits would take over 5 s to go up, or over 1 s once your camera went on after a first refusal, `observe()` raises `Unavailable` saying so, and your acts are answered from pictures about that old. Either way you are told once what your cameras need, what the connection carried and what would keep up | always on |
| Once your network is back | A policy that reads each act's newest observation is sent the newest, and your robot acts at once. One with `@sequence_ai.observe` goes on in the same episode and is sent each observation your robot made meanwhile, in order. Your robot stands still until they are up: 10 to 15 s after a network that was out for 15 s where your pictures fill half of the connection, half as long where they fill a quarter | `catch_up=False`: your robot acts at once there too. Where the network was out for more than 5 s, what your robot made meanwhile is left out, which a warning says, and its policy begins a new episode from the newest observation: what it remembered is gone |
| How old the picture an act goes on may be | With `observe=`, 5 s, the policy's own time counted in. Without it the waits for your policy and the time on your connection are bounded, at 5 s: an act may be answered from an older picture where the policy, or your own loop before it asks, takes longer | `max_observation_age_s=2.0`: no act is answered from an observation older than that, whatever took the time. Write it for a robot that can hurt someone or break something by moving on an old picture ([what it does](what-does-sequence-ai-do-on-its-own.md)) |
| Depth and touch | A `sequence_ai.Depth` item goes losslessly; a `sequence_ai.Tactile` image as high-quality video | always on |
| Compression | Large arrays are compressed where that saves upload time | always on |
| Lost and refused | An observation the server lost, or had no room for, is sent again, and the act waits for it; after one it refused for good, each act of the episode raises `InvalidRequest` until `end_episode()` | always on |
| Pings when idle | A ping on the stream after each 100 ms of idle time, from the first observation until 60 s after the last observation or act | always on |
| BBR and TCP keepalive | Requested on the stream's socket, where the machine allows them | always on |
| Machine checks | On Linux, one warning when Wi-Fi power saving is on | always on |
| A look at your cameras | The first time a policy is handed two cameras or more, what each sees is kept as one picture on the robot's own disk, and one line says where, for you to check which is which | always on, once for each policy |
| Token | `$SEQ_SERVE_TOKEN` where it is set, else none | `token="…"`: sent as `Authorization: Bearer …` |
| Encryption | None over `http://`, and one warning where the address is a public one | an `https://` address with `fingerprint="…"`, the one the server printed: that certificate alone is accepted, and everything on the connection is encrypted |
| Checks before your motors | Off: `act()` hands back what the policy answered, and your code writes it. With one of General Sequences' arms and no `limits=`, you are told once, with the line to add | `move=` (the function that writes your motors) and `limits=`: each `policy.move(step)` checks the step, then writes it or raises `StepRefused` ([what it does](what-does-sequence-ai-do-on-its-own.md)) |
| Recording your robot | Off | `record="./towels-runs"`, with `observe=` and `move=`: what the robot saw at each `policy.move(step)` and the step its motors took, as a LeRobot dataset on its own disk ([how](how-do-i-train-a-policy-on-my-own-data.md#record-your-robot)) |
| Two uplinks | Off: one stream, by the default route | `lines=["eth0", "wwan0"]`: a stream by each interface, every observation and act on every line, the first answer used ([how](how-do-i-send-each-act-over-two-uplinks.md)) |

`sequence_ai.connect(url, ...)` opens the stream with every default, and takes `token=`, `fingerprint=`, `lines=`,
`pictures=`, `timeout_s=`, `observe=`, `max_observation_age_s=`, `catch_up=`, `move=`, `limits=`, `record=` and `arm=`,
your robot's arm by its name on General Sequences, which is read with your key. It returns once the policy can answer,
10 minutes at most: `startup_timeout_s=` waits longer, and `wait=False` not at all.

## Check what is on

```bash
python -m sequence_ai.check http://YOUR_GPU:8000 --token "..."
```

Against the [Quickstart](quickstart.md)'s server on a Mac, it printed:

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

A `no` line says what is off and why, and a `slow` one that answers take longer than your policy leaves for them, and
what to do. The check sends the server's token, `--token` or `$SEQ_SERVE_TOKEN`, and takes `--observation FILE` for a server
that hands out no example. It exits 0 when no line says `no`.

On the platform, run `sequence check my_policy_user`. With an account key it uses a saved sample when available.
`--observation FILE` sends your own input instead, including with a key that only runs policies.

## Why each part is on

- **Pictures as they are.** A picture you did not mark reaches the policy as it was handed to `observe()`, byte for
  byte, so a policy reads what it was trained on. That costs upload: measured on a SO-101's real cameras, a 224×224
  picture comes to 111-132 KB losslessly (150,528 bytes as an array) and a 640×480 one to 492-662 KB (921,600) - to
  about 0.6 of either as the differences between its pixels, which a server from before them is not sent -, where
  sequence-ai 0.72 sent each as a lossy keyframe of about 4 KB and 15 KB; two DROID cameras at 224×224 come to 162-166
  KB an observation (301,056 as arrays). How much of a connection that takes is how often your loop observes: those
  two DROID cameras need about 20 Mbit/s observed 15 times a second, and about 4 Mbit/s observed 3 times a second (estimates). Lossy pictures are your choice: `pictures="keyframes"` sends each as a video
  keyframe of its own, decoded with nothing before it, at a quality its size sets - QP 17 for one of 100,000 pixels or
  fewer, such as a policy's 224×224, 8-12 KB on LIBERO's, DROID's and a SO-101's cameras; QP 28 from 640×480 on, 6-19 KB
  there - so the same picture always reaches the policy as the same pixels. A lossy picture can change the policy's
  answer, on some frames by a lot: before the arm moves by one, hand pictures you recorded to a connection of each kind
  and compare the answers. `pictures="auto"` sends them as they are while the connection carries that, else as keyframes
  at QP 17, 23 or 28 as it asks for - never coarser than QP 28, as coarse as 0.72 sent a picture - and back to as they
  are only as an episode begins. Marked `Video` items stay at CRF 23. `policy.stats()["gauges"]["picture_qp"]` says the
  QP, none while they go as they are, and `["video_crf"]` a
  `Video`'s. Only H×W×3 uint8 arrays are pictures: a depth map or a mask goes as it is. `Depth` stays lossless, and a
  `Video` is lossy as you marked it.
- **A slow connection.** Where the robot's cameras make more than its connection carries, nothing is compressed harder
  unless you chose `pictures="auto"`: you are told once, after the connection has not kept up for a few seconds, what
  each picture comes to, how many a second, what the connection carried, how long each observation takes to go up -
  which each act waits for its newest and its policy reads them that much older - and which of auto's levels would keep
  up, as an estimate. Where one observation alone takes over 5 s, an act refused for it says the same, from the first
  act on. A policy with no `@sequence_ai.observe` reads each act's newest observation, so while the connection is behind
  one observation is on its way at a time and the newest waits, those before it left out: an act never waits behind
  pictures it will not read. One with `@sequence_ai.observe`
  is sent every observation, none left out behind its back: where what waits to go would take over 5 s at what the
  connection carried, or nothing on its way was answered for 5 s, `observe()` raises `Unavailable`, saying so, rather
  than queue what no act could be answered from.
- **Pings.** Linux restarts an idle connection's window, and the next upload then waits out the network latency more than once:
  [Why does my robot's upload get slow after a pause?](why-does-my-robots-upload-get-slow-after-a-pause.md)
  A ping on the stream is a WebSocket control frame: the server's WebSocket answers it on its own, and an act never
  waits for its answer.
- **The policy's thread.** A forward pass takes tens of milliseconds, and on the server's event loop it would hold every
  ping and every upload for as long. With a 200 ms stand-in model and two robots, a ping waited for the forward pass
  under way with the model on the event loop, and its p50 was 1.0 ms with the model on another thread. It does not make a
  robot's act faster: with one policy, acts wait their turn either way (p50s 1.3% apart in the same test). What serves
  several robots sooner is batching. CUDA, JAX and PyTorch keep state per thread, so the policy always runs on the same
  one: what its constructor sets there, such as `torch.set_default_device()`, holds as it answers.
- **Server time.** Without it, a slow model looks like a slow link to the robot.
- **One write.** Behind a tunnel, a response written in two pieces waited out the network latency once more:
  [`one_write.py`](../sequence_ai/network/one_write.py).
- **Batching is off** because it changes what the policy is called with: a list instead of one observation. Turned on,
  it lets one forward pass serve several robots: one policy answered 1.71 times as many samples a second at batch 16 as
  at batch 1 on one GPU ([`batcher.py`](../sequence_ai/engine/batcher.py)), and [How many robots can one GPU
  serve?](how-many-robots-can-one-gpu-serve.md) has what that gains in robots.

## See also

- [How do I serve a robot policy from my own GPU?](how-do-i-serve-a-robot-policy-from-my-own-gpu.md)
- [Quickstart](quickstart.md)
