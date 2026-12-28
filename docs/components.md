# What does each network component do?

Each component is one file that you can use independently. This page gives, for each: the lines to add, why it
exists, what was measured and on which link, and the output of its example. The examples were run on a Mac with
Python 3.12, so the components that read the Linux kernel return `None` or `False` there.

| Client side | Server side | Both sides | Combined |
|---|---|---|---|
| [`window`](#window-the-congestion-window-kept-through-the-pauses) | [`ping`](#ping-a-server-side-ping) | [`msgpack_io`](#msgpack_io) | [`connect`](#connect-the-robots-own-connection) |
| [`frames`](#frames-a-frame-resized-before-upload-and-decoded-on-the-server) | [`one_write`](#one_write-a-response-in-one-write) | [`latency_stats`](#latency_stats) | [`bench/`](how-do-i-measure-the-link-between-my-robot-and-my-gpu.md) |
| [`wifi_power`](#wifi_power-wi-fi-power-saving-detected) | [`tcp_link`](#tcp_link-each-clients-link-read-from-the-kernel) | | |

What a component saves depends on your link, and every number below is given with the link it was measured on. The
inference components (`sequence_ai.engine`) are described in the [README](../README.md#inference-layer).

## Client side

### `window`: the congestion window, kept through the pauses

```python
import httpx
from sequence_ai.network import window

transport_user = httpx.HTTPTransport(socket_options=window.socket_options())    # BBR and TCP keepalive, where it can
window.keep(sock_user)                                                          # or BBR on your own socket

client_user = httpx.Client(base_url="http://YOUR_GPU:8000", transport=transport_user)
warm_user = window.Warm(ping=lambda: client_user.get("/ping"))    # a ping while the connection is idle
warm_user.used()                                                   # each time you send on it

window.check()                                           # warns once: what this machine does after a pause
```

**Why.** On Linux a connection that sends nothing for longer than its retransmission timeout has its congestion window
restarted, so the next upload waits out the network latency (RTT) once more. A robot that sends a request every half
second pays that on every request.

**Measured.**

- **BBR.** A robot sending a request every 0.53 s with 24 KB of frames, on an RTT of about 21 ms: 40 of 40 requests
  waited it out once more without BBR (21.5 ms), and none with it (0.5 to 3.0 ms).
- **Where the pause cost nothing.** On two much longer links the same robot waited no longer after a pause
  with the default settings (0 or 1 of 40 requests), until the link lost packets (38 to 40 of 40 at 1% loss) or the size
  of the request varied.
- **A ping while idle.** On a long link, 162 KB uploads 3 s apart took longer than the network latency to arrive
  without the pings, and under 1 ms with them.

A ping keeps the whole window, however little of it the pings use, as long as each is acknowledged within the
retransmission timeout: Linux shrinks an unused window only a timeout after its last acknowledgment of new data. What a
ping cannot keep is a connection that goes silent while the ping waits for its answer, as `Warm`'s does while a server
answers nothing; BBR, or `tcp_slow_start_after_idle=0`, keeps the window through that too.

`window.check()` issues a warning once per process, with both ways to keep the window, and changes nothing on the
machine.
[Why does my robot's upload get slow after a pause?](why-does-my-robots-upload-get-slow-after-a-pause.md) has the
full table.

`python examples/components/window.py` printed:

```text
socket options this machine accepts: [(65535, 8, 1), (6, 16, 20), (6, 257, 5), (6, 258, 3)]
restarts a window after a pause: False
BBR on your own socket: False; its congestion control: None
pings in 0.3 s of idle time: 5
```

### `frames`: a frame resized before upload, and decoded on the server

```python
from sequence_ai.network import frames

frame_user = frames.resize_image(camera_user.read(), 224, 224, mode="pad", filter="bilinear")
data_user = frames.encode(frame_user)            # a base64 JPEG
image_user = frames.decode(data_user)            # on the server: the HxWx3 uint8 array its policy reads
```

`"pad"` is openpi's `resize_with_pad`, byte for byte. The mode and the filter have no default and must be passed: a
policy sees what it was trained on. `frames.encode(frame)` gives a base64 JPEG for an input that carries its frames as
text, and `frames.image_size(data)` reads a frame's width and height from its header without Pillow. On the server,
`frames.decode(data)` turns that JPEG, or a PNG, back into the array, and returns an array it is given unchanged. It
opens no other format, since a picture comes over the network. It runs `frames.screen(raw)` first, which a server's
own decoder can run too: it decodes nothing, hands back the bytes a decoder may be given - without Exif, text and
other metadata - and raises `frames.PictureRefused` for a picture of more than 64 MiB or 89,478,485 pixels, a JPEG of
more than 100 scans, an animated PNG, one cut short, a lossless, arithmetic-coded or hierarchical JPEG, or not a JPEG
or PNG, its `reason` saying which. Raised in a policy, by itself or as the cause of a `ValueError` in your own words, it
reaches the robot as `InvalidRequest`, since the picture is the robot's to put right.

`python examples/components/frames.py` printed:

```text
pad: (224, 224, 3) with black rows at the top: True
stretch: (224, 224, 3)
encoded: 17,056 characters for 921,600 bytes; size from its header: (224, 224)
decoded: (224, 224, 3) uint8, 2.0 levels from the frame on average
```

### `wifi_power`: Wi-Fi power saving, detected

```python
from sequence_ai.network import wifi_power

wifi_power.check()    # the interface whose power saving is on, after warning how to disable it; else None
```

With power saving enabled, a Wi-Fi adapter sleeps between the access point's beacons, and a policy's response is
delayed until the adapter wakes. `check()` reads the machine's settings and changes nothing. Linux only.

`python examples/components/wifi_power.py` printed, on a Mac:

```text
Wi-Fi power saving is on: no (or this is not Linux, or not Wi-Fi)
```

### `connect`: the robot's own connection

```python
import sequence_ai

with sequence_ai.connect("http://your-gpu:8000", token="...") as policy_user:       # sequence serve at that address
    policy_user.observe({"image": sequence_ai.Video(frame_user), "state": state_user})
    actions_user = policy_user.act()["actions"]
    print(policy_user.stats()["latency_us"]["act_us"])                 # the acts' p50, p95 and p99
```

The same policy a deployed one's name gives, on the robot's stream: one WebSocket to the server, each observation sent
as it is made, and each act after them naming how many observations came before it. The server answers once those are
in, from the newest. What it does by default:

| | What it does | To change it |
|---|---|---|
| the stream | one WebSocket, kept open, with `window`'s socket options; a ping after each 100 ms of idle time, for 60 s after the last request | - |
| video | a `sequence_ai.Video` item goes as low-latency video (H.264), a keyframe every second and after anything lost, at crf 23 whatever the connection | - |
| pictures | a picture you did not mark (H×W×3 uint8, each side 32 pixels or more) goes as it is: the server is handed the very pixels, compressed losslessly on the way | `pictures="keyframes"`: each as a lossy video keyframe of its own, at a quality its size sets; `pictures="auto"`: as it is where the connection carries it, else a keyframe |
| large arrays | compressed where that saves upload time | - |
| lost and refused | an observation the server lost, or had no room for, is sent again, and the act waits for it; after one it refused for good, each act of the episode raises `InvalidRequest` until `end_episode()` | - |
| lines | one line, by the default route | `lines=["eth0", "wwan0"]` |
| token | `$SEQ_SERVE_TOKEN` where it is set, else none | `token="..."` |

Your server is `sequence serve`: it takes the robot's stream, and says so on every answer
(`X-Seq-Act-Formats`). `python -m sequence_ai.check http://your-gpu:8000 --token "..."` reaches it as the robot does and
says what is on.

**One connection, kept open.** This is one line in any client: create one `httpx.Client` and reuse it. Measured: a
new connection for each call took about two and a half times as long, at the median, as one reused connection: the
difference was the handshake, on every call. `connect()` keeps one.

## Server side

### `ping`: a server-side ping

Its WebSocket server runs on the `websockets` library, which sequence-ai does not install: `pip install websockets`.

```python
import asyncio

import uvicorn
import websockets
from sequence_ai.network import ping


async def main_user():
    # websockets' own server, with a ping every 100 ms
    async with ping.serve(handler_user, host_user, port_user) as server_user:
        await server_user.serve_forever()

    # the same, as its options
    async with websockets.serve(handler_user, host_user, port_user, **ping.websockets_options()):
        ...


asyncio.run(main_user())

uvicorn.run(app_user, **ping.uvicorn_options())                                         # the same, under uvicorn
```

A WebSocket library answers a ping with a pong by itself. A server that pings therefore makes the robot send a few
bytes each interval, and the robot's kernel never counts the connection idle. Nothing changes on the robot.

**Measured.** On an RTT of 11.7 ms and on a longer one, an upload after 500 ms
of silence took 3.0 times the RTT; with the server pinging every 100 ms it took 1.1 (100 KB and 500 KB) and 1.25 (1 MB).

A server that answers one HTTP request with one response cannot send anything unsolicited. There the ping comes from the
robot: `window.Warm`, or the same pings `connect()` sends on its own stream. [How do I keep a WebSocket policy server's connection
warm?](how-do-i-keep-a-websocket-policy-servers-connection-warm.md) has the rest.

`python examples/components/ping.py` printed:

```text
response: observation
the server measured the connection's RTT from its pings: 0.17 ms
```

### `one_write`: a response in one write

```python
import uvicorn
from sequence_ai.network.one_write import WholeResponse, one_write_http

uvicorn.run(WholeResponse(app_user), http=one_write_http())
```

`app_user` is any ASGI app: FastAPI's and Starlette's too.

uvicorn writes a response in pieces. A tunnel or proxy in front of the server can delay every piece after the first
until the client has acknowledged the first, so each request waits out the network latency once more than it has to.

**Measured.** Behind such a tunnel, counted in the time a TCP connect took there: headers then body, a GET took about
twice that at the median; the same response in one write, about that.

`python examples/components/one_write.py` printed `response: b'ok'`.

### `tcp_link`: each client's link, read from the kernel

```python
from sequence_ai.network import tcp_link

tcp_link.read(sock_user)             # any connected socket
tcp_link.of(scope_user["client"])    # in an ASGI app served with one_write_http(): this request's own connection
```

Each returns `rtt_ms`, `rttvar_ms`, `retrans`, `total_retrans`, `cwnd` and, where the kernel provides it,
`delivery_kbps`; or `None` where the kernel provides none, as on macOS. A robot's own OS may not expose these to
the program that runs on it, and the server reads every robot the same way.

`python examples/components/tcp_link.py` printed, on a Mac:

```text
this connection, as the server's kernel reports it: None
```

## Both sides

### `msgpack_io`

```python
from sequence_ai.network import msgpack_io

body_user = msgpack_io.pack({"image": frame_user, "state": joints_user})
observation_user = msgpack_io.unpack(body_user)
```

Bytes are sent as bytes and numpy arrays as their raw data, whereas JSON carries bytes as base64, a third larger on the
wire. It is plain Python, so neither side installs a msgpack package. It writes arrays as msgpack-numpy does and reads
openpi's layout as well. An object array is rejected: decoding one would run code chosen by the sender.

`python examples/components/msgpack_io.py` printed:

```text
150,670 bytes for an image of 150,528; content type application/x-seq-msgpack
arrays returned as arrays: (224, 224, 3) float32
```

### `latency_stats`

```python
from sequence_ai.network.latency_stats import LatencyStats, now_us

stats_user = LatencyStats(latencies=["request_us"])
sent_user = now_us(); ...; stats_user.since("request_us", sent_user)
stats_user.snapshot()["latency_us"]["request_us"]    # n, mean, max, p50, p95, p99
```

A percentile is `None` until its window contains enough samples for it: the p99 of 20 samples is only the largest of the
20. So p50 needs 2 samples, p95 needs 20 and p99 needs 100.

`python examples/components/latency_stats.py` printed:

```text
200 requests: p50 25 ms, p95 28 ms, p99 29 ms
```
