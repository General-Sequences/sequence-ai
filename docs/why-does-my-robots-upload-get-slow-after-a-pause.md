# Why does my robot's upload get slow after a pause?

Because the robot's kernel shrank the connection's congestion window while the connection was silent. On Linux, a TCP
connection that has sent nothing for longer than its retransmission timeout, which is at least its network latency (RTT)
plus 200 ms, has its congestion window cut back before it sends again. The next observation then leaves in two or three
flights instead of one, and each extra flight waits out the whole network latency again.

A robot that executes an action chunk and then requests the next one pauses like this on every request.

The fix is to keep the window through the pause. On the robot, `connect()` does it:

```python
import sequence_ai

# BBR where the machine allows it, and a ping while idle
policy_user = sequence_ai.connect("http://YOUR_GPU:8000", token="...")
```

Or change one setting on the robot, as root, and keep your own client:

```bash
# the kernel stops restarting the window
sudo sysctl -w net.ipv4.tcp_slow_start_after_idle=0
# or load BBR, which window.socket_options then uses
sudo modprobe tcp_bbr
```

To see whether your robot's machine does this at all:

```python
from sequence_ai.network import window

window.restarts_after_idle()     # True on Linux with the default setting; False where it cannot be read
window.check()                   # warns once, with both fixes, and changes nothing
```

## It depends on the link: measured

A robot sending a request every 0.53 s with 24 KB of frames (19 packets), 40 requests per cell. Two Linux machines,
kernels 6.8 and 7.0, an HTTP server, the RTT set with netem. Each cell is how many of the 40 requests waited out the
RTT once more.

| Setting on the robot | a short link, about 21 ms | a longer link | a much longer link |
|---|---|---|---|
| default | 40 of 40 | 0 of 40 | 0 or 1 of 40 |
| `tcp_slow_start_after_idle=0` | 0 | 0 | 0 |
| a small request about every 100 ms between requests | 0 | 0 | 0 |
| BBR as the system's default | 0 | 0 | 0 |
| default, 1% loss throughout | 39 or 40 | 39 or 40 | 38 |
| default, request size varying by up to 8% (kernel 6.8 only) | — | 19 of 40 | 10 of 40 |

On the short link every request waited out the RTT once more: its upload took a median of 21.5 ms to arrive, against 0.5 to
1.4 ms with any of the three fixes. On the two longer links the pause cost nothing until the link lost packets or the
request size varied.

**Why the pause cost time on the short link and not on the long ones.** The window is halved once for each timeout
the connection sat idle, down to 10 packets. A 0.53 s pause spans two timeouts at an RTT of about 21 ms, so a window of
29 packets became 10, and a 19-packet upload no longer fit in one flight. On the two longer links the same pause spans
one timeout: 38 packets became 19, which just fits. A larger upload, or a longer pause, moves that line.

**The same upload, with the half second counted from the response.** Measured again with the tool in
[`bench/`](../bench/), which waits 0.53 s after each response before it uploads again, between two cloud machines: every
one of 40 uploads waited out the RTT once more at 12, 21 and 41 ms and on three longer links, and none on a much longer
one. With the server pinging, the client sending a byte, BBR on the robot's socket or the kernel option at 0, none did at
any RTT. The table above had a fixed 0.53 s from the start of one upload to the start of the
next: on its longer link that silence spans one timeout, and half a second after the response plus one RTT spans two.
**On such a link, how a robot's pause is counted decides whether its upload waits once more.**
[What do the components save?](measurements.md) has the table.

**Larger uploads.** After 500 ms of silence, uploads of 100 KB, 500 KB and 1 MB each took 3.0 times the RTT. With the
server pinging every 100 ms they took 1.1, 1.1 and 1.25; sent one after another with no pause, 1.05, 1.1 and 1.3.
Three machines, RTTs of 11.7 ms and a longer one, 20 samples per cell.

## When it applies

- **For a large upload on a lossy line, use BBR:** 5.1 and 8.3 times the RTT, against 10.3 and 13.4 by default
  ([the table](measurements.md#from-a-linux-client-on-a-home-connection)).
- **macOS.** On macOS the window does not shrink after a pause, so nothing is needed there.

## Four ways to keep the window, and what each cannot do

| Way | Needs | Keeps the window through a silence longer than the timeout |
|---|---|---|
| BBR on the connection: `window.socket_options()`, `window.keep(sock)` | Linux with the `tcp_bbr` module loaded | yes |
| `net.ipv4.tcp_slow_start_after_idle=0` | root on the robot | yes |
| A ping from the robot while idle: `window.Warm`, or `connect()`'s own | nothing | no |
| A ping from the server: [`ping`](how-do-i-keep-a-websocket-policy-servers-connection-warm.md) | a WebSocket server | no |

A ping keeps the whole window, not only the part the pings use. Each ping goes within a timeout of the last send, so
Linux does not restart the window, and each is acknowledged within one, and Linux shrinks a window it is not using only
a timeout after its last acknowledgment of new data. What a ping cannot keep is a silence: nothing sent on the
connection for longer than the timeout.

`connect()`'s pings go on while an act waits for its answer, however long the policy takes, and stop 60 s after the
robot's last observation or act; the first observation after a longer pause waits out the RTT once more or several times.
`window.Warm` waits for each ping's answer, so with a server that answers none while its model runs the connection goes
silent. BBR and the kernel setting keep the window through any silence.

Measured on 2026-12-19 from robots on Ubuntu 22.04 (kernel 6.8, the program not root, no BBR), on a short link and on a
longer one: with `connect()`'s pings, a 24 KB observation 3 s after the last answer took as long as one right after it,
within 5%. With the pings off it waited out the RTT once more, and a 100 KB one up to three times more.

The ping interval must be shorter than the timeout. On a link of 11.7 ms, pings 190 ms apart still kept the window
(an upload after a pause took 1.18 times the RTT) and pings 250 ms apart did not (2.04). Anything from 25 to 190 ms
apart measured the same. The components ping every 100 ms.

## Two other things a pause can cost

- **Wi-Fi power saving.** With it enabled, a Wi-Fi adapter sleeps between the access point's beacons, and the
  response to the robot's first packets is delayed until the adapter wakes. `wifi_power.check()` detects it and
  reports how to disable it.
- **A connection the network forgot.** A home or office router can drop its record of a silent connection, and the
  next send is dropped until it times out. TCP keepalive, which `window.socket_options()` enables, detects that
  before the robot's next send does.

## See it on your own link

```bash
# where the GPU is
python3 bench/server.py --port 9000
python3 bench/client.py --host GPU_ADDRESS --sizes 24k --idle-ms 530 --samples 40 --modes idle,ping,keepwarm --warm 1m
python3 bench/client.py --host GPU_ADDRESS --sizes 24k --idle-ms 530 --samples 40 --modes idle --warm 1m --bbr
```

The `x rtt` column reports how many times over each upload waited out the RTT. `idle` near 2 with `keepwarm` near 1 is this problem,
and the components fix it. All near 1 means your link does not have it.
[How do I measure the link between my robot and my GPU?](how-do-i-measure-the-link-between-my-robot-and-my-gpu.md)
explains every column.

## Sources

The measurements are from [`bench/README.md`](../bench/README.md) and the docstrings of
[`window.py`](../sequence_ai/network/window.py) and [`ping.py`](../sequence_ai/network/ping.py), which also name the
kernel code that does it (`tcp_cwnd_restart` and `tcp_cwnd_validate` in `tcp_output.c`, RFC 5681 section 4.1 and RFC
2861). The table for a robot sending a request every 0.53 s was measured with an earlier version of the tool in
`bench/`.
