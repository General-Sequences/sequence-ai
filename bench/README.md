# bench: measure your own link

What a network component of SequenceLink saves depends on the link between your robot and your GPU. These two files measure
that link, so you add the components that help on it and leave the ones that do not.

```bash
python3 bench/server.py --port 9000                       # where the GPU is
python3 bench/client.py --host GPU_ADDRESS --port 9000    # where the robot is
```

Standard library only, Linux and macOS, one TCP connection. The client prints a table and writes `result.json` with
every sample and the kernel's state of the connection around each upload.

## What it measures

| Block | What it sends | What it tells you |
|---|---|---|
| `baseline` | an empty frame and its ack | the RTT with no data on it |
| `idle` | a frame, then a pause, then the next | what a pause between uploads costs |
| `ping` | as `idle`, the server pinging through the pause | whether a ping from the server side keeps the window |
| `keepwarm` | as `idle`, the robot sending a byte through the pause | the same, done from the client side |
| `continuous` | the next frame as soon as the last is acknowledged | the upload with a warm window |
| `stream` | frames at a fixed rate, without waiting for acks | the cost per frame of a camera stream |
| `twowrite` | a frame in two writes with Nagle on | the cost of writing a header and a body separately |

`x rtt` in the table is a block's median over the baseline round-trip time (RTT): how many round trips an upload took.

## Two measurements to repeat

**A robot that sends a request every 0.53 s with 24 KB of frames.**

```bash
python3 bench/client.py --host HOST --sizes 24k --idle-ms 530 --samples 40 --modes idle,ping,keepwarm --warm 1m
python3 bench/client.py --host HOST --sizes 24k --idle-ms 530 --samples 40 --modes idle --warm 1m --bbr
```

**Uploads of 100 KB to 1 MB after half a second of silence, and camera streams.**

```bash
python3 bench/client.py --host HOST          # the defaults
```

To try other distances from one pair of machines, add delay or loss where the client sends from (Linux, root):

```bash
sudo tc qdisc add dev eth0 root netem delay 40ms          # about 40 ms more on the round trip
sudo tc qdisc change dev eth0 root netem delay 40ms loss 1%
sudo tc qdisc del dev eth0 root
sudo sysctl -w net.ipv4.tcp_slow_start_after_idle=0       # the kernel setting the pause goes through
sudo sysctl -w net.ipv4.tcp_no_metrics_save=1 && sudo ip tcp_metrics flush all    # between runs
```

## Measured results

These are the runs behind the numbers in the top-level README. Each states its conditions, because each result changed
with them.

**After a pause, an upload took three round trips; with a ping it took about one.** Three machines of one cloud
provider, a near link of 11.7 ms and a far one, this tool, 20 samples per cell:

| Upload | After 500 ms of silence | Server pinging every 100 ms | One after another |
|---|---|---|---|
| 100 KB | 3.0 round trips | 1.1 | 1.05 |
| 500 KB | 3.0 | 1.1 | 1.1 |
| 1 MB | 3.0 | 1.25 | 1.3 |

The ping must be sent more often than the sender's retransmission timeout, which is about its RTT plus 200 ms.
On the near link, pings 190 ms apart still kept the window (1.18 round trips) and pings 250 ms apart did not (2.04).
Anything from 25 to 190 ms apart measured the same.

**A robot sending a request every 0.53 s took one extra round trip on every request, on a short link.** Two Linux
machines (kernels 6.8 and 7.0), an HTTP server, 24 KB per request, 40 requests per cell, the RTT set with netem. This
was measured with an earlier tool; the first command above repeats it.

| Setting | a short link, about 21 ms | a longer link | a much longer link |
|---|---|---|---|
| default | 40 of 40 requests took one extra round trip | 0 of 40 | 0 or 1 of 40 |
| `tcp_slow_start_after_idle=0` | 0 | 0 | 0 |
| a small request about every 100 ms between requests | 0 | 0 | 0 |
| BBR as the system's default | 0 | 0 | 0 |
| default, 1% loss throughout | 39 or 40 | 39 or 40 | 38 |
| default, request size varying by up to 8% | not run | 19 of 40 | 10 of 40 |

So on a clean link the cost appears where the RTT is short, and returns on longer links once the link loses
packets or the request size varies.

**Measure yours.** The two commands at the top run these measurements on the link between your robot and your
GPU.

### A 24 kB upload on an emulated 20 ms link

Two network namespaces on one Ubuntu 24.04 WSL2 host, kernel 6.6.87.2, ran the TCP client and server. Join the
namespaces with a virtual Ethernet pair, put both ends on the same subnet, and apply the following to the outgoing
interface in each namespace with `INTERFACE` set to its name.

```bash
tc qdisc add dev INTERFACE root netem delay 10ms
```

The client used CUBIC. Set `net.ipv4.tcp_congestion_control=cubic` and `net.ipv4.tcp_slow_start_after_idle=1`
inside the client namespace. Start the server in its namespace with `python3 bench/server.py`. In the client namespace
run the command below with the server address as `SERVER`. For the second connection, set
`net.ipv4.tcp_slow_start_after_idle=0` inside the client namespace and use `--modes idle,continuous`.

```bash
python3 bench/client.py --host SERVER --sizes 24000 --idle-ms 530 --samples 40 \
    --modes idle,ping,keepwarm,continuous --ping-ms 100 --warm 1m
```

Each row is 40 uploads after three block warm-up frames. The 530 ms pause starts at the previous acknowledgement.
The p50 and p95 are the median and 95th-percentile times from send to acknowledgement. The p50 / RTT column divides
the upload median by the empty-frame median for that connection.

| Slow start after idle | Mode       | p50 (ms) | p95 (ms) | p50 / RTT |
|-----------------------|------------|----------|----------|-----------|
| enabled               | idle       |    40.46 |    40.85 |      1.98 |
| enabled               | ping       |    20.33 |    20.63 |      0.99 |
| enabled               | keepwarm   |    20.30 |    20.71 |      0.99 |
| enabled               | continuous |    20.27 |    20.37 |      0.99 |
| disabled              | idle       |    20.32 |    20.75 |      1.00 |
| disabled              | continuous |    20.34 |    20.77 |      1.00 |

The empty-frame median was 20.44 ms with slow start after idle enabled and 20.33 ms with it disabled.
On this emulated link, the idle upload took almost two round trips with slow start after idle enabled.
Either side sending during the pause brought the median back to one round trip. With the setting disabled,
the idle and continuous medians were within 0.02 ms of each other.

A second run reversed the setting order and the mode order within each connection. At an empty-frame RTT of
20.42 ms with slow start enabled, the idle median was 40.54 ms, the server-ping median was 20.30 ms, and the
client-keepwarm median was 20.36 ms. With slow start disabled, the empty-frame RTT was 20.40 ms and the idle
median was 20.39 ms. Linux TCP_INFO showed the median send window dropping from 27 to 10 segments on the idle
upload with slow start enabled in both runs.

## A WebSocket link and a Zenoh link

`client.py` speaks its own small protocol over TCP. Two more files measure the same pause on the transports a robot
may already use:

```bash
python3 bench/ws_bench.py server 9101                     # server side; --ping: the server pings every 100 ms
python3 bench/ws_bench.py client HOST 9101 plain          # client side: plain, or bbr (BBR on its socket)

python3 bench/zenoh_bench.py server 7447
python3 bench/zenoh_bench.py client HOST 7447
```

Each client uploads 100 KB half a second after each response, 40 times, and prints one `RESULT` line with every
sample. `ws_bench.py` needs `websockets`, `zenoh_bench.py` needs `eclipse-zenoh`. They configure the `websockets`
library and Zenoh as openpi and LeRobot 0.7 do; they are not openpi's or LeRobot's own server and client.

## The run made with these tools

On 2026-11-15 the three tools were run between two cloud machines 12 ms apart, with delay added for longer links. A
24 KB upload after a 0.53 s pause took two round trips on 40 of 40 uploads at every RTT but the longest, and one with
the server's ping, the robot's ping, BBR on the robot's socket or the kernel option at 0. On the longest it took one
either way. Over a WebSocket and over Zenoh, a 100 KB upload took two to three round trips as they are and one with the
components. With 1% loss, BBR kept the window.
[`docs/measurements.md`](../docs/measurements.md) has every table, the commands and the scope of these measurements.
