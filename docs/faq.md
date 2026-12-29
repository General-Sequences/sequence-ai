# FAQ: errors you may see, and what to do next

Each entry starts with what to do. The error text under it is the code's own, as of sequence-ai 0.81.0 (macOS on Apple
silicon, Python 3.12), or of the release that added the entry, for one added since.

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
| `sequence_ai.Video`, `Depth` and `Tactile`, and pictures sent as video keyframes, `connect(pictures="keyframes")` or `"auto"` | `sequence-ai`, on Python 3.10 or later; on 3.9, pictures go as they are, as they do by default |
| `bench/`, the measuring tool | a checkout of the repository; `client.py` and `server.py` are standard library only, `ws_bench.py` needs `websockets` and `zenoh_bench.py` `eclipse-zenoh` |

Python 3.9 or later on the robot; 3.10 or later for `sequence serve` and for video.

On Linux with 3.10 or later, it needs glibc 2.17 or musl 1.2, or newer. Where glibc is older than 2.28, as on Ubuntu
18.04 and JetPack 4, install it with pip, not uv: pip builds `sequence-cloud` out of its compiled files, no compiler is
needed, and video goes through PyAV 14.2.0, the last with a wheel there. On Python 3.14 there is none, and pictures go as
they are. Where glibc is older than 2.27, as on Ubuntu 16.04 and CentOS 7, name numpy too, `pip install sequence-ai
"numpy<2.3"`, on Python 3.10 to 3.13: numpy's later releases have no wheel there.

### `sequence-ai ... does not install on this computer`

The line after it says what the computer lacks. `It needs a Python with the GIL: python3.14, not python3.14t.` is the
free-threaded Python; `It needs glibc 2.17 or later.` a Linux older than CentOS 7.

`uv does not install sequence-ai ... on this computer` comes where glibc is older than 2.28: uv asks for the newest PyAV,
which has no wheel there. pip installs the one that has: `uv pip install pip`, then `python -m pip install sequence-ai`.

## Connecting

### `[sequences] nothing answers at http://...:8000 yet: waiting for sequence serve there (Ctrl-C to stop)`

Start the server at that address: `connect()` waits for it, 10 minutes at most, and goes on by itself once it answers.
Where the server runs already, check, in this order:

1. The server is running, and its log shows the port you gave `connect()`.
2. The server listens on an address the robot can reach. `127.0.0.1` is reachable from the same machine only.
   `sequence serve` listens on every address unless it is given `--host`.
3. The URL starts with `http://`, has the port, and its host name resolves:
   `connect("http://YOUR_GPU:8000", token="...")`. For a misspelled name, the line says
   `this machine finds no address for ...` instead.
4. The GPU's firewall lets the robot's address in on that port: a closed one drops the robot's packets, and nothing
   answers.

After those 10 minutes, or the `startup_timeout_s=` you gave it, `connect()` gives up:

```text
sequence_ai.errors.Unavailable: 127.0.0.1-8000 had no answer from http://127.0.0.1:8000 (nothing answers at http://127.0.0.1:8000: check that sequence serve runs on this machine, at the address and port it printed as it started) after 600s (connect's wait, 600 s at most - startup_timeout_s= waits longer for a policy that starts slower)
```

`connect(..., wait=False)` does not wait. The first act then gives up within seconds, once its tries to open the
robot's stream run out, as an act does whose server stopped:

```text
sequence_ai.errors.Unavailable: no server answered at http://127.0.0.1:8000 for 3 s (the server at http://127.0.0.1:8000 could not be reached after 5 reconnect attempts: the stream to the worker did not open: the worker could not be reached (1 try in 0.0 s, the last in its TCP connect)): hold the arm still, and once it runs again call observe() and act() on this same policy again - it connects again by itself (hint: nothing answers at http://127.0.0.1:8000: check that sequence serve runs on this machine, at the address and port it printed as it started; in the robot's loop, catch sequence_ai.errors.Unavailable, hold the arm and go on to the next step, as the docs' loop does)
```

### `[sequences] loading the video encoder (PyAV): the first run after installing it waits while macOS checks its libraries, once - later runs start at once`

Nothing to do: wait, once. The first program to load PyAV after it is installed waits while macOS checks each library
PyAV brings, one after another, and macOS remembers them: on a Mac mini (Apple silicon, macOS 26.1, Python 3.12) the
first run in a new virtual environment waited 13 to 21 s in `connect()`, and every run after it 0.1 to 0.4 s.
A robot loads PyAV only where it may send a camera picture as video - with `connect(pictures="keyframes")` or `"auto"`,
where its server's policy has one in its example or a server says nothing of it; by default its pictures go as they are
and nothing is loaded for them. On a Mac, a robot's program as it first connects, and `sequence serve` once it says
`ready`, have PyAV loaded in the background by a process of its own, so that macOS checks it while your policy starts,
and a first `sequence_ai.Video` frame finds it checked. The line comes once the wait has lasted a second.

### `UserWarning: connect(): http://... is a public address, and nothing sent over http:// is encrypted`

The server's address is one the internet routes to, and over `http://` the token, the observations and the actions
cross it as they are: any network on the way can read them, or change an action. Start the server with
`sequence serve --tls` (`serve(policy, tls=True)` in Python) and connect to its `https://` address with the
fingerprint it prints: the robot then accepts that server's certificate alone, and everything between them is
encrypted. An address of this machine or of a private network is not warned of.

```python
import sequence_ai

policy_user = sequence_ai.connect("https://YOUR_GPU:8000", token="...", fingerprint="...")   # the two it printed
```

### `CertPinError: the server at https://... presented another certificate than fingerprint= pins`

What answered at the address serves another certificate than the one whose fingerprint the robot gave, so nothing was
sent to it. Either the server's certificate was made again - it is kept in `~/.config/sequence-ai/tls`, and made anew
only once that file is gone - or something between the robot and the server answers in its place. The server prints
its fingerprint each time it starts: compare it with the one the robot passes.

### My network's way out is a proxy

`connect()`, its stream to the worker and every `sequence` command go through the proxy these variables name:
`HTTPS_PROXY` (or `https_proxy`) for https:// addresses, `HTTP_PROXY` for http://, `ALL_PROXY` for either. `NO_PROXY`
lists what goes directly: names (`example.com` covers its subdomains), addresses, ranges (`10.0.0.0/8`), `host:port`, or
`*`. With none of them set, connections are made directly, whatever your macOS or Windows proxy settings say: where
one fails and those settings name a proxy or a PAC file, the error names it - set `HTTPS_PROXY` to that proxy if your
network's way out is through it. This machine's own addresses (`localhost`, `127.0.0.1`) never go through a proxy.

- The proxy's address is an `http://` one. A SOCKS proxy is not used: Clash, V2Ray and most VPN clients serve an
  http:// address beside it.
- A proxy that asks for a sign-in takes it in its address, `HTTPS_PROXY=http://USER:PASSWORD@proxy.example:3128`, sent
  to the proxy unencrypted; an error shows them as `***:***`. One that signs in by NTLM or Kerberos alone needs a local
  helper such as px or cntlm.
- A proxy that inspects TLS shows a certificate of its own: point `SSL_CERT_FILE` at your company's CA bundle for the
  platform's address. A worker's certificate is pinned, so its connection must be left uninspected:
  `*.w.gpu.generalsequences.com` on port 443, and port 8080 where your robots go by it.
- A PAC file is not read: set `HTTPS_PROXY` to the proxy it names.
- `sequence doctor` says which proxy reaches the platform, and `sequence check <deployment>` which way a robot's stream
  goes.

### `the platform answered, but this machine's network did not let it reach its worker, on port 8080 ...`

A robot reaches its worker on one WebSocket (wss), at port 8080 or, where this machine's network stops that port, at
port 443. It goes there by itself, and says so once on stderr:

```text
[sequences] the proxy http://proxy.example:3128 (HTTPS_PROXY) did not let the robot through to its worker on port 8080, so it goes by port 443: nothing to change. To use port 8080, ask your network admin to let it through.
```

This error is for a network that stops both, and the words in brackets say what stopped each: a proxy or a firewall that
lets out only what it lists, or one that inspects TLS on port 443 and shows a certificate that is not the worker's. Ask
your network admin for one rule: let connections out to `*.w.gpu.generalsequences.com` on port 443 (through a proxy,
`CONNECT` to it), with no TLS inspection. Workers have their names under it, so the rule stands for all of them; port
8080 to any address does as well. `sequence check <deployment>`, run on the robot, tries both ports and says what stops
each.

Until one is let through, `connect()` and `wait_until_ready()` warn with what to ask for, and `act()` raises
`Unavailable` (`details["reason"]` `"network"`, `details["worker_ports"]` `[8080, 443]`): acting again on that network
meets the same. Where your network lets connections out directly, `NO_PROXY=*` in the robot's process makes them
directly.

`sequence policy shell` reaches a worker at port 8080 alone, as do `sequence connect` before 0.81.0 and `sequence-ai`
0.76.0 and earlier, and a few workers have no name to be reached at on port 443. An error that names port 8080 alone
comes from one of those: ask for that port, or run the robot on a network that lets it out.

```text
sequence_ai.errors.Unavailable: the platform answered, but this machine's network did not let it reach its worker, on port 8080 or port 443, for 6 s (worker unreachable after 4 reconnect attempts: the stream to the worker did not open: on port 8080 and port 443, the proxy http://proxy.example:3128 (HTTPS_PROXY) refused CONNECT (403 Forbidden) - where this network lets it out directly, set NO_PROXY=* for this robot's process to make its connections directly (1 try in 0.0 s, the last in its TCP connect)): hold the arm still - on this network every act meets the same until it lets this machine's connections out to port 8080 or port 443 (hint: a firewall or a proxy may stop this machine's connections to port 8080 or port 443: ask your network admin to let WebSocket (wss) connections out to *.w.gpu.generalsequences.com on port 443, with no TLS inspection, or to port 8080, or run the robot on a network that reaches it)
```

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
it, under the request id the message names. One of the platform's own, such as a robot-use agent, sends no traceback:
its hint says to tell General Sequences the request's id. The server goes on answering the next acts. A built-in
exception, such as `KeyError`, comes back as itself; any other as `PolicyError`, whose `exception_type` names it with
its module: `policy.GripperStuck`.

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

`frame 3 was refused: ...` names an observation that did not read, or that the policy's `@sequence_ai.observe` function
refused. The server takes no observation of that episode after it, so every act says so until the robot calls
`end_episode()`.

To a client that is not the SDK, each of these is a 400 whose `details.reason` is `observation`, `reserved_key` or
`no_observation`. Before 0.67.1, an observation the policy does not read was a 500, and an act before any observation a
409.

### `PolicyError: the policy's answer cannot go back as msgpack: ...`

The policy returned something msgpack cannot carry. Return JSON-like values, bytes and numpy arrays; torch tensors and
JAX arrays are turned into numpy arrays for you.

```text
sequence_ai.errors.PolicyError: the policy's answer cannot go back as msgpack: object cannot be sent as msgpack (JSON values, bytes and numpy arrays can)
```

To a client that is not the SDK, `sequence serve` answers an act in JSON, its arrays as lists, unless the request has
the header `Accept: application/x-seq-msgpack`. An answer that JSON cannot carry - with bytes in it, a NaN or an infinity,
or more than 100,000 numbers in its arrays - is then a 400 that names that header. In msgpack, each array is as
`msgpack-numpy` writes it.

### `InvalidRequest: observe(): this observation cannot be sent - ...`

The observation contains something msgpack cannot carry, and nothing was sent. Send JSON-like values, bytes, numpy
arrays and PIL images, which the policy reads as arrays: convert a set to a list, and an object to a dict of its fields.
An array of Python objects (dtype object) is refused on purpose: reading one back would run code the sender chose. A PIL
image you open in a `with` block needs its `load()` called before the block ends.

```text
sequence_ai.errors.InvalidRequest: observe(): this observation cannot be sent - set cannot be sent as msgpack (JSON values, bytes and numpy arrays can)
sequence_ai.errors.InvalidRequest: observe(): this observation cannot be sent - a PIL image in it cannot be read: its file was closed before it was read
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
- **The connection was down when you called `observe()`** (`was not sent`, an `Unavailable`): call `observe()` again, as
  the loop in the next entry does. `details["reason"]` is `"network"`.
- **The server refused it**, such as one it could not read, or one larger than a smaller `limit=` you gave `serve()`:
  call `end_episode()`. No later act of that episode is answered.

```text
sequence_ai.errors.InvalidRequest: observation 1 of this episode was refused (it cannot be sent: note_user has a key 0 (int); keys are strings: write "0"), so its acts are not answered: each would be answered from an older observation (hint: observe() one without what was refused, or end_episode())
```

### `Unavailable: no answer to this act came for ... s, and the observation it would be answered from was made ... s ago ...`

The act waited: its connection dropped, or its server was busy or starting again, or the answer itself took long. By
then its picture was more than 5 s old - or 1 s, where the act before it raised as well and this one waited for the
connection - so `act()` hands back no action: the arm would move by a scene that is gone. Nothing is broken, and the
connection is made again on its own. Hold the arm, read the robot again, and act, as below.
Where it adds that the act waits behind observations that are not up yet, your robot makes more than its connection
carries, or than its busy server reads: send smaller pictures, or fewer. The error says how much waits, and how fast it
goes.

```python
import time

import sequence_ai

while not done_user():
    try:
        policy_user.observe(read_sensors_user())
        actions_user = policy_user.act()
    except sequence_ai.Unavailable as failed_user:
        hold_user()
        print(failed_user)
        time.sleep(1)  # retry both calls once a second
        continue
    play_user(actions_user)
```

The loop holds the arm whatever an `Unavailable` says, since a program that ends there leaves the arm as it was. What
asking again does not clear, such as a wrong token, is an error of another class, and still ends it. `done_user()`
decides how long to go on asking: have it count the seconds with no answer too, as the [quickstart](quickstart.md)'s
loop does. `details["reason"]` `"backlog"` means the robot's observation buffer is full. After the connection comes
back, the arm stays held while the policy catches up on queued observations.

With `connect(observe=read_sensors_user)`, `act()` reads the robot itself: hold the arm, and call it again.

```text
sequence_ai.errors.Unavailable: no answer to this act came for 7 s, and the observation it would be answered from was made 8 s ago: it was not answered from it, so the robot is not moved by a scene that is gone (hint: hold the arm still, observe() again and act() on this same policy: it is answered from the new observation; or connect(..., observe=your_read_function): act() then reads the robot itself, and again after a wait)
sequence_ai.errors.Unavailable: this act's answer came back 6.2 s after the picture it was asked with was read - the policy's call took 0.9 s of them, the other 5.3 s, more than the 5 s a picture may be: it is not handed back, so the robot is not moved by a scene that is gone - and it was not asked again (hint: hold the arm still and act() again: it reads the robot anew)
sequence_ai.errors.Unavailable: the picture this act was asked with was read 5.0 s ago and its answer has not come back, past the 5 s a picture may be: it is waited for no longer, and should it come it is not handed back, so the robot is not moved by a scene that is gone (hint: hold the arm still and act() again: it reads the robot anew)
sequence_ai.errors.Unavailable: this act waited 2.0 s for the call before it to end, read the robot 3.0 s ago, and its answer has not come back 5.0 s after the act began, past the 5 s an act waits in all: it is waited for no longer, so your loop has its control back, and should it come it is not handed back (hint: hold the arm still and act() again: it reads the robot anew)
```

With `connect(observe=)`, the last two come back again and again where your policy takes longer than 5 s to answer: make
it [faster](how-do-i-make-a-policy-faster-without-changing-its-outputs.md).

Where the act could not reach its worker again, the error says whether this machine reached the platform, and
`details["reason"]` is `"network"`. Else `details["held_by"]` says what it waited for:

- `"answer"`: none came in time, or one came back too late.
- `"worker"`: its worker was starting, gone, or had no room for it.
- `"platform"`: the platform, asked which worker your robot goes to.
- `"network"`: this machine's network lets nothing through to its worker's port.
- `"away"`: the picture was made while your robot had no connection to its worker.
- `"previous_call"`: with `observe=`, the act before it, given up on, had no answer back yet. The robot was not read.

Where your policy was stuck on the act - far past what its acts usually take - its worker ended that copy and started
another: the message begins with how long the act ran and what in your policy to look at, and `details["cause"]` is
`"copy_stuck"`.

The same is raised where your own code waited: `act()` after `wait_until_ready()`, or after a pause that followed an
`act()` that raised, with no `observe()` in between. The message then says how long your robot waited for its policy.
Read the robot after the wait.

### `Unavailable: the act got no answer in time, and its server is still running it ...`

Your policy took longer than an act waits for its answer: 30 s on a server of your own, or what
`connect(timeout_s=...)` says. The server is up and goes on with that act, so it was not sent again, which would run it
twice. Hold the arm, read the robot again and act, as in the entry above: the loop there handles this error too, and the
next act is answered once the slow one has ended. `details["held_by"]` is `"policy"`.

- **Every act is that slow**: `connect(url, token="...", timeout_s=60)` waits longer. Or make the policy
  [faster](how-do-i-make-a-policy-faster-without-changing-its-outputs.md).
- **Only the first is, or the first of a new size**: the model compiles then. Have `@sequence_ai.sample` play what your
  robot sends, so that it compiles before the server says it is ready.

With `connect(observe=)` an act waits 5 s, whatever `timeout_s` says: an answer from an older picture moves no arm. On
General Sequences' platform an act waits as long as its deployment allows, and `details["reason"]` is
`"act_still_running"`.

```text
sequence_ai.errors.Unavailable: the act got no answer in time, and its server is still running it: it was not sent again, which would run it twice (hint: hold the arm still and act on a new observation: that act is answered once this one has ended. connect(timeout_s=...) bounds each act: a larger timeout_s waits longer)
```

### `Unavailable: the observation this act goes on is ... s old and no answer has come back, past the ... s max_observation_age_s allows ...`

Your robot connects with `max_observation_age_s=`, and the observation reached that age before its act was answered.
`act()` waits no longer, and an answer that comes after is handed to no act. Hold the arm, read the robot again and act,
as in the entry above: the loop there handles this error too. The error says what took the time, and so does
`details["held_by"]`:

- `"network"`: the observation was on its way up. Send smaller pictures, or connect with `pictures="auto"`. Once it is
  known what your connection carries, the error begins with that. Or `observe()` refused each newer observation, for
  what waits to go up already: the error says what it said.
- `"policy"`: its server had it, or was still at the act before it, and your policy had not answered. Make the policy
  [faster](how-do-i-make-a-policy-faster-without-changing-its-outputs.md), or name a larger number if the robot may move
  by a picture that old.
- `"worker"`: its server was starting, gone, or had no room for it.
- `"robot"`: your loop took that time between `observe()` and `act()`, or called `act()` again with no `observe()`
  since, or the function you gave `observe=` took it to read the robot.
- `"previous_call"`: with `observe=`, the act before it, given up on, had no answer back yet. The robot was not read.

To choose the number, time `observe()` and `act()` together on your robot, and stay above that: below it, no act is
answered.

Where your policy reads every observation (`@sequence_ai.observe`) and your connection carries fewer than your cameras
make, each act waits for all those not up yet, several seconds of them, and is refused past your number. A camera on a
thread of its own that goes on after `observe()` refused it a picture for that has the robot answered again: from then
on `observe()` refuses as many pictures as it takes for each act to be answered within your number. The robot stands
still once before that, while the 5 s of pictures that wait by then go up: for 4 to 10 s where your cameras make 1.5 to
3 times what your connection carries, longer where it is only a little more. Bytes you compressed yourself, such as
JPEGs, are not held to it. Either way your policy reads fewer pictures than your cameras make: send smaller ones, or
fewer.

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
`not_saved`, on the episode's act, and on a `POST /observe` sent with `X-Seq-Asks-Lost: 1`. A client of your own
numbers an episode's observations from 0: where a server never had the episode, a first one past 0 is taken for one
begun elsewhere, and the episode is lost in the same way.

```text
UserWarning: episode was reset: the server it is on has none of what the policy kept of it - the server was started again, or could not read the episode back - so the robot goes on in a new episode, its newest observation the first
```

### My robot stands still for seconds after its network is back

A policy with a `@sequence_ai.observe` method reads every observation, so each one your robot made while the network was
out goes up first, in order, and the episode goes on with none missing. With two 320×240 cameras at 10 pictures a second,
which fill half of a 4.6 MB/s connection, that takes 10 to 15 s after 15 s, and some 20 s after 45 s or after 3 minutes,
as no more than 960 observations or 60 MB wait. Where they fill a quarter, it takes half as long. On the platform,
`observe()` refuses what your robot makes past that. On a server of your own, those over 5 s old are let go, and your
policy begins a new episode, which a warning says.

Where standing still is worse than a policy that begins again, have your robot act first. It acts once it is connected
again, within a second there after 15 s:

```python
import sequence_ai

policy_user = sequence_ai.connect("http://YOUR_GPU:8000", token="...", catch_up=False)
```

After a network that was out for more than 5 s, what your robot made meanwhile is left out then. A warning says how many
observations, and which, and its policy begins a new episode from the newest one: what it remembered is gone. So send
what your robot is to do with every observation, not with an episode's first alone.

### My policy's `episode.id` is not the `episode_id` my robot gave

It begins with it. Each episode a robot opens under a name gets characters of its own after the name, and the server
adds a mark of the robot after that, so two robots that use the same name, or a program that starts again, never share
an episode. Never compare `episode.id` for equality: `episode.id == "left-arm"` is never true. `end_episode()` returns
the id the episode went under, the one `episode.id` begins with.

### `StepRefused: not moved: ...`

`policy.move(step)` wrote nothing: the step had a number that is NaN or infinite, or broke what `connect(limits=)`
declares. The message says which number is off and by how much. Every `move()` after it raises `StepRefused` too and
writes nothing, until `policy.reset(at)` with where the arm reads now, called once you have looked at the arm. A motor
holding position stays at the last target written to it; one driven by velocity keeps going, so stop it in your own
`except`. Where your own dataset has steps as big, `max_step` is too small: make it the biggest step in it at your
policy's `hz`, and some room. Where it is the first step after `policy.reset()`, a reset where the arm stands does not
help: take it slowly to where the episode starts first (`HOME`, where a template's `client.py` has one), then reset and
run again.

```text
sequence_ai.errors.StepRefused: not moved: joints[3] would move 0.42 rad from the step written before it (0.31 to 0.73), 0.32 over its max_step 0.1. Nothing is written until policy.reset(<where the arm reads now>): a motor holding position stays at the last target written to it; one driven by velocity keeps going, so stop it yourself.
sequence_ai.errors.StepRefused: not moved: joints[0] would move 0.579 rad from where policy.reset() said the arm is (0.9 to 0.321), 0.279 over its max_step 0.3. The arm is too far from this step: take it slowly to where the episode starts first, then reset and run again. Nothing is written until policy.reset(<where the arm reads now>): a motor holding position stays at the last target written to it; one driven by velocity keeps going, so stop it yourself.
sequence_ai.errors.StepRefused: not moved: joints[1] is 85.9, 84.15 over its high 1.75 rad - in degrees? 85.9 degrees is 1.499 rad. Nothing is written until policy.reset(<where the arm reads now>): a motor holding position stays at the last target written to it; one driven by velocity keeps going, so stop it yourself.
sequence_ai.errors.StepRefused: not moved: step[0][0] has no cell in limits=: limits= declares 6 numbers, and this step has 60 - 10 steps of 6: move() takes one at a time. Nothing is written until policy.reset(<where the arm reads now>): a motor holding position stays at the last target written to it; one driven by velocity keeps going, so stop it yourself.
sequence_ai.errors.StepRefused: not moved: limits= declares max_step, and nothing says yet where the arm is to measure this step from: call policy.reset(<where the arm reads now>) before the first move().
```

`details["reason"]` is `"nan"`, `"shape"`, `"range"`, `"max_step"` or `"stopped"`, and `details["cell"]` names the
number. Where the function you gave `connect(move=)` raised, that error is raised as it is, and each `move()` after it
raises `StepRefused` with `details["reason"]` `"stopped"` until `policy.reset(at)`: where the motors went is not known.

## On the server

### `error[conflict]: port 8000 is taken: a server already answers at 127.0.0.1:8000 on this machine`

Another program has the port, often an earlier `sequence serve` still running: `lsof -nP -iTCP:8000 -sTCP:LISTEN` names
it. Stop it, or give the server and the robot another port:

```bash
# in your policy folder
sequence serve --port 8001
python quickstart_robot.py http://127.0.0.1:8001
```

`sequence serve` prints, and exits with 5:

```text
error[conflict]: port 8000 is taken: a server already answers at 127.0.0.1:8000 on this machine (an earlier sequence serve still running?); stop it, with Ctrl+C in its terminal, or give sequence serve another --port, and your robot the address it then prints
```

A uvicorn server of your own prints:

```text
ERROR:    [Errno 48] error while attempting to bind on address ('127.0.0.1', 8000): [errno 48] address already in use
```

### `ERROR: the policy failed on the example (KeyError: 'camera'): stopping`

`sequence serve` ran the policy on its sample's first observation before saying it is ready, and the policy raised: the
server stops, and the traceback it raises is the policy's own. Give `@sequence_ai.sample` the keys and shapes your robot
sends, or fix the policy. With a policy that reads a key its sample does not have:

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

A connection pinged while it is idle (`window.Warm`, or `connect()`'s own pings) keeps its window without either. Otherwise
do one of the two things it names, once, on the robot. Both need root. `warnings.filterwarnings("ignore", "this machine restarts")`
silences the warning without changing anything. The text below is the package's own, printed on a Mac with the Linux state
simulated; it is issued on Linux only.

```text
UserWarning: this machine restarts a connection's send window after each pause (net.ipv4.tcp_slow_start_after_idle is 1), so an upload of 0.3 MB sent after one takes several times the network latency, unless the connection is pinged while idle (window.Warm). `sudo sysctl -w net.ipv4.tcp_slow_start_after_idle=0` keeps the window through pauses (a line in /etc/sysctl.d/ keeps it after a reboot), as does loading BBR (`sudo modprobe tcp_bbr`), which window.socket_options() then sets on your connections
```

[Why does my robot's upload get slow after a pause?](why-does-my-robots-upload-get-slow-after-a-pause.md) explains it.

### `UserWarning: this robot asked for each answer ... after the one before`

The robot asks later than its policy's `hz` and `action_chunk_replan_at` have it, so its next answer may come after the
one it plays has run out. Where it already did, the warning begins with `on_stale does not watch an answer asked for once
the one before ran out` and says how long the arm waited. It goes on to name why, as far as the robot can tell:

- **`macOS runs this process in the background`**: a launchd job, or another program running in the background,
  started it - or a tmux server one of those started - and macOS holds back its timers, so the loop sleeps longer than
  it asks. On a Mac mini a 20 ms sleep took about 165 ms. Start the robot's program from a terminal window or an ssh session; as a launchd job of your own, give it
  `ProcessType` `Interactive`. Nothing in its code needs changing. Started so, the warning names whatever else holds
  the loop up, if anything does.
- **`Either the loop takes longer than ... a step, or it asks later than step ...`**: move what takes longer than one step
  out of the loop, or ask at the step it names, counted from when each act was sent, while the arm plays this answer.

### `UserWarning: this robot asked again ... after each answer came`

The same of a loop that holds the arm still while each answer comes, as the templates' do: it is timed from when the
answer came, and not from the act before, and the warning names the same reasons. Count the step it names from there.
Such a loop is known by its thread - the one that connected, called `wait_until_ready()` before the first act, or moves
the arm with `move()` - and by asking again no sooner than its rows take to play.

### `Wi-Fi power saving is on for wlan0`

Run the command it gives on the robot. The text is the package's own, printed here for an interface named `wlan0`; it
is issued on Linux only, when the robot's default route is a Wi-Fi interface with power saving enabled.

```text
Wi-Fi power saving is on for wlan0, so its adapter can delay this robot's packets while it sleeps; `sudo iw dev wlan0 set power_save off` disables it until the next reboot, and `wifi.powersave = 2` under [connection] in a file in /etc/NetworkManager/conf.d/ keeps it disabled
```

### `UserWarning: this robot's camera pictures take more than its connection carries: ...`

Your cameras make more than your connection sends, and nothing is compressed harder for it: by default your pictures go
as they are, every pixel, as your policy is handed them. It is said once a connection, after the connection has not kept
up for a few seconds - never for a stall, for answers that come back late, nor while a worker starts - with what each
picture comes to, how many a second, what the connection carried, and which of `pictures="auto"`'s levels would keep up,
as an estimate. The time to upload one observation is estimated from the measured rate. When there are recent answers,
the SDK also reports the median and 90th percentile age of the observations those answers used, measured from
`observe()` to answer arrival - of fewer than ten answers, the median and the oldest. That measurement includes any time
spent queued before the upload and the worker's time to answer. A robot that observes once for each act may read `this
robot's camera pictures take long to go up on its connection: ...` instead: one alone takes too long. Where it says `or
its busy server reads`, the next entry tells the two apart.

What to do is your choice: `connect(..., pictures="auto")` sends them as video keyframes where the connection asks for
it - QP 17, 23 or 28, never coarser, as coarse as sequence-ai 0.72 sent them - or send smaller pictures, fewer cameras or
fewer a second. A policy with no `@sequence_ai.observe` is meanwhile sent the newest observation, those before it left
out, so an act never waits behind pictures it will not read. With `pictures="auto"` at QP 28 it says that is as hard as
auto goes. Auto adjusts only pictures you send without a `Video` wrapper. Cameras wrapped in `Video` keep the quality
you chose even on a slow connection.

### `Unavailable: this robot's connection carries about ... a second, and an observation, ... takes about ... s to go up`

One observation takes longer to go up than the 5 s a picture may be old. With `connect(observe=)` no act is answered.
Where your loop calls `observe()` itself, count on none either: on some networks a later act is answered all the same,
from a picture as old as an observation takes to go up. The error says what your connection carries a second, how long
one observation takes and what would keep up, from the first act on, and a warning says it once.
`connect(..., pictures="auto")` sends the next picture at the quality your connection carries, and your acts are answered
from then on. Smaller pictures or fewer cameras keep up too; fewer observations a second do not, as each one alone takes
too long.

Where it says `connection carries, or its busy server reads,` how your pictures arrived does not tell which of the two
is slow, and sending fewer bytes helps with both. Look at the connection first: run an upload speed test on the robot's
machine. Where it shows much more than the error says, the server's process is too busy to read what it is sent, as when
a library call holds Python's interpreter for long. With a server of your own, `curl http://<server>/ping` while your
robot rests shows that too: it answers at once, unless the process is that busy.

On a connection that gets slow later in a run, the first act that meets it says only that no answer came; the next one
says this.

### `UserWarning: this robot's observations take about ... a second sent as they are and its connection carries ...`

With `connect(pictures="auto")`: your cameras make more than the connection carries, so they go compressed harder, every
unmarked camera alike, at QP 17, 23 or 28, and back as they are once the connection carries it, as an episode begins. It
is said once a connection, after the quality has been lower for eight seconds; `policy.stats()["gauges"]["picture_qp"]`
says the QP the pictures you did not mark go at (none while they go as they are) and `["video_crf"]` a `Video`'s.
`["upload_bytes_per_s"]` says what the connection carries - or its busy server reads, where the warning says so -, with
`auto` or without it, for as long as it does not carry your cameras at full quality. There is none while it does, nor
where that could not be measured. A robot that observes once for each act may read `this robot's largest observation is
about ...` instead: one alone takes too long. Where what the connection carries could not be measured - a tunnel or a
server that answers late looks the same to it -, it reads `this robot's observations are answered for about ... s after
they go`, after sixteen seconds.

### `Unavailable: observe(): this observation is not sent - its policy reads every observation, and those not up yet would take about ... s to go`

Your policy has a `@sequence_ai.observe` method, so it is sent every observation and none is left out behind its
back - and your connection carries fewer than your cameras make, so what waits to go grew past 5 s of it, or past 2.5 s
before your robot's first act is answered. No act could be answered from an observation that old, so `observe()` refuses
the next rather than queue it, and says what your cameras make and what the connection carried - or, where that could not
be measured, that the first of those on their way was not answered for in 5 s. Once what waits has gone up, `observe()`
takes observations again. `connect(..., pictures="auto")` sends pictures as video keyframes where the connection asks
for it; smaller pictures, or fewer a second, keep up too.

With `connect(max_observation_age_s=2.0)` and a camera on a thread of its own, once `observe()` has refused one and your
program went on, no more than half of what your policy's own time leaves of those 2 s wait, and the message says so: an
act waits for all of them, and is answered within your number. Where one loop observes and acts, it is 5 s all along.
Without the number, a camera on a thread of its own keeps about 5 s of them waiting: an act is answered now and then,
from a picture 4 to 5 s old, and the rest raise `Unavailable`.

Where it says instead that none has reached your policy for some seconds and how many wait already, the network is out.
What you observe meanwhile waits on the robot and goes up once the network is back, and past 5 s of it, once 960
observations or 60 MB wait, `observe()` refuses the next. Where it says how long the first of them has waited, your
server takes them slower than your robot makes them. Where a thread of your own reads the camera, catch `Unavailable`
there and go on with the next picture, so it still runs once the network is back:

```python
import sequence_ai


def camera_user():
    for picture_user in read_camera_user():
        try:
            policy_user.observe(picture_user)
        except sequence_ai.Unavailable:
            pass  # not sent, and it took no number: the next one is tried again, and act() says why
```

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

- On two long links, a robot sending a request every 0.53 s waited no longer
  after its pauses with the default settings, so there was nothing for BBR or a ping to save.
- On loopback, or between two machines on one switch, the network latency is almost nothing, so waiting it out once less
  saves almost nothing.

The README has the [results](../README.md#results).
[Measure your own link](how-do-i-measure-the-link-between-my-robot-and-my-gpu.md) before and after.

## `optimize`

`sequence serve` tries the speed-ups during the warm-up and prints one line for each switch it tries. A switch that
stays off says why; the model keeps running as it was.

### `torch ... will not run on this machine's ...: it is built for CUDA ..., and that GPU runs builds for CUDA ... and later`

`sequence train` ends with it before it reads your dataset or downloads your weights, and `sequence serve` says it as it
starts where your policy's file imports torch. `sequence doctor` says it too. A torch build holds kernels for the GPUs
that its CUDA knew: one built for CUDA 12.6 has none for a GeForce RTX 5090 or an RTX PRO 6000, which need 12.8. It
installs and loads all the same, and fails at the first number it works out there, `no kernel image is available for
execution on the device`.

Install the build that the hint names, and torchvision and torchaudio from the same index where your policy uses them.
It is said of PyTorch's own wheels alone: a torch that you or conda-forge built may run on a GPU newer than its CUDA.
To run on the CPU instead, hide the GPU: `CUDA_VISIBLE_DEVICES= sequence train ...`. A policy written with JAX does not
go by this.

### `optimize: nothing turned on - this machine has no CUDA GPU`

The switches that keep the outputs exactly the same need a CUDA GPU that torch, or JAX, can use. That is the expected
line on a laptop. On a machine that has a GPU, check `torch.cuda.is_available()`: a CPU-only build of torch prints the
same line.

### `optimize: nothing turned on - no observation to check the outputs on: give examples=, or the policy a @sample method`

The checks run the policy on the observations of its `@sequence_ai.sample` episode. Give it one, preferably of 32 or
more of your robot's own observations.

### `optimize: not tried - the policy raised on an observation with nothing turned on: ...`

The policy raised its own error, after the colon, on an observation of its `@sequence_ai.sample` episode, before any
switch was tried. Nothing was changed. Give `@sequence_ai.sample` the observations your robot sends, with the same keys
and shapes.

### `optimize: not tried - the check's own timing of the policy's modules raised, and the policy answered the same acts without it: ...`

Nothing of yours to change: the check that times the policy's modules failed, with the error after the colon, and the
policy answers as it did, with no switch on. Its `@sequence_ai.sample` is not the cause.

### `optimize: not tried - the policy raised only while the check timed its modules, and answered the same acts without that: ...`

To time each module, the check puts PyTorch hooks on it, and the policy's own code raised with them there, at the line
after the error. It serves as it did, with no switch on. Make that line work on a module that has hooks, to have the
switches tried.

### `optimize: not tried - the policy raised the first time it played these acts, as the check timed its modules, and answered them each time after, timed or not - its checks begun again once already: ...`

Make the policy's first act answer as the later ones do: what it sets up the first time it is called, set up as it
loads. The check began again once, and the first act raised again.

### `optimize: cuda_graphs off - no module is called more than once a run with the same shapes`

A module called once per run has no launches to save across calls, so no module was graphed. `whole_graph` can still
cover the run's whole call; its line says whether it did.

### `optimize: cuda_graphs off - the policy compiles <module> itself, which stays as it is; beside that, ...`

Your policy compiles that part of its model itself, with `torch.compile` or `torch.jit.script`, and it runs as you
compiled it. What your policy calls beside it was looked at as any model is, and the end of the line says what came of
that. To have the launches of the compiled part in CUDA graphs too, compile it so:
`torch.compile(..., mode="reduce-overhead")`.

### `optimize: cuda_graphs off - <module> replays CUDA graphs of its own, and one cannot be captured around another`

Your policy has CUDA graphs already, `torch.compile`'s (`mode="reduce-overhead"` or `"max-autotune"`) or its own, so its
kernels are launched together as they are. Nothing was changed.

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
The check is working as intended. `its graph's output differed from eager mode's on another input than the one it was
captured on` is the same, found on the first act given something else: often by a model that keeps what it worked out
from its input on itself. Hand it to the call as an argument, and it can be graphed.

### `optimize: whole_graph off - <call>: the policy raised with it on: ...`

The policy's own code refused its call once it was replayed from a graph, with its own error after the colon: code
that reads a value back from the GPU in the middle of a run cannot be captured whole. The modules `cuda_graphs` graphs
are unaffected.

### `optimize: whole_graph off - ... goes by what the policy keeps between two acts, or sets on its model before one ...`

Your policy keeps something of its own from one act to the next, its last pictures for example, and a graph of the call
that the line names would go on reading that as it was when the graph was captured. It answers right, without that graph;
a call inside it that is handed all it reads can still have one. Hand the call what it goes by as an argument, and it can
be graphed too.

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
2. **Every call has a new shape.** Each new shape is captured once, up to 8 a call; a run of new shapes is a run of
   captures.
3. **The sample episode was not the robot's.** Make the `@sequence_ai.sample` episode's observations as your robot sends
   them, so the shapes checked are the shapes served.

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

One replica uses the whole card. To serve more robots from it, batch their requests (`@sequence_ai.concurrent`) rather
than start a second replica.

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
answers in time, each by its own network latency. The message says how long an answer may take and what a batch takes
there. Serve the robot from a GPU nearer it, or act again once another robot has stopped: a robot gives its place up as
it closes its connection (the end of its `with`), or a few seconds after its last act. Meanwhile `connect()` waits for a
seat, 10 minutes at most, and then raises `Unavailable` with this message. `GET /ping` shows the robots seated, the
seats, and each batch size's time.

### `503 ... this server has no time for another robot beside the 3 robots it serves`

The policy reads every frame a robot sends (`@sequence_ai.observe`), on the GPU that answers its robots' acts. The
message says how long one takes, how many a second each robot sends, and how many robots the GPU keeps up with: one more
would leave it no time to spare, and all of them would stand still after any delay. Send smaller frames, or observe
fewer times a second, or serve the robot from another GPU. A policy whose act reads its newest observation alone needs
no `@sequence_ai.observe`, and its frames take none of that time.

## General

### Does any of this change my policy's outputs?

Batch size can change the numbers your model returns. With the same observation and seed on one L4, we measured
π0.5 DROID differences of up to 0.00147 at batch size 4 and 0.00168 at batch size 8, compared with batch size 1.
For GR00T N1.7 DROID, the largest differences at size 4 were 0.0076 rad on a joint and 0.0117 on the gripper's
0–1 scale. At size 8 they were 0.0120 rad and 0.0195. For both models, repeating the same inputs at the same batch
size produced identical bytes, and moving the request to another slot in the batch did too.

To give a robot the same bytes however many act with it, list one size alone, `@sequence_ai.concurrent(sizes=[4])`:
[Batching](how-do-i-serve-a-robot-policy-from-my-own-gpu.md) has what it costs and what it asks of your code.

`cuda_graphs` keeps a graph only when its output equals eager mode's byte for byte. `batcher` returns each call its
own row from the model. `replicas` leaves the model unchanged and `slack` can choose the batch size.
`compress` sends the bytes losslessly.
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
