# What does sequence-ai do on its own, and what does it never do?

A few things sequence-ai does for your robot without being asked: it waits for a policy that is starting, reads the
robot again after a wait, makes a dropped connection again. Each has a limit. At the limit it stops trying, says why,
and gives your robot no answer to an old picture. This page is every such thing, its limit, and what happens there;
a test named after each line holds it.

## What it does on its own

| What | Its limit | At the limit |
|---|---|---|
| `connect()` waits for its policy to be ready | 600 s, or `startup_timeout_s` where you set it. On the platform a start that still gets nearer is waited for past those 600 s: 3 minutes longer than the platform says is left of it, 1800 s at most. A line on stderr every 30 s says how long it has waited, how long it may, and about how long is left | `Unavailable`, saying what it waited for, and about how long was left. Ctrl-C stops the wait and closes the connection; `connect(..., wait=False)` returns at once |
| With `connect(observe=)`, `act()` reads the robot | Once as each act goes, on the thread that calls `act()`; once more after a wait in the act, never twice | The wait's `Unavailable` (details.reason `"waited"`), saying it read the robot again once already |
| With `connect(observe=)`, `act()` waits for the call before it to end, where that one still runs (an act it gave up on): it reads the robot only after | Within the act's 5 s, counted from when it began | `Unavailable` (details.reason `"waited"`, held_by `"previous_call"`): the robot not read, nothing asked |
| With `connect(move=)`, `move(step)` checks each step before your function writes it | Every number finite; with `limits=`, one number at each cell it declares (a key that holds no number, such as a robot-use agent's `"thinking"`, goes as it is), each within its `low` and `high`, and within `max_step` of the step written before it, the first measured from `reset(at)` | `StepRefused`, saying which number is off and by how much: nothing written, and every `move()` after it refused until `reset(at)` |
| With `connect(record=)`, `move(step)` reads the robot before it checks the step, and a thread writes what the robot saw and the step it took to your disk. An episode begins with its first `act()` or `observe()`, or with the first step moved with `intervention=True`: a step before it, as one that brings the arm home, is moved and not recorded | One read more a step. What waits for the disk: 2 s of steps, or 30 s while the disk still takes the episode before them, and 256 MB | A warning says why, and that episode is not kept: the robot goes on, and its next episode is recorded. So it does where the robot cannot be read before a step: the step is written all the same. `close()` waits 30 s at most for the last one, and says that it does |
| With `connect(observe=)`, `act()` waits for its answer | Until 5 s after the act began, its wait for the call before it counted in; or after its last read, where it read the robot again after a wait | `Unavailable` (details.reason `"waited"`), saying the answer has not come back; one that comes after goes to no act |
| With `connect(max_observation_age_s=2.0)`, your own number of seconds, `act()` waits for its answer, however your loop reads the robot | Until the observation it goes on is that old, counted from `observe()`, or from when `act()` began to read the robot: the connection, the policy's own time and your loop's all count. It only ever stops an act sooner than the other lines here say | `Unavailable` (details.reason `"waited"`), saying how old the observation is, what took the time (details.held_by) and what to do; an answer that comes after goes to no act |
| Your robot goes on observing while an act waits, as with a camera on a thread of its own, and the observations before that act are not up yet | Until its observation is 5 s old - where your loop took some of that before it asked, for three times as long as its acts usually spend on the network, 5 s at most, if that ends later. Each act after it waits 5 s, until those observations are up | `Unavailable` (details.reason `"waited"`), saying no answer came, how much is not up yet, how fast it goes and what would keep up; an answer that comes after goes to no act. A robot that observes between its acts alone waits until they are up: it makes no more meanwhile |
| Once the robot runs, an act waits for its worker: one starting in place of the last, a place in line, its connection made again, room on it | 30 s an act, or `startup_timeout_s` if you set it lower; for a connection that is still opening, until the picture you gave `observe()` is 5 s old - or 1 s, on a server of your own, once the act before it raised: your loop holds the arm already, and makes a new picture. On the platform too, an act after one that raised goes on no picture that turned 1 s old before the connection opened, unless your own code took that long over it; with `connect(observe=)`, there and on a server of your own, `act()` reads the robot again for that. The policy's own time on an answer is not part of it: that one lasts `connect(timeout_s=)`, or 30 s on a server of your own and what its deployment allows on the platform | `Unavailable`, naming the time limit when it ends the wait, or saying that the act still runs there |
| A server that holds as much from its robots as it has room for turns more observations away, and they are sent again until it takes them | Until the picture the act goes on is 5 s old | `Unavailable` (details.reason `"waited"`), saying there was no room; the next `act()` tries again |
| With `pictures="auto"`, only pictures sent without a `Video` wrapper go as video keyframes while the connection cannot carry them as they are. Cameras wrapped in `Video` keep the quality you chose even on a slow connection. | No coarser than QP 28; back to pictures as they are only as an episode begins | At QP 28, where an observation still takes over 0.15 s to go up, you are told once that smaller pictures, or fewer a second, would keep up, and the least a connection has to carry |
| Your connection takes over 5 s to carry one observation | Seen while an act waits, from the first observation on | Each act raises `Unavailable` (details.reason `"waited"`, details.upload_s how long one observation takes), saying first what the connection carries and what would keep up: `pictures="auto"` where it does. None is answered, however long that has gone on |
| A policy that reads each act's newest observation, on a connection that cannot carry them all | One observation on its way at a time, the newest waiting | Those between are left out, never queued behind |
| A policy with `@sequence_ai.observe`, which is sent every observation, on a connection that cannot carry them all | What waits to go up: 5 s of it, at what the connection carried, or the first of it not answered for in 5 s; until your robot's first act is answered, 2.5 s of it, by what the connection carried alone, 1 to 4 s after your policy is up, up to 10 s on the longest links, on a robot that runs Linux or macOS, whose kernel says that, and later on another; with a camera on a thread of its own, once `observe()` has refused one and your robot went on observing, 1 s of it once the connection has carried less than your cameras make for 2 s, and with `connect(max_observation_age_s=)` half of what the policy's own time leaves of your number at once, where that is less; and on any connection, one that is out too, what its server keeps of an episode, 960 observations or 60 MB, once the first of it has waited 5 s | `observe()` raises `Unavailable` (details.reason `"backlog"`), saying what your cameras make and what the connection carried, or how many wait and for how long none has reached it; nothing is queued behind it, nothing left out, and the episode goes on once the network is back and what waited has gone up. An act asked for meanwhile raises that the newest observation was not sent. Where what waits is held to 1 s or less, it waits for the next one taken, for as long as your number at most, or 5 s, and is answered from it; the first time on a connection, the 5 s that wait by then go up first, and no act is answered meanwhile: 4 to 10 s where your cameras make 1.5 to 3 times what goes up, longer where it is a little more. Where the platform has put the robot on another worker by then, one that cannot go on with the episode begins a new one from the last your robot made (the line on another worker, below), and a warning says how many are left out, and which. An episode no act of which was answered yet goes there whole, from its first observation: what your robot is to do may be said in that one alone |
| With `connect(catch_up=False)`, a policy with `@sequence_ai.observe` begins a new episode from your robot's newest observation once a network that was out is back, and your robot acts at once: it does not wait for what it made meanwhile to go up | Once an outage, and only where the first of them waited 5 s: after a shorter one, and on a connection that is only slow, the episode goes on with every observation | A warning says how many are left out, and which. `observe()` refuses none of them, however long the network is out |
| An act reconnects after a failed try, a lost connection, or its worker stopping for good | 10 reconnects in any 60 s for this connection, including switches to standby | The error gives the limit, the counts for standby switches and gateway reconnects, and how long to wait before calling `act()` again, rounded up to a whole second. When most were standby switches, it names the deployment in `sequence policy status <name>` so you can see why its worker stopped. `wait_until_ready()` still works when your code asks for it |
| When its worker is gone and the platform has no other - the deployment is stopped, or the platform does not answer - an act asks the platform again | At most 10 times in any 60 s: at once, then 1 s after it last asked, 2 s, 4 s, 8 s, and every 10 s. Once a second while your machine's network makes no connection to the platform; while a worker starts, or the robot is in line, as often as the platform says; while its own worker is silent and still tried (the next line), every 2 s | An act in between raises what the platform last answered. Once there is a worker, the next act that asks goes on there |
| `observe()` that refuses an observation, as none has reached its policy, asks the platform which worker your robot is on now, and your robot goes there: with that observation refused, no `act()` would | Once every 6 s while it refuses | `observe()` goes on raising `Unavailable` (details.reason `"backlog"`), with what the platform last said. Once your robot reaches a worker, `observe()` takes the next observation |
| An act its worker leaves unanswered goes back to that worker the moment the network lets it through again, while the platform is asked where the robot's place is. With a standby, it goes there at once instead, once that says that it is there: where the standby answers nothing either, your robot's own network is out, and the act stays with its worker | About 6 s an act, or 30 s while the platform has not answered; and 3 times in a row with no act answered there | What the platform answered is raised, or that the worker was not reached. The next `act()` tries again |
| A robot given a worker that nothing answers at goes on on the standby it is connected to. With none, it tells the platform, which names another once it has missed that worker too | Once nothing has answered for 1.5 s, or 3 s where the worker has two addresses; then 1 s after it last asked, 2 s, 4 s, and every 6 s, up to a fifth later each, or when the platform says, for as long as the robot tries that worker. Of your program's first worker, where it has one address: four times a second apart before that | It goes on trying that worker all the while, and acts there once it answers. An act that waited as long as it may raises, and the next one goes on |
| A policy with `@sequence_ai.observe` whose robot goes on, in the middle of an episode, at another worker that cannot read the episode back begins a new one there with what your robot made while it had no worker | What was made in the last half a second, as your arm stands still until each is up and read, and of `Video` from its last keyframe before that; the last 5 s where they come to 64 KB or less | The older ones are left out, and a warning says how many, and which |
| While an act waits for the platform to say which worker its robot goes to, a connection to the platform that went with the network is left for a new one | A new one tried once a second. The platform is asked again only where it did not get the question, or the network went before its answer came | After 30 s, `Unavailable`; the next `act()` asks again |
| A connection that went silent - the network dropped without a word, or a proxy on the way lost your worker - is left for a new one to the same worker, whether your robot acts or only observes. One whose worker is only busy, or whose network is only slow, is kept | Looked for once nothing has come of the worker for 4 s, on a slow network 3 s after what is on its way had time to arrive: a new connection tried once a second, and every 5 s after a minute, while your robot observes or acts | Your robot goes on on the new one, in the same episode, and an act that was on its way is run once. While none opens, `act()` raises as the lines above say |
| An act whose connection stands still - none of it, or of the pictures before it, goes on to your worker - goes up a second connection to the same worker beside the first, and is run once. One on a network that is only slow stays where it is, and one with `connect(lines=)` goes up each of its lines already | Looked for after 0.3 s; later on a network that is far away or pauses by itself, and 3 s after a second connection was opened for nothing. One at a time, tried once a second, for as long as the act is waited for. By one line, and with no standby, an act with 8 KB or more on its way stays with a worker that answers nothing for 6 s, or 4 s where the picture is 5 s old by then, and with a standby that answers nothing either, any act does: a worker of the platform's is tried every 0.2 s for the first 4 s of that, and the platform is asked every 2 s where your robot's place is | The connection that answers the act first is kept, and the other is closed |
| So does an act that all went, and that nothing answers: your worker runs it, or a proxy on the way took it, and the connection died since | Once a ping your worker should have answered is 0.3 s late, or 1 s where your worker said that it runs the act; 3 s on a connection that answered fewer than 20 acts. Not while the new connection shows that the network is only slow now, for as long as the new one still brings the pictures within 5 s | The same. Where your worker has the act already, its pictures do not go again |
| And so does one whose pictures a proxy on the way brings on too slowly, though it brings them | After 1 s, where at that pace they would be there later than 5.5 s after the act began. Once an act, and once a minute where the new one is no quicker | Your robot goes on on the new connection where that is half as fast again as the old one, or more, by the time a small part of them takes on it. Else the act goes on as it was, and its pictures go up once |
| An act whose episode is lost on its worker, as on a server of your own that was started again, goes up a second connection, ahead of what is still on its way of that episode | Once an episode is lost, where the rest of it would take over 1 s to go up and no other episode goes by that connection. 3 s for the second connection to open | The first connection is closed, and the rest of the lost episode goes nowhere. Where the second does not open in time, the act goes up the first, behind it |
| A robot that only observes keeps the observations it sent, to send again should its worker need them | 960 of them, 60 MB of them, or the last 5 s, whichever is more | The oldest are let go. Only a server of your own that is started again before the episode's first act would have needed them: the policy begins a new episode there |
| `close()`, and the end of a `with`, gives the robot's seat back, waits for an act still on its way, sends the last reports and ends the episode. A `connect()` that failed raises first, and the end of your program waits for its report | 5 s for all of it, on a network that is gone too; what `connect(record=)` still has to write to your disk is waited for besides, 30 s at most | The act is let go of: `act()` raises `Interrupted`, saying the policy was closed, on the thread that waits in it, and a line on stderr says no answer came. A second Ctrl+C ends the program without the wait for the network |
| `connect()` gives back the seat of a robot's program that died on the same machine, killed or crashed, before it asks for its own. For that, a file in `~/.local/state/sequence-ai/seats` names the seat each program holds, with no key in it, written as the robot connects and removed as it closes | 3 s for all of them, on Linux and macOS. A program still running keeps its seat, and so does one on another machine that shares your home folder | The seat runs out on its own, 60 s after its program's last word, as that of a container made anew does |
| The first time your robot hands a policy the pictures of two cameras or more, what each sees then is kept as one picture in `~/.local/state/sequence-ai/cameras`, and a line on stderr asks you to check which is which: two swapped raise no error, and the arm only misses | Once for each policy on a machine, and again in a container made anew. The folder is one that you alone can read, nothing of it is sent, and your robot waits for none of it | Nothing is kept or said of one camera, or where the picture cannot be written. Delete the picture to be asked again |
| A program with ROS in it that is told to stop by `SIGTERM` or `SIGHUP`, as systemd and `docker stop` tell it, ends by itself: `rclpy.ok()` turns False, or `rospy.is_shutdown()` True, your loop ends, what stops your arm runs, and the robot's seat goes back as the program exits. A wait for a policy to start ends with `Interrupted`. A program with no ROS in it ends at once, and so does one that imports ROS after `connect()`, until its next `observe()` or `act()` | 3 s from the signal, or, on `SIGTERM`, from the end of your `rospy.on_shutdown()` functions | The program is ended, its seat given back first. Two are not, as they may be bringing their arm home: one that called `rospy.init_node()` before `connect()`, which a warning tells so once, and the first process of a container that connected before it started ROS, which `docker stop` kills 10 s later. Look at `rclpy.ok()` or `rospy.is_shutdown()` in your loop |
| A robot goes on acting on its worker while the platform is slow or cannot be reached, and asks the platform again behind its acts | 1 hour with no answer from the platform at all | `Unavailable` (details.reason `"platform_unheard"`), saying for how long. The same policy goes on once the platform answers |
| On a Mac, a program's first `connect()` has the video library, PyAV, loaded by a process of its own, so that macOS has checked it before your robot sends its first `sequence_ai.Video` frame: that check comes once after each install, and takes seconds. A program that sends no video has it loaded too | Once a program, and beside it: neither `connect()` nor your robot's loop waits for it. None for a program packed into one file | It ends with your program, or seconds after it while macOS still checks a library. A `Video` frame sent before it is done waits for the rest |
| On a network that lets out port 443 alone, a robot goes by that port, and tries the port it could not reach again, beside what it does | 10 s later, then twice as long after each time, once an hour at most, while the robot is connected | It goes on once an hour: one connection, which no act waits for. Once that port answers, the robot goes to any port again |

A first act, before the robot has moved, waits out a start as `wait_until_ready()` does: within `startup_timeout_s`,
else as long as the platform gives the start. A program that has to stop `connect()`'s wait from another thread, where
Ctrl-C does not reach, connects with `wait=False` and calls `wait_until_ready()` itself: `policy.interrupt()` ends it.

### Stopping your arm takes longer than 3 s

Lowering an arm slowly may. Take the signal yourself then, before `connect()` or after it: sequence-ai leaves a handler
of your own as it is, and your program has as long as what sent the signal gives it, 10 s from `docker stop` and 90 s
from systemd unless you set them.

```python
import signal

stop_user = []
signal.signal(signal.SIGTERM, lambda *_: stop_user.append(True))

while not stop_user:
    ...                                # observe, act, play the answer
lower_the_arm_user()                   # may call policy.act()
```

With ROS 1, a function given to `rospy.on_shutdown()` may take as long too on `SIGTERM`: the 3 s begin once it has
returned. Ctrl-C is your program's own to handle, as it was.

## What it never does

- **It never compresses a picture harder than you chose.** As they are, the default, or as keyframes, a picture goes at
  the quality you chose however slow the connection, and you are told once, with its numbers. `pictures="auto"`
  lowers quality only for pictures sent without a `Video` wrapper, and never below QP 28.
- **It never hands back an answer to a picture more than 5 s old.** With `connect(observe=)`, the age is counted from
  the moment `act()` read the robot, on the robot's own clock, and `act()` gives your loop back its control at most
  about 5 s after it began, a wait for the call before it counted in: it waits no longer for the answer, and one that
  comes after is handed to no act. For a robot that can hurt someone or break something by moving on an old picture -
  one that moves fast, or next to people - write how old is too old for it, `connect(..., max_observation_age_s=2.0)`:
  no act is answered from an observation older than that, with `observe=` or without, whatever took the time. A frame
  your own code kept before it handed it over is older by as long: check that there, as `newest_frame_user()` below
  does. And the picture goes on ageing while your robot plays the answer: play fewer steps of each where that matters.
  Without `observe=` and that number, sequence-ai bounds the waits for your policy and the time on your connection: a
  picture that a wait (a start, a line, a dropped network, a server with no room for more pictures) or its way up left
  more than 5 s old is never answered from, whether `act()` waited or your code did: in `wait_until_ready()`, by polling
  `ready()`, or by pausing after an `act()` that raised. So call `observe()` after the wait. A policy with
  `@sequence_ai.observe` still reads your robot's first observation, which waited in `observe()` itself for the policy to
  start, before the next one. The time your policy takes to answer is not in the 5 s, so leaving `observe=` out is no
  faster way to be safe, and neither is the time your own loop takes between `observe()` and `act()`. Either way `act()`
  raises `Unavailable`, details.reason `"waited"` - or `"network"` where it waited for a worker whose port this machine's
  network does not let it reach, said with the port and what to let through.
- **It never calls the function you give `connect(observe=)` on a thread of its own.** Only the thread that calls
  `act()` calls it, and with `connect(record=)` the one that calls `move()` too, one call at a time, so a camera or a
  motor bus that is not safe from two threads needs nothing more. A `move()` that records reads the robot itself: hold
  no lock around it that this function takes.
- **It never turns what that function raises into `Unavailable`.** It is raised as it is: a loop that acts again at an
  `Unavailable` would try a broken camera forever.
- **It never answers an act from an observation your loop handed over after `act()` read the robot**, from another
  thread, but in the moment between that read and the act reaching its worker: a few milliseconds where the
  connection keeps up. The act is pinned to what it read, and where the call before it still runs, it reads the robot
  only once that call has ended, so what another thread hands over while it waits is older than its read. Without
  `connect(observe=)` there is no read to pin an act to.
- **It never sends anything of an episode that has ended, but that it ended.** Where `end_episode()` comes while
  another thread is in `act()`, an act not sent by then raises `Unavailable` (details.reason `"episode_ended"`), and a
  loop that asks again on one goes on with its next episode; one its worker has is answered first. An observation being
  made as its episode ends goes nowhere. Where your network was out as an episode ended, your worker hears of it once
  the network is back, before anything of the next episode.
- **It never makes `observe()` wait for the platform once your robot is connected.** Called on a camera's own thread
  while an act waits for the platform, it returns at once. Your policy is sent the picture, or, while the robot moves to
  another worker, gets it with the next `act()`.
- **It never sends an act ahead of the observations it is answered from.** On the robot's stream an act goes once the
  last observation of its episode before it is written whole: its worker waits for them 3 s at most, and on a slow line
  an act that went ahead of them was refused and its observations sent again.
- **It never takes back a step your policy computed.** An answer it does not hand back, too old or no longer waited
  for, was computed all the same: a policy that keeps state between steps (a recurrent one, or one that keeps a chunk
  of rows of its own) has moved on by that step, so an answer not handed back is not as if it was never asked.
- **It never changes a step, and never writes one on its own.** `move()` hands the function you gave `connect(move=)`
  the very step it was given, once, on the thread that called it: no thread of its own, no timer, no value clipped or
  smoothed. A step it refuses is replaced by nothing: a motor holding position stays at the last target written to it,
  and one driven by velocity keeps going, so stop it in your own `except`.
- **It never tries a write again.** What your function raises is raised as it is, and `move()` writes nothing more
  until `reset(at)`: where the motors went is not known.
- **It never stops your robot.** What it holds to is no answer to a picture more than 5 s old, not a robot that stops:
  an arm driven by velocities or torques keeps its last command when no new one comes, so stop it in your own
  `except` or give the robot a watchdog that stops it when its commands stop.

## When it tells you something

- `connect()`'s wait: a line every 30 s, as above.
- A connection that does not keep up with your cameras: once, after a few seconds of it - not for a stall, not for
  answers that come back late, not while a worker comes up - with what each picture comes to, how many a second, what
  the connection carried, and which of auto's levels would keep up. When recent acts have answered, the warning gives
  the median and 90th percentile age of their observations when the answers arrived - of fewer than ten, the median
  and the oldest.
- The function you gave `connect(observe=)` hands back the same picture twice in a row, byte for byte: a camera that is
  stuck, or one that hands back a frame it kept. Said once.
- One of your robot's cameras is stuck while the others go on: its picture the same, byte for byte, for 3 s while the
  robot moves and another camera hands new ones. It is named as your code names it, with what to look at. Said once a
  camera, and once more as it goes on again. The robot is told, not stopped, and `act()` answers as before. No two frames
  of a real camera are the same, so nothing is said of a camera in a simulator or a recording whose view stands still, of
  a picture made by hand in place of a camera, nor of an observation with no joint positions, or other numbers, that show
  the robot moves.
- A loop whose own `observe()`, right before `act()`, hands over the very observation that `act()` then reads itself
  (`connect(observe=)`): the policy is sent that step twice. Said once, at the fourth such act in a row, each with new
  joint positions or other numbers beside its pictures. Nothing is said where the two reads differ, as with a camera
  that makes a new picture for each, nor of a loop that waits for none of its steps, as a fast simulator's or one that
  has fallen behind: an `observe()` of the step that `act()` reads is one too many there as well. A loop that calls
  `observe()` at the steps between two acts, for a policy that reads every one, is told nothing.
- The step that stops `move()` - refused, or its write raised - in the log `sequence_ai.move` at WARNING, once until
  `reset(at)`: each `move()` refused while it stays stopped, and each step it writes, at DEBUG. `stats()["steps"]`
  counts them and keeps the last of each. Both stay on the robot.

## Reading the robot on a thread of your own

An arm whose motors and sensors share one bus (Dynamixel, Feetech) is read on the thread that drives it. There, a
thread of your own reads the robot, keeps the newest frame with when it was made, and hands it to `act()` while it is
new:

```python
import threading
import time

import sequence_ai

newest_user = {"frame": None, "at": 0.0}
lock_user = threading.Lock()


def read_on_its_bus_user():
    """Your thread: the robot read where its bus is driven, the newest frame kept with when it was made."""
    while True:
        frame_user = read_sensors_user()
        with lock_user:
            newest_user["frame"], newest_user["at"] = frame_user, time.monotonic()


def newest_frame_user():
    """What act() reads: the newest frame, never one your thread has stopped making."""
    with lock_user:
        frame_user, at_user = newest_user["frame"], newest_user["at"]
    if frame_user is None or time.monotonic() - at_user > 0.2:
        raise RuntimeError("the robot's reading thread has not made a frame in 0.2 s")
    return frame_user


threading.Thread(target=read_on_its_bus_user, daemon=True).start()
policy_user = sequence_ai.connect("http://YOUR_GPU:8000", token="...", observe=newest_frame_user)
```

`newest_frame_user()` raises rather than hand over an old frame, and `act()` raises what it raises as it is.

## The tests that hold each line

sequence-ai's own tests, each named after what it holds:

- `connect()`'s wait: `test_page_connect_waits_600_s_at_most_for_its_policy_saying_how_long_every_30_s`,
  `test_page_connect_goes_on_past_600_s_for_a_start_that_gets_nearer`,
  `test_page_connect_goes_on_for_a_start_that_reaches_its_last_stage`,
  `test_page_connect_gives_a_start_up_once_it_gets_no_nearer`,
  `test_page_connect_waits_1800_s_at_most_however_near_its_start_gets`,
  `test_page_a_bound_of_the_robots_own_ends_connects_wait_whatever_is_left`,
  `test_page_connect_waits_unless_told_wait_false_and_ctrl_c_ends_the_wait_with_the_connection_closed`,
  `test_page_connects_600_s_is_the_platforms_own_wait_for_a_start`
- Reading the robot: `test_page_each_act_reads_the_robot_again_at_most_once`,
  `test_page_observe_is_called_on_the_thread_that_calls_act_and_never_on_another`,
  `test_page_what_observe_raises_is_raised_as_it_is_never_as_unavailable`,
  `test_page_the_act_is_answered_from_what_it_read_never_from_one_the_loop_handed_over_after_it`,
  `test_page_an_act_reads_the_robot_only_once_the_call_before_it_has_ended_and_is_answered_from_that_read`
- The call before it: `test_page_an_act_whose_call_before_it_runs_past_its_5_s_reads_nothing_asks_nothing_and_says_so`,
  `test_page_an_acts_wait_for_the_call_before_it_and_for_its_answer_share_one_5_s`
- An answer to an old picture: `test_page_never_an_answer_to_a_picture_over_5_s_old_with_observe`,
  `test_page_never_an_answer_to_a_picture_over_5_s_old_without_observe_and_the_error_says_how_to_read_again`,
  `test_page_with_observe_act_waits_for_its_answer_no_longer_than_its_picture_is_5_s_old`,
  `test_page_after_a_wait_act_reads_the_robot_again_and_its_5_s_count_from_that_read`,
  `test_page_an_answer_given_up_on_is_handed_to_no_act`, `test_page_without_observe_a_policys_own_time_is_not_in_the_5_s`,
  `test_a_short_cut_checks_the_age_it_left_but_the_robots_own_delay_alone_is_allowed`,
  `test_a_worker_change_checks_the_pictures_age_before_replaying_the_act`,
  `test_observe_reads_again_even_after_a_short_worker_change`,
  `test_observe_waits_for_a_cold_worker_before_it_reads_the_robot`
- An answer to a picture older than your robot allows:
  `test_page_no_act_is_answered_from_an_observation_older_than_the_robot_allows`,
  `test_a_policy_that_takes_longer_is_said_to`, `test_an_answer_that_comes_in_the_moment_between_is_held_to_it_too`,
  `test_it_only_ever_stops_sooner`
- A step not handed back: `test_page_an_answer_not_handed_back_was_computed_all_the_same`
- Your robot is yours to stop:
  `test_page_at_its_limit_act_hands_back_nothing_and_an_arm_on_velocities_keeps_its_last_command_till_your_except`
- Sending a step: `test_a_step_within_its_limits_is_written_once_as_it_was_handed_and_move_hands_back_what_the_write_returned`,
  `test_nan_or_inf_is_never_written_with_or_without_limits`,
  `test_after_a_refusal_every_move_is_refused_until_reset_and_the_next_step_is_measured_from_reset`,
  `test_what_the_write_raises_is_raised_as_it_is_never_tried_again_and_nothing_is_written_till_reset`,
  `test_two_threads_moving_at_once_are_written_one_at_a_time_each_on_its_own_thread`,
  `test_a_key_that_holds_no_number_goes_as_it_is`,
  `test_what_was_moved_and_refused_is_kept_on_the_robot_alone_in_stats_and_its_log`,
  `test_the_step_that_stops_move_is_a_warning_and_each_move_while_stopped_a_debug_line_till_reset`
- Recording: `test_each_step_is_a_frame_of_what_the_robot_saw_before_it_and_the_step_its_motors_took`,
  `test_the_steps_between_episodes_are_moved_and_are_no_episode_of_a_dataset_that_trains`,
  `test_the_robot_is_never_read_by_two_threads_at_once`,
  `test_the_motors_never_wait_for_a_disk_that_stands_still_and_the_episode_it_held_up_is_not_kept`,
  `test_what_waits_to_be_written_is_held_to_a_size`
- Waits once the robot runs: `test_page_once_the_robot_runs_an_act_waits_30_s_at_most`,
  `test_page_an_act_names_the_shorter_startup_timeout_s`,
  `test_page_an_acts_tries_make_its_connection_again_at_most_10_times_in_any_60_s`,
  `test_page_the_eleventh_worker_drop_names_the_reconnect_limit`
- Back to the same worker: `test_red_a_line_silent_for_a_second_stops_a_robot_no_longer_whatever_the_platform_does`,
  `test_red_a_line_silent_for_longer_than_an_act_waits_is_gone_back_to_by_the_next`,
  `test_red_a_worker_that_opens_and_answers_nothing_is_left_to_the_platform`,
  `test_with_a_standby_the_act_goes_there_at_once_and_its_worker_is_not_dialed`,
  `test_red_a_robot_whose_own_line_stands_still_stays_though_it_has_a_standby`,
  `test_a_worker_whose_machine_goes_with_a_picture_half_up_is_left_for_the_standby_as_soon_as_ever`,
  `test_red_a_standby_that_is_connected_and_says_nothing_is_not_gone_to`
- The platform asked as `observe()` refuses:
  `test_red_a_loop_that_acts_on_no_refused_observation_is_connected_again`,
  `test_red_acts_that_raise_with_each_refusal_keep_no_robot_from_the_worker_that_started_meanwhile`,
  `test_a_robot_that_makes_no_act_stays_on_its_worker_till_the_platform_names_another`,
  `test_a_robot_refused_while_nothing_is_reached_connects_no_oftener_for_it`
- Asking the platform through an outage: `test_red_asked_while_the_network_is_out_it_is_answered_soon_after`,
  `test_red_an_answer_lost_with_the_network_is_asked_for_again`,
  `test_with_the_network_there_it_is_asked_once_at_once_on_the_connection_kept_open`
- A connection that went silent:
  `test_red_a_robot_that_only_observes_is_on_a_good_connection_of_its_own_server_before_it_acts`,
  `test_red_an_act_on_a_dead_connection_waits_no_longer_than_it_takes_to_open_another`,
  `test_a_network_that_stays_out_is_dialed_once_a_second_and_leaves_no_thread_once_the_robot_is_closed`,
  `test_a_server_that_does_nothing_else_for_6_s_keeps_its_robot_s_connection`,
  `test_a_large_observation_on_a_slow_line_keeps_its_connection_and_goes_up_once`,
  `test_red_a_line_whose_answers_come_later_and_later_keeps_its_connection`,
  `test_on_a_line_of_a_few_kb_a_second_no_other_connection_is_made_and_nothing_goes_twice`,
  `test_red_an_act_whose_picture_was_lost_in_a_relay_is_answered_on_another_connection`,
  `test_a_relay_that_only_goes_slowly_keeps_its_robot_and_each_picture_goes_up_once`
- An act whose connection stands still:
  `test_red_a_line_that_stands_still_has_its_worker_dialed_beside_it_unasked`,
  `test_a_line_stands_still_once_it_passes_nothing_on_for_half_as_long_again_as_it_took_before`,
  `test_red_a_line_far_away_stands_still_no_sooner_than_two_round_trips`,
  `test_red_a_line_that_goes_on_while_the_act_goes_up_another_brings_it_first`,
  `test_a_request_on_two_streams_is_ended_once_by_the_first_answer`,
  `test_red_an_act_its_worker_answered_on_a_line_that_brings_nothing_down_goes_again_without_its_picture`,
  `test_red_a_picture_on_its_way_up_a_line_that_slowed_down_goes_up_once`,
  `test_red_a_line_that_dies_while_its_worker_runs_the_act_is_left_before_it_ends`,
  `test_red_a_line_that_dies_under_a_connections_first_acts_is_left_as_soon`,
  `test_red_an_act_goes_on_to_another_connection_each_time_both_of_its_died`,
  `test_red_a_picture_goes_on_from_where_its_line_stood_still`,
  `test_red_a_line_that_slows_down_as_a_picture_begins_to_go_up_brings_it_once`,
  `test_red_a_worker_that_an_act_stays_with_is_dialed_as_often_as_one_given_up_on`,
  `test_red_a_robot_stays_on_its_line_for_as_long_as_the_platform_names_no_other_worker`,
  `test_a_machine_that_goes_with_a_picture_half_up_is_left_as_soon_as_the_platform_names_another`,
  `test_red_an_act_that_went_up_one_of_two_lines_goes_up_the_other_once_that_one_died`,
  `test_red_a_picture_a_proxy_brings_slowly_goes_on_to_a_quicker_connection_in_time`,
  `test_red_a_sign_of_a_slow_connection_does_not_end_the_quicker_one_beside_it`
- One that a proxy brings on too slowly:
  `test_red_a_robot_whose_pictures_take_a_second_anyway_leaves_a_connection_that_a_proxy_slowed_down`,
  `test_red_a_robot_whose_line_itself_slowed_down_stays_on_its_connection`,
  `test_red_a_long_picture_whose_line_stood_still_behind_a_proxy_goes_up_once`
- An act whose episode is lost on its worker: `test_red_what_is_on_its_way_of_the_episode_it_lost_holds_up_no_act`
- A robot that only observes: `test_red_after_its_line_was_silent_its_observations_go_up_again_and_its_act_is_answered`,
  `test_red_past_what_a_worker_keeps_of_an_episode_none_is_left_out_on_a_line_that_is_fine`,
  `test_red_what_it_keeps_of_the_pictures_it_sent_has_a_bound_and_none_of_it_is_missed`
- While the platform does not answer: `test_red_a_lease_that_comes_due_holds_no_act_while_the_platform_is_busy`,
  `test_red_a_platform_that_holds_every_connect_12_s_holds_no_act`,
  `test_red_a_robot_the_platform_never_answers_acts_on_only_so_long`
- An episode that has ended: `test_ended_as_act_reads_the_robot_the_act_is_never_sent_and_says_why`,
  `test_ended_as_its_act_goes_nothing_of_it_begins_the_episode_again`,
  `test_an_act_its_worker_has_is_answered_and_the_episode_ends_after_it`,
  `test_an_observation_in_the_making_as_its_episode_ends_goes_nowhere`,
  `test_an_act_that_waited_for_the_line_goes_nowhere_once_its_episode_ended`,
  `test_the_end_is_heard_though_the_line_was_out_longer_than_it_is_waited_for`,
  `test_an_end_heard_late_ends_no_other_episode_though_the_robot_named_it_the_same`
- `observe()` while an act waits for the platform: `test_red_a_camera_goes_on_while_an_act_waits_for_its_lease`,
  `test_red_a_camera_goes_on_while_the_robot_is_moved`,
  `test_red_a_camera_goes_on_while_the_next_worker_has_yet_to_say_it_reads_the_episode_back`
- A port its network stopped: `test_red_a_port_stopped_is_tried_again_ever_less_often_and_one_try_at_a_time`,
  `test_red_a_network_of_443_alone_stays_one_and_no_act_waits_for_a_try`
- An act behind observations that are not up yet:
  `test_red_an_act_behind_seconds_of_observations_says_in_seconds_that_no_answer_came`,
  `test_red_so_does_one_whose_worker_says_that_the_observations_before_it_did_not_come`,
  `test_red_where_observe_refused_each_since_an_act_says_that_and_blames_neither_its_robot_nor_its_policy`,
  `test_red_no_act_moves_by_a_picture_its_line_made_too_old_though_its_acts_take_so_long_as_a_rule`,
  `test_an_act_whose_line_takes_nearly_as_long_as_a_picture_may_be_old_is_answered_each_time`
- An act behind its observations: `test_red_an_act_waits_till_the_observation_it_follows_is_written_whole`,
  `test_red_on_a_slow_line_the_acts_first_piece_comes_after_the_last_of_its_observation`,
  `test_an_act_goes_behind_the_observation_its_connection_is_making_ready_to_go`
- Pictures: `test_never_lowers_picture_quality_without_auto`,
  `test_never_lowers_picture_quality_without_auto_keyframes_neither`, `test_auto_floor_is_qp_28_and_said_there`,
  `test_auto_back_to_pictures_as_they_are_only_as_an_episode_begins`, `test_upload_keeps_only_the_newest_frame_waiting`
- A policy sent every observation: `test_every_frame_backlog_refused_at_5_s_not_before`,
  `test_red_a_network_out_for_longer_than_its_server_keeps_loses_none_that_was_taken`,
  `test_every_frame_backlog_not_refused_before_the_line_is_measured`,
  `test_red_an_every_frame_policys_observation_is_refused_where_what_waits_would_take_past_5_s`, and on a real line of
  60 KB/s `test_red_an_every_frame_policys_observation_is_refused_once_what_waits_would_take_past_5_s_at_the_measured_rate`,
  `test_an_every_frame_policys_burst_is_never_refused_while_nothing_of_the_line_is_measured`,
  `test_a_policy_that_reads_each_acts_newest_alone_is_never_refused_for_what_waits_on_the_same_line`; once your robot
  went on after a refusal, with `max_observation_age_s` and without,
  `test_red_its_acts_are_answered_on_a_line_half_as_fast_as_its_camera`,
  `test_red_an_act_asked_for_as_the_newest_was_refused_goes_on_the_next_one_taken`,
  `test_a_loop_that_observes_between_its_acts_is_refused_none`; as its worker comes up,
  `test_red_what_waits_is_bounded_before_its_first_act_is_answered`,
  `test_none_is_refused_for_a_worker_that_is_slow_to_read_as_it_starts`,
  `test_red_its_first_act_is_answered_soon_on_a_line_that_carries_less_than_its_camera_makes`
- An episode no act of which was answered yet, on another worker: `test_red_it_goes_whole_to_the_next_worker`,
  `test_red_it_waits_whole_for_a_worker_that_starts`,
  `test_red_what_is_left_out_of_one_that_is_more_than_is_kept_is_said`,
  `test_one_with_an_act_answered_begins_there_with_its_newest`
- A first observation that waited for its policy to start:
  `test_red_the_one_it_waited_with_is_read_with_each_made_since`,
  `test_red_no_act_goes_on_one_that_waited_however_the_threads_meet`,
  `test_a_policy_that_reads_the_newest_alone_is_sent_none_a_wait_left_old`
- A robot that acts first once its network is back: `test_red_it_acts_at_once_from_the_newest`,
  `test_a_shorter_outage_is_caught_up_with`, `test_on_a_connection_that_is_only_slow_no_episode_begins_anew`,
  `test_red_observe_refuses_nothing_while_the_network_is_out`
- One camera of several that is stuck: `test_red_one_camera_of_three_that_is_stuck_is_said_by_its_name_a_few_seconds_on`,
  `test_red_it_is_said_once_more_as_it_goes_on_again_and_then_no_more`, `test_red_a_robots_loop_says_it`,
  `test_red_a_robots_loop_goes_on_whatever_its_own_code_raises_as_its_cameras_are_looked_at`,
  `test_nothing_of_a_simulators_camera_whose_view_the_arm_has_left`,
  `test_nothing_of_the_wrist_of_a_simulators_arm_that_stands_still_as_the_other_works`,
  `test_nothing_of_a_picture_made_by_hand_in_place_of_a_camera`,
  `test_nothing_where_the_robot_hands_over_no_number_to_tell_its_moves_by`
- `on_stale` uses the policy’s timing: `test_on_stale_is_called_by_the_watchers_own_thread_with_no_act_or_check`
- A program told to stop: `test_red_a_ros_2_program_told_to_stop_ends_by_itself_and_stops_its_arm`,
  `test_a_ros_1_program_told_to_stop_ends_by_itself_and_stops_its_arm`,
  `test_one_that_does_not_look_is_ended_3_s_after`,
  `test_an_arm_brought_home_as_rospy_shuts_down_gets_there`,
  `test_red_one_ros_has_the_signal_of_goes_on_and_is_told_so_once`,
  `test_red_a_program_that_waits_for_its_policy_to_start_is_let_out`,
  `test_a_program_without_ros_ends_at_once`,
  `test_a_program_that_takes_the_signal_itself_has_its_own_time`,
  `test_a_containers_first_process_that_heard_of_it_otherwise_ends_by_itself`,
  `test_red_a_process_forked_from_one_ends_at_once_and_the_other_goes_on`
- The seat of a program that died: `test_red_the_seat_of_a_program_that_died_goes_back_before_the_next_one_asks`,
  `test_two_programs_at_once_each_keep_their_own_seat_and_give_back_their_own`, `test_a_file_of_another_machines_asks_nothing`,
  `test_red_a_copy_of_the_file_of_a_program_still_at_work_gives_nothing_back`,
  `test_a_platform_that_does_not_answer_holds_the_next_program_up_for_a_bounded_time`
- What your cameras see, kept once: `test_red_the_first_observation_has_its_person_look_and_says_which_camera_is_which`,
  `test_nothing_is_said_of_one_camera`, `test_where_it_cannot_be_made_or_kept_nothing_is_said_or_raised`,
  `test_the_robot_waits_for_none_of_it_and_may_write_its_next_frame_over_the_first`
- A `connect()` that failed: `test_connect_raises_with_its_report_on_its_way_which_the_programs_exit_waits_for`
- What you are told: `test_page_a_camera_that_hands_the_same_picture_twice_is_said_once`,
  `test_page_an_observation_handed_over_right_before_the_act_that_reads_it_too_is_said_once`,
  `test_page_a_loop_that_hands_each_step_over_once_is_told_nothing`,
  `test_slow_upload_warning_reports_the_measured_median_observation_age`,
  `test_warning_said_once_with_its_numbers`, `test_warning_not_said_for_a_stall`,
  `test_warning_not_said_while_its_worker_comes_up`

## See also

- [What is on by default, and how do I turn each part off?](what-is-on-by-default.md)
- [Quickstart](quickstart.md)
