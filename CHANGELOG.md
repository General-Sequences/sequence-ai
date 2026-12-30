# Changelog

What changed in each release of SequenceLink's package, `sequence-ai`, newest first. It starts at 0.34.10. The same notes are public at
https://generalsequences.com/docs/changelog/.

## 0.87.0 — 2026-12-29

Before an arm moves, `sequence run` says where your table is unlike your recordings.

### Added

- `sequence train --learning-rate`, and `train(learning_rate=...)`, set a training's learning rate.
- `sequence volume put` joins a dataset's many small files before it uploads them, so 500 episodes and more train.

### Fixed

- `pip install 'sequence-ai[data]'` installs on Python 3.15, where it stopped at h5py.

### Upgrading

Upgrade your server and your robots in any order, one at a time: 0.86 and 0.87 work with each other.

After an error your robot moves only by a picture of the last second. Until now it could make one more move by an older one.

Once what you owe is paid, a robot that stopped for it moves again by itself. With `sequence run` it waits for you to
press Enter.

On a connection slower than its cameras, a robot whose policy reads every observation (`@sequence_ai.observe`) is now
answered every second or two, where a camera has a thread of its own that goes on after `observe()` refused a picture.

Where your connection takes more than 5 s to carry a picture, an act that goes on it now raises `Unavailable`, where some
were answered. If your robot may move by an older picture, say how old with `connect(max_observation_age_s=)`.

With `sequence run`, a Universal Robots arm that pressed on somebody never goes back towards them.

The first time your robot hands a policy two cameras or more, what each sees is kept as one picture on its disk. A line says
where, for you to check which is which.

`sequence data convert` stopped as it ended and run again counts every episode. It could count fewer than it had made.

To read recordings in HDF5, use Python 3.14 or older: h5py is not out for 3.15 yet.

## 0.86.0 — 2026-12-29

Train on recordings of your own robot arm: the policy keeps your joints, cameras and frame rate as you recorded them, and
answers in your arm's own moves.

### Added

- `sequence data show` points out wrist cameras that look swapped and actions recorded a frame late, and says what to do.

### Fixed

- The program that `sequence run` writes for another robot moves on while it waits for the next answer, where it stood still.

### Upgrading

Upgrade your server and your robots in any order, one at a time: 0.85 and 0.86 work with each other.

`sequence deploy` installs what your project's exported lock or pinned requirements name, so NumPy and PyTorch are the ones
on your computer. Your next deploy may install other versions than your last one did.

Where an arm stands still between answers on a slow connection, have it ask for the next one sooner, once your robot's
computer has 0.86: `sequence policy set my_act action_chunk_replan_at=75`, or 25 for a SmolVLA.

With `sequence run`, what an SO-101 lets go of beside the bowl no longer counts as done, and one you stop with something in
its hand goes on from there.

A training on two cameras you swapped with `--camera` says as it starts by which name your robot must send each: the new
one, to a policy with `use_robot_io` too, where 0.83 to 0.85 had it keep the dataset's. One you trained before runs as it
did.

An arm's `recorded(row)` takes a number by its joint's name, `row["action"]["left_waist"]`, where a dataset has the names in
a list in a list, `[["left_waist", ...]]`, as many ALOHA datasets do, or each with its place. Until now it was refused.

## 0.85.0 — 2026-12-29

With `sequence run`, an SO-101 goes on from one object to the next by itself, and once done or stuck it lies down, stops the
billing and mails you how many it did and what it cost.

### Added

- `sequence run` moves a UR3e, UR5e, UR10e or UR16e too, with the same one line
  ([the steps](https://generalsequences.com/docs/run/arm/#ur)).
- `sequence deploy my_smolvla --weights hf://org/smolvla_my_task --gpu L4` deploys a SmolVLA that LeRobot trained
  ([the steps](https://generalsequences.com/docs/lerobot/)).

### Fixed

- `Batcher` runs a model object whose `__call__` is an `async def`, thanks to hudengfenglai ([#6](https://github.com/General-Sequences/sequence-ai/pull/6)).

### Upgrading

Upgrade your server and your robots in any order, one at a time: 0.84 and 0.85 work with each other.

`sequence run` from before 0.85 goes on, and costs, until you press a key: upgrade it on the computer your arm is on.

`sequence deploy --weights hf://<yours>` refused a policy you trained with LeRobot, saying that its numbers are outside its
folder. Upgrade on the computer you deploy from, and run it again.

If an SO-100, a Koch or a Z1 of yours is driven by a robot-use agent, run `sequence arm pull so100`, or `koch` or `z1`, on its
computer: it then grips where its fingers meet.

Where your policy closes the gripper with a NumPy number, an official arm now closes it, also in your own copy.

Without `startup_timeout_s`, `connect()` now waits on past 10 minutes, 30 at most, while a policy's start gets nearer, and
says about how many minutes are left. `startup_timeout_s=600` stops at 10 as before.

What `connect(record=)` records now trains together with the recordings your policy learned from where a joint starts over
after a full turn too.

An `extra` that is only the name of an optional group of your own project, as in `extra=["mujoco"]`, is now stopped before
anything is uploaded. Write `".[mujoco]"` for the group, or `"mujoco>=0"` for the package of that name.

A recording with a depth camera trains on all the rest: its depth is not read, and `sequence train` says so.

## 0.84.0 — 2026-12-28

Where your robot misses, `sequence run` says what to do next: show it the job there or record more, press Train again,
and the same line offers the newer policy.

### Added

- After each try, `sequence run` asks whether your policy did its job, and where it missed, you show it there with the
  arm you recorded with.
- `sequence deploy my_act --weights hf://org/act_my_task --gpu auto` deploys an ACT that `lerobot-train` trained, from Hugging Face or its folder ([the steps](https://generalsequences.com/docs/lerobot/)).

### Fixed

- A robot is back at work sooner when its network stops for seconds or its machine goes away.

### Upgrading

Upgrade your server and your robots in any order, one at a time: 0.83 and 0.84 work with each other.

`sequence run` keeps what its cameras saw on that computer, to train on with your recordings. `--no-record` keeps none.
Once your policy was trained again, it asks which one to run, and one key goes back to the one before.
As it takes the arm back, the gripper stays closed on what it holds. Once there, it says which key opens it.

## 0.83.0 — 2026-12-27

One command drives your SO-101 with the policy you trained, and a robot is back at work sooner after its network or server went down.

### Added

- `sequence run <policy>` moves your SO-100 or SO-101 once you press Enter, stops it at any key, and writes a program to complete for another robot ([the steps](https://generalsequences.com/docs/run/arm/)).
- Your own training is handed actions relative to the observation (`@sequence_ai.stats`), several observations in a row (`@sequence_ai.loss(observation_chunk_len=)`) and your dataset's own action column (`action_column=`).
- `connect(catch_up=False)` lets a robot whose policy reads every observation (one with `@sequence_ai.observe`) act on its newest at once when its network is back, in a new episode.

### Upgrading

Upgrade your server and your robots in any order, one at a time: 0.82 and 0.83 work with each other. A robot whose loop
keeps asking goes on by itself once its server is up again.

If your robot's loop stops after a number of errors in a row, have it count the seconds with no answer instead, as the
quickstart's does. More errors come in the same time now, for two reasons.

On a server of your own, where the server or the network goes silent, `act()` raises after about 5 s and from then on
about every second, where it took 5 s each time before. Five errors in a row are 9 s now, not 25.

After an act that raised, on the platform too, your robot moves on no picture that turned 1 s old as it waited for its
connection. Where your loop calls `observe()` itself, one more act may raise for it.

`sequence serve` may have room for fewer robots than before, where the frames your policy reads (`@sequence_ai.observe`)
or batches that take uneven times, such as GR00T's, would keep the others waiting. To know before you upgrade, start
this version once on the same GPU with no robot connected: its log says `seats about 10 robots`, and smaller or fewer
frames make room for more.

A robot that is acting keeps its place; one that is silent for some seconds may lose it to another. With none free,
`connect()` waits for one, 10 minutes at most, and then raises `Unavailable` as `act()` does, which says why.

On the platform, where your cameras make more than your connection carries, `observe()` of a policy that reads every
observation raises `Unavailable`, `details.reason` `"backlog"`, sooner than it did. Catch it where your camera's thread
observes: a thread that does not catch it ends.

`sequence-ai` installs in one environment with Roboflow's `inference` on Python 3.10 too: run
`pip install -U sequence-ai inference`.

Where one of your robot's cameras is stuck, its picture the same for 3 s as the robot moves and another camera goes on, a
warning in your program names it. `act()` answers as before.

`sequence serve` runs your policy's code on the program's main thread, as the platform does, so what its constructor
sets for its thread, such as `torch.set_default_device()`, holds as it answers. `sequence_ai.engine.serve.serve()` calls
your function on the thread that calls it too, not on one of its own.

A PyTorch policy that keeps its last few observations in a queue, as diffusion policies do, answers the same with its
speed-ups (CUDA graphs) on as with them off. Deploy it again, or upgrade where you serve it, to have this.

`docker stop` and systemd run your policy's `@sequence_ai.shutdown` too, and `sequence serve` ends within 9 s of either,
done or not. Your shutdown function runs after the act under way, which gets a `KeyboardInterrupt` where it goes on for
2 s more; a second Ctrl-C ends the program without it.

`sequence_ai.robot_description()` says what each link of your robot looks like, as `"shapes"`, from the STL and OBJ
meshes your URDF names.

For a robot-use agent to keep an arm of your own off itself and off what is around it, have the arm's STL or OBJ meshes
beside its URDF, or where its `package://` paths lead. Your code stays as it is.

A policy trained on frames that say no task learns them with no instruction, where it learned the word `unspecified`. An
arm's `recorded(row)` finds `""` in `row["task"]` for them.

`connect(record=)` also keeps an instruction that your robot first gets after its first step. A recording made before
does not hold it: record it again.

On the platform, an observation that your robot sends before its policy is up, as after `connect(wait=False)`, always
reaches a policy that reads every observation, and so does a task said in it alone.

After its network stood still or was out, your robot acts again sooner, also where a proxy on the way lost its connection
or your server was started again meanwhile. With `connect(lines=)`, an act whose line dies goes up the other within
seconds.

This one needs your server and your robot both at 0.83: where the server is started again in the middle of an episode,
your robot acts again within about 2 s of its policy being up, however long that takes to load. With `connect(lines=)`
nothing changes.

On the platform, where your robot's worker is gone in the middle of an episode, a policy that reads every observation
carries on at the next one from its `episode.state` as last saved.

On the platform, an act that got no answer says why where your robot's connection has ended: a new version is live, the
policy was stopped, or your credit is used up.

On a slow connection, `pictures="auto"` no longer compresses your cameras more than it needs to where your robot sends
the same large text or array with every observation, such as its description.

On a worker that starts after this release, your robot sends 5 to 16 KB less with each observation where its arm puts its
URDF into them, as the platform's arms do. Your policy is handed the whole of it each time, as before.

On such a worker, a robot whose observations hold a depth map, a point cloud or a window of frames no longer loses its
episode where it sends more than the worker has room for.

`sequence data show` points out the episodes in which a joint's reading never changes while its action does, and those
that do not say what the robot was asked to do.

A policy trained on a dataset of fewer frames a second than its videos, such as 10 beside 30, learns each frame from the
picture nearest to it, where it learned from one taken 33 ms before.

`sequence train --task "fold the towel"` has the policy learn every episode as that instruction, in place of what the
dataset says.

On the platform, `sequence train --budget 20` trains for as many steps as $20 pays for, and `--online` deploys what the
policy learned by itself. With `--dry-run` added, it says about how long all of that takes and what it costs, and begins
nothing.

`window.Warm` has no `check_in()` any more: it pings every `every_s` that nothing was sent.

## 0.82.0 — 2026-12-25

You can write a training loop of your own, a robot's program with ROS in it stops its arm itself when told to stop, and an act whose network breaks is answered sooner.

### Added

- A training loop of your own steps by your `@sequence_ai.step`, hands your loss dataset columns by name, and uploads with `sequence_ai.volume_put()`, as [`examples/training_loop/loop.py`](https://github.com/General-Sequences/sequence-ai/blob/main/examples/training_loop/loop.py) shows.

### Fixed

- While your arm moves, `policy.stats()` gives the last cost it heard, or none yet: called right after `end_episode()`, it waits for what the episode cost.
- A denoiser given its time as `times[:, step]` or `t.expand(batch)` gets a CUDA graph where it acts for one robot too, where its capture failed before.

### Upgrading

A robot's program with ROS 2 in it ends by itself when `SIGTERM` or `SIGHUP` tells it to stop, as systemd and
`docker stop` do: `rclpy.ok()` turns False, your loop ends, and what stops your arm runs. Since 0.36.6, `connect()` had
it ended on the spot, and nothing of yours ran. So does one with ROS 1 that calls `rospy.init_node()` after `connect()`,
by `rospy.is_shutdown()`. The program has 3 s: one still running then is ended, its slot given back. A loop that does
not look at `rclpy.ok()` moves the robot for up to 3 s after the signal now, where it stopped at once: look at it in
your loop. Where lowering your arm takes longer than that, take the signal yourself with `signal.signal()`: sequence-ai
leaves a handler of your own as it is. A program with no ROS in it ends at once, as before.

With ROS 1, a program told to stop while it observes no longer hangs where a function given to `rospy.on_shutdown()`
calls `act()`, as it did now and then. One that waits for its policy to start, in `connect()` or its first `act()`,
stops waiting with `Interrupted`, where it went on for up to 10 minutes. One whose loop never looks at
`rospy.is_shutdown()` is told so on stderr, 3 s after the signal.

A program that a container runs first, with no `--init`, ends when it is told to stop. It went on moving the robot
until `docker stop` killed it 10 s later.

A process that your program makes with `multiprocessing` ends by `terminate()` again. Once your program had called
`connect()`, one ended right after its `start()` could go on, and on Python 3.13 and later so could any that another
thread than the main one made.

A network that your constructor makes only where it is handed `training`, and that the training does not change, a
teacher, no longer keeps the trained policy from being served. It was refused as one trained from other weights. A policy
that trained before trains to the same weights: an argument of its loss with a default, `weight=1.0`, keeps it, though
your dataset has a column `weight`.

Two datasets whose robots sent a plain number, `{"gripper": 0.5}`, train together. They ended in an `AttributeError`.

Demonstrations train together with a recording whose robot sent no `task`, where your loss reads none. LeRobot's
datasets have one at each frame, and `sequence train` refused the two: "they differ in task (text and none)". A loss
that reads the task, `obs.get("task", "")` too, stops at its first step and says what your robot is to send. One that
only hands it on, to a model that reads none, trains as it is.

`sequence volume put` leaves out a folder's hidden files, any with a part of its path that starts with a dot, such as
`.env`, `.git/` or `.DS_Store`, and says which before anything is sent; `--hidden` uploads them too. What zarr keeps its
arrays by, `.zarray` and the like, and the `.metadata` of a sharded PyTorch checkpoint go up as before. Hidden files
that earlier versions uploaded are still in your volumes, and go up again with the folder until you delete them there:
`sequence volume files <name>` lists a volume's files, and `sequence volume rm <name> .env` deletes one, unless a
deployment's weights use the volume.

`sequence volume put` of a dataset over a checkpoint of the same name, or the other way round, says what it would replace
and asks before anything is sent. A script that means to needs `--yes`; without it the command now stops, and nothing is
sent. A new version of the same kind is never asked about.

On a slow network behind a modem or a router that takes a picture at once and carries it after, your robot's camera
pictures go up as small from the first as they do later. The first few could be up to 1.7 times that size.

On a Mac, `connect()` has macOS check the video library while your policy starts, not at your robot's first
`sequence_ai.Video` frame after an install.

Where a stop button or a watchdog, on a thread of its own, ends an episode while an act runs, the next episode's first act
is answered at once. About one such end in 60 held it for 3 s.

A loop that calls `policy.stats()` while it moves your arm with `act()` or `move()` was held up for up to a second on the
platform, and for up to 30 s with no network. `policy.stats()["cost_usd"]` is there at each step as before: it waits for
an episode's first number alone.

A script that prints what its run cost with `policy.stats().get("cost_usd")`, or writes down all of `policy.stats()`,
calls `policy.end_episode()` first: until then it is told the last cost the platform said, or none yet.

A loop that writes your motors itself, with neither `move()` nor `checked()`, is still held up by `policy.stats()` before
an episode's first `act()` and after `end_episode()`.

`sequence weights get <template>` downloads what `sequence serve` of that template reads: each of its weights, at the
version its class names. It said that six of the eleven templates with weights do not exist, and of `pi05-droid` and the
three MolmoAct2 ones it downloaded an older version, twice the size, that `sequence serve` does not read. A folder you
gave with `--dir` before gets the newer files beside the older ones: name a new folder, and delete that one, to keep one
copy. On stdout it prints the folder alone, the first time too: what it downloads is said on stderr, and there each of
several weights as `NAME=FOLDER`.

`sequence account` says your balance to the cent, rounded down, as the console, an error and our emails say it now: $0.09
for $0.0953. It said $0.10, and an error said $0.0953.

Ctrl-C ends `sequence weights get`, a `sequence serve` that is still downloading its weights and a `sequence train` its
dataset, at once. Each ran on until the files on their way were whole, minutes of a large model's. The next run goes on
from where it stopped. Of a download from Hugging Face it keeps the files that came whole, and downloads each one that
had not from its start.

`sequence arm init` writes your arm with `import sequence_ai`, as a policy is written. An arm that says `import seq`
works on as it is.

`sequence train --camera top=up` reads a camera that a dataset has under another name than your arm or your policy does:
its `up` as your `top`. Your code and the dataset stay as they are, and the training's log says which is read as which.

`sequence train` reads a dataset that says in words, in its `info.json`, what a camera of it is. It ended with a
`TypeError`.

`sequence train --gpu auto` picks the card for an official template as it is, or with only its steps changed: of the
cards that can be had now, the fastest of those that cost at most a fifth more than the cheapest. As it begins, the
command says which card that is, about how long the whole training takes and what it costs.

In a training's `log.jsonl`, `steps_s` leaves out the run's first five steps and the time its checkpoints take.
`data_share`, how much of its time it waits for its data, and `gib`, the most of its GPU's memory it held, are new.

`sequence train --gpu <card> --method full --steps 30000`, and `sequence_ai.train(..., method=, steps=)`, train a policy
another way than its code says: by `lora`, or `full` for all of its weights, and for the steps you name. `auto`, for
either, leaves it to the platform.

On an upload that slows down, the pictures before an act go up once, in half the time. Its worker, not answering in time,
was taken for gone, and they were sent again from their first byte.

A connection that passes none of an act on for 0.3 s has another opened beside it, and the act goes on by whichever
answers it first. So has one whose picture a proxy on the way took whole and then lost: it was 15 to 31 s till the robot
acted again, and is a few seconds. A camera that makes more than its network carries opens none.

An act whose worker's machine went without a word while it ran it waited for the answer as long as your deployment allows
one, 5 minutes by default. That worker is given up on within seconds: your robot goes on at once on the standby where your
deployment keeps one (`buffer_workers`), else on the worker the platform names, about a minute later.

Where `observe()`, on a thread of its own, takes your robot to another machine while an `act()` waits for the last one,
that `act()` goes on there. Since 0.81.0 it could raise `RuntimeError: Cannot send a request, as the client has been
closed.`, which ended a loop that waits for `Unavailable` alone.

A robot given a worker that nothing answers at, its first or one named in place of its last, goes on within seconds of
there being another: on the standby it is connected to where your deployment keeps one, else on the worker the platform
names. It stood for a minute or more first, dialing the one that was gone.

On a server of your own, a robot whose new connection broke too, right after a network drop, waited out that act and
those after it, 30 s each unless you set `timeout_s=`. It acts again about 5 s later, and four times as soon once a
network that was out for 20 s or more is back.

After a network that was out for 15 s, a robot whose policy reads every picture catches up in one go. While what it had
kept filled the line, its worker was taken for gone, and all of it went up again from the first picture.

An episode that ended while your network was out ends at your worker once the network is back, before anything of the
next episode, whose first `act()` is no longer 2 to 3 s late for it, as in 0.80.0 and 0.81.0. After a longer outage it
could stay open there for 5 minutes, holding a copy of your policy.

Where another machine takes over before the first `act()` of an episode is answered, a policy that reads every
observation gets each one your robot made of that episode, from the first. It got the newest alone, so a task your robot
said in its first observation was lost, and the arm moved without it. So it does where your robot could not reach the
first machines it was given, as on a network that lets out port 443 alone.

Where another takes over later in an episode, that policy begins there with what your robot made in the last half a
second: some 5 pictures of a 30 Hz camera where the platform names the next at once, and 0.81.0 left those out. Where
there is no other for some seconds, 0.81.0 sent it the last 5 s, and your arm stood still until those were up and read:
with two 640x480 cameras at 10 Hz, on a connection they half fill, it acts about 1 s after the next machine is there,
where it took 6. Observations so small that the last 5 s of them come to 64 KB or less all go, as before. A warning says
how many are left out, and which, as before. Where the platform first names the machine that just stopped once more, the
warning that the episode began anew is given again: 0.81.0 gave none.

Where a worker was started again on the same machine in the middle of an episode, that warning counts every observation
your robot made since it went, those after it was back too, as no policy read them. 0.81.0 counted some of them.

On a computer that runs programs of two accounts, the slot a crashed program held is given back as its own account's
next program connects, whichever connects first. It was held for 60 s where the other account's did.

The warning that another machine's policy did not read some of your robot's observations counts the newest too, where
that one was not read either: with no `act()` called meanwhile, or after a wait of over 5 s.

On a server of your own, an act whose policy takes longer than the act waits says that it is still running there, and
how to wait longer. Since 0.67.1 it said that no server answered at the address, while the server was up. A loop that
goes on at `details["reason"]` `"waited"` or `"network"` goes on as before. With `--token ""` the reason was
`"act_still_running"`, and is `"waited"` now.

An act that gives up on a server of your own that is away says why too: `details["reason"]` is `"network"` where nothing
answers at its address, and `"waited"` where it is still starting or has no seat. It gave no reason, so a loop that goes
on at those two alone, as the FAQ's did, ended your program there. It holds your arm and asks again now, for as long as
your loop lets it.

With `connect(max_observation_age_s=2.0)` and a policy that reads every observation, a robot whose camera makes more
than its connection carries acts again. 5 s of pictures waited to go up, each act behind them was refused as too old,
and it stood still. Once `observe()` has refused one and your camera's thread went on, about 1 s of them wait: on a
connection half as fast as the camera, 25 acts of 27 were answered in 40 s, where 2 of 17 were. The first time
on a connection it still stands still, for 4 to 10 s on one 1.5 to 3 times too slow, as `observe()` refuses the first
picture no sooner than before. Pictures you compress yourself, such as JPEGs, are not held to it. Without that number
nothing changes.

A robot whose camera runs on a thread of its own, on a connection that takes seconds for each picture, is told within
about 10 s that no answer it could move by will come: one act could wait a minute and a half for that. The error says
how much is not up yet, how fast it goes and what would keep up. A loop that observes between its acts waits as before.

`sequence gpu history` says in a sentence how each GPU that stopped on its own ended, one you removed after that among
them. For some it printed a code, such as `out_of_credit`.

On a free-threaded Python (3.14t), `models()`, `decide()`, `chat()` with a model of the platform's and `connect()` by
name say that they need a Python with the GIL. They told you to run `pip install -U sequence-ai`, which stops there.
`sequence doctor` says the same, and on any computer that `sequence-cloud` does not install on, what it lacks.

A JAX policy that computes a part of itself on the CPU of a machine with a GPU, by `jax.jit(f, backend="cpu")` or
`jax.default_device`, or whose code sets JAX to the CPU there, could answer wrong from its second start on, and nothing
said so. On the platform, `sequence train --hold-out` could also be wrong on how such a policy did before the training.
In a program for a CPU that jaxlib 0.5.1, 0.5.3 or 0.6.0 reads back from the disk, a loop whose length is not known as
it compiles does not run: your own `jax.lax.while_loop`, or one inside JAX, as `jax.random.gamma` has. With one of them,
your policy's process now compiles that part each time, on your own machine and, once you deploy the policy again, on
the platform. In a process your policy starts itself, set `JAX_ENABLE_COMPILATION_CACHE=false`. What runs on the GPU is
kept and read back as before.

The warning that Wi-Fi power saving is on has the words the FAQ has, so a search of the FAQ finds it.

The docs and the skill say that `connect()` itself waits for its policy, 10 minutes at most, where some pages said that
`wait_until_ready()` or the first `act()` does. Given several names it returns at once, as it did: call
`wait_until_ready()` on each.

`sequence train` prints a run's first step, and writes it in `log.jsonl`, as soon as it is taken. A run of 20,000 steps
said nothing before its twentieth, which is minutes in where a step takes seconds. A program of yours that reads the log
finds one line more where a run has 2,000 steps or more: it is marked `first`, and the next line counts that step too.

`sequence policy status` counts the connects that failed while a worker was started for them, which it left out.

`sequence policy status` says why a policy's starts failed where its loading took too long or the platform could not start
it: it said that they failed.

`sequence policy status` and `sequence policy ls` say of a policy whose starts fail that loading it took longer than the
startup limit, or that the platform could not start it, which nothing in your policy causes. 0.81.0 says `they failed` of
both. `sequence policy status` also says in words why the platform ended an episode, where it printed `replaced` or
`overran`.

A policy on no GPU deployed with `--max-gpus` is told that it limits nothing there, and that `--max-robots` does.
`sequence deploy` took it with nothing said, and `sequence policy status` showed it as a limit that held. The policy is
deployed as before. From Python, `sequence_ai.deploy(..., gpu="cpu", max_gpus=1)` warns of it.

In a container that has no time zones, as a slim `ubuntu` one, `sequence gpu ls`, `sequence training ls`, `sequence
policy logs` and the other commands that print times say them in UTC. They ended in a `ZoneInfoNotFoundError`.

A package in your folder that you built there once and have changed since is installed from its current source, as
`docker build` does. An image's `pip install .` took the old `build/` folder for new, and installed the code of then.
Where a C source has changed since you compiled it and the image has no compiler, its build fails now, as `docker
build` does.

Where a network that is out refuses each connection at once, as a router, a VPN or a firewall can, a robot on the platform
acts again about a second after that network is back. It could stand still for up to 10 s more, as `act()` tried to reach
the platform ever less often.

With `connect(observe=)`, a loop that acted every 2 steps, or whose episode ended one step after its last act, could be
warned that its own `observe()` sent each step a second time. Without that `observe()`, a policy that reads every step
misses some, and nothing raises: if you took it out for that warning, put it back. The warning comes now only where
`act()` reads the very observation your loop handed over right before it, four acts in a row.

Where the first step after `policy.reset()` is further than its `max_step`, `StepRefused` says to take the arm to where
the episode starts first, slowly. It said to reset where the arm stands, which leaves that step as far. Its message is a
sentence longer there; `details["reason"]` is as it was.

With `connect(observe=)`, `act()` raised a `TypeError` where your function hands back a tensor, lists or a dict marked
`sequence_ai.Depth`, `Video` or `Tactile`. It sends them now, as `observe()` does.

`sequence train` ends before it reads your data or your weights where the PyTorch you installed has no kernels for your
GPU, and says which to install; `sequence serve` and `sequence doctor` say it too. One built for CUDA 12.6 has none for
an RTX PRO 6000 or a GeForce RTX 5090. It was found out once the weights were down, as `no kernel image is available`.

`gpu_usage(policy="system-pi05-droid")["total_usd"]`, of a policy or a robot-use agent the platform serves, is what your
robots' time on it cost, and `use_seconds` how long that was. It said 0. Over a window that has ended, `until=` a day
gone by, it is `None`, not 0: a script that adds such totals up ends with a `TypeError` there. Leave a `None` out of the
sum, and read a past window's cost off your bill: `sequence usage --policy system-pi05-droid --since 2026-12-01 --until
2026-12-10` says it.

A robot that closes just as the platform moves it to another machine gives its seat there back before `close()` returns.
It was held for up to a minute: that machine stopped a minute later, and `sequence policy rm` was refused meanwhile.
`close()` takes a moment longer then, within the 5 s that it has for all of the network.

## 0.81.0 — 2026-12-24

`sequence check` says whether your policy answers in time, a training can be tested on episodes held out of it, and `sequence deploy --dry-run` checks your project's requirements.

### Added

- `sequence train --hold-out 5` on your own GPU tests what it trained on 5 episodes it did not learn from, and `@loss(skip_idle_start=True)` leaves out the steps before your robot moves.
- `connect(max_observation_age_s=2.0)` names the oldest observation your robot may act on, and past it `act()` raises.
- `sequence deploy --dry-run` says, before anything is built, what the platform could not install of your `requirements.txt`, `pyproject.toml` or `poetry.lock`.

### Upgrading

A robot whose machine cannot take it connects again at its next `act()`, which is answered. Since 0.79 it could stand
still for 5 s at each `act()`, raise that its picture was too old, and stay on that machine.

A robot that could hurt someone by moving on an old picture can name the oldest it may act on,
`connect(max_observation_age_s=2.0)`. At that age `act()` raises `Unavailable`, and an answer that comes after is handed
to no act.

When the machine under your robot is gone and another takes over, a policy that reads every observation begins there from
the newest one, and your robot acts within seconds. 0.80.0 first sent what your robot had made meanwhile, for 10 s or
more on a connection its pictures half fill. A warning still says how many are left out, and now which.

After a network that was out for half a minute or more, a robot's loop written as the FAQ shows holds the arm and goes
on, as it did in 0.79.0. In 0.80.0, where a thread of your own reads the camera, `act()` could give the reason
`"observation"` for a picture that was only not sent, and that loop ended: it gives `"network"` now.

A robot whose policy reads every observation goes on by itself where the platform gave it another worker while no
`act()` was called: a person drove it, or your loop skips `act()` after `observe()` raised. `observe()` refused each
observation from then on, until your program called `act()`.

On Linux and macOS, a robot's program that was killed or crashed, and is started again on the same machine, no longer
takes a second slot, or starts one more GPU where yours is full: the slot it left is given back as it connects, not 60 s
later. In a container made anew each time, or after the computer itself restarted, it is 60 s, as before. For that,
sequence-ai keeps a small file in `~/.local/state/sequence-ai/seats` while a program holds a slot, with no key in it.

When a robot moves to another worker between two episodes with its camera still on, the place it leaves is free at once
instead of after 5 minutes, except with `buffer_workers` or `connect(lines=)`.

On a robot's computer that is always busy, each large picture sent as it is takes less CPU than in 0.80.0.

`sequence check` says `slow` where answers come later than the steps your policy leaves for them, whether the network or
the policy is, and what to do. Nothing changes for a script that runs it: it ends with 0 where your answers are only
slow, as it did. Its `round trip` line is named `network`.

`sequence deploy --dry-run` now exits 2 where the platform's Linux and Python cannot install what your project's own
files ask for, and says why in the words the build would end on. It let such a project through before, and the build
failed minutes into the deploy. A package with no wheel for them, which the build makes from its source, is named. What
it cannot check, such as a `uv.lock` or a `setup.py`, it says, and lets through. It needs `uv` on your machine, and
takes up to half a minute the first time.

`sequence deploy` of a name you have deployed already ends with what its check found of the speed-ups where it tried
them, `CUDA graphs: on (acts 8.24× faster)` or off and why. Where it did not, as for code of your own, it says how to
ask for them.

An `Image`'s `env()`, `apt_install()` and `run_commands()` refuse, as you declare them, what an image's build cannot
take: a variable's name with a space or a quote in it, a value or a package with a line break, and two commands written
as one. Such a build failed after your deploy had sent everything, or took the next line for a step of its own. Write
the value on one line, or ship it with `add_local_file()`. End each line of a longer command but the last with a
backslash, or give each command as an argument of its own. `sequence serve` and `sequence train` refuse such a file too.

With `sequence serve`, what your policy compiles itself, such as a TensorRT engine, need not be compiled at each start:
put it in the folder the environment variable `SEQ_COMPILED_DIR` names, and build it where that folder has none. It is
kept for the next start until your code, your weights, an installed package or the GPU changes. Read the variable in
`__init__`.

With `sequence train --hold-out 5` on your own GPU, once the training is done, the policy and the one it began from are
each asked what to do at up to 100 frames of the 5 episodes kept out: a few minutes more. The run then ends with a line
for each number of an action, how far the policy is from what was done, before the training and after it. That shows a
training that went wrong. It does not say how often your robot will finish the task. Without `--hold-out` nothing
changes: it learns from the episodes it did.

A training learns from the same steps as before unless your `@loss` says `skip_idle_start=True`. A person often takes a
second or two to begin, and a policy that learned from those steps can stand still on your robot. `sequence data show`,
`sequence volume put` and a training say so where a tenth of a dataset's episodes or more do, for half a second or more.

`sequence train` saves a policy that almost fills the GPU. As it began, at each checkpoint and after its last step it
took several GB more for a moment, and could end there with `CUDA out of memory`. It takes 0.1 GB now.

`sequence train` reads a dataset that openpi's own scripts wrote, by the names it has: `actions`, `joint_position` and
`exterior_image_1_left` among them. It was refused for having no column named `action`. One you put on the platform
before trains as it is.

`load.pack_from()` and `load.read_checkpoint()` of `sequence_ai.engine` warn once where they read a `.pth`, `.pt`,
`.bin` or `.ckpt` file on torch 2.6 to 2.9, and read it as they did. A crafted file can corrupt memory there and may run
code (CVE-2026-24747). Only read checkpoints you trust on these torch versions. Upgrade torch to 2.10 or later, on
Python 3.10 or later, or use a safetensors copy.

`sequence gpu add --place` reads a city's name the same way in every country, where it took the US city of that name
first: `Paris`, `Melbourne` and `Vienna` are now the ones in France, Australia and Austria. A name of several cities is
the largest of them where it has ten times the people of each other one. Any other is refused, with the cities it could
be and nothing added: `San Jose`, `Santa Clara` and `Cambridge` are, and so is a misspelled one, `Seatle`. Where a
script names a city alone, add its state or its country, `"San Jose, CA"`. `larger_city` is no longer in what
`sequence_ai.gpu.add()` returns. Older releases, and requests of your own to the API, read names as they did.

A policy whose worker failed to start says so after the first time, where it said that no worker ran until a second one
had failed: `sequence policy ls` and `sequence policy status` say when, and the error your policy raised, and so do the
console's list and the policy's page.

`sequence gpu ssh`, `logs`, `save`, `allow` and `rm` take the name you gave a GPU with `--name`, in place of its id.
While two of your GPUs go by one name, from when you add the second until it runs, they ask which by its id.

On a network that lets out port 443 alone, `sequence connect` reaches a container policy by that port, as a robot
already reaches a policy.

A client that sends a container policy more than about 1 MB at a time through `sequence connect` has all of it sent now.
Every release since 0.71.0 could leave the end of such a request behind now and then: the client waited for its answer
for ever, with no error, until it connected again.

`sequence usage --policy` of a policy or a robot-use agent the platform serves, `system-pi05-droid` for one, says how
long you used it and what that cost, as your bill counts it, where it said `$0.00 for 0.000 card-hours`.

`sequence usage --policy` with a name you have since changed says what the policy is called now, and since when, where
it showed `$0.00` alone.

On a Linux with glibc older than 2.28, as Ubuntu 18.04 and JetPack 4 have, `pip install sequence-ai` installs this
release, where it stopped at `Failed to build 'av'`. Where glibc is older than 2.27, as on Ubuntu 16.04 and CentOS 7,
name numpy too: `pip install sequence-ai "numpy<2.3"`. uv, which cannot install it there, says to use pip. On a computer
it does not run on, a free-threaded Python (3.14t) among them, the install stops and says what it needs, where it
installed an old release.

## 0.80.0 — 2026-12-24

Camera pictures reach your policy sooner on a slow upload, every pixel the same, a training waits less for its data, and a GPU that failed comes back with your files.

### Added

- `sequence gpu reopen <id>` brings back a GPU whose machine failed, or that your balance ran out on, with your files on it.

### Changed

- On its way to the policy, a real camera's picture takes 1.4 to 1.8 times fewer bytes than it did, every pixel the same.
- `sequence train` waits less for its data: from its second pass over a dataset on, the pictures come from memory.

### Upgrading

`sequence deploy` now refuses a policy whose answer holds a JAX array, as its check plays the sample episode:
`infer() answered a ArrayImpl`. Such a policy passed before, and then every act of a robot raised that error. Return
`np.asarray(...)` of the array. `sequence serve` takes either, as before.

A PyTorch policy that compiles its model itself with `torch.compile` comes up under `sequence serve` on a GPU: trying
the CUDA graphs ended the server as it warmed up, or left what the policy had compiled in pieces, up to 2.8 times
slower. What you compile now stays as you compiled it, and a part of the model you compiled in `torch.compile`'s default
mode, called several times an act, is graphed as any module is. A policy that holds a model of `torch.jit.load`'s has
the rest of it tried, where the check said `register_forward_pre_hook is not supported on ScriptModules` and tried
nothing.

`sequence serve` and `sequence train` take weights that are one file or one folder of a Hugging Face repo,
`hf://org/name@revision/path`, as `sequence deploy` does, and download that part alone, where they said the repo had no
such revision.

`sequence_ai.deploy()` of a name you have deployed already builds it anew in place, as `sequence deploy` does, where it
was refused, `reason` `"name_exists"`. The address stays, and so does each setting the call leaves out. Robots finish on
what they are connected to, and when a build fails, what ran before it goes on serving. A script that ran it at every
start and passed over that refusal now replaces what your robots act by each time, and pays for the build: take the call
out of it, or give it another name. A warning says so before anything is sent.

The docs, the examples and `sequence --help` now write a policy with the one package your robot imports too:
`@sequence_ai.policy`, `@sequence_ai.infer` and `sequence_ai.Image`, on a class with no base. There is nothing to change
in yours: `import seq` works as it did. An error about your policy names its decorator alone, `@policy` or `@infer`,
whichever import your file has.

A policy that lists one batch size alone, `@sequence_ai.concurrent(sizes=[4])`, gives a robot the same actions however
many robots act with it, and each answer takes as long as four do.

Pictures take fewer bytes where the server your robot connects to runs this release too, `sequence serve` as well as the
platform; to one that does not, they go as they did.

A large array on a slow upload is compressed also where a modem or a router on the way holds what your robot sent, where
it went as it was.

While an act waited for the platform, over the robot's lease or a move to another worker, `observe()` on another thread
waited too, up to 30 s. Now it returns at once. Your policy is sent the picture, or, where the robot moves to another
worker, gets it with the next `act()`.

On a network that lets out port 443 alone, a robot that the platform moved to another worker could wait a minute and a
half for its next act, where that worker's address on port 443 came a moment after its first one. The robot now learns
that address before the act comes, and is answered at once.

After the network was out, a policy on the platform that reads every observation goes on in the same episode and reads
each one your robot made meanwhile, where it began a new episode after some 5 s. What waited goes up first: with 1 MB of
pictures a second on an upload that carries 2, your robot acts again 11 s after a network that was out for 15 s is back.
Past 5 s of them, once 960 observations or 60 MB wait, `observe()` refuses the next one, `reason` `"backlog"`, and says
how many wait and for how long none has reached your policy: where a thread of your own reads the camera, catch
`Unavailable` there, as the FAQ shows. Where the platform has put your robot on another worker by then, one that cannot
go on with the episode begins a new one from the last 5 s of them, and a warning says how many are left out. While what
waited goes up, `observe()` can refuse new ones for some 2 s, saying that they take more than your connection carries:
those your robot made in the outage all reach your policy. A server that takes them slower than your robot makes them
has `observe()` refuse at as many, whatever they hold.

While no server answers, a robot whose policy reads every observation holds less in its memory, and lets it go once the
server is back: a minute into an outage, with a 300 KB depth map at 30 Hz, a Mac's took 80 MB more than before it, where
it took 240.

Where the platform has put your robot on another worker while the network was out, it moves again within 2 s of the
network being back, where it could stand still for up to 28 s more: it waited for the platform to say which worker, on a
connection that had gone with the network.

A robot on `sequence-ai` 0.66 to 0.78 that lost an observation as it connected again goes on by itself: its act waits
3 s once, then is answered from its newest observation, where every act of that episode raised `Conflict`. A policy with
an observe function begins a new episode, within 10 s. There is nothing to change on the robot, nor on the platform:
where you run `sequence serve` yourself, update the machine it runs on.

A robot whose connection to the platform breaks as it connects again is back at its next act. On many Pythons up to
3.14.10, those `uv` installs among them, its acts went on raising `Unavailable` for seconds, saying that this machine's
network did not reach the platform, which had answered each time.

A robot whose answers only come back late, through a tunnel or from a busy server, is no longer told that its connection
is too slow for its cameras, nor refused an observation for it. On a connection that does not keep up, with a policy
that reads every observation, `observe()` raises `Unavailable`, `reason` `"backlog"`, once what waits would take over
5 s to go up, or, where that cannot be measured, once nothing on its way was answered for in 5 s.

Where your connection takes over 5 s to carry one observation, an act refused for it says so from the first one on:
what your connection carries, how long one takes and what would keep up, where it said that its server may still be
computing. Which acts are answered is as it was. `pictures="auto"` lowers the second picture, where it lowered the
third, and does so on any connection that takes over 2 s for one. On a connection that gets that slow later in a run,
the second act says so and `pictures="auto"` lowers the next picture, where nothing did and the robot stood still.

Where answers come too late, the step the warning says to ask at is one the docs' loop keeps moving with: it is counted
in whole steps, where an arm could still stop at the step it named. The warning for an observation past 1 MB says first
to send each frame at the size your policy reads, `sequence_ai.resize_image`, and that `sequence_ai.Video`, smaller
still, changes its pixels.

`sequence serve` prints `ready` for a policy with no `@sequence_ai.sample` too, so a script may wait for that line
whatever the policy. A card the platform does not offer ends `sequence deploy
--dry-run` with no API key, as it ends the deploy. That dry run prices your policy too, at the list prices
`sequence gpus` shows.

A loop that plays the rows of an answer and then waits in `act()` for the next on the same thread, as the templates'
READMEs show, is no longer warned that it asked late, where the wait for each answer was counted as the loop's own time.
One whose steps take longer than your policy's `hz` allows is still told, by the time since each answer came.

Connect to a robot-use agent with one of the platform's arms it cannot drive, a policy's own arm or, for an agent that
needs a gripper, one with none, and your first `act()` says so at once, with nothing started, where it waited minutes
for a machine that refused your robot's first frame.

A file you change or add in this machine's copy of an arm, such as a `calibration.json`, is kept in
`~/.cache/sequence-ai/arms/changed/`, with a warning that says how to run it, where the next `connect(arm=)` deleted it
and said nothing. A changed copy is never run, as before.

A JAX policy that `sequence serve` ran on a computer with no NVIDIA GPU could answer wrong from its second start on, and
nothing said so: JAX releases such as 0.5.3 and 0.6.0, the first of them the official π0.5 templates', give other numbers
from a program they read back from the disk on a CPU. It now compiles at each start there. On a GPU nothing changes.

A policy that answers in JAX, or in anything but torch, can be trained. Its constructor makes a torch module of the same
model where it is handed `training=True`, and a method marked `@sequence_ai.trained` takes what that one learned: each
weight the training changed, by its name, as a function from what it was to what it is. Such a policy trained before too,
and then what it wrote had, as `sequence serve` said, `no place in it`.

`sequence train` keeps the pictures it has decoded in memory until it ends, in up to a quarter of the machine's, and
does not decode those again. `log.jsonl` has the seconds a step waited for its batch, `data_s` in `timing`. The newest
gr00t-droid and molmoact2 templates have each batch ready sooner too: on a machine of 8 cores, the 64 examples of a
gr00t-droid step are ready in 0.5 s, where they took 1.8 s. With a batch smaller than their own, they take less of the
GPU's memory, as an optimizer of yours does with `torch.optim.AdamW(..., fused=True)`. What a training learns is the
same.

A dataset whose HEVC or H.264 videos have open GOPs, as x265 writes them, trains to its end, where it stopped halfway
with `has no frame at`. An episode cut out of a longer video, whose first frames need what was cut off, is left out, by
its number.

Closing a policy - `policy.close()`, or the end of its `with`, as after Ctrl+C - takes 5 seconds at most on a network
that is gone, where an act on its way held it for 40 seconds on a server of your own and over 5 minutes on the platform.
An act with no answer by then raises `sequence_ai.Interrupted` on the thread that waits in `act()`, saying the policy was
closed. What `connect(record=)` recorded is written whole as before, and now after a second Ctrl+C too. On a network that
is there, an act answered within that time is waited for, as before.

The docs' loop has two changes for a loop you copied from them. It stops after 300 seconds with no answer, asking again
once a second, where it stopped after ten errors in a row, about 50 seconds with the network out. And it makes its thread
pool in a line of its own above `with sequence_ai.connect(...)`, so that Ctrl+C closes the policy first: 5 seconds on a
network that is gone, where it took 9.

`observe()` takes the picture `resize_image()` returns, a PIL image, and your policy reads the array of its pixels.
It was refused, `Image cannot be sent as msgpack`.

A training you stopped goes on after you upgraded PyTorch: `sequence train` refused it, `holds a run that differs in
optimizer()`, where nothing of yours had changed and a newer PyTorch only says more of the same optimizer, as 2.7 does
of an AdamW.

Where your `pyarrow` does not load beside your `numpy`, `sequence train`, `sequence data export`, `sequence volume put`
of a dataset and `connect(record=)` say so, with the command that puts it right, where they said that it was not
installed: from 26 on `pyarrow` takes no numpy 1, and `pip` puts it in all the same.

`sequence serve` ends on Ctrl-C though a client stays connected: a connection that nothing moves on is let go after 2 s,
and one whose request or answer is still on its way after about 10. Over `--tls`, a quiet one held the server for 30 s,
and on Python 3.10 for good.

A robot that reaches a server of yours through an uvicorn of your own, or a proxy, that takes no WebSocket is told so,
and how to give it one, where it was told to `sequence deploy` the same code again. In `sequence check`,
`pings when idle` goes by whether the server takes the robot's stream, not by what its `/ping` answers.

A robot that met a machine just started, whose port did not answer yet for a moment, took its network for one that lets
out port 443 alone, and told the platform so, until its program ended. Now it tries that port again 10 seconds later,
then ever less often, and goes to any port again once it answers. No act waits for that, and nothing changes on a
network that does let out port 443 alone.

An observation that does not read is its robot's to put right for a policy with `@sequence_ai.observe` too: the
episode's acts raise `InvalidRequest`, saying which frame and why, where they said `observe raised at frame 3`, as if
the policy's code had failed.

An act sent to `sequence serve` over plain HTTP, with no SDK, is answered with its arrays as JSON lists where its
request does not ask for msgpack: it was a 500. An answer that JSON cannot carry - bytes, NaN in an array, arrays of
more than 100,000 numbers - is a 400 that names the header to add, `Accept: application/x-seq-msgpack`.

`sequence data export --format jsonl` of recordings with nothing in them is refused, as the default format is, where it
wrote empty files and exited 0.

A GPU that ended without you ending it leaves its disk, free: for 30 days when its machine failed, for one day when your
balance reached $0. `sequence gpu history` says until when, or why there is none. `sequence gpu reopen <id>`, or
`sequence_ai.gpu.reopen()`, starts it on that disk with the same id, card, ports, name and command. It waits there for
its card as long as that takes, and is billed from when its new machine starts. `sequence gpu rm` deletes the disk of
one that has ended.

`sequence gpu add` and `sequence_ai.gpu.add()` ask again by themselves where the platform does not answer, up to three
times within four minutes, which never adds a second GPU, and then say as before that it may have been added. An add
whose GPU is starting goes on waiting for it when the platform does not answer for a moment, where it ended and said to
run it again. A `sequence deploy` that the platform does not answer says that it may be building your policy all the
same, and how to look, where it said that the platform could not be reached.

`sequence usage --policy <name>` says how many of each robot's answers came late and, of robots on 0.79.0 or later, what
took the most over its usual: the network, waiting its turn, the policy, or its own loop asking late. Robots that share
a key have a line each.

`policy.stats()["gauges"]["upload_bytes_per_s"]` says what your robot's connection carries while it does not keep up
with its cameras, the figure the warning gives, so you can tell that the upload is what holds it, or, where the warning
says so, a busy server. There is none while it keeps up.

`sequence policy status` says of a policy whose workers came up and stopped as a robot acted that they did, and why,
where it said that its starts failed. After three in a row, no new worker starts until you deploy it again or run
`sequence policy start <name>`.

`sequence policy start` on a policy with no finished build says that robots are refused until it has one, where it said
that the next connect starts a worker. `sequence deploy` and `sequence policy status` say that, where no worker runs, a
robot's `connect()` starts one and waits for it, where they said that its first `observe()` or `act()` does.

`sequence deploy` of a policy that is deployed already says how many robots a worker of its new version seats, as the
first deploy does, and whether that one is live, by its number, with the robots that are still on the one before;
`sequence policy status` says which one each worker runs. Where the connection is cut before the platform answers it, it
looks whether the platform has your deploy before it sends it again: it was sent twice, and the build that had begun was
stopped, and billed. A Ctrl-C before the platform answers a deploy, the first or a later one, says that it may be
building all the same, where it said `cancelled`, or that nothing was sent.

`sequence deploy --dev` looks first too, where a new image is built for a change: it was built twice. A Ctrl-C before the
platform answers `sequence policy start`, `sequence policy fork`, `sequence gpu save` or `sequence gpu reopen` says what
the platform may go on with all the same, and which command shows it. One while the machine of `sequence policy debug`
opens says that it ends by itself, not billed, and that one up by then may be billed for 10 minutes. Each said
`cancelled`.

`sequence gpu ls` says when your use could not be read, where it showed `None / 8 GPUs`. `sequence deploy` and
`sequence policy status` no longer say, of a policy that seats one robot a copy, that its batches seat more. A size
under 1 MB is in KB, one of a volume's from 1 GB up in GB, and a build step under 10 s to a tenth of a second, as in the
console; `--json` prints what it did.

`sequence volume rm` and `sequence volume get` never take another file of the volume for one whose name has a `#`, a `?`
or a `%` in it: `sequence volume rm demos "take#1.mp4"` deleted one named `take`, where there was one.

`sequence volume get` brings a file whose name begins with a dot, such as the `.gitattributes` of a Hugging Face folder:
it stopped at the first of them, with nothing downloaded.

An episode ended while another thread is in `act()`, as a loop that asks ahead may end one, leaves nothing behind. An
act not sent by then is never sent, and raises `Unavailable`, `reason` `"episode_ended"`: a loop that asks again on
`Unavailable` goes on with its next episode. Before, what it had read began a second episode, which could hold a copy of
your policy for up to 300 s, or it raised `InvalidRequest`, saying the episode "has no observation yet". And the next
episode's first `act()`, on your loop's own thread, is no longer refused as "already being driven by another thread". An
act your policy was computing by then is answered as it was; with `connect(arm=)`, your arm's `action()` is now handed
what the robot saw with it, where it was handed `None`.

Where your robot's own loop is held up, by a camera for example, and throws away the answer that came meanwhile to ask
again, `on_stale` is called as its arm next runs out of steps too, where it was not called, or came before the arm had
stopped.

## 0.79.0 — 2026-12-23

Train your policy on the platform, keep and play your datasets there, record your robot as it runs, and have it go on at
once after a dropped network or a changed worker.

### Added

- `sequence train towels --dataset demos --gpu H100` trains your policy on the platform, and `sequence training` follows it, stops it and goes on with it.
- `sequence volume put demos ./demos` keeps a LeRobot dataset on the platform, from your machine or Hugging Face, and the console plays its episodes.
- `connect(record="./runs")` records what your robot saw and did, and the steps a person drove, as a LeRobot dataset on the robot's own disk.

### Upgrading

`sequence-ai` installs in one environment with `lerobot[dataset]`, and with Isaac Sim. Until now pip put an old
release of one beside the other and said nothing: run `pip install -U sequence-ai "lerobot[dataset]"`, or
`pip install -U sequence-ai` where Isaac Sim is installed.

A PyTorch policy whose model writes into the dict it is given, to clamp or pad a value for example, answers each new
observation under its CUDA graphs, where it could go on answering the one its graph was captured on: deploy it again, or
upgrade where you serve it, to have this. A graph is now also held to the model's own answer the first time what it is
given differs, and that act takes as long as one without graphs. A graph still sees no change you make to the model
itself between acts, such as its LoRA adapter: hand that to the call as an argument.

A PyTorch policy that reads its observations as they come runs with every CUDA graph its check kept from the first
`sequence serve` on. With some lengths of its sample episode, 2, 4 or 5 acts among them, some graphs stayed off until
the server was started again.

A robot may observe without acting for as long as it likes - while a person has it, or it waits its turn - and act
after. With a policy that reads every observation, it lost its episode after some 960 camera observations with no
`act()`, half a minute at 30 Hz. After ten seconds or more without a network, `observe()` and `act()` could be refused
for good, `reason` `"backlog"`, until it connected again, and even then where its old connection never came back, as
when a router restarts or the robot joins another Wi-Fi. With your own `sequence serve`, `observe()` now refuses what is
past 960 observations or 60 MB that wait while the network is out, and the episode goes on with every one it took. On the
platform, a policy that reads every observation begins a new episode from the newest one, with a warning, after some 5 s
without a network, as before.

When the network drops silently, a robot is on a new connection to its worker within about three seconds of the network
being back, most often one, whether it acts or only observes. It waited on the old one, which can stay silent for as
long again - after 20 s out, it had been 26 s without a policy - or never come back, as when a router restarts.

A robot whose own loop calls `observe()` has control back once the picture its act goes on is 5 s old, also where the
connection is still opening then - a server that stands still between two acts, a slow way back to it: `act()` raises
`Unavailable`, `reason` `"waited"`, and the next act waits for that same connection. It waited up to 30 s, and raised
the same.

A robot whose camera runs on a thread of its own goes on after a reconnect: an observation handed over in that very
moment was lost, and every act after it refused until `end_episode()`. A `sequence_ai.Video` camera whose picture was
being encoded then no longer goes missing at the policy for up to a second. On a slow connection, an observation still
on its way is waited for, and no longer sent a second time, which held the act behind it for as long again.

On a slow connection that drops, the observations that still waited to go up are sent on the next one, and the next act
is answered. Some counted as received already, and that act raised `Unavailable`: upgrade where you serve your policy to
have this.

A robot that only observes keeps in its own memory the last five seconds of the camera pictures it sent, or 60 MB of
them where that is more, not each one since its last `act()`. While its network stays out, it no longer keeps what each
failed act held.

When a robot moves to another episode without `end_episode()`, the new one starts at once, no longer after about two
seconds. One told to move to another worker connects there while it still acts, so its next episode starts at once.

A robot whose worker is lost between two episodes is no longer told that its episode was reset.

A robot that asks for each answer while it still plays the one before has `on_stale` called every time its arm stops for
one, and `policy.stale` and the on-time rate count each stop. Before, where nearly every answer came late, they had the
first one or two alone. A robot that asks only once its steps ran out is not told of those stops, as before. An
`on_resume` of yours that raises is written to the log, as `on_stale` is, and `act()` returns its answer.

`connect(timeout_s=)` is how long an act may take, and a connect it needs first. What else a robot asks for waits 30 s at
most, where a longer `timeout_s` held it as long: an answer lost on its way is asked for again after 30 s.

A robot's wait for room on its worker no longer counts as its network, in `policy.stats()` or in how its next acts are
batched.

An act whose answer did not come in time says that no answer came and for how long, where it said that this machine's
network held it: a server that stopped answering looks the same from the robot as a network that dropped. Its
`details["held_by"]` is `"answer"`, where it was `"network"`: that one is left for a worker's port this machine's
network lets nothing through to. `details["reason"]` is `"waited"` as before. An act that a server of your own on
another machine does not answer says so too, not that this machine's network does not reach it.

After your own wait for a policy - `wait_until_ready()`, polling `ready()`, or a pause after an `act()` that raised -
`act()` was answered from the observation made before the wait, however old, and so was one that waited for a call
`interrupt()` had stopped to end. Now, where the wait left that observation more than 5 seconds old, `act()` raises
`Unavailable`, `reason` `"waited"`, until you call `observe()` again. A loop that observes before each act, as the docs'
loops do, needs no change, nor does one that is slow by itself. An act that waited that long for its pictures to go up on
a slow connection raises it too. Where your connection takes that long over every observation, a loop that calls
`observe()` itself is refused only its first two acts, as before. From the third on each is answered, from a picture
that old, and a warning says how long one takes to go up.

While a server holds as much from its robots as it has room for, it turns more pictures away and the robot sends them
again. `act()` waited for that however long it took, and was then answered from the picture it had waited with. Now it
raises `Unavailable`, `reason` `"waited"`, once that picture is 5 seconds old, and says there was no room. A loop that
holds its arm at an `Unavailable`, observes again and acts needs no change.

A robot that cannot reach `sequence serve` on its own machine is told that no server answers at that address, and no
longer to check its network. One that waits for a server that takes its connections and answers none is told that the
server may be stuck, not that it is out of reach.

With the network out, an act of a robot well into its run on the platform waits no longer than a `startup_timeout_s` you
set under 30 s, where it waited 30 s.

A robot waiting for the platform's database to answer its connect is told that, where it was told that a machine was
starting.

While its server is gone, a robot whose policy has an `@seq.observe` no longer packs all the observations it keeps again
at each try to reach it: on a Mac, its memory rose by half as much.

An error from a platform address you set yourself, in your code or from a `sequence` command, names what set it,
`SEQUENCES_BASE_URL` or `base_url=`, its value with any password masked, and what to set it to. An address with no
`https://` in front of it, or `http://` to the platform, raises `InvalidRequest` at once, where it raised `Unavailable`
after its tries.

An address no machine can have, such as `http://a..b:8000` or one with a port past 65535, raises `InvalidRequest` saying
what is wrong in it - given to `connect()`, to `chat(server=)`, or as the platform's - where it raised Python's
`UnicodeError` or `ValueError`.

`sequence deploy`, `sequence serve` and `sequence train` name a missing package as pip installs it: `pip install
opencv-python` for `cv2`. For an import they do not know, they say which one is missing and where to list its package,
with no `pip install` line.

`sequence serve` says once that your policy returned `None`, which a missing `return` does. It says in one line that a
port is past 65535, and exits 5 with one line where the machine starts no more threads. What a policy declares wrong,
such as an `hz` of 0, is named in one line, and `sequence deploy` given a template's name says to `sequence init` it
first.

For a key the platform refuses, `sequence` says to make one on your Keys page, and which address was asked where
`SEQUENCES_BASE_URL` names one. A key with a line break or a tab in it is said to have that, not a space.

`sequence --version` prints its version and exits 0 on Python 3.9 too. Each network component works copied alone into a
project, as the docs say: `window`, `wifi_power`, `ping` and `one_write` needed another file beside them.

The quickstart's loop keeps its steps on time after a sleep that ends late, and stops with a sentence when your policy
declares no `action_chunk_replan_at`, where it raised a `TypeError`: copy it again, or read the number once before your
loop and set your own where it is `None`.

`sequence_ai.camera_sheet(read_obs_user(), "samples").save("cameras.png")` puts each of your robot's cameras beside a
picture its policy was trained on, so two swapped, or one mounted another way, are seen before the arm first moves. The
templates pi05-droid, gr00t-droid, molmoact2-so101 and molmoact2-yam hold those pictures, in `samples/`; a LeRobot dataset
of your own can stand in for them. It is made on your machine, and nothing is sent.

The seats that `sequence serve` loses to two slow batches of its largest size come back after ten minutes, where they
were gone for good: the robots left were too few to fill a batch of that size again and show it was quick. In a server
of your own, record each forward pass you serve with `Table.ran`, so its slow ones stop counting the same way, and the
timed ones with `Table.add`.

With `connect(record=)`, `policy.move(step, intervention=True)` marks a step that a person drove, and
`policy.end_episode(success=True)`, or `False`, labels the episode. `policy.version` says what answers a robot: the
`policy` by its name, its `version`, `code`, `weights`, `weights_revision` and `settings`. Each episode that
`connect(record=)` or `sequence data export` writes has the same six in its row of `meta/episodes`, empty where nothing
says them, as in a recording made before or from a server on an older `sequence-ai`.

Of an episode a person took over, as its frames' `intervention` or `is_intervention` says, `sequence train` learns the
steps from which they drove a whole chunk, where it learned every step, so a run that 0.78.0 began on such a dataset is
not gone on with: train it again in another folder. A loss that takes `intervention` or `success` is handed them all.
What a robot recorded with its arm, `connect(arm=, record=)`, trains with that arm, `--arm`, and needs no `recorded` on
it.

`sequence volume put` knows a LeRobot folder by its `meta/info.json` and keeps it as a dataset, where it was a checkpoint
unless you gave `--kind dataset`. A dataset put before has its episodes listed once you put it again. `sequence train`
leaves out an episode whose `episode_success` is `failure`, as it does one whose `success` is false.

A training is billed for its machine by the second, at the prices `sequence gpus` lists, up to its `--max-usd`, and
`sequence usage --group kind` has it as `training`. What it learned is a volume, which `sequence deploy --weights` takes.

In the usage the API gives by the hour or the day, `deployments` names the policies whose workers ran in that time and
nothing else. It named the GPUs you added and earlier benchmarks too: they are in the amounts as before, and
`--group deployment` still has a line for each.

`sequence data export` leaves out, and names, what of a folder it cannot export, where 0.78.0 stopped at the first such
file or episode: it reads the folder's `.msgpack` files where it has any, a recording cut short as far as it goes, and
leaves out an episode with a camera at another size than in most. A folder that an export was stopped in is refused:
delete it, or name another.

The statistics of `next.done` in a dataset that `sequence data export` writes count the last frame of each episode, where
they said that none was.

`sequence gpu add --stop-after 2h`, `stop_after_s=` in Python, removes a GPU by itself that long after its billing
starts, a minute to a day, its disk with it, and `sequence gpu ls` says when. An add that the platform never answered
says that the GPU may have been added, and be billed, and to look at `sequence gpu ls` before you add it again, where it
said that the request timed out: `Unavailable`, `details["reason"]` `"gpu_maybe_added"`, not `retryable`.

## 0.78.0 — 2026-12-23

`sequence train` trains your own policy on your data, `sequence models` lists the policies the platform runs, and a robot goes on acting while the platform is slow or out or its worker stops.

### Added

- `sequence train` trains your own policy on your LeRobot data, by the `@seq.loss`, `@seq.optimizer` and `@seq.lora` on its class, and `sequence deploy --weights` deploys what it learned.
- `sequence models --endpoint policy` lists the policies the platform runs itself, connected by name with nothing to deploy: `connect("system-pi05-droid")`.

### Changed

- A robot goes on acting while the platform is slow or out, for up to an hour, and when its worker stops, on another.

### Upgrading

When a robot's worker or its copy of the policy stops, `act()` says why, and goes on from the next observation on another
one. After a moment's network drop a robot goes on at once.

A robot that has not heard from the platform at all for an hour stops: `act()` raises `Unavailable`, `reason`
`"platform_unheard"`, and the same policy goes on once the platform answers. An act that waited for the platform until its
observation was too old says so, `details["held_by"]` `"platform"` where it was `"worker"` or `"network"`.

Every account starts with the same four limits, Policies, Inference, GPU Routing and CPU machines, and `sequence account`
shows each with what you use of it, beside your balance. At a limit, an error says which one, how much of it is
used, how much this needs, and where to ask for more. `sequence --json account` keeps its keys: `balance`'s
`month_limit_usd` and `month_left_usd` are `null` for every account, since no month has a limit of its own any more.
`sequence_ai.gpus()` says no `plans` under `gpu_machines`: which counts of a card you can add goes by your GPU Routing
limit alone. A key makes up to 2,400 requests a minute, unless it has a lower limit of its own, and all of an account's
keys together make up to 24,000: a command refused for either says which of the two it was as it asks again.

`connect(observe=)` takes the platform's robot-use agents, as it takes any policy: it raised `InvalidRequest`, `reason`
`"robot_agent"`, for one.

`act()` on a worker that stopped for good asks the platform again by itself, so the error it raises is the platform's,
`reason` `"worker_failed"` with why in `details["cause"]`, not the worker's own.

On another worker or copy of your policy, a new observation is no longer refused as too old, as each was until the robot
had made as many there as before. An act that waited until its observation was too old after a copy stopped says why first,
in `details["cause"]` too, its `reason` still `"waited"`. One that comes while the next copy starts says what ended the
last, and in about how many seconds the next is ready.

While a deployment is stopped, `act()` raises `Conflict` saying so each time, where after ten tries it said to check the
robot's network. It asks the platform again at once, after 1 s, 2 s, 4 s, 8 s, then every 10 s, and a loop that catches
`Conflict` and calls `act()` again goes on once there is a worker.

An act whose new episode no copy of the policy has taken yet says that the server is still starting it, where it said that
a copy was busy with an earlier call.

`sequence serve` times each size of batch ten times as it warms up, where it timed it three, and seats its robots by the
p90 of those times, where it took their p95: it may seat one robot more, or one fewer, than it did. In a server of your
own, `Seating.seat_banded` counts as free only the seats there still are with batches 5% slower, so a model timed again is
less likely to get another number, and `Served.seen` says how many answers a size's times are read from.

`sequence serve` holds at most eight times its `limit=` of what comes on its robots' streams, or 1 GiB if that is more.
What it has no room for is answered 429 `busy`, and the robot's client sends it again by itself.
A request on a stream that no robot's client writes, with more than 16 KiB of path and headers, more than 100 headers,
or a header that is not text, is answered 400. Your robots need no change.

A run of `sequence train` that is stopped goes on by the same command, and what it has learned serves as it is.
`@seq.stats` hands your policy the statistics of the data it trains on, and the same ones again where it is served.
`sequence data show` says what a dataset holds and which episodes cannot be trained on, `sequence data label` labels
episodes successes or failures, and with `--arm` a dataset in your robot's own units trains a policy in its own.

`sequence serve --weights` refuses a folder the policy has no place for, and says why, where it was ignored.

`sequence data export` writes each camera as an H.264 video, a `sequence_ai.Video` one as its robot sent it, where it
wrote a PNG a frame. A frame's `timestamp` is its number over the dataset's `fps`, as LeRobot reads a video, and the
second it was observed, which `timestamp` was, is `observed_at`. `next.success` is written only where an episode is
labelled: a dataset with no label had it, `False` in every frame.

Each frame `sequence data export` writes has the instruction its robot sent then, where every frame of an episode had
its first. A boolean the policy was sent is a column too, where it was left out, and a single float is float64, where it
was float32. Each episode is a parquet file of its own, `meta/capture.json` says under `sent_as` what each column was
sent as, and what `python -m sequence_ai.network.record` recorded can be exported.

Over several episodes, the quantiles in an export's `meta/stats.json`, `q01` to `q99`, are the lowest and the highest of
each episode's own, as LeRobot combines them, where they were those of all the frames together, so they lie further
apart. This matters to a policy that normalizes by them: serve one you have trained with the numbers it was trained
with, and take the new ones for one you train on a new export.

A depth map is refused where a picture is taken: `encode` and `resize_image` raise for an array with values over 255, and
`frames.decode` and `frames.screen` refuse a 16-bit greyscale PNG. Before, the policy was handed a white picture. Send a
depth map as the array it is.

A picture that `frames.decode` or `frames.screen` refuses inside a policy reaches the robot as `InvalidRequest`, status
400, also when the policy raises a `ValueError` of its own words from it. Before, the robot got the policy's own error,
status 500. A robot whose code catches that error as `ValueError` needs to catch `InvalidRequest` too, once its policy is
deployed again. `frames.decode` raises `frames.PictureRefused`, a `ValueError`, for every picture it cannot read, and
`frames.screen` refuses one whose header no decoder reads, such as a palette PNG with no palette, which came out black.

`sequence arm pull` says what changed in one of the platform's arms since the copy it replaces, and which `sequence-ai`
the new one needs, in `--json` too.

`sequence arm init --for` takes the name of a policy the platform runs, such as `system-pi05-droid`, as it takes a policy
template's.

`sequence gpu add --place` says which city it took the name for before it waits for the machine, and how to name a
larger city of the same name.

`sequence check` prints its whole table where your policy raises, its last line saying what was raised, where it printed
that error alone.

An error your policy raised, a built-in one too, ends with its server's hint and the request's id, also on `.hint` and
`.request_id`: one of a robot-use agent's asks you to tell General Sequences that id, as its logs are not yours to read.

## 0.77.0 — 2026-12-23

A robot whose network blocks port 8080 now connects on port 443 by itself, errors say what to write, and one of the platform's arms connected without `limits=` says that nothing checks its steps.

### Added

- On a network that blocks a worker's port 8080, a robot connects on port 443 by itself and says so once.
- `connect()` says once, with the line to write, that a platform arm's steps go unchecked without `limits=`, or to take out its `guards` where you give `move=`.

### Changed

- Errors say what to write, such as where to add credit, `--gpu cpu` for no card, or the arm's name you likely meant.

### Upgrading

`sequence account` goes by prepaid billing: what is left to spend, whether your balance is under your low balance
alert, and why auto top-up was turned off.

`frames.decode` and `frames.screen` refuse a JPEG of more than 100 scans before decoding it, `reason` `"scans"`. A
camera writes one scan and a progressive JPEG about ten, so pictures from cameras and encoders need no change.

## 0.76.0 — 2026-12-22

The `seq` command and perception policies are removed, each step can be checked before it reaches your motors, and pictures are checked for format and size before they are decoded.

### Removed

- The `seq` command is removed, so write `sequence` in its place, and perception policies are no longer offered.

### Added

- With `connect(move=..., limits=...)`, `policy.move(step)` writes a step to your motors only within those limits, and past them raises `StepRefused` saying which number is off, then writes nothing until `policy.reset(at)`.

### Changed

- Pictures are checked for format and size before they are decoded, and observations too many for one request are sent in several.

### Upgrading

`pip install -U sequence-ai` no longer installs `seq`, so the machine's own `seq` answers it: where a script or
Dockerfile runs `seq <command>`, write `sequence <command>`, or `python -m seq <command>`.

Computer vision is removed from the platform: `@seq.policy(perception=True)`, `sequence_ai.perception`,
`observe(captured_at=)`, `act(max_age_s=)`, `serve(perception=)`, `sequence_ai.cv` and `sequence models --endpoint cv`
are gone, and chat takes no `/v1/files/` link: send a picture inline as base64. A `sequence-ai` older than 0.76.0 gets
the platform's 410 for each: "Perception policies were removed from the platform." for a perception policy's deploy,
"Computer vision was removed from the platform." for `cv`, and "File uploads were removed from the platform: send a
picture to chat inline as base64." for an upload. An action policy, its deploy and its robots need no change.

`seq.safety` and `sequence_ai.safety` are removed, `clip` and `limit_step` with them: they changed a step's numbers.
Declare what your motors take in `connect(..., limits=...)` (`unit`, `low`, `high` and, if you like, `max_step`) and
hand each step to `policy.move(step)`, which refuses a step that is off rather than change it. After a refusal,
`policy.reset(at)` says where the arm is, and steps are written again.

`frames.decode` refuses, before decoding it, a picture of more than 64 MiB or 89,478,485 pixels whatever
`PIL.Image.MAX_IMAGE_PIXELS` is, an animated PNG, one cut short of its end, and a lossless, arithmetic-coded or
hierarchical JPEG; a `sequence_ai.Video` frame of more than 89,478,485 pixels is refused before it is decoded. Send a
baseline or progressive JPEG, or a PNG, of that many pixels or fewer. `frames.screen(raw)` runs the same checks before
a decoder of yours: it returns the bytes to decode, without their metadata, or raises `frames.PictureRefused`, its
`reason` saying which check failed.

On a network that lets port 443 alone out, `act()` raises `Unavailable` with `details["reason"]` `"network"`, saying
the network stops the worker's port 8080 and what to ask your network admin for, where it said `"waited"` and that its
observation grew too old.

`sequence serve` takes a request of up to 128 MiB, where it took 64 MiB: as much as an observation post may hold once
its pictures are expanded.

An observation post now holds at most 4096 compressed items (a camera picture, or a large array, bytes or text), and
128 MiB once they are turned back. This release sends its observations in posts that fit, and `observe()` refuses an
observation that holds more alone, saying what it holds and what a post takes. `sequence serve` answers a post past
either with HTTP 413 `post_too_large` and keeps its episode going: a robot on 0.75.0 sends those observations again in
posts of half as many on its own.

`sequence serve` no longer answers an act with HTTP 500 when its robot came back after a pause, or its stream closed,
while the act waited for its observation: the act keeps its robot's seat until it is answered.

## 0.75.0 — 2026-12-20

Perception policies share a GPU among robots, `seq.robot_description()` takes camera calibration, idle workers try speed-ups that keep answers the same, and platform models are called robot-use agents.

### Added

- Run depth, segmentation, detection and small vision-language models as policies with `@seq.policy(perception=True)`, several robots sharing one GPU.
- `seq.robot_description()` takes `cameras=`: each camera's picture size, focal lengths and centre, and where it is mounted on the robot.
- While no robot is connected, an official template's workers, or yours with `speedups.idle=true`, try speed-ups that keep answers the same.

## 0.74.4 — 2026-12-19

`sequence init` works on every Python 3.10 and 3.11 release, `cv.AsyncClient` takes a key with a space around it, and pipeline-parallel programs exit cleanly.

### Fixed

- `sequence init` unpacks its template on Python 3.10.0 to 3.10.11 and 3.11.0 to 3.11.3, where it stopped with an error.
- An API key with a space or a line break around it works in `cv.AsyncClient` too, and no error message shows the key.
- A program that splits a policy across GPUs with pipeline parallelism exits cleanly on Python 3.12 and older, where it aborted.

### Upgrading

From 0.74.3, `pip install -U sequence-ai` brings the changes above. A script that reads the exit code of `sequence arm show` with no key and a mistyped arm name now gets 4, not found, as with a key, where it got 3.

## 0.74.3 — 2026-12-18

While no server answers, a robot's memory stays bounded for depth maps, video and every reconnect, and Ctrl+C stops `serve()` on a thread of its own.

### Fixed

- While no server answers, depth maps, point clouds, video and each reconnect no longer pile up in a robot's memory.
- Ctrl+C during a warm-up stops `serve()` running on a thread of its own, so the program exits.
- An API key with a space or a line break around it no longer fails as though the server were unreachable, except in `cv.AsyncClient`.

### Upgrading

From 0.74.2, `pip install -U sequence-ai` brings the changes above. 0.71.13 to 0.74.1 were never released on PyPI, so from 0.71.12, it also brings the changes listed under them and under 0.74.2.

## 0.74.2 — 2026-12-17

`sequence serve` tells robots exactly what a policy declares, a mistyped arm name raises `NotFound`, and Ctrl+C during a warm-up no longer blames the policy.

### Fixed

- `sequence serve` tells its robots exactly what its policy declares, where it dropped a lone `hz` and made up an `action_chunk_valid_len`.
- A mistyped `connect(arm=)` name with no key raises `NotFound`, as it does with a key, instead of `AuthError`.
- Ctrl+C while `serve()` warms up says the warm-up stopped, where it said the policy failed on the example.

### Upgrading from 0.71.12

0.71.13 to 0.74.1 were never released on PyPI, so 0.74.2 also brings the changes listed under them.

## 0.74.1 — 2026-12-16

An act never answers from a picture its own wait made old, and pictures waiting for a worker stay bounded.

### Fixed

- An act whose stream opened through a network cut is refused as waited, never answered from the picture taken before it.
- While no worker answers, pictures waiting to go are trimmed to what its policy will still read, so the robot's memory stays bounded.
- The quickstart loop holds and asks again with a fresh observation when an answer took as long as its rows play.

### Not released on PyPI

Its changes came out with 0.74.2, the next release on PyPI.

## 0.74.0 — 2026-12-16

Speech is removed from the platform: text to speech, speech to text and the voice agent are gone from `sequence-ai` and `sequence-cloud`.

### Removed

- `sequence_ai.speech()`, `sequence_ai.transcribe()`, `SpeechResult`, `TranscriptionResult`, the `sequence_ai.voice` package and
  the `voice` extra are removed.
- An older `sequence-ai` calling speech or transcribe gets the platform's 410, "Speech … was removed from the platform."

### Not released on PyPI

Its changes came out with 0.74.2, the next release on PyPI.

## 0.73.0 — 2026-12-12

`connect()` waits for startup, unmarked pictures go losslessly by default, `on_stale` times the first answer from arrival, far robots can go before blocking batches, and image decoding refuses unsupported or oversized pictures.

### Added

- With `connect(observe=)`, each `act()` reads the robot and can read it again after a wait.

### Changed

- The OpenPI example batches requests and reads larger programs already in JAX's cache on restart to shorten the first wait for those batches.

### Fixed

- A robot between episodes leaves its peers free to act, and repeating an old episode end preserves the current episode's timing.

### Not released on PyPI

Its changes came out with 0.74.2, the next release on PyPI.

## 0.71.13 — 2026-12-09

Why a speed-up is off is said on one line, and `sequence account` names your two GPU limits apart and counts your CPU machines as your plan does.

### Fixed

- Why a speed-up such as CUDA graphs is off is said on one line, cut at a whole word, in `sequence policy status` and the logs.
- `sequence account`'s compute line says your CPU machines, the ones with no GPU, against your plan's limit, where it added a GPU's cores and memory.

### Changed

- `sequence account` names your two GPU limits apart, GPU cards for policies and GPU cards for the GPUs you add, and `sequence gpu ls` names the second.

### Not released on PyPI

Its changes came out with 0.74.2, the next release on PyPI.

## 0.71.12 — 2026-12-09

A speed-up check plays your sample once a pass, a torch build your GPU cannot run is refused before any build, and a module a CUDA graph cannot capture says its line.

### Fixed

- A speed-up check plays a policy's sample in order, each act once a pass, where it replayed the acts before each one.
- A torch build the GPU does not run, `+cu121` on an RTX-PRO-6000, is refused by `sequence deploy` and its `--dry-run`, naming one that runs.
- A module that reads the GPU back to the CPU is never captured as a CUDA graph, and says its file and line.

## 0.71.11 — 2026-12-09

A deployed policy can run on Python 3.10, and torch is installed as the build you name, or the one its machine runs.

### Added

- `python="3.10"` on every `seq.Image`: a deployed policy runs on Python 3.10, 3.11 (the default), 3.12 or 3.13.

### Changed

- `uv_pip_install` takes a requirements file's lines, `torch==2.7.1+cu128` installed as written and `torch==2.7.1` as its machine's build.
- A `uv_pip_install` step keeps what earlier steps installed, and fails where it needs another version.

## 0.71.10 — 2026-12-09

A CUDA graph never replays work a policy does on the CPU, a worker waits 5 minutes after its last robot leaves unless `idle_timeout` is set, and prices show each GPU's own hour.

### Fixed

- A module or call that runs on the CPU, or is given a tensor there, is never kept as a CUDA graph.

### Changed

- A worker waits 5 minutes after its last robot disconnects unless `idle_timeout` is set, so a connect with little credit left can get a 402.
- Prices show a GPU's own hour, `$0.80/h + CPU and memory`, in `sequence policy status`, `sequence deploy` and its `--dry-run`.

## 0.71.9 — 2026-12-08

A deploy can have its check try the speed-ups again: `sequence deploy --speedups trial`.

### Added

- `sequence deploy --speedups trial` has this deploy's check try the speed-ups (CUDA graphs) again, taking none found before.
- Contract 0.5.71: `DeploymentChange.speedups`, and `speedups=trial` in the query of `POST /v1/deployments`.

## 0.71.8 — 2026-12-08

A camera you did not wrap in `Video` is sent compressed harder on a slow uplink too, and a deployed policy's exception
carries its traceback on `.remote_traceback`, as under `sequence serve`.

### Fixed

- A camera not wrapped in `Video` is compressed harder on a slow uplink, crf 23 up to 33, each picture still whole.
- An exception a deployed policy raises carries its own frames on `.remote_traceback`, as under `sequence serve`.

## 0.71.7 — 2026-12-08

`sequence deploy` of a name you deployed builds it anew on the platform's newest code, its files the same too, and
only `--dev` changes it in place; `sequence usage` says what each cost bought.

### Changed

- `sequence gpu list` is now `sequence gpu ls`, as `sequence volume ls` and `sequence policy ls` are.

### Fixed

- An exception your policy raised under `sequence serve` carries its traceback on `.remote_traceback`.
- A command piped into `grep -q` or `head` ends quietly, with no `BrokenPipeError`.

## 0.71.6 — 2026-12-08

`sequence deploy --max-robots` limits how many robots connect to a policy at once, beside `--max-gpus`, and
`sequence init --list` names the platform's arms.

### Added

- `max_robots`, the most robots connected to a deployment at once: set it, `max_gpus` or both, and the stricter holds.
- `sequence gpus` says the most CPU and memory a policy may ask for on each card.

### Fixed

- `connect(arm="./folder")` packs the folder only when its files changed: 4 seconds less of each connect with so101's.

## 0.71.5 — 2026-12-08

`sequence_ai.cv` calls the platform's vision models, and `sequence init so101 my_so101_user` writes an official arm's
folder to make your own from.

### Added

- `sequence_ai.cv`: `run`, `subscribe`, `submit` and `upload_file` for SAM 3.1, SAM 3, SAM 3D, MoGe-3, Florence-2 and
  Video Depth Anything.

### Changed

- `sequence volume put` reads each file once and sends only what your storage does not hold, and a deploy from `vol://`
  copies nothing through a machine.
- On a connection too slow for it, `sequence_ai.Video` is compressed harder until it fits, every camera alike.

## 0.71.4 — 2026-12-07

`sequence init` writes a template's arm beside its policy, `connect(arm="./folder")` runs an arm from its folder, arms,
templates and policies have no versions, and `sequence arm rm` deletes an arm.

### Changed

- An arm is named by its name alone, and `connect(arm="name")` runs the copy this machine keeps or last pushed, with no
  key or network, until `sequence arm pull <name>`.

### Fixed

- A request cancelled while it waits for its batch no longer takes a place in it, nor keeps other robots waiting for
  it.

### Removed

- `sequence policy versions`, `sequence policy data export`, `sequence policy debug --episode`, `serve(eval=True)` and a
  template's `NAME@vN` are gone: a policy is its latest code.

## 0.71.3 — 2026-12-07

An arm's own exceptions are caught by the robot's code, `sequence arm check` refuses an arm whose methods use undefined
names, and a pinned arm kept on the robot needs no key.

### Fixed

- `except` with a class your robot imports from its arm's files catches what the arm raises, when the files are the
  version it runs.
- `sequence arm check` and `sequence arm push` refuse names an arm's methods use that nothing defines, and run it once
  on its `sample()`.

### Changed

- `sequence deploy` ends once the deployment is ready or changed, at a terminal too: a save changes the live deployment
  only with `--dev`.

## 0.71.2 — 2026-12-07

`sequence serve` frees a robot's seat as it disconnects, `sequence volume put` takes a local folder alone, and the CLI
and docs say what is billed and where a policy's traceback is.

### Fixed

- `sequence serve` gives a robot's seat up as its connection closes, and `wait_until_ready()` waits while it has no
  seat.
- `sequence account` and `sequence deploy --dry-run` say what is billed: only a credit card pays past your credits, and
  an image's save costs its check's price.

### Removed

- `sequence volume put` no longer offers an `hf://` import, which the platform never ran: it uploads a local directory.

## 0.71.1 — 2026-12-07

A pair's `arm="<id>:2"` is refused saying how two arms are written now, and `sequence deploy` names each change as the
platform makes it.

### Changed

- `connect(arm="<id>:2")` is refused saying a robot with two arms is one arm, its URDF with both: push its folder and
  connect by its name.
- `sequence deploy` names a change of `@seq.policy` settings as a rebuild and one of its class or parameters as a
  restart, as the platform makes them.

## 0.71.0 — 2026-12-07

An arm is one robot's own code, run on the robot and described to its policy by `seq.robot_description()`, a public
server image deploys as it is, and `connect(..., language_model=...)` picks a robot agent's language model.

### Added

- `@seq.arm(name=..., hardware="robot.urdf")` writes a robot's `observation(raw)` and `action(native, state)`, started by
  `sequence arm init --for <policy>`, pushed with `sequence arm push` and run by `connect(arm="name@vN")`.
- `seq.container_policy(...)` deploys a public server image as it is with `sequence deploy`, and `sequence connect <name>`
  reaches it from the robot.

### Removed

- `episode.arm`, `seq.ArmCard`, a pair's `arm="<id>:2"` and every check of an arm against a policy are removed: any robot
  is one URDF, two arms are two in its `robot_description`.

### Upgrading from 0.70 or earlier

An environment upgraded from 0.69 or earlier still has `sequence-base` 0.8.27, a second and older copy of the contract:
code that imports `sequence_base` runs there and raises `ModuleNotFoundError` on a fresh install. Import from
`sequence_ai.base` instead, then `pip uninstall sequence-base`, which sequence-ai 0.70.0 and later do not use. The
platform's arms take sequence-ai 0.71.0 or later: 0.70.0 or earlier is refused, with a message to
`pip install -U sequence-ai`, wherever it names an arm - `connect(arm="<id>")`, to a server of your own too, and
`sequence arm` - and runs as before without one. With `arm=`, each `observe()` sends the policy what the arm's
`observation()` made of the robot's frame, not that frame: the platform's arms send every joint of their URDF,
`grippers` and `robot_description` where the robot sent its own joints and `gripper`.

## 0.70.0 — 2026-12-07

`pip install sequence-ai` is one package with the contract inside, a server of your own asks for a token and can serve
HTTPS, a `.pth` checkpoint needs torch 2.6 or later, and `sequence_ai.eval` is gone with its `eval-libero` extra.

### Changed

- `sequence_base` is now `sequence_ai.base`: change `from sequence_base import ...` to
  `from sequence_ai.base import ...`.
- After a deploy the first robot waits while a worker starts, unless `min_workers` keeps some running.

### Removed

- `sequence login`, `sequence logout`, `sequence profile`, `sequence account set`, `sequence account delete`, `sequence key`,
  `sequence billing`, `sequence speech` and `sequence transcribe` are removed: every call is sent with `SEQUENCES_API_KEY`,
  a key made in the console, and `sequence_ai.speech()` and `sequence_ai.transcribe()` stay in Python.

## 0.69.0 — 2026-12-05

From this release a policy keeps the version it was deployed as, and evals and benchmarks are no longer run on the
platform.

### Removed

- `sequence policy upgrade`, `sequence policy rollback`, `seq.policy_upgrade()`, `seq.policy_rollback()` and
  `sequence deploy --override` are removed: deploy a change under a new name.
- `sequence eval`, `sequence benchmark` and `sequence tasks` are removed, with `seq.eval()` and the eval, benchmark and
  replay functions.

### Changed

- On Python 3.9 a voice session speaks only in `format="pcm"`, and one asked for another format is refused when it is
  made.

### Upgrading from 0.67

A folder `sequence init` gave before 0.68 names its arm with `robot=`, which is refused: `sequence init <template>` gets
the template's current version. Writing `arm=` into that folder yourself changes the template's code, which then deploys
as your own copy with its weights copied into your storage. A policy of your own takes `arm=`, the id of the arm it was
made for, in place of `robot=`.

## 0.68.0 — 2026-12-04

From this release an arm is a thing of its own - a policy names the arm it was made for, a robot the arm it is
(`connect(arm=)`) - and a robot can hear and speak (`sequence_ai.voice`, `speech(stream=True)`,
`transcribe(keyterms=, diarize=)`).

### Added

- `@seq.arm` and `sequence arm check` make an arm of your own from its GS arm URDF, and `sequence arm ls` lists every
  arm.

### Changed

- `@seq.policy(arm="franka-panda")` takes the place of `robot=`.
- `sequence volume rm`, `sequence secret rm`, `sequence gpu remove`, `sequence gpu saved remove` and
  `sequence key revoke` ask before they delete, and a script without `--yes` is refused (exit code 2).

## 0.67.4 — 2026-12-02

Your account's first 100 GB of storage are free, and what names a storage price counts only what is past them.

### Changed

- `sequence gpus`, a deploy's estimate and `sequence storage` (`seq.storage()`) count only what you keep past your
  account's free storage.
- `sequence volume ls` and `sequence volume show` say `not billed` on what the platform bills nothing of.

## 0.67.3 — 2026-12-02

`sequence policy rm` asks before it deletes, `connect()` says when what answers is no policy server, and commands of
removed features say so.

### Changed

- `sequence policy rm` lists what goes and asks first, and a script passes `--yes`.

### Fixed

- `connect()` to a port another program holds says so, where it said to redeploy an old worker.

### Removed

- `sequence robot`, `gpu follow` and `gpu follow-token` are off `--help` and say their features were removed from the
  platform.

## 0.67.2 — 2026-11-29

`sequence_ai.transcribe()` and `sequence transcribe` turn speech into text.

### Added

- `sequence_ai.transcribe(model, file)` returns an audio file's text and what it cost, with its segments and words
  under `response_format="verbose_json"`.
- `sequence transcribe FILE --model ID` prints the text and its cost, or the whole answer with `--json`.

## 0.67.1 — 2026-11-29

The command is `sequence` (`seq` still works, though `--version` prints `sequence 0.67.1` and help
`usage: sequence`), CUDA graphs no longer give wrong actions under autocast, and `sequence serve` starts sooner the
second time and runs `@seq.observe` on a GPU with every observation and its speed-ups.

### Changed

- `sequence serve` asks robots for the token it prints (or `--token`) in `connect(token=)`, and answers 400 to an
  observation it cannot use, never acting on an older one.

### Fixed

- A policy that changes its observation in place no longer changes what later acts read, as each call gets its own
  copy: upgrade a 0.67.0 `sequence serve`.

### Removed

- Teleoperation is no longer offered (`seq teleop`, `sequence_ai.teleop()`, `Teleop`, `TeleopHandle`,
  `connect(hold=)`, `seq.ask_human()`, the dataset's `driver` and `human_pose` columns), nor is
  `sequence_ai.network.play()`: write your robot's loop on `connect()`.

## 0.67.0 — 2026-11-28

An eval runs any tasks you pick from our benchmarks and `seq eval run --again <id>` runs one again,
`pip install sequence-ai` brings sequence-cloud along, `chat()` takes a decision model, `seq check` a deployment's
name, `sequence_ai.speech()` and `seq speech` read text aloud, and `connect()` holds each act to its `timeout_s`.

### Changed

- The console opens on Model APIs, its sidebar Model APIs, Policies, Benchmarks (your runs, each with Run again) and
  GPUs, with no Robots page.
- Starter holds up to 3 policies and 5 GPU cards at once, with no limit on benchmarks.

### Removed

- `seq port`, `seq init <benchmark>`, `seq benchmark upgrade`, `source`, `logs`, `shell`, `status`, `cancel` and `rm`
  with their `seq.benchmark_*` functions, and `sequence_ai.network.openpi` and `.lerobot` with their quickstarts, are
  gone.

## 0.66.3 — 2026-11-24

`seq serve` and `sequence_ai.check` say a round trip in words where they printed milliseconds.

### Changed

- `seq serve` counts a robot at the default round trip until the robot reports its own, and says so without a number.
- `sequence_ai.check` says its round trip, its pings and its server time in words.
- The docs and the component examples say longer links in words.

## 0.66.2 — 2026-11-22

The platform's names on `seq` and `sequence_ai` come from sequence-cloud even where an older release's files were
left in the package.

### Fixed

- `seq.benchmark` and the platform's other names no longer say "has no attribute" when a newer release was copied
  over an older one.

## 0.66.1 — 2026-11-22

`seq serve` can split a model's blocks across the GPUs of a server run as two processes or more, and
`seq teleop serve --record` keeps a robot's first step.

### Added

- `seq serve --pipeline-parallel` runs a model's blocks in stages across the GPUs of a server started with
  `torchrun --nproc-per-node N`, kept where acts get faster and the answers stay within your `--tolerance`.

### Fixed

- `seq teleop serve --record` keeps a robot's first step, also when the robot calls `observe()` as soon as
  `wait_until_ready()` returns.

## 0.66.0 — 2026-11-21

Teleoperation is open source and takes a headset, a gamepad or the keys, `seq serve` runs a template by its name,
`seq data export` turns recordings into LeRobot v3.0 datasets, and `connect()` runs on Python 3.9 again.

Needs `pip install 'sequence-ai[teleop]'`, on Python 3.11 or later, for teleoperation, and `'sequence-ai[data]'` for a
LeRobot dataset.

### Added

- `seq teleop serve` pairs a robot with consoles on a machine of your own, and a person drives it from its page or
  `sequence_ai.teleop()`.
- `seq serve --cfg-parallel` splits a model's classifier-free guidance across two GPUs, kept where acts get faster
  and the answers stay within your `--tolerance`.

### Removed

- `@stable`, `@beta` and `sequence_ai.serve` are gone: a template has one version, and `seq serve` serves a
  `@seq.policy` class.

## 0.65.0 — 2026-11-20

`sequence-ai` is the open-source framework (a `@seq.policy` class served by `seq serve`, and `connect()` on the
robot), and `seq deploy`, evals and the platform's other commands move to a separate package, `sequence-cloud`.

Needs `pip install sequence-cloud` for `seq deploy`, evals and the platform's other commands.

### Added

- `seq serve` keeps each speed-up that leaves the outputs exactly the same and makes acts at least 10% faster, and runs
  `--torch-compile`, `--fused-kernels`, `--tensorrt` and `--precision` only with the `--tolerance` you give.
- `sequence_ai.engine.load` packs a checkpoint (safetensors, .pth or orbax) into one file that loads onto the GPU in
  parallel reads.

### Changed

- `connect()` to your own server streams each observation with `observe()` as it is made, `act()` carries none, and a
  camera picture goes as a video keyframe unless `pictures="exact"`.

## 0.64.1 — 2026-11-19

A benchmark that types a setting no eval can set is refused when you deploy it, and a `--param` value reaches a text
parameter as you typed it.

### Changed

- `seq deploy` refuses a benchmark whose constructor types a setting no eval can set, such as
  `scale: float | str | None`, and says how to type it.

### Fixed

- `--param benchmark.scale=1.10` reaches a `str` parameter as `"1.10"`, as typed, not as `"1.1"`.

## 0.64.0 — 2026-11-19

A template's policy runs on your own GPU, `chat()` takes your own OpenRouter key, a policy names its robot arm, and an
act after a pause goes in halves where that saves a round trip.

### Added

- Off the platform, `seq serve` serves a template's policy from your GPU (`seq weights get`), and `chat()` takes
  `server="openrouter"` with your own OpenRouter key.
- `@seq.policy(robot=)` names the arm a policy is for, which a benchmark's `"{policy.robot}"` argument takes unless an
  eval's `--param` or `--sweep` sets another.

### Fixed

- `openpi.keep()` and `openpi.patch()` keep a connection through a long first inference, and `openpi.connect()`
  waits for a server still loading.

## 0.63.1 — 2026-11-18

A robot whose address changes while it runs is let back into its GPU by itself, and on a line whose round trip
varies, fewer acts wait for a ping.

### Added

- `network.connect(url, on_unreachable=fn)` calls `fn(link)` when an act cannot reach its server, and sends the act
  once more if it returns True.
- With `follow=`, a line that cannot reach its GPU because its address changed is let in again, and the act is sent
  once more.

### Fixed

- On a line whose round trip varies, a ping is left out if its answer could still be coming when the next act
  is due.

## 0.63.0 — 2026-11-18

`sequence_ai.serve(policy)` serves a model in one call with the defaults on at both ends, and
`python -m sequence_ai.check <url>` says which are on.

### Added

- `connect(url, lines=["eth0", "wwan0"])` sends each act over two uplinks, and the robot uses the first answer.
- A rented GPU's ports take IPv6 ranges, and `connect(url, follow=token)` lets a robot's changing address in, each
  line's with `lines=`.

### Fixed

- A robot with no standby whose worker stops answering reconnects within a few control periods, not after its act's
  timeout.

## 0.62.3 — 2026-11-17

`pip install sequence-ai` now installs everything the quick start needs, and `sequence-ai` is called an open-source
framework.

### Changed

- `pip install sequence-ai` installs uvicorn, numpy and zstandard too: the `server` and `arrays` extras are gone, and
  naming them only draws pip's warning.
- The README, its banner and the citation call `sequence-ai` an open-source framework, not an SDK.
- The README's results fit in short tables, and its limitations are five plain points, with every number in
  `docs/measurements.md`.

## 0.62.2 — 2026-11-17

The documentation now says what `openpi.keep()` does with openpi's own server: its pings wait while the server runs
inference, so on Linux without BBR the window can still be halved.

### Fixed

- `openpi.keep()`'s and `window.Warm`'s docstrings no longer say a pinged connection is never idle: a server that
  answers no ping while it works leaves it silent.
- `docs/measurements.md` adds a run that counts where the window is cut: with `keep()`, openpi's server and no BBR,
  Linux halved it before most requests.
- The openpi how-to says that BBR on the robot keeps the window where openpi's server cannot answer the pings.

## 0.62.1 — 2026-11-17

A robot that runs openpi's own client against openpi's own server on a GPU of your own sends its pictures as JPEG,
with one changed line on each side.

### Added

- `image_tools` from `sequence_ai.network.openpi`, imported on the robot in place of `openpi_client`'s, fits a frame as
  openpi's `resize_with_pad` does and sends it as JPEG.
- `python -m sequence_ai.network.openpi scripts/serve_policy.py`, or `openpi.patch()` in a server script of your own,
  makes openpi's server ping each robot every 100 ms and decode its JPEG pictures.
- A websockets server of your own does the same with `frames.decode`, which turns a JPEG or PNG picture into its array,
  and `ping.serve`.

## 0.62.0 — 2026-11-17

`sequence-ai` is open source and carries the components that make remote inference fast on any GPU, yours or one of
ours.

### Added

- `sequence_ai.engine` serves a policy fast on a GPU of your own: CUDA graphs, batching, replicas and scheduling by
  slack.
- `sequence_ai.network` keeps a robot's connection to its GPU fast across the robot's pauses.
- `sequence_ai.connect("http://your-gpu:8000")` reaches a policy server of your own with `observe()` and `act()`.

## 0.61.5 — 2026-11-16

`seq gpu ssh` makes no SSH key for a GPU that is not there or not running, and `seq gpu add` says a refused `--count`
once.

### Changed

- `seq gpu ssh` with no key in `~/.ssh` makes one only once the platform says that machine runs, and never writes over
  a key there.
- `seq gpu add` says a refused `--count` in the platform's one sentence, which names the counts, where a line under it
  said them again.

## 0.61.4 — 2026-11-16

`seq policy status` says why a copy seats one robot where the policy's declarations make it so, in the words `seq
deploy` uses, and `sequence-ai[teleop]` needs Python 3.11.

### Changed

- `seq policy status` says it on the line under `robots per worker`: an episode that holds its copy, no
  `@seq.concurrent`, no valid length, or asking at the last valid step.
- `seq deploy` says why a policy without `@seq.concurrent` seats one robot a copy: infer takes one act at a time.
- `sequence-ai[teleop]` installs on Python 3.11 or later, as aiortc 1.16 does, and teleop on 3.10 says it needs 3.11.

## 0.61.3 — 2026-11-16

A copy's seats are counted by running its robots on a simulated clock, as the worker batches them, so a policy with
slow batches may seat fewer robots than before.

### Changed

- A copy seats robots while at least 95% of their answers come in time and batches fill at most 90% of the time between
  asks.
- A batch waits only for an act that would still make it if it came a little late, so fewer answers come late.
- `seq account` names all five holders of your GPU cards, serving, evals, build checks, shells and GPUs, 0 among them,
  as the console does.

## 0.61.2 — 2026-11-16

A GPU no place has a card for fails in minutes and is not billed, and `seq gpu add` says on one line which counts a
machine holds when it refuses a count.

### Changed

- A GPU fails as `gpu_no_card`, unbilled, once every place that could open it has said it has no card, where it waited
  out 20 minutes.
- `seq gpu add` follows a refused `--count` with one line, `cards a machine holds: 1, 2, 4 or 8`, where each count had a
  line of its own.
- `seq` and the SDK's errors say your GPU limit in cards, `GPU limit 4 / 15 cards` in `seq account`, where they said
  GPUs.

## 0.61.1 — 2026-11-15

`seq gpu add --count` is how many cards its one machine has, 1, 2, 4 or 8, and for another number you add several GPUs.

### Changed

- `--count` and `count=` open one machine and refuse any count but 1, 2, 4 or 8, where 0.61.0 split other counts over several.

## 0.61.0 — 2026-11-15

`seq gpu add --count` is now how many cards, 8 at most, on one machine where one holds them all.

### Added

- Each GPU machine says its `cards`, the `request` that opened it and that request's `request_cards`, and `seq gpu` says them as `L4 × 4`.

### Changed

- `--count` and `count=` are cards, split over the fewest machines, which run together, when one cannot hold them, and your GPU limit counts each card.

### Fixed

- `seq robot record` and `sequence_ai.record` run as your `seq login` sign-in where no key is set, where they asked for a key.

## 0.60.0 — 2026-11-15

A robot's Record is now a switch: you record its steps to a file of yours, and the platform keeps none.

### Added

- `seq robot record <name>` writes a robot's steps to a file that `sequence_ai.read_record` reads, and a robot on teleop alone writes its own.

### Changed

- `sequence_ai.record` takes a robot's name with no record key, and `seq record` and `record.retention_days=` are gone.
- Saving a version's image or a GPU's snapshot is no longer billed, though a snapshot's storage still is, by the GB-month.

## 0.59.9 — 2026-11-14

`seq gpu add` now removes what it added when stopped before it answers, and says a GPU's price as its card's plus CPU and memory.

### Changed

- `seq gpu add` says an L4 costs `$0.80/h + CPU and memory`, where it said one total, `$1.22/h`.

### Fixed

- Ctrl-C while `seq gpu add` is still being answered removes what it added, where it said "cancelled" and left them to run.
- Pressed twice, it says the GPUs may have been added and how to see them.

## 0.59.8 — 2026-11-14

`seq gpu add` now says how a GPU that had its card and did not start ended, and exits 1 for it.

### Changed

- `seq gpu add` exits 1 (was 7), and `sequence_ai.gpu.add` raises `InternalError`, when a GPU had its card and did not start.

### Fixed

- `seq gpu add` says a GPU's container stopped before it ran, and points to `seq gpu logs`, where it said it did not start within 20 minutes.

## 0.59.7 — 2026-11-13

`seq gpu` now says what a GPU it cancelled was billed, and exits with the same codes as every other command.

### Changed

- `seq gpu` exits as the error it prints says: no card 7 (was 4), limits 5, credit 6 (were 3), snapshot refusals 4 or 5 (were 2).

### Fixed

- `seq gpu add` says what a GPU it cancelled or that never came up was billed, where it always said "not billed".

## 0.59.6 — 2026-11-13

A GPU can now serve your robots straight at its own address, on ports you open to the addresses you allow.

### Added

- `seq gpu add --port 8000 --allow CIDR --run CMD --name NAME` opens your server's ports to those addresses, keeps its command running and gives it an address your robots keep.
- `seq gpu allow` changes who reaches the ports, `seq gpu logs` shows what happened to a GPU and what its command printed, and `seq gpu save` keeps a snapshot that `seq gpu add --from` starts from.

### Changed

- `seq gpu add` now waits until each GPU runs, Ctrl-C cancels it unbilled, and `sequence_ai.gpu` raises `GpuBadRequest`, `GpuOverLimit` or `GpuNoCard`.

## 0.59.5 — 2026-11-12

GPUs now show the place you asked for, which must be in the United States, and ended GPUs move to a history.

### Changed

- `seq gpu add --place` refuses a place outside the United States, and `seq gpu places` lists only US cities.
- `seq gpu list` shows your running GPUs by the place you asked for, and `seq gpu history` lists the ended ones.

### Fixed

- A GPU's spent amount now includes the seconds another place held its card, as billed, and `seq gpu ssh` leaves
  `~/.ssh` untouched.

## 0.59.4 — 2026-11-12

A robot connected to `"teleop"` is ready about three seconds sooner.

### Changed

- `wait_until_ready()` on a robot connected to `"teleop"` returns about three seconds sooner than it did.

## 0.59.3 — 2026-11-12

`seq gpu places` now says the other name a city was found by, as Warsaw is for "paris", and an airport code finds
its city only when typed in full.

### Added

- `seq gpu places paris` ends Warsaw's line with `(as Paris of the North)`, and each city `sequence_ai.gpu.places`
  returns has `also`: the other name it was found by, or `None` where what you typed starts its own name.

### Fixed

- A robot can connect to a policy the moment it is put on the robot's list, not up to 30 seconds later.
- The console's Add GPUs sends the place it shows, so a city typed but not chosen clears the latitude and longitude.

## 0.59.2 — 2026-11-11

A GPU machine's place can now be chosen from a list of cities, and a robot's key has no spending limit.

### Added

- `seq gpu places san fr` and `sequence_ai.gpu.places("san fr")` list the cities whose name starts with what you
  type, each with the latitude and longitude `--place` takes.

### Changed

- A robot's key has no spending limit, including a key from before that had one.
- The console's Teleoperation tab has no action box, so a robot's actions come from a console in Python.

## 0.59.1 — 2026-11-11

`seq robot show` now lists a robot's teleop connections, as the console's Robots page does.

### Fixed

- `seq robot show arm_user` prints `teleop · connection <id>` for each teleop connection, so a robot connected to
  `"teleop"` alone no longer reads as having no connection.

## 0.59.0 — 2026-11-11

A robot is its own thing now, with its own key and a list of names it connects to, `"teleop"` among them, and you can
open GPU machines of your own.

Needs `sequence-ai[teleop]` (Python 3.10 or later) on a robot that connects to `"teleop"` and on a console in Python:
`pip install 'sequence-ai[teleop]'`. `connect(teleop=True)`, `teleop("<policy>", ...)`, `seq robot add`,
`seq robot revoke` and `seq policy set <name> capture=on` now raise, saying the new form.

### Changed

- `seq robot create arm_user` prints the robot's key, and `seq robot set arm_user policies=pick_user,teleop record=on`
  sets its list and keeps what it does.
- `connect("pick_user", "teleop", api_key=ROBOT_KEY_user)` returns one handle per name, and a console connects straight
  to the robot, its cameras as video.
- `sequence_ai.gpu.add(place="San Francisco, CA", gpu="L4", count=2)` opens GPU machines near that place, and
  `seq gpu ssh <id>` gives you a root shell on one.

## 0.58.3 — 2026-11-10

Closing a connection now frees its policy copy for the next robot, `seq gpus` says which machines pay which CPU and memory
rates, and `seq account delete --help` says what deleting charges first.

### Fixed

- A connection closing ends the episodes it only observed, so the next robot no longer waits up to 300 seconds for a policy
  copy.
- `seq gpus` says which machines pay the serving CPU and memory rates, and `seq billing plan` lists Custom as agreed per
  account.
- `seq account delete --help` says a due of $0.50 or more is charged first, and the account is kept if it cannot be
  paid.

## 0.58.2 — 2026-11-10

Prices are written as the price list does with billing days in UTC, `seq/eval.md` gives `seq eval report`'s flags and
postpaid billing, and recorder items name each robot.

### Fixed

- `seq gpus` and `seq deploy --dry-run` write a price of whole cents to the cent, name the card's price and list
  several-card machines.
- `seq gpus` says which machines are billed at least 60 s, and `seq account` and `seq billing` say billing days in UTC.
- Recorder items name their robot by its key's name and last four, and an episode under way when record comes on starts
  with a `gap`.

## 0.58.0 — 2026-11-10

Your own recorder of a policy's steps, teleop episodes kept only when you say, workers priced as billed, and benchmarks on
L4 or RTX-PRO-6000.

Needs sequence-base 0.8.10 or later; `pip install -U sequence-ai` brings it.

### Added

- `sequence_ai.record()` and `seq record add` let a recorder of yours read each step from the workers, and the platform
  keeps none.
- `teleop.keep=on` keeps the episodes of robots connected with `teleop=True`, now off unless set.

### Changed

- A worker is priced as billed, its card plus its card's standard machine, and a shared benchmark machine at the
  greater of request and use.

## 0.57.5 — 2026-11-09

`seq deploy` says which step each line belongs to when two steps run at once, `seq usage` says all a deleted policy
cost, and `seq account` names a Link payment method by its email.

### Fixed

- A step that ends under another step's line names itself: `upload done in 15 s · 8 files, 53.9 KB`.
- `seq usage --policy` of a deleted policy says its spend with its storage and image saves, as `billing()` does, and
  `seq usage --group deployment` shows each name whole.
- `seq account` names a Link payment method by its email, not `ending ····`.

## 0.57.4 — 2026-11-09

A failed build's lines are said once, and `seq policy rm` lists every version it deletes.

### Fixed

- When a build fails, `seq deploy` shows its last lines once, under the step that printed them.
- `seq policy rm` and its `--dry-run` list the failed versions it deletes too, marked as failed.

## 0.57.3 — 2026-11-09

Errors and messages now say only what is so: no worker's address, no card on CPU, a cut line marked "…".

### Fixed

- A robot's errors no longer show its worker's address, even in the traceback under `NewVersion`.
- `seq deploy` no longer asks you to fix a build that the platform failed.
- `seq usage --policy` says the acts no listed robot reported, so its robots add up to its acts.

## 0.57.2 — 2026-11-09

A `breakpoint()` left in your code now does nothing in the build's check and on serving workers, and stops only on
`seq policy debug`'s machine, which plays your policy again each run.

### Fixed

- When `--timeout` stops a command, `seq policy shell` and `seq benchmark shell` say so on stderr, and still exit 124.
- `connect()` with no key names `seq robot add --policy NAME`, and an upgrade given `--to v7` names the
  `TEMPLATE@v7` to write.
- `seq usage --policy` names a policy's image saves beside its storage, so its spend adds up to the use above it.

## 0.57.1 — 2026-11-08

`seq usage --policy NAME` now gives what a deleted policy cost.

### Fixed

- `seq usage --policy NAME` gives a deleted policy's use under its deleted name, where it said $0.00.
- Two deleted policies of one name each get a line of their own.

## 0.57.0 — 2026-11-08

You can now open a terminal on the machines your code runs on, and stop at a `breakpoint()` on a machine set up as your
workers are.

### Added

- `seq policy shell NAME` and `seq benchmark shell NAME` open a terminal on their machine, and a command typed after
  `--` runs in it.
- `seq policy debug NAME` plays your policy's sample episode on a machine of its own, and any `breakpoint()` stops in
  your terminal.

### Changed

- `seq usage` calls a debug machine and a benchmark's shell machine shells.

## 0.56.10 — 2026-11-08

A dry run on an A100, A100-40GB or H100 now gives the price you are billed: the card's price, which includes its CPU
and memory.

### Fixed

- `seq deploy --dry-run` no longer adds CPU and memory to an A100, A100-40GB or H100's price.
- `seq gpus`, `seq policy status` and `seq deploy` say those cards' CPU and memory are in the card's price.

## 0.56.9 — 2026-11-06

You now set how long a deploy may run, whatever happens to your terminal, and a benchmark that crashes as it starts
fails with its own error instead of timing out.

### Changed

- `--timeout S` on `seq deploy`, `seq policy upgrade` and `seq benchmark upgrade` sets how long it may run, then the
  platform stops the build and bills what ran.
- Without `--timeout`, `seq deploy` follows the build until it ends, however long that takes.
- A failed `seq policy upgrade` or `seq benchmark upgrade` now exits non-zero.

## 0.56.8 — 2026-11-05

Starter's free credit is now $5 a month, from December 1 for existing accounts, policies always run nearest their
robots, and GPUs start faster when cards are short.

### Changed

- GPU requests start faster when cards are short.
- A connected robot holds its worker, billed, and when a new version goes live its next call raises `NewVersion`:
  `connect()` again (older SDKs reconnect by themselves).

### Removed

- `seq deploy --region`, `seq policy set <name> region=...` and the console's Region field are gone, and
  `@seq.policy(region=...)` no longer does anything.

## 0.56.7 — 2026-11-05

`seq key revoke`, `seq benchmark cancel` and `seq benchmark shell` now say what happens and when.

### Changed

- `seq key revoke` says the key opens nothing within 30 seconds, and a robot connected with it is cut off within a
  minute.
- `seq benchmark cancel --help` says its machines end, billed for what they ran until then.
- `seq benchmark shell` says it runs on the newest version alone and `--stop` names the benchmark, and `seq account`
  counts its machine in your GPUs.

## 0.56.6 — 2026-11-05

An idle worker now ends, so a robot that comes back after its idle timeout starts on a new machine, a cold start every
time.

## 0.56.5 — 2026-11-05

Planning is part of the policy now, in place of `@seq.planner`, and every policy and key is one kind, with no
`seq prod`.

Needs sequence-base 0.8.7 or later; `pip install -U sequence-ai` brings it.

### Changed

- To move a planner, write `def plan(self, robot)` under `@seq.plan` in its policy's class, read
  `episode.state.get("seq.plans")` in the act, and connect with `connect("<policy>")`.
- `seq key add` takes no `--production`, nothing needs promoting, and the keys and robot keys you hold go on working.
- A benchmark's image is built where it first runs, by its first eval or `seq benchmark shell` there, and billed as a
  build.

## 0.56.4 — 2026-11-04

An idle worker stops after a minute unless set, a benchmark's registration is priced before it registers, an eval the
platform stops before its episodes costs nothing, and `seq account` says what you may spend now.

Needs sequence-base 0.8.6 or later; `pip install -U sequence-ai` brings it.

### Changed

- `idle_timeout` is 60 seconds unless set, 2 seconds to 20 minutes, and on a version's first worker it counts from when
  its image is saved.
- `seq deploy` of a benchmark, and its `--dry-run`, say the hourly price of each machine registering it runs, before it
  registers.
- An eval the platform stopped before its episodes began costs nothing, as when no card was free within 10 minutes.

## 0.56.3 — 2026-11-04

A policy's build is ready sooner, a policy that fails to start tells its robots why, and how long an idle worker stays
up is a deployment's setting.

Needs sequence-base 0.8.5 or later; `pip install -U sequence-ai` brings it.

### Added

- A deployment's `idle_timeout` setting: how long a worker with no robot acting on it stays up before it stops.

### Changed

- A policy's build is ready sooner, as soon as its check passes.
- A policy that fails to start tells its robots why, with its traceback.

## 0.56.2 — 2026-11-03

`seq benchmark shell` runs one command on a machine of your benchmark, as `seq policy shell` does on a deployment.

### Added

- `seq benchmark shell NAME -- COMMAND` runs one command on a machine of your benchmark's newest version, billed as its
  check, and prints its output.

### Changed

- The console's billing card shows the credits added to your account and what is left of them.
- An eval's warning that its policy is slow no longer reads a batched policy as several times slower.

## 0.56.1 — 2026-11-03

Upgrade to 0.56.1, as the platform refuses older versions: usage past your monthly free credit is charged to your card
each month, and a policy's time limits are the platform's.

Needs sequence-base 0.8.4 or later; `pip install -U sequence-ai` brings it.

### Added

- At the start of each month, usage past your monthly free credit is charged to your default card, first on 1 December.
- `seq policy shell NAME -- COMMAND` runs one command in a worker serving your deployment and prints its output.

### Removed

- `seq.Timeouts`, `seq.Tensors`, `timeouts=` and `tensors=` on `@seq.policy`, and the settings `timeouts.request`,
  `timeouts.episode_idle`, `timeouts.startup`, `alerts.error_rate` and `alerts.p95_ms` are gone.

## 0.56.0 — 2026-11-03

Upgrade to 0.56.0, as the platform refuses older versions: a robot's worker starts near it when it connects, every
version is kept until you delete it, and billing is postpaid.

Needs sequence-base 0.8.3 or later; `pip install -U sequence-ai` brings it.

### Added

- `max_wait_for_batch=` on `@seq.policy` sets how long a robot may wait for its batch.

### Changed

- A `@seq.concurrent` policy's infer is handed its batch stacked, arrays along a new first axis and text as a list,
  unless it sets `collate=False`.

### Removed

- `@seq.reset`, `seq.collate`, `seq.uncollate`, `group_by=`, `seq policy freeze`, `seq benchmark freeze`,
  `seq.policy_freeze`, `seq.benchmark_freeze`, `freeze=`, `deps=`, `io=`, `family=`, `engine=`,
  `seq account delete --confirm`, the `seq deploy` flags `--freeze`, `--hours-per-day`, `--starts-per-day`, `--robots`,
  `--max-gpus` and `--timeout`, and the `seq eval run` flags `--policy-gpu` and `--timeout` are gone.

## 0.55.1 — 2026-11-02

What you deleted stays deleted: an eval, a list or a report says so when what it ran is gone, and `seq eval report
--records` saves each episode's record.

### Changed

- `seq eval report --records DIR` saves every episode's record - what its policy was sent, its cameras as video, and
  each answer - where `--videos` and `--trajectories` said every eval kept none: an eval keeps that one record, and
  those two flags are gone; `seq eval replay` plays an eval as the console's Replay does now, with its Plan line for an
  eval through a planner.
- A policy, benchmark or adapter deleted since an eval ran is said so beside its name - "(deleted)" - in `seq eval
  report`, `seq eval ls`, `seq benchmark evals`, `seq adapter evals` and `seq adapter ls`, and such an eval offers no
  `--rerun-failed`.
- `seq volume put` resumes a stopped upload only into the volume it began for: one deleted meanwhile, or deleted and
  made again, starts over.

## 0.55.0 — 2026-11-01

An eval can run through a planner, a delete is permanent, and every version of a policy or a benchmark is kept until you
delete it.

### Added

- `seq eval run <planner>` runs the policy its planner plans for, with the planner beside it on the same machine, and
  `--policy` picks one when the planner plans for more than one; the report says the plans it wrote and what its model
  calls cost. A benchmark may also run on a T4 or an A100.

### Changed

- `seq policy rm`, `seq benchmark rm`, `seq adapter rm` and `seq volume rm` delete at once and for good, and the name is
  free, so `--purge` and `seq storage purge` are gone; what a policy captured stays as a dataset until you delete it with
  `seq volume rm`. Every version of a policy or a benchmark is kept: `seq policy rm <name>@vN` deletes one, and
  `seq deploy --override` (in place of `--replace`) deletes the version it replaces once the new one serves.

### Fixed

- `add_local_python_source` no longer runs the module on your machine, so what it imports only needs to be in the
  image, and weights in named parts show every part with its size in `seq deploy --dry-run`, `seq policy ls` and
  `seq policy versions`.

## 0.54.2 — 2026-11-01

A robot no longer waits at an episode's end for a new version's machine, an act no longer waits behind your robot's own
busy threads, new machines are ready sooner, a stuck worker is replaced, and one storage limit you can raise yourself
covers everything you keep.

### Added

- `seq account set --storage-limit 500GB`, or your Account page, sets your own storage limit, any size, and you are told
  as you near it. `seq policy rm <name> --purge --yes` and `seq benchmark rm <name> --purge --yes` delete one for good now;
  `seq storage purge --yes`, or Delete on the console's Storage page, does all you deleted that is still kept. Otherwise
  `seq volume ls` says the day its files are removed.

### Changed

- A robot keeps its worker while a new version's machine starts, so `end_episode()` no longer waits for one. An eval's
  policy and benchmark share one machine when they fit, it bills no machine it gave no work, and a benchmark's image is
  built once as it is registered, so the eval never waits for a build. `seq eval run` and `seq eval status` say what an
  eval waits on before its first episode and about how long is left, and the dry run's time counts its machines' start,
  which is not billed. Each deploy's image save is now billed per GB sent, and `seq deploy --dry-run` says the price.

### Fixed

- `seq volume rm deps` deleted the rest of your storage with it, your evals' recordings among them: it now deletes only
  your version dependencies. `seq eval rm` now deletes the eval's recorded files as it says, and recordings whose files
  are gone stop being billed.

## 0.54.1 — 2026-10-31

A robot can connect through a planner, a new version's check machine stays on as its first worker, and deploys are
faster; 0.54.0 and older are refused, so upgrade with `pip install -U sequence-ai`.

### Added

- `sequence_ai.connect("<planner>", policy="<policy>")` connects a robot through a planner, which reads its prompts and
  tells its policy what to do; `act()` raises `WaitingForPlan` until the first plan.

### Changed

- A new version's check machine stays on as its first worker, so its first robot's acts are warm, and stops after its
  idle time with no robot connected.
- A version whose weights did not change reuses its earlier version's copy and saves only what changed in its image,
  and `weights="hf://org/repo@<rev>/<path>"` copies only that folder or file.

## 0.54.0 — 2026-10-30

A robot now talks to its policy over one stream only, and `seq deploy --dry-run` tells you when a policy may not fit
in the memory it asks for.

### Changed

- A robot's observations, acts and episode ends all go to its worker over one stream; the request-by-request path is
  gone. When something between the robot and the platform blocks WebSocket, `connect()` says so and what to allow.
  An older SDK is refused with a message to upgrade, and a policy deployed before this release is told to deploy again.

### Added

- `seq deploy --dry-run` warns when a policy's `memory=` is smaller than its weights, before the deploy rather than at
  load.

## 0.53.1 — 2026-10-30

Stopping a robot or taking it over now covers the act on its way, an eval's report says when its machines were
reclaimed, and the messages about your robot say what actually happened.

### Added

- `seq eval report` says how many of an eval's machines were reclaimed mid-run and started again, and how many episodes
  ran again; the lost part is not charged.

### Fixed

- A robot stopped or taken over while an act is on its way is handed its hold or the person's chunk, never the policy's
  answer, and `on_resume` waits until the arm has something to play; a console also reaches a robot that starts
  observing right after `connect(teleop=True)`.
- A robot's notices and `seq robot status` say what happened: no notice when it gave its seat back itself to connect
  again or in `wait_until_ready()`, whose next poll seats it again; no lost keepalive blamed while the platform hears
  it; a far robot told to move hears why, not that its worker is leaving; and the stretches with nothing to play that
  already ended are counted apart from the one under way.

## 0.53.0 — 2026-10-30

The platform now hears your robot between acts, tells your code the moment the arm has nothing left to play, and shows
how each robot's connection is doing.

### Added

- A Policy sends its worker a heartbeat from its first `observe()` or `act()` on, so the platform can tell a robot that
  is alive from one whose loop is stuck; `connect(on_stale=, on_resume=)` calls your code when the arm runs out of
  valid answers to play and again when it has one.
- `seq robot status` shows each connection's link - its round trip and upload time as its worker measured them - and
  `seq policy status` its robots' connects of the last day: how many, how fast to the first answer, and where the
  others stopped.
- `seq models` shows each model's context and the inputs it takes, `seq eval ls --adapter NAME[@vN] --status STATE`
  lists an adapter's evals in one state, and the `seq.*_logs` functions take `since=0` as the log's start.

## 0.52.1 — 2026-10-29

The CLI shows times in your account's time zone and clock, says what the platform did when you sign in or out, and
checks that a robot key's limit and expiry took.

### Fixed

- `seq account set --time-zone/--clock` sets the times every `seq` command prints, not only the console's; `seq logout`
  and a new `seq login` end your old sign-in on the platform or say they could not, and the sign-in and payment links
  print before a browser opens - none opens over SSH.
- `seq robot add --limit/--expires` checks the key came back with them, `seq robot set --limit 0` is refused (`none`
  lifts a limit), `seq billing top-up` waits for its own payment, and a command the platform does not take yet says so
  rather than "Method Not Allowed".
- A robot already connected gets its standby within a minute once its deployment keeps a spare worker, and
  `wait_until_ready()` waits on through a ready poll the platform did not answer in time; `seq` writes each line as it
  prints it in a script or a pipe, and a chat answer spent on reasoning alone warns why it is empty; `seq policy ls`
  shows dev or production, `seq account` its id and `seq eval ls --adapter NAME@vN` one version's evals; and the
  `seq.*_logs` functions take a time as epoch seconds or a datetime.

## 0.52.0 — 2026-10-28

Sign in with `seq login` and do from the command line what the console's pages do; an eval's replays open in a 3D
player on your own machine.

### Added

- `seq login`, `seq key`, `seq billing` and `seq account` do what the console's Keys, Billing and Account pages do - a
  promotion code too, with `seq billing redeem CODE`; a robot key takes an expiry and a spending limit (`seq robot add
  --expires/--limit`, `seq robot set`), `seq robot status` and `seq planner ls|status` show what the Machines page
  shows, and every log pages back with `--before` - each with its `seq.*` function.
- `seq eval replay EVAL_ID|FILE` opens an eval's replays in the console's 3D player on your own machine - turn, zoom
  and scrub - and `seq.read_replay(path)` reads a replay file as arrays.

### Fixed

- A robot whose worker is lost goes on with its episode on its standby; `seq policy status` says why a worker of your
  warm hours, your minimum or a spare runs and stopped, `seq policy rm` names each key it stops by its kind, and
  `seq --json eval cancel` prints the platform's answer.

## 0.51.11 — 2026-10-28

A robot says where its worker runs and why, and `seq usage` and `seq eval report` show how each robot's link went.

### Added

- When a robot connects or moves to another worker, it says about how far away that worker is when it is far;
  `seq policy status` says under each robot why it sits on its worker.
- `seq usage --policy` lists each robot by the key it connects with - its acts, errors, round trips and on-time - and
  `seq eval report` shows the link between the benchmark's and the policy's machines.

### Fixed

- A run a robot leaves open when its process exits still ends, so `seq usage` shows its on-time; a read told to wait
  (429) tries again as asked, up to three times; and timing reports go every 5 s, so they no longer use up the key's
  requests per minute.

## 0.51.10 — 2026-10-28

A teleoperated robot's audit says who drove it.

### Fixed

- `seq audit` names the operator of a teleop session beside its robot key, and `sequence_ai.teleop()` sends its
  operator when it connects.
- `sequence_ai.teleop()` needs no `robot=`: the key already names its robot.

## 0.51.9 — 2026-10-27

`seq policy status` counts the workers running or starting, and says when a spare worker was stopped at no cost to you.

### Fixed

- `seq policy status`'s fleet line counts only the workers running or starting; a stopped one is still listed below
  with why it stopped.
- A second worker started for the same place is stopped and not billed, and `seq policy status` says so.

## 0.51.8 — 2026-10-27

A robot that reconnects keeps its episode, and robots move to a new version sooner.

### Fixed

- A robot that reconnects to the worker it was on keeps its episode: its acts no longer stop for up to a minute after
  its connection drops.
- A robot moves to a new version, or back to an earlier one in a rollback, about two seconds sooner: as soon as its
  worker says it is leaving.
- `seq robot revoke <id>` names the revoked key by its own last four characters, and `help(seq.planner)` shows the
  sample a planner's build checks.

## 0.51.7 — 2026-10-27

A person can watch a robot and drive it from a console of their own, and you can see, download and delete what you store.

### Added

- `sequence_ai.teleop(policy, robot=..., key=...)` watches a robot's cameras, takes it over, sends it actions, stops it
  and hands it back to its policy; a robot that `connect(teleop=True)` takes them, and `seq.ask_human(reason=...)` lets
  a planner ask a person for help.
- `seq storage` and `seq volume files`, `get` and `rm`: what you store against your plan's limit (Starter 100 GB, Team
  2 TB), and each file to download or delete.

### Fixed

- `seq policy data export --format lerobot` writes a dataset LeRobot reads and trains on: at the policy's hz, with
  LeRobot's column names, each frame's task, and who drove it.

## 0.51.6 — 2026-10-27

A robot's acts and observations share one connection, a policy can run in a region you choose, and robots reach a new version within seconds.

### Added

- `@seq.policy(region=...)` and `seq deploy --region`: `us-west` or `us-east` starts a policy's workers in that
  region alone, a robot waiting while no card there is free; `auto`, the default, starts each robot's worker on the
  closest GPU available.

### Changed

- `seq secret rm` refuses a secret a deployment still uses, naming the deployment; `--force` deletes it, and that
  deployment's workers stop serving. A secret set again reaches every worker, the ones that start later too.

### Fixed

- A `@seq.policy`, `@seq.benchmark` or `@seq.adapter` class written in a script run as `python file.py`, in a
  notebook or inside a function runs there as it did before the decorator; `seq deploy` still refuses one it cannot
  import, saying why.

## 0.51.5 — 2026-10-27

Where a class keeps its episodes follows what its methods take, as the docs say.

### Changed

- A class whose `@seq.observe` and `@seq.infer` methods both take `episode` keeps its episodes in `episode.state`, as
  the docs' example does: `seq deploy` says they are handed to observe and infer, no longer kept on the class.
- A class with an `@seq.reset` method keeps its episodes on itself even when its infer takes `episode`: a reset is
  handed nothing, so what it clears is the class's own.

## 0.51.4 — 2026-10-27

A policy says how its robots play its answers with two numbers, and a copy's robots fall into one batch when there is
time to wait for them.

### Changed

- `@seq.policy(action_chunk_valid_len=N, action_chunk_replan_at=k)` in place of `action_chunk_len` and
  `action_chunk_exec_len`: an answer's first N steps are valid, and its robot asks for the next one k steps after it sent
  the act, playing the rest meanwhile; the old names are refused saying the new ones. A copy seats more than one robot
  only when k is below N, and `seq deploy` says how many from the time between them.
- `--latency-ms` and `latency_ms=` are gone: an eval asks for the next answer at step k and switches to it at step N,
  the world held still until it comes.
- Requires sequence-base 0.7.0 or later.

## 0.51.3 — 2026-10-26

A planner is a class of its own that plans for the policies and planners it names, teams and `observations=` are gone,
and a robot's observations keep moving on a slow or idle line.

### Added

- `@seq.planner(members=[...])` with one `@seq.plan` method, `def plan(self, group)`, deployed with `seq deploy` as a
  policy is; `sequence_ai.planner(name).observe(...)` for what only a planner reads, such as a site's iPad; and
  `seq planner key add <planner> --member <name>` (and `list`, `revoke`): one key for each member of a planner, a
  deployed member's held by the platform.

### Changed

- `@seq.team`, `sequence_ai.team(...)`, `seq team key`, `@seq.plan` on a policy, and `@seq.policy(observations=...)`
  with `seq.Observations` and `seq.Stream` are gone; each says what to write instead. Deploying needs sequence-ai
  0.51.3; a robot of an older one connects and acts as before. `seq robot add | list | revoke` name a robot key by its
  policy's tier: a robot develop key or a robot production key.

### Fixed

- A big observation on a slow line is no longer cut and sent again, a robot's connection stays warm while it acts, the observations' connection
  opens on the first observe() so the acts after it find it open, an observation's arrays go compressed when that
  saves time, and an act that had to send its observations again says how long it waited. On Linux, the first large
  observation says once how to keep the connection's window after a pause. A CPU worker's estimate says it is billed
  from when it starts, a build error in a list names its step once, a build check that called no act says only loading
  was measured, and an observation past 1 MB points to `sequence_ai.Video`.

## 0.51.2 — 2026-10-26

`seq benchmark ls` shows the driver a benchmark runs with, an eval adds no latency unless you set one, and a robot takes
its spare worker sooner.

### Added

- `seq benchmark ls` and `seq benchmark status` show the driver version of a benchmark that names one, as
  "L4 · driver 580.178.04".

### Changed

- An eval's latency is 0 unless you set `--latency-ms` or `latency_ms=`; the platform estimates none.

### Fixed

- A robot whose policy keeps spare workers takes one soon after it is ready, where it could wait over a minute. An
  official template's `seq deploy` no longer says its lock is not read, a team's says its version, template notes read
  as sentences, a policy that does not batch is no longer said to serve "0 batch(es)", and `seq deploy --dry-run` says
  "kept on one copy" where it said "none kept" of an episode held on one copy.

## 0.51.1 — 2026-10-25

A team plans for the robots of several policies at once, a class builds itself in its constructor, and a robot's video
plays on through a lost frame.

Needs sequence-base 0.5.1 or later; `pip install -U sequence-ai` brings it.

### Added

- Teams: `@seq.team(policies=[...])` with one `@seq.plan` plans for the robots of several policies, a group of them at a
  time; a robot joins a group with `sequence_ai.team(name, group=...)`, and `seq team key add | list | revoke` issues the
  team key a site's iPad observes its group with.

### Changed

- `@seq.load` and `@seq.setup` are removed: a policy loads its model and a benchmark builds its worlds in `__init__`, and
  `init=` hands it what the platform fills in - `"{weights}"`, `"{num_worlds}"`, `"{policy.hz}"`. Each refusal writes the
  method as the constructor it becomes; a benchmark registered with `@seq.setup` is registered again with `seq deploy`.
- A robot's video reaches its policy sooner, several frames on their way at once, and a frame lost on the way no longer
  ends its episode: the policy reads on from the stream's next keyframe. A robot whose policy keeps a spare worker gets
  it as soon as one is up.

## 0.51.0 — 2026-10-25

A policy declares its control loop and the batch sizes it serves, a benchmark is the environment as it is, a
deployment's settings change without a redeploy and `seq deploy --dry-run --robots N` prices N robots at once, a
robot whose copy of the policy stops answering goes on at once, its episode with it, on a spare copy the deployment
keeps (`buffer_workers`), each robot
connects with a key of its own, and a robot names nothing of the
policy's.

Needs sequence-base 0.5.0 or later; `pip install -U sequence-ai` brings it.

### Changed

- `@seq.policy(hz=..., action_chunk_len=..., action_chunk_exec_len=...)`: the control rate, and how many steps an answer
  holds and how many of them play, are the policy's to declare - `hz` to deploy - and `@seq.concurrent(sizes=[1, 2, 4])`
  lists the batch sizes its act function is called with; `max_concurrent=` and `dynamic=` are refused. A benchmark is
  `@seq.benchmark(tasks=..., seeds=..., max_seconds=..., driver=...)` with `@seq.setup`, `@seq.reset` and `@seq.step`,
  the environment as it is; one registered before this release is registered again with `seq deploy`.

### Added

- `seq policy settings <name>` and `seq policy set <name> KEY=VALUE ...`: every setting of a deployment, where its value
  comes from and when a change takes effect, changed at once, all of them or none; `seq policy scale`, `params`,
  `budget`, `alerts` and `capture` are settings now, each refused in words that give the new form
  (`seq policy set <name> max_gpus=4`, `params.<name>=VALUE`, `budget.monthly_usd=USD`, `alerts.webhook=URL`,
  `capture=on`). `seq robot add --policy <name>` gives a robot a key of its own, printed once (`seq robot list`,
  `seq robot revoke <id or last four>`); `seq prod promote <name>`, run with a production key, makes a dev policy a
  production one; `seq policy fork <name> <name>-next` copies a policy - its code, settings and weights - into one of
  its own, the way to try a version first now that `seq policy traffic` is refused. From Python:
  `seq.policy_settings()`, `seq.policy_set()`, `seq.robot_add()`, `seq.robot_list()`, `seq.robot_revoke()`,
  `seq.prod_promote()` and `seq.policy_fork()`; `sequence_ai.scale()` points to `seq.policy_set()`.

### Removed

- The robot-arm preset, and every keyword a robot gave of the policy's: `sequence_ai.observation()`, `Observation`,
  `ImageFrame`, `Proprioception`, `ActionChunk`, `policy.prepare_image()`, `to_command()`, `to_commands()`,
  `policy.contract`, `policy.set_instruction()`, `policy.instruction`, binary frames (`policy.act_format`,
  `SEQ_ACT_FRAMES`), `act(steps_left=, action_horizon=, return_world_prediction=, robot=, params=)` and
  `connect(control_hz=, params=, validate=, expect=)`. A robot hands what it observes, its instruction too, to
  `policy.observe(x)` as it is, `act()` returns what the policy's act function returned, and
  `sequence_ai.resize_image()` fits a frame; each removed name is refused saying what to write instead. A robot on
  0.50.0 or earlier that connects with `expect=` is refused by its own SDK before its first act: upgrade to 0.51.0 and
  leave `expect=` out.

## 0.50.0 — 2026-10-24

A policy's planner runs beside its act function, a robot's episode keeps its last minute, and capture is one switch that
keeps every episode whole.

### Added

- `episode.state["seq.observations"]` and `episode.state["seq.actions"]`: each observation a robot sent, at its step,
  and each return of the act function, at the step of the newest observation before it, kept in the robot's episode for
  about its last minute.

### Changed

- `@seq.plan(every_s=, wake_on=)` marks `def plan(self, episode)`, plain or async: it is called every `every_s` seconds
  after a robot's last plan began, once the robot has sent something new, and at once for an observation that holds a
  key `wake_on` lists. What it returns is kept in `episode.state["seq.plans"]`; the act function takes `episode` and
  reads the newest as `episode.state["seq.plans"][-1]["value"]`. `plan=`, `robot=`, `max_concurrency=` and
  `max_batch=` are gone, refused in words that say what to write instead.
- `seq policy capture <name> on | off`: on keeps every episode whole, its frames too, and `seq policy data export`
  includes what the policy kept in `episode.state` at each episode's end; `--rate`, `--images` and `--off` are gone,
  refused in words that give the new form.

## 0.49.0 — 2026-10-24

A robot plays its actions in a loop of its own, and a policy marks its methods by decorator alone: `run()`, the `Player`
and the method names on `@seq.policy` are gone.

### Removed

- `policy.run()`, `sequence_ai.Player`, `RunOutcome` and `Answer`: `act()` returns what the policy's act function
  returned as it returned it; a robot-arm policy's `act()` sends the newest observation `policy.observe(obs)` kept and
  returns its `ActionChunk`, and `act(obs)` is refused.
- `infer=`, `observe=`, `reset=`, `end=`, `sample=` and `make=` on `@seq.policy`: mark the methods `@seq.infer`,
  `@seq.observe`, `@seq.reset`, `@seq.on_episode` and `@seq.sample` - for a class of your repository, in a subclass of
  it - and build what `make=` built in a class's constructor; `seq deploy` writes the subclass out for you. A method
  takes `episode` where it took `episode_id` (`episode.id`), and `@seq.on_episode`'s is `(self, episode)`.
- `connect(embodiment=)`, `@seq.policy(embodiments=)` and execution feedback (`act(feedback=)`, `seq.Feedback`): what a
  robot is, and what it was playing, go in its observations.

## 0.48.1 — 2026-10-24

`Video`, `Depth` and `Tactile` reach a class that names its `observe=` method, and `seq deploy --dry-run` answers as the
deploy would in two more cases.

### Fixed

- `policy.observe()` of a `sequence_ai.Video`, `Depth` or `Tactile` item works for a policy that names its `observe=`
  method or declares `observations=seq.Observations(every=1)`; before, it was refused. A policy that reads some steps
  and not others still refuses them, saying why.
- `seq deploy --dry-run` under the name of a deployment you just deleted ends as the deploy would, with a new deployment,
  instead of failing after saying the platform accepted it.
- `init=` naming a part that `weights=` does not have, as `"{weights.nope}"`, is refused by `seq deploy` and its dry run,
  naming the part and the parts there are; before, the build failed on the platform.

## 0.48.0 — 2026-10-24

Every input goes through `observe()` and `act()` carries none, and a robot can send its camera, depth and touch data
compressed.

### Added

- `sequence_ai.Video`, `Depth` and `Tactile`: wrap an item of what you observe, and it travels compressed and reaches
  your policy as it was sent (`pip install "sequence-ai[observe]"`, Python 3.10 or later).
- A sample episode (`sample=`) is the robot's own calls in order, `("observe", x)` and `("act",)`: `seq deploy` plays it
  on the card and says how long the first act and the ones after took, and the peak GPU memory.

### Changed

- For a policy that names its methods, or one written with `@seq.infer` that takes one act at a time and plans nothing,
  `policy.act()` carries no data: hand inputs to `policy.observe(x)` first. With no `episode_id` the calls go under the
  handle's current episode, and what the act function returns comes back as it is, arrays with their dtype and shape.
  A policy deployed before this takes `act(x)` until `seq deploy` builds it again.

## 0.47.0 — 2026-10-24

A class you already have deploys as it is: its factory function, its methods' named inputs and its torch tensors.

### Added

- `make="package.module:function"` names the function that builds a policy, and `seq.policy(...)(Cls)` in a file of
  your own declares a class imported from elsewhere, so the class's own files stay as they are.
- A named method that takes several required inputs is handed an act's dict by key; a missing or extra key is refused,
  naming it.

### Changed

- An answer's torch tensors reach the robot as numpy arrays of the same dtype (bfloat16 and float8 as float32), and
  `seq deploy` warns when `infer=` names a method that answers one action a step, such as `select_action`.

## 0.46.0 — 2026-10-24

`seq deploy` says what a policy's declarations make of it before anything is built, and installs a project's named
requirements file.

### Added

- `seq deploy` and its `--dry-run` say what a policy reads of each observation, how its answers play, whose its
  episodes are, what its build check acts on and how many robots a copy seats - and, once, what to add when a policy
  that could seat several robots a copy seats one because nothing times it: `sample=`, or an observation contract.
- `seq.Image.from_project(requirements="requirements-gpu.txt")` names the requirements file a project installs from.

### Changed

- `seq deploy` installs a folder's one `requirements-<name>.txt` when it has no other dependency file, and of several
  asks you to name one.

## 0.45.1 — 2026-10-24

A policy that declares `observations=` is handed the same inputs on a robot as in an eval, and `seq deploy` says how long
its `sample=` episode took.

### Fixed

- A policy that declares `observations=` and reads each act's own step alone - `seq.Observations({"head":
  seq.Stream(...)})` - is handed `{"observations": [...], "steps": [...]}` on a robot, with only the keys it declares,
  as an eval hands it; before, a robot's act reached `infer` as it was sent, every key in it. A robot on an older
  `sequence-ai` gets the same, its acts' steps counted 0, 1, 2, ... each episode; a policy deployed before this gets it
  once `seq deploy` builds it again.
- `seq deploy` says how long a policy's `sample=` episode took, where it said no act was called, and the platform's
  hints no longer ask for a `sample=` the policy has.
- A policy's own inputs that hold numpy scalars - a `bool_`, a complex, a `timedelta64`, a `longdouble` - reach it as
  such instead of failing the act.

## 0.45.0 — 2026-10-24

A policy's own inputs keep their numpy arrays' dtype and shape, and its `observe=` method can be handed each frame's step.

### Added

- `@seq.policy(observe="...")` naming a method that takes `step` is handed each frame's step in its episode, from 0 each
  episode; `seq deploy` checks the method takes it after the observation or by name.

### Fixed

- A policy's own inputs that hold numpy arrays reach it with each array's dtype and shape, as bytes do, and an answer's
  arrays come back as arrays - before, `act()` could not send them; to a policy deployed before this, arrays go as JSON
  lists, with one warning.
- A policy that names its `observe=` method and declares a key read every few steps, or a window with gaps, has its acts
  served instead of refused; after the copy holding an episode stops, the new episode counts its steps from 0 and is
  handed none of the old one's observations.

## 0.44.2 — 2026-10-24

`observe()` as a robot's first call waits for a worker that is starting, as `act()` does.

### Fixed

- `policy.observe(...)` made before any act - the call that connects - waits out a worker that is starting, or a place
  in line, within `startup_timeout_s` (0 still raises at once) instead of raising `Unavailable`; once connected, a frame
  never waits.
- `policy.observe(...)` while its worker restarts mid-episode keeps the observation for the episode's next act, which
  waits for the worker and sends it, instead of raising `Unavailable`.

## 0.44.1 — 2026-10-24

A policy of its own inputs plays as its `seq.Actions` declares, with no `actions_of=`.

### Fixed

- `run()` and a `Player` play the rows each answer's `seq.Actions(key=...)` names, up to its `open_loop_horizon`, at
  its `hz` - else the default: a dict or a list of numbers is one action, a list of rows of one length plays row by
  row; `control_hz=` and `absolute=` no longer need `actions_of=`.
- `answer.rows` and `answer.spare` read such an answer's rows the same way, and a `Player` plays one you hand it.

## 0.44.0 — 2026-10-24

`seq eval report` says what an eval's own measurements say is worth declaring.

### Added

- `seq eval report` prints the platform's hints for an eval as `hint:` lines under the policy's load.
- A run's report says the step its chunks take within one and how long one plays, so the platform's hints about a
  jump between two chunks and about chunks running out are said only where they apply.

### Fixed

- A `Player` on a policy that reads steps before an act's own no longer sends, near its run's end, a frame that no act
  reads.

## 0.43.0 — 2026-10-24

`seq policy status` and `seq deploy` say what a deployment's own measurements say is worth adding to it next, under the
figure each comes from.

### Added

- `seq policy status` prints each of the platform's hints as a `hint:` line under the figure it comes from - batching,
  the build check, the robots waiting - and an `on time:` line with the stalls, its hints under it; `seq deploy` prints
  its build's after its check.
- A run's report says the settings it played its chunks by (`lookahead`, `smooth_seam`, `max_age_s`, `aligned`), so a
  hint never asks for one a run had set.

### Changed

- A `Player` on a policy that reads steps before an act's own sends each of those frames once, as it is made, also
  when its acts come at a changing spacing.

## 0.42.0 — 2026-10-23

A policy can be handed what the robot was playing when it sent each act, and a robot plays a chunk that starts at its
observation's moment from the row that is now.

### Added

- An `@seq.infer` that takes `feedback: seq.Feedback` is handed, with each act, the rows the robot had not played,
  the steps it expects to play before the answer is back, how many it had played and the last one; a `Player`,
  `run()` and an eval send it, and `act(obs, feedback=...)` sends your own.
- `aligned=True` on `seq.ActionContract` or `seq.Actions`: a `Player` and `run()` take each answer as it lands and
  play it from the row that is now, the rows that went by while it was inferred skipped, and `Player(policy,
  aligned=...)` and `run(aligned=...)` say it for one loop.

## 0.41.0 — 2026-10-23

A policy can say what it reads and answers, a robot sends only the steps its acts read, and a policy that keeps its
episodes on the platform can run its acts together.

### Changed

- `@seq.policy(observations=, actions=, tensors=)`, with `seq.Observations`, `seq.Stream`, `seq.Actions` and
  `seq.Tensors`, replace `own_observations=` and `own_actions=`: `observations=seq.Observations(every=1)` takes every
  observation since the last act, and `actions=seq.Actions()` plays an answer a row a step.
- A policy whose observations read a window of past steps (`at=`) or keys fed every few steps (`every=`) is handed
  those steps by its worker, and `policy.observe()`, `run()` and a `Player` send only the steps its acts read.
- `@seq.concurrent` beside an infer that takes `episode` hands it `episode: list[seq.Episode]`, one for each
  observation; when a batch raises, acts at their episode's start run again alone and the other episodes end, and a
  robot on 0.41.0 goes on in a new one.

## 0.40.0 — 2026-10-23

The control loop comes apart into `run()`, a `Player` for a loop of your own and `act()` for one request, and a policy
can keep each robot's episode apart and batch its acts.

### Changed

- `predict()`, `next_action()` and `act("instruction", observe=, act=)` are gone: write `act(obs)`, which returns an
  `Answer`, `sequence_ai.Player(policy)` for a loop of your own, or `run(observe, step, instruction=...)`, which now
  needs `max_seconds=` or `max_actions=`.
- `@seq.policy(streaming=)` is gone, worked out from how the policy is written: an `@seq.infer` that takes `episode`
  is handed that episode's `seq.Episode`, so one copy keeps several robots' episodes apart, and
  `policy.observe(obs, episode_id=...)` sends each observation as the robot makes it.
- `seq.collate` and `seq.uncollate` turn a `@seq.concurrent` policy's acts into one batch and its answer back, and
  when a batch raises, only an act that fails on its own gets an error.

## 0.39.0 — 2026-10-23

`seq deploy` takes a folder and makes its image from the project's own dependencies, a robot goes on in a new
episode when its policy's copy stops, and an eval's estimate says what it will likely cost.

### Changed

- `seq deploy [folder]` (`.` by default) deploys the folder's one `@seq.policy`, `@seq.benchmark` or `@seq.adapter`
  class (`--name` picks one of several) and replaces `seq deploy <file>.py`, `-m` and `--entry-only`; a `.env` stays
  on your machine unless a `!.env` line uploads it.
- A policy that writes neither `image=` nor `deps=` gets an image made from its project's own dependency files.
- When the copy of the policy holding an episode stops, the robot goes on in a new episode with a warning;
  `policy.end_episode()` ends an open episode, and `close()` ends one left open.

## 0.38.17 — 2026-10-21

Freeze a version to rebuild it from your own storage, and deploy a class that runs locally by naming its own methods.

### Added

- `@seq.policy(freeze=True)`, `seq deploy --freeze` and `seq policy freeze NAME[@vN] [--off]` (and the benchmark
  ones) keep a version's base and what its build installed in your storage, at $0.12/GB-month, so it can be built
  again exactly as it is.
- `@seq.policy` can name a class's own methods (`infer=`, `observe=`, `reset=`, `end=`) and its constructor's
  arguments (`init=`, `make=`, `seq.config`): a class that runs locally deploys with one decorator.

### Changed

- `connect()` and `wait_until_ready()` wait as long as the platform holds the start (1800 s when it says nothing) and
  say how far it got; a start whose machine stops while it loads ends at once, unbilled.

## 0.38.16 — 2026-10-21

Framework shortcuts are gone, a version no longer keeps a copy of what it depends on in your storage, and a worker's
start, its warmup included, runs within your own startup time.

### Removed

- `@seq.xpolicylab`, `seq port scaffold --robodojo` and `seq port scaffold --isaaclab`: wrap a policy class you already
  have with a plain `@seq.policy` instead.

### Changed

- A version no longer keeps a copy of what it depends on in your storage (0.38.15 did); your image can install a
  package too large to upload from where it is published, by its URL.
- A worker's start, its `@seq.warmup` included, has your `seq.Timeouts(startup=...)` (1800 s unless set) and ends at
  once when `@seq.load` raises; start time past what the default allows is billed.

## 0.38.15 — 2026-10-21

A version keeps what it depends on in your own storage, `seq port scaffold` writes a benchmark from your RoboDojo or
Isaac Lab checkout, and a policy of its own inputs and outputs is evaluated the way it declares.

### Added

- Each version of a deployment or benchmark keeps its own copy of what it depends on in your storage, so it can be
  rebuilt as it was; `seq policy versions` and `seq benchmark versions` say whether the copy is being kept or kept whole,
  and `seq volume rm deps` asks for `--yes` while versions hold copies there.
- `seq port scaffold --robodojo` (with `--envs N` for a batch) and `seq port scaffold --isaaclab <task>` write a benchmark
  folder from your own checkout; `@seq.benchmark(reset_together=True)` resets a batch of environments at once.

### Fixed

- `own_observations` and `own_actions`, and the ones `@seq.xpolicylab` declares for you, now reach your evals (0.38.14 did
  not send them); a client without numpy reads an answer's arrays as lists; a robot that waits past its time is told
  whether its GPU is held or still awaited; tables keep their columns apart.

## 0.38.14 — 2026-10-21

A policy of its own inputs and outputs takes bytes and arrays and is evaluated the way its own eval ran it, and an
XPolicyLab policy deploys as it is.

### Added

- `@seq.xpolicylab("XPolicyLab/policy/<name>", ...)` deploys a policy from an XPolicyLab checkout, with no code of your
  own around it.
- Inputs of a policy's own may hold bytes and numpy arrays (they travel as msgpack), and `@seq.policy(own_observations=,
  own_actions=)` has an eval send every observation since the last act and play the answer one action a step.

### Fixed

- An act waits as long as its deployment's request timeout (it waited 30 s), is not sent again while its worker still
  runs it, and a busy worker or a briefly busy service is retried instead of failing the call.

## 0.38.13 — 2026-10-21

A benchmark's Dockerfile builds with its context, a subclass keeps its parent's hooks, and `seq volume put` sends only
what changed.

### Added

- `from_registry` and `from_dockerfile` take `clear_entrypoint=True`, which drops the base image's `ENTRYPOINT`; and
  `seq deploy --dry-run` says how long the name's last version took to start and what its check cost.

### Fixed

- A benchmark's Dockerfile context ships with its registration, so its `COPY` finds what it names; a subclass of a
  benchmark or a policy has the hooks of the classes it is built on; and a class whose declaration is refused no longer
  stops the other classes of its file from deploying.
- `seq volume put` run again sends only the files that changed, and says the volume is already up to date when none did.

## 0.38.12 — 2026-10-21

`seq deploy --dry-run` checks a benchmark or an adapter on the platform, as it already checked a policy.

### Fixed

- A benchmark's or an adapter's dry run is checked by the platform as registering it would be: a missing assets
  volume, a name another class holds or a limit is said before anything is built, with the same error and exit code.
- `seq.Image.from_dockerfile` reads its Dockerfile and context next to the file that declares them, as `add_local_file`
  and `add_local_dir` already did, so `seq deploy <folder>/benchmark.py` works from any directory.

## 0.38.11 — 2026-10-21

`seq policy rm` and `seq policy storage` show small sizes as they are.

### Fixed

- Sizes under a gigabyte show to a tenth of a megabyte, as `seq volume ls` shows them: a 2.6 MB compile cache no longer
  reads "0 MB".

## 0.38.10 — 2026-10-20

`seq deploy` shows every line a build step prints, including the ones that arrive after the step ended.

### Fixed

- Lines a step printed late, such as what `@seq.load` printed, now show in `seq deploy`'s live view under
  "load, continued" instead of being left out.

## 0.38.9 — 2026-10-20

`seq policy ls` and `seq policy status` say when deploying the same code again brings a platform update.

### Changed

- A policy whose serving version was built before a platform update that reaches it only by a new build (on 2026-10-20,
  faster acts) is told so in `seq policy ls` and `seq policy status`, with the `seq deploy` command that brings it.

## 0.38.8 — 2026-10-20

`seq policy versions` and `seq benchmark versions` say more about each build.

### Changed

- `seq policy versions` says what changed in an image it rebuilt: its base image, Python, packages, environment
  variable names, commands or files.
- `seq benchmark versions` shows a failed build that a newer registration replaced, for a while, and the version that
  replaced it.

## 0.38.7 — 2026-10-20

`seq policy versions` and `seq policy logs` say more about each build.

### Changed

- `seq policy versions` shows a failed build that a newer deploy replaced, for a while, with the step it stopped in and
  the version that replaced it.
- In `seq policy logs`, a build's check machine points to that build: `seq policy logs <policy>@vN --build`.
- Every command's `--help` description starts with a capital letter.

## 0.38.6 — 2026-10-20

Every command's help says what it does, `seq volume` takes the names it lists, and a deploy and its logs say more.

### Fixed

- `seq volume show` and `seq volume rm` take a volume by the name `seq volume ls` prints; a policy's own copy of its
  weights is deleted with the policy, by `seq policy rm`.

### Changed

- Every command's `--help` starts with what the command does, and `seq policy rm` says "delete its version vN" where it
  said "take its version vN". Needs sequence-base 0.4.21.
- `seq deploy` says how long each build step usually takes and how many robots a worker seats, and `seq policy logs`
  says when a machine's bill ended on your own clock.

## 0.38.5 — 2026-10-20

Every command that reads now rides out a connection that fails, and `seq deploy` follows a build more briefly.

### Fixed

- `seq models`, `seq gpus`, `seq account` and every other command that reads now also ask again when the connection
  fails.

### Changed

- `seq deploy` no longer lists each uploaded file again while it follows the build, since it listed them before the
  upload; `seq policy logs --build` still shows every line. Needs sequence-base 0.4.20.
- `seq eval status` on an eval waiting for compute to free up says when it is expected back, or that the time is not
  known yet.

## 0.38.4 — 2026-10-20

Old argument names and the eval schedule are gone, and `seq policy rm` says first what goes with a policy.

### Removed

- `seq eval schedule` is gone, and `min_containers=`, `buffer_containers=`, `scaledown_window=`, `max_containers=` and
  `region=` are no longer arguments: write `min_workers=`, `buffer_workers=`, `idle_timeout=` and `max_gpus=`.

### Added

- `seq policy rm` lists the workers, robot keys, versions and storage it deletes before it deletes them (`--dry-run`
  lists them alone), and a deleted policy's captured data stays as a dataset that `seq policy data export` downloads.
- `seq policy logs` starts with the machines it covers and what an hour of each costs, `seq eval run --dry-run` splits
  its estimate into GPU, CPU and memory, `seq volume show <name>` says what uses a volume, and
  `seq benchmark source <name>[@vN]` downloads the code a benchmark version runs.

## 0.38.3 — 2026-10-20

A benchmark can load what all its evals share in `@seq.load`, apart from each eval's own `@seq.setup`.

### Added

- `@seq.load` on a benchmark takes only `self` and runs once on each machine, before `@seq.setup`; it opens no camera
  or window. Needs sequence-base 0.4.19.

## 0.38.2 — 2026-10-20

Commands that read, and a robot's first connection to its policy, ride out a connection that fails.

### Changed

- Every `seq` command that only reads asks again, up to three tries, when the connection to the platform fails or does
  not answer, and says what failed when it gives up; commands that change something are sent once. `seq policy logs
  --since <time>` reads back to that time, up to 5,000 lines.
- A robot opens its first connection to its policy in up to three tries, each on a new connection; when all fail, the
  warning says how many tries were made and the step the last one stopped in.
- `seq eval report` no longer prints the adapter's hash on its `ran:` line.

## 0.38.1 — 2026-10-19

Commands say more plainly what an object is made from, what an eval will cost and why something was refused.

### Changed

- `seq eval run --dry-run` adds a composite policy's planner cost and estimates a stopped policy too; `seq eval
  episodes` shows each metric in its own unit; `seq gpus` states the 60-second minimum.
- `seq benchmark upgrade`, `versions`, `status` and `cancel` say what changed in a sentence, that evals run the version
  that last passed its check until the new one passes, and a canceled registration as canceled; a folder you edited
  after `seq init` shows as the template it came from, "toy-policy v3 (edited)".
- `seq deploy` refuses a composite policy that would span machines and answers `instruction=` for each kind of policy;
  every `seq` command sends `User-Agent: sequence-ai-python/<version> (seq)`. Needs sequence-base 0.4.18.

## 0.38.0 — 2026-10-19

A composite policy plans each robot on a clock of its own and its plan can be anything, and `seq eval run --dry-run`
names the fastest way to run an eval within your GPU limit.

### Changed

- `@seq.plan` plans each robot `every_s` after its own last answer, the robots concurrently (`max_concurrency=`, 4 by
  default); `max_batch=N` plans the robots due together in one call, a list in and a list out. A policy with
  `@seq.plan` runs one copy on a worker: a `gpus_per_replica` that splits its cards into several copies is refused.
- `plan` returns any object, which `@seq.infer` receives as `plan=` (`instruction=` is refused, and the error says
  what to write); both may take `robot=`: the robot's own `robot.state`, and `robot.replan()` to plan it again at once.
- The dry run prints `fastest: <B> benchmark machines x <E> environments + <P> policy machines, <G> of your <L> GPUs:
  ~<time>, ~$<cost>` and, on the next line, the flags that run it (`--benchmark-machines`, `--envs`,
  `--policy-machines`).

## 0.37.19 — 2026-10-19

An adapter says which benchmark → policy pairs it converts between and an eval runs it only on those, and a run's
result is shown as its value alone.

### Changed

- `@seq.adapter(pairs=[(benchmark, policy), ...])`: each side a name in your account, `template:<name>` for anything
  made from that template, or `*`; `pairs="any"` for every pair. `seq deploy` refuses an adapter that declares none,
  and an eval whose benchmark and policy its adapter does not declare is refused before anything runs, the error
  listing the pairs it does declare.
- `seq adapter ls` lists each adapter's pairs, `seq adapter check --benchmark B --policy P` says whether it declares
  that pair, and an adapter prints without its class.
- `seq eval ls` and `seq benchmark ls` show a run's result as its value alone, in its metric's unit, under a heading
  named by the benchmark's metric; a run that failed reads `Fail`.

## 0.37.18 — 2026-10-19

Everything is written the newest way, and what only an older version needed is gone.

### Changed

- Removed: `@seq.policy(volumes=...)`, the retired `keep_warm=`, `container_idle_timeout=`, `allow_concurrent_inputs=`
  and `frames_per_chunk=` (now unknown arguments), an eval result's `clamped_by`, a decide result's `provider`, and the
  `seq robot` and `seq fleet` commands with `seq.robots`, `seq.robot`, `seq.robot_logs` and `seq.fleet`.
- `gpu=` takes one card: `gpu="L4"`, `gpu="H100:2"` for two of one type, or `gpu="cpu"`. A list is refused, and the
  error says what to write. A worker's price always counts its CPU and memory.
- The platform serves sequence-ai 0.37.16 and later; an older one is told to `pip install -U sequence-ai`.

## 0.37.17 — 2026-10-19

Registrations and evals stop the moment you cancel them, times print on this machine's clock again, and each setting
has one flag.

### Changed

- `seq benchmark cancel NAME` stops a benchmark's registration in flight, and `seq eval cancel` takes effect at once,
  a machine that is moving or waiting for its card included; nothing is billed after either. A GPU benchmark's machine
  that cannot draw its cameras moves to another three times at most.
- Every time the CLI prints is on this machine's clock, with the zone's name (`14:05 EDT`); `seq usage`, a policy's
  monthly budget and your plan's credit go by the billing period, the UTC month, and say UTC.
- The step limit is `--max-steps N` (`max_steps=`) and an idle worker's timeout is `--idle-timeout`;
  `--param eval.max_steps`, `--scaledown` and `seq eval run --compare` (`seq.eval(compare=)`: another policy is an
  eval of its own) are gone, and `seq.port.compare` is the function behind `seq port compare` (it was
  `seq.port.replay`).

## 0.37.16 — 2026-10-19

Each thing goes by one name, the one the platform and the console use, and each flag has one meaning; the old names
and spellings are gone.

### Changed

- Evals: `--policy-machines` and `--benchmark-machines` (`policy_machines=`, `benchmark_machines=`), `seq eval logs
  --machine`, `--spend-cap` on `seq eval run` and `seq eval schedule` (`spend_cap_usd=`), the new `--max-steps N` for
  the step limit (`max_steps=`), and `seq eval run POLICY` (`seq.eval(policy, ...)`).
- A version is always `NAME@vN`: `seq policy rollback NAME@vN`, `seq benchmark tasks NAME@vN`, `seq policy traffic
  NAME@v5=10 NAME@v4=90` and `NAME@vN --pin KEY`, and `upgrade --to TEMPLATE@vN`. `--csv` prints CSV and `-o PATH`
  writes it; `seq port export` and `convert` take `--trials N`, and `seq port compare` takes its scenes as arguments.
- Robot keys, max GPUs, the monthly budget and the spend cap are said by those names, every time the CLI prints is in
  UTC, every amount and price is written one way (a price by the hour, `$0.9612/h`), `seq usage --policy` gives the
  policy's spend with its storage as its page and its budget count it, a policy's model family is the one
  `@seq.policy(family=)` declares, and a new deployment's name may not contain a `.`.

## 0.37.15 — 2026-10-19

Each task has one CLI command: the duplicates are gone, with no aliases.

### Changed

- `seq usage` shows what your machines used and cost (this billing period, UTC; `--policy NAME`, `--since` / `--until`,
  `--csv`), in place of `seq billing export` and `seq policy usage`.
- `seq deploy --dry-run` checks the files and prices the policy, in place of `seq validate` and `seq policy estimate`.
- `seq policy versions` lists each version with its build, `seq benchmark versions` is new, `seq adapter source`
  replaces `seq adapter pull`, `seq init --list` and `seq eval ls --benchmark` replace `seq models --kind template` and
  `seq benchmark evals`, and a version is always written `NAME@vN`.

## 0.37.14 — 2026-10-18

Adapters and robot contracts drop their lossy, binarize and on_violation settings, a benchmark names the metric its
episodes succeed by, and `run()` can drive a policy with its own inputs and outputs.

### Changed

- Removed: `seq.AdapterKind`, `seq.AdapterTransform`, `seq.LossyTransform` and the transforms' `lossless=` and `lossy=`;
  a robot contract's `binarize` and `on_violation` (an action out of bounds is clipped); `seq benchmark compare`; and
  `--metric` on `seq eval run` and `seq eval episodes`.
- Added: `@seq.benchmark(success_metric=, metric_units=)`, `seq.tf.crop`, `seq.GpuRenderError`, `run()`'s
  `actions_of=`, `control_hz=` and `absolute=` for a policy with its own I/O, and `seq port` for the GPU porting
  commands that were under `seq benchmark` (`export`, `check-model`, `scaffold`, `compare --replay`, `convert`).
- `joint_positions` is optional, only absolute action spaces are smoothed between chunks, `seq.tf.action_project` only
  reorders or picks within one action space, values show in their declared units, and `seq eval report --csv` saves the
  console's CSV.

## 0.37.13 — 2026-10-18

A robot warns when its acts are much bigger than what its policy reads, `seq policy logs` names each machine by its
worker, and `seq policy estimate` shows a template's shared weights as parts that cost no storage.

### Changed

- A robot's act much bigger than what its policy reads (twice what its declared cameras read, or 1 MB for a policy with
  its own inputs) is warned about once a session; the act still goes as it is.
- `seq policy logs` names each machine by its worker, as `seq policy status` lists it (a0001, a0002, …), and
  `--worker` takes that name.
- `seq policy estimate` lists weights in named parts; a part an official template shares costs no storage.

## 0.37.12 — 2026-10-18

An eval's output gives no confidence interval or act latency, suites are gone, and `seq volume ls` shows a template's
shared weights at their size.

### Changed

- `seq eval report` and `seq eval status` print no confidence interval or act latency; `seq benchmark compare` gives no
  verdict and has no `--threshold`.
- `seq.Condition(suite=)`, `seq.conditions(suite_of=)` and `seq.SuiteAgg` are removed.
- `seq volume ls` lists a deployment that reads a template's shared weights at their size, "shared · not billed".

## 0.37.11 — 2026-10-18

`seq policy logs --build`, `seq policy builds` and `seq benchmark logs` say in their help that a build's log is kept as long
as its version is, and `seq benchmark logs --help` says what it shows.

## 0.37.10 — 2026-10-18

`seq policy logs` shows a policy's log as events: a line each for when, which machine, and what happened.

### Changed

- Each robot's acts in a run, and a print repeated many times, fold into one line that says when they ended; `--all`
  shows every act and print.
- What the policy printed while it loaded is marked `(setup)`, and what it printed on stderr `(stderr)`.
- `--worker` takes the machine's number as the log shows it, or the worker as `seq policy status` lists it.

## 0.37.9 — 2026-10-18

An eval runs on the card its benchmark was registered on, and `seq policy stop` says when a version is still building.

### Changed

- `seq eval run --benchmark-gpu` and `benchmark_gpu=` are gone; `--benchmark-instances` sets how many machines, each on
  the benchmark's card.
- `seq policy stop` says when a version is still building: it finishes and is checked as usual (its check billed), and
  it is the version that serves once you start the policy.

## 0.37.8 — 2026-10-18

A policy's access token can read its own policy's status, and a run that is stopped part-way is still counted in usage.

### Changed

- `seq policy status <name>` works with the policy's access token; listing, scaling, starting and stopping still need a
  full key.
- A run ended by SIGTERM, SIGHUP, the program's exit or `close()` reports its stalls; one ended by SIGKILL cannot.

## 0.37.7 — 2026-10-18

`seq policy builds` lists a deployment's builds, and `seq policy logs --build --version N` shows any version's build
step by step.

### Changed

- Each build says how long it took and why it was built: the files that changed, a new checkpoint, a template upgrade.
- Each step says how long it usually takes on this deployment.

## 0.37.6 — 2026-10-18

`seq deploy` shows each step of the build as it happens, with its time.

### Changed

- Each step (image, weights, waiting for a card, load, compile, snapshot, check) appears as it begins, with its own
  output and how long it took.
- A failed build says once which step failed, its last lines and, when the cause is certain, what to change.
- A ready build ends with the time of each step.

## 0.37.5 — 2026-10-18

`seq deploy` no longer fails when the platform has taken a new version while robots are connected: it says the build
has started and follows it.

### Changed

- When the platform takes a deployment but answers in a way this version cannot read, `seq deploy` says the build has
  started and how to follow it (`seq policy status <name> --wait`) instead of exiting with an error.
- `seq policy estimate` no longer bills storage for an official template's weights the platform reads from its own
  copy, or for weights in a volume you uploaded (billed as that volume); `seq gpus` names those templates.
- A robot waiting in line for a seat is told it is no longer in line when its deployment stops, instead of being told
  its seat was released.

## 0.37.4 — 2026-10-18

Adapters are no longer labelled lossy or lossless, and a new policy cannot declare `binarize` or
`on_violation="refuse"`.

### Changed

- `seq adapter ls`, `show` and `check`, and `seq eval report`, no longer show lossy or lossless; `lossy=` and
  `lossless=` are still accepted.
- A new `@seq.policy` that declares `binarize` or `on_violation="refuse"` is refused with how to do the same inside the
  policy; deployments made before keep working.
- Requires `sequence-base` 0.4.9 or later.

## 0.37.3 — 2026-10-17

`seq deploy` says that a new deployment's first worker stays on until its idle timeout, and is billed while it does.

### Changed

- `seq eval run --envs` says what a CPU benchmark runs when it is not given: one environment per core it declares, 16
  when it declares none.
- `sequence-ai` requires `sequence-base` below 0.5.

## 0.37.2 — 2026-10-17

`seq eval report` and `seq benchmark compare` read every episode of a large eval, not only the first 5000.

### Changed

- `seq eval report --csv`, `--trajectories` and `--replays`, and `seq benchmark compare`, page through all of an eval's
  episodes when it ran more than 5000 (with a platform from 2026-10-17).
- A benchmark's registration carries `task_descriptions` and `seeds_repeat` only when the benchmark declares them.

## 0.37.1 — 2026-10-17

`seq eval run` warns when a benchmark and a policy may not fit, and `seq policy logs` says why a refused act failed.

### Changed

- `seq eval run` and `--dry-run` print the platform's warnings, with what the machines' start costs when a run would stop
  at its first act; an act the platform refused is listed as `failed: r-b0381edd (refused: stopped, request
  r-48e71246)`, and `--rid` with the act's id shows the refusal.
- A robot moving to another worker no longer waits for its old worker to acknowledge the end of its episode.
- Warnings point at the line of your program that led to them; `seq adapter check` compares the action space and
  control rate too; `seq policy estimate` counts the billed time a worker runs after each use (`--starts-per-day`), and
  `--hours-per-day` takes 0 to 24.

## 0.37.0 — 2026-10-17

An eval says which of a benchmark's tasks it runs, how many times each, and on which seeds; there are no suites.

### Changed

- `seq eval run` and `seq.eval()` take `--tasks`, then `--trials 10` or per task (`--trials libero_spatial/3=20,*=5`;
  past a task's seeds they run again as repeated starts, unless `seeds_repeat=False`) and `--seeds 10-19`;
  `--param eval.max_steps=300` sets the most steps an episode runs. `--suite` is gone.
- `seq benchmark tasks <name>` lists each task with its seeds, episodes and description, and `seq eval episodes <id>`
  reads an eval's episodes a page at a time, by task, outcome or arm.
- `seq benchmark ls` and `status` say which template a benchmark comes from, and whether it is stable or beta.

## 0.36.14 — 2026-10-17

`seq policy usage` shows how often your robots' actions were on time, and their stalls.

### Changed

- A robot driven by `run()` reports how many of its action chunks acted on time and how many stalls it had, and the
  policy page and `seq policy usage <name>` show the on-time rate and the stalls.
- A robot moves to a newer version at its next episode boundary, and the line that says it will move names a latest time
  only when that is within two hours.

## 0.36.13 — 2026-10-17

Every request the platform refuses a robot is listed on its own line, with its time, request id, reason and hint.

### Changed

- `seq policy logs <name>` lists each refused connect and ready check of the deployment's robots, one line each (with a
  platform from 2026-10-17).
- `seq policy logs <name> --rid <id>` finds a refused request, or a connect, by its request id.
- An error the platform answered ends with why and its request id, for example `[stopped, request r-5a5a5a5a]`.

## 0.36.12 — 2026-10-17

`seq deploy` shows one more step of a version's first start, between loading the policy and checking one act.

## 0.36.11 — 2026-10-17

A robot whose worker is replaced no longer starts its next episode late.

### Changed

- The robot moves at the end of the first episode after the new worker has a place for it (with a platform from
  2026-10-17).
- Why it moves is said once, in one `[sequences]` line, with the time on your machine's clock.
- `seq policy status` and `seq deploy` say how often a worker is replaced, and name a version deployed before 2026-10-17
  with "deploy it again" to have its workers replaced about once a day.

## 0.36.10 — 2026-10-17

A robot waiting for a seat is told it is in line, and its place.

### Changed

- A robot that waits because every seat on its deployment's workers is taken is told so, with its place in line, rather
  than that the platform's GPUs are busy.

## 0.36.9 — 2026-10-17

A robot whose worker is being replaced moves to the new worker sooner.

### Changed

- A robot hears that its worker is being replaced within seconds, and moves at the end of its current episode, or at its
  next act when no episode is open.

## 0.36.8 — 2026-10-17

A worker is replaced about once a day by one started beside it, unless you turn that off.

### Changed

- `seq policy scale <name> --replace-beside on|off`: on, the default, a worker's replacement starts beside it, one
  worker past `max_gpus` billed as any worker, so no robot waits; off, it is replaced in its place, its robot waiting
  between two episodes.
- `seq policy status`, `seq deploy` and `seq policy estimate` say how a worker is replaced, when the next replacement
  is, and what a worker up all day costs with it.
- A lease renewal the platform cannot answer for a moment no longer ends a robot's run: it keeps acting and asks again.

## 0.36.7 — 2026-10-16

A robot cut off from the platform for half a minute keeps its slot, and one cut off for longer is told its slot went.

### Changed

- A robot cut off from the platform for up to about 30 s keeps its slot, as does a machine that slept or a process that
  was paused.
- When the platform says the slot went, one line on stderr says so, and the next act takes a slot again or waits in
  line.
- `ready()`'s help says how often to poll it, and a poll refused for your key's requests a minute (`429`) says so.

## 0.36.6 — 2026-10-16

A robot that gives up waiting frees its place for the robots behind it, and a robot whose worker is replaced at the end
of its episode waits for the new worker.

### Changed

- What a `ready()` poll holds for a robot — its slot, the worker starting for it, its place in line — is given back at
  `close()`, the end of a `with`, garbage collection and process exit, and within a minute when the robot is killed
  while it waits.
- A process stopped by `SIGTERM` or `SIGHUP` gives back what its open policies hold before it ends, and a handler of
  your own for either signal is kept.
- A robot whose worker was replaced in place at the end of its episode waits for the new worker, instead of being told
  its episode was reset.

## 0.36.5 — 2026-10-16

`ready()` says why a start that takes longer than usual has no estimate.

### Changed

- Past the time a start should take, `ready()`'s `eta_s` is `None` and `eta_unknown` is `"past_expected"`, where it read
  5 s for as long as the start took.
- `wait_until_ready()` timing out on such a start says it was still starting, slower than usual.

## 0.36.4 — 2026-10-16

A robot is told why it moves to another worker before it does.

### Changed

- A robot whose worker is leaving is warned once: why (its worker has served its hours, or a newer version serves) and
  the latest it is moved by.
- `seq policy status` lists each worker's copies of the model and the robots it seats apart (`copies`, `seats`,
  `sessions`), where one `slots` column read as seats.
- `seq deploy` says how its first machine's start went once it is ready, step by step.

## 0.36.3 — 2026-10-16

What a worker costs is estimated as it is billed: its card, then its CPU cores and GiB of memory apart.

### Fixed

- `seq policy estimate` prices a worker's CPU and memory apart from its card, at the cores and GiB the policy declares,
  and a CPU policy at its cores and GiB alone.
- `seq gpus` says a worker that declares no GPU pays its CPU and memory alone.
- sequence-ai 0.36.2 and before price a CPU policy at one figure for a small CPU worker: upgrade for the policy's own
  price.

## 0.36.2 — 2026-10-16

What a robot's acts go up as, binary frames or JSON, is yours to read, and `seq policy status` says whether a
deployment's workers take binary frames.

### Added

- `Policy.act_format` is `"frames"` while the connection sends a robot's frames as binary frames, `"json"` once its
  worker said it does not read them (or with `SEQ_ACT_FRAMES=0`), and `None` until the worker has answered.
- The debug log of `sequence_ai` says once per connection why its acts go up as they do.
- `seq policy status` says whether a version's workers take a robot's frames as binary frames, and for one built before,
  that a redeploy brings them.

## 0.36.1 — 2026-10-16

A robot's camera frames go to its worker as their own bytes rather than base64, a quarter less to upload on every act,
and the 3D replay is on by default.

### Changed

- A direct act sends its frames as binary frames when its worker reads them, and the policy sees exactly what it saw
  before; a policy deployed before 2026-10-16 takes JSON until you `seq deploy` it again.
- `SEQ_ACT_FRAMES=0` sends every act as JSON.
- An eval of a benchmark that declares `replay=seq.Replay(...)` records its 3D replay unless it says
  `seq eval run --replay none`.

## 0.36.0 — 2026-10-15

An eval can record its 3D replay, drawn in the console after the eval, when its benchmark declares
`replay=seq.Replay(...)`.

Needs sequence-base 0.4.6 or later.

### Added

- A benchmark declares it with `@seq.benchmark(..., replay=seq.Replay(engine="mujoco", state="engine_state"))`, beside
  `render=seq.Record(...)`, or hands its own frames with `engine="own"` through `seq.replay.scene` and
  `seq.replay.frame`.
- `seq eval run --replay 3d|none` and `seq.eval(..., replay=...)` choose whether an eval records it.
- `seq eval report <id> --replays DIR` saves each episode's replay and the scenes they are drawn in.

## 0.35.3 — 2026-10-15

`seq policy upgrade` and `seq policy status` say why an upgrade goes to a version other than the template's stable.

### Changed

- When the platform cannot deploy the stable, an upgrade goes to the newest version it can, and `--to` a version it
  cannot deploy is refused, naming one it can.

## 0.35.2 — 2026-10-15

An act's camera frames go up in one round trip on Linux, and `seq deploy` says what its build check did with a policy
that declares no observation contract.

### Changed

- `seq deploy` and `seq policy status` say what the build check did with such a policy: a robot-arm policy is acted on
  once with a guessed observation, and a failure is a warning, never a failed build.
- On Linux, the connection to the worker keeps its speed between acts, so an act carrying camera frames goes up in one
  round trip.
- With a slower policy, loading BBR on the robot (`sudo modprobe tcp_bbr`) keeps every act to one round trip.

## 0.35.1 — 2026-10-15

`seq init` writes only a version this sequence-ai can deploy, and `predict()` waits for a worker that is starting.

### Changed

- `seq init <template>` writes the template's stable when this sequence-ai can deploy it, else the newest version it
  can, saying which and why; a channel or version you name is written as named, with a warning when it does not deploy.
- `predict()` waits for a worker that is starting on every call, within `startup_timeout_s`, and `interrupt()` from
  another thread ends the wait.

## 0.35.0 — 2026-10-15

One declaration says how a worker serves robots, `@seq.concurrent(max_concurrent=N)` on infer, and a slot follows the
open policy.

### Changed

- `@seq.concurrent(max_concurrent=N, dynamic=True)` on the `@seq.infer` method replaces `@seq.batched` and its waits,
  `gpus_per_replica=` and `replica_start=` are `@seq.policy(...)` arguments, and `seq deploy` refuses the old ones,
  saying what to write instead.
- While a policy is open the SDK keeps its slot alive, so a robot that pauses between acts keeps it, and the slot is
  given back the moment the policy closes or its process exits.
- `run()` and `act()` drop what a run computed when it ends, so the next run never plays chunks computed for the one
  before.

## 0.34.43 — 2026-10-15

A robot far from its worker waits again when the worker says to, as before 0.34.42.

### Fixed

- `run()` and `act()`: a robot whose round trip is longer than a chunk's playback no longer sends an act that reaches
  its worker while another robot's runs.

## 0.34.42 — 2026-10-15

A robot far from its worker asks for its next chunk as soon as one lands.

### Changed

- `run()` and `act()`: a robot whose round trip is longer than a chunk's playback asks for the next chunk the moment one
  lands, and tells its worker its network time from its first act.

## 0.34.41 — 2026-10-15

A robot waiting in line is told its place and about how long, and a late chunk is bridged by the steps it carries past
its horizon.

### Changed

- `ready()` returns a `Ready` whose `queued` is True, with `queue_position` and `eta_s` (`None` when the wait cannot be
  estimated), and `wait_until_ready()` and `seq policy status` say where each queued robot stands.
- `run()` and `act()` play the steps a chunk carries past its `open_loop_horizon` while the next chunk is late, and
  `RunOutcome.spare_steps_used` counts them.
- `@seq.batched(serve_wait_ms=...)` is removed, and a policy that still names it is refused when `seq deploy` reads it.

## 0.34.40 — 2026-10-15

One copy of the model a card: several copies on one card are removed.

### Removed

- `@seq.concurrent(replicas_per_gpu=...)` is refused when `seq deploy` reads it, with what to write instead; a worker of
  several cards still runs one copy on each (`gpus_per_replica=`).
- The capacity line of `seq deploy`, `seq policy status` and `seq policy estimate` says whether one copy fits on the
  card, and `seq policy estimate --gpu CARD` says it for each card.
- `seq policy status` says a worker that ran out of GPU memory needs a card with more memory.

## 0.34.39 — 2026-10-15

A worker's price is what it is billed.

### Changed

- `seq policy status` and `seq deploy` price a worker's CPU and memory at what its workers use now when that is more
  than its build check measured, as it is billed.

## 0.34.38 — 2026-10-14

`seq policy estimate` says that copies on one card make each act take nearly twice as long when two act at once.

## 0.34.37 — 2026-10-14

A robot's first acts on a new connection go up in one trip each.

### Changed

- For a deployment that declares cameras, opening the connection takes a few more round trips, before
  `wait_until_ready()` returns or `run()` starts, so that each act goes up in one trip from the first.

## 0.34.36 — 2026-10-14

A failed act's report says what the robot got, so the console can say why each act failed.

### Changed

- A failed act's latency report carries the error's code, message and hint, each cut at 500 characters, and never the
  request.

## 0.34.35 — 2026-10-14

`seq deploy` prices the version it made.

### Fixed

- `seq deploy` prints the price and capacity of the version it made, where a version on its way in was priced at the
  serving version's requests.
- The capacity line suggests more copies on a card only when they would fit, and says that copies on one card make each
  act slower.

## 0.34.34 — 2026-10-14

`seq account` with an access token shows only that token's policy, and `wait_until_ready()` returns once the robot's
connection to its worker is open.

### Changed

- `seq account` and `sequence_ai.account()` with an access token (a robot's key) show the one policy the token is for,
  and say so on the first line.
- `wait_until_ready()` returns once the connection to the worker is open, so an act sent the moment it returns no longer
  waits, and `run()` does the same before its first observation.
- An access token reads nothing of its account but its own policy: the rest answers `403` with "this operation requires
  a full key".

## 0.34.33 — 2026-10-14

`seq deploy` and `seq policy status` say ready only once robots can connect, a session refused for `expect=` says how to
fix it, and an API key's credit limit is a total.

### Changed

- While a version's quick start is still being prepared, `seq deploy` ends "preparing", and
  `seq policy status <name> --wait` returns once robots can connect.
- A session refused for `expect=` says what the robot expects, what the policy sends, and how to fix it.
- An API key's credit limit, and a policy's access token's, is what the key may spend in all, never reset, and the key
  is refused at it until the limit is raised or removed on the console.

## 0.34.32 — 2026-10-14

A robot behind an HTTPS proxy checks its worker's certificate again, and the connection to the worker opens before the
first act.

### Changed

- A robot that reaches its worker through an HTTPS proxy checks the worker's certificate there too, and refuses a wrong
  one with `CertPinError`.
- The client opens its connection to the worker as soon as it connects, and once `wait_until_ready()` sees the policy
  ready, so the first act waits for neither.
- Where the platform offers it, the client reaches its worker through an endpoint whose certificate it checks against
  the certificate authorities it trusts (`SSL_CERT_FILE` / `SSL_CERT_DIR`, else certifi's).

## 0.34.31 — 2026-10-13

`seq policy status` says how long a start waits for the card, and the rest of the SDK says one card a deployment.

### Changed

- `seq policy status` says how long a start waits for the deployment's card, under its GPU line.
- `seq gpus`, `seq eval --dry-run` and the README say a deployment runs on its one card and waits for it to come free,
  10 min unless `seq policy scale <name> --start-wait` sets another.

## 0.34.30 — 2026-10-13

One card a deployment: a start waits for it up to `--start-wait`, says which card and how long when none came free, and
`seq policy status` names it.

### Changed

- `seq policy scale <name> --start-wait SECONDS` (and `sequence_ai.scale(start_wait_s=)`) sets how long a robot's start
  waits for the deployment's card: 60 to 3600 s, 600 unless set.
- A robot whose start found no free card is told which card, how long it waited and how to let it wait longer, and a
  start that ends this way is not billed.
- `seq policy status` names the one card a deployment runs on, with one worker's price an hour, and `policy.ready()`'s
  `first_choice` is always True now.

## 0.34.29 — 2026-10-13

`seq policy logs --rid` says where a first act's time went, and an unchanged official pi05-droid deployment keeps no
weights of its own to bill.

### Changed

- `seq policy logs --rid` splits an act's time into the connect, TCP, TLS, the transfer and the worker, and
  `seq policy logs` gives the p50 of each over first acts.
- `seq policy estimate` says a deployed official template's weights are not billed when it was deployed unchanged.
- A deployment that declares more than one card runs on the first alone, and a start waits for that card.

## 0.34.28 — 2026-10-13

`ready()` and `wait_until_ready()` answer for this robot, not ready while it waits in line for a slot, and the robot
first in line hears of a free slot in about a second.

### Changed

- While its deployment holds its `max_gpus` with every slot taken, `ready()` is `(False, None)` though a worker is up,
  and `wait_until_ready()` waits in line, saying its place.
- A robot first in line for a slot hears of a free one about a second after another robot frees it.

## 0.34.27 — 2026-10-13

`policy.ready()` and `seq policy status` say the card a worker runs on and its price an hour, and an observation that
does not match says how to fix it.

### Changed

- `seq policy usage` splits each day's p50 and p95 into inference and other, as `seq policy logs` and the console do.
- An observation that does not match what the deployment declares says how to fix each problem, with the call that sends
  it right.
- `policy.ready()` and `seq policy status` say the card a worker runs on and what one worker costs an hour on it.

## 0.34.26 — 2026-10-13

`region=` is retired: workers run wherever a card is free.

### Changed

- `@seq.policy(region=...)` imports with a warning, and `seq deploy`, `seq validate` and `seq deploy --dry-run` refuse
  it, saying to remove it.
- `seq eval run --region` and `seq.eval(region=)` are gone, and prices name no region.
- After a reconnect that places the robot on no worker yet, the next act asks the platform first rather than waiting on
  a worker that had failed.

## 0.34.25 — 2026-10-13

`seq policy logs` splits a round trip into the policy's inference and the rest, and a worker is billed from the second
it was up.

### Changed

- `seq policy logs` gives the round trip's p50 and p95 with inference and the rest apart.
- `seq policy estimate` says a policy that declares no weights keeps none, and gives a size under a tenth of a GB in MB.

## 0.34.24 — 2026-10-13

What keeping a deployment costs, said where you read prices.

### Changed

- `seq gpus` and `sequence_ai.gpus()` say the storage price, a GB a month of a deployment's weights, compile cache or a
  volume, billed every day it is kept.
- `seq policy estimate` says what keeping the deployment costs in storage beside its worker time.
- The [Pricing](https://generalsequences.com/pricing/) page lists the storage price beside the compute rates.

## 0.34.23 — 2026-10-13

`seq policy logs` sums up the acts your robots reported, and `seq account`'s balance line adds up to the cent.

### Changed

- `seq account` says each amount of its balance line to the cent, so the three add up, as the console does.
- `seq policy logs` sums up the acts your robots reported: how many, over what stretch, the round trip's p50 and p95,
  and the ones that failed.
- A worker's `idle_timeout` counts from its last act, whether or not a robot still holds it.

## 0.34.22 — 2026-10-13

`seq account` says what running work holds of your balance, and `seq policy source` checks what it downloads against the
version's tree hash.

### Changed

- `seq account` says what running workers and evals hold of the balance until they stop, and what is available now; the
  console says the same.
- `seq policy source` checks the files it unpacks against the tree sha256 the version recorded when it deployed, and
  stops if they differ.

## 0.34.21 — 2026-10-13

A worker's state says where it is and a sentence says why, in `seq policy status` and on the console alike: Failed only
for one that failed.

### Changed

- `seq policy status` and the console's Workers list say why a worker stopped when no robot took it within a minute of
  starting, and that nothing was billed for it.

## 0.34.20 — 2026-10-13

`seq deploy` uploads the folder your policy is in, whole, and says what it uploaded, and `seq policy source` downloads
the code a version runs.

### Changed

- `seq deploy` uploads the folder the entry file is in, less version control, caches, a virtualenv or build output at
  its root and what a `.seqignore` beside the entry file lists, and `--entry-only` uploads the entry file alone.
- `seq policy source <name> [--version N] [-o DIR]` downloads the code a version runs, as it deployed it, and the
  console's Versions has the same Download.
- `seq init` downloads the large upstream sources a template's image installs into `third_party/`, and
  `seq init --no-source` leaves them out.

## 0.34.19 — 2026-10-13

Pillow comes with sequence-ai: `pip install -U sequence-ai` is all a robot needs to fit and encode its camera frames.

### Changed

- `sequence-ai[image]` still installs, and adds nothing more.

## 0.34.18 — 2026-10-13

`seq usage` says what its dollars cover, `seq audit` the template versions an upgrade moved between, and an older
sequence-ai is told which version a template needs.

### Changed

- `seq usage` counts a deploy's checks as build checks, not evals, and each bucket's dollars are everything its machines
  cost: GPU, CPU and memory.
- `seq audit` says under each upgrade the template versions it moved between, and `seq policy logs` says "stop not
  recorded" for a machine whose stop was not recorded.
- A template version this sequence-ai is too old to read is answered with the version it needs, such as "toy-benchmark
  v4 needs sequence-ai 0.34.17 or later: `pip install -U sequence-ai`".

## 0.34.17 — 2026-10-13

An image can install from an official template version's frozen files, which the platform keeps.

Needs sequence-base 0.4.3 or later; `pip install -U sequence-ai` brings it.

### Added

- `seq.Image.template_files(template, version)`: each `run_commands` step after it reads that template version's frozen
  build files at `/seq/frozen`, read-only, while the image builds.
- `seq policy ls` and `seq policy versions` give times on your machine's clock with its zone's name.
- A policy class in a module that cannot be imported is refused with "the platform cannot load it".

## 0.34.16 — 2026-10-13

`seq policy` says what a redeploy would bring the version that serves, and `upgrade --help` says what `--to` takes.

### Changed

- `seq policy upgrade --help` and `seq benchmark upgrade --help` say that `--to vN` names any published version of the
  template: a beta one to try it, or an earlier one to go back.
- `seq policy ls`, `versions` and `status` say what a redeploy would bring the version that serves when its workers do
  not make a newer check yet.

## 0.34.15 — 2026-10-12

A deployment or benchmark made from an official template says which version of the template it runs and moves to a newer
one with one command, and a new version keeps the deployment's scaling.

### Added

- `seq policy upgrade <name>` and `seq benchmark upgrade <name>` move to the template's newer version, or the one
  `--to vN` names, printing what changes, what stays and one worker's price before and after (`--dry-run` deploys
  nothing).
- `seq policy status` and `seq policy versions` name the template version each version runs, and the newer stable with
  the command that moves to it.
- A new version of a running deployment keeps its scaling, and `seq deploy` sets only what its flags name and says what
  it kept.

## 0.34.14 — 2026-10-12

A camera frame that is not the size its camera declares is refused before sending only when the deployment's version
refuses it too.

### Fixed

- For a version built before the platform checked frame sizes, the warning says the frame passes on and that deploying
  it again makes it refuse such frames, and `validate="strict"` lets the frame go.
- `policy.contract["checks"]` says what the version the connection reached refuses beyond the shape it declares,
  `"frame_sizes"` for a camera frame of another size.

## 0.34.13 — 2026-10-12

A new version of a deployment that already serves takes over once its quick start is ready, and the CLI says so while it
waits.

### Changed

- `seq deploy`, `seq policy status`, `ls` and `versions` say when a new version has passed its check and waits for its
  quick start, while the version before it serves.
- `seq policy rollback` says which version it dropped, and drops a version still building or waiting for its quick
  start.

## 0.34.12 — 2026-10-12

Camera frames are fitted on the robot, by tools you call: nothing in the SDK resizes a frame behind your back.

Needs sequence-base 0.4.2 or later; `pip install -U sequence-ai` brings it.

### Changed

- `sequence_ai.resize_image(frame, width, height, *, mode, filter)` and `Policy.prepare_image(view, frame)` fit a frame
  on the robot, the second the way the deployment declares for that camera.
- `Policy.to_command(step)` and `Policy.to_commands(chunk)` give the command a robot runs: each value clipped into the
  deployment's `bounds`, then each `binarize` dimension set to 0 or 1.
- `sequence_ai.encode()` sends a frame at its own size, and a worker built from 12 October 2026 refuses a colour frame
  that is not its camera's width x height.

## 0.34.11 — 2026-10-12

`seq account` names the cards a deploy's build check holds beside serving and evals, so the parts add up to what is in
use.

## 0.34.10 — 2026-10-12

`seq audit` writes a billing line's amounts in dollars and a plan's change from the plan before it, as the console's
Audit page does.
