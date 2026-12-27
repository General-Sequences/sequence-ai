# The robot's loop

Use the repository's robot loop to send each answer's rows at the cadence the robot needs. If there is no loop yet,
see the pretend arm in the quickstart at https://github.com/General-Sequences/sequence-ai/blob/main/docs/quickstart.md.

Connect with `observe=read_obs_user` when `act()` should read the robot's current cameras and joints. The function
returns the keys, sizes and units the policy reads. A policy with `@sequence_ai.observe` is to be sent
[every step](#a-policy-that-reads-every-step). Read the action rows from the model output as it returns them. When
`act()` or `observe()` raises `sequence_ai.errors.Unavailable`, the robot's exception handler can hold it and ask again a
second later. Stop by the seconds with no answer, not by a count of tries: with no connection, `act()` can raise at once.
End each episode with `policy_user.end_episode()`.

To record what the robot does, for a training, connect with `move=move_user, record="./runs_user"` too. Then write each
row with `policy_user.move(row_user)`, one that a person drove with `policy_user.move(row_user, intervention=True)`, and
end with `policy_user.end_episode(success=True)`, or `False`. An episode begins with its first `act()` or `observe()`, or
with the first row a person drove: rows that bring the arm home before it are moved, not recorded. It is a LeRobot
dataset on the robot's own disk, and needs `pip install 'sequence-ai[data]'` there.

## A policy that reads every step

`act()` reads the robot and sends that step. A policy with `@sequence_ai.observe` reads the steps between two acts too:
send each of them yourself, once, before its row moves the arm.

```python
for step_user, row_user in enumerate(policy_user.act()):
    if step_user:
        # act() did not read this step: send it.
        policy_user.observe(read_obs_user())
    robot_user.step(row_user)  # moves the arm, and waits for the next step's time
```

An `observe()` right before `act()` sends that step twice. sequence-ai warns of it once, when four acts in a row read
the very observation the loop had just sent. It says nothing where the camera makes a new picture for each read, nor of
a loop that waits for none of its steps, as with a fast simulator. Take out only that `observe()`: a policy that misses
steps raises no error.

A loop that asks for the next answer while it plays this one sends them as
https://generalsequences.com/docs/run/reference/#every-step shows: where `observe()` raises `Unavailable`, it lets the
`act()` under way end before it asks again, as two at once end the program.

## Before the arm moves

Tell the user these. You cannot check them:

- An answer is model output. Connect with `move=move_user` and
  `limits={"unit": "rad", "low": [...], "high": [...], "max_step": 0.1}`, a number a joint in `low` and `high`, and write
  each row with `policy_user.move(row_user)`: one outside them, or too big a step, is not written and raises
  `sequence_ai.errors.StepRefused`. The numbers are the user's: ask for them. Call `policy_user.reset(joints_user)`, where
  the arm is now, before the first. Nothing checks reach or collisions: go slowly the first time, and keep a hand on the
  e-stop.
- Cameras swapped, or mounted another way, raise no error: the arm only moves worse. Have them look at `cameras.png`, each
  camera beside one the policy was trained on, from the template's folder:
  `sequence_ai.camera_sheet(read_obs_user(), "samples").save("cameras.png")`.
- Read a few answers first, with the arm off:

```python
with sequence_ai.connect("<name>", observe=read_obs_user) as policy_user:
    print(policy_user.act())
```

## On the robot

- `pip install -U sequence-ai`, on Python 3.10 or later, in the Python that runs the robot's code. With ROS 2 that is
  the system's: https://generalsequences.com/docs/python/#ros2.
- `SEQUENCES_API_KEY` in its environment.
- Its worker starts on a GPU near the robot, not near you.
- `sequence check <name> --observation <file>` says whether the policy's answers come in time on this robot's network,
  and what to do where they do not. The file is one of its observations, a `.npz`. It connects, so it is billed as a
  robot is.

## Without an account: a GPU of the user's own

`sequence serve <folder>` on the machine with the GPU, its packages installed there, prints a token and the line a robot
connects with: `sequence_ai.connect("http://<its address>:8000", token="...")`. The loop is the same. It needs no key,
and nothing is billed.
