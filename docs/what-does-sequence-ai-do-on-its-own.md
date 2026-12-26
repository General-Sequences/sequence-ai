# What does sequence-ai do on its own, and what does it never do?

A few things sequence-ai does for your robot without being asked: it waits for a policy that is starting, reads the
robot again after a wait, makes a dropped connection again. Each has a limit. At the limit it stops trying, says why,
and gives your robot no answer to an old picture. This page is every such thing, its limit, and what happens there;
a test named after each line holds it.

## What it does on its own

| What | Its limit | At the limit |
|---|---|---|
| `connect()` waits for its policy to be ready | 600 s, or `startup_timeout_s` where you set it; a line on stderr every 30 s says how long it has waited and how long it may | `Unavailable`, saying what it waited for. Ctrl-C stops the wait and closes the connection; `connect(..., wait=False)` returns at once |
| With `connect(observe=)`, `act()` reads the robot | Once as each act goes, on the thread that calls `act()`; once more after a wait in the act, never twice | The wait's `Unavailable` (details.reason `"waited"`), saying it read the robot again once already |
| With `connect(observe=)`, `act()` waits for the call before it to end, where that one still runs (an act it gave up on): it reads the robot only after | Within the act's 5 s, counted from when it began | `Unavailable` (details.reason `"waited"`, held_by `"previous_call"`): the robot not read, nothing asked |
| With `connect(move=)`, `move(step)` checks each step before your function writes it | Every number finite; with `limits=`, one number at each cell it declares (a key that holds no number, such as a robot-use agent's `"thinking"`, goes as it is), each within its `low` and `high`, and within `max_step` of the step written before it, the first measured from `reset(at)` | `StepRefused`, saying which number is off and by how much: nothing written, and every `move()` after it refused until `reset(at)` |
| With `connect(record=)`, `move(step)` reads the robot before it checks the step, and a thread writes what the robot saw and the step it took to your disk. An episode begins with its first `act()` or `observe()`, or with the first step moved with `intervention=True`: a step before it, as one that brings the arm home, is moved and not recorded | One read more a step. What waits for the disk: 2 s of steps, or 30 s while the disk still takes the episode before them, and 256 MB | A warning says why, and that episode is not kept: the robot goes on, and its next episode is recorded. So it does where the robot cannot be read before a step: the step is written all the same. `close()` waits 30 s at most for the last one, and says that it does |
| With `connect(observe=)`, `act()` waits for its answer | Until 5 s after the act began, its wait for the call before it counted in; or after its last read, where it read the robot again after a wait | `Unavailable` (details.reason `"waited"`), saying the answer has not come back; one that comes after goes to no act |
| With `connect(max_observation_age_s=2.0)`, your own number of seconds, `act()` waits for its answer, however your loop reads the robot | Until the observation it goes on is that old, counted from `observe()`, or from when `act()` began to read the robot: the connection, the policy's own time and your loop's all count. It only ever stops an act sooner than the other lines here say | `Unavailable` (details.reason `"waited"`), saying how old the observation is, what took the time (details.held_by) and what to do; an answer that comes after goes to no act |
| Once the robot runs, an act waits for its worker: one starting in place of the last, a place in line, its connection made again, room on it | 30 s an act, or `startup_timeout_s` if you set it lower; for a connection that is still opening, until the picture you gave `observe()` is 5 s old; the policy's own time on an answer is not cut | `Unavailable`, naming the time limit when it ends the wait |
| A server that holds as much from its robots as it has room for turns more observations away, and they are sent again until it takes them | Until the picture the act goes on is 5 s old | `Unavailable` (details.reason `"waited"`), saying there was no room; the next `act()` tries again |
| With `pictures="auto"`, only pictures sent without a `Video` wrapper go as video keyframes while the connection cannot carry them as they are. Cameras wrapped in `Video` keep the quality you chose even on a slow connection. | No coarser than QP 28; back to pictures as they are only as an episode begins | At QP 28, where an observation still takes over 0.15 s to go up, you are told once that smaller pictures, or fewer a second, would keep up, and the least a connection has to carry |
| Your connection takes over 5 s to carry one observation | Seen while an act waits, from the first observation on | With `connect(observe=)` each act raises `Unavailable` (details.reason `"waited"`, details.upload_s how long one observation takes), saying first what the connection carries and what would keep up: `pictures="auto"` where it does. Where your loop calls `observe()` itself, the first two or three acts on a worker raise it, and each after them is answered from a picture that old |
| A policy that reads each act's newest observation, on a connection that cannot carry them all | One observation on its way at a time, the newest waiting | Those between are left out, never queued behind |
| A policy with `@sequence_ai.observe`, which is sent every observation, on a connection that cannot carry them all | What waits to go up: 5 s of it, at what the connection carried, or the first of it not answered for in 5 s; and on any connection, one that is out too, what its server keeps of an episode, 960 observations or 60 MB, once the first of it has waited 5 s | `observe()` raises `Unavailable` (details.reason `"backlog"`), saying what your cameras make and what the connection carried, or how many wait and for how long none has reached it; nothing is queued behind it, nothing left out, and the episode goes on once the network is back and what waited has gone up. Where the platform has put the robot on another worker by then, one that cannot go on with the episode begins a new one with your robot's newest observation, so that its next act waits for none of those before it, and a warning says how many are left out, and which |
| An act reconnects after a failed try, a lost connection, or its worker stopping for good | 10 reconnects in any 60 s for this connection, including switches to standby | The error gives the limit, the counts for standby switches and gateway reconnects, and how long to wait before calling `act()` again, rounded up to a whole second. When most were standby switches, it names the deployment in `sequence policy status <name>` so you can see why its worker stopped. `wait_until_ready()` still works when your code asks for it |
| When its worker is gone and the platform has no other - the deployment is stopped, or the platform does not answer - an act asks the platform again | At most 10 times in any 60 s: at once, then 1 s after it last asked, 2 s, 4 s, 8 s, and every 10 s. While a worker starts, or the robot is in line, as often as the platform says; while its own worker is silent and still tried (the next line), every 2 s | An act in between raises what the platform last answered. Once there is a worker, the next act that asks goes on there |
| `observe()` that refuses an observation, as none has reached its policy, asks the platform which worker your robot is on now, and your robot goes there: with that observation refused, no `act()` would | Once every 6 s while it refuses | `observe()` goes on raising `Unavailable` (details.reason `"backlog"`), with what the platform last said. Once your robot reaches a worker, `observe()` takes the next observation |
| An act its worker leaves unanswered goes back to that worker the moment the network lets it through again, while the platform is asked where the robot's place is. With a standby, it goes there at once instead | About 6 s an act, or 30 s while the platform has not answered; and 3 times in a row with no act answered there | What the platform answered is raised, or that the worker was not reached. The next `act()` tries again |
| While an act waits for the platform to say which worker its robot goes to, a connection to the platform that went with the network is left for a new one | A new one tried once a second. The platform is asked again only where it did not get the question, or the network went before its answer came | After 30 s, `Unavailable`; the next `act()` asks again |
| A connection that went silent - the network dropped without a word - is left for a new one to the same worker, whether your robot acts or only observes. One whose worker is only busy, or whose network is only slow, is kept | Looked for once nothing has come of the worker for 4 s, on a slow network 3 s after what is on its way had time to arrive: a new connection tried once a second, and every 5 s after a minute, while your robot observes or acts | Your robot goes on on the new one, in the same episode, and an act that was on its way is run once. While none opens, `act()` raises as the lines above say |
| A robot that only observes keeps the observations it sent, to send again should its worker need them | 960 of them, 60 MB of them, or the last 5 s, whichever is more | The oldest are let go. Only a server of your own that is started again before the episode's first act would have needed them: the policy begins a new episode there |
| `close()`, and the end of a `with`, gives the robot's seat back, waits for an act still on its way, sends the last reports and ends the episode | 5 s for all of it, on a network that is gone too; what `connect(record=)` still has to write to your disk is waited for besides, 30 s at most | The act is let go of: `act()` raises `Interrupted`, saying the policy was closed, on the thread that waits in it, and a line on stderr says no answer came. A second Ctrl+C ends the program without the wait for the network |
| `connect()` gives back the seat of a robot's program that died on the same machine, killed or crashed, before it asks for its own. For that, a file in `~/.local/state/sequence-ai/seats` names the seat each program holds, with no key in it, written as the robot connects and removed as it closes | 3 s for all of them, on Linux and macOS. A program still running keeps its seat, and so does one on another machine that shares your home folder | The seat runs out on its own, 60 s after its program's last word, as that of a container made anew does |
| A robot goes on acting on its worker while the platform is slow or cannot be reached, and asks the platform again behind its acts | 1 hour with no answer from the platform at all | `Unavailable` (details.reason `"platform_unheard"`), saying for how long. The same policy goes on once the platform answers |
| On a network that lets out port 443 alone, a robot goes by that port, and tries the port it could not reach again, beside what it does | 10 s later, then twice as long after each time, once an hour at most, while the robot is connected | It goes on once an hour: one connection, which no act waits for. Once that port answers, the robot goes to any port again |

A first act, before the robot has moved, waits out a start as `wait_until_ready()` does: within `startup_timeout_s`,
else as long as the platform gives the start. A program that has to stop `connect()`'s wait from another thread, where
Ctrl-C does not reach, connects with `wait=False` and calls `wait_until_ready()` itself: `policy.interrupt()` ends it.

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
  Without `observe=` and that number, sequence-ai bounds only the waits for your policy: a picture that
  a wait (a start, a line, a dropped network, a server with no room for more pictures) left more than 5 s old is never
  answered from, whether `act()` waited or your code did: in `wait_until_ready()`, by polling `ready()`, or by pausing
  after an `act()` that raised. So call `observe()` after the wait. The time your policy takes to answer is not in the 5
  s, so leaving `observe=` out is no faster way to be safe, and neither is the time your own loop takes between
  `observe()` and `act()`. Either way `act()` raises `Unavailable`, details.reason `"waited"` - or `"network"` where it
  waited for a worker whose port this machine's network does not let it reach, said with the port and what to let
  through. Where your connection takes over 5 s to carry every observation, only the first two or three acts on a worker
  raise so if you leave `observe=` out: each after them is answered, from a picture as old as an observation takes to go
  up, and a warning says how long that is.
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
- **It never sends anything of an episode that has ended.** Where `end_episode()` comes while another thread is in
  `act()`, an act not sent by then raises `Unavailable` (details.reason `"episode_ended"`), and a loop that asks again
  on one goes on with its next episode; one its worker has is answered first. An observation being made as its episode
  ends goes nowhere.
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
- A loop that observes once before each act as well as `connect(observe=)`: each step goes twice. Said once; a loop that
  observes every step between acts, for a policy that reads every one, is not told.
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
  `test_with_a_standby_the_act_goes_there_at_once_and_its_worker_is_not_dialed`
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
  `test_on_a_line_of_a_few_kb_a_second_no_other_connection_is_made_and_nothing_goes_twice`
- A robot that only observes: `test_red_after_its_line_was_silent_its_observations_go_up_again_and_its_act_is_answered`,
  `test_red_past_what_a_worker_keeps_of_an_episode_none_is_left_out_on_a_line_that_is_fine`,
  `test_red_what_it_keeps_of_the_pictures_it_sent_has_a_bound_and_none_of_it_is_missed`
- While the platform does not answer: `test_red_a_lease_that_comes_due_holds_no_act_while_the_platform_is_busy`,
  `test_red_a_platform_that_holds_every_connect_12_s_holds_no_act`,
  `test_red_a_robot_the_platform_never_answers_acts_on_only_so_long`
- An episode that has ended: `test_ended_as_act_reads_the_robot_the_act_is_never_sent_and_says_why`,
  `test_ended_as_its_act_goes_nothing_of_it_begins_the_episode_again`,
  `test_an_act_its_worker_has_is_answered_and_the_episode_ends_after_it`,
  `test_an_observation_in_the_making_as_its_episode_ends_goes_nowhere`
- `observe()` while an act waits for the platform: `test_red_a_camera_goes_on_while_an_act_waits_for_its_lease`,
  `test_red_a_camera_goes_on_while_the_robot_is_moved`,
  `test_red_a_camera_goes_on_while_the_next_worker_has_yet_to_say_it_reads_the_episode_back`
- A port its network stopped: `test_red_a_port_stopped_is_tried_again_ever_less_often_and_one_try_at_a_time`,
  `test_red_a_network_of_443_alone_stays_one_and_no_act_waits_for_a_try`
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
  `test_a_policy_that_reads_each_acts_newest_alone_is_never_refused_for_what_waits_on_the_same_line`
- `on_stale` uses the policy’s timing: `test_on_stale_is_called_by_the_watchers_own_thread_with_no_act_or_check`
- The seat of a program that died: `test_red_the_seat_of_a_program_that_died_goes_back_before_the_next_one_asks`,
  `test_two_programs_at_once_each_keep_their_own_seat_and_give_back_their_own`, `test_a_file_of_another_machines_asks_nothing`,
  `test_red_a_copy_of_the_file_of_a_program_still_at_work_gives_nothing_back`,
  `test_a_platform_that_does_not_answer_holds_the_next_program_up_for_a_bounded_time`
- What you are told: `test_page_a_camera_that_hands_the_same_picture_twice_and_a_loop_that_observes_before_each_act_too_are_each_said_once`,
  `test_slow_upload_warning_reports_the_measured_median_observation_age`,
  `test_warning_said_once_with_its_numbers`, `test_warning_not_said_for_a_stall`,
  `test_warning_not_said_while_its_worker_comes_up`

## See also

- [What is on by default, and how do I turn each part off?](what-is-on-by-default.md)
- [Quickstart](quickstart.md)
