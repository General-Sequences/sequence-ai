# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A robot's observations of one episode are encoded one at a time, in the order they go, whichever thread hands them over:
an episode's pictures and video are one H.264 stream a camera, whose encoder two threads at once break - a frame
answered with no packet or two ("the H.264 encoder answered 0 packets for one frame", raised to observe()), bytes its
policy cannot decode, a picture that reaches its policy with another observation, or the robot's process ended by a
signal.

Every process here is a real one - the robot, and the server of its own it connects to (sequence serve):

    its server killed (SIGKILL) and started again on its port DOWN_S later, KILLS times, as the robot runs the loop the
    docs show with two cameras: the observation kept back while its server was gone goes from a thread of the
    library's, or the act's, as the loop hands over its next - to a server whose stream has not said yet how it reads
    them;
    two threads of a robot handing over observations of its one episode, two cameras each, to a policy that keeps each
    one (an observe function), which checks that each picture it is handed is the one its thread made - the same
    encoders met by two threads, every time rather than as a kill's timing has it.

    python -m pytest -q tests/network/test_one_encoder_one_thread.py
"""
from __future__ import annotations

import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import textwrap
import time

import pytest

pytest.importorskip("uvicorn")
pytest.importorskip("httpx")
pytest.importorskip("av")
pytest.importorskip("sequence_ai.base")

ROOT = pathlib.Path(__file__).resolve().parents[2]
# the robots and servers import the checkout under test, whatever is installed
ENV = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))}
TOKEN = "tok-user"
# how many times its server is killed and started again, how long it stays down each time - as a machine's power cut,
# past what an act waits for its server to come back - and how many acts each server it starts answers before the next
# kill: the loop went on on it
KILLS = 20
DOWN_S = 5.0
ACTS_EACH = 3
# how long the two threads hand over observations
TWO_S = 10.0

# What both servers' policies are handed: two 480x640 cameras, each picture a smooth field and a little grain around a
# level of its own - which the policy reads back, as encoding keeps it.
FRAMES = '''
import numpy as np


def frame_user(level_user, seed_user):
    rng_user = np.random.default_rng(seed_user)
    ramp_user = np.linspace(-20, 20, 640)[None, :, None] + np.linspace(-20, 20, 480)[:, None, None]
    grain_user = rng_user.integers(-6, 7, (480, 640, 3))
    return np.clip(level_user + ramp_user + grain_user, 0, 255).astype(np.uint8)
'''

# A policy that reads each act's newest observation alone: every act it answers written down, with which of the servers
# started it was (SERVE_N) - its warm-up's sample left out.
NEWEST = FRAMES + '''
import os

import seq


@seq.policy(hz=15, action_chunk_valid_len=8, action_chunk_replan_at=5)
class Newest_user:
    @seq.sample
    def sample_user(self):
        blank_user = np.zeros((480, 640, 3), np.uint8)
        return [("observe", {"cameras": {"front": blank_user, "wrist": blank_user}, "k": -1}), ("act",)]

    @seq.infer
    def infer_user(self, observation_user):
        if int(observation_user["k"]) >= 0:
            with open(os.environ["ACTED"], "a") as acted_user:
                acted_user.write(os.environ["SERVE_N"] + "\\n")
        return np.zeros((8, 7), np.float32)
'''

# A policy that keeps each observation (an observe function): each picture it is handed written down beside the thread
# its observation says made it - whether it is the bright one, as that thread's are.
KEEPS = FRAMES + '''
import os

import seq


@seq.policy(hz=15, action_chunk_valid_len=8, action_chunk_replan_at=5)
class Keeps_user:
    @seq.sample
    def sample_user(self):
        blank_user = np.zeros((480, 640, 3), np.uint8)
        return [("observe", {"cameras": {"front": blank_user, "wrist": blank_user}, "who": ""}), ("act",)]

    @seq.observe
    def update_user(self, observation_user, episode, step):
        if observation_user["who"]:
            cameras_user = observation_user["cameras"]
            bright_user = [int(float(np.asarray(cameras_user[c]).mean()) > 128) for c in ("front", "wrist")]
            with open(os.environ["SEEN"], "a") as seen_user:
                seen_user.write(f"{observation_user['who']} {bright_user[0]} {bright_user[1]}\\n")
        episode.state["seen_user"] = episode.state.get("seen_user", 0) + 1

    @seq.infer
    def infer_user(self, episode):
        return np.full((8, 7), float(episode.state.get("seen_user", 0)), np.float32)
'''

# The loop the docs show (/docs/run/'s your_loop.py), its arm left out: an observation as each tick comes, at 15 Hz,
# the next answer asked on a thread of its own as the one it plays runs low; Unavailable - its server gone - the arm
# held and the loop gone on from a second later; anything else stops it. Two cameras. It goes on till its input closes,
# then says what it did.
ROBOT_ONE = FRAMES + '''
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import sequence_ai

cameras_user = {"front": frame_user(90, 1), "wrist": frame_user(160, 2)}
said_user = {"observed": 0, "acts": 0, "unavailable": 0, "error": None}
stop_user = threading.Event()


def until_closed_user():
    sys.stdin.read()
    stop_user.set()


def read_obs_user():
    said_user["observed"] += 1
    return {"cameras": cameras_user, "k": said_user["observed"]}


threading.Thread(target=until_closed_user, daemon=True).start()
hz_user, valid_user, replan_user = 15, 4, 2
# its pictures as keyframes: their encoders are what this holds (sent as they are, connect()'s default since 0.73.0,
# no encoder is used)
policy_user = sequence_ai.connect(sys.argv[1], token=sys.argv[2], pictures="keyframes")


def ask_user():
    rows_user = policy_user.act()[:valid_user]
    said_user["acts"] += 1
    return rows_user


pool_user = ThreadPoolExecutor(max_workers=1)
policy_user.wait_until_ready()
policy_user.observe(read_obs_user())
rows_user, row_user = ask_user(), 0
since_user = 0
next_user = None
tick_user = time.monotonic()
while not stop_user.is_set():
    time.sleep(max(0, tick_user - time.monotonic()))
    try:
        policy_user.observe(read_obs_user())
        if next_user is None and row_user >= min(replan_user, len(rows_user)):
            next_user, since_user = pool_user.submit(ask_user), 0
            sent_user = time.monotonic()
        if next_user is not None and (next_user.done() or row_user >= len(rows_user)):
            rows_user, row_user = next_user.result(), since_user
            if time.monotonic() - sent_user >= len(rows_user) / hz_user:
                policy_user.observe(read_obs_user())           # the arm held: observed again, and asked again
                rows_user, row_user = ask_user(), 0
            next_user, tick_user = None, max(tick_user, time.monotonic())
    except sequence_ai.errors.Unavailable:
        said_user["unavailable"] += 1                           # hold_user(): the arm still, and the loop goes on
        rows_user, row_user, next_user, tick_user = [], 0, None, time.monotonic() + 1
        continue
    except Exception as exc:
        said_user["error"] = f"{type(exc).__name__}: {exc}"[:800]
        break
    row_user, since_user = row_user + 1, since_user + 1       # arm_user.move_to(rows_user[row_user])
    tick_user += 1 / hz_user
policy_user.close()
print(json.dumps(said_user), flush=True)
'''

# Two threads of a robot, a camera each - one's pictures dark, the other's bright - handing over observations of its one
# episode for argv[3] s, as fast as they are encoded; its main thread acts meanwhile.
ROBOT_TWO = FRAMES + '''
import json
import sys
import threading
import time

import sequence_ai

pictures_user = {"dark": frame_user(60, 1), "bright": frame_user(200, 2)}
said_user = {"observed": {"dark": 0, "bright": 0}, "acts": 0, "errors": []}


def camera_user(who_user, policy_user, end_user):
    seen_user = {"front": pictures_user[who_user], "wrist": pictures_user[who_user]}
    while time.monotonic() < end_user and not said_user["errors"]:
        try:
            policy_user.observe({"cameras": seen_user, "who": who_user})
            said_user["observed"][who_user] += 1
        except Exception as exc:
            said_user["errors"].append(f"observe ({who_user}): {type(exc).__name__}: {exc}"[:800])


# its pictures as keyframes, whose one encoder a camera two threads would break (as they are, no encoder is used);
# and their bytes kept every act within reach of its 20, which 2,700 pictures as they are of a policy sent every one
# were not
with sequence_ai.connect(sys.argv[1], token=sys.argv[2], pictures="keyframes") as policy_user:
    policy_user.wait_until_ready()
    end_user = time.monotonic() + float(sys.argv[3])
    threads_user = [threading.Thread(target=camera_user, args=(w, policy_user, end_user)) for w in pictures_user]
    for thread_user in threads_user:
        thread_user.start()
    while not all(said_user["observed"].values()) and not said_user["errors"]:
        time.sleep(0.01)
    while time.monotonic() < end_user and not said_user["errors"]:
        try:
            policy_user.act()
            said_user["acts"] += 1
        except Exception as exc:
            said_user["errors"].append(f"act: {type(exc).__name__}: {exc}"[:800])
        time.sleep(0.05)
    for thread_user in threads_user:
        thread_user.join()
print(json.dumps(said_user), flush=True)
'''


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _serve(folder: pathlib.Path, policy: str, port: int, **env: str) -> subprocess.Popen:
    """sequence serve of `policy` (a folder of `folder`) on `port`, in a process group of its own, once its port is
    open."""
    server = subprocess.Popen([sys.executable, "-m", "seq", "serve", policy, "--port", str(port), "--token", TOKEN],
                              cwd=folder, env={**ENV, "HOME": str(folder), **env}, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE, text=True, start_new_session=True)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and server.poll() is None:
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                return server
        time.sleep(0.05)
    _kill(server)
    raise AssertionError(f"sequence serve did not open its port: {server.stderr.read()[-2000:]}")


def _kill(server: subprocess.Popen) -> None:
    """SIGKILL to the server and what it started, as a machine's power cut or an out-of-memory kill would end it."""
    try:
        os.killpg(server.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    server.wait(10)


def _policy(folder: pathlib.Path, name: str, source: str) -> None:
    (folder / name).mkdir(parents=True)
    (folder / name / "policy.py").write_text(textwrap.dedent(source))


def _said(out: str) -> dict:
    lines = [line for line in out.splitlines() if line.startswith("{")]
    return json.loads(lines[-1]) if lines else {}


def test_a_server_killed_and_started_again_20_times_never_stops_a_robot_that_observes_two_cameras(tmp_path):
    """Each server started answers the loop's acts, and the robot ends as it was asked to: none of its observations was
    refused or went to its policy broken, and its process was not ended by a signal.
    [before, where it was found: once in 4 kills the robot stopped on "observe(): cameras/front: the H.264 encoder
    answered 0 packets for one frame". Whether the kept-back observation and the loop's next meet in one encoder is a
    matter of the machine's timing: on a loaded machine they did not in 20 kills, before as after - the two threads
    below meet there every time]"""
    _policy(tmp_path, "newest_policy_user", NEWEST)
    acted, port = tmp_path / "acted.txt", _free_port()
    (tmp_path / "robot.py").write_text(textwrap.dedent(ROBOT_ONE))
    server = _serve(tmp_path, "newest_policy_user", port, ACTED=str(acted), SERVE_N="0")
    robot = subprocess.Popen([sys.executable, str(tmp_path / "robot.py"), f"http://127.0.0.1:{port}", TOKEN],
                             cwd=tmp_path, env=ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
    answered = []                                   # the acts each server started answered
    try:
        for n in range(KILLS + 1):
            if n:
                server = _serve(tmp_path, "newest_policy_user", port, ACTED=str(acted), SERVE_N=str(n))
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and robot.poll() is None:
                if (acted.read_text().split() if acted.exists() else []).count(str(n)) >= ACTS_EACH:
                    break
                time.sleep(0.05)
            answered.append((acted.read_text().split() if acted.exists() else []).count(str(n)))
            if robot.poll() is not None or answered[-1] < ACTS_EACH:
                break
            if n < KILLS:
                _kill(server)
                time.sleep(DOWN_S)
        out, err = robot.communicate(timeout=60)            # its input closed: it ends its loop and says so
    finally:
        if robot.poll() is None:
            robot.kill()
            robot.wait(10)
        _kill(server)
    said = _said(out)
    assert robot.returncode == 0, (robot.returncode, answered, err[-3000:])
    assert said.get("error") is None, (answered, said)
    assert len(answered) == KILLS + 1 and min(answered) >= ACTS_EACH, (answered, said)   # every server it started


def test_two_threads_handing_over_observations_of_one_episode_each_reach_its_policy_as_they_were_made(tmp_path):
    """A policy that keeps every observation, so neither thread's is kept back for a newer: each is encoded in its turn,
    and every picture its policy is handed is the one its thread made - the robot never told its encoder failed.
    [fails before, within seconds: one thread told "observe(): cameras/front: the H.264 encoder answered 0 packets for
    one frame" as the other was told it answered 2 - or the policy raised "Invalid data found when processing input",
    or the robot's process was ended by SIGSEGV]"""
    _policy(tmp_path, "keeps_policy_user", KEEPS)
    seen, port = tmp_path / "seen.txt", _free_port()
    (tmp_path / "robot.py").write_text(textwrap.dedent(ROBOT_TWO))
    server = _serve(tmp_path, "keeps_policy_user", port, SEEN=str(seen))
    try:
        done = subprocess.run([sys.executable, str(tmp_path / "robot.py"), f"http://127.0.0.1:{port}", TOKEN,
                               str(TWO_S)], cwd=tmp_path, env=ENV, capture_output=True, text=True, timeout=180,
                              check=False)
    finally:
        _kill(server)
    said = _said(done.stdout)
    assert done.returncode == 0, (done.returncode, done.stderr[-3000:])
    assert said["errors"] == [], said
    assert min(said["observed"].values()) >= 20 and said["acts"] >= 20, said
    handed = [line.split() for line in seen.read_text().splitlines()]
    wrong = [h for h in handed if h[1:] != (["1", "1"] if h[0] == "bright" else ["0", "0"])]
    assert len(handed) >= 40 and not wrong, (len(handed), wrong[:5])
