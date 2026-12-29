# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The examples run: each component's own, and the quickstart's robot against its server. An example that stops running
is a line in the README that is no longer true.
"""
import contextlib
import gc
import importlib.util
import os
import pathlib
import re
import socket
import subprocess
import sys
import textwrap
import time

import pytest

from tests.network._listener import free_port

EXAMPLES = pathlib.Path(__file__).resolve().parents[2] / "examples"
NEEDS = {"frames": "PIL", "one_write": "uvicorn", "ping": "websockets", "msgpack_io": "numpy"}


# the examples import the checkout under test, whatever is installed
ENV = {**os.environ,
       "PYTHONPATH": os.pathsep.join(filter(None, [str(EXAMPLES.parent), os.environ.get("PYTHONPATH")]))}


def _run(path, *args, timeout=60):
    return subprocess.run([sys.executable, str(path), *args], capture_output=True, text=True, timeout=timeout,
                          cwd=EXAMPLES.parent, env=ENV)


@pytest.mark.parametrize("name", sorted(p.stem for p in (EXAMPLES / "components").glob("*.py")))
def test_each_components_own_example_runs(name):
    need = NEEDS.get(name)
    if need and importlib.util.find_spec(need) is None:
        pytest.skip(f"needs {need}")
    done = _run(EXAMPLES / "components" / f"{name}.py")
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip()


def _needs(*names: str) -> None:
    """Skip where one of them is not installed: what serving a policy here takes."""
    for need in names:
        if importlib.util.find_spec(need) is None:
            pytest.skip(f"needs {need}")


def _served_and_asked(tmp_path, served: str, policy: str, robot: str) -> str:
    """A page's own lines, run as its reader copies them: `policy` saved as <served>/policy.py and served with
    `sequence serve <served>`, then `robot` run against it - a free port where it says 8000, and the token the server
    printed where it says "..." -: what it printed."""
    (tmp_path / served).mkdir()
    (tmp_path / served / "policy.py").write_text(policy)
    port = free_port()
    assert 'token="..."' in robot
    # what it keeps for its next start (sequence_ai.engine.kept) goes in the test's own folder
    server = subprocess.Popen([sys.executable, "-m", "seq", "serve", served, "--port", str(port), "--host",
                               "127.0.0.1"], cwd=tmp_path, env={**ENV, "HOME": str(tmp_path)}, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.time() + 30
        while time.time() < deadline and server.poll() is None:
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.1)
        if server.poll() is not None:
            said = server.stdout.read()
            if "requires gpu=" in said:
                pytest.xfail("@seq.policy without gpu= is served by a release in which gpu= is optional")
            raise AssertionError(said[-2000:])
        # what a reader copies from it: the token in the line that says how to connect, printed before its port opened
        line = next(line for line in iter(server.stdout.readline, "") if line.startswith("serving "))
        token = re.search(r'token="([^"]+)"', line).group(1)
        (tmp_path / "robot.py").write_text(robot.replace("8000", str(port)).replace('token="..."', f'token="{token}"'))
        done = subprocess.run([sys.executable, str(tmp_path / "robot.py")], capture_output=True, text=True,
                              timeout=60, cwd=tmp_path, env=ENV)
        assert done.returncode == 0, done.stderr[-2000:]
        return done.stdout.strip()
    finally:
        server.terminate()
        server.wait(10)


def test_the_readmes_quick_start_runs_as_a_reader_copies_it(tmp_path):
    """README.md's Quick start, your own policy - after the toy policy it opens with: its policy class
    saved as my_policy_user/policy.py and served with `sequence serve`, on a free port where it says 8000, and its
    robot's lines run against it, the token the server printed where they leave it out ("..."), get a chunk of 10 steps
    of 7 joints."""
    _needs("uvicorn", "httpx", "numpy", "pydantic", "av")     # pydantic: the contract, sequence_ai.base
    quick = (EXAMPLES.parent / "README.md").read_text().split("## Quick start", 1)[1].split("\n## ", 1)[0]
    # the policy's block and its robot's: the blocks after the toy policy's, which the test below runs
    blocks = re.findall(r"```python\n(.*?)```", quick, re.S)
    policy = next(b for b in blocks if "@sequence_ai.policy" in b)
    robot = blocks[blocks.index(policy) + 1]
    # connect() waits until the policy can answer before the robot moves, so its robot neither opts out (wait=False)
    # nor waits again
    assert "@sequence_ai.sample" in policy and "gpu=" not in policy
    assert "wait=False" not in robot and "wait_until_ready()" not in robot
    assert _served_and_asked(tmp_path, "my_policy_user", policy, robot).splitlines()[-1] == "(10, 7)"


# The toy policy as its template is: where the arm is and where it should go in, a step of at most 0.1 toward it out.
# Served in its template's place, so a suite with no network still runs the lines it is the first of: where there is a
# folder of that name here, `sequence serve toy-policy` serves it instead (`sequence serve --help`).
TOY = """import seq


@seq.policy(name="toy-policy", hz=15, action_chunk_valid_len=1)
class ToyPolicy(seq.Policy):
    @seq.sample
    def sample(self):
        return [("observe", {"state": [0.0], "target": [0.5]}), ("act",)]

    @seq.infer
    def infer(self, obs, *, seed=None):
        step = obs["target"][0] - obs["state"][0]
        return {"actions": [[max(-0.1, min(0.1, step))]]}
"""


def test_the_readmes_first_action_runs_as_a_reader_copies_it(tmp_path):
    """README.md's first lines, which the docs' front page has too: `sequence serve toy-policy`, then the four lines
    against it - connect(), which waits until it can answer, observe, act, print - the printed token in place of "...",
    print the action the comment beside them says."""
    _needs("uvicorn", "httpx", "numpy", "pydantic")
    quick = (EXAMPLES.parent / "README.md").read_text().split("## Quick start", 1)[1].split("\n## ", 1)[0]
    serve = re.search(r"```bash\n(.*?)```", quick, re.S).group(1).split()
    assert serve[:2] == ["sequence", "serve"]
    robot = re.search(r"```python\n(.*?)```", quick, re.S).group(1)
    said = re.search(r"# (\{.*?\})", robot).group(1)               # what it says it prints, in the comment beside it
    assert _served_and_asked(tmp_path, serve[2], TOY, robot) == said


def test_the_quickstarts_first_file_is_four_lines_and_its_loop_comes_after():
    """docs/quickstart.md gives the robot four lines first - connect, which waits until it can answer, observe, act,
    print - and the loop after them, in a section of its own that begins by saying what it does: a reader's first file
    is not the loop. Waited for before the robot first looks: an observation a long wait for its worker leaves too old
    is never acted on, and a reader's first run should not meet that - connect() waits, with no wait=False."""
    page = (EXAMPLES.parent / "docs" / "quickstart.md").read_text()
    sections = page.split("\n## ")
    first, loop = (next(n for n, s in enumerate(sections) if s.startswith(head)) for head in ("4. ", "5. "))
    robots = [re.findall(r"```python\n(.*?)```", sections[n], re.S) for n in (first, loop)]
    assert [len(r) for r in robots] == [1, 1]
    # connect (with its import), which waits until ready, observe, act, print: the lines of code, less imports,
    # comments and blank ones
    lines = [ln for ln in robots[0][0].splitlines() if ln.strip() and not ln.strip().startswith(("#", "import "))]
    assert len(lines) <= 4 and "connect(" in lines[0] and "wait=False" not in lines[0] and ".observe(" in lines[1]
    assert "print(policy_user.act()" in lines[-1]
    # The documented loop is the runnable user program, and owns its own cadence and error handling.
    example = (EXAMPLES / "quickstart_robot.py").read_text()
    assert example.endswith(robots[1][0])
    assert "observe=read_obs_user" in robots[1][0] and "except Unavailable" in robots[1][0]
    opening = sections[loop].split("\n\n")[1]
    assert "plays your policy's answers" in opening and opening.count(". ") <= 1, opening    # what it does, at once


def test_the_quickstarts_first_action_runs_as_a_reader_copies_it(tmp_path):
    """docs/quickstart.md's policy, served, and the four lines of its robot's first file against it."""
    _needs("uvicorn", "httpx", "numpy", "pydantic", "av")
    page = (EXAMPLES.parent / "docs" / "quickstart.md").read_text()
    policy, robot = (re.search(r"```python\n(.*?)```", page.split(f"\n## {head}", 1)[1], re.S).group(1)
                     for head in ("2. ", "4. "))
    said = re.search(r"# (\(\d.*?\))", robot).group(1)
    assert _served_and_asked(tmp_path, "my_policy_user", policy, robot) == said


@contextlib.contextmanager
def _quickstart_served(tmp_path):
    """The example's policy served with `sequence serve`, as README.md runs the quickstart's two halves on one machine:
    yields a function that runs a robot's program against it, its address and token as the reader gives them, and
    returns how it ran."""
    _needs("uvicorn", "httpx", "numpy", "pydantic", "av")
    port, token = free_port(), "quickstart-user"
    server = subprocess.Popen([sys.executable, "-m", "seq", "serve", str(EXAMPLES / "quickstart_policy"), "--port",
                               str(port), "--host", "127.0.0.1", "--token", token], cwd=tmp_path,
                              env={**ENV, "HOME": str(tmp_path)}, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
    try:
        deadline = time.time() + 30
        while time.time() < deadline and server.poll() is None:
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.1)
        yield lambda robot: subprocess.run([sys.executable, str(robot), f"http://127.0.0.1:{port}"],
                                           capture_output=True, text=True, timeout=60, cwd=tmp_path,
                                           env={**ENV, "SEQ_SERVE_TOKEN": token})
    finally:
        server.terminate()
        server.wait(10)


def test_the_quickstart_robot_plays_its_servers_answers(tmp_path):
    """Both halves of the quickstart as README.md runs them on one machine: the example's policy served with `sequence
    serve`, and the example's robot playing its answers through its own loop."""
    with _quickstart_served(tmp_path) as robot:
        done = robot(EXAMPLES / "quickstart_robot.py")
    assert done.returncode == 0, done.stderr[-2000:]
    # the pretend arm says where its joints went at each step it played, and they turned: the stand-in policy's
    # answers take each joint 0.01 further a step from where the robot said it was.
    joints = [[float(j) for j in line.split()[1:]] for line in done.stdout.splitlines()
              if line.startswith("joints ")]
    assert len(joints) == 45 and all(len(row) == 7 for row in joints), done.stdout
    assert [row[0] for row in joints] == [round(0.01 * (n + 1), 2) for n in range(45)], done.stdout


def test_the_quickstarts_pretend_camera_is_never_taken_for_a_stuck_one(tmp_path):
    """The quickstart's robot run as its reader runs it is warned of nothing: its pretend camera hands act() a new
    picture at each read, as a real camera does. The same robot with a camera that hands act() the same gray picture
    each time is warned: the warning is the one act() gives."""
    said = "the same picture twice in a row"
    example = (EXAMPLES / "quickstart_robot.py").read_text()
    with _quickstart_served(tmp_path) as robot:
        done = robot(EXAMPLES / "quickstart_robot.py")
        assert done.returncode == 0 and said not in done.stderr, done.stderr[-2000:]
        moving = "image_user[:, next(frames_user) % 224] = 255"
        assert example.count(moving) == 1
        stuck = tmp_path / "stuck_camera.py"
        stuck.write_text(example.replace(moving, "pass"))         # the gray picture alone, at every read
        done = robot(stuck)
    assert done.returncode == 0 and said in done.stderr, done.stderr[-2000:]


# examples/fleet_on_serve.py run as at a terminal, and Ctrl+C pressed while its robots connect or once they send their
# acts: then, as its program ends - os._exit() or not -, how many threads are still in a robot's loop. Read from the
# threads' stacks: a Thread.join() that Ctrl+C interrupts has CPython 3.12 and earlier call a running thread not alive.
_PRESSED = textwrap.dedent("""
    import os, runpy, signal, sys, threading, time

    # Ctrl+C as at a terminal: a suite run in a shell's background hands SIGINT down ignored
    signal.signal(signal.SIGINT, signal.default_int_handler)
    path, when = sys.argv[1], sys.argv[2]
    if when == "taken":                          # by the thread that presses it: every other holds it back
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})

    def inside(function):
        def called(frame):
            while frame is not None:
                yield frame.f_code.co_name
                frame = frame.f_back
        return sum(function in called(frame) for frame in sys._current_frames().values())

    def said():
        print(f"robots still driving: {inside('drive')}", flush=True)

    exit_now = os._exit

    def ends(status):
        said()
        exit_now(status)

    os._exit = ends

    def press():
        # "connecting": the server warming up, its first robot's connect() waiting; the others: its robots acting
        deadline = time.monotonic() + 60
        while not inside("serve" if when == "connecting" else "drive"):
            if time.monotonic() > deadline:
                print("no thread reached it", flush=True)
                os._exit(3)
            time.sleep(0.01)
        time.sleep(0.3 if when == "connecting" else 1.0)
        print("pressed at", time.monotonic(), flush=True)
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=press, daemon=True).start()
    sys.argv = [path]
    try:
        runpy.run_path(path, run_name="__main__")
    finally:
        said()
""")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("when", ["connecting", "driving", "taken"])
def test_ctrl_c_stops_the_fleets_robots_first_and_ends_it_with_no_traceback(when):
    """Ctrl+C in examples/fleet_on_serve.py stops each robot first, closes its connection, and ends the program at once
    as `sequence` ends on Ctrl+C: exit status 130 and one line, no traceback. "taken": the system hands it to a thread
    of the program that is not its main one, as it may on a crowded machine while threads start - which wakes no wait of
    the main one, whose robots drove on for the rest of their 30 s."""
    _needs("uvicorn", "httpx", "numpy", "pydantic")
    program = subprocess.Popen([sys.executable, "-c", _PRESSED, str(EXAMPLES / "fleet_on_serve.py"), when],
                               cwd=EXAMPLES.parent, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        # read once, at its end: a readline() before it takes both lines where both have come, and it gives neither
        out, err = program.communicate(timeout=120)
        ended = time.monotonic()
    finally:
        program.kill()
        program.wait()
    pressed, _, out = out.partition("\n")
    assert pressed.startswith("pressed at "), (pressed, err[-3000:])
    took = ended - float(pressed.removeprefix("pressed at "))
    # but for the line a robot that waited for the server's warm-up says of it
    lines = [line for line in err.splitlines() if line.strip() and "is warming up" not in line]
    assert program.returncode == 130 and "Traceback" not in err, err[-3000:]
    assert len(lines) == 1 and lines[0].startswith("cancelled: Ctrl+C stopped the robots"), err[-3000:]
    assert out.strip() == "robots still driving: 0" and took < 5, (out, took)


def test_the_fleets_proxy_closes_a_robots_connection_its_gone_server_refuses_and_says_nothing():
    """examples/fleet_on_serve.py's proxy (Delay) whose server is gone - Ctrl+C stopped it, so the connection it opens
    for a robot then is refused - closes that robot's connection and says nothing."""
    _needs("uvicorn", "httpx", "numpy", "pydantic")
    spec = importlib.util.spec_from_file_location("fleet_on_serve", EXAMPLES / "fleet_on_serve.py")
    fleet = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fleet)
    delay = fleet.Delay(free_port(), 20.0)            # its server's port, where nothing listens any longer
    said = []
    delay._loop.set_exception_handler(lambda loop, context: said.append(context))
    try:
        with socket.create_connection(("127.0.0.1", delay.port), timeout=5) as robot:
            assert robot.recv(1) == b""                # the robot's connection closed, not left open
        gc.collect()                                   # a task's exception never retrieved is said as it is collected
        time.sleep(0.1)
        assert said == []
    finally:
        delay._loop.call_soon_threadsafe(delay._loop.stop)


def test_the_package_offers_no_loop_of_its_own():
    """There is no play(): a robot's loop is its own, on connect(). What reads an answer's steps stays, for the
    server."""
    import sequence_ai.network as network
    from sequence_ai.network import loop

    assert not hasattr(network, "play") and not hasattr(loop, "play") and loop.__all__ == ["steps"]
    for page in [EXAMPLES.parent / "README.md", *(EXAMPLES.parent / "docs").rglob("*.md"), *EXAMPLES.rglob("*"),
                 *(EXAMPLES.parent / "public").rglob("*.md"),
                 EXAMPLES.parent / "sequence_ai" / "network" / "__init__.py"]:
        if page.is_file() and page.suffix in (".md", ".py", ".txt"):
            text = page.read_text()
            assert "play()" not in text and "import play" not in text and "network.play" not in text, page


def test_an_answers_steps_are_the_answer_itself_or_its_one_list_or_its_actions():
    """Serve reads action rows from arrays or named model outputs to validate its example."""
    np = pytest.importorskip("numpy")
    from sequence_ai.network import loop

    chunk = np.zeros((5, 7))
    assert loop.steps([1, 2]) == [1, 2] and loop.steps(chunk) is chunk
    assert loop.steps({"actions": chunk, "state": "x"}) is chunk
    assert loop.steps({"actions": chunk, "gripper": np.zeros(5)}) is chunk
    assert loop.steps({"arm": chunk}) is chunk
    with pytest.raises(ValueError, match="which of the answer's values are its steps"):
        loop.steps({"left": chunk, "right": chunk})
