# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The quickstart's robot loop, run as examples/quickstart_robot.py has it, on a clock and a policy of the tests' own: each
answer comes `latency` s after it is asked for, the rest takes no time, so what is read is the loop's own doing. The
next answer is asked for 5 steps after the last one was, right after an observation; played from the step the robot has
reached once it is in, so no row of an answer plays twice; and, where the rows run out first, waited for with the robot
still. One that raises, or comes once its steps' time has passed, is never played: the robot is held still, and goes on
from a fresh answer. Also that docs/quickstart.md shows the same code and what it costs, and that the package offers no
loop of its own in its place.

WHY a clock of the tests' own: the round trips at which a robot must not wait are a few of its steps apart (67 ms each),
and a busy machine's sleeps are not that exact. Every answer is limited in number, so a loop that asks and plays none of
them fails the test rather than running for ever: a loop that counts to its replan step by the rows left of an answer,
after leaving out those already past, asks too late after a slow answer, or never; and one that leaves out every row of
an answer slower than its rows play, and asks again, never moves the robot.
"""
import pathlib
import sys
import types

import numpy as np
import pytest

from sequence_ai.network import loop

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "quickstart_robot.py"
HZ, VALID, REPLAN = 15, 8, 5                        # the quickstart's policy, and the robot's loop as it ships


class NeverStops(BaseException):
    """The loop asked for far more answers than its steps need, as one that asks and plays none of them does for ever.
    Not an Exception, so the loop's own `except Exception` lets it through to the test."""


class Robot:
    """The robot and what connect() returns, on one clock. Its k-th answer's row i is [k, i, 0, ...], `rows` of them,
    and it is in `latency` s after it was asked for; either may be a list, one each (the last for every later
    answer). Act number `fail_at` raises. It keeps each step it was moved (`moved`, its (k, i), and `times`, when);
    of each answer, how many steps it had been moved as it was asked for, when, and whether in the background
    (`asked`); how many it had been moved as each observation was handed over (`observed`); and how often it was held
    still and waited for its server."""

    def __init__(self, latency=0.0, rows=VALID, fail_at: int = -1) -> None:
        self.latency, self.rows, self.fail_at = latency, rows, fail_at
        self.now, self.background, self.acts = 0.0, False, 0
        self.moved, self.times, self.asked, self.observed = [], [], [], []
        self.ready = self.held = 0

    @staticmethod
    def _of(value, k):
        return value[min(k, len(value) - 1)] if isinstance(value, list) else value

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def wait_until_ready(self):
        self.ready += 1

    def observe(self, observation):
        self.observed.append(len(self.moved))

    def move(self, row):
        self.moved.append((int(row[0]), int(row[1])))
        self.times.append(self.now)

    def hold(self):
        self.held += 1

    def act(self):
        k, self.acts = self.acts, self.acts + 1
        if k > 2000:
            raise NeverStops(f"{k} answers asked for, {len(self.moved)} steps played")
        self.asked.append((len(self.moved), self.now, self.background))
        if not self.background:
            self.now += self._of(self.latency, k)
        if k == self.fail_at:
            raise RuntimeError("the server is gone")
        rows = self._of(self.rows, k)
        answer = np.zeros((rows, 7), np.float32)
        answer[:, 0], answer[:, 1] = k, np.arange(rows)
        return {"actions": answer}

    def stats(self):
        return {"latency_us": {"act_us": {"n": self.acts, "max": 0.0}}}

    # ── concurrent.futures.ThreadPoolExecutor and time, on the robot's clock ─────────────────────────────────────────
    def pool(self, workers):
        return self

    def submit(self, call, *args):
        at = self.now + self._of(self.latency, self.acts)
        self.background = True
        try:
            value, error = call(*args), None
        except Exception as e:  # noqa: BLE001 - raised from result(), as a future's is
            value, error = None, e
        finally:
            self.background = False

        def result():
            self.now = max(self.now, at)
            if error is not None:
                raise error
            return value

        return types.SimpleNamespace(done=lambda: self.now >= at - 1e-9, result=result)

    def sleep(self, seconds):
        self.now += max(0.0, seconds)


def play(monkeypatch, robot: Robot, *, steps: int = 600, source: "str | None" = None) -> Robot:
    """The example (or `source`) run by `robot` for `steps` steps, with its robot's functions, its clock and its thread
    pool the robot's."""
    source = EXAMPLE.read_text() if source is None else source
    for old, new in (("3 * HZ_USER", str(steps)),
                     ('    """Your robot here: one step\'s 7 joint targets."""\n', "    ROBOT.move(step_user)\n"),
                     ('    """Your robot here: hold still where it is."""\n', "    ROBOT.hold()\n")):
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "sequence_ai", types.SimpleNamespace(connect=lambda url: robot))
        m.setitem(sys.modules, "time", types.SimpleNamespace(monotonic=lambda: robot.now, sleep=robot.sleep))
        m.setitem(sys.modules, "concurrent.futures", types.SimpleNamespace(ThreadPoolExecutor=robot.pool))
        m.setattr(sys, "argv", ["quickstart_robot.py"])
        exec(compile(source, "quickstart_robot.py", "exec"), {"__name__": "__main__", "ROBOT": robot})
    assert len(robot.moved) >= steps                                # one that ends on an answer's rows may play more
    return robot


def stops(robot: Robot) -> list:
    """The waits the robot stood still for, in s: each gap between two steps longer than one step's time."""
    gaps = np.diff(robot.times)
    return [float(g) - 1 / HZ for g in gaps if g > 1 / HZ + 1e-6]


def stale(robot: Robot) -> list:
    """Each step played of an answer whose steps' time had passed as it came: asked for as the robot moved, and played
    its rows' time or more after the step it was for. One asked for as the robot stood still is its plan from there,
    however long it took."""
    out = []
    for (k, i), at in zip(robot.moved, robot.times):
        _, when, background = robot.asked[k]
        if background and at - when >= (i + VALID) / HZ:
            out.append((k, i, round(at - when, 3)))
    return out


@pytest.mark.parametrize("ms", [20, 50, 100, 150, 200])
def test_at_the_round_trips_a_robot_has_the_arm_never_stops_and_each_answer_is_asked_for_five_steps_after_the_last(
        monkeypatch, ms):
    robot = play(monkeypatch, Robot(latency=ms / 1000))
    assert stops(robot) == []
    assert np.allclose(np.diff(robot.times), 1 / HZ)                # nor hurries
    assert set(np.diff([moved for moved, _, _ in robot.asked])) == {REPLAN}
    assert robot.held == 0 and stale(robot) == []


def test_an_answer_in_four_steps_of_being_asked_for_never_stops_the_arm_and_one_later_does(monkeypatch):
    """The bound docs/quickstart.md says: the 8 steps an answer may play, less the 5 before the next is asked for, and
    the step it is asked for in."""
    left = VALID - REPLAN + 1
    bound = left / HZ
    assert f"comes within {left} steps" in " ".join((ROOT / "docs" / "quickstart.md").read_text().split())
    assert stops(play(monkeypatch, Robot(latency=bound - 0.001))) == []
    waits = stops(play(monkeypatch, Robot(latency=bound + 0.010)))
    assert waits and max(waits) == pytest.approx(0.010, abs=1e-6)   # it waits for what is left, and no longer


@pytest.mark.parametrize("ms", [20, 150, 400, 520])
def test_no_row_plays_twice_and_each_answer_goes_on_from_the_step_the_robot_has_reached(monkeypatch, ms):
    robot = play(monkeypatch, Robot(latency=ms / 1000), steps=200)
    assert len(set(robot.moved)) == len(robot.moved)
    by: dict = {}
    for k, i in robot.moved:
        by.setdefault(k, []).append(i)
    for k, rows in by.items():
        assert rows == list(range(rows[0], rows[0] + len(rows))), (k, rows)     # in order, none left out
        if k:
            # as many rows past as steps played since it was asked for: it begins at the step the robot has reached
            assert rows[0] == robot.moved.index((k, rows[0])) - robot.asked[k][0], (k, rows)
    assert robot.observed == list(range(len(robot.moved) + 1))      # one before the first answer, then one a step
    assert robot.held == 0 and stale(robot) == []                   # each was in before its steps' time had passed


@pytest.mark.parametrize("latency", [2.0, [0.1, 0.1, 1.2, 1.2, 1.2, 0.1, 2.0, 0.1, 0.6, 0.6, 0.1]])
def test_an_answer_that_comes_once_its_steps_time_has_passed_is_never_played_and_the_robot_still_goes_on(
        monkeypatch, latency):
    """Every answer 2 s, almost four times the 8 rows' 0.53 s, and several slow ones in a row. Leaving out every row of
    such an answer and asking again at once would never move the robot where each is as slow, and keeping a row of it
    would play a step for a moment long gone. The loop holds the robot still, hands over a new observation and plays its
    answer from the first row, as it has not moved since."""
    robot = play(monkeypatch, Robot(latency=latency), steps=200)
    assert stale(robot) == [] and len(set(robot.moved)) == len(robot.moved)
    assert robot.held >= 3
    assert min(np.diff(robot.times)) >= 1 / HZ - 1e-6               # after each wait, its own pace
    fresh = {k for k, (_, _, background) in enumerate(robot.asked) if not background}
    for k in fresh & {k for k, _ in robot.moved}:
        assert (k, 0) in robot.moved                                # from its first row, each of them


def test_answers_of_any_length_are_played_and_the_next_asked_for_as_one_runs_out(monkeypatch):
    """A policy whose answers vary: one shorter than 5 rows asks for the next as they run out, and one that ended before
    the step the robot had reached is passed over, never an index past its end."""
    robot = play(monkeypatch, Robot(latency=0.15, rows=[8, 2, 8, 1, 3, 8, 2, 8, 1]), steps=100)
    assert len(set(robot.moved)) == len(robot.moved)


def test_where_an_act_raises_the_robot_is_held_still_until_the_server_answers_and_goes_on_from_a_fresh_answer(
        monkeypatch):
    robot = play(monkeypatch, Robot(latency=0.1, fail_at=3), steps=100)
    assert robot.held == 1 and robot.ready == 2                     # ready at the start, and once more after the act
    after = [(k, i) for k, i in robot.moved if k > 3]
    assert after[0] == (4, 0)                                       # the answer it asked for then, from its first row


def test_the_quickstart_page_shows_the_example_and_says_what_an_observation_a_step_costs():
    page, example = (ROOT / "docs" / "quickstart.md").read_text(), EXAMPLE.read_text()
    code = page[page.index("```python\nimport sys\nimport time\nfrom concurrent") + len("```python\n"):]
    assert example.endswith(code[:code.index("```\n")])
    said = " ".join(page.split())                                   # its lines wrap where they will
    assert "5 times as many observations as one an answer would, and 8 times" in said


def test_the_package_offers_no_loop_of_its_own():
    """play() is gone: a robot's loop is its own, on connect(). What reads an answer's steps stays, for the server."""
    import sequence_ai.network as network

    assert not hasattr(network, "play") and not hasattr(loop, "play") and loop.__all__ == ["steps"]
    for page in [ROOT / "README.md", *(ROOT / "docs").rglob("*.md"), *(ROOT / "examples").rglob("*"),
                 *(ROOT / "public").rglob("*.md"), ROOT / "sequence_ai" / "network" / "__init__.py"]:
        if page.is_file() and page.suffix in (".md", ".py", ".txt"):
            text = page.read_text()
            assert "play()" not in text and "import play" not in text and "network.play" not in text, page


def test_an_answers_steps_are_the_answer_itself_or_its_one_list_or_its_actions():
    chunk = np.zeros((5, 7))
    assert loop.steps([1, 2]) == [1, 2] and loop.steps(chunk) is chunk
    assert loop.steps({"actions": chunk, "state": "x"}) is chunk
    assert loop.steps({"actions": chunk, "gripper": np.zeros(5)}) is chunk
    assert loop.steps({"arm": chunk}) is chunk
    with pytest.raises(ValueError, match="which of the answer's values are its steps"):
        loop.steps({"left": chunk, "right": chunk})
