# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What a robot recorded with its arm (connect(arm=, record=)), read through the same arm: each frame's observation is
what the policy was handed for it, and its action the answer that the arm made its step of - found from the arm's own
action(), or by its answered(command, state) where that cannot be turned back.

Each robot here is recorded as one is: a real server on this machine, act(), and move() of each step.

    python -m pytest -q tests/arms/test_recorded_with_it.py
"""
import json
import re
import threading

import numpy as np
import pytest

pytest.importorskip("sequence_ai.base")
pytest.importorskip("pyarrow")
pytest.importorskip("av")

import sequence_ai  # noqa: E402
from sequence_ai.arms import robot  # noqa: E402
from sequence_ai.arms.recorded import Recorded, load  # noqa: E402
from sequence_ai.engine.lerobot import Episodes  # noqa: E402
from sequence_ai.errors import InvalidRequest  # noqa: E402
from tests import _typed  # noqa: E402
from tests.arms._recording import scene, served  # noqa: E402
from tests.arms.robots import write_arm  # noqa: E402

HZ, STEPS = 200, 6
POLICY = '''
import numpy as np
import seq

HANDED, GAVE = [], []


@seq.policy(name="towels-user", hz=@HZ@)
class TowelsUser(seq.Policy):
    """Answers that are its own of each act: @WIDE@ numbers a step, the last a gripper's."""

    @seq.infer
    def infer(self, obs: dict):
        rows = np.random.default_rng(len(GAVE)).uniform(-0.9, 0.9, (6, @WIDE@)).astype(np.float32)
        rows[:, -1] = @LAST@
        HANDED.append(obs)
        GAVE.append(rows)
        return @ANSWER@
'''
# A robot of three joints and a hand, in units of its own: degrees from another zero, one joint turning the other way,
# the hand 0 to 100 open where the policy closes it from 0 to 1.
ARM = '''
import numpy as np
import seq

NAMES, OFF, SIGN = ("pan", "lift", "wrist"), np.array([0.0, 90.0, -45.0]), np.array([1.0, -1.0, 1.0])


@seq.arm(name="bench-user", hardware="robot.urdf")
class Bench_user:
    def observation(self, raw):
        q = [np.deg2rad(s * (raw["motors"][n] - o)) for n, o, s in zip(NAMES, OFF, SIGN)]
        return {"top": raw["cameras"]["top"], "state": [*q, 1 - raw["hand"] / 100], "prompt": raw["task"]}

    def action(self, native, state):
        out = []
        for row in native["actions"]:
            @STEP@
        return out
'''
STEP = '''motors = {n: float(np.rad2deg(v) * s + o) for n, v, s, o in zip(NAMES, row, SIGN, OFF)}
            out.append({"motors": motors, "hand": 100 * (1 - float(row[3]))})'''
NAMES = ("pan", "lift", "wrist")


class Bench:
    """Where its motors are, a camera that shows how many steps it took, and what it was told to do."""

    def __init__(self):
        self.motors, self.hand, self.took, self.sent = dict.fromkeys(NAMES, 3.0), 50.0, 0, []

    def read(self):
        return {"cameras": {"top": scene(self.took, 32, 48)}, "motors": dict(self.motors), "hand": self.hand,
                "task": "fold the towel"}

    def write(self, step):
        self.sent.append(step)
        self.took += 1
        self.motors, self.hand = {n: float(v) + 0.01 for n, v in step["motors"].items()}, float(step["hand"])


@pytest.fixture
def robots(tmp_path, monkeypatch):
    """robots(step=, ...): a robot recorded with the arm those make, two episodes of two answers played to their last
    step (`steps`: those of what act() returned; `by`: whether a person drove them) -> (its dataset, the arm, what the
    policy was handed at each act, what it answered)."""
    monkeypatch.setattr(robot, "cache_dir", lambda: tmp_path / "cache")

    def record(step=STEP, arm=ARM, wide=4, answer='{"actions": rows}', last="rows[:, 0] > 0", bench=Bench, person=None,
               steps=list, by=False):
        folder = write_arm(tmp_path / "arm", "bench-user", arm_py=arm.replace("@STEP@", step))
        policy = POLICY.replace("@WIDE@", str(wide)).replace("@ANSWER@", answer).replace("@LAST@", last)
        said, body = {}, bench()
        with served(tmp_path / "policy", HZ, policy) as url:
            import policy as module

            with sequence_ai.connect(url, token="", observe=body.read, move=body.write, arm=str(folder), limits=None,
                                     record=tmp_path / "runs") as running:
                for _ in range(2):
                    for _ in range(2):
                        for one in steps(running.act()):
                            running.move(one, intervention=by)
                    if person is not None:
                        running.move(person, intervention=True)
                    running.end_episode(success=True)
            assert running.stats()["recorded"]["lost"] == 0
            said.update(handed=list(module.HANDED), gave=list(module.GAVE))
        data = Episodes(tmp_path / "runs", hz=HZ, horizon=STEPS)
        return data, load(folder), said["handed"], said["gave"]

    return record


def alike(data, handed, gave, person=0):
    """Each act's observation and answer, beside the example of the frame its first step is."""
    assert len(data) == len(gave) * STEPS + 2 * person
    for act, (seen, rows) in enumerate(zip(handed, gave)):
        example = data[act * STEPS + act // 2 * person]
        assert example["observation"]["state"] == pytest.approx(np.asarray(seen["state"]), abs=1e-5)
        assert example["observation"]["prompt"] == seen["prompt"] == "fold the towel"
        off = np.abs(example["observation"]["top"].astype(int) - np.asarray(seen["top"], np.uint8).astype(int))
        assert example["observation"]["top"].shape == (32, 48, 3) and off.mean() < 4
        assert np.abs(example["actions"] - rows).max() < 1e-5, act


# --- an arm that is turned back by itself -----------------------------------------------------------------------------
# a step a person drove, its keys in another order than action()'s
LED = {"hand": 37.0, "motors": {"wrist": 10.0, "lift": 80.0, "pan": 20.0}}


def test_what_it_recorded_is_what_its_policy_saw_and_answered(robots):
    data, arm, handed, gave = robots()
    alike(Recorded(data, arm), handed, gave)


class Wrists(Bench):
    """One with two arms, a camera on the wrist of each."""

    def read(self):
        return {**super().read(), "cameras": {"left": scene(self.took, 32, 48), "right": scene(self.took + 9, 34, 48)}}


def test_two_cameras_it_was_recorded_with_the_wrong_way_round_change_places_before_its_arm(robots):
    """The arm reads the robot's own keys, and finds each camera's pictures under the other's."""
    both = ARM.replace('"top": raw["cameras"]["top"]', '**{k: raw["cameras"][k] for k in ("left", "right")}')
    data, arm, handed, gave = robots(arm=both, bench=Wrists)
    swap = {"cameras.left": "cameras.right", "cameras.right": "cameras.left"}
    turned = Recorded(Episodes(data.folder, hz=HZ, horizon=STEPS, cameras=swap), arm)
    for act, (seen, rows) in enumerate(zip(handed, gave)):
        example = turned[act * STEPS]
        for name, own in (("left", "right"), ("right", "left")):
            its, was = example["observation"][name], np.asarray(seen[own], np.uint8)
            assert its.shape == was.shape and np.abs(its.astype(int) - was).mean() < 4, (act, name)
        assert np.abs(example["actions"] - rows).max() < 1e-5, act


class Untold(Bench):
    """One that is told what to do in its first episode alone."""

    def read(self):
        return {**super().read(), "task": "fold the towel" if self.took < 2 * STEPS else ""}


def test_an_episode_it_was_told_nothing_in_is_learned_as_its_policy_was_handed_it(robots):
    data, arm, handed, _ = robots(bench=Untold)
    assert [seen["prompt"] for seen in handed] == ["fold the towel", "fold the towel", "", ""]
    learned = Recorded(data, arm)
    for act, seen in enumerate(handed):
        assert learned[act * STEPS]["observation"]["prompt"] == seen["prompt"], act
    assert learned.notes == ["1 of 2 episodes do not say what the robot was asked to do: 1. The policy learns from "
                             "them with no instruction"]


def told(*words, key=True):
    """A robot that is told `words`, one at each of its four answers; `key`: whether what it sends holds a task while
    it is told none."""
    class Told(Bench):
        def read(self):
            seen, now = super().read(), words[min(self.took // STEPS, 3)]
            seen["task"] = now
            if not (now or key):
                del seen["task"]
            return seen
    return Told


FOLD, STACK = "fold the towel", "stack the cups"
NEVER = "no episode says what the robot was asked to do"
LATER = "1 of 2 episodes do not say what the robot was asked to do: 0"


@pytest.mark.parametrize("key", [True, False], ids=["an empty one till then", "no key till then"])
@pytest.mark.parametrize("words, tasks, says", [
    (("", FOLD, FOLD, FOLD), ["unspecified", FOLD], None), (("", "", FOLD, FOLD), ["unspecified", FOLD], LATER),
    (("", FOLD, STACK, FOLD), ["unspecified", FOLD, STACK], None), (("", "", "", ""), ["unspecified"], NEVER),
], ids=["in its first episode", "in its second", "another each time", "never"])
def test_one_that_is_told_what_to_do_later_is_learned_as_its_policy_was_handed_it(robots, words, tasks, says, key):
    """The policy that was asked nothing at first acted on nothing, and what it was told then is in the dataset."""
    data, arm, handed, _ = robots(arm=ARM.replace('raw["task"]', 'raw["task"]' if key else 'raw.get("task", "")'),
                                  bench=told(*words, key=key))
    assert tuple(seen["prompt"] for seen in handed) == words and list(data.tasks.values()) == tasks
    learned = Recorded(data, arm)
    assert tuple(learned[act * STEPS]["observation"]["prompt"] for act in range(4)) == words
    assert learned.notes == ([f"{says}. The policy learns from them with no instruction"] if says else [])


def test_joints_within_limits_and_a_hand_open_or_closed_are_turned_back(robots):
    step = '''motors = {n: float(np.clip(np.rad2deg(v) * s + o, -60, 150)) for n, v, s, o in zip(NAMES, row, SIGN, OFF)}
            out.append({"motors": motors, "hand": 100.0 * (row[3] <= 0.5)})'''
    data, arm, handed, gave = robots(step)
    for rows in gave:                       # an answer past a limit was sent as the limit, and is learned as it
        rows[:, 2] = np.maximum(rows[:, 2], np.deg2rad(-15))
    alike(Recorded(data, arm), handed, gave)


def test_a_hand_that_takes_true_and_false_is_turned_back(robots):
    data, arm, handed, gave = robots(STEP.replace("100 * (1 - float(row[3]))", "bool(row[3] <= 0.5)"))
    assert sorted(set(data.action[:, 3])) == [0, 1]
    alike(Recorded(data, arm), handed, gave)


def test_an_angle_that_comes_back_half_a_turn_the_other_way_is_the_same(robots):
    """180 degrees, that a person drove it to and action() sends as -180."""
    step = STEP.replace("float(np.rad2deg(v) * s + o)", "float(np.rad2deg(np.arctan2(np.sin(v), np.cos(v))) * s + o)")
    data, arm, handed, gave = robots(step, person={"motors": {"pan": 180.0, "lift": 80.0, "wrist": 10.0}, "hand": 37.0})
    assert arm.action({"actions": np.full((1, 4), np.pi, np.float32)}, None)[0]["motors"]["pan"] == pytest.approx(-180)
    learned = Recorded(data, arm)
    alike(learned, handed, gave, person=1)
    assert learned.action[-1][0] == pytest.approx(np.pi)


def test_a_hand_by_a_table_is_turned_back(robots):
    step = STEP.replace("100 * (1 - float(row[3]))", "float(np.interp(row[3], [0, 0.4, 1], [100, 30, 0]))")
    data, arm, handed, gave = robots(step, last="rows[:, 0] ** 2")
    alike(Recorded(data, arm), handed, gave)


def test_a_robot_that_takes_whole_ticks_is_turned_back_to_within_one(robots):
    step = STEP.replace("float(np.rad2deg(v) * s + o)", "int(2048 + v * 651.9)")
    data, arm, _, gave = robots(step)
    learned = Recorded(data, arm)
    assert np.abs(learned.action - np.concatenate(gave)).max() <= 1 / 651.9
    made = [[*step["motors"].values(), step["hand"]] for step in arm.action({"actions": learned.action}, None)]
    assert np.abs(np.array(made) - data.action).max() < 1e-3


@pytest.mark.parametrize("arm, answer, wide", [
    (ARM.replace('native["actions"]', "native"), "rows", 4), (ARM, '{"actions": rows}', 5),
    (ARM.replace('native["actions"]', 'np.reshape(native["actions"], (6, 4))'), '{"actions": rows}', 4),
], ids=["an array alone", "one number more, last", "all its steps and no fewer"])
def test_an_answer_of_another_form(robots, arm, answer, wide):
    """And an episode that ends a step after its last whole answer."""
    data, arm, handed, gave = robots(arm=arm, answer=answer, wide=wide, person=LED)
    alike(Recorded(data, arm), handed, [rows[:, :4] for rows in gave], person=1)


class Rows(Bench):
    """One that takes its numbers in a row, the hand's last."""

    def write(self, step):
        super().write({"motors": dict(zip(NAMES, step[:3])), "hand": step[3]})


ROW = "[*(float(np.rad2deg(v) * s + o) for v, s, o in zip(row, SIGN, OFF)), 100 * (1 - float(row[3]))]"


@pytest.mark.parametrize("step, answer, returns", [
    (f"out.append(np.array({ROW}))", '{"actions": rows}', "out"),
    ("pass", "rows", "native * np.array([*np.rad2deg(SIGN), -100]) + np.array([*OFF, 100])"),
], ids=["a list of them", "one array, of one"])
def test_an_arm_whose_steps_are_arrays(robots, step, answer, returns):
    arm = ARM.replace("return out", f"return {returns}")
    arm = arm if answer != "rows" else arm.replace('native["actions"]', "native")
    data, arm, handed, gave = robots(step, arm, answer=answer, bench=Rows)
    alike(Recorded(data, arm), handed, gave)


@pytest.mark.parametrize("step, bench, part, steps, plays", [
    (STEP, Bench, "out[:4]", list, 4), (STEP, Bench, "out[0]", lambda one: [one], 1),
    (f"out.append({ROW})", Rows, "out[0]", lambda one: [one], 1),
], ids=["some of its steps", "one step alone", "one step alone, a list"])
def test_an_answer_the_arm_plays_part_of(robots, step, bench, part, steps, plays):
    data, arm, _, gave = robots(step, arm=ARM.replace("return out", f"return {part}"), bench=bench, steps=steps)
    learned = Recorded(data, arm)
    assert np.abs(learned.action - np.concatenate([rows[:plays] for rows in gave])).max() < 1e-5


def test_a_person_drove_some_of_it(robots):
    data, arm, handed, gave = robots(person=LED)
    learned = Recorded(data, arm)
    alike(learned, handed, gave, person=1)
    assert learned.action[-1] == pytest.approx([np.deg2rad(20), np.deg2rad(10), np.deg2rad(55), 0.63], abs=1e-5)


# --- one that is not --------------------------------------------------------------------------------------------------
WRITE = "write answered(self, command, state) in its arm.py"


@pytest.mark.parametrize("step, more, says", [
    (STEP.replace("float(row[3])", "float(row[3] > 0.5)"),
     {"person": {"motors": dict.fromkeys(NAMES, 20.0), "hand": 37.0}},
     "episode 0, frame 12: no answer was found that bench-user's action() sends hand 37 for"),
    (STEP.replace("zip(NAMES, row", "zip(NAMES, [np.arctan2(row[1], row[0]), *row[1:3]]"), {},
     "episode 0, frame 0: no answer was found that bench-user's action() sends motors.pan "),
    (STEP.replace("zip(NAMES, row", "zip(NAMES, [row[0], row[0] + row[1], row[0] + row[1]]"), {},
     "bench-user's action() makes steps that do not say what actions[2] of the answer was"),
    ("raise RuntimeError('no bus')", None, "bench-user's action() raised RuntimeError: no bus (arm.py:"),
], ids=["a person's step it never sends", "an angle of a cosine and a sine", "a number it never reads", "it raises"])
def test_an_arm_that_is_not_turned_back_says_what_to_write(robots, tmp_path, step, more, says):
    data, arm, *_ = robots(STEP if more is None else step, **(more or {}))
    if more is None:
        arm = load(write_arm(tmp_path / "arm", "bench-user", arm_py=ARM.replace("@STEP@", step)))
    with pytest.raises(InvalidRequest) as refused:
        Recorded(data, arm)
    assert says in str(refused.value) and WRITE in str(refused.value), str(refused.value)


BY_HAND = '''
    def answered(self, command, state):
        assert set(state) == {"cameras", "motors", "hand", "task"}
        q = [np.deg2rad(s * (command["motors"][n] - o)) for n, o, s in zip(NAMES, OFF, SIGN)]
        return {"actions": [[*q, @HAND@]]}
'''


def test_an_arms_own_answered_says_what_a_step_was_made_of(robots):
    """And what is learned of a step of a person's that the arm sends for no answer."""
    step = STEP.replace("float(row[3])", "float(row[3] > 0.5)")
    person = {"motors": dict.fromkeys(NAMES, 20.0), "hand": 37.0}
    data, arm, handed, gave = robots(step, ARM + BY_HAND.replace("@HAND@", '1 - command["hand"] / 100'), person=person)
    learned = Recorded(data, arm)
    alike(learned, handed, gave, person=1)
    assert learned.action[-1][3] == pytest.approx(0.63)


def test_an_arms_own_thing_of_that_name_is_none_of_ours(robots):
    data, arm, handed, gave = robots(arm=ARM + """
    def answered(self):
        return True
""")
    alike(Recorded(data, arm), handed, gave)


def test_an_angle_answered_as_its_cosine_and_its_sine(robots):
    """Half a turn among them: pi, which 32 bits round past it, and which comes back as -pi."""
    step = '''motors = {"pan": np.arctan2(float(row[1]), float(row[0])), "lift": float(row[2]), "wrist": 0.0}
            out.append({"motors": motors, "hand": 100 * (1 - float(row[3]))})'''
    answered = '''
    def answered(self, command, state):
        pan, lift, _ = command["motors"].values()
        return {"actions": [[np.cos(pan), np.sin(pan), lift, 1 - command["hand"] / 100]]}
'''
    circle = "rows[:, 2] > 0; rows[:, :2] /= np.hypot(rows[:, :1], rows[:, 1:2]); rows[2, :2] = -1, 0"
    data, arm, handed, gave = robots(step, ARM + answered, last=circle)
    assert data.action[2, 0] == np.float32(np.pi)
    learned = Recorded(data, arm)
    alike(learned, handed, gave)
    assert learned.notes == []


def test_a_few_steps_that_the_robots_own_loop_changed_are_learned_as_answered_says(robots, train):
    """A hand the arm closes or opens whole, and the loop opens part way first: no answer of the policy's sends that."""
    step, ramped = STEP.replace("float(row[3])", "float(row[3] > 0.5)"), []

    def ramp(steps):
        ramped.append([1 - one["hand"] / 100 for one in steps])
        ramped[-1][0] = 0.5
        return [{**steps[0], "hand": 50.0}, *steps[1:]]

    data, arm, handed, gave = robots(step, ARM + BY_HAND.replace("@HAND@", '1 - command["hand"] / 100'), steps=ramp)
    learned = Recorded(data, arm)
    for rows, hand in zip(gave, ramped):
        rows[:, 3] = hand
    alike(learned, handed, gave)
    assert "says of hand 50: 4 of the 24 steps are none of action()'s" in learned.notes[0]
    left, out, err = train("--arm", "./arm")
    assert left == 0 and "4 of the 24 steps are none of action()'s" in out, err


def test_what_a_person_drove_is_learned_as_answered_says_and_where_action_does_not_agree_is_said(robots):
    data, arm, *_ = robots(arm=ARM + BY_HAND.replace("@HAND@", 'command["hand"] / 100'), by=True)
    assert Recorded(data, arm).notes == [
        f"{data.folder}: episode 0, frame 0: bench-user's action() makes hand 100 of what its answered() says of hand "
        "0: 24 of the 24 steps are none of action()'s, and are learned as answered() says"]


def test_steps_the_robots_own_loop_wrote_in_a_form_of_its_own_are_learned_as_answered_says(robots):
    answered = BY_HAND.replace("@HAND@", "1 - command[3] / 100").replace('command["motors"][n]', "command[k]").replace(
        "for n, o, s in zip(NAMES", "for k, o, s in zip(range(3)")
    data, arm, handed, gave = robots(arm=ARM + answered, bench=Rows, steps=lambda steps: [
        [*one["motors"].values(), one["hand"]] for one in steps])
    learned = Recorded(data, arm)
    alike(learned, handed, gave)
    assert learned.notes == [
        f"{data.folder}: bench-user's action() makes a step of motors.pan, motors.lift, motors.wrist, hand, and the "
        "steps recorded here hold 4 numbers in a row: what is learned of them is what answered() says"]
    with pytest.raises(InvalidRequest, match="hold 4 numbers in a row: write answered"):        # in an order it says
        Recorded(data, load(write_arm(data.folder.parent / "now", "bench-user", arm_py=ARM.replace("@STEP@", STEP))))


def test_an_answered_of_a_motor_that_takes_whole_degrees_may_be_one_off(robots):
    """27.0 degrees is turned back into an answer that action() makes 26.99999 of, and cuts to 26."""
    step = STEP.replace("float(np.rad2deg(v) * s + o)", "int(np.rad2deg(v) * s + o)")
    data, arm, _, gave = robots(step, ARM + BY_HAND.replace("@HAND@", '1 - command["hand"] / 100'))
    made = np.array([[*one["motors"].values()] for one in arm.action({"actions": Recorded(data, arm).action}, None)])
    assert np.abs(made - data.action[:, :3]).max() == 1
    assert Recorded(data, arm).notes == []
    assert np.abs(Recorded(data, arm).action - np.concatenate(gave)).max() <= np.deg2rad(1)


@pytest.mark.parametrize("arm, answer", [
    (ARM.replace('native["actions"]', "native"), "rows"),
    (ARM.replace('native["actions"]', 'np.reshape(native["actions"], (6, 4))'), None),
    (ARM.replace("        q = [", "        self.top = raw['cameras']['top']\n        q = [", 1)
     .replace("        out = []", "        out, top = [], self.top"), None),
], ids=["an array alone", "all its steps and no fewer", "what its observation kept"])
def test_an_arm_that_says_it_itself_is_asked_as_its_robot_asks_it(robots, arm, answer):
    by_hand = BY_HAND.replace("@HAND@", '1 - command["hand"] / 100')
    if answer:
        by_hand = by_hand.replace('{"actions": [[*q, 1 - command["hand"] / 100]]}', '[*q, 1 - command["hand"] / 100]')
    data, arm, handed, gave = robots(arm=arm + by_hand, answer=answer or '{"actions": rows}')
    alike(Recorded(data, arm), handed, gave)


@pytest.mark.parametrize("hand, says", [
    ('command["hand"] / 100',
     "episode 0, frame 0: bench-user's action() makes hand 100 of what its answered() says of hand 0, and not the step "
     "taken of 24 of the 24 the policy sent: each is to undo the other"),
    ('0.0], [*q, 0.0', "episode 0, frame 0: bench-user's answered(command, state) holds 2 steps"),
    ('float("nan")', "episode 0, frame 0: bench-user's answered(command, state) made actions[3] nan"),
    ('command["grip"]', "episode 0, frame 0: bench-user's answered(command, state) raised KeyError: 'grip' (arm.py:"),
], ids=["another way", "two steps", "no number", "it raises"])
def test_an_answered_that_is_not_the_way_back_is_said(robots, hand, says):
    with pytest.raises(InvalidRequest) as refused:
        data, arm, *_ = robots(arm=ARM + BY_HAND.replace("@HAND@", hand))
        Recorded(data, arm)
    assert says in str(refused.value), str(refused.value)


def test_what_action_raises_of_a_whole_answer_is_said_with_its_frame(robots, tmp_path):
    by_hand = ARM + BY_HAND.replace("@HAND@", '1 - command["hand"] / 100')
    data, *_ = robots(arm=by_hand)
    now = by_hand.replace("@STEP@", "raise RuntimeError('no bus')")
    with pytest.raises(InvalidRequest) as refused:
        Recorded(data, load(write_arm(tmp_path / "now", "bench-user", arm_py=now)))
    assert "episode 0, frame 0: bench-user's action() raised RuntimeError: no bus (arm.py:" in str(refused.value)


@pytest.mark.parametrize("mixed", ["np.cumsum(rows, 0) / 6", "(rows + rows[-1]) / 2"], ids=["those before", "the last"])
def test_an_arm_that_makes_a_step_of_several_rows_is_refused(robots, mixed):
    arm = ARM.replace("        out = []", "        out, rows = [], native['actions']\n"
                                          f"        native = {{'actions': {mixed}}}")
    data, arm, *_ = robots(arm=arm)
    with pytest.raises(InvalidRequest) as refused:
        Recorded(data, arm)
    assert "bench-user's action() makes a step of more rows of its answer than its own" in str(refused.value)


def test_an_arm_that_adds_where_the_robot_is_is_refused_and_one_answer_a_step_is_not(robots):
    """Each step of an answer is sent from where the robot was at the act, and a step alone does not say where: only of
    a policy that answers one step at a time is that the frame's own."""
    step = '''motors = {n: float(state["motors"][n] + 10 * v) for n, v in zip(NAMES, row)}
            out.append({"motors": motors, "hand": 100 * (1 - float(row[3]))})'''
    data, arm, *_ = robots(step)
    with pytest.raises(InvalidRequest) as refused:
        Recorded(data, arm)
    assert "bench-user's action() makes each step of an answer from where the robot was" in str(refused.value)
    alone = Episodes(data.folder, hz=HZ, horizon=1)
    learned, at = Recorded(alone, arm), [alone[i]["observation"]["motors"]["pan"] for i in range(len(alone))]
    assert learned.action[:, 0] == pytest.approx((alone.action[:, 0] - at) / 10, abs=1e-4)


def test_another_arm_now_than_when_it_was_recorded_says_what_its_steps_hold(robots, tmp_path):
    data, *_ = robots()
    now = ARM.replace("@STEP@", STEP.replace('"hand"', '"grip"'))
    with pytest.raises(InvalidRequest) as refused:
        Recorded(data, load(write_arm(tmp_path / "now", "bench-user", arm_py=now)))
    assert ("bench-user's action() makes a step of motors.pan, motors.lift, motors.wrist, grip, and the steps recorded "
            "here hold motors.pan, motors.lift, motors.wrist, hand: " + WRITE) in str(refused.value), str(refused.value)


def test_each_thread_that_reads_it_has_an_arm_of_its_own(robots):
    arm = ARM.replace("    def observation(self, raw):", '''    def __init__(self):
        import threading
        self.of = threading.get_ident()

    def observation(self, raw):
        import threading
        assert self.of == threading.get_ident()''')
    data, arm, *_ = robots(arm=arm)
    learned, out = Recorded(data, arm), []
    reader = threading.Thread(target=lambda: out.append(learned[3]["observation"]["state"]))
    reader.start()
    reader.join()
    assert out[0] == pytest.approx(learned[3]["observation"]["state"])


# --- sequence train ---------------------------------------------------------------------------------------------------
LEARNS = '''
import json
import seq
import torch


@seq.policy(name="learns-user", hz=@HZ@, action_chunk_valid_len=6)
class LearnsUser(seq.Policy):
    def __init__(self):
        self.model = torch.nn.Linear(4, 6 * 4)

    @seq.infer
    def infer(self, obs: dict[str, torch.Tensor]):
        return self.model(obs["state"]).reshape(-1, 6, 4)

    @seq.loss(steps=2, batch_size=8)
    def loss(self, obs: dict[str, torch.Tensor], actions):
        assert actions.abs().max() <= 1.0001
        return (self.model(obs["state"]).reshape(-1, 6, 4) - actions).square().mean()

    @seq.optimizer
    def optimizer(self, params):
        return torch.optim.AdamW(params, lr=1e-2)
'''


@pytest.fixture
def train(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from seq import cli

    (tmp_path / "learns").mkdir()
    (tmp_path / "learns" / "policy.py").write_text(LEARNS.replace("@HZ@", str(HZ)))
    monkeypatch.chdir(tmp_path)

    def run(*args):
        left = cli.main(["train", "learns", "--dataset", "./runs", *args])
        held = capsys.readouterr()
        return left, held.out, held.err

    return run


def test_sequence_train_reads_it_with_the_arm_it_was_recorded_with_and_nothing_else_written(robots, tmp_path, train):
    robots()
    left, out, err = train("--arm", "./arm")
    assert left == 0, err
    assert "turning ./runs into learns-user's units with the arm bench-user" in out and "changed since" not in out
    assert (tmp_path / "learns-user-trained").is_dir()


@pytest.mark.parametrize("since, says", [
    (0, "./runs was"), (1, "some episodes of ./runs were"),
], ids=["after it was recorded", "between its episodes"])
def test_sequence_train_says_that_the_arm_was_calibrated_since_and_trains(robots, tmp_path, train, since, says):
    _, was, *_ = robots()
    (tmp_path / "arm" / "calibration.json").write_text('{"pan": 3.0}')
    for _ in range(since):
        robots()
    words = (f"{says} recorded with bench-user as it was then, and its files have changed since: every frame is read "
             "with the arm as it is now, so if its calibration changed, train with the arm as it was")
    kept = tmp_path / "cache" / was.sha256                              # the copy this machine ran it with
    named = "" if since else f": --arm {kept}"                          # of two, neither reads every episode
    left, out, err = train("--arm", "./arm")
    assert left == 0 and (tmp_path / "learns-user-trained").is_dir(), err
    assert [line for line in out.splitlines() if "changed since" in line] == [words + named]
    if named:
        left, out, err = train("--arm", str(kept), "--out", "as-it-was")
        assert left == 0 and "changed since" not in out, err
        (kept / "calibration.json").write_text('{"pan": 3.0}')          # no longer what it ran
        left, out, err = train("--arm", "./arm", "--out", "since")
        assert left == 0 and [line for line in out.splitlines() if "changed since" in line] == [words], err
    capture = tmp_path / "runs" / "meta" / "capture.json"               # one recorded before this was kept
    capture.write_text(json.dumps({k: v for k, v in json.loads(capture.read_text()).items() if k != "arm_sha256"}))
    left, out, err = train("--arm", "./arm", "--out", "again")
    assert left == 0 and "changed since" not in out, err


@pytest.mark.parametrize("said", ["..", "/", "", None, 3, ["/"]], ids=repr)
def test_what_a_dataset_says_its_arm_was_is_never_a_path(said, monkeypatch):
    monkeypatch.setattr(robot, "_whole", lambda folder, sha: pytest.fail(f"{folder} was read"))
    assert robot.kept_of(said) is None


def test_sequence_train_refuses_another_arm_than_it_was_recorded_with(robots, tmp_path, train):
    robots()
    write_arm(tmp_path / "other", "other-user", arm_py=ARM.replace("@STEP@", STEP).replace("bench-user", "other-user"))
    (tmp_path / "runs" / "data").rename(tmp_path / "runs" / "moved")        # said before any of it is read
    left, _, err = train("--arm", "./other")
    assert left == 2 and "./runs was recorded with the arm bench-user, and --arm is other-user" in err, err
    assert not (tmp_path / "learns-user-trained").exists()


@pytest.mark.parametrize("beside", [(), ("--arm", "./arm")], ids=["no arm", "another arm"])
@pytest.mark.parametrize("named", _typed.NAMES)
def test_the_arm_to_train_with_is_a_name_to_the_shell_whoever_recorded_it(robots, tmp_path, train, beside, named):
    robots()
    capture = tmp_path / "runs" / "meta" / "capture.json"
    capture.write_text(json.dumps({**json.loads(capture.read_text()), "arm": named}))
    left, _, err = train(*beside)
    words = re.search(r"(?:add|train on it with) (--arm .*), or that arm's folder", err, re.S)
    assert left == 2 and words, err
    assert _typed.as_read(words[1], tmp_path) == ["--arm", named]


def test_a_dataset_of_another_recorder_still_needs_recorded(robots, tmp_path, train):
    robots()
    capture = tmp_path / "runs" / "meta" / "capture.json"
    capture.unlink()
    left, _, err = train("--arm", "./arm")
    assert left == 2 and "bench-user has no recorded(self, row), which reads a dataset of its robot's own units" in err


def test_a_policy_trained_on_it_is_tested_in_its_robots_own_units(robots, tmp_path, train):
    """By how far the motors would be, in degrees, and the hand, in hundredths, from what they were sent. A policy whose
    answer is no answer to this arm, which its robot would find out, is told so."""
    from seq import serve_local

    data, arm, *_ = robots()                                            # two episodes of two answers
    left, out, err = train("--arm", "./arm", "--hold-out", "1", "--out", "a-row-alone")
    assert left == 0 and "holding out 1 of 2 episodes, which it does not learn from: 1" in out, err
    assert "not tested: InvalidRequest: runs: episode 1, frame 0: bench-user's action(native, raw) raised IndexE" in out
    path, answer = tmp_path / "learns" / "policy.py", 'return self.model(obs["state"]).reshape(-1, 6, 4)\n'
    assert path.read_text().count(answer) == 1
    path.write_text(path.read_text().replace(answer, f'return {{"actions": {answer[7:-1]}}}\n'))
    left, _, err = train("--arm", "./arm", "--hold-out", "1")
    assert left == 0, err
    told = json.loads((tmp_path / "learns-user-trained" / "log.jsonl").read_text().splitlines()[-1])["held_out"]
    assert list(told["trained"]) == ["motors.pan", "motors.lift", "motors.wrist", "hand"] and told["answers"] == 2
    mine = Recorded(data, arm)
    served = serve_local.build("learns", weights=["learns-user-trained"], say=lambda _: None)
    off = [np.abs(np.asarray(served.call(mine[i]["observation"])["actions"]) - mine[i]["actions"])
           for i in (2 * STEPS, 3 * STEPS)]
    assert list(told["trained"].values()) == pytest.approx(np.concatenate(off).mean(0) * [*[180 / np.pi] * 3, 100])


def test_what_it_recorded_is_told_from_what_a_policy_was_handed(robots, tmp_path):
    robots()
    capture = json.loads((tmp_path / "runs" / "meta" / "capture.json").read_text())
    assert capture["arm"] == "bench-user" and ["motors", "pan"] in capture["action"]
