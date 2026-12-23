"""
connect(arm=) with one of the platform's arms - or one made from one - and no limits=: the arm changes no step and
checks none, so nothing holds a step to the arm's limits before the motors, and the robot is told so. Once a process
for each arm, at its own line, with the connect() that adds the check: the policy and the arm as the robot wrote them,
the limits the arm's own where it says them (step_limits()), and that line run as it is printed. Nothing is said where
limits= is given, where the arm lists guards of its own, or of an arm its owner wrote; nothing is refused, no step is
changed.

    python -m pytest -q tests/arms/test_unlimited.py
"""
from __future__ import annotations

import sys
import threading
import time
import uuid
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

if sys.version_info < (3, 10):          # before seq is imported, which needs 3.10 too
    pytest.skip("an arm runs on Python 3.10 or later", allow_module_level=True)

import sequence_ai
from sequence_ai.arms import robot
from sequence_ai.errors import StepRefused
from tests.arms.robots import write_arm
from tests.arms.test_kept import _Platform

URL = "http://127.0.0.1:9"                                  # a server that is not there: wait=False asks it no more
DOCS = "https://generalsequences.com/docs/arms/"
# one of the platform's arms: each step comes back as its policy answered it
ARM_PY = '''import seq


@seq.arm(name="{name}")
class Arm_user:
    def observation(self, raw):
        return raw

    def action(self, native, state):
        return native
'''
# and one that says its joints' limits, as connect(limits=) takes them
LIMITS_PY = ARM_PY + '''
    def step_limits(self):
        return {"unit": "rad", "low": {"joints": [-1.9198621771937625, -1.69], "gripper": 0.0},
                "high": {"joints": [1.9198621771937625, 1.69], "gripper": 1.0}}
'''
# as printed: 5 decimals at most, a low rounded down and a high up, so all of the arm's own range is within them
PRINTED = ('{"unit": "rad", "low": {"joints": [-1.91987, -1.69], "gripper": 0.0}, '
           '"high": {"joints": [1.91987, 1.69], "gripper": 1.0}}')
SHAPE = '{"unit": ..., "low": ..., "high": ...}'
LIMITS = {"unit": "rad", "low": {"joints": [-1.0, -1.0], "gripper": 0.0},
          "high": {"joints": [1.0, 1.0], "gripper": 1.0}}


@pytest.fixture
def platform(tmp_path, monkeypatch):
    """The platform's arms, asked with no key, on a machine that keeps none, its working folder tmp_path."""
    monkeypatch.setattr(robot, "cache_dir", lambda: tmp_path / "cache")
    monkeypatch.delenv("SEQUENCES_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    p = _Platform()
    monkeypatch.setenv("SEQUENCES_BASE_URL", p.url)
    yield p
    p.close()


@pytest.fixture
def name():
    """An arm no other test connects with: what is said is said once a process for each."""
    return f"arm-{uuid.uuid4().hex[:12]}"


def _told(connect) -> list:
    """What `connect` was told of its arm's limits, each with the file it was said at; its connection closed."""
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        policies = connect()
        for policy in policies if isinstance(policies, tuple) else (policies,):
            policy.close()
    return [w for w in said if "before your motors" in str(w.message)]


def _line(told) -> str:
    """The connect() a robot was told to write."""
    (one,) = told
    first, line, last = str(one.message).split("\n")
    assert line.startswith("    sequence_ai.connect("), line
    return line.strip()


def test_one_of_the_platforms_arms_with_no_limits_is_told_once_at_the_robots_line(tmp_path, platform, name):
    platform.push(name, write_arm(tmp_path / "src", name, arm_py=ARM_PY), owner=None)
    told = _told(lambda: sequence_ai.connect(URL, arm=name, wait=False))
    assert [str(w.message) for w in told] == [
        f'arm="{name}": nothing checks a step against the arm\'s limits before your motors. Add move= and limits= to '
        "connect(), low and high shaped as a step:\n"
        f'    sequence_ai.connect("{URL}", arm="{name}", move=arm_user.move_to, limits={SHAPE})\n'
        f"and hand each step to policy.move(step): {DOCS}"]
    assert told[0].filename == __file__
    assert _told(lambda: sequence_ai.connect(URL, arm=name, wait=False)) == []            # from another line, too


@pytest.mark.parametrize("written", ["name", "pushed", "folder", "path"])
def test_an_arm_that_says_its_limits_is_told_with_them_and_the_line_runs_as_printed(tmp_path, platform, name, written,
                                                                                    monkeypatch):
    """The platform's by its name; one made from it, pushed as the account's own or run from its folder - written as a
    string or a Path."""
    src = write_arm(tmp_path / "my_arm_user", name, arm_py=LIMITS_PY)
    if written == "pushed":
        monkeypatch.setenv("SEQUENCES_API_KEY", "sk-a")
    if written in ("name", "pushed"):
        platform.push(name, src, owner=None if written == "name" else "a")
    arm = {"folder": "./my_arm_user", "path": Path("my_arm_user")}.get(written, name)
    line = _line(_told(lambda: sequence_ai.connect(URL, arm=arm, wait=False)))
    said = name if written in ("name", "pushed") else "./my_arm_user"
    assert line == f'sequence_ai.connect("{URL}", arm="{said}", move=arm_user.move_to, limits={PRINTED})'
    # the line, run: a step at the very end of the arm's own range is written as it is, one past it is not
    wrote = []
    with eval(line[:-1] + ", wait=False)", {"sequence_ai": sequence_ai,
                                            "arm_user": SimpleNamespace(move_to=wrote.append)}) as policy_user:
        step = {"joints": [1.9198621771937625, -1.69], "gripper": 1.0}
        policy_user.move(step)
        assert wrote == [step] and wrote[0] is step
        with pytest.raises(StepRefused, match=r"joints\[0\] is 1.93, "):
            policy_user.move({"joints": [1.93, 0.0], "gripper": 1.0})
    assert len(wrote) == 1


def test_a_joint_that_turns_without_end_and_one_that_slides_are_printed_as_code_that_runs(tmp_path, platform, name):
    arm_py = ARM_PY + '''
    def step_limits(self):
        return {"unit": {"joints": ["m", "rad"]}, "low": {"joints": [-0.0000001, -float("inf")]},
                "high": {"joints": [0.4, float("inf")]}}
'''
    platform.push(name, write_arm(tmp_path / "src", name, arm_py=arm_py), owner=None)
    line = _line(_told(lambda: sequence_ai.connect(URL, arm=name, wait=False)))
    assert line.endswith('limits={"unit": {"joints": ["m", "rad"]}, "low": {"joints": [-1e-05, float("-inf")]}, '
                         '"high": {"joints": [0.4, float("inf")]}})')
    wrote = []
    with eval(line[:-1] + ", wait=False)", {"sequence_ai": sequence_ai,
                                            "arm_user": SimpleNamespace(move_to=wrote.append)}) as policy_user:
        policy_user.move({"joints": [0.4, 700.0]})
        with pytest.raises(StepRefused, match=r"joints\[0\] is 0.41, 0.01 over its high 0.4 m"):
            policy_user.move({"joints": [0.41, 700.0]})
    assert wrote == [{"joints": [0.4, 700.0]}]


@pytest.mark.parametrize("says", ["        return None\n", "        raise RuntimeError('no URDF')\n",
                                  "        return {'low': [0.0]}\n"], ids=["none", "raises", "not limits="])
def test_an_arm_that_cannot_say_them_connects_and_is_told_their_shape(tmp_path, platform, name, says):
    """None: a step of its is no pose of its joints. What is none connect(limits=) takes is never printed as it."""
    arm_py = ARM_PY + "\n    def step_limits(self):\n" + says
    platform.push(name, write_arm(tmp_path / "src", name, arm_py=arm_py), owner=None)
    line = _line(_told(lambda: sequence_ai.connect(URL, arm=name, wait=False)))
    assert line.endswith(f"limits={SHAPE})")


def test_nothing_is_said_where_limits_are_given_the_arm_lists_guards_or_its_owner_wrote_it(tmp_path, platform, name,
                                                                                            monkeypatch):
    def told(arm, **more):
        return _told(lambda: sequence_ai.connect(URL, arm=arm, wait=False, **more))

    platform.push(name, write_arm(tmp_path / "limits", name, arm_py=LIMITS_PY), owner=None)
    assert told(name, move=print, limits=LIMITS) == []
    # its steps held to its guards by the arm itself
    guarded = ARM_PY.replace("class Arm_user:\n", "class Arm_user:\n    guards = ['a rule']\n\n")
    platform.push(f"{name}-g", write_arm(tmp_path / "guards", f"{name}-g", arm_py=guarded), owner=None)
    assert told(f"{name}-g") == []
    # an arm of its owner's own, by its folder and by the name it was pushed under
    monkeypatch.setenv("SEQUENCES_API_KEY", "sk-a")
    platform.push(f"{name}-own", write_arm(tmp_path / "own", f"{name}-own", arm_py=ARM_PY))
    assert told("./own") == [] and told(f"{name}-own") == []
    assert sequence_ai.connect(URL, wait=False).close() is None                            # and no arm at all
    # given none, the first is told: the check is what was missing above, not what would be said
    assert len(told(name)) == 1


def test_move_alone_checks_no_limit_so_it_is_told_too_and_each_step_is_written_as_it_is(tmp_path, platform, name):
    platform.push(name, write_arm(tmp_path / "src", name, arm_py=LIMITS_PY), owner=None)
    wrote, step = [], {"joints": [9.5, -9.5], "gripper": 3.0}                              # past every limit it says
    with pytest.warns(UserWarning, match=r"before your motors\. Add limits= to connect\(\):"):
        policy_user = sequence_ai.connect(URL, arm=name, move=wrote.append, wait=False)
    with policy_user:
        policy_user.move(policy_user.arm.action(step, None))
    assert wrote == [step] and wrote[0] is step


def test_two_robots_connected_at_once_are_told_once_between_them(monkeypatch, name):
    """A program of two arms may connect each on a thread of its own."""
    from sequence_ai.arms import unlimited

    both, told = threading.Barrier(2, timeout=10), []

    class Arm_user:
        @property
        def step_limits(self):
            both.wait()                                    # neither goes on until both are here
            return None

    monkeypatch.setattr(unlimited, "warn", told.append)
    arm = robot.RobotArm(name, "0" * 64, Path("."), Arm_user(), official=True)
    robots = [threading.Thread(target=unlimited.say, args=(arm, name, ("pick_user",), False)) for _ in range(2)]
    for each in robots:
        each.start()
    for each in robots:
        each.join(20)
    assert len(told) == 1, told


def test_two_robots_whose_arm_lists_guards_are_told_once_between_them(monkeypatch, name):
    """connect(move=) on two threads at once, the arm listing guards of its own."""
    from sequence_ai.arms import unlimited

    class Said_user(set):
        def __contains__(self, key):
            held = super().__contains__(key)
            time.sleep(0.2)                                # the other thread asks meanwhile, where nothing keeps it out
            return held

    told: list = []
    monkeypatch.setattr(unlimited, "warn", told.append)
    monkeypatch.setattr(unlimited, "_SAID", Said_user())
    arm = robot.RobotArm(name, "0" * 64, Path("."), SimpleNamespace(guards=["a rule"]), official=True)
    robots = [threading.Thread(target=unlimited.guards_too, args=(arm,)) for _ in range(2)]
    for each in robots:
        each.start()
    for each in robots:
        each.join(20)
    assert len(told) == 1 and "take guards out of its arm.py" in told[0], told


def test_policies_of_the_platforms_are_told_by_their_names_once_for_the_call(tmp_path, platform, name, monkeypatch):
    """connect(<names>, arm=): sequence-cloud makes each policy, all with the one arm, and the call is told once."""
    from sequence_ai._core.direct import DirectConnection
    from sequence_ai._core.own_server import OwnGateway
    from sequence_ai.act import Policy

    class Api:
        @staticmethod
        def by_name(model, *more, arm=None, **options):
            loaded = robot.load(arm)
            made = tuple(Policy(DirectConnection(OwnGateway(URL), model=m), model=m, arm=loaded)
                         for m in (model, *more))
            return made if more else made[0]

    monkeypatch.setattr(sequence_ai, "first", lambda module: Api if module == "sequence_ai.api" else None)
    platform.push(name, write_arm(tmp_path / "src", name, arm_py=LIMITS_PY), owner=None)
    line = _line(_told(lambda: sequence_ai.connect("pick_user", "place_user", arm=name, wait=False)))
    assert line == (f'sequence_ai.connect("pick_user", "place_user", arm="{name}", move=arm_user.move_to, '
                    f"limits={PRINTED})")
