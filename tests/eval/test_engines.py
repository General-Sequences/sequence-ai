# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
sequence_ai.eval.engines.base, on an engine of pure Python: as_benchmark is the platform's two marked methods over an
engine's own - bound and called as the platform binds and calls a benchmark's, the task opened once for its episodes,
the engine's arguments kept and the engine itself left as it was - and check_specs says each way a policy's rate, arm
or action width does not fit the environment.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

pytest.importorskip("sequence_base")         # seq needs it: the Python 3.9 leg installs the robot's side alone

from seq import SeqFlags  # noqa: E402
from seq._partial import _PartialFunction, hooks_along  # noqa: E402
from seq.loading import _BENCH_ATTR  # noqa: E402
from sequence_ai.eval.engines import Engine, EnvDescriptor, StepResult, as_benchmark, check_specs  # noqa: E402


class Reach(Engine):
    """A point on a line: an episode starts it at its seed, an action (dx, grip) moves it by dx, and its task is done
    once it reaches the goal - within 4 steps."""

    def __init__(self, robot: str = "Point", goal: float = 3.0) -> None:
        self.robot, self.goal = robot, goal
        self.opened: list = []
        self.x, self.grip, self.steps = 0.0, -1.0, 0

    def get_tasks(self):
        return ["reach/near", "reach/far"]

    def describe(self, task):
        return EnvDescriptor(sim_type="toy", control_mode="cartesian_velocity", fps=20.0, max_episode_steps=4,
                             robot_type=self.robot, arm="point",
                             action_feature={"dtype": "float32", "shape": (2,), "names": ("dx", "grip")})

    def open_task(self, task):
        self.opened.append(task)

    def reset(self, episode):
        self.x, self.grip, self.steps = float(episode.seed), -1.0, 0
        return {"x": self.x}

    def step(self, action):
        self.x, self.grip, self.steps = self.x + float(action[0]), float(action[1]), self.steps + 1
        return {"x": self.x}

    def make_obs(self, raw, task):
        return {"images": {}, "state": {"x": raw["x"]}, "instruction": f"reach {self.goal:g}", "robot": self.robot}

    def get_step_result(self, raw):
        success = raw["x"] >= self.goal
        return StepResult(done=success or self.steps >= 4, success=success, metrics={"x": raw["x"]})

    def get_action_spec(self):
        return self.describe("reach/near").action_feature

    def get_observation_spec(self):
        return {"x": {"dtype": "float32", "shape": (1,)}}

    def get_hold_action(self):
        return [0.0, self.grip]


def _bound(cls: type) -> dict:
    """{flag: method name} of a benchmark class's marks, read as sequence-cloud's benchmark registry reads them
    (seq._partial.hooks_along under seq.loading's mark), the marked methods made plain ones on `cls`."""
    bindings, _ = hooks_along(cls, _BENCH_ATTR, ValueError, "benchmark lifecycle")
    return bindings


class Bench(as_benchmark(Reach)):
    pass


def test_as_benchmark_is_the_platform_s_reset_and_step_over_the_engine_s_own():
    bindings = _bound(Bench)
    assert bindings == {SeqFlags.RESET: "bench_reset", SeqFlags.STEP: "bench_step"}
    bench = Bench(goal=2.0)
    reset, step = getattr(bench, bindings[SeqFlags.RESET]), getattr(bench, bindings[SeqFlags.STEP])
    assert reset("reach/far", 1) == {"images": {}, "state": {"x": 1.0}, "instruction": "reach 2", "robot": "Point"}
    assert step([0.5, 1.0]) == ({"images": {}, "state": {"x": 1.5}, "instruction": "reach 2", "robot": "Point"},
                                False, False, {"x": 1.5})
    obs, done, success, metrics = step([0.5, 1.0])
    assert (obs["state"], done, success, metrics) == ({"x": 2.0}, True, True, {"x": 2.0})
    assert bench.get_hold_action() == [0.0, 1.0]


def test_a_task_is_opened_once_for_its_episodes_and_again_after_another():
    bench = Bench()
    # its reset as the platform binds it: a run of this test alone, or in a process the test above never ran in, binds
    # it itself (the lifecycle stub raises when called before the class is bound)
    reset = getattr(bench, _bound(Bench)[SeqFlags.RESET])
    for task, seed in (("reach/near", 0), ("reach/near", 1), ("reach/far", 0), ("reach/near", 2)):
        reset(task, seed)
    assert bench.opened == ["reach/near", "reach/far", "reach/near"]


def test_as_benchmark_keeps_the_engine_s_arguments_and_leaves_the_engine_and_itself_as_they_were():
    made = as_benchmark(Reach)
    assert made.__name__ == "ReachBenchmark" and issubclass(made, Reach)
    assert inspect.signature(made) == inspect.signature(Reach)

    class One(made):
        pass

    class Two(made):
        pass

    assert _bound(One) == _bound(Two)
    assert isinstance(inspect.getattr_static(made, "bench_reset"), _PartialFunction)    # still marked for the next
    assert not hasattr(Reach, "bench_reset")


@pytest.mark.parametrize("policy, action_dim, said", [
    (SimpleNamespace(hz=20.0, arm="point"), 2, []),
    (None, None, []),
    (SimpleNamespace(hz=15, arm=None), None,
     ["the policy declares 15 Hz and the environment steps at 20 Hz: each of its actions plays for one step, so it "
      "moves 1.33x as fast as it means"]),
    # the arm by its card's id, as @seq.policy(arm=...) declares it
    (SimpleNamespace(hz=None, arm="ur5e"), None,
     ["the policy declares the arm ur5e and the environment runs point"]),
    (None, 7, ["the policy's actions are 7 wide and the environment's are 2"]),
])
def test_check_specs_says_each_way_a_policy_does_not_fit_the_environment(policy, action_dim, said):
    assert check_specs(Reach().describe("reach/near"), policy, action_dim=action_dim) == said
