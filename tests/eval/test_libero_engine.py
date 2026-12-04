# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
sequence_ai.eval.engines.libero: the catalog's 40 LIBERO tasks, each with its step limit at 20 steps a second, named as
the catalog or LIBERO names it; an episode started as openpi starts one, on an environment of pure Python; the hold
action, the end effector still and the gripper's last command again. Where LIBERO is installed, on LIBERO itself:
holding keeps the arm where it is and the gripper as it was last told (where DUMMY_ACTION opens it and a gripper command
of 0 stops it half-way), an episode played twice is the same to the bit, as_benchmark's reset and step run it as the
platform calls a benchmark's, and another arm starts where Panda starts.
"""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from sequence_ai.eval import tasks
from sequence_ai.eval.engines import ENGINES, as_benchmark
from sequence_ai.eval.engines import libero as L
from sequence_ai.eval.engines.libero import DUMMY_ACTION, LiberoEngine, suite_task
from sequence_ai.eval.tasks import Episode

LIBERO = importlib.util.find_spec("libero") is not None
on_libero = pytest.mark.skipif(not LIBERO, reason="LIBERO is not installed (sequence_ai.eval.engines.libero.INSTALL)")


def test_the_engine_runs_the_catalog_s_libero_tasks_each_with_its_time_limit():
    every = tasks.catalog()
    held = sorted(t.id for source in ENGINES for t in every.tasks(source=source))
    assert sorted(LiberoEngine().get_tasks()) == held and len(held) == 40
    for task in held:
        env = LiberoEngine().describe(task)
        assert (env.sim_type, env.fps, env.robot_type) == ("mujoco", 20.0, "Panda")
        # an episode ends at its suite's step limit; the seconds are a cap alone, twice those steps', here and on the
        # platform
        assert LiberoEngine().time_limit_s(task) == every.task(task).max_seconds == 2 * env.max_episode_steps / env.fps


@pytest.mark.parametrize("task, said", [("bowl-in-bottom-drawer-close", ("libero_10", 3)),
                                        ("turn-on-stove", ("libero_goal", 7)), ("libero-10/3", ("libero_10", 3)),
                                        ("libero_10/3", ("libero_10", 3)), ("libero-spatial/0", ("libero_spatial", 0))])
def test_a_task_is_named_as_the_catalog_or_libero_names_it(task, said):
    assert suite_task(task) == said


@pytest.mark.parametrize("task", ["libero-90/0", "libero-10/10", "libero-10/x", "robocasa/0", "libero-10"])
def test_a_task_that_is_not_libero_s_is_refused(task):
    with pytest.raises(ValueError, match="is not a LIBERO task"):
        suite_task(task)


def test_an_arm_it_does_not_run_is_refused():
    with pytest.raises(ValueError, match="arm 'baxter': LIBERO runs here with franka-panda, ur5e, kinova3, "
                                         "kuka-iiwa7, sawyer, jaco"):
        LiberoEngine(arm="baxter")
    with pytest.raises(ValueError, match="arm None"):
        LiberoEngine(arm={"id": "ur5e"})         # an arm is its card's id, or the card the platform hands


class _Gripper:
    pass


_Gripper.__name__ = "PandaGripper"


class _Env:
    """LIBERO's environment as the engine calls it, recording each call: its observation a pair of images whose corners
    differ, and done once `done_at` actions of its own have been played."""

    def __init__(self, done_at: int = 10**9) -> None:
        self.calls, self.played, self.done_at = [], 0, done_at
        self.env = type("Inner", (), {"robots": [type("Robot", (), {"gripper": _Gripper()})()]})()

    def _obs(self) -> dict:
        image = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
        return {"agentview_image": image, "robot0_eye_in_hand_image": image,
                "robot0_gripper_qpos": np.array([0.0397, -0.0397]), "robot0_eef_pos": np.zeros(3)}

    def seed(self, s):
        self.calls.append(("seed", s))

    def reset(self):
        self.calls.append(("reset",))

    def set_init_state(self, state):
        self.calls.append(("set_init_state", state))
        return self._obs()

    def step(self, action):
        self.calls.append(("step", tuple(action)))
        self.played += 1
        return self._obs(), 0.0, self.played - L.SETTLE_STEPS >= self.done_at, {}

    def close(self):
        self.calls.append(("close",))


def _opened(engine: LiberoEngine, env: _Env, task: str = "libero_10/0") -> LiberoEngine:
    engine._task, engine._kept = task, (env, [f"start {k}" for k in range(50)], "put both moka pots on the stove", None)
    return engine


def test_an_episode_starts_as_openpi_starts_one_and_holds_with_the_gripper_s_last_command():
    env = _Env()
    engine = _opened(LiberoEngine(), env)
    engine.reset(Episode("libero-10/0", seed=53))
    assert env.calls == [("seed", 3), ("reset",), ("set_init_state", "start 3")] + [("step", DUMMY_ACTION)] * 10
    assert engine.get_hold_action() == [0.0] * 6 + [-1.0]                   # the settle steps': open
    engine.step([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.8])
    assert engine.get_hold_action() == [0.0] * 6 + [0.8]
    assert engine.get_hold_action() != list(DUMMY_ACTION)
    engine.step([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, -1.0])
    assert engine.get_hold_action() == [0.0] * 6 + [-1.0]


def test_the_policy_sees_both_cameras_turned_and_how_far_the_gripper_is_open():
    env = _Env()
    engine = _opened(LiberoEngine(), env)
    obs = engine.make_obs(engine.reset(Episode("libero-10/0", seed=0)), "libero-10/0")
    raw = env._obs()["agentview_image"]
    assert set(obs["images"]) == {"agentview", "robot0_eye_in_hand"}
    turned = obs["images"]["agentview"]
    assert (turned[0, 0] == raw[-1, -1]).all() and (turned[-1, 0] == raw[0, -1]).all()
    assert obs["state"]["robot0_gripper_open"] == pytest.approx(1.0) and "agentview_image" not in obs["state"]
    assert (obs["instruction"], obs["robot"]) == ("put both moka pots on the stove", "Panda")


def test_an_episode_ends_at_success_or_at_the_suite_s_step_limit():
    engine = _opened(LiberoEngine(), _Env(done_at=3), "libero_spatial/0")
    engine.reset(Episode("libero-spatial/0", seed=0))
    results = [engine.get_step_result(engine.step([0.0] * 7)) for _ in range(3)]
    assert [(r.done, r.success) for r in results] == [(False, False), (False, False), (True, True)]
    engine = _opened(LiberoEngine(), _Env(), "libero_spatial/0")
    engine.reset(Episode("libero-spatial/0", seed=0))
    results = [engine.get_step_result(engine.step([0.0] * 7)) for _ in range(220)]
    assert (results[-2].done, results[-1].done, results[-1].success) == (False, True, False)


@pytest.fixture(scope="module")
def panda():
    engine = LiberoEngine()
    yield engine
    engine.close()


def _play(engine: LiberoEngine, actions) -> tuple:
    """(the end effector's position, how far the gripper is open) after playing `actions`."""
    for action in actions:
        raw = engine.step(action)
    obs = engine.make_obs(raw, engine._task)
    return np.asarray(obs["state"]["robot0_eef_pos"], dtype=float), obs["state"]["robot0_gripper_open"]


@on_libero
def test_holding_keeps_the_arm_where_it_is_and_the_gripper_as_it_was_last_told(panda):
    close, stay = [0.0] * 6 + [1.0], [0.0] * 7
    panda.reset(Episode("libero-spatial/0", seed=0))
    at, opened = _play(panda, [close] * 12)                     # closed on nothing: 8 steps take the command to 1
    held_at, held = _play(panda, [panda.get_hold_action() for _ in range(20)])
    assert np.linalg.norm(held_at - at) < 0.002 and held <= opened + 0.01
    _, dummy = _play(panda, [DUMMY_ACTION] * 20)
    assert dummy > held + 0.5                                   # DUMMY_ACTION is no hold: it opens the gripper

    panda.reset(Episode("libero-spatial/0", seed=0))
    _, half = _play(panda, [close] * 3)                         # closing, a third of the way
    _, finished = _play(panda, [panda.get_hold_action() for _ in range(12)])
    panda.reset(Episode("libero-spatial/0", seed=0))
    _, half_again = _play(panda, [close] * 3)
    _, stopped = _play(panda, [stay] * 12)
    assert half == half_again and finished < 0.05               # the hold finishes the close it was told
    assert stopped > finished + 0.2                             # a command of 0 stops it where it was


@on_libero
def test_an_episode_played_twice_is_the_same_to_the_bit(panda):
    rng = np.random.default_rng(7)
    actions = np.clip(rng.normal(0.0, 0.5, (40, 7)), -1.0, 1.0)
    runs = []
    for _ in range(2):
        panda.reset(Episode("libero-spatial/1", seed=4))
        runs.append([np.array(panda.get_state()) for _ in (panda.step(a) for a in actions)])
    assert all(np.array_equal(a, b) for a, b in zip(*runs)) and len(runs[0]) == 40


@on_libero
def test_as_benchmark_runs_libero_as_the_platform_calls_a_benchmark():
    from seq import SeqFlags
    from seq._partial import hooks_along
    from seq.loading import _BENCH_ATTR

    class Libero(as_benchmark(LiberoEngine)):
        pass

    bindings, _ = hooks_along(Libero, _BENCH_ATTR, ValueError, "benchmark lifecycle")
    bench = Libero(arm="franka-panda")
    try:
        obs = getattr(bench, bindings[SeqFlags.RESET])("libero_10/0", 3)
        played = getattr(bench, bindings[SeqFlags.STEP])(list(DUMMY_ACTION))
    finally:
        bench.close()
    assert set(obs) == {"images", "state", "instruction", "robot"} and obs["images"]["agentview"].shape == (256, 256, 3)
    assert len(played) == 4 and played[1:] == (False, False, {})


@on_libero
def test_another_arm_starts_where_panda_starts(panda):
    panda.reset(Episode("libero-spatial/0", seed=0))
    at = np.asarray(panda.make_obs(panda._raw, panda._task)["state"]["robot0_eef_pos"], dtype=float)
    ur5e = LiberoEngine(arm="ur5e")
    try:
        obs = ur5e.make_obs(ur5e.reset(Episode("libero-spatial/0", seed=0)), "libero-spatial/0")
    finally:
        ur5e.close()
    assert obs["robot"] == "UR5e" and np.linalg.norm(np.asarray(obs["state"]["robot0_eef_pos"]) - at) < 0.02


@on_libero
def test_on_the_platforms_versions_the_engine_runs_and_says_nothing_of_them():
    versions, notes = LiberoEngine.check_versions()
    assert {k: versions[k] for k in ("mujoco", "robosuite", "numpy")} == {"mujoco": "3.2.3", "robosuite": "1.4.1",
                                                                         "numpy": "1.26.4"}
    # LIBERO's commit where its checkout is a git one; a copy without .git (an archive) reads None, not refused
    assert versions["LIBERO"] in (None, LiberoEngine.VERSIONS["LIBERO"][1]) and notes == []
