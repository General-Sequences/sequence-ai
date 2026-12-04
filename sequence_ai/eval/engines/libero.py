# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
LIBERO on MuJoCo, as its authors and openpi run it: LIBERO at LIBERO_COMMIT on mujoco 3.2.3 and robosuite 1.4.1, its
own environment and its own success rule, for the 40 tasks of its four suites (libero-spatial, libero-object,
libero-goal and libero-long in sequence_ai.eval.tasks), with Panda, LIBERO's own arm, or another of robosuite's single
arms (sequence_ai.eval.embodiments.robosuite_arms).

    pip install "sequence-ai[eval-libero]"          # Python 3.11 or 3.12
    pip install --no-deps robosuite==1.4.1
    git clone https://github.com/Lifelong-Robot-Learning/LIBERO && git -C LIBERO checkout 8f1084e3
    echo "$PWD/LIBERO" > "$(python -c 'import site; print(site.getsitepackages()[0])')/libero.pth"

    from sequence_ai.eval.engines.libero import LiberoEngine
    engine = LiberoEngine(arm="ur5e")               # or franka-panda (the default), kinova3, kuka-iiwa7, sawyer, jaco

In one sentence: open_task builds the task's environment, LIBERO's OffScreenRenderEnv, and keeps it for the task's
episodes as openpi does - with another arm than Panda, built with the arm's robot class for the task's scene, and
Panda's scene read for where each recorded start holds Panda's gripper → reset(episode) starts the episode as openpi's
LIBERO example does: env.seed(k % 50) and env.reset() (which place the scene's fixtures), init_states[k % 50] (another
arm put where Panda's gripper is, the objects moved in by joint name), then SETTLE_STEPS of DUMMY_ACTION so the objects
come to rest → step(action) plays one 7-D end-effector delta → make_obs is LIBERO's observation, both cameras turned 180
degrees → get_step_result: success is LIBERO's done, every predicate of the task's BDDL goal holding, and the episode is
over then or after the suite's SUITE_MAX_STEPS policy steps.

WHY these versions and this code: they are GS's LIBERO benchmarks', so an episode run here is the episode GS's platform
runs, which a parity run compares step by step. VERSIONS holds the engine to them: MuJoCo, robosuite and LIBERO exactly
(another of any moves contacts or scenes differently), numpy within 1.x; a package outside that refuses to start
(BackendVersionError).
WHY these licenses: LIBERO's code is MIT, robosuite's and BDDL's MIT, MuJoCo's Apache-2.0 - each free to use
commercially and pass on. LIBERO's repository also holds the object models its scenes are built of: a user downloads
them with LIBERO, and this package carries none of them.
WHY LIBERO is put on the path and not installed: it is not on PyPI, and its setup.py finds no package to install - its
top-level libero/ has no __init__.py. WHY robosuite with --no-deps: what it imports is in the extra, and the keyboard
library it also asks for (pynput) builds evdev from source on Linux.
WHY the cameras are turned: LIBERO renders them upside down, and its datasets and openpi's LIBERO client turn them
(openpi's examples/libero/main.py rotates both images 180 degrees to match its training data).
WHY the hold action repeats the gripper's last command: robosuite moves a gripper by the sign of its command at every
physics step (robosuite 1.4.1: each gripper's format_action adds its speed times the command's sign, and SingleArm's
control calls it at every physics step), so a command of 0 stops a gripper that is closing half-way, and
DUMMY_ACTION's -1 opens it.
"""
from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

from sequence_ai.eval.embodiments import robosuite_arms as arms
from sequence_ai.eval.engines.base import Engine, EnvDescriptor, StepResult, commit_of
from sequence_ai.eval.tasks import Episode, TaskError, catalog

if TYPE_CHECKING:  # the annotation alone: sequence_ai imports nothing of seq at its import
    from seq.arm import ArmCard

__all__ = ["ACTION", "CAMERAS", "DUMMY_ACTION", "FPS", "INSTALL", "LIBERO_COMMIT", "LiberoEngine", "SETTLE_STEPS",
           "SUITES", "SUITE_MAX_STEPS", "suite_task"]

# LIBERO's master as of March 2025, unchanged since: the one LIBERO this engine runs.
LIBERO_COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
# The four suites, by the catalog's key of each (sequence_ai.eval.tasks: what its tasks' ids start with) and LIBERO's
# own; ten tasks each, /0 to /9.
SUITES = {"libero-spatial": "libero_spatial", "libero-object": "libero_object", "libero-goal": "libero_goal",
          "libero-10": "libero_10"}
TASKS = 10
# openpi examples/libero/main.py's step limit per suite, counted after the settle steps: the policy steps an episode
# gets, whatever rate the policy declares.
SUITE_MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
SETTLE_STEPS = 10                                     # steps of DUMMY_ACTION after the start, so objects come to rest
DUMMY_ACTION = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0)   # arm still, gripper open
IMAGE_SIZE = 256                                      # the camera resolution LIBERO renders at
CAMERAS = ("agentview", "robot0_eye_in_hand")         # the two views a LIBERO policy sees
FPS = 20.0                                            # LIBERO's control_freq: one action a step, 20 a second
# A step's action: the end effector's move (x, y, z) and turn (roll, pitch, yaw), each scaled to [-1, 1], and the
# gripper's command, -1 opening it and 1 closing it.
ACTION = {"dtype": "float32", "shape": (7,), "names": ("x", "y", "z", "roll", "pitch", "yaw", "gripper")}
INSTALL = ('LIBERO is not installed. On Python 3.11 or 3.12: pip install "sequence-ai[eval-libero]" and pip install '
           "--no-deps robosuite==1.4.1, then LIBERO, which is not on PyPI: clone "
           f"https://github.com/Lifelong-Robot-Learning/LIBERO at {LIBERO_COMMIT[:8]} and put the checkout on Python's "
           "path - a libero.pth file in site-packages holding its folder")


@functools.lru_cache(maxsize=None)
def _id(name: str) -> str:
    """A task's id by its name in the catalog; the word as it is where no task has that name."""
    try:
        return catalog().task(name).id
    except TaskError:
        return name


def suite_task(task: str) -> Tuple[str, int]:
    """A task's LIBERO suite and its place in it: "bowl-in-bottom-drawer-close" (its name), its id in the catalog or
    "libero_10/3" (LIBERO's own) → ("libero_10", 3)."""
    source, _, index = (task if "/" in task else _id(task)).partition("/")
    suite = SUITES.get(source, source)
    if suite not in SUITE_MAX_STEPS or not index.isdigit() or int(index) >= TASKS:
        raise ValueError(f"{task!r} is not a LIBERO task: one of libero-spatial's, libero-object's, libero-goal's or "
                         "libero-long's, by its name (seq tasks ls)")
    return suite, int(index)


def _libero():
    """LIBERO's benchmark module, imported with its config in place: LIBERO asks on the terminal for its paths when it
    finds no config.yaml (under LIBERO_CONFIG_PATH, else ~/.libero), so a missing one is written first with the paths
    LIBERO itself writes when told no."""
    import importlib.util

    try:
        spec = importlib.util.find_spec("libero.libero")
    except ModuleNotFoundError:
        spec = None
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError(INSTALL, name="libero")
    folder = os.environ.get("LIBERO_CONFIG_PATH", os.path.expanduser("~/.libero"))
    config = os.path.join(folder, "config.yaml")
    if not os.path.exists(config):
        import yaml

        root = list(spec.submodule_search_locations)[0]
        os.makedirs(folder, exist_ok=True)
        with open(config, "w") as f:
            yaml.safe_dump({key: os.path.normpath(os.path.join(root, sub)) for key, sub in (
                ("benchmark_root", "."), ("bddl_files", "bddl_files"), ("init_states", "init_files"),
                ("datasets", "../datasets"), ("assets", "assets"))}, f)
    from libero.libero import benchmark

    return benchmark


class LiberoEngine(Engine):
    """LIBERO's four suites on MuJoCo, one episode at a time, on `arm`: one of `robosuite_arms.CARDS`' arms, by its id
    here, or the arm whole (seq.ArmCard) where GS's platform hands a benchmark one."""

    # the versions GS's LIBERO benchmarks run, each checked step by step against them (tools/eval_parity.py)
    VERSIONS = {"mujoco": ("==3.2.3", "3.2.3"), "robosuite": ("==1.4.1", "1.4.1"), "numpy": (">=1.26,<2", "1.26.4"),
                "LIBERO": (LIBERO_COMMIT[:8], LIBERO_COMMIT)}
    LICENSES = {"LIBERO": "MIT", "robosuite": "MIT", "BDDL": "MIT", "MuJoCo": "Apache-2.0"}

    @classmethod
    def installed(cls) -> Dict[str, Optional[str]]:
        """The packages' versions as pip has them, and LIBERO's commit: its checkout's, read where git can (a copy
        without .git reads None)."""
        import importlib.util

        out = super().installed()
        try:
            spec = importlib.util.find_spec("libero")
        except (ImportError, ValueError):
            spec = None
        # libero/ has no __init__.py: a namespace package, its one folder the checkout's libero/
        folders = list(spec.submodule_search_locations or []) if spec is not None else []
        out["LIBERO"] = commit_of(os.path.dirname(folders[0])) if folders else None
        return out

    def __init__(self, arm: ArmCard = arms.CARDS[arms.NATIVE]) -> None:
        arm_id = arm if isinstance(arm, str) else getattr(arm, "id", None)
        if arm_id not in arms.ROBOTS:
            raise ValueError(f"arm {arm_id!r}: LIBERO runs here with {', '.join(arms.ROBOTS)}")
        self.robot = arms.ROBOTS[arm_id]     # the arm as robosuite names it
        self._task: Optional[str] = None     # the open task, as LIBERO names it (libero_10/3)
        self._kept: Optional[tuple] = None   # its (environment, init states, instruction, what another arm needs)
        self._raw: Optional[dict] = None     # LIBERO's latest observation
        self._steps = 0                      # policy steps played this episode: openpi's t after the settle steps
        self._done = False                   # LIBERO's done: every predicate of the task's BDDL goal holds
        self._last: Tuple[float, ...] = DUMMY_ACTION   # the last action played, the settle steps' among them

    def get_tasks(self) -> List[str]:
        return [f"{source}/{i}" for source in SUITES for i in range(TASKS)]

    def describe(self, task: str) -> EnvDescriptor:
        suite, _ = suite_task(task)
        return EnvDescriptor(sim_type="mujoco", control_mode="cartesian_velocity", fps=FPS,
                             max_episode_steps=SUITE_MAX_STEPS[suite], robot_type=self.robot,
                             action_feature=dict(ACTION), arm=arms.CARDS[self.robot])

    def open_task(self, task: str) -> None:
        """The task's environment, built the first time and kept while its episodes continue. Only one is kept: each
        holds its own simulation and renderer."""
        suite, index = suite_task(task)
        if f"{suite}/{index}" == self._task:
            return
        self.close()
        benchmark = _libero()
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        task_suite = benchmark.get_benchmark_dict()[suite]()
        spec = task_suite.get_task(index)
        bddl = os.path.join(get_libero_path("bddl_files"), spec.problem_folder, spec.bddl_file)
        init_states = task_suite.get_task_init_states(index)
        if self.robot == arms.NATIVE:
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=IMAGE_SIZE, camera_widths=IMAGE_SIZE)
            other = None
        else:
            from libero.libero.envs.bddl_utils import get_problem_info
            from libero.libero.envs.env_wrapper import ControlEnv

            arms.register()          # Mounted<arm>_<scene> and OnTheGround<arm>_<scene>, which LIBERO's scenes ask for
            scene = arms.scene_of(get_problem_info(bddl)["problem_name"])
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=IMAGE_SIZE, camera_widths=IMAGE_SIZE,
                                     robots=[arms.robot_name(self.robot, scene)])
            # Panda's scene, built without cameras and closed again: the joints the recorded starts are flattened in,
            # beside this scene's, and where each start holds Panda's gripper
            panda = ControlEnv(bddl_file_name=bddl, has_offscreen_renderer=False, use_camera_obs=False)
            other = (arms.joints(panda.sim.model), arms.joints(env.sim.model), arms.grip_poses(panda, init_states))
            panda.close()
        self._task, self._kept = f"{suite}/{index}", (env, init_states, str(spec.language), other)

    def _env(self):
        if self._kept is None:
            raise RuntimeError("no LIBERO task is open: start an episode (reset) first")
        return self._kept[0]

    def reset(self, episode: Episode) -> dict:
        """Start an episode as openpi's LIBERO example does and let the objects settle. Seed k plays start k % 50: the
        fixture placement from env.seed(k % 50) and env.reset() (a hard reset: robosuite builds the scene again and
        places its fixtures), the object start from init_states[k % 50]; a seed past the 50 plays its start again.
        With another arm than Panda, the arm goes where Panda's grip site is in the recorded start
        (robosuite_arms.place) and the start's objects and articulated parts go in by joint name
        (robosuite_arms.moved)."""
        if episode.seed is None:
            raise ValueError(f"{episode.task}: a LIBERO episode starts from a seed, its recorded start seed % 50")
        self.open_task(episode.task)
        env, init_states, _instruction, other = self._kept
        start = int(episode.seed) % len(init_states)
        env.seed(start)
        env.reset()
        if other is None:
            raw = env.set_init_state(init_states[start])
        else:
            panda_joints, arm_joints, poses = other
            arms.place(env, *poses[start])
            raw = env.regenerate_obs_from_state(
                arms.moved(init_states[start], panda_joints, env.sim.get_state().flatten(), arm_joints))
        for _ in range(SETTLE_STEPS):            # let the objects come to rest before the policy acts
            raw, _reward, _done, _info = env.step(list(DUMMY_ACTION))
        self._raw, self._steps, self._done, self._last = raw, 0, False, DUMMY_ACTION
        return raw

    def step(self, action: Sequence[float]) -> dict:
        """One 7-D end-effector delta, as it is."""
        raw, _reward, done, _info = self._env().step(list(action))
        self._raw, self._steps, self._done = raw, self._steps + 1, bool(done)
        self._last = tuple(float(a) for a in action)
        return raw

    def make_obs(self, raw: Mapping[str, Any], task: str) -> dict:
        """LIBERO's observation: both cameras turned 180 degrees, everything else as the state, with how far the arm's
        gripper is open (robot0_gripper_open, 0 closed to 1 open: another gripper's joints are not Panda's two
        fingers)."""
        import numpy as np

        env, _init_states, instruction, _other = self._kept
        state = {k: v for k, v in raw.items() if not k.endswith("_image")}
        state["robot0_gripper_open"] = arms.opening(type(env.env.robots[0].gripper).__name__,
                                                    raw["robot0_gripper_qpos"])
        return {"images": {cam: np.ascontiguousarray(np.asarray(raw[f"{cam}_image"])[::-1, ::-1]) for cam in CAMERAS},
                "state": state, "instruction": instruction, "robot": self.robot}

    def get_step_result(self, raw: Any) -> StepResult:
        """Success is LIBERO's own; the episode is over then, or once the policy has played the suite's step limit."""
        suite, _ = suite_task(self._task)
        return StepResult(done=self._done or self._steps >= SUITE_MAX_STEPS[suite], success=self._done)

    def get_action_spec(self) -> Mapping[str, Any]:
        return dict(ACTION)

    def get_observation_spec(self) -> Mapping[str, Any]:
        """Each image's and each state value's dtype and shape, read off the episode's latest observation."""
        import numpy as np

        if self._raw is None:
            raise RuntimeError("the observation's spec is read off an episode: start one (reset) first")
        obs = self.make_obs(self._raw, self._task)
        feature = lambda v: {"dtype": str(np.asarray(v).dtype), "shape": tuple(np.shape(v))}      # noqa: E731
        return {"images": {k: feature(v) for k, v in obs["images"].items()},
                "state": {k: feature(v) for k, v in obs["state"].items()}}

    def get_hold_action(self) -> List[float]:
        """No end-effector move, and the gripper's last command again - before the policy's first action, the settle
        steps' (open)."""
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(self._last[6])]

    def get_state(self):
        """robosuite's flattened simulation state: the time, qpos and qvel."""
        return self._env().sim.get_state().flatten()

    def time_limit_s(self, task: str) -> float:
        """Twice the suite's step limit at 20 steps a second, a cap alone: an episode ends at its step limit, counted
        in the engine's steps, whatever rate the policy declares and however long it stands still - as GS's LIBERO
        benchmarks declare it."""
        suite, _ = suite_task(task)
        return 2 * SUITE_MAX_STEPS[suite] / FPS

    def replay_state(self):
        """The episode's MuJoCo model and data, for a 3D replay: robosuite's simulation inside LIBERO's environment."""
        sim = self._env().sim
        return sim.model._model, sim.data._data

    def close(self) -> None:
        if self._kept is not None:
            self._kept[0].close()
        self._task = self._kept = self._raw = None
