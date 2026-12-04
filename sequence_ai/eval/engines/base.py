# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The interface every engine an eval runs on is written against, the description of its environment a policy is held
to before an episode starts, and the benchmark contract any engine runs under on GS's platform.

    from sequence_ai.eval.engines.libero import LiberoEngine
    from sequence_ai.eval.tasks import Episode

    engine = LiberoEngine()
    engine.open_task("turn-on-stove")                     # built once a task, kept for its episodes
    raw = engine.reset(Episode("turn-on-stove", seed=3))
    while True:
        obs = engine.make_obs(raw, "turn-on-stove")       # what the policy sees
        raw = engine.step(policy(obs))
        result = engine.get_step_result(raw)
        if result.done:
            break

In one sentence: an Engine opens a task's environment (open_task), starts an episode of it from its seed or initial
state (reset) and plays one action a step (step), and says of each raw answer what the policy sees (make_obs) and
whether the episode is over and won (get_step_result) → describe(task) is the task's EnvDescriptor, which check_specs
holds a policy's declaration to before the first step → as_benchmark(engine) is the class a platform benchmark file
decorates with @seq.benchmark, its @seq.reset and @seq.step made of these methods, so the platform runs an open engine
as it runs any benchmark.

WHY a task's environment apart from its episodes: an engine slow to start (Isaac) launches once a task and resets each
episode; LIBERO builds one environment a task, as openpi's LIBERO example does.
WHY get_hold_action: an eval with a fixed latency (eval.latency_ms) plays a step while the policy's answer is still on
its way, and the robot holds still then - what holding still is, only the engine knows (LIBERO: no end-effector move,
the gripper as it was last told).
WHY VERSIONS: an episode is the platform's only on the versions it was checked on - another MuJoCo moves contacts
differently, and a task's version names its engine's - so an engine says which versions it runs and which it was
checked on, and refuses to start on a package outside its range (BackendVersionError) rather than run episodes that are
not the platform's.
WHY LICENSES: this package is open for anyone to use commercially and pass on, so an engine in it runs only on code
and assets under licenses that allow both (OPEN_LICENSES); one that needs a non-commercial or non-redistributable
asset or image runs on GS's platform alone.
"""
from __future__ import annotations

import abc
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from sequence_ai.eval.tasks import Episode

__all__ = ["OPEN_LICENSES", "BackendVersionError", "Engine", "EnvDescriptor", "StepResult", "as_benchmark",
           "check_specs", "commit_of"]

# The licenses an engine of this package may run on (Engine.LICENSES, SPDX ids): each lets anyone use the code or
# asset commercially and pass it on. A non-commercial license (CC BY-NC), a vendor's EULA or none at all is not here.
OPEN_LICENSES = frozenset({"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause"})


class BackendVersionError(RuntimeError):
    """A package an engine runs on, installed at a version outside the range the engine runs (Engine.VERSIONS): its
    episodes would not be the ones GS's platform runs, so the engine refuses them."""


def commit_of(path: Union[str, Path, None]) -> Optional[str]:
    """The commit a git checkout at `path` (or a folder in it) has out, None where it is no checkout or git cannot say:
    the version of an engine's source that is not a package (LIBERO)."""
    if path is None:
        return None
    try:
        # git's own answer, so a branch, a tag or a detached head all read alike
        got = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if got.returncode != 0:                     # not a checkout, or git refuses the folder
        return None
    return got.stdout.strip() or None


@dataclass(frozen=True)
class EnvDescriptor:
    """One task's environment, said before an episode of it starts: the physics engine it runs on (a catalog task's
    `engine`), what an action commands (control_mode: "cartesian_velocity" for an end-effector delta a step,
    "joint_position", ...), its control steps a simulated second (one action a step), the steps an episode gets, the
    arm it runs - by the engine's own name, and by the arm's id where it has one (`arm`) - and its action as
    LeRobot's datasets describe a feature: {"dtype", "shape", "names"}."""

    sim_type: str
    control_mode: str
    fps: float
    max_episode_steps: int
    robot_type: str
    action_feature: Mapping[str, Any]
    arm: Optional[str] = None


@dataclass(frozen=True)
class StepResult:
    """Of one step: whether the episode is over, whether its task is done (None where the engine cannot say), and the
    episode's metrics so far."""

    done: bool
    success: Optional[bool]
    metrics: Mapping[str, float] = field(default_factory=dict)


class Engine(abc.ABC):
    """One simulator's tasks, run one episode at a time: a subclass an engine (sequence_ai.eval.engines.libero)."""

    #: The packages its episodes turn on, each {name: (the versions it runs, the version it was checked on)}: a pip
    #: specifier ("==3.2.3", ">=1.26,<2") and an exact version - or, for a source checked out rather than installed,
    #: the start of its commit, both times.
    VERSIONS: Mapping[str, Tuple[str, str]] = {}
    #: What it runs on, by name, and the license of its code and assets (an SPDX id): each one of OPEN_LICENSES.
    LICENSES: Mapping[str, str] = {}

    @classmethod
    def installed(cls) -> Dict[str, Optional[str]]:
        """The version of each VERSIONS package installed here, as pip has it; None for one that is not. An engine
        whose source is a checkout reads its commit as well (commit_of)."""
        from importlib import metadata

        out: Dict[str, Optional[str]] = {}
        for name in cls.VERSIONS:
            try:
                out[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                out[name] = None
        return out

    @classmethod
    def check_versions(cls) -> Tuple[Dict[str, Optional[str]], List[str]]:
        """installed(), each held to its range in VERSIONS: BackendVersionError names every package outside it or not
        there. Else (the versions, for a run to record; a sentence for each inside its range but not the version it was
        checked on - its episodes may differ from the platform's). A checkout whose commit cannot be read (no git)
        passes, its version None."""
        from packaging.specifiers import SpecifierSet

        got = cls.installed()
        outside: List[str] = []
        notes: List[str] = []
        for name, (runs, checked) in cls.VERSIONS.items():
            have = got.get(name)
            if runs and runs[0] in "=<>!~":     # a pip specifier: a package's version
                if have is None:
                    outside.append(f"{name} is not installed ({runs})")
                elif have not in SpecifierSet(runs):
                    outside.append(f"{name} {have} ({runs})")
                elif have != checked:
                    notes.append(f"{name} {have} is not the version its episodes were checked on ({checked}): they "
                                 "may differ from the platform's")
            elif have is not None and not have.startswith(runs):     # a checkout's commit, where git can say it
                outside.append(f"{name} at {have[:12]} ({runs})")
        if outside:
            ranges = ", ".join(f"{name} {runs}" for name, (runs, _) in cls.VERSIONS.items())
            raise BackendVersionError(f"{cls.__name__} runs on {ranges} - here: {'; '.join(outside)}")
        return got, notes

    @abc.abstractmethod
    def get_tasks(self) -> List[str]:
        """The catalog's task ids this engine runs (sequence_ai.eval.tasks)."""

    @abc.abstractmethod
    def describe(self, task: str) -> EnvDescriptor:
        """The task's environment, as check_specs reads it."""

    def open_task(self, task: str) -> None:
        """Make the task's environment ready for its episodes: built once a task and kept. Nothing by default."""
        return None

    @abc.abstractmethod
    def reset(self, episode: Episode) -> Any:
        """Start an episode of the open task, from its seed or its initial state: the engine's raw answer."""

    @abc.abstractmethod
    def step(self, action: Sequence[float]) -> Any:
        """Play one action: the engine's raw answer."""

    @abc.abstractmethod
    def make_obs(self, raw: Any, task: str) -> dict:
        """What the policy sees of a raw answer: {"images": {camera: HxWx3 uint8, upright}, "state": {name: values},
        "instruction": the task's sentence, "robot": the arm}."""

    @abc.abstractmethod
    def get_step_result(self, raw: Any) -> StepResult:
        """Whether the episode is over and its task done, after the step that gave `raw`."""

    @abc.abstractmethod
    def get_action_spec(self) -> Mapping[str, Any]:
        """The action one step plays, as EnvDescriptor.action_feature says it."""

    @abc.abstractmethod
    def get_observation_spec(self) -> Mapping[str, Any]:
        """What make_obs gives, a feature ({"dtype", "shape"}) an image and a state."""

    @abc.abstractmethod
    def get_hold_action(self) -> List[float]:
        """The action that keeps the robot where it is now: what a step plays while the policy's answer is on its
        way (eval.latency_ms)."""

    def get_state(self) -> Any:
        """The simulation's whole state, which a parity run compares step by step; None where the engine has none."""
        return None

    def time_limit_s(self, task: str) -> Optional[float]:
        """The engine's own limit on an episode of `task`, in seconds on the robot's clock, where it sets one - as GS's
        platform runs the task, so a local eval ends its episodes where the platform does; None: the task's own
        (sequence_ai.eval.tasks' max_seconds)."""
        return None

    def close(self) -> None:
        """Let the environment go. Nothing by default."""
        return None


def check_specs(env: EnvDescriptor, policy: Any = None, *, action_dim: Optional[int] = None) -> List[str]:
    """Each way a policy does not fit the environment, in one sentence: the rate it declares against the environment's
    control steps a second (each of its actions plays for one step, so a policy slower than the environment moves
    faster than it means), the arm it declares against the environment's, and the width of its actions against the
    environment's. `policy`: anything with `hz` and `arm` (sequence_base's PolicySpec), None for nothing declared;
    `action_dim`: the width of the policy's actions, once an answer has said it. An empty list: nothing to say."""
    said = []
    hz = getattr(policy, "hz", None)
    if hz and abs(float(hz) - float(env.fps)) > 1e-9:
        said.append(f"the policy declares {float(hz):g} Hz and the environment steps at {float(env.fps):g} Hz: each "
                    f"of its actions plays for one step, so it moves {float(env.fps) / float(hz):.2f}x as fast as it "
                    "means")
    arm = getattr(policy, "arm", None)
    if arm and env.arm and arm != env.arm:
        said.append(f"the policy declares the arm {arm} and the environment runs {env.arm}")
    shape = env.action_feature.get("shape") or ()
    if action_dim is not None and len(shape) == 1 and int(action_dim) != int(shape[0]):
        said.append(f"the policy's actions are {int(action_dim)} wide and the environment's are {int(shape[0])}")
    return said


def as_benchmark(engine_cls: type) -> type:
    """`engine_cls` under the benchmark contract GS's platform runs: a subclass built with the engine's own arguments
    whose @seq.reset, bench_reset(task, seed), opens the task when it is a new one, starts the episode and returns what
    the policy sees, and whose @seq.step, bench_step(action), returns (observation, done, success, metrics) - what the
    platform's episode loop calls. A benchmark file subclasses it at its top level and decorates that:

        @seq.benchmark(name="my_libero_user", ...)
        class Libero(as_benchmark(LiberoEngine)):
            pass

    WHY bench_reset and bench_step, never reset and step: those are the engine's own, which these two call."""
    import seq  # the open SDK's lifecycle marks: sequence_ai imports nothing of seq at its import

    class Benchmark(engine_cls):
        _bench_task: Optional[str] = None

        @seq.reset
        def bench_reset(self, task: str, seed: int) -> dict:
            if task != self._bench_task:
                self.open_task(task)
                self._bench_task = task
            return self.make_obs(self.reset(Episode(task, seed=seed)), task)

        @seq.step
        def bench_step(self, action) -> tuple:
            raw = self.step(action)
            result = self.get_step_result(raw)
            return self.make_obs(raw, self._bench_task), result.done, result.success, dict(result.metrics)

    Benchmark.__name__ = Benchmark.__qualname__ = f"{engine_cls.__name__}Benchmark"
    Benchmark.__doc__ = engine_cls.__doc__
    return Benchmark
