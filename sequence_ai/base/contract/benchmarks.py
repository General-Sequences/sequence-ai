"""
Contract 5 (registration half) - a benchmark is the env you already have, run as it is: its class is built by its own
constructor after the machine's snapshot (init= its arguments, "{num_worlds}" and "{policy.<field>}" filled), a short class
of yours marks two methods - @seq.reset starts an episode of a task at a seed, @seq.step plays one action and says what
came of it - and declares its tasks, its seeds and how long an episode may run. The platform reads none of its
observations or actions: they go to the policy, and come from it, as a robot's do. The eval *run* wire types
(RolloutResult, EvalReport, ...) live in contract/eval.py.


"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sequence_ai.base.constants.cards import DRIVER, check_driver
from sequence_ai.base.constants.limits import MAX_ENVS, TASK_DESCRIPTION_MAX
from sequence_ai.base.contract.accounts import SecretRef
from sequence_ai.base.contract.deployments import CodeBundle, DeploymentState, InferParam
from sequence_ai.base.contract.flags import BENCHMARK_BINDABLE, SeqFlags
from sequence_ai.base.contract.policy import ImageSpec, PolicyConstructor, VolumeRef
from sequence_ai.base.construct import FORMS

__all__ = [
    "ReplaySpec",
    "BenchmarkSpec",
    "BenchmarkRegisterRequest",
    "BenchmarkStatusResponse",
]


TASK_NAME = r"^[A-Za-z0-9][A-Za-z0-9._/:-]{0,127}$"



SETUP_GONE = ("@seq.setup is gone: a benchmark builds its worlds in its constructor, after the machine's snapshot - "
              'init= its arguments, "{num_worlds}" how many worlds this eval builds and "{policy.<field>}" what the '
              "evaluated policy declares; a benchmark registered with @seq.setup has to be registered again")


def _names_worlds(constructor: PolicyConstructor | None) -> bool:
    """Whether init= hands the constructor "{num_worlds}" anywhere - in a string, at any depth."""
    def walk(value) -> bool:
        if isinstance(value, str):
            return any(m.group("worlds") for m in FORMS.finditer(value))
        if isinstance(value, dict):
            return any(walk(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return any(walk(v) for v in value)
        return False

    return constructor is not None and walk([constructor.args, constructor.kwargs])


def _check_tasks(tasks: dict, seeds: list, max_seconds) -> None:
    import re as _re

    if not tasks:
        raise ValueError("tasks names at least one task: {name: description}")
    for name, text in tasks.items():
        if not _re.match(TASK_NAME, name):
            raise ValueError(f"task {name!r}: 1-128 letters, digits, '.', '_', '/', ':' or '-', starting with a letter "
                             "or digit")
        if len(text or "") > TASK_DESCRIPTION_MAX:
            raise ValueError(f"tasks[{name!r}] is {len(text)} characters: at most {TASK_DESCRIPTION_MAX}")
    if not seeds:
        raise ValueError("seeds names at least one seed")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds names each seed once")
    limits = max_seconds if isinstance(max_seconds, dict) else {"": max_seconds}
    for task, limit in limits.items():
        if task and task not in tasks:
            raise ValueError(f"max_seconds names {task!r}, which is not one of its tasks")
        if not limit > 0:
            raise ValueError(f"max_seconds{'[' + repr(task) + ']' if task else ''} must be above 0 s, not {limit!r}")


class ReplaySpec(BaseModel):
    """a.k.a. `seq.Replay` — declares that the platform records the eval's 3D replay: each step every node's world
    transform, drawn in the owner's browser after the eval. `engine` picks the platform's
    adapter that reads the simulation's state ("mujoco", "sapien", "isaac"); "own" means the benchmark hands the frames itself
    (`seq.replay.scene` / `seq.replay.frame`); None takes the benchmark's own `engine`. `state` names the benchmark
    method an adapter calls for the engine's state of an env (or of a batched benchmark's slots), `looks` the one that
    says what the adapter cannot read - a colour or a visibility each episode sets. Whether an eval records it is the
    eval's `replay` ("3d" by default, "none")."""

    model_config = ConfigDict(extra="forbid")

    engine: Literal["mujoco", "sapien", "isaac", "own"] | None = Field(
        None, description="The adapter that reads the simulation: 'mujoco' (incl. MuJoCo Warp), 'sapien', 'isaac', or "
                          "'own' (the benchmark hands frames itself); None: the benchmark's engine")
    state: str | None = Field(None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
                              description="The benchmark method an adapter calls for an env's (or slots') engine state")
    looks: str | None = Field(None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
                              description="The benchmark method that says each episode's colours or visibility")


class BenchmarkSpec(BaseModel):
    """What `@seq.benchmark(...)` and its marked methods add up to, as an eval runs it. `bindings` names the methods,
    RESET and STEP - a benchmark builds the arm a policy was made for and plays its own actions, nothing converting
    them; `constructor` the arguments its class is built with after the machine's snapshot (init=) - which a
    vectorized env, one stepping `worlds` worlds a call (@seq.concurrent(sizes=[N]) on its step), hands how many,
    "{num_worlds}". `max_seconds` is an episode's time on the robot's clock, the same for every task or {task: seconds};
    `assets` are versioned scene volumes mounted at /assets; `secrets` by name."""

    model_config = ConfigDict(extra="forbid")

    name: str
    image: ImageSpec
    tasks: dict[str, str] = Field(..., description="Each task's name and what it asks of the robot, shown beside it")
    seeds: list[int] = Field(..., description="The seeds an episode starts at; trial k of a task runs seeds[k % len]")
    max_seconds: float | dict[str, float] = Field(..., description="An episode's time limit, or {task: seconds}")
    handler_ref: str
    bindings: dict[SeqFlags, str] = Field(..., description="RESET / STEP -> method name")


    worlds: int | None = Field(default=None, ge=1, le=MAX_ENVS)

    gpu: str | None = None

    driver: str | None = Field(default=None, pattern=DRIVER)
    assets: list[VolumeRef] = Field(default_factory=list)

    replay: ReplaySpec | None = None
    cpu: int | None = None
    memory_gb: int | None = None
    secrets: list[SecretRef] = Field(default_factory=list)



    constructor: PolicyConstructor | None = None

    @model_validator(mode="after")
    def _tasks(self) -> "BenchmarkSpec":
        _check_tasks(self.tasks, self.seeds, self.max_seconds)
        return self

    @model_validator(mode="after")
    def _bindings(self) -> "BenchmarkSpec":
        if SeqFlags.SETUP in self.bindings:
            raise ValueError(SETUP_GONE)
        bad = set(self.bindings) - set(BENCHMARK_BINDABLE)
        if bad:
            names = ", ".join(sorted(f.name or str(f.value) for f in bad))
            raise ValueError(f"a benchmark marks @seq.reset and @seq.step only; got {names}")
        missing = [f.name for f in (SeqFlags.RESET, SeqFlags.STEP) if f not in self.bindings]
        if missing:
            raise ValueError(f"a benchmark marks @seq.reset and @seq.step; {', '.join(missing).lower()} is missing")
        if self.worlds is not None and not _names_worlds(self.constructor):
            raise ValueError("a vectorized benchmark (@seq.concurrent on its step) builds its worlds in its "
                             'constructor, handed how many by init= - init={"worlds": "{num_worlds}"}')
        return self

    @model_validator(mode="after")
    def _driver_of_a_card(self) -> "BenchmarkSpec":
        check_driver(self.driver, self.gpu)
        return self


class BenchmarkRegisterRequest(BaseModel):
    """POST /v1/benchmarks - what `seq benchmark register` sends: the declaration, the code, and the parameters its
    constructor takes with a default beside what init= hands it (each settable by an eval's --param, with its type)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    image: ImageSpec
    tasks: dict[str, str]
    seeds: list[int]
    max_seconds: float | dict[str, float]
    handler_ref: str
    worlds: int | None = Field(default=None, ge=1, le=MAX_ENVS)
    assets: list[VolumeRef] = Field(default_factory=list)
    replay: ReplaySpec | None = None
    cpu: int | None = None
    memory_gb: int | None = None

    code: CodeBundle | None = None
    secrets: list[SecretRef] = Field(default_factory=list)
    gpu: str | None = Field(default=None, max_length=32)


    driver: str | None = Field(default=None, pattern=DRIVER,
                               description='The NVIDIA driver its card must have, by major version: "580"')


    params: dict[str, InferParam] | None = Field(default=None, max_length=32)

    image_context: CodeBundle | None = None





    constructor: PolicyConstructor | None = None

    @model_validator(mode="after")
    def _tasks(self) -> "BenchmarkRegisterRequest":
        _check_tasks(self.tasks, self.seeds, self.max_seconds)
        return self

    @model_validator(mode="after")
    def _param_names(self) -> "BenchmarkRegisterRequest":
        for name in self.params or {}:
            if not name.isidentifier() or name.startswith("_"):
                raise ValueError(f"parameter {name!r} is not a public Python identifier")
        return self

    @model_validator(mode="after")
    def _driver_of_a_card(self) -> "BenchmarkRegisterRequest":
        check_driver(self.driver, self.gpu)
        return self


class BenchmarkStatusResponse(BaseModel):
    """GET /v1/benchmarks/{name} — the build state of a registered benchmark (same lifecycle as a deployment:
    building → ready | failed), with the failure reason when failed."""

    model_config = ConfigDict(extra="forbid")

    name: str
    status: DeploymentState
    error: str | None = None
