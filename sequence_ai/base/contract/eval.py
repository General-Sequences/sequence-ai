"""
Contract 5 (run half) — `POST /v1/eval`, its response, and the `GET /v1/eval/{id}` report. (The adapter's
lossless/lossy classification types went in contract 0.5.12: an adapter is no longer classified.)

Two response shapes, deliberately distinguishable (goal 12): a real run returns eval_id / gpus_granted /
estimate; `dry_run=true` returns ONLY an estimate — no id to GET, no built-machine artifacts. The report
status is a restricted enum, matching the deployment-status discipline; every detail row is structured,
not a bare dict or free text.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sequence_ai.base.constants.limits import MAX_USD
from sequence_ai.base.contract.deployments import ParamValue
from sequence_ai.base.contract.policy import ARM_REF, ARM_REF_MAX

_ARM_REF = re.compile(ARM_REF)

__all__ = [
    "EvalRequest",
    "ArmReport",
    "EvalTiming",
    "Estimate",
    "EvalResponse",
    "EvalDryRunResponse",
    "CardSide",
    "CardInUse",
    "EvalCards",
    "EvalQueue",
    "RolloutResult",
    "EvalStatus",
    "TaskAgg",
    "MetricAgg",
    "aggregate_metrics",
    "EvalReport",
    "PlannerReport",
    "PlanReport",
]




_Trials = Annotated[int, Field(ge=1, le=100000)]


class EvalRequest(BaseModel):
    """`POST /v1/eval`. A real eval names `model` + `benchmark`; a rerun (`rerun_of` / `rerun_unsuccessful_of`) may
    leave them out and take the earlier eval's. `dry_run` selects the estimate-only response shape below.

    The one body the platform accepts, the newest SDK's: the names an older SDK sent (`gpus`, `envs_per_gpu`,
    `benchmark_gpu`, `region`) are gone, refused as any field this body does not define, since every client the
    platform serves is the newest
. The gateway inherits this model rather than keeping its own.
"""



    model_config = ConfigDict(extra="forbid")


    model: str | None = Field(default=None, max_length=200)
    benchmark: str | None = Field(default=None, max_length=200)



    name: str | None = Field(default=None, max_length=200)




    policy: str | None = Field(default=None, max_length=200)




    trials: _Trials | dict[str, _Trials] | None = None
    seeds: list[int] | dict[str, list[int]] | None = None





    policy_machines: int | None = Field(default=None, ge=1, le=64)
    benchmark_machines: int | None = Field(default=None, ge=1, le=64)







    arm: str | None = Field(default=None, max_length=ARM_REF_MAX, pattern=ARM_REF)



    sweep: dict[str, list[int | float | bool | str]] | None = Field(default=None, max_length=8)
    dry_run: bool = False

    tasks: list[str] | None = Field(default=None, max_length=1000)



    spend_cap_usd: float | None = Field(default=None, gt=0, le=MAX_USD)

    rerun_of: str | None = Field(default=None, max_length=64)



    rerun_unsuccessful_of: str | None = Field(default=None, max_length=64)



    params: dict[str, ParamValue] | None = Field(default=None, max_length=32)




    replay: Literal["3d", "none"] | None = None

    @model_validator(mode="before")
    @classmethod
    def _gone(cls, data):
        """What an arm took the place of, refused saying so before the contract's own refusal of an unknown field, which
        would not: `adapter`, and the benchmark.robot param set or swept. Said to the one client that sends them - one
        before sequence-ai 0.68.0, which refuses them before it sends -, so each says how to upgrade and then the arm
        by --arm or arm=, never the API's field alone.

"""
        if not isinstance(data, dict):
            return data
        said = []
        upgrade = "On sequence-ai before 0.68.0, upgrade (pip install -U sequence-ai), then name the arm"
        if "adapter" in data:
            said.append(f"adapter is gone - an arm is the new adapter. {upgrade} the benchmark runs the policy on: "
                        "--arm on the command line, arm= in the SDK")
        if any("benchmark.robot" in (data.get(k) or {}) for k in ("params", "sweep") if isinstance(data.get(k), dict)):
            said.append(f"benchmark.robot is gone - an arm took its place. {upgrade}: --arm on the command line, arm= "
                        "in the SDK, several with --sweep arm=franka-panda,ur5e")
        if said:
            raise ValueError("; ".join(said))
        return data

    @model_validator(mode="after")
    def _arms(self) -> "EvalRequest":
        """The arms a sweep names are arms by id, and an eval names its arm once: by `arm` or by sweeping them."""
        swept = (self.sweep or {}).get("arm")
        if swept is not None:
            if self.arm is not None:
                raise ValueError("arm and sweep's arm both name the arm: give one")
            if not swept or any(not isinstance(a, str) or not _ARM_REF.fullmatch(a) for a in swept):
                raise ValueError("sweep's arm lists arms by their card's id (franka-panda, ur5e, …, or arx-x5:2 "
                                 "for a pair)")
        return self

    @model_validator(mode="after")
    def _selection(self) -> "EvalRequest":
        """The selection's own bounds, as the platform holds them: a count 1-100000, at most 5000 seeds in a list and
        1000 tasks in a dict, no task twice in `tasks`. Whether the tasks and seeds are the benchmark's is the
        platform's to say."""
        counts = (self.trials.values() if isinstance(self.trials, dict)
                  else [self.trials] if self.trials is not None else [])
        if any(not 1 <= c <= 100000 for c in counts):
            raise ValueError("trials is a count of 1 to 100000 seeds a task")
        lists = self.seeds.values() if isinstance(self.seeds, dict) else [self.seeds] if self.seeds is not None else []
        if any(len(s) > 5000 for s in lists):
            raise ValueError("seeds names at most 5000 seeds")
        if any(isinstance(x, dict) and len(x) > 1000 for x in (self.trials, self.seeds)):
            raise ValueError("trials and seeds name at most 1000 tasks")
        if self.tasks is not None and len(set(self.tasks)) != len(self.tasks):
            raise ValueError("tasks names a task twice")
        return self


class Estimate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    wall_clock_s: float
    cost_usd: float
    vlm_calls: int

    breakdown: dict[str, float] | None = None

    default_timing: bool | None = None



    held_usd: float | None = None


class EvalResponse(BaseModel):
    """A real run — carries the built-machine artifacts (eval_id to GET, gpus_granted actually reserved)."""

    model_config = ConfigDict(extra="forbid")

    eval_id: str
    gpus_granted: int
    estimate: Estimate

    queue: EvalQueue | None = None

    arms: int | None = None


class CardSide(BaseModel):
    """One side of an eval's machines: how many, on which card, and how many GPUs each holds."""

    model_config = ConfigDict(extra="forbid")

    machines: int
    gpu: str
    cards_each: int


class CardInUse(BaseModel):
    """The account's GPUs held now, serving and evals apart; None when it could not be read."""

    model_config = ConfigDict(extra="forbid")

    serving: int | None = None
    eval: int | None = None


class EvalCards(BaseModel):
    """The dry-run's card report — the same checks a real submit runs, without starting or charging anything.
    """

    model_config = ConfigDict(extra="forbid")

    policy: CardSide
    benchmark: CardSide
    total: int
    limit: int
    in_use: CardInUse
    available: int | None = None
    short: int = 0
    reason: Literal["gpu_limit_reached", "gpu_busy", "gpu_low_stock"] | None = None
    would_queue: bool = False
    queue_timeout_s: int = 600


class EvalQueue(BaseModel):
    """An eval waiting for the account's GPUs: what it needs, what is free, how long it has waited, when it gives up."""

    model_config = ConfigDict(extra="forbid")

    cards: int
    available: int | None = None
    waited_s: float = 0
    gives_up_at: str | None = None


class EvalDryRunResponse(BaseModel):
    """`dry_run=true` — estimate only. No eval_id, no gpus_granted: nothing was built, nothing to GET."""

    model_config = ConfigDict(extra="forbid")

    estimate: Estimate
    cards: EvalCards | None = None


    layout: dict | None = None
    notes: list[str] = Field(default_factory=list)


class RolloutResult(BaseModel):
    """One episode's result as the platform assembled it: the benchmark's `@seq.step` says each step's success, and the
    eval loop's virtual timeline says how long the episode ran on the robot's clock. `metrics` is the episode's
    closed-out user metrics (passthrough; the platform does not name them), with `success` among them when the
    benchmark reported one.

    Scope: this is the wire shape only; the runtime that plays the virtual timeline and assembles it lives in the
    container / gateway, not in this pure-types unit."""

    model_config = ConfigDict(extra="forbid")

    metrics: dict[str, float] = Field(
        default_factory=dict,
        description="Episode's user-named metrics (passthrough), 'success' among them when the benchmark reported one",
    )
    steps: int = 0


    seconds: float = 0.0
    paused: int = 0
    max_seconds: float | None = None

    success: bool | None = None
    terminated: bool = False
    truncated: bool = False
    trajectory_uri: str | None = None
    video_uri: str | None = None


class EvalStatus(str, Enum):
    """Restricted enum — same discipline as DeploymentState (not a free string)."""

    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


class TaskAgg(BaseModel):
    """Per-task aggregate of ONE user-named metric — structured detail, not a bare dict."""

    model_config = ConfigDict(extra="forbid")

    task: str
    value: float
    n: int


class MetricAgg(BaseModel):
    """The aggregate of one user-named metric key across the eval — overall plus per-task breakdowns and the sample
    count. The platform aggregates whatever the user returned in `Step.metrics`;
    it neither defines nor injects `success_rate` (success is just one key the user may or may not name).
    `overall` is the simple mean of the per-task values - each task counts once, however many episodes it ran - and
    `n` the episodes behind them all (aggregate_metrics)."""

    model_config = ConfigDict(extra="forbid")

    overall: float
    per_task: list[TaskAgg] = Field(default_factory=list)
    n: int


def aggregate_metrics(scored: Iterable[tuple[str, Mapping[str, float]]]) -> dict[str, MetricAgg]:
    """Each metric the episodes reported, from (task, metrics) of every episode that ended without an error: its mean in
    each task (TaskAgg, n the episodes that reported it there), and overall the simple mean of those task means, n
    every episode that reported it. The one calculation of a report's metrics, which GS's platform (the gateway's
    report) and an eval run on a user's machine (sequence-ai's `seq eval run --local`) both call, so the two say the
    same of the same episodes.

    WHY the mean of the task means and not of every episode: an eval's overall score is its tasks' success rates
    averaged, each task once; over every episode, a task with 100 episodes outweighs one with 25 four times - as
    GS-General's tasks have 100, 50 or 25 episodes each.


    WHY no interval beside a mean: the user had the success rate's interval removed from every layer.



    Before: the gateway's report averaged every scored episode together. After: every key keeps its first-seen order,
    each task its id's order, each mean rounded to 6 places as the report has always given them."""
    by_task: dict[str, dict[str, list[float]]] = {}
    for task, metrics in scored:

        for key, value in metrics.items():
            by_task.setdefault(key, {}).setdefault(task, []).append(float(value))
    out: dict[str, MetricAgg] = {}
    for key, tasks in by_task.items():
        means = {task: sum(values) / len(values) for task, values in tasks.items()}
        out[key] = MetricAgg(

            overall=round(sum(means.values()) / len(means), 6),
            per_task=[TaskAgg(task=task, value=round(means[task], 6), n=len(tasks[task])) for task in sorted(tasks)],
            n=sum(len(values) for values in tasks.values()),
        )
    return out


class ArmReport(BaseModel):
    """One arm of an eval (a model x one combination of swept inference parameters): its own metrics and episode
    counts, so arms are compared side by side and never pooled."""

    model_config = ConfigDict(extra="forbid")

    arm: int
    model: str


    params: dict[str, ParamValue] = Field(default_factory=dict)
    metrics: dict[str, MetricAgg] = Field(default_factory=dict)
    episodes: int = 0
    failed: int = 0
    not_run: int = 0
    budget_stopped: bool = False


class ParamUsed(BaseModel):
    """One parameter's value in an arm, and who gave it: the eval (`cli`), the default its declaring side wrote
    (`policy` / `adapter` / `benchmark`), the platform's own (`platform`), or the default the policy's deployment
    sets for every session (`deployment`: `seq policy params <name> k=v`, over the policy's own).
    """

    model_config = ConfigDict(extra="forbid")

    value: ParamValue | None = None
    source: Literal["cli", "policy", "adapter", "benchmark", "platform", "deployment"]


class ArmParams(BaseModel):
    """An arm's parameters, side by side: every one the policy's @seq.infer, the adapter's __init__, the benchmark's
    @seq.setup and the eval loop declare, with the value the arm ran with and where it came from; and how many of its
    steps asked the policy (their observation read, so rendered, once each) of all the steps it took — what
    `eval.steps_per_query` saves."""

    model_config = ConfigDict(extra="forbid")

    arm: int
    policy: dict[str, ParamUsed] = Field(default_factory=dict)
    adapter: dict[str, ParamUsed] = Field(default_factory=dict)
    benchmark: dict[str, ParamUsed] = Field(default_factory=dict)
    eval: dict[str, ParamUsed] = Field(default_factory=dict)
    queries: int | None = None
    steps: int | None = None


class EvalTiming(BaseModel):
    """Where an eval's time went: cold starts, and per step the simulation, rendering, the policy's batched forward and
    the network around it, plus the forward's average batch size."""

    model_config = ConfigDict(extra="forbid")

    cold_start_s: dict[str, float] = Field(default_factory=dict)
    step_ms: dict[str, float] = Field(default_factory=dict)
    batch_size_mean: float | None = None
    steps: int = 0


class PlannerReport(BaseModel):
    """An eval through a planner (EvalRequest.model a planner): the planner it ran through and what it did - how often it
    planned each episode on the robot's clock, the plans it wrote over every episode (each kept in its episode's record
    and replay), and what its model calls cost, billed as requests beside the machines.
 
"""

    model_config = ConfigDict(extra="forbid")

    name: str
    policy: str
    every_s: float
    plans: int = 0

    model_calls_usd: float | None = None


class PlanReport(BaseModel):
    """An eval of a policy with @seq.plan: how often it planned each episode on the robot's clock, the plans it kept over
    every episode (each in its episode's record and replay), and what the model calls of this eval cost, billed as
    requests beside the machines."""

    model_config = ConfigDict(extra="forbid")

    every_s: float
    plans: int = 0

    model_calls_usd: float | None = None


class ModelCalls(BaseModel):
    """The model calls an eval's policy made while it ran, as the account is billed for them: how many, and their dollars
    (EvalReport.model_calls) - a platform robot agent's own calls among them.
"""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    calls: int = Field(ge=0)
    usd: float = Field(ge=0)


class EvalReport(BaseModel):
    """GET /v1/eval/{id} (eval-raw revision). NO hard-coded `overall_sr` / `success_rate` top-level field —
    `metrics` is a passthrough dict keyed by the user's metric names, each value a `MetricAgg`; `success` is among
    them when the benchmark's `@seq.step` reported one, aggregated per task like any other
. The platform aggregates per key and invents nothing. `incomplete` flags that some episode did not finish
    (never pass a subset off as the whole)."""

    model_config = ConfigDict(extra="forbid")

    status: EvalStatus
    metrics: dict[str, MetricAgg] = Field(
        ..., description="User-named metric key → its aggregate; platform does not name the keys"
    )
    cost_usd: float
    dashboard_url: str
    videos: list[str] = Field(default_factory=list, description="mp4 pointers from the platform tool")
    incomplete: bool | None = None
    errors: list[str] = Field(
        default_factory=list, description="Why episodes or the run failed, so an incomplete report says why"
    )

    arms: list[ArmReport] | None = None
    timing: EvalTiming | None = None





    stop_reason: Literal["canceled", "spend_cap", "balance", "deadline", "mismatch", "refused", "queue_timeout",
                         "no_gpu_render"] | None = None


    arm_params: list[ArmParams] | None = None

    planner: PlannerReport | None = None

    plan: PlanReport | None = None


    model_calls: ModelCalls | None = None
