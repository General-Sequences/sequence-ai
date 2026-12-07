"""
Contract 2 — `POST /v1/deployments` (SDK `seq deploy` → gateway) and its responses.

The request is the normalized wire form of a PolicySpec: one big body (new config adds a field, never a
new endpoint) whose sub-shapes reuse contract 1's types
(ImageSpec, VolumeMount, Concurrency). Field names align with the PolicySpec side —
`gpu` is normalized to list[str] here, the memory field is `memory_gb` (goal 7). A container's deployment (kind
"container") is the same body holding an image to run as it is, with its ContainerSpec in place of a policy's blocks.

Responses have no open-ended fields: 202 → status fixed to `building`; GET → status is a restricted
enum building | ready | failed, with a failure channel (`error`) when failed (goal 8).
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import re
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sequence_ai.base.contract.accounts import SecretRef
from sequence_ai.base.contract.planner import PlannerSpec
from sequence_ai.base.contract.policy import (
    ARM_REF,
    ArmRef,
    ArmRefs,
    Concurrency,
    Episodes,
    ImageSpec,
    VolumeMount,
    _arm_fields_gone,
    check_arm,
    check_chunk_lens,
)

__all__ = [
    "MAX_CODE_BUNDLE_BYTES",
    "CodeBundle",
    "Resources",
    "Autoscaler",
    "DeploymentPolicy",
    "ContainerSpec",
    "DeploymentRequest",
    "DeploymentAccepted",
    "DeploymentState",
    "DeploymentStatusResponse",
]


class Resources(BaseModel):
    """The hardware a worker runs on. `gpu` is list[str], the PolicySpec's one card as a list of one - the shape a
    deployment's spec is kept in, so one stored from before a list was refused (0.4.15) still reads."""

    model_config = ConfigDict(extra="forbid")

    gpu: list[str]





    cpu: float | None = Field(default=None, ge=0.125, le=64)
    cpu_limit: float | None = Field(default=None, ge=0.125, le=128)
    memory_gb: float | None = Field(default=None, ge=0.125, le=1024)
    memory_limit_gb: float | None = Field(default=None, ge=0.125, le=1024)

    @model_validator(mode="after")
    def _limits_cover_requests(self) -> "Resources":
        for what, req, lim in (("cpu", self.cpu, self.cpu_limit), ("memory", self.memory_gb, self.memory_limit_gb)):
            if req is not None and lim is not None and lim < req:
                raise ValueError(f"the {what} limit must be at least the {what} request")
        return self


class Autoscaler(BaseModel):
    """How the deployment scales. Defaults mirror PolicySpec so an omitted block scales to zero: machines always on,
    spare ones beside those in use, and the most GPUs it holds - the rest the platform's (contract 0.5.31)."""

    model_config = ConfigDict(extra="forbid")

    min_containers: int = 0


    max_gpus: int | None = Field(default=None, ge=1, le=256)
    buffer_containers: int | None = None



MAX_LIST_ITEMS = 64

ParamValue = int | float | bool | str | list[float]


class InferParam(BaseModel):
    """One inference parameter the policy declares - a keyword argument with a default of its `@seq.infer` method, or
    of its `@seq.observe` method: `def infer(self, obs, *, num_steps: int = 10)` - with its type and default. An eval
    may set it, and its deployment's settings (`params.<name>`); the worker passes only declared names, cast to this
    type, and refuses any other.

    `min` / `max` (a number's bounds, inclusive) and `choices` (the values it may take) — declared as
    `Annotated[int, seq.Range(1, 10)]` / `seq.OneOf(...)` — refuse any other value before inference, saying which are
    allowed; None (left off the wire) holds it to its type alone.
    A "list" parameter (`list[float]`) is a list of at most MAX_LIST_ITEMS numbers - a camera's crop, as
    `crop: list[float] = [0.42, 0.18, 0.82]` - its bounds holding each of them; it takes no choices.


    An "arm" parameter is a benchmark's arm - `def __init__(self, arm: seq.ArmCard = "franka-panda")` - its default the
    id of the arm the benchmark was made with (a pair's `<id>:2` too), which an eval sets to its policy's arm, or to the
    one it names; it takes no bounds or choices. The benchmark builds that arm, and the policy runs on it there as it
    is: nothing converts one arm into another. `families` are the simulator families of model file it builds an arm
    from, and `needs` what it needs of an arm's card besides - `wrist_camera`, where it is; `gripper`, one of any kind;
    `two_fingers`, one that closes two fingers on a thing, never one jaw -, so an eval of an arm without them is
    refused before anything starts; None: the families its engine takes, and nothing more. `arms`: the arms it builds,
    by id - an eval whose arm is another is refused before anything starts; None: any arm with a model file of its
    families. `builds`: the arms it builds itself, from its own models, by id - an eval of one of them is taken
    whatever its card's model files and meshes; any other arm needs a model file of its families, with its
    meshes.


    

"""

    model_config = ConfigDict(extra="forbid")

    type: Literal["int", "float", "bool", "str", "list", "arm"]
    default: ParamValue | None = None
    min: int | float | None = None
    max: int | float | None = None
    choices: list[int | float | bool | str] | None = Field(default=None, min_length=1, max_length=64)
    families: list[Literal["mujoco", "urdf", "usd"]] | None = Field(default=None, min_length=1, max_length=3)
    needs: list[Literal["wrist_camera", "gripper", "two_fingers"]] | None = Field(default=None, min_length=1, max_length=8)
    arms: list[str] | None = Field(default=None, min_length=1, max_length=256)
    builds: list[str] | None = Field(default=None, min_length=1, max_length=256)

    @model_validator(mode="after")
    def _bounds_fit(self) -> "InferParam":
        if self.type == "arm":
            for arm in self.arms or ():
                if not re.fullmatch(ARM_REF, arm):
                    raise ValueError(f"an arm parameter's arms are arms' ids, as franka-panda; not {arm!r}")
            for arm in self.builds or ():
                if not re.fullmatch(ARM_REF, arm):
                    raise ValueError(f"an arm parameter's builds are arms' ids, as franka-panda; not {arm!r}")
            if self.min is not None or self.max is not None or self.choices is not None:
                raise ValueError("an arm parameter takes an arm's id, as an eval's arm names it: no min, max or choices")
            if self.default is not None and not (isinstance(self.default, str) and re.fullmatch(ARM_REF, self.default)):
                raise ValueError(f"an arm parameter's default is an arm's id, as franka-panda or franka-panda:2; "
                                 f"not {self.default!r}")
            return self
        if (self.families, self.needs, self.arms, self.builds) != (None, None, None, None):
            raise ValueError(f"families, needs, arms and builds say what an arm parameter takes; this {self.type} "
                             "parameter takes none of them")
        numeric = self.type in ("int", "float", "list")
        if (self.min is not None or self.max is not None) and not numeric:
            raise ValueError(f"min / max bound a number; a {self.type} parameter takes choices instead")
        if self.type == "list" and self.choices is not None:
            raise ValueError("a list parameter takes min / max, which hold each of its numbers, not choices")
        if self.default is not None and isinstance(self.default, list) != (self.type == "list"):
            raise ValueError(f"the default {self.default!r} is no {self.type}")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"min {self.min} is above max {self.max}")
        if self.default is not None and not allowed(self, self.default):
            raise ValueError(f"the default {self.default!r} is outside what the parameter allows ({describe(self)})")
        return self


def allowed(param: "InferParam", value) -> bool:
    """Whether a value (already cast to the parameter's type) is one the parameter allows: a list's every number."""
    if param.type == "list":
        return len(value) <= MAX_LIST_ITEMS and all(_within(param, v) for v in value)
    if param.choices is not None and value not in param.choices:
        return False
    return _within(param, value)


def _within(param: "InferParam", number) -> bool:
    return not ((param.min is not None and number < param.min) or (param.max is not None and number > param.max))


def describe(param: "InferParam") -> str:
    """What a parameter allows, in words: "one of 5, 10", "from 1 to 10", "at least 1", "at most 10", "a list of at
    most 64 numbers, each from 0 to 1"."""
    if param.choices is not None:
        return "one of " + ", ".join(repr(c) for c in param.choices)
    if param.min is not None and param.max is not None:
        bounds = f"from {param.min} to {param.max}"
    elif param.min is not None:
        bounds = f"at least {param.min}"
    elif param.max is not None:
        bounds = f"at most {param.max}"
    else:
        bounds = None
    if param.type == "list":
        return f"a list of at most {MAX_LIST_ITEMS} numbers" + (f", each {bounds}" if bounds else "")
    return bounds or f"any {param.type}"


class DeploymentPolicy(BaseModel):
    """The policy block of the deployments body. Only `handler_ref` is required. Its inputs and outputs are its own
    (north star 5): they pass through the worker untouched.

    `secrets` carries the policy's declared secret BUNDLES BY NAME ONLY (list[SecretRef]) — the gateway
    validates each name exists and belongs to the deployer at submit time, and the
    worker bootstrap fetches the matching env group by name. A secret VALUE never travels here: SecretRef is
    name-only, so this field cannot carry one. Defaults to `[]` so a policy with no secrets is
    unaffected."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _robot_gone(cls, data):
        """The retired `robot`, refused saying what took its place, as PolicySpec refuses it (ARM_FIELDS_GONE)."""
        return _arm_fields_gone(data)

    handler_ref: str



    hz: float | None = Field(default=None, gt=0, le=1000)
    action_chunk_valid_len: int | None = Field(default=None, ge=1, le=100_000)
    action_chunk_replan_at: int | None = Field(default=None, ge=1, le=100_000)


    max_wait_for_batch: float | None = Field(default=None, gt=0, le=60)




    arm: ArmRef | ArmRefs | None = None


    episodes: Episodes | None = None
    secrets: list[SecretRef] = Field(default_factory=list)


    params: dict[str, InferParam] | None = Field(default=None, max_length=32)




    models: list[str] | None = Field(default=None, max_length=16)



    plan_every_s: float | None = Field(default=None, gt=0)



    planner: PlannerSpec | None = None

    @model_validator(mode="after")
    def _planner_answers_no_act(self) -> "DeploymentPolicy":
        if self.planner is not None:
            said = [name for name in ("hz", "action_chunk_valid_len", "action_chunk_replan_at", "max_wait_for_batch")
                    if getattr(self, name) is not None]
            if said:
                raise ValueError(f"a planner answers no act, so it declares no {', '.join(said)}")
            if self.plan_every_s is None:
                raise ValueError("a planner plans: its policy block says plan_every_s")
        return self

    @model_validator(mode="after")
    def _plays_what_it_holds(self) -> "DeploymentPolicy":
        check_chunk_lens(self.action_chunk_valid_len, self.action_chunk_replan_at)
        return self

    @field_validator("arm", mode="before")
    @classmethod
    def _arm_checked(cls, v: Any) -> Any:
        return check_arm(v)

    @model_validator(mode="after")
    def _param_names(self) -> "DeploymentPolicy":
        for name in self.params or {}:
            if not name.isidentifier() or name.startswith("_"):
                raise ValueError(f"inference parameter {name!r} is not a public Python identifier")

        for model in self.models or []:
            if not model or model != model.strip() or "/" not in model:
                raise ValueError(f"policy model {model!r} is not a catalogue id (accounts/sequences/models/<name>)")
        if self.models and len(set(self.models)) != len(self.models):
            raise ValueError("policy models lists a model twice")
        return self


MAX_CODE_BUNDLE_BYTES = 8 * 1024 * 1024
"""Upper bound on the compressed code bundle. Policy source is kilobytes; anything near this is weights or
data that belongs in `weights` / a volume, and the bound keeps the deploy body well under the gateway's
request limit (base64 adds a third)."""


class CodeBundle(BaseModel):
    """The policy's own source, shipped with the deploy so the worker can import `policy.handler_ref`
    — the entrypoint module, mounted for it. A gzip'd tar of the handler's top-level module
    or package, base64 on the wire, with the sha256 of the decoded bytes so a truncated or altered upload
    is refused at the edge instead of failing as an ImportError on a GPU."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["tar.gz"] = "tar.gz"
    data: str
    sha256: str

    @model_validator(mode="after")
    def _intact(self) -> "CodeBundle":
        raw = self.raw()
        if len(raw) > MAX_CODE_BUNDLE_BYTES:
            raise ValueError(f"code bundle is {len(raw)} bytes; the limit is {MAX_CODE_BUNDLE_BYTES} "
                             "(ship weights/data via `weights` or a volume, not with the code)")
        if hashlib.sha256(raw).hexdigest() != self.sha256:
            raise ValueError("code bundle sha256 does not match its data")
        return self

    def raw(self) -> bytes:
        try:
            return base64.b64decode(self.data, validate=True)
        except binascii.Error as exc:
            raise ValueError(f"code bundle data is not valid base64: {exc}") from None

    @classmethod
    def from_bytes(cls, raw: bytes) -> "CodeBundle":
        return cls(data=base64.b64encode(raw).decode("ascii"), sha256=hashlib.sha256(raw).hexdigest())


class ContainerSpec(BaseModel):
    """A container deployment's own block. Its image runs as it is - nothing of the platform's is built into it or runs
    in it - and a robot reaches the port it serves on, whatever it speaks there. `start` replaces the image's CMD and
    keeps its ENTRYPOINT, as `docker run IMAGE <start...>` does; None runs the image's own ENTRYPOINT and CMD. `port`
    is the one it listens on, 8000 unless it says another. `ready` is a path that answers a GET with 200 once it
    serves; None: it serves once its port takes a connection.
"""

    model_config = ConfigDict(extra="forbid")


    start: list[str] | None = Field(default=None, min_length=1)


    port: int = Field(default=8000, ge=1, le=65535)
    ready: str | None = None

    @field_validator("ready")
    @classmethod
    def _ready_is_a_path(cls, v: str | None) -> str | None:


        if v is not None and not _READY.fullmatch(v):
            raise ValueError("ready is a path that answers a GET with 200 once the container serves, as /healthz: a "
                             f"'/' and then at most 2047 printable characters, no space; not {v[:80]!r}")
        return v



_READY = re.compile(r"/[!-~]{0,2047}")


class DeploymentRequest(BaseModel):
    """The full `POST /v1/deployments` body. Required: name, image, resources, and the block of its kind - `policy`
    for a policy's deployment (the kind a body that names none has), `container` for a container's (goal 18); weights
    unless the policy has no checkpoint. autoscaler / concurrency are typed optional knobs with sane defaults."""

    model_config = ConfigDict(extra="forbid")

    name: str
    image: ImageSpec

    weights: VolumeMount | None = None
    resources: Resources



    policy: DeploymentPolicy | None = None


    code: CodeBundle | None = None


    image_context: CodeBundle | None = None
    autoscaler: Autoscaler = Field(default_factory=Autoscaler)

    concurrency: Concurrency = Field(default_factory=Concurrency)



    weights_name: str | None = None
    extra_weights: dict[str, VolumeMount] | None = None







    kind: Literal["policy", "container"] = Field(default="policy", exclude_if=lambda kind: kind == "policy")

    container: ContainerSpec | None = None

    @model_validator(mode="after")
    def _each_kind_its_own_blocks(self) -> "DeploymentRequest":
        """A policy's deployment holds its policy block and no container block. A container's holds its container
        block, an image that is a registry ref pulled as it is, and one kind of card - and nothing of a policy's: no
        policy block, weights or code, nothing built into its image. Before _weights_have_an_origin, so a container
        that names weights parts is told it takes none."""
        if self.kind == "policy":
            if self.container is not None:
                raise ValueError("a policy's deployment takes no container block; a container's says kind \"container\"")
            if self.policy is None:
                raise ValueError("a policy's deployment needs its policy block, which names its handler_ref")
            return self
        if self.container is None:
            raise ValueError("a container's deployment needs its container block: how it starts, its port, when it is ready")
        policys = [name for name in ("policy", "weights", "weights_name", "extra_weights", "code", "image_context")
                   if getattr(self, name) is not None]
        if policys:
            raise ValueError(f"a container's deployment runs its image as it is, so it takes no {', '.join(policys)}")
        built = [name for name in ("dockerfile", "python", "clear_entrypoint") if getattr(self.image, name) is not None]
        built += ["steps"] if self.image.steps else []
        if built:
            raise ValueError(f"a container's image is a registry ref pulled as it is, so it takes no {', '.join(built)}")
        if len(self.resources.gpu) != 1:
            raise ValueError(f"a container's deployment runs on one kind of card, not {self.resources.gpu}")
        return self

    @field_validator("name")
    @classmethod
    def _name_is_a_slug(cls, v: str) -> str:
        """The name is how a robot addresses the model (`connect(model=name)`) and how the console lists it, so
        it is a slug: letters, digits, `.`, `_`, `-`, starting with a letter or digit, at most 64 characters.
        A raw POST once registered "hfcheck-missing hf://nobody/x" — a space, a scheme and a slash in a name.
        """
        if not _NAME.fullmatch(v):
            raise ValueError("name must be 1-64 letters, digits, '.', '_' or '-', starting with a letter or digit")
        return v

    @model_validator(mode="after")
    def _weights_have_an_origin(self) -> "DeploymentRequest":
        """The checkpoint the build provisions, when there is one: an official template://, an hf:// repo or an
        uploaded vol:// volume, never empty. PolicySpec already enforces this for SDK-authored deploys; this holds it
        for any POSTed body."""
        from sequence_ai.base.contract.policy import check_weights_parts, check_weights_uri

        if self.weights is None:
            if self.weights_name or self.extra_weights:
                raise ValueError("weights parts need weights: name the first part's origin too")
            return self
        check_weights_parts(self.weights_name, dict(self.extra_weights or {}))
        for what, ref in [("weights.uri", self.weights)] + [(f"extra_weights[{n!r}].uri", r)
                                                            for n, r in (self.extra_weights or {}).items()]:
            check_weights_uri(ref.uri.strip(), what)
        return self







_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


class DeploymentAccepted(BaseModel):
    """202 — the build is async; the id comes back first, status pinned to `building`."""

    model_config = ConfigDict(extra="forbid")

    deployment_id: str
    status: Literal["building"] = "building"


class DeploymentState(str, Enum):
    """GET status — a restricted enum, not a free string (same discipline as EvalStatus)."""

    BUILDING = "building"
    READY = "ready"
    FAILED = "failed"


class DeploymentStatusResponse(BaseModel):
    """GET /v1/deployments/{id}. `error` carries the build-failure reason when status is FAILED —
    the failure channel the spec and the old goal both lacked (goal 8)."""

    model_config = ConfigDict(extra="forbid")

    status: DeploymentState
    model: str
    error: str | None = Field(default=None, description="Build-failure reason; set only when FAILED")
