"""
Contract 1 — the `@seq.policy` infra spec (SDK produces it, harness loader introspects it) and contract 2's
declarative building blocks (ImageSpec / VolumeMount / Concurrency), defined once and reused by the
deployments request so the two sides cannot drift.

Every shape here forbids unknown fields and pins exact field types — no `Optional[Any] = None`, no bare
`dict` standing in for a structured sub-shape (goal 2 / 4 / 5 / 18).
"""
from __future__ import annotations

import re

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sequence_ai.base.contract.accounts import SecretRef
from sequence_ai.base.contract.flags import SeqFlags
from sequence_ai.base.contract.planner import PlannerSpec








ARM_ID = r"^[a-z0-9][a-z0-9-]{1,39}$"
ARM_REF = r"^[a-z0-9][a-z0-9-]{1,39}(:2|\+[a-z0-9][a-z0-9-]{1,39})?$"
ARM_REF_MAX = 81


ARMS_MAX = 64
ArmRef = Annotated[str, Field(max_length=ARM_REF_MAX, pattern=ARM_REF)]
ArmRefs = Annotated[list[ArmRef], Field(min_length=1, max_length=ARMS_MAX)]






ARM_FIELDS_GONE = {"robot": 'robot is gone - an arm is what a policy is made for: @seq.policy(arm="franka-panda"), '
                            'arm an arm\'s name',
                   "control": "control is gone - a policy answers in its arm's own actions: @seq.policy(arm=...) alone"}

__all__ = [
    "Episodes",
    "ImageStepUvPip",
    "ImageStepApt",
    "ImageStepEnv",
    "ImageStepRun",
    "AddLocal",
    "ImageStepAddLocal",
    "FROZEN_PATH",
    "TemplateFiles",
    "ImageStepTemplateFiles",
    "Project",
    "ImageStepProject",
    "ImageStep",
    "ImageSpec",
    "VolumeMount",
    "VolumeRef",
    "Concurrency",
    "PolicySpec",
    "PolicyRegistration",
    "CHUNK_NAMES",
    "check_chunk_lens",
    "check_perception",
    "PERCEPTION_IS",
    "ARMS_MAX",
    "check_arm",
]







class ImageStepUvPip(BaseModel):
    """Lines of a requirements file, in their order, which the platform installs into the image as it builds."""

    model_config = ConfigDict(extra="forbid")
    uv_pip_install: list[str]


class ImageStepApt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    apt_install: list[str]


class ImageStepEnv(BaseModel):
    model_config = ConfigDict(extra="forbid")
    env: dict[str, str]


class ImageStepRun(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_commands: list[str]


    secrets: list[SecretRef] | None = None


class AddLocal(BaseModel):
    """One local file or directory the author declared (`seq.Image.add_local_file / add_local_dir`): shipped inside the
    deploy's code bundle at `src` and placed at `dst` in the image when it builds. Only the entry file (or its package)
    is shipped otherwise."""

    model_config = ConfigDict(extra="forbid")

    src: str = Field(..., min_length=1, max_length=512, description="Path inside the code bundle (relative)")
    dst: str = Field(..., min_length=2, max_length=512, description="Absolute path in the image")

    @field_validator("src")
    @classmethod
    def _src_inside_bundle(cls, v: str) -> str:
        if v.startswith("/") or "\\" in v or ".." in v.split("/"):
            raise ValueError(f"add_local src {v!r} must be a relative path inside the code bundle, without '..'")
        return v

    @field_validator("dst")
    @classmethod
    def _dst_absolute(cls, v: str) -> str:
        if not v.startswith("/") or ".." in v.split("/"):
            raise ValueError(f"add_local dst {v!r} must be an absolute path in the image, without '..'")
        return v


class ImageStepAddLocal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    add_local: AddLocal



FROZEN_PATH = "/seq/frozen"


class TemplateFiles(BaseModel):
    """An official template version's frozen build files - the source at its pinned commit, every Python package and
    system package its image installs, the assets it downloads - which the platform keeps itself, so a build never
    reaches the sites they came from (`seq.Image.template_files`). Each run_commands step after this one reads them,
    read-only, at FROZEN_PATH; nothing of them stays in the image unless a step copies or installs it.
    """

    model_config = ConfigDict(extra="forbid")

    template: str = Field(..., pattern=r"^[a-z0-9][a-z0-9-]{0,63}$", description="the official template's name")
    version: int = Field(..., ge=1, le=999_999_999, description="the template version whose files these are")


class ImageStepTemplateFiles(BaseModel):
    model_config = ConfigDict(extra="forbid")
    template_files: TemplateFiles


def _inside_bundle(what: str, v: str) -> str:
    """A path inside the deploy's code bundle: relative, '/'-separated, never above it."""
    if v.startswith("/") or "\\" in v or ".." in v.split("/"):
        raise ValueError(f"project {what} {v!r} must be a relative path inside the code bundle, without '..'")
    return v



_DIST_NAME = r"^[A-Za-z0-9]([A-Za-z0-9._-]{0,126}[A-Za-z0-9])?$"
_DIST_VERSION = r"^[A-Za-z0-9.+!_-]{1,64}$"


class Project(BaseModel):
    """A project's own dependency files, which the image installs from (`seq.Image.from_project`, or a policy that
    declares no image and whose project has them): each read from the deploy's code bundle. The platform turns them into
    the install when the image builds - for Linux and the worker's card, whatever machine the author wrote them on: the
    lock's exact versions, else the declared ones held to the versions the author's machine has (`pins`), the local
    packages the code imports with their own, less `exclude`, then `extra`.
    """

    model_config = ConfigDict(extra="forbid")

    root: str = Field("", max_length=512, description="The project's folder inside the code bundle ('' its root)")
    lock: str | None = Field(None, min_length=1, max_length=512,
                             description="Its lock file, relative to root: uv.lock, poetry.lock, pdm.lock, Pipfile.lock "
                                         "or a requirements file whose every line pins a version")
    declared: list[str] = Field(default_factory=list, max_length=8,
                                description="Its declared dependency files, relative to root: pyproject.toml, "
                                            "requirements*.txt, setup.cfg, setup.py")
    packages: list[str] = Field(default_factory=list, max_length=64,
                                description="Folders inside the code bundle, each a package of its own (a pyproject.toml "
                                            "or setup.py) the code imports, installed with its dependencies")
    pins: dict[str, str] = Field(default_factory=dict, max_length=4096,
                                 description="The version of each package the author's machine has, which an install "
                                             "from declared ranges keeps")
    exclude: list[str] = Field(default_factory=list, max_length=256, description="Packages left out, by name")
    extra: list[str] = Field(default_factory=list, max_length=64,
                             description="Requirements added after the project's own: 'name==version', or "
                                         "'name @ https://…' for a wheel")

    @field_validator("root")
    @classmethod
    def _root_inside(cls, v: str) -> str:
        return _inside_bundle("root", v) if v else v

    @field_validator("lock")
    @classmethod
    def _lock_inside(cls, v: str | None) -> str | None:
        return _inside_bundle("lock", v) if v is not None else v

    @field_validator("declared", "packages")
    @classmethod
    def _paths_inside(cls, v: list[str]) -> list[str]:
        for p in v:
            if not p or len(p) > 512:
                raise ValueError("a project file or package path is 1 to 512 characters")
            _inside_bundle("path", p)
        return v

    @field_validator("pins")
    @classmethod
    def _pins_well_formed(cls, v: dict[str, str]) -> dict[str, str]:
        import re

        for name, version in v.items():
            if not re.match(_DIST_NAME, name) or not re.match(_DIST_VERSION, version or ""):
                raise ValueError(f"project pin {name!r}=={version!r} is not a package name and a version")
        return v

    @field_validator("exclude")
    @classmethod
    def _names(cls, v: list[str]) -> list[str]:
        import re

        bad = [n for n in v if not re.match(_DIST_NAME, n)]
        if bad:
            raise ValueError(f"project exclude takes package names: {bad[:3]}")
        return v

    @field_validator("extra")
    @classmethod
    def _requirements(cls, v: list[str]) -> list[str]:
        for r in v:
            if not r.strip() or len(r) > 1024 or "\n" in r:
                raise ValueError("a project extra is one requirement of 1 to 1024 characters, on one line")
        return v


class ImageStepProject(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project: Project


ImageStep = (ImageStepUvPip | ImageStepApt | ImageStepEnv | ImageStepRun | ImageStepAddLocal | ImageStepTemplateFiles
             | ImageStepProject)


class ImageSpec(BaseModel):
    """Declarative image, built by the platform. Exactly one of
    `base` (a pullable registry ref) or `dockerfile` (inline Dockerfile source) is set — the Dockerfile
    is its OWN component, never smuggled into the `base` string, so the gateway can tell a
    registry build from a Dockerfile build. `steps` is an ordered list of the step variants above
    (a bare list[dict] is refused), extending whichever base was chosen."""

    model_config = ConfigDict(extra="forbid")

    base: str | None = None
    dockerfile: str | None = None
    steps: list[ImageStep] = Field(default_factory=list)




    python: str | None = Field(default=None, pattern=r"^(3\.(10|11|12|13)|image)$")





    clear_entrypoint: bool | None = None

    @model_validator(mode="after")
    def _base_xor_dockerfile(self) -> "ImageSpec":


        if (self.base is None) == (self.dockerfile is None):
            raise ValueError(
                "ImageSpec needs exactly one of base= (a registry ref) or dockerfile= "
                "(inline Dockerfile source); got "
                + ("both" if self.base is not None else "neither")
            )

        if sum(isinstance(s, ImageStepTemplateFiles) for s in self.steps) > 1:
            raise ValueError("an image takes one template_files step - the files of one template version")
        return self



class VolumeMount(BaseModel):
    """A concrete mount: where the data lives and where it lands in the container. Both required."""

    model_config = ConfigDict(extra="forbid")

    uri: str
    mount: str


class VolumeRef(BaseModel):
    """A volume by its `uri`; a `mount` may pin the container path."""

    model_config = ConfigDict(extra="forbid")

    uri: str
    mount: str | None = None


class Concurrency(BaseModel):
    """How one worker serves robots, every field optional. `gpus_per_replica` cards make one copy (None: every card of
    the worker makes its own copy).

    `sizes` (contract 0.5.31) - from `@seq.concurrent(sizes=[1, 2, 4, 8])` on the policy's infer method - are the batch
    sizes its infer is called with, ascending, the largest the most acts one forward takes (None: one robot a copy,
    each act alone): the sizes its code is built for, which only its author knows - each timed on its sample episode by
    its version's build check, whose timing its workers on that card seat by (one on another card times them beside its
    first robots, a robot a copy until then)
, and a
    batch of some other number of acts split into them - 1 always among them, a lone robot's act being a batch of one.
    A copy seats as many robots
    as the largest size whose batch answers their control loops in time, and its worker holds an early act a little so
    robots fall into one batch.
 The SDK takes `gpus_per_replica` and `replica_start` in
    `@seq.policy(...)`.
    """

    model_config = ConfigDict(extra="forbid")

    sizes: list[int] | None = Field(default=None, min_length=1, max_length=256,
                                    description="The batch sizes infer is called with, ascending; the largest the most")
    gpus_per_replica: int | None = Field(default=None, ge=1, le=256)




    replica_start: Literal["together", "one_by_one"] | None = None

    @field_validator("sizes", mode="before")
    @classmethod
    def _sizes(cls, v: Any) -> Any:
        if v is None or not isinstance(v, list):
            return v
        if any(isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 256 for n in v):
            raise ValueError("each batch size is a whole number from 1 to 256")
        if v != sorted(set(v)):
            raise ValueError("the batch sizes go in ascending order, each once")
        if v and v[0] != 1:
            raise ValueError("the batch sizes begin with 1: a lone robot's act is a batch of one")
        return v






Episodes = Literal["shared", "own"]


def _arm_fields_gone(data):
    """A body that still names a retired arm field (ARM_FIELDS_GONE) is refused saying what took its place, before the
    contract's own refusal of an unknown field, which would not."""
    if isinstance(data, dict):
        gone = [ARM_FIELDS_GONE[k] for k in data if k in ARM_FIELDS_GONE]
        if gone:
            raise ValueError("; ".join(gone))
    return data


def check_arm(arm: Any) -> Any:
    """A policy's arm as written (PolicySpec.arm, DeploymentPolicy.arm), checked before its type is, so a wrong one is
    refused in one error that says what is wrong - not in the errors of both its forms, the first of which, "Input
    should be a valid string" for a list, is all a reader sees: one arm's name, or a list of them, at least 1 and at
    most ARMS_MAX, each named once. A tuple is its list. Words for people alone: nothing checks a robot's arm against
    them."""
    if arm is None:
        return None
    if isinstance(arm, tuple):
        arm = list(arm)
    refs = [arm] if isinstance(arm, str) else arm
    if not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs):
        raise ValueError("arm= is an arm's name, as franka-panda, or a list of them")
    if not refs:
        raise ValueError("arm= is one arm or a list of at least 1 - leave it out to declare none")
    if len(refs) > ARMS_MAX:
        raise ValueError(f"a policy names at most {ARMS_MAX} arms, not {len(refs)}")
    seen: set[str] = set()
    for ref in refs:
        if len(ref) > ARM_REF_MAX or not re.fullmatch(ARM_REF, ref):
            raise ValueError(f"{ref!r} is no arm's name - an arm goes by its name, as franka-panda")
        if ref in seen:
            raise ValueError(f"{ref} is named twice - name each arm once")
        seen.add(ref)
    return arm



MAX_WAIT_FOR_BATCH_IS = ("How long, in seconds, a robot waits for an answer from when it sends its act, so that its act can "
                         "share a batch with other robots' (@seq.concurrent). Set, a copy's robots are seated by this wait; "
                         "unset, by the steps left of the answer a robot plays when it asks for the next")

PERCEPTION_IS = ("Whether the policy is a perception policy: its act function answers what it saw in a frame (depth, a "
                 "class map, masks, boxes, words) with sequence_ai.perception, which its robots' act() reads back - "
                 "never an action chunk")


class PolicySpec(BaseModel):
    """What `@seq.policy(...)` accrues — a policy's complete infra declaration, losslessly. Its inputs and outputs
    are its own (north star 5): the platform hands it what its robot sends, and its robot what it answers.
    """

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _robot_gone(cls, data):
        """The retired `robot`, refused saying what took its place (ARM_FIELDS_GONE)."""
        return _arm_fields_gone(data)

    name: str


    gpu: str = Field(..., description='The one card a worker runs on: "L4", "H100:2" for two of one type, or "cpu"')
    image: ImageSpec

    weights: str | None = Field(None, description="Weights URI: template:// (an official template), hf:// or vol:// "
                                                  "(an uploaded volume); none for a policy without a checkpoint")
    secrets: list[SecretRef] = Field(default_factory=list)



    min_containers: int = 0
    max_gpus: int | None = Field(default=None, ge=1, le=256)
    buffer_containers: int | None = None
    concurrency: Concurrency | None = None


    episodes: Episodes | None = None







    hz: float | None = Field(default=None, gt=0, le=1000)
    action_chunk_valid_len: int | None = Field(default=None, ge=1, le=100_000)
    action_chunk_replan_at: int | None = Field(default=None, ge=1, le=100_000)







    max_wait_for_batch: float | None = Field(default=None, gt=0, le=60, description=MAX_WAIT_FOR_BATCH_IS)





    arm: ArmRef | ArmRefs | None = None



    weights_name: str | None = None
    extra_weights: dict[str, str] | None = None



    planner: PlannerSpec | None = None




    perception: bool | None = Field(default=None, description=PERCEPTION_IS)

    @field_validator("weights")
    @classmethod
    def _weights_scheme(cls, v: str | None) -> str | None:
        return None if v is None else check_weights_uri(v, "weights")

    @field_validator("arm", mode="before")
    @classmethod
    def _arm_checked(cls, v: Any) -> Any:
        return check_arm(v)

    @model_validator(mode="after")
    def _weights_parts(self) -> "PolicySpec":
        if self.weights is None and (self.weights_name or self.extra_weights):
            raise ValueError("weights parts need weights: name the first part's origin too")
        check_weights_parts(self.weights_name, {k: v for k, v in (self.extra_weights or {}).items()})
        for name, uri in (self.extra_weights or {}).items():
            check_weights_uri(uri, f"weights[{name!r}]")
        return self

    @model_validator(mode="after")
    def _plays_what_it_holds(self) -> "PolicySpec":
        check_chunk_lens(self.action_chunk_valid_len, self.action_chunk_replan_at)
        return self

    @model_validator(mode="after")
    def _planner_answers_no_act(self) -> "PolicySpec":


        if self.planner is not None:
            said = [name for name in ("hz", "action_chunk_valid_len", "action_chunk_replan_at", "max_wait_for_batch")
                    if getattr(self, name) is not None]
            said += [f"concurrency.{name}" for name in ("sizes",)
                     if self.concurrency is not None and getattr(self.concurrency, name) is not None]
            if said:
                raise ValueError(f"a planner answers no act, so it declares no {', '.join(said)}")
        return self

    @model_validator(mode="after")
    def _perception_answers_no_chunk(self) -> "PolicySpec":
        check_perception(self.perception, self.action_chunk_valid_len, self.action_chunk_replan_at, self.planner)
        return self


def check_perception(perception: bool | None, valid_len: int | None, replan_at: int | None, planner: Any) -> None:
    """A perception policy answers what it saw, one frame an act: no action chunk to declare the steps of, and no act of
    a planner's."""
    if not perception:
        return
    said = [name for name, value in (("action_chunk_valid_len", valid_len), ("action_chunk_replan_at", replan_at))
            if value is not None]
    if said:
        raise ValueError(f"a perception policy answers what it saw in a frame, no action chunk, so it declares no "
                         f"{', '.join(said)}: hz is the frames a second its robots send, and max_wait_for_batch how "
                         "long a worker holds one frame's act to batch it with other robots'")
    if planner is not None:
        raise ValueError("a planner answers no act, so it is no perception policy")


def check_chunk_lens(valid_len: int | None, replan_at: int | None) -> None:
    """The next answer is needed no later than this one's valid steps run out: action_chunk_replan_at never past
    action_chunk_valid_len."""
    if valid_len is not None and replan_at is not None and replan_at > valid_len:
        raise ValueError(f"action_chunk_replan_at {replan_at} is more than action_chunk_valid_len {valid_len}: the next "
                         "answer is needed no later than the step this one's valid steps run out")







CHUNK_NAMES = {"action_chunk_len": "action_chunk_valid_len", "action_chunk_exec_len": "action_chunk_replan_at"}



WEIGHTS_PART_NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}")
MAX_WEIGHTS_PARTS = 8


def check_weights_uri(v: str, what: str = "weights") -> str:
    """A weights origin the build can provision: an official template://, an hf:// repo or an uploaded vol://
    volume. Any other is refused saying how files of one's own become a volume.
"""

    if v.startswith("template://"):
        from sequence_ai.base.contract.templates import parse_template
        parse_template(v)
        return v

    if v.startswith("vol://"):
        from sequence_ai.base.contract.volumes import parse_vol
        parse_vol(v)
        return v
    if v.startswith("hf://") and len(v) > len("hf://"):
        return v
    raise ValueError(f"{what} must be a template:// official template, an hf:// repo or a vol:// volume: upload files "
                     "of your own once as a volume and use vol://<name>")


def check_weights_parts(weights_name: str | None, extra: dict) -> None:
    """Named weights parts: lowercase names, at most MAX_WEIGHTS_PARTS in all, none twice; extras need a named first part."""
    names = ([weights_name] if weights_name else []) + list(extra)
    for n in names:
        if not isinstance(n, str) or not WEIGHTS_PART_NAME.fullmatch(n):
            raise ValueError(f"a weights part's name is 1-32 lowercase letters, digits, '_' or '-', starting with a "
                             f"letter: {n!r}")
    if extra and not weights_name:
        raise ValueError("extra weights need the first part named too (weights_name)")
    if len(names) != len(set(names)):
        raise ValueError("each weights part needs its own name")
    if len(names) > MAX_WEIGHTS_PARTS:
        raise ValueError(f"at most {MAX_WEIGHTS_PARTS} weights parts")



_MAKE = r"^(?:[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*:)?[A-Za-z_][A-Za-z0-9_]*$"


class PolicyConstructor(BaseModel):
    """How the worker builds a policy's class (`init=`): its own constructor, or the factory
    it names (`make`: a classmethod of it, e.g. LeRobot's `from_pretrained`, or a module's function,
    "package.module:function", whose return is the instance its methods are called on), called with `args` and `kwargs`
    at the replica's cold start, the weights on disk. The values are the user's own, as JSON carries them, but for the forms the worker fills in first (sequence_ai.base.construct.expand): a config file's
    contents, `{"$config": <its path from the class's file>, "$set": {<keys laid over it>}}`, YAML or JSON, and in any
    string `"{weights}"` (the weights directory) or `"{weights.<part>}"` (a named part's).

"""

    model_config = ConfigDict(extra="forbid")

    make: str | None = Field(default=None, max_length=512, pattern=_MAKE,
                             description="a classmethod or staticmethod that returns the instance, or a module's "
                                         "function, 'package.module:function' (contract 0.5.27); None: the class")
    args: list[Any] = Field(default_factory=list, description="positional arguments, in order")
    kwargs: dict[str, Any] = Field(default_factory=dict, description="keyword arguments")



_PLANNER_BINDS = frozenset({SeqFlags.LOAD, SeqFlags.PLAN, SeqFlags.SHUTDOWN, SeqFlags.SAMPLE})


class PolicyRegistration(BaseModel):
    """What the harness loader introspects: the spec, the SeqFlags→method-name bindings, and the
    `handler_ref` it importlib-loads the policy class from. From one of these the loader recovers which
    method is which lifecycle entrypoint (load / infer / on_episode / plan …).

    A class that names its own methods (`constructor` set) is built by its constructor or factory, so it binds no LOAD,
    and its bindings name its own methods: INFER (what answers an act), and as declared OBSERVE (each observation an
    act carries, before INFER is called with none) and ON_EPISODE (as an episode begins and as it ends, its
    episode.phase "start" or "end"); a policy binds no RESET (by_name.RESET_GONE).

    Any policy may bind SAMPLE (contract 0.5.24, `@seq.policy(sample="<method>")`): the method returning one episode's
    calls in order, as a robot makes them - ("observe", x) for its observe(x) and ("act",) for its act(), which carries
    nothing, every input going through observe - what its build check plays as the robot's own calls go, and its worker
    times its infer on (the acts) when no contract says what it reads."""

    model_config = ConfigDict(extra="forbid")

    spec: PolicySpec
    bindings: dict[SeqFlags, str] = Field(..., description="lifecycle flag → method name on the handler")
    handler_ref: str = Field(..., description='"module.path:ClassName" for importlib load')




    plan_every_s: float | None = Field(
        default=None, gt=0, description="Seconds between @seq.plan calls; set iff a PLAN binding exists"
    )

    constructor: PolicyConstructor | None = None

    @model_validator(mode="after")
    def _a_planner_plans(self) -> "PolicyRegistration":





        if self.spec.planner is not None:
            other = sorted(f.name for f in self.bindings if f not in _PLANNER_BINDS)
            if other:
                raise ValueError(f"a planner answers no act: it binds @seq.plan, @seq.shutdown and @seq.sample alone, "
                                 f"not {', '.join(other)}")
            if SeqFlags.PLAN not in self.bindings or self.plan_every_s is None:
                raise ValueError("a planner plans: it binds one @seq.plan(every_s=...)")
        elif (SeqFlags.PLAN in self.bindings) != (self.plan_every_s is not None):
            raise ValueError("a policy's @seq.plan says how often it plans: it binds one @seq.plan(every_s=...)")
        return self

    @model_validator(mode="after")
    def _built_by_its_constructor(self) -> "PolicyRegistration":
        if self.constructor is not None:
            if SeqFlags.LOAD in self.bindings:
                raise ValueError("a policy built by its constructor (constructor) has no @seq.load: its constructor is "
                                 "its load")
            if SeqFlags.INFER not in self.bindings and self.spec.planner is None:

                raise ValueError("a policy built by its constructor (constructor) names the method that answers an act "
                                 "(an INFER binding)")
        return self
