"""
The robot-arm preset — cameras + joints + an instruction in, a chunk of joint or end-effector actions out.

Optional, not the platform's wire. Under custom-io the worker hands a policy's `inputs` to its `infer()` untouched and
returns whatever it answers; this module is the shape OUR templates and benchmarks agree on, kept so they keep
working. A policy uses it by annotating `infer(self, obs: Observation, ...) -> ActionChunk` (the worker then parses
`inputs` into an Observation and serializes the chunk).

`sequence_ai.base.contract` exports these same classes.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ImageFrame(BaseModel):
    """One camera frame at one instant. Repeat a `view` (ordered by timestamp_ms) for a series."""

    model_config = ConfigDict(extra="forbid")

    view: str = Field(..., description="Logical view name, e.g. top / wrist_left / exterior_1. "
                                       "May appear more than once to express a time series")


    data: str = Field(..., description="Base64-encoded image (PNG or JPEG). URLs are not fetched.")
    timestamp_ms: int | None = Field(default=None,
                                     description="Orders multiple frames of a view; array order used when omitted")




    kind: Literal["rgb", "depth"] | None = Field(
        default=None, description="rgb (the default) or depth: a 16-bit PNG of millimetres, 0 where there is no reading")







class Proprioception(BaseModel):
    """Proprioceptive state. Every field is optional: a policy's observation contract (proprio) says which it reads,
    and its worker requires those, each at its length."""

    model_config = ConfigDict(extra="forbid")

    joint_positions: list[float] | None = Field(default=None, description="Joint angles, in radians")
    joint_velocities: list[float] | None = None

    end_effector_pose: list[float] | None = Field(default=None, min_length=7, max_length=7)

    gripper: list[float] | None = None


class Observation(BaseModel):
    """The robot's world at one instant: camera frames + proprioception + a language instruction."""

    model_config = ConfigDict(extra="forbid")



    images: list[ImageFrame] = Field(..., min_length=1, max_length=256)
    proprioception: Proprioception
    instruction: str


    state: dict[str, list[float]] | None = None


class ActionSpace(str, Enum):
    """Must be explicit: the same floats mean opposite things across spaces — executing an absolute
    joint position as a delta flings the arm into its limit stops."""

    JOINT_ABSOLUTE = "joint_absolute"
    JOINT_DELTA = "joint_delta"
    EE_ABSOLUTE = "ee_absolute"
    EE_DELTA = "ee_delta"




    JOINT_VELOCITY = "joint_velocity"


class ActionStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int
    values: list[float]


class ActionChunk(BaseModel):
    """A chunk of actions. `covers_seconds` is what the robot schedules the next request against —
    it must ask again before this much motion finishes playing out."""

    model_config = ConfigDict(extra="forbid")

    steps: list[ActionStep]


    robot: str
    action_space: ActionSpace
    action_dim: int
    control_frequency_hz: float
    covers_seconds: float

    open_loop_horizon: int | None = None

    sustains_seconds: float | None = None


class Camera(BaseModel):
    """One camera view a policy reads: the size its colour frames arrive at. The worker refuses a frame of another size
    (400 invalid_request naming the view, the size it got and the SDK call that fits it) and never resizes one: the
    robot fits its frames before sending - with `sequence_ai.resize_image`, the way `resize` and `filter` say the policy
    was trained."""

    model_config = ConfigDict(extra="forbid")

    width: int = Field(..., gt=0, le=8192)
    height: int = Field(..., gt=0, le=8192)



    depth: bool | None = Field(default=None,
                               description="the view also sends a depth frame (a robot-arm contract's observation)")






    resize: Literal["pad", "stretch"] | None = Field(
        default=None, description='how a frame is fitted to width x height: "pad" (letterbox) or "stretch"')



    filter: Literal["nearest", "box", "bilinear", "hamming", "bicubic", "lanczos"] | None = Field(
        default=None, description="the resampling filter a frame is fitted with (Pillow's names)")




PAYLOAD_HINT = ("fit each camera frame on the robot before sending (sequence_ai.resize_image): a frame at the size a "
                "policy reads is a few kB")
