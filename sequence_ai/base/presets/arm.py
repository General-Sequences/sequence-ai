"""
The arm preset: an arm as one entity - its card - from which a benchmark builds the arm a policy was made for, so the
policy runs there on its own arm, observing and answering as that arm does in that benchmark. Nothing converts one arm
into another, and the contract names no shape of an observation or a kind of action: those are the benchmark's own.

In one sentence: an arm card (`ArmCard`, a JSON a kind of arm - its joints root to tip with their limits, its gripper,
its tool centre point, its reach, its model files a simulator family each, where they came from) → a policy says which
arm it was made for (PolicySpec.arm) → an eval hands that arm to the benchmark, or the one it names (EvalRequest.arm),
and the benchmark builds it → the policy is sent that arm's observations there and answers in its actions, as the
benchmark's own code has them.









An arm is two layers: its kinematics - every joint placed in its chain, its hand, its tool centre point, its wrist
camera -, which its card carries whole, so a real robot, an inverse-kinematics solver and the platform work the arm out
from its card alone; and its shape - the meshes its model file names -, which only a benchmark that builds a simulation
needs, and whose having the card says (meshes).


Like the robot-arm preset, it is a preset: the core contract carries an arm only as an id (ARM_ID) and requires nothing
of an arm (tests/test_core_has_no_robot_semantics.py).
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sequence_ai.base.contract.policy import ARM_ID

__all__ = ["CAMERAS", "CARD_VERSION", "FAMILIES", "ArmCard", "ArmGripper", "ArmGripperFile", "ArmHand", "ArmJoint",
           "ArmModelFile", "ArmMount", "ArmOrigin", "ArmPair", "ArmTcp", "ArmWristCamera", "card_sha256"]




CAMERAS = ("wrist", "front", "left", "right", "top", "back", "left_wrist", "right_wrist")


FAMILIES = ("mujoco", "urdf", "usd")

CARD_VERSION = 1

_NAME = Field(min_length=1, max_length=80)
_SHA256 = r"^[0-9a-f]{64}$"



_CARD_ID = r"^[a-z0-9][a-z0-9-]{1,39}(\+[a-z0-9][a-z0-9-]{1,39})?$"


def _unit(v: tuple[float, float, float], what: str) -> None:
    """Refuses a vector that is no direction, saying how long it is."""
    length = math.sqrt(sum(c * c for c in v))
    if abs(length - 1.0) > 1e-3:
        raise ValueError(f"{what} is a direction, a unit vector; ({', '.join(f'{c:g}' for c in v)}) is {length:.4f} long")







class ArmOrigin(BaseModel):
    """A frame's place on the frame it hangs from: its offset in metres, and its turn in radians - roll, pitch and yaw
    as URDF's rpy, R = Rz(yaw)·Ry(pitch)·Rx(roll)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)


class ArmJoint(BaseModel):
    """One joint, root to tip in the card's order: radians for a revolute joint, metres for a prismatic one. A joint that
    turns without end has no limits (both None), as four of the Kinova Gen3's do.

    Its place in the arm's chain (contract 0.5.60): the link it hangs from (`parent`) and the link it moves (`child`),
    its frame on its parent link (`origin`, any fixed joints between the two taken into it) and the axis it turns about
    or slides along, a unit vector in its own frame - said together, or not at all where the card was made without
    them."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str = _NAME
    kind: Literal["revolute", "prismatic"]
    lower: float | None = None
    upper: float | None = None
    parent: str | None = Field(default=None, min_length=1, max_length=80)
    child: str | None = Field(default=None, min_length=1, max_length=80)
    origin: ArmOrigin | None = None
    axis: tuple[float, float, float] | None = None




    velocity: float | None = Field(default=None, ge=0)
    effort: float | None = Field(default=None, ge=0)

    @property
    def placed(self) -> bool:
        """Whether it says its place in the arm's chain."""
        return self.parent is not None

    @model_validator(mode="after")
    def _limits(self) -> "ArmJoint":
        if (self.lower is None) != (self.upper is None):
            raise ValueError(f"joint {self.name}: give both limits, or neither for a joint that turns without end")
        if self.lower is not None and self.lower >= self.upper:
            raise ValueError(f"joint {self.name}: its lower limit is below its upper one")
        place = (self.parent, self.child, self.origin, self.axis)
        if any(v is None for v in place) and any(v is not None for v in place):
            raise ValueError(f"joint {self.name}: its place in the arm's chain is its parent, child, origin and axis, all "
                             "or none")
        if self.axis is not None:
            _unit(self.axis, f"joint {self.name}'s axis")
        return self


class ArmGripper(BaseModel):
    """The gripper the arm carries, a part of the card of its own: many model files hold none - no robosuite arm's
    does - so the card names the one mounted. `drive` is the one joint that drives it - a linkage gripper's other joints
    follow it - and `closed` / `open` that joint's value at each end, in its own unit; the standard gripper value 0 is
    `closed`, 1 is `open`. A suction cup and no gripper have no joint. An arm with no model file - a real arm alone,
    whose own code turns its gripper to and from 0..1 - may say its kind alone.
"""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: str = Field(min_length=1, max_length=40, pattern=ARM_ID)
    kind: Literal["two-finger", "three-finger", "one-jaw", "linkage", "suction", "none"]
    drive: str | None = Field(default=None, min_length=1, max_length=80)
    closed: float | None = None
    open: float | None = None

    @property
    def driven(self) -> bool:
        return self.kind in ("two-finger", "three-finger", "one-jaw", "linkage")

    @model_validator(mode="after")
    def _drive(self) -> "ArmGripper":
        driven = self.driven
        said = (self.drive, self.closed, self.open)
        if driven and any(v is not None for v in said) and None in said:
            raise ValueError(f"gripper {self.id}: a {self.kind} gripper names its drive joint and its closed and open values")
        if not driven and any(v is not None for v in said):
            raise ValueError(f"gripper {self.id}: a {self.kind} gripper has no drive joint")
        if driven and self.closed is not None and self.closed == self.open:
            raise ValueError(f"gripper {self.id}: closed and open are the same value")
        return self


class ArmTcp(BaseModel):
    """The tool centre point: a link of the model and the offset from it, in metres, and which way its fingers point.
    The platform's own arms' are checked by hand; a user's is read from the model file, or said with tcp=.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    link: str = _NAME
    xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)


    rpy: tuple[float, float, float] | None = None



    approach: tuple[float, float, float] | None = None

    @field_validator("approach")
    @classmethod
    def _approach(cls, v: tuple[float, float, float] | None) -> tuple[float, float, float] | None:
        if v is not None:
            _unit(v, "approach - (0, 0, 1) for fingers along the link's +z -")
        return v


class ArmWristCamera(BaseModel):
    """Where the wrist camera rides: a link of the model file (a URDF link, an MJCF body), the camera's offset from it in
    metres, and its turn in radians - roll, pitch and yaw as URDF's rpy, R = Rz(yaw)·Ry(pitch)·Rx(roll) - the camera
    looking along its own +x, its +y to the left and +z up. A model file's own camera is written the same way: the link
    it rides on and its place there, an MJCF camera's turn as MuJoCo's (which looks along the camera's -z, +y up) times
    [[0, -1, 0], [0, 0, 1], [-1, 0, 0]]. A benchmark mounts its own wrist camera there, as the arm's author placed it.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    link: str = _NAME
    xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)


class ArmHand(BaseModel):
    """Where the hand is - the flange a gripper is mounted on, the frame its tool centre point is placed from (contract
    0.5.60): the arm's last link, the one its last joint moves, and the hand's offset and turn on it, as a wrist
    camera's - any fixed joints between taken into them.
"""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    link: str = _NAME
    xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)


class ArmMount(BaseModel):
    """How the arm's base is turned so that the arm faces its work along +x: roll, pitch and yaw in radians, as a wrist
    camera's. Without it the model's own +x faces the work, as ROS's convention has it; an arm whose base frame does not
    - a UR's - says its turn here, and a benchmark turns the base by it before it turns it to face its own table.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)


class ArmGripperFile(BaseModel):
    """The gripper's own model file, where it is not in the arm's - every robosuite arm's gripper is a file of its own -
    from where it came, so the cards' check reads it as it reads the arm's."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    path: str = Field(min_length=1, max_length=300)
    repo: str | None = Field(default=None, max_length=300)
    commit: str | None = Field(default=None, max_length=80)
    licence: str | None = Field(default=None, max_length=80)
    sha256: str | None = Field(default=None, pattern=_SHA256)


class ArmModelFile(BaseModel):
    """One model file of the arm, for one simulator family: the same arm's MJCF and its URDF are two files of one card,
    and two arms of one name - the 7 kg and the 14 kg IIWA - are two cards. Only the model's text is the platform's; its
    meshes are fetched by `repo` and `commit` when an image is built; a file inside an archive is written
    "<archive>!/<path in it>". A pair in one file says which joints and links are each side's by their prefix.

    The card's joints - root to tip, in its order -, its gripper's drive joint, its tool centre point, its wrist camera
    and its mount are in this file's names and frames; a file whose names or frames are not the card's says its own
    here, each it differs in.
"""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    kind: Literal["mjcf", "urdf", "usd"]
    family: Literal["mujoco", "urdf", "usd"]
    path: str = Field(min_length=1, max_length=300)
    repo: str | None = Field(default=None, max_length=300)
    commit: str | None = Field(default=None, max_length=80)
    licence: str | None = Field(default=None, max_length=80)
    sha256: str | None = Field(default=None, pattern=_SHA256)
    left_prefix: str | None = Field(default=None, max_length=80)
    right_prefix: str | None = Field(default=None, max_length=80)

    gripper: ArmGripperFile | None = None

    joint_names: list[str] | None = Field(default=None, max_length=64)


    gripper_drive: str | None = Field(default=None, min_length=1, max_length=80)
    gripper_closed: float | None = None
    gripper_open: float | None = None

    tcp: ArmTcp | None = None
    wrist_camera: ArmWristCamera | None = None
    mount: ArmMount | None = None


class ArmPair(BaseModel):
    """Two arms as one: the cards of its left and right arms, and how far apart their bases stand. An arm named
    "franka-fr3:2" is one of the same arm twice, the benchmark's own spacing between them.
"""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    left: str = Field(pattern=ARM_ID)
    right: str = Field(pattern=ARM_ID)
    spacing_m: float | None = Field(default=None, gt=0, le=5)


class ArmCard(BaseModel):
    """A kind of arm. One arm: its joints root to tip, its gripper, its tool centre point, its reach. A pair (`arms` 2):
    its two sides' cards, by `pair`, and no joints of its own. An arm with no model file runs only on a real robot, for
    the policies made for it, and may leave its joints unnamed; one with a model file says all of it, so a benchmark can
    build it."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    card: Literal[1] = CARD_VERSION


    id: str = Field(pattern=_CARD_ID)
    name: str = _NAME
    maker: str | None = Field(default=None, max_length=80)
    arms: Literal[1, 2] = 1
    dof: int | None = Field(default=None, ge=1, le=64)
    joints: list[ArmJoint] | None = Field(default=None, max_length=64)
    gripper: ArmGripper | None = None

    hand: ArmHand | None = None
    tcp: ArmTcp | None = None


    wrist_camera: ArmWristCamera | None = None
    mount: ArmMount | None = None



    reach_m: float | None = Field(default=None, gt=0, le=5)



    home: list[float] | None = Field(default=None, max_length=64)
    models: list[ArmModelFile] = Field(default_factory=list, max_length=len(FAMILIES))
    pair: ArmPair | None = None



    meshes: bool | None = None
    hints: list[str] = Field(default_factory=list, max_length=32)
    sha256: str | None = Field(default=None, pattern=_SHA256)

    @model_validator(mode="after")
    def _whole(self) -> "ArmCard":
        if "+" in self.id and (self.arms != 2 or self.pair is None
                               or f"{self.pair.left}+{self.pair.right}" != self.id):
            raise ValueError(f"{self.id}: a pair made of two arms is named by its two sides, <left>+<right>, its pair "
                             "those two")
        if len({m.family for m in self.models}) != len(self.models):
            raise ValueError(f"{self.id}: one model file a simulator family")
        if self.arms == 2:
            if self.pair is None:
                raise ValueError(f"{self.id}: a pair names its two arms (pair)")
            if any(v is not None for v in (self.joints, self.gripper, self.hand, self.tcp, self.home, self.wrist_camera,
                                           self.mount)):
                raise ValueError(f"{self.id}: a pair's joints, gripper, hand, tool centre point, home, wrist camera and "
                                 "mount are its two arms' cards'")
            if any(v is not None for m in self.models
                   for v in (m.joint_names, m.gripper_drive, m.tcp, m.wrist_camera, m.mount)):
                raise ValueError(f"{self.id}: a pair's file names each side's joints and links by its prefix and the side's "
                                 "card, and says none of its own")
            return self
        if self.pair is not None:
            raise ValueError(f"{self.id}: one arm has no pair (arms is 1)")
        if self.dof is None:
            raise ValueError(f"{self.id}: an arm says how many joints it has (dof)")
        if self.joints is not None and len(self.joints) != self.dof:
            raise ValueError(f"{self.id}: dof is {self.dof} and it lists {len(self.joints)} joints")
        self._chain()
        for m in self.models:
            if m.joint_names is not None and len(m.joint_names) != self.dof:
                raise ValueError(f"{self.id}: {m.path} names {len(m.joint_names)} joints for {self.dof}")
            if (m.gripper_drive, m.gripper_closed, m.gripper_open) != (None, None, None) and not (
                    self.gripper is not None and self.gripper.driven):
                raise ValueError(f"{self.id}: {m.path} names a drive joint of a gripper that has none")
            if (m.gripper_closed is None) != (m.gripper_open is None) or (
                    m.gripper_closed is not None and m.gripper_closed == m.gripper_open):
                raise ValueError(f"{self.id}: {m.path} gives its gripper's closed and open values both, and apart")
        if self.home is not None:
            if len(self.home) != self.dof:
                raise ValueError(f"{self.id}: home gives {len(self.home)} values for {self.dof} joints")
            for j, v in zip(self.joints or [], self.home):
                if j.lower is not None and not j.lower <= v <= j.upper:
                    raise ValueError(f"{self.id}: home puts joint {j.name} at {v}, outside its limits")
        no_tcp = self.tcp is None and any(m.tcp is None for m in self.models)
        if self.models and (self.joints is None or self.gripper is None or no_tcp or self.reach_m is None):
            raise ValueError(f"{self.id}: an arm with a model file says its joints, gripper, tool centre point and reach")
        g = self.gripper
        if self.models and g is not None and g.driven and None in (g.drive, g.closed, g.open):
            raise ValueError(f"gripper {g.id}: a {g.kind} gripper of an arm with a model file names its drive joint and "
                             "its closed and open values")
        return self

    def _chain(self) -> None:
        """Its joints are one chain, root to tip, where they say their places: each placed or none, each hanging from the
        link the one before it moves, and its hand on the last one's."""
        placed = [j.placed for j in self.joints or []]
        if not any(placed):
            return
        if not all(placed):
            raise ValueError(f"{self.id}: its joints say each joint's place in its chain, or none's")
        for before, joint in zip(self.joints, self.joints[1:]):
            if joint.parent != before.child:
                raise ValueError(f"{self.id}: {joint.name} hangs from {joint.parent}, and the joint before it moves "
                                 f"{before.child} - a card's joints are one chain, root to tip")
        if self.hand is not None and self.hand.link != self.joints[-1].child:
            raise ValueError(f"{self.id}: its hand rides on {self.hand.link}, and its last joint moves "
                             f"{self.joints[-1].child}")


def card_sha256(card: dict) -> str:
    """A card's sha256: of its JSON without the `sha256` key itself, keys sorted, no spaces - the same bytes wherever it
    is worked out (the cards' check script, the gateway, `seq arm check`)."""
    body = {k: v for k, v in card.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
