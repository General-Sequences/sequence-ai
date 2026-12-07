# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
seq.robot_description: what a robot is, as data an arm puts into its observations - its URDF whole and that file's
sha256, its root link, each joint that moves with its limits, and where its tools are, as the arm's author says them.

In one sentence: an arm's observation(raw) → {..., "robot_description": seq.robot_description(urdf, effectors=...)} →
the policy reads the robot it serves from its episode's first frame, as data - never from an arm handed to it.

WHY in the data: a policy is handed no arm, and one made for several robots learns which it serves the way it learns
anything else of the robot: from what the robot observes.
WHY `effectors` from the author: no URDF says which link is a tool's tip nor which joint opens a gripper - its names
are its author's own - so a policy that grasps is told them.
Neither the SDK nor the platform reads it or checks it against anything: it is the arm's data, for its policy.
"""
from __future__ import annotations

import hashlib
import math
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

__all__ = ["VERSION", "robot_description"]

# The format's version, the first key of every description: what a reader tells this one from a later one by.
VERSION = 1


def _number(value: Any, what: str) -> float:
    """A finite number an author wrote (a gripper's closed or open), as a float; ValueError naming `what` else."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"robot_description: {what} is a finite number, not {value!r}")
    return float(value)


def _effectors(effectors: Optional[Sequence[Mapping[str, Any]]], links: set, moving: set) -> List[Dict[str, Any]]:
    """`effectors` as a description says them - each {"tip", "gripper": {"joint", "closed", "open"} or None} - checked
    against the file: a tip that is no link of it, or a gripper joint that is none of its moving joints, is a ValueError
    naming it, as the arm's author wrote one the file does not have."""
    out: List[Dict[str, Any]] = []
    for at, said in enumerate(effectors or ()):
        if not isinstance(said, Mapping) or set(said) - {"tip", "gripper"} or "tip" not in said:
            raise ValueError(f"robot_description: effectors[{at}] is {{'tip': <link>, 'gripper': {{'joint', 'closed', "
                             f"'open'}} or None}}, not {said!r}")
        tip = said["tip"]
        if tip not in links:
            raise ValueError(f"robot_description: effectors[{at}]'s tip {tip!r} is no link of the URDF")
        grip = said.get("gripper")
        if grip is None:
            out.append({"tip": tip, "gripper": None})
            continue
        if not isinstance(grip, Mapping) or set(grip) != {"joint", "closed", "open"}:
            raise ValueError(f"robot_description: effectors[{at}]'s gripper is {{'joint', 'closed', 'open'}}, not "
                             f"{grip!r}")
        if grip["joint"] not in moving:
            raise ValueError(f"robot_description: effectors[{at}]'s gripper joint {grip['joint']!r} is no moving joint "
                             "of the URDF")
        out.append({"tip": tip, "gripper": {"joint": grip["joint"],
                                            "closed": _number(grip["closed"], f"effectors[{at}].gripper.closed"),
                                            "open": _number(grip["open"], f"effectors[{at}].gripper.open")}})
    return out


def robot_description(urdf_path: Union[str, "os.PathLike[str]"],
                      effectors: Optional[Sequence[Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """The robot whose URDF is at `urdf_path`, as an arm puts it into its observation under "robot_description"
    (format 1): {"version": 1, "urdf": the file's text whole, "urdf_sha256": its bytes' sha256, "root": its root link,
    "joints": each revolute, continuous and prismatic joint in the file's order - {"name", "type", "parent", "child",
    "xyz", "rpy", "axis", "lower", "upper", "velocity", "effort", "mimic": {"joint", "multiplier", "offset"} or None},
    a limit the file does not say None (a continuous joint's lower and upper always) - and "effectors": what
    `effectors` says, each {"tip": a link, "gripper": {"joint": a moving joint, "closed", "open"} or None}, [] where
    none is said}. One arm, two arms, a torso and a head: one description, no part named, no side.

        class MyPanda_user:
            def __init__(self):                    # computed once: the file does not change while the robot runs
                self.description_user = seq.robot_description(
                    pathlib.Path(__file__).with_name("robot.urdf"),
                    effectors=[{"tip": "panda_hand_tcp",
                                "gripper": {"joint": "panda_finger_joint1", "closed": 0.0, "open": 0.04}}])

            def observation(self, raw):
                return {**raw, "robot_description": self.description_user}   # every frame: its episode's first has it

    ValueError for a file that does not read as a URDF, has no one root, or that `effectors` names a link or joint of
    that it lacks. A relative `urdf_path` is read from the working folder, as any path is: an arm names its file from
    its own (`pathlib.Path(__file__).with_name(...)`)."""
    # imported here: arm_urdf needs numpy, which `import seq` never loads
    from sequence_ai.arms.arm_urdf import MOVING, read_urdf

    path = os.fspath(urdf_path)
    with open(path, "rb") as f:
        data = f.read()
    robot = read_urdf(path)
    joints = [j for j in robot.joints.values() if j.kind in MOVING]
    return {
        "version": VERSION,
        "urdf": data.decode("utf-8"),
        "urdf_sha256": hashlib.sha256(data).hexdigest(),
        # Robot.root: ValueError where the file's links have no one root
        "root": robot.root,
        "joints": [{"name": j.name, "type": j.kind, "parent": j.parent, "child": j.child,
                    "xyz": [float(v) for v in j.xyz], "rpy": [float(v) for v in j.rpy],
                    "axis": [float(v) for v in j.axis],
                    # a continuous joint turns without end: no lower, no upper, whatever its <limit> says of them
                    "lower": None if j.kind == "continuous" or j.lower is None else float(j.lower),
                    "upper": None if j.kind == "continuous" or j.upper is None else float(j.upper),
                    "velocity": None if j.velocity is None else float(j.velocity),
                    "effort": None if j.effort is None else float(j.effort),
                    "mimic": None if j.mimic is None else {"joint": j.mimic[0], "multiplier": float(j.mimic[1]),
                                                           "offset": float(j.mimic[2])}}
                   for j in joints],
        "effectors": _effectors(effectors, set(robot.links), {j.name for j in joints}),
    }
