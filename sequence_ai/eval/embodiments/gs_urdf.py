# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A GS arm URDF read and held to its rules by its fixed names alone: what a benchmark, `seq arm check` and a real robot
need of an arm file, with nothing of how the file was made.

In one sentence: `arm.urdf` (`base`, `joint_1..N`, `link_1..N`, `hand`, `tcp`, `gripper` closed at its lower limit and
open at its upper, `gripper_mimic_k` following it, `wrist_camera`, `meshes/visual/<link>.obj` - one a colour, the second
on `<link>_part_2.obj`, `_part_3` ..., each visual's colour its `<material>` -, `meshes/collision/<link>_collision.stl`
- one a piece it collides with, the second on `<link>_collision_part_2.stl`, `_part_3` ...)
→ `check(path)`: every rule it breaks, one sentence each → `read(path)`: its joints and limits, its gripper's two ends
and followers, its grasp frame on `hand`, its wrist camera, whether it names any mesh (GsArm) → `chain(path)`: its
kinematics as an arm's card says it, each joint placed on the link before it.

WHY meshes are checked only where named: an arm is its kinematics (the text of this file: lengths, turns, axes,
limits) and, for a simulator, its shape (meshes/); a real arm may be said by the first alone and still passes.
WHY colours are the file's <material>s: MuJoCo colours a URDF's mesh by its <material> alone (an OBJ's .mtl it does not
read), and gives a visual with none the colour of the one before it on its link - so a link says each visual's, or none.
WHY a link's collision is a mesh a piece: a simulator collides with each mesh's convex hull, so pieces packed into one
file would be hulled together, filling the room between them.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from sequence_ai.eval.embodiments.arm_urdf import MOVING, Robot, mat_to_rpy, read_urdf

__all__ = ["GsArm", "GsGripper", "chain", "check", "read"]


@dataclass
class GsGripper:
    """A GS arm's gripper: its `gripper` joint's value closed (its lower limit) and open (its upper), and the joints
    that follow it, each (gripper_mimic_k, multiplier, offset): multiplier * gripper + offset."""
    closed: float
    open: float
    mimic: list = field(default_factory=list)


@dataclass
class GsArm:
    """A GS arm URDF's facts by its fixed names: its file, its joints joint_1..N and their (lower, upper) limits, its
    gripper (none where it has no `gripper` joint), its grasp frame in hand's (`tcp`, 4x4: z along the fingers, y the
    way they part), its wrist camera on its link ({link, xyz, rpy}: looking along +x, +z up; none where it has none),
    and whether it names any mesh - False, its kinematics alone (a real arm), which a benchmark that builds a
    simulation refuses."""
    path: str
    joints: list
    limits: list
    gripper: Optional[GsGripper]
    tcp: np.ndarray
    wrist_camera: Optional[dict]
    meshes: bool = True


def _arm_joints(r: Robot) -> list:
    """Its moving joints named joint_k, in k's order."""
    return sorted([j for j in r.joints.values() if j.kind in MOVING and re.fullmatch(r"joint_\d+", j.name)],
                  key=lambda j: int(j.name[6:]))


def check(path: str) -> list:
    """What breaks the GS arm rules in this file, one sentence each; none, an empty list."""
    try:
        r = read_urdf(path)
    except Exception as e:                                   # a file that does not read is one problem to say
        return [f"it does not read as a URDF: {e}"]
    try:
        root = r.root
    except ValueError as e:                                  # its links in more than one tree, or in a loop
        return [f"its links are not one tree: {e}"]
    out = []
    if r.links.get("base") is None or root != "base":
        out.append(f"its root link is {root}, not base")
    named = [j.name for j in r.joints.values() if j.kind not in MOVING
             and re.fullmatch(r"joint_\d+|gripper|gripper_mimic_\d+", j.name)]
    if named:
        out.append(f"{', '.join(named)} named as a moving joint but fixed")
    moving = [j for j in r.joints.values() if j.kind in MOVING]
    arm = _arm_joints(r)
    n = len(arm)
    if n == 0:
        out.append("no joint_1")
    if [j.name for j in arm] != [f"joint_{k}" for k in range(1, n + 1)]:
        out.append(f"its arm joints are {[j.name for j in arm]}, not joint_1 to joint_{n} in order")
    for k, j in enumerate(arm, 1):
        if j.child != f"link_{k}":
            out.append(f"joint_{k} moves {j.child}, not link_{k}")
    others = [j.name for j in moving if j not in arm and j.name != "gripper"
              and not re.fullmatch(r"gripper_mimic_\d+", j.name)]
    if others:
        out.append(f"moving joints with no GS name: {others}")
    if n and "link_1" in r.links and r.links.get(f"link_{n}") is not None:
        along = [j.name for j in r.chain(f"link_{n}") if j.kind in MOVING]
        if along != [f"joint_{k}" for k in range(1, n + 1)]:
            out.append(f"from base to link_{n} the joints are {along}")
    for frame, parent in (("hand", None), ("tcp", "hand")):
        j = r.parent_joint(frame) if frame in r.links else None
        if j is None:
            out.append(f"no {frame} link")
        elif j.kind != "fixed" or (parent and j.parent != parent):
            out.append(f"{frame} is not fixed{' to ' + parent if parent else ''}")
    if "hand" in r.links and n and r.links.get(f"link_{n}") is not None:
        if [j.name for j in r.chain("hand") if j.kind in MOVING][-1:] != [f"joint_{n}"]:
            out.append(f"hand is not on link_{n} through fixed joints alone")
    if "gripper" in r.joints:
        g = r.joints["gripper"]
        if g.kind not in MOVING or g.lower is None or g.upper is None or not g.lower < g.upper:
            out.append("gripper has no lower (closed) below its upper (open)")
        mims = sorted([j for j in moving if re.fullmatch(r"gripper_mimic_\d+", j.name)],
                      key=lambda j: int(j.name[14:]))
        if [j.name for j in mims] != [f"gripper_mimic_{k}" for k in range(1, len(mims) + 1)]:
            out.append(f"its gripper's followers are {[j.name for j in mims]}, not gripper_mimic_1 on in order")
        out += [f"{j.name} follows no gripper" for j in mims if j.mimic is None or j.mimic[0] != "gripper"]
    if "wrist_camera" in r.links and getattr(r.parent_joint("wrist_camera"), "kind", None) != "fixed":
        out.append("wrist_camera is not fixed")
    for j in moving:
        if j.kind != "continuous" and (j.lower is None or j.upper is None or not np.isfinite([j.lower, j.upper]).all()):
            out.append(f"{j.name} has no finite limits")
        if not j.effort or not j.velocity:
            out.append(f"{j.name} has no effort or velocity limit")
    here = os.path.dirname(os.path.abspath(path))
    for link in r.links.values():
        coloured = [g.rgba is not None for g in link.visuals]
        if any(coloured) and not all(coloured):
            out.append(f"{link.name} says the colour (<material>) of some of its visuals and not of others")
        for kind, geoms in (("visual", link.visuals), ("collision", link.collisions)):
            meshes = [g for g in geoms if g.kind == "mesh"]
            # a collision mesh has a name of its own: MuJoCo names a URDF's mesh by its file's name without the ending,
            # and of two by one name takes the first - the collision shape would be the visual one. A link's second mesh
            # on, of either kind, is named as its first and _part_2, _part_3 ...
            first = link.name if kind == "visual" else f"{link.name}_collision"
            names = [first] + [f"{first}_part_{k}" for k in range(2, len(meshes) + 1)]
            then = f" (then {first}_part_2, {first}_part_3 ...)"
            seen = set()
            for g in meshes:
                rel = os.path.relpath(g.filename, here)
                stem, ext = os.path.splitext(os.path.basename(rel))
                if os.path.dirname(rel) != f"meshes/{kind}" or stem not in names:
                    out.append(f"{link.name}'s {kind} mesh is {rel}, not meshes/{kind}/{names[0]}.*{then}")
                elif stem in seen:
                    out.append(f"{link.name} names its {kind} mesh {rel} twice")
                elif ext != {"visual": ".obj", "collision": ".stl"}[kind]:
                    out.append(f"{link.name}'s {kind} mesh is a {ext}, not an {'OBJ' if kind == 'visual' else 'STL'}")
                seen.add(stem)
                if not os.path.exists(g.filename):
                    out.append(f"{rel} is not there")
    return out


def read(path: str) -> GsArm:
    """An arm's facts off its GS arm URDF by the fixed names; a file that breaks a rule is refused, saying which."""
    problems = check(path)
    if problems:
        raise ValueError(f"{path}: {'; '.join(problems)}")
    r = read_urdf(path)
    joints = [j.name for j in _arm_joints(r)]
    gripper = None
    if "gripper" in r.joints:
        g = r.joints["gripper"]
        # its followers: its moving joints named gripper_mimic_k, never a fixed part below one
        mims = sorted([j for j in r.joints.values() if j.kind in MOVING and re.fullmatch(r"gripper_mimic_\d+", j.name)],
                      key=lambda j: int(j.name[14:]))
        gripper = GsGripper(g.lower, g.upper, [(j.name, j.mimic[1], j.mimic[2]) for j in mims])
    cam = None
    if "wrist_camera" in r.links:
        cj = r.parent_joint("wrist_camera")
        cam = {"link": cj.parent, "xyz": [float(v) for v in cj.origin[:3, 3]], "rpy": mat_to_rpy(cj.origin[:3, :3])}
    meshes = any(g.kind == "mesh" for link in r.links.values() for g in link.visuals + link.collisions)
    return GsArm(os.path.abspath(path), joints, [(r.joints[j].lower, r.joints[j].upper) for j in joints], gripper,
                 r.parent_joint("tcp").origin.copy(), cam, meshes)


def _n(v: float) -> float:
    """A number a card writes: to 1e-9, so the same file makes the same card on any machine, never -0.0."""
    return round(float(v), 9) + 0.0


def _origin(t: np.ndarray) -> dict:
    return {"xyz": [_n(v) for v in t[:3, 3]], "rpy": [_n(v) for v in mat_to_rpy(t[:3, :3])]}


def _up(r: Robot, link: str, stop: set) -> tuple:
    """`link`'s frame on the nearest link of `stop` above it, through fixed joints alone: (that link, the 4x4) - or
    where a moving joint comes first, the link it stopped at."""
    t = np.eye(4)
    while link not in stop:
        j = r.parent_joint(link)
        if j is None or j.kind != "fixed":
            break
        t = j.origin @ t
        link = j.parent
    return link, t


def chain(path: str) -> dict:
    """A GS arm's kinematics as its card says it, from a file that passes check(): `joints`, joint_1..N each on the link
    before it (base, then link_1 ...) - its name, its kind (revolute, a continuous one with no limits, or prismatic),
    its limits, its parent and child links, its frame on its parent (any fixed joints between taken into it), its
    axis, a unit vector, and its limits of speed and of force (`velocity`, `effort`) as its <limit> says them -;
    `hand`, its frame on link_N; `tcp`, its frame on hand and its approach, the way its fingers point (its z);
    `wrist_camera`, on the nearest of base, link_k and hand, or none."""
    r = read_urdf(path)
    arm = _arm_joints(r)
    placed, before = [], "base"
    for j in arm:
        _, t = _up(r, j.parent, {before})
        axis = np.asarray(j.axis, dtype=float)
        axis = axis / np.linalg.norm(axis)
        placed.append({"name": j.name, "kind": "prismatic" if j.kind == "prismatic" else "revolute",
                       "lower": None if j.kind == "continuous" else j.lower,
                       "upper": None if j.kind == "continuous" else j.upper,
                       "parent": before, "child": j.child, "origin": _origin(t @ j.origin),
                       "axis": [_n(v) for v in axis],
                       **{k: float(v) for k, v in (("velocity", j.velocity), ("effort", j.effort)) if v is not None}})
        before = j.child
    _, hand = _up(r, "hand", {before})
    tcp = r.parent_joint("tcp").origin
    out = {"joints": placed, "hand": {"link": before, **_origin(hand)},
           "tcp": {"link": "hand", **_origin(tcp), "approach": [_n(v) for v in tcp[:3, 2]]}, "wrist_camera": None}
    if "wrist_camera" in r.links:
        link, t = _up(r, "wrist_camera", {"base", "hand", *(j.child for j in arm)})
        out["wrist_camera"] = {"link": link, **_origin(t)}
    return out
