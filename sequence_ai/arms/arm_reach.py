# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
How far an arm's hand gets, by its model file's own kinematics: an arm card's reach_m, as `sequence arm check` reads it.

In one sentence: a URDF or a MuJoCo XML and the joints a card names → the chain of those joints from the arm's base to
its tool centre point (ArmModel, chain) → the hand's position for any joint values (Chain.fk) → the farthest the hand
gets from the first joint's axis, every joint within its limits (reach).

A URDF is read here with numpy alone: its joints' origins and axes are all forward kinematics needs, so the meshes it
names need not be on the machine. A MuJoCo XML is read by `mujoco` itself (its bodies' frames have more ways to be
written than are worth reading twice).
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

__all__ = ["ArmModel", "Chain", "arm_model", "chain", "reach"]


def rpy_to_mat(rpy: Sequence[float]) -> np.ndarray:
    """URDF's roll-pitch-yaw: R = Rz(yaw) Ry(pitch) Rx(roll), the convention the arm card's mount and wrist camera use
    too."""
    r, p, y = (float(a) for a in rpy)
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def rotvec_to_mat(v: Sequence[float]) -> np.ndarray:
    """A rotation vector (its direction the axis, its length the angle in radians) as a rotation matrix (Rodrigues)."""
    v = np.asarray(v, dtype=float)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * (kx @ kx)


def _transform(rot: np.ndarray, pos: Sequence[float]) -> np.ndarray:
    """A 4x4 homogeneous transform from a rotation and a translation."""
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = np.asarray(pos, dtype=float)
    return t


@dataclass
class ArmModel:
    """What the conversion reads of one arm: its model file and how the card names what is in it.

    `kind` is "urdf" or "mjcf"; `joint_names` the file's names for the card's joints, in the card's order (base to
    end); `tcp_link` and `tcp_xyz` the link (URDF) or body (MJCF) the hand's point is on and where on it, in metres;
    `mount_rpy` how far the base is turned for the arm to work toward +x; `limits` each joint's (lower, upper), either
    side None for none (a joint that turns for ever); `home` where a solution starts before the episode has one."""

    path: str
    kind: str
    joint_names: list[str]
    tcp_link: str
    tcp_xyz: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    mount_rpy: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    limits: list[tuple[float | None, float | None]] | None = None
    home: list[float] | None = None


def arm_model(card: dict, model_index: int, path: str) -> ArmModel:
    """One arm's ArmModel from its card and the one of its model files read here (card["models"][model_index],
    found on this machine at `path`): the file's own joint names, hand and mount where it writes them, else the
    card's."""
    entry = card["models"][model_index]
    joints = card["joints"]
    # the file's names for the card's joints, in the card's order; the card's own names where the file writes none
    names = list(entry.get("joint_names") or [j["name"] for j in joints])
    tcp = entry.get("tcp") or card.get("tcp") or {}
    if not tcp.get("link"):
        raise ValueError(f"arm {card.get('id')!r}: neither the arm nor its model file {entry.get('path')!r} says "
                         "where "
                         "its hand is (tcp)")
    mount = entry.get("mount") or card.get("mount") or {}
    return ArmModel(path=path, kind=_kind(entry), joint_names=names, tcp_link=tcp["link"],
                    tcp_xyz=list(tcp.get("xyz") or [0.0, 0.0, 0.0]),
                    mount_rpy=list(mount.get("rpy") or [0.0, 0.0, 0.0]),
                    limits=[(j.get("lower"), j.get("upper")) for j in joints], home=card.get("home"))


def _kind(entry: dict) -> str:
    """A model file's kind as this module reads it: mjcf for a MuJoCo XML however the card spells it, else its own."""
    kind = str(entry.get("kind") or entry.get("family") or "").lower()
    return "mjcf" if kind in ("mjcf", "mujoco", "xml") else kind


class Chain:
    """One arm's hand as a function of its joints: forward kinematics in the arm's base frame, turned by its mount so
    that +x is ahead, within the joints' limits; `turns`, whether each joint turns (else it slides)."""

    def __init__(self, model: ArmModel, fk_base: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
                 turns: Sequence[bool]) -> None:
        self.model = model
        self.n = len(model.joint_names)
        self._fk_base = fk_base
        self.turns = list(turns)
        # the mount turns the base: a point fixed to the base is at R_mount p in the frame where +x is ahead
        self._mount = rpy_to_mat(model.mount_rpy)
        limits = model.limits or [(None, None)] * self.n
        # each joint's limits as numbers, a missing side as no limit at all
        self._lo = np.array([-np.inf if lo is None else float(lo) for lo, _ in limits])
        self._hi = np.array([np.inf if hi is None else float(hi) for _, hi in limits])

    def fk(self, q: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """The hand's position and rotation in the mounted base frame for joints `q` (the card's order)."""
        p, r = self._fk_base(np.asarray(q, dtype=float))
        return self._mount @ p, self._mount @ r


def _urdf_fk(model: ArmModel) -> tuple[Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]], list[bool]]:
    """Forward kinematics read from a URDF, and whether each of the card's joints turns: the joints from its root link
    to the hand's link, each a fixed transform (its origin) then a motion (a turn about its axis, or a slide along it);
    the card's joints must be exactly the moving joints on that path, in the card's order."""
    root = ET.parse(model.path).getroot()
    # each link's joint above it: child link -> joint element
    above = {j.find("child").get("link"): j for j in root.findall("joint")}
    path: list[ET.Element] = []
    link = model.tcp_link
    if link not in above and root.find(f"link[@name='{link}']") is None:
        raise ValueError(f"{model.path}: no link {link!r} for the hand")
    # walk from the hand's link up to the card's first joint - the link it hangs from is the arm's base, as a MuJoCo
    # XML's is the body its first joint's body hangs from - then turn the path around (base first). What is above the
    # base (a mobile base, a lifting torso, a world link) is not the arm's and is never read.
    first = model.joint_names[0] if model.joint_names else None
    while link in above:
        joint = above[link]
        path.append(joint)
        if joint.get("name") == first:
            break
        link = joint.find("parent").get("link")
    else:
        raise ValueError(f"{model.path}: no joint {first!r} between {model.tcp_link!r} and the file's root")
    path.reverse()
    moving = [j for j in path if j.get("type") != "fixed"]
    names = [j.get("name") for j in moving]
    if names != list(model.joint_names):
        raise ValueError(f"{model.path}: the joints from its root to {model.tcp_link!r} are {names}, the arm's are "
                         f"{list(model.joint_names)}")
    steps = []
    for j in path:
        origin = j.find("origin")
        xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
        rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
        axis_el = j.find("axis")
        axis = np.array([float(v) for v in (axis_el.get("xyz") if axis_el is not None else "1 0 0").split()])
        # URDF's default axis is x; a written one is normalised, as a parser must
        axis = axis / np.linalg.norm(axis)
        steps.append((j.get("type"), _transform(rpy_to_mat(rpy), xyz), axis))
    offset = np.append(np.asarray(model.tcp_xyz, dtype=float), 1.0)

    def fk(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The hand in the root link's frame for joints q."""
        t = np.eye(4)
        i = 0
        for kind, origin, axis in steps:
            t = t @ origin
            if kind in ("revolute", "continuous"):
                t = t @ _transform(rotvec_to_mat(axis * q[i]), [0, 0, 0])
                i += 1
            elif kind == "prismatic":
                t = t @ _transform(np.eye(3), axis * q[i])
                i += 1
        return (t @ offset)[:3], t[:3, :3]

    return fk, [j.get("type") in ("revolute", "continuous") for j in moving]


# What a MuJoCo XML holds that forward kinematics does not need and that would make it fail to load where the meshes
# are not on the machine: assets read from files, every geom (they name the meshes), and what may name a geom, an
# actuator or a joint's count of controls (tendons, actuators, sensors, contacts, equality constraints, keyframes).
_MJCF_DROP = ("mesh", "texture", "material", "hfield", "skin", "geom", "tendon", "actuator", "sensor", "contact",
              "equality", "keyframe")


def _mjcf_kinematic_xml(path: str) -> str:
    """A MuJoCo XML with only its bodies, joints, sites and defaults: each <include> put in its place (read relative to
    the file that includes it), everything in _MJCF_DROP taken out, and a floor under every body's mass and inertia,
    so a body left with no geom still compiles. Its kinematics are the file's own."""
    import os

    def inline(node: ET.Element, base: str) -> None:
        """Replace each <include file=...> under node with the included file's children, in its place, recursively."""
        kept: list[ET.Element] = []
        for child in list(node):
            if child.tag == "include":
                inc = os.path.join(base, child.get("file", ""))
                sub = ET.parse(inc).getroot()
                inline(sub, os.path.dirname(inc))
                kept.extend(list(sub))
            else:
                inline(child, base)
                kept.append(child)
        node[:] = kept

    root = ET.parse(path).getroot()
    inline(root, os.path.dirname(os.path.abspath(path)))
    # every element of a dropped kind, wherever it is (a <default>'s <geom> too)
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag in _MJCF_DROP:
                parent.remove(child)
    # an asset section left empty is harmless; a compiler element gets the floors (one is made where there is none)
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(0, compiler)
    compiler.set("boundmass", "1e-6")
    compiler.set("boundinertia", "1e-9")
    # meshes and textures are gone, so their directories no longer matter
    for key in ("meshdir", "texturedir", "assetdir"):
        compiler.attrib.pop(key, None)
    return ET.tostring(root, encoding="unicode")


def _mjcf_fk(model: ArmModel) -> tuple[Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]], list[bool]]:
    """Forward kinematics read from a MuJoCo XML by MuJoCo itself, from its kinematics alone (_mjcf_kinematic_xml, so
    its meshes need not be on the machine): the card's joints set, every other at its rest value, the hand's body read
    relative to the body the first joint hangs from (the arm's base); and whether each of the card's joints turns (a
    hinge) or slides."""
    import mujoco  # a MuJoCo XML's alone, imported here so that a URDF's reach needs no mujoco installed

    m = mujoco.MjModel.from_xml_string(_mjcf_kinematic_xml(model.path))
    d = mujoco.MjData(m)
    try:
        addr = [int(m.jnt_qposadr[m.joint(name).id]) for name in model.joint_names]
        hand = m.body(model.tcp_link).id
    except KeyError as exc:
        raise ValueError(f"{model.path}: {exc}") from None
    # the arm's base: the body the first of its joints hangs from
    base = int(m.body_parentid[m.jnt_bodyid[m.joint(model.joint_names[0]).id]])
    offset = np.asarray(model.tcp_xyz, dtype=float)

    def fk(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The hand in the base body's frame for joints q."""
        d.qpos[:] = m.qpos0
        d.qpos[addr] = q
        mujoco.mj_kinematics(m, d)
        rb, tb = d.xmat[base].reshape(3, 3), d.xpos[base]
        rh, th = d.xmat[hand].reshape(3, 3), d.xpos[hand]
        return rb.T @ (th + rh @ offset - tb), rb.T @ rh

    hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
    return fk, [int(m.jnt_type[m.joint(name).id]) == hinge for name in model.joint_names]


# Where a reach is sought from beside the arm at zero and in the middle of its limits: the best of this many poses
# spread evenly over its limits, and how many of them
_POSES, _BEST = 800, 6


def _primes(n: int) -> list[int]:
    """The first n primes: one a joint, whose van der Corput sequence spreads the poses over that joint's range."""
    found: list[int] = []
    k = 2
    while len(found) < n:
        if all(k % p for p in found):
            found.append(k)
        k += 1
    return found


def _spread(i: int, base: int) -> float:
    """The i-th number of van der Corput's sequence in `base`, which fills 0 to 1 evenly: the same every run."""
    out, part = 0.0, 1.0
    while i > 0:
        part /= base
        out += part * (i % base)
        i //= base
    return out


def reach(arm: Chain) -> float:
    """How far the arm's hand gets from its first joint's axis, every joint within its limits: an arm card's reach_m.

    Found a joint at a time: the others held, a joint's best value is sought on a grid of 33 over its range and closed
    in on between its neighbours, pass after pass over the joints until one betters it by less than a nanometre (12
    passes at most), from the arm at zero, from the middle of its limits and from the best six of 800 poses spread
    evenly over them (van der Corput's sequences, a prime a joint) - the same file always gives the same number. A
    joint moved alone moves the hand on a circle about its axis, or on a line along it, which three of its turns or two
    of its slides give whole: each value tried is read off that, not worked out through the arm again. The first
    joint's axis is read from such a circle; the first joint is taken to turn (a sliding one has no axis to be far
    from). A joint with no limit, or of a turn or more, is sought over one turn, -pi to pi.
    WHY a joint at a time from many poses: each climb ends on the nearest top, and an arm has several - an elbow either
    way, a wrist turned over; random steps from the best ten of 4000 random poses stopped up to 0.2 mm short of the
    farthest, a millimetre short once rounded where the farthest lay just past one."""
    spans = [(-math.pi, math.pi) if not (math.isfinite(lo) and math.isfinite(hi)) or hi - lo >= 2 * math.pi
             else (float(lo), float(hi)) for lo, hi in zip(arm._lo, arm._hi)]

    def hand(q: np.ndarray, k: int, v: float) -> np.ndarray:
        """Where the hand is with joint k at v and the others at q."""
        moved = q.copy()
        moved[k] = v
        return arm.fk(moved)[0]

    def circle(q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The circle the hand draws as joint k alone turns, the others at q: c, a and b, the hand at c + a cos v +
        b sin v with the joint at v - from three of its turns, a third of a turn apart."""
        p0, p1, p2 = (hand(q, k, v) for v in (0.0, 2 * math.pi / 3, 4 * math.pi / 3))
        c = (p0 + p1 + p2) / 3
        return c, p0 - c, (p1 - p2) / math.sqrt(3)

    zero = np.array([min(max(0.0, lo), hi) for lo, hi in spans])
    middle = np.array([(lo + hi) / 2 for lo, hi in spans])
    primes = _primes(arm.n)
    spread = [np.array([lo + (hi - lo) * _spread(i, primes[k]) for k, (lo, hi) in enumerate(spans)])
              for i in range(1, _POSES + 1)]
    # the first joint's axis: the centre of the hand's circle about it and the way the circle faces, from the first pose
    # with the hand off it (a and b are the circle's radius long and square to each other)
    for q in [middle, zero] + spread:
        c, a, b = circle(q, 0)
        facing = np.cross(a, b)
        size = float(np.linalg.norm(facing))
        if size > 1e-12:
            centre, axis = c, facing / size
            break
    else:
        return 0.0                                      # the hand never leaves the first joint's axis

    def off(p: np.ndarray) -> float:
        """How far a point is from the first joint's axis."""
        d = p - centre
        along = float(d @ axis)
        return math.sqrt(max(0.0, float(d @ d) - along * along))

    def moving(q: np.ndarray, k: int) -> Callable[[float], float]:
        """How far the hand is from the first joint's axis with joint k alone at v, the others at q."""
        if arm.turns[k]:
            c, a, b = circle(q, k)
            return lambda v: off(c + a * math.cos(v) + b * math.sin(v))
        p0, p1 = hand(q, k, 0.0), hand(q, k, 1.0)
        return lambda v: off(p0 + (p1 - p0) * v)

    def climb(q: np.ndarray) -> float:
        """The farthest from q a joint at a time: each but the first set to its best value on a grid of 33 over its
        range, closed in on between its neighbours by thirds; pass after pass, until one betters it by less than a
        nanometre (12 at most)."""
        q = q.copy()
        best = off(arm.fk(q)[0])
        for _ in range(12):
            before = best
            for k in range(1, arm.n):
                lo, hi = spans[k]
                at = moving(q, k)
                v = max((lo + (hi - lo) * i / 32 for i in range(33)), key=at)
                low, high = max(lo, v - (hi - lo) / 32), min(hi, v + (hi - lo) / 32)
                for _ in range(40):                     # a third off, on the side of the lower of its two inner points
                    m1, m2 = low + (high - low) / 3, high - (high - low) / 3
                    low, high = (m1, high) if at(m1) < at(m2) else (low, m2)
                q[k] = (low + high) / 2
                best = max(best, at(q[k]))
            if best - before < 1e-9:
                break
        return best

    spread.sort(key=lambda q: off(arm.fk(q)[0]), reverse=True)
    return max(climb(q) for q in [zero, middle] + spread[:_BEST])


def chain(model: ArmModel) -> Chain:
    """The Chain of an ArmModel, read by its file's kind."""
    if model.kind == "urdf":
        return Chain(model, *_urdf_fk(model))
    if model.kind == "mjcf":
        return Chain(model, *_mjcf_fk(model))
    raise ValueError(f"{model.path}: a model file of kind {model.kind!r} is read neither as URDF nor as MuJoCo XML")
