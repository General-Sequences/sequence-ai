# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
One arm as a URDF in memory, read from its file: its links (their shapes and inertia) and its joints (each one's frame
on its parent link, its axis, its limits, the joint it follows), and the tree they make.

In one sentence: a URDF → links and joints by name → the joints from the root down to any link (Robot.chain), the link
above any link (Robot.parent_joint) - what sequence_ai.arms.check holds an arm's URDF to, and what robot_description
says of it.

WHY numpy and the standard library alone: an arm's kinematics is the text of its file, so it reads on any machine,
whether the meshes it names are there or not.
"""
from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

__all__ = ["MOVING", "Geom", "Inertial", "Joint", "Link", "Robot", "mat_to_rpy", "read_urdf", "rpy_to_mat",
           "transform"]

# The joints that move, as a URDF names their types; every other joint of an arm is fixed.
MOVING = ("revolute", "continuous", "prismatic")


def rpy_to_mat(rpy: Sequence[float]) -> np.ndarray:
    """URDF's roll, pitch and yaw as a rotation matrix: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def mat_to_rpy(m: np.ndarray) -> list:
    """The roll, pitch and yaw of a rotation matrix, as rpy_to_mat takes them (a pitch of ±90° puts all yaw in
    roll)."""
    sp = -float(m[2, 0])
    if abs(sp) > 1 - 1e-12:
        p = math.copysign(math.pi / 2, sp)
        return [math.atan2(-float(m[1, 2]), float(m[1, 1])), p, 0.0]
    return [math.atan2(float(m[2, 1]), float(m[2, 2])), math.asin(sp), math.atan2(float(m[1, 0]), float(m[0, 0]))]


def transform(rot: Optional[np.ndarray] = None, pos: Optional[Sequence[float]] = None) -> np.ndarray:
    """A 4x4 transform of a rotation and a position, each none for none."""
    t = np.eye(4)
    if rot is not None:
        t[:3, :3] = rot
    if pos is not None:
        t[:3, 3] = np.asarray(pos, dtype=float)
    return t


@dataclass
class Geom:
    """One visual or collision shape on a link, placed by `origin` (4x4) in the link's frame. `size` is URDF's: a box's
    full edges, a cylinder's (radius, length), a sphere's (radius,)."""
    kind: str                                  # mesh | box | cylinder | sphere
    origin: np.ndarray
    size: tuple = ()
    filename: Optional[str] = None             # a mesh's file, absolute once read
    scale: Optional[tuple] = None
    rgba: Optional[tuple] = None               # a visual's one colour, as its <material> says it
    named: Optional[str] = None                # a mesh's file as the URDF names it


@dataclass
class Inertial:
    """A link's mass, where its centre of mass is (origin, 4x4) and its inertia (ixx, ixy, ixz, iyy, iyz, izz)."""
    mass: float
    origin: np.ndarray
    inertia: tuple


@dataclass
class Link:
    """One link: its shapes as it is seen and as it collides, and its inertia where its file gives it."""
    name: str
    visuals: list = field(default_factory=list)
    collisions: list = field(default_factory=list)
    inertial: Optional[Inertial] = None


@dataclass
class Joint:
    """One joint: its type, the link it hangs from and the link it moves, its frame on its parent (`origin`, 4x4), its
    axis in that frame, its limits, and the joint it follows (mimic: its name, multiplier, offset) where it follows
    one."""
    name: str
    kind: str                                  # revolute | continuous | prismatic | fixed
    parent: str
    child: str
    origin: np.ndarray
    axis: tuple = (1.0, 0.0, 0.0)
    lower: Optional[float] = None
    upper: Optional[float] = None
    effort: Optional[float] = None
    velocity: Optional[float] = None
    mimic: Optional[tuple] = None
    # its origin's numbers as the file writes them, never worked back from `origin`: what robot_description says, so a
    # pitch of ±90° stays the rpy its author wrote
    xyz: tuple = (0.0, 0.0, 0.0)
    rpy: tuple = (0.0, 0.0, 0.0)


@dataclass
class Robot:
    """An arm's file in memory: its links and joints by name, in the file's order, and what reading it left out."""
    name: str
    links: dict = field(default_factory=dict)
    joints: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)  # what reading it could not keep, one sentence each

    def parent_joint(self, link: str) -> Optional[Joint]:
        """The joint that moves `link`, none for the root."""
        return next((j for j in self.joints.values() if j.child == link), None)

    @property
    def root(self) -> str:
        """The one link no joint moves; ValueError, saying how many, where there is not one."""
        children = {j.child for j in self.joints.values()}
        roots = [n for n in self.links if n not in children]
        if len(roots) != 1:
            raise ValueError(f"{len(roots)} root links ({', '.join(roots[:5])}), where an arm has one")
        return roots[0]

    def chain(self, tip: str) -> list:
        """The joints from the root down to the link `tip`, the root's first."""
        out, link, seen = [], tip, set()
        while (j := self.parent_joint(link)) is not None and link not in seen:
            seen.add(link)
            out.append(j)
            link = j.parent
        return out[::-1]


def _floats(text: Optional[str], n: int, default: float = 0.0) -> list:
    if not text:
        return [default] * n
    vals = [float(v) for v in text.split()]
    if len(vals) != n:
        raise ValueError(f"{text!r}: {len(vals)} numbers where {n} are wanted")
    return vals


def _origin_numbers(el: Optional[ET.Element]) -> tuple:
    """(xyz, rpy) of an element's <origin> as its file writes them, each three floats; none written, zeros."""
    o = el.find("origin") if el is not None else None
    if o is None:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    return tuple(_floats(o.get("xyz"), 3)), tuple(_floats(o.get("rpy"), 3))


def _read_origin(el: Optional[ET.Element]) -> np.ndarray:
    xyz, rpy = _origin_numbers(el)
    return transform(rpy_to_mat(rpy), xyz)


def _mesh_path(filename: str, base_dir: str) -> str:
    """A URDF's mesh path made absolute: `package://<pkg>/rest` looked for under base_dir and its parents by the
    package's name, a relative path read from base_dir."""
    if filename.startswith("file://"):
        filename = filename[len("file://"):]
    if filename.startswith("package://"):
        rest = filename[len("package://"):]
        pkg, _, tail = rest.partition("/")
        d = os.path.abspath(base_dir)
        while True:
            if os.path.basename(d) == pkg:
                return os.path.join(d, tail)
            if os.path.isdir(os.path.join(d, pkg)):
                return os.path.join(d, pkg, tail)
            up = os.path.dirname(d)
            if up == d:
                return os.path.join(os.path.abspath(base_dir), rest)
            d = up
    return filename if os.path.isabs(filename) else os.path.normpath(os.path.join(base_dir, filename))


def _number(el: Optional[ET.Element], key: str) -> Optional[float]:
    return float(el.get(key)) if el is not None and el.get(key) is not None else None


def _colour(visual: ET.Element, named: dict) -> Optional[tuple]:
    """A visual's one colour: its material's, or the one that material's name has at the top of the file (`named`);
    none where it has no material, or one with a picture."""
    own = visual.find("material")
    for material in (own, named.get(own.get("name")) if own is not None else None):
        if material is not None and material.find("texture") is not None:
            return None
        if material is not None and material.find("color") is not None:
            return tuple(_floats(material.find("color").get("rgba"), 4))
    return None


def read_urdf(path: str) -> Robot:
    """A URDF file as a Robot, its mesh paths made absolute from the file's own folder."""
    root = ET.parse(path).getroot()
    base_dir = os.path.dirname(os.path.abspath(path))
    robot = Robot(name=root.get("name", os.path.splitext(os.path.basename(path))[0]))
    named = {m.get("name"): m for m in root.findall("material")}
    for el in root.findall("link"):
        link = Link(el.get("name"))
        ine = el.find("inertial")
        if ine is not None and ine.find("mass") is not None:
            i = ine.find("inertia")
            vals = tuple(float(i.get(k, 0.0)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")) if i is not None \
                else (0.0,) * 6
            link.inertial = Inertial(float(ine.find("mass").get("value")), _read_origin(ine), vals)
        for tag, out in (("visual", link.visuals), ("collision", link.collisions)):
            for g in el.findall(tag):
                geo = g.find("geometry")
                if geo is None or len(geo) == 0:
                    continue
                shape = geo[0]
                origin = _read_origin(g)
                if shape.tag == "mesh":
                    scale = tuple(_floats(shape.get("scale"), 3, 1.0)) if shape.get("scale") else None
                    file = shape.get("filename")
                    made = Geom("mesh", origin, filename=_mesh_path(file, base_dir), scale=scale, named=file)
                elif shape.tag == "box":
                    made = Geom("box", origin, tuple(_floats(shape.get("size"), 3)))
                elif shape.tag == "cylinder":
                    made = Geom("cylinder", origin, (float(shape.get("radius")), float(shape.get("length"))))
                elif shape.tag == "sphere":
                    made = Geom("sphere", origin, (float(shape.get("radius")),))
                else:
                    robot.notes.append(f"{link.name}: a {tag} {shape.tag} is no URDF shape this reads - left out")
                    continue
                if tag == "visual":
                    made.rgba = _colour(g, named)
                out.append(made)
        robot.links[link.name] = link
    for el in root.findall("joint"):
        kind = el.get("type")
        if kind not in MOVING + ("fixed",):
            raise ValueError(f"{path}: joint {el.get('name')} is {kind}, where an arm's are revolute, continuous, "
                             "prismatic or fixed")
        lim, mim, axis = el.find("limit"), el.find("mimic"), el.find("axis")
        xyz, rpy = _origin_numbers(el)
        robot.joints[el.get("name")] = Joint(
            name=el.get("name"), kind=kind, parent=el.find("parent").get("link"), child=el.find("child").get("link"),
            origin=_read_origin(el), axis=tuple(_floats(axis.get("xyz"), 3)) if axis is not None else (1.0, 0.0, 0.0),
            xyz=xyz, rpy=rpy,
            lower=_number(lim, "lower"), upper=_number(lim, "upper"), effort=_number(lim, "effort"),
            velocity=_number(lim, "velocity"),
            mimic=(mim.get("joint"), float(mim.get("multiplier", 1.0)), float(mim.get("offset", 0.0)))
            if mim is not None else None)
    return robot
