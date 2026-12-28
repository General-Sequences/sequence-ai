# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The shape of each link of a robot, read from the meshes its URDF names: what robot_description says as `shapes`.

In one sentence: a link's collision meshes, or those it is seen by where it has none, each found from the URDF's folder
(_found) → an STL's or an OBJ's vertices, in the link's frame → of each mesh the outermost of them in LOOKS directions
spread evenly over a ball, as whole half millimetres (_piece): a convex hull of the mesh, near enough → link_shapes,
every link whose meshes all read, by its name.

WHY read here: a policy is handed the URDF's text, which names the meshes and holds none; the files are the robot's.
WHY one hull a mesh, and none of what a URDF draws: at 768 poses of 32 arms, held against the meshes' own triangles, no
touch of two links is missed, and links clear of each other are taken to touch in 9% of the poses where none does. Each
mesh cut into several convex pieces, that is 4%; a box or a cylinder round each link, as URDFs often draw them, 22 to
27%, and some touches are missed.
WHY a link is left out whole, and nothing is said, where one of its meshes does not read: half of it would be taken for
all of it, and the robot runs with no shape as it did before it was asked for one.
"""
from __future__ import annotations

import functools
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from .arm_urdf import Geom, Link, Robot

__all__ = ["link_shapes"]

UNIT_M = 0.0005                 # what a point's numbers count, metres
LOOKS = (96, 48)                # the directions a mesh is looked at from; the fewer where that comes to more than MOST
MOST = 6000                     # points of one robot
PIECES = 128                    # of one robot: a policy holds each against each other
FAR_M = 5.0                     # no arm reaches this far from a link: a mesh in millimetres, its scale left out
UP = 5                          # the folders over the URDF's that a package is looked for in
MOST_BYTES = 100 * 2 ** 20      # a larger file would take a small robot's memory: a few times this to read as text
_BINARY = np.dtype([("normal", "<f4", 3), ("at", "<f4", (3, 3)), ("attribute", "<u2")])       # a binary STL's triangle


def link_shapes(robot: Robot, folder: str) -> Dict[str, List[List[int]]]:
    """{a link of `robot`: its pieces}, each piece one of its meshes: [x, y, z, x, ...], points on the mesh in the
    link's frame, whole numbers of UNIT_M. `folder`: the URDF's, which its mesh paths are read from. A link with no
    mesh, or with one that does not read, is not in it; {} where the robot comes to more than MOST points, or PIECES.
    Raises nothing for a mesh."""
    for looks in LOOKS:
        shapes = {}
        for link in robot.links.values():
            pieces = [_read(geom, folder, looks) for geom in _meshes(link)]
            if pieces and all(pieces):
                shapes[link.name] = [list(piece) for piece in pieces]
        sizes = [len(piece) for pieces in shapes.values() for piece in pieces]
        if len(sizes) <= PIECES and sum(sizes) <= 3 * MOST:
            return shapes
    return {}


def _meshes(link: Link) -> List[Geom]:
    return [g for g in link.collisions if g.kind == "mesh"] or [g for g in link.visuals if g.kind == "mesh"]


def _read(geom: Geom, folder: str, looks: int) -> Tuple[int, ...]:
    """A mesh's piece; () where its file is not there or does not read."""
    path = _found(geom.named, folder)
    try:
        about = os.stat(path) if path else None
    except OSError:
        return ()
    return _piece(path, about.st_mtime_ns, about.st_size, geom.scale, geom.origin.tobytes(), looks) if about else ()


def _found(named: str, folder: str) -> Optional[str]:
    """The file a URDF in `folder` names so; None where there is none. A package's folder is known to ROS alone, and a
    URDF is often kept away from it: <package>/<file> is looked for beside the URDF and in each of the UP folders over
    it, and so is <file>, as where the package's files were copied without its folder."""
    if named.startswith("package://"):
        whole, up, tried = named[len("package://"):], os.path.abspath(folder), []
        for _ in range(UP + 1):
            tried += [os.path.join(up, whole), os.path.join(up, whole.partition("/")[2])]
            up = os.path.dirname(up)
    else:
        tried = [os.path.join(folder, named[len("file://"):] if named.startswith("file://") else named)]
    return next((path for path in tried if os.path.isfile(path)), None)


# kept, by the file's time and size: a robot may ask for its description at every frame, and a mesh takes many to read
@functools.lru_cache(maxsize=1024)
def _piece(path: str, mtime_ns: int, size: int, scale: Optional[tuple], origin: bytes, looks: int) -> Tuple[int, ...]:
    """The outermost vertices of the mesh at `path`, `looks` ways, each once: x, y, z, x, ... in whole UNIT_M of its
    link's frame, where `scale` and `origin` (a 4x4's bytes) put it. () where it is no STL or OBJ, has no vertex, or has
    one that is no number or is FAR_M from the link."""
    if size > MOST_BYTES:
        return ()
    placed = np.frombuffer(origin).reshape(4, 4)
    # einsum, never @: numpy hands that to a thread a core, and on a busy computer they wait for each other, a minute
    # an arm
    try:
        with np.errstate(all="ignore"):
            scaled = (_vertices(path) * (scale or (1.0, 1.0, 1.0))).T
            points = np.einsum("ij,jn->in", placed[:3, :3], scaled, order="C") + placed[:3, 3:]
            # asked this way round: a number that is none is under no other
            if not (points.size and np.linalg.norm(points, axis=0).max() < FAR_M):
                return ()
        outer = points[:, sorted({int(np.argmax(np.einsum("i,in->n", look, points))) for look in _spread(looks)})]
        return tuple(np.unique(np.round(outer.T / UNIT_M).astype(int), axis=0).ravel().tolist())
    except Exception:  # noqa: BLE001 - whatever is wrong with the file, its robot starts without this shape of it
        return ()


def _vertices(path: str) -> np.ndarray:
    """The vertices (n x 3) of an STL, binary or text, or of an OBJ, as the file has them; ValueError for any other."""
    kind = os.path.splitext(path)[1].lower()
    if kind not in (".stl", ".obj"):
        raise ValueError(f"{path} is no STL or OBJ")
    with open(path, "rb") as f:
        data = f.read()
    if kind == ".stl" and len(data) == 84 + _BINARY.itemsize * int.from_bytes(data[80:84], "little"):
        # told by its length: a binary STL's first 80 bytes are free, and may say `solid` as a text one's do
        return np.frombuffer(data, _BINARY, offset=84)["at"].reshape(-1, 3).astype(float)
    word = b"vertex" if kind == ".stl" else b"v"
    # a line with fewer than three numbers leaves a group empty, which is no number: the file is refused
    line = re.compile(rb"^[ \t]*" + word + rb"[ \t]+(\S*)[ \t]*(\S*)[ \t]*(\S*)", re.MULTILINE | re.IGNORECASE)
    return np.array(line.findall(data), dtype=float).reshape(-1, 3)


def _spread(count: int) -> np.ndarray:
    """`count` directions spread evenly over a ball (count x 3)."""
    k = np.arange(count) + 0.5
    z, turn = 1.0 - 2.0 * k / count, np.pi * (1.0 + 5.0 ** 0.5) * k
    flat = np.sqrt(1.0 - z * z)
    return np.stack([flat * np.cos(turn), flat * np.sin(turn), z], axis=1)
