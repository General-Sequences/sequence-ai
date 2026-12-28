# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
sequence_ai.robot_description: what a robot is, as data an arm puts into its observations - its URDF whole and that
file's sha256, its root link, each joint that moves with its limits, where its tools are, the shape of each of its links
(sequence_ai.arms.shapes), and how each of its cameras sees, as the arm's author says them.

In one sentence: an arm's observation(raw) → {..., "robot_description": sequence_ai.robot_description(urdf,
effectors=..., cameras=...)} → the policy reads the robot it serves from its episode's first frame, as data - never from
an arm handed to it.

WHY in the data: a policy is handed no arm, and one made for several robots learns which it serves the way it learns
anything else of the robot: from what the robot observes.
WHY `effectors` from the author: no URDF says which link is a tool's tip nor which joint opens a gripper - its names
are its author's own - so a policy that grasps is told them.
WHY `cameras` from the author, each number refused where it is missing: a camera's focal lengths and centre, and where
its lens is on the robot, are measured on the robot - no URDF and no picture says them - and a policy that turns a pixel
and its depth into a point of the robot's (or a point into a pixel) is only as right as they are. None is guessed or
defaulted, and intrinsics are never scaled to another picture size: a wrong one would put every point elsewhere, with no
error.
The SDK writes it and reads it no more: it is the arm's data, for its policy - the platform's own robot-use agents
are policies too, and hold an episode's first frame to it (its pictures at each camera's size, its depth only of a
camera it calibrates), and take a camera only named by where it is: wrist, front, left, right, top, back,
left_wrist or right_wrist.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import math
import numbers
import os
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Union

__all__ = ["VERSION", "VERSION_CAMERAS", "robot_description"]

_KNOWN: "contextvars.ContextVar[bool]" = contextvars.ContextVar("known", default=False)


@contextlib.contextmanager
def shapes_known(known: bool = True) -> "Iterator[None]":
    """A robot_description made meanwhile says no shapes: of one of the platform's own arms, whose agents have them. The
    meshes of some come to 40 MB, which takes a small robot's computer seconds to read."""
    was = _KNOWN.set(known)
    try:
        yield
    finally:
        _KNOWN.reset(was)

# The format's version, the first key of every description: what a reader tells one format from another by. Format 2 is
# format 1 with `cameras`, written only where cameras are given, so a description without them is the bytes it was.
VERSION = 1
VERSION_CAMERAS = 2
# How far a mount's quaternion may be from length 1 and still be one, rounded by its author: [0.71, 0, 0, 0.71] is
# 1.004. A turn written as four other numbers (roll, pitch, yaw and a zero) is farther, and refused.
QUAT_SLACK = 0.01
# A camera's keys, each one its author measures on the robot, with what is missing said and how it is measured
_CAMERA_KEYS = ("size", "intrinsics", "mount")
_MISSING = {
    "size": "[width, height] in pixels of the picture the robot sends for it, after any rotate",
    "intrinsics": "its focal lengths and centre in pixels at its size, {{\"fx\", \"fy\", \"cx\", \"cy\"}}, from the "
                  "camera's own calibration (a RealSense: its color stream's get_intrinsics(); ROS: camera_info K; or "
                  "cv2.calibrateCamera on a checkerboard)",
    "mount": "the link of the URDF it is fixed to ({root!r} for a camera that stays put, the link it is screwed to for "
             "one on an arm) and where its lens is on that link, {{\"link\", \"pos\": [x, y, z] meters, \"quat_wxyz\": "
             "[w, x, y, z] - the camera's axes, x right, y down, z out of the lens, in the link's}}, from a hand-eye "
             "calibration (cv2.calibrateHandEye) or the mount's drawing",
}


def _number(value: Any, what: str) -> float:
    """A finite number an author wrote (a gripper's closed or open, a camera's focal length), as a float - numpy's
    too; ValueError naming `what` else."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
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


def _listed(value: Any) -> Any:
    """A numpy array an author passed - a quaternion off scipy, a size off a picture's shape - as the list it holds;
    anything else as it is."""
    return value.tolist() if hasattr(value, "tolist") and getattr(value, "ndim", 0) == 1 else value


def _numbers(value: Any, count: int, what: str, form: str) -> List[float]:
    """`count` finite numbers an author wrote, as floats; ValueError saying `what` is `form` else."""
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Sequence) or len(value) != count or \
            any(isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(v) for v in value):
        raise ValueError(f"robot_description: {what} is {form}, not {value!r}")
    return [float(v) for v in value]


def _keys(said: Mapping, keys: tuple, at: str, what: str, why_not: str) -> None:
    """`said` has exactly `keys`: else the first one missing is named, or the ones it should not have."""
    for key in keys:
        if key not in said:
            raise ValueError(f"robot_description: {at} has no {key} - {', '.join(keys)} are {what}")
    extra = sorted(str(key) for key in set(said) - set(keys))
    if extra:
        raise ValueError(f"robot_description: {at} takes {', '.join(keys)} alone, not {', '.join(extra)} - {why_not}")


def _camera(name: str, said: Any, links: set, root: str) -> Dict[str, Any]:
    """One camera as a description says it - {"size": [width, height], "intrinsics": {"fx", "fy", "cx", "cy"}, "mount":
    {"link", "pos", "quat_wxyz"}} - each number its author's, checked: none missing, a size of whole pixels, focal
    lengths over 0 and a centre on the picture, a link of the file, a quaternion of length 1 (made exactly 1)."""
    at = f"cameras[{name!r}]"
    if not isinstance(said, Mapping):
        raise ValueError(f"robot_description: {at} is {{\"size\", \"intrinsics\", \"mount\"}}, not {said!r}")
    for key in _CAMERA_KEYS:
        if key not in said:
            raise ValueError(f"robot_description: {at} has no {key} - {_MISSING[key].format(root=root)}")
    _keys(said, _CAMERA_KEYS, at, "its picture's size, its pinhole and where it is mounted",
          "a picture is undistorted before it is sent (cv2.undistort), as no distortion is said")
    size = _listed(said["size"])
    if isinstance(size, (str, bytes, Mapping)) or not isinstance(size, Sequence) or len(size) != 2 or \
            any(isinstance(v, bool) or not isinstance(v, numbers.Integral) or v <= 0 for v in size):
        raise ValueError(f"robot_description: {at}.size is [width, height], two whole numbers of pixels, not {size!r}")
    width, height = int(size[0]), int(size[1])
    pinhole = said["intrinsics"]
    if not isinstance(pinhole, Mapping):
        raise ValueError(f"robot_description: {at}.intrinsics is {{\"fx\", \"fy\", \"cx\", \"cy\"}} of an "
                         f"undistorted picture, not {pinhole!r} - a picture is undistorted before it is sent "
                         "(cv2.undistort), as no distortion is said")
    _keys(pinhole, ("fx", "fy", "cx", "cy"), f"{at}.intrinsics", "its focal lengths and centre in pixels at its size",
          "a picture is undistorted before it is sent (cv2.undistort), as no distortion is said")
    for key in ("fx", "fy"):
        if isinstance(pinhole[key], bool) or not isinstance(pinhole[key], numbers.Real) or \
                not math.isfinite(pinhole[key]) or pinhole[key] <= 0:
            raise ValueError(f"robot_description: {at}.intrinsics.{key} is a focal length in pixels, more than 0, not "
                             f"{pinhole[key]!r}")
    intrinsics = {key: _number(pinhole[key], f"{at}.intrinsics.{key}") for key in ("fx", "fy", "cx", "cy")}
    if not (0 <= intrinsics["cx"] <= width and 0 <= intrinsics["cy"] <= height):
        raise ValueError(f"robot_description: {at}.intrinsics' centre ({intrinsics['cx']}, {intrinsics['cy']}) is "
                         f"outside its {width} x {height} picture - intrinsics are for the picture at its size: "
                         f"calibrate at {width} x {height}, they are never scaled for you")
    mount = said["mount"]
    if not isinstance(mount, Mapping):
        raise ValueError(f"robot_description: {at}.mount is {{\"link\", \"pos\", \"quat_wxyz\"}}, not {mount!r}")
    _keys(mount, ("link", "pos", "quat_wxyz"), f"{at}.mount",
          "the link of the URDF it is fixed to, its position in meters and its rotation [w, x, y, z] in that link",
          "its axes are always x right, y down, z out of the lens")
    if not isinstance(mount["link"], str) or mount["link"] not in links:
        raise ValueError(f"robot_description: {at}.mount.link {mount['link']!r} is no link of the URDF")
    pos = _numbers(_listed(mount["pos"]), 3, f"{at}.mount.pos", "[x, y, z], three numbers in meters")
    written = _listed(mount["quat_wxyz"])
    quat = _numbers(written, 4, f"{at}.mount.quat_wxyz", "[w, x, y, z], four numbers")
    length = math.sqrt(sum(v * v for v in quat))
    if abs(length - 1.0) > QUAT_SLACK:
        raise ValueError(f"robot_description: {at}.mount.quat_wxyz {list(written)!r} is no unit quaternion (its length "
                         f"{length:.3g}): w first, the camera's axes - x right, y down, z out of the lens - in the "
                         "link's")
    return {"size": [width, height], "intrinsics": intrinsics,
            "mount": {"link": mount["link"], "pos": pos, "quat_wxyz": [v / length for v in quat]}}


def robot_description(urdf_path: Union[str, "os.PathLike[str]"],
                      effectors: Optional[Sequence[Mapping[str, Any]]] = None,
                      cameras: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """The robot whose URDF is at `urdf_path`, as an arm puts it into its observation under "robot_description"
    (format 1): {"version": 1, "urdf": the file's text whole, "urdf_sha256": its bytes' sha256, "root": its root link,
    "joints": each revolute, continuous and prismatic joint in the file's order - {"name", "type", "parent", "child",
    "xyz", "rpy", "axis", "lower", "upper", "velocity", "effort", "mimic": {"joint", "multiplier", "offset"} or None},
    a limit the file does not say None (a continuous joint's lower and upper always) - and "effectors": what
    `effectors` says, each {"tip": a link, "gripper": {"joint": a moving joint, "closed", "open"} or None}, [] where
    none is said}. One arm, two arms, a torso and a head: one description, no part named, no side.

    After "effectors", "shapes": what each link looks like, read from the meshes the URDF names, for a policy that keeps
    the robot off itself and off what is around it. It is JSON text, {link: [[x, y, z, x, y, z, ...], ...]}: for each of
    the link's collision meshes - for each it is seen by, where it has none - up to 96 of the mesh's outermost vertices,
    in the link's frame, whole numbers of half a millimetre; the convex hull round them is that part of the link. Spaces
    after it make it long enough to go up once an episode, not with every frame. The meshes are STL or OBJ files, found
    from the URDF's folder, by a package:// path too. A link is left out that has no mesh, or one that is not there or
    does not read, and so is "shapes" where that is every link: no mesh raises, and all else said is the same. Nor is it
    said of one of the platform's own arms, connected by its name: its agents have its shape.

    With `cameras`, format 2: format 1 with "version": 2 and, last, "cameras": each camera by its name in the
    observation's cameras - {"size": [width, height] of the picture the robot sends for it, whole pixels, after any
    rotate; "intrinsics": {"fx", "fy", "cx", "cy"} in pixels, the pinhole of that picture, undistorted; "mount":
    {"link": the URDF link it is fixed to - the root for a camera that stays put, the link it is screwed to for one on
    an arm -, "pos": [x, y, z] where its lens is in that link's frame, meters, "quat_wxyz": [w, x, y, z] its axes in
    that link's frame - OpenCV's: x right, y down, z out of the lens}}. Where a camera on an arm is at a frame is worked
    out from that frame's joints: the link's place at them, times the mount.

        class MyPanda_user:
            def __init__(self):                    # computed once: the file does not change while the robot runs
                self.description_user = sequence_ai.robot_description(
                    pathlib.Path(__file__).with_name("robot.urdf"),
                    effectors=[{"tip": "panda_hand_tcp",
                                "gripper": {"joint": "panda_finger_joint1", "closed": 0.0, "open": 0.04}}],
                    cameras={"wrist": {"size": [640, 480],
                                       "intrinsics": {"fx": 604.2, "fy": 604.0, "cx": 318.1, "cy": 241.7},
                                       "mount": {"link": "panda_hand", "pos": [0.05, 0.0, 0.04],
                                                 "quat_wxyz": [0.7071, 0.0, 0.0, 0.7071]}}})

            def observation(self, raw):
                return {**raw, "robot_description": self.description_user}   # every frame: its episode's first has it

    ValueError for a file that does not read as a URDF, has no one root, that `effectors` names a link or joint of that
    it lacks, or for a camera whose size, intrinsics or mount is missing or cannot be one - each said with how it is
    measured. A relative `urdf_path` is read from the working folder, as any path is: an arm names its file from its own
    (`pathlib.Path(__file__).with_name(...)`)."""
    # imported here: arm_urdf needs numpy, which `import seq` never loads
    from sequence_ai._core.blocks import MIN_BLOCK_BYTES
    from sequence_ai.arms.arm_urdf import MOVING, read_urdf
    from sequence_ai.arms.shapes import link_shapes

    path = os.fspath(urdf_path)
    with open(path, "rb") as f:
        data = f.read()
    robot = read_urdf(path)
    joints = [j for j in robot.joints.values() if j.kind in MOVING]
    if cameras is not None:
        if not isinstance(cameras, Mapping) or not cameras:
            raise ValueError("robot_description: cameras names no camera - give each camera the robot sends its "
                             "calibration, {name: {\"size\", \"intrinsics\", \"mount\"}}, or leave cameras out")
        for name in cameras:
            if not isinstance(name, str) or not name:
                raise ValueError(f"robot_description: a camera's name is its name in the observation's cameras, not "
                                 f"{name!r}")
    described = {
        "version": VERSION if cameras is None else VERSION_CAMERAS,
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
    shapes = {} if _KNOWN.get() else link_shapes(robot, os.path.dirname(os.path.abspath(path)))
    if shapes:
        # as long as a block, by spaces JSON reads past: a shorter text goes again with every frame, a block once an
        # episode, and any worker knows a frame sent again by it, whether as a block or in the frame
        described["shapes"] = json.dumps(shapes, separators=(",", ":")).ljust(MIN_BLOCK_BYTES)
    if cameras is not None:
        links = set(robot.links)
        described["cameras"] = {name: _camera(name, said, links, robot.root) for name, said in cameras.items()}
    return described
