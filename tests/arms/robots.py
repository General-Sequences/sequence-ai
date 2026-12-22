"""
The arms the tests of sequence_ai.arms make: an S1-shaped robot - a torso that lifts, a head that pans and tilts, two
arms with a gripper each, its links and joints named as its author likes - and a folder of an arm around it, its arm.py
written as an author writes one. Any robot is one arm: nothing here is named by a scheme, and no side is said.
"""
from __future__ import annotations

import os
import pathlib

# The S1 shape: base, torso on a lift, a head on two joints, and two arms of three joints, a wrist that turns without
# end and a gripper of two fingers, one following the other - named freely, no naming scheme, no side said as such.
S1 = """<?xml version="1.0"?>
<robot name="s1-user">
  <link name="chassis"><visual><geometry><mesh filename="meshes/chassis.stl"/></geometry></visual></link>
  <link name="torso"><visual><geometry><mesh filename="meshes/torso.obj"/></geometry></visual>
    <collision><geometry><mesh filename="meshes/torso.obj"/></geometry></collision></link>
  <link name="head"><visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual></link>
  <link name="eyes"/>
  <link name="port_upper"/><link name="port_fore"/><link name="port_hand"/><link name="port_tcp"/>
  <link name="port_finger_a"/><link name="port_finger_b"/>
  <link name="star_upper"/><link name="star_fore"/><link name="star_hand"/><link name="star_tcp"/>
  <joint name="lift" type="prismatic"><parent link="chassis"/><child link="torso"/>
    <origin xyz="0 0 0.3" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="0" upper="0.5" effort="200" velocity="0.2"/></joint>
  <joint name="pan" type="revolute"><parent link="torso"/><child link="head"/>
    <origin xyz="0 0 0.6" rpy="0 0 1.5707963"/><axis xyz="0 0 1"/>
    <limit lower="-1.57" upper="1.57" effort="10" velocity="1.0"/></joint>
  <joint name="tilt" type="revolute"><parent link="head"/><child link="eyes"/>
    <origin xyz="0.05 0 0.05" rpy="0 0.25 0"/><axis xyz="0 1 0"/>
    <limit lower="-0.8" upper="0.8" effort="10" velocity="1.0"/></joint>
  <joint name="port_shoulder" type="revolute"><parent link="torso"/><child link="port_upper"/>
    <origin xyz="0 0.2 0.5"/><axis xyz="0 1 0"/><limit lower="-3.1" upper="3.1" effort="80" velocity="2.0"/></joint>
  <joint name="port_elbow" type="revolute"><parent link="port_upper"/><child link="port_fore"/>
    <origin xyz="0.3 0 0"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="0" effort="60" velocity="2.0"/></joint>
  <joint name="port_wrist" type="continuous"><parent link="port_fore"/><child link="port_hand"/>
    <origin xyz="0.25 0 0"/><axis xyz="1 0 0"/><limit effort="20" velocity="3.0"/></joint>
  <joint name="port_tcp_joint" type="fixed"><parent link="port_hand"/><child link="port_tcp"/>
    <origin xyz="0.1 0 0"/></joint>
  <joint name="port_grip" type="prismatic"><parent link="port_hand"/><child link="port_finger_a"/>
    <axis xyz="0 1 0"/><limit lower="0" upper="0.04" effort="40" velocity="0.1"/></joint>
  <joint name="port_grip_follow" type="prismatic"><parent link="port_hand"/><child link="port_finger_b"/>
    <axis xyz="0 -1 0"/><limit lower="0" upper="0.04" effort="40" velocity="0.1"/>
    <mimic joint="port_grip" multiplier="1" offset="0"/></joint>
  <joint name="star_shoulder" type="revolute"><parent link="torso"/><child link="star_upper"/>
    <origin xyz="0 -0.2 0.5"/><axis xyz="0 1 0"/><limit lower="-3.1" upper="3.1" effort="80" velocity="2.0"/></joint>
  <joint name="star_elbow" type="revolute"><parent link="star_upper"/><child link="star_fore"/>
    <origin xyz="0.3 0 0"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="0" effort="60" velocity="2.0"/></joint>
  <joint name="star_wrist" type="continuous"><parent link="star_fore"/><child link="star_hand"/>
    <origin xyz="0.25 0 0"/><axis xyz="1 0 0"/></joint>
  <joint name="star_tcp_joint" type="fixed"><parent link="star_hand"/><child link="star_tcp"/>
    <origin xyz="0.1 0 0"/></joint>
</robot>
"""
# The meshes S1 names, each a file of its folder
MESHES = ("meshes/chassis.stl", "meshes/torso.obj")

# An arm's arm.py as an author writes one: its robot described once, put into every observation, and the policy's answer
# handed back with the state it was answered for. `{name}` is its name.
ARM_PY = '''import pathlib

import seq

from helpers import scale


@seq.arm(name="{name}", hardware="robot.urdf")
class S1_user:
    def __init__(self):
        self.description_user = seq.robot_description(
            pathlib.Path(__file__).with_name("robot.urdf"),
            effectors=[{"tip": "port_tcp", "gripper": {"joint": "port_grip", "closed": 0.0, "open": 0.04}},
                       {"tip": "star_tcp", "gripper": None}])

    def observation(self, raw):
        if raw.get("boom_user"):
            raise KeyError("boom_user")
        native = {"state_user": [scale(v) for v in raw["joints_user"]], "robot_description": self.description_user}
        return {**native, "refuse_user": True} if raw.get("refuse_user") else native

    def action(self, native, state):
        if isinstance(native, dict) and native.get("boom_user"):
            raise RuntimeError("the arm refused this answer")
        return {"command_user": native, "state_user": state}
'''
# The file beside arm.py that it imports, as an arm's own helpers are
HELPERS_PY = "def scale(v):\n    return 2 * v\n"


def write_arm(folder: pathlib.Path, name: str = "s1-user", *, urdf: str = S1, arm_py: str = ARM_PY,
              meshes=MESHES) -> pathlib.Path:
    """A folder of an arm named `name`: arm.py, helpers.py, robot.urdf (`urdf`) and the meshes it names, each a few
    bytes. Returns `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "arm.py").write_text(arm_py.replace("{name}", name))
    (folder / "helpers.py").write_text(HELPERS_PY)
    (folder / "robot.urdf").write_text(urdf)
    for mesh in meshes:
        path = folder / mesh
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"solid mesh\n")
    return folder


def listed_apart(monkeypatch, folder: pathlib.Path, *names: str) -> None:
    """Files of each of `names` written in `folder`, and the folder listed (os.walk) with every one of them, as a disk
    that tells them apart lists it: a disk that holds names differing by case alone, or by how an accent is written,
    as one file - macOS's, by case Windows' - keeps one of them, and lists that one alone."""
    for name in names:
        (folder / name).write_text(name)
    walk = os.walk

    def listed(top, **kw):
        for here, dirs, files in walk(top, **kw):
            yield here, dirs, files + [n for n in names if pathlib.Path(here) == folder and n not in files]

    monkeypatch.setattr(os, "walk", listed)
