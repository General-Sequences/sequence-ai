# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
sequence_ai.eval.embodiments.gs_urdf: a GS arm URDF read by its fixed names and held to its rules - a small arm made
here, each rule broken once and said in a sentence, a file of its kinematics alone passing - and its kinematics as an
arm's card says them, each joint placed on the link before it, fixed joints between taken into its frame.

    python -m pytest -q tests/eval/test_gs_urdf.py
"""
from __future__ import annotations

import math
import os
import re
import shutil
import struct

import numpy as np
import pytest

from sequence_ai.eval.embodiments.arm_urdf import read_urdf
from sequence_ai.eval.embodiments.gs_urdf import chain, check, read

ARM = """<?xml version="1.0"?>
<robot name="tiny">
  <link name="base"><collision><geometry><mesh filename="meshes/collision/base_collision.stl"/></geometry>
    </collision>
    <visual><geometry><mesh filename="meshes/visual/base.obj"/></geometry></visual></link>
  <link name="link_1"/><link name="link_2"/><link name="hand"/><link name="tcp"/><link name="wrist_camera"/>
  <link name="finger_left"/><link name="finger_right"/>
  <joint name="joint_1" type="revolute"><parent link="base"/><child link="link_1"/><axis xyz="0 0 1"/>
    <limit lower="-2" upper="2" effort="10" velocity="1"/></joint>
  <joint name="joint_2" type="revolute"><origin xyz="0 0 0.3"/><parent link="link_1"/><child link="link_2"/>
    <axis xyz="0 1 0"/><limit lower="-1" upper="1.5" effort="10" velocity="1"/></joint>
  <joint name="hand_joint" type="fixed"><origin xyz="0 0 0.2"/><parent link="link_2"/><child link="hand"/></joint>
  <joint name="tcp_joint" type="fixed"><origin xyz="0 0 0.1" rpy="0 0 1.5707963"/><parent link="hand"/>
    <child link="tcp"/></joint>
  <joint name="wrist_camera_joint" type="fixed"><origin xyz="0.05 0 0" rpy="0 0.3 0"/><parent link="link_2"/>
    <child link="wrist_camera"/></joint>
  <joint name="gripper" type="prismatic"><parent link="hand"/><child link="finger_left"/><axis xyz="0 1 0"/>
    <limit lower="0" upper="0.04" effort="5" velocity="1"/></joint>
  <joint name="gripper_mimic_1" type="prismatic"><parent link="hand"/><child link="finger_right"/>
    <axis xyz="0 -1 0"/><limit lower="0" upper="0.04" effort="5" velocity="1"/>
    <mimic joint="gripper" multiplier="1" offset="0"/></joint>
</robot>
"""


@pytest.fixture
def tiny(tmp_path):
    for d in ("visual", "collision"):
        os.makedirs(tmp_path / "meshes" / d)
    tri = struct.pack("<12fH", 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0)
    (tmp_path / "meshes" / "collision" / "base_collision.stl").write_bytes(b" " * 80 + struct.pack("<I", 1) + tri)
    (tmp_path / "meshes" / "visual" / "base.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    path = tmp_path / "arm.urdf"
    path.write_text(ARM)
    return path


def test_a_good_file_passes_and_reads_by_its_names(tiny):
    assert check(str(tiny)) == []
    arm = read(str(tiny))
    assert arm.joints == ["joint_1", "joint_2"] and arm.limits == [(-2.0, 2.0), (-1.0, 1.5)]
    assert (arm.gripper.closed, arm.gripper.open) == (0.0, 0.04)
    assert arm.gripper.mimic == [("gripper_mimic_1", 1.0, 0.0)]
    assert np.allclose(arm.tcp[:3, 3], [0, 0, 0.1]) and np.allclose(arm.tcp[:3, 1], [-1, 0, 0], atol=1e-6)
    assert arm.wrist_camera["link"] == "link_2" and arm.wrist_camera["rpy"] == pytest.approx([0, 0.3, 0])


@pytest.mark.parametrize("broken,said", [
    (('name="joint_2"', 'name="elbow"'), "no GS name"),
    (('<link name="tcp"/>', ''), "no tcp link"),
    (('lower="0" upper="0.04" effort="5" velocity="1"/></joint>\n  <joint name="gripper_mimic_1"',
      'lower="0.05" upper="0.04" effort="5" velocity="1"/></joint>\n  <joint name="gripper_mimic_1"'),
     "no lower (closed) below its upper"),
    (('<mimic joint="gripper"', '<mimic joint="joint_1"'), "follows no gripper"),
    (('lower="-2" upper="2" effort="10"', 'lower="-2" upper="2" effort="0"'), "no effort or velocity"),
    (('meshes/visual/base.obj', 'meshes/visual/elsewhere.obj'), "not meshes/visual/base"),
    (('meshes/collision/base_collision.stl', 'meshes/collision/base_collision.obj'), "not an STL"),
    (('<link name="base">', '<link name="root"><visual><geometry><box size="1 1 1"/></geometry></visual></link>'
      '<joint name="root_joint" type="fixed"><parent link="root"/><child link="base"/></joint>\n  <link name="base">'),
     "not base"),
    (('<link name="finger_left"/>', '<link name="finger_left"/><link name="loose"/>'), "2 root links (base, loose)"),
])
def test_each_rule_broken_is_said(tiny, broken, said):
    text = ARM.replace(*broken)
    assert text != ARM
    tiny.write_text(text)
    problems = check(str(tiny))
    assert any(said in p for p in problems), problems
    with pytest.raises(ValueError):
        read(str(tiny))


def test_a_missing_mesh_is_said(tiny):
    os.remove(tiny.parent / "meshes" / "collision" / "base_collision.stl")
    assert any("base_collision.stl is not there" in p for p in check(str(tiny)))


def test_a_collision_mesh_named_as_its_visual_one_is_said(tiny):
    """Not base.stl beside base.obj: MuJoCo names a URDF's mesh by its file's name without the ending and takes the
    first of two by one name, so the collision shape would silently be the visual one - and no link's collision is one
    by its link's own name."""
    collision = tiny.parent / "meshes" / "collision"
    os.rename(collision / "base_collision.stl", collision / "base.stl")
    tiny.write_text(ARM.replace("base_collision.stl", "base.stl"))
    assert any("not meshes/collision/base_collision" in p for p in check(str(tiny))), check(str(tiny))


def test_mujoco_reads_both_meshes_of_a_link(tiny):
    """What the name is for, on a file laid out by the rules: MuJoCo reads the link's visual mesh and its collision one
    as two, each by its own file."""
    mujoco = pytest.importorskip("mujoco")
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    faces = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]
    (tiny.parent / "meshes" / "visual" / "base.obj").write_text(
        "".join("v %d %d %d\n" % p for p in points) + "".join("f %d %d %d\n" % tuple(i + 1 for i in f) for f in faces))
    (tiny.parent / "meshes" / "collision" / "base_collision.stl").write_bytes(
        b" " * 80 + struct.pack("<I", len(faces))
        + b"".join(struct.pack("<12fH", 0, 0, 0, *(2.0 * c for i in f for c in points[i]), 0) for f in faces))
    model = mujoco.MjModel.from_xml_path(_for_mujoco(tiny))
    assert sorted(model.mesh(k).name for k in range(model.nmesh)) == ["base", "base_collision"]


def _for_mujoco(path):
    """The file as MuJoCo reads a URDF: its visual meshes kept, a mass for each moving link."""
    text = path.read_text().replace("<robot name=\"tiny\">", "<robot name=\"tiny\"><mujoco><compiler "
                                    "strippath=\"false\" discardvisual=\"false\" balanceinertia=\"true\"/></mujoco>")
    for link in ("link_1", "link_2", "finger_left", "finger_right"):
        text = text.replace(f'<link name="{link}"/>',
                            f'<link name="{link}"><inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" '
                            'ixy="0" ixz="0" iyz="0"/></inertial></link>')
    out = path.parent / "for_mujoco.urdf"
    out.write_text(text)
    return str(out)


VISUAL = '<visual><geometry><mesh filename="meshes/visual/base.obj"/></geometry></visual>'
RED = '<material name="red"><color rgba="1 0 0 1"/></material>'
BLUE = '<material name="blue"><color rgba="0 0 1 1"/></material>'


def _two(tiny, stem="base_part_2", first="", second=""):
    """The small arm with a second visual mesh on its base, `stem`.obj, each visual's <material> as given."""
    visual = tiny.parent / "meshes" / "visual"
    (visual / f"{stem}.obj").write_text((visual / "base.obj").read_text())
    text = ARM.replace(VISUAL, VISUAL.replace("</visual>", first + "</visual>")
                       + VISUAL.replace("base.obj", f"{stem}.obj").replace("</visual>", second + "</visual>"))
    assert text != ARM
    tiny.write_text(text)
    return check(str(tiny))


def test_a_link_seen_in_several_colours_is_several_meshes(tiny):
    """MuJoCo colours a URDF's mesh by its <material> alone, never by an OBJ's .mtl, so a link of two colours is two
    visuals, the second of them <link>_part_2.obj."""
    assert _two(tiny, first=RED, second=BLUE) == []


@pytest.mark.parametrize("stem", ["base_part_1", "base_part_3", "base_part_x", "base_part_02", "base_other",
                                  "link_1_part_2"])
def test_a_visual_mesh_named_otherwise_is_said(tiny, stem):
    problems = _two(tiny, stem=stem)
    assert any(f"{stem}.obj" in p and "not meshes/visual/base.* (then base_part_2, base_part_3 ...)" in p
               for p in problems), problems


def test_a_visual_mesh_named_twice_is_said(tiny):
    tiny.write_text(ARM.replace(VISUAL, VISUAL * 2))
    assert "base names its visual mesh meshes/visual/base.obj twice" in check(str(tiny))


COLLISION = '<collision><geometry><mesh filename="meshes/collision/base_collision.stl"/></geometry>\n    </collision>'


def _pieces(tiny, *stems):
    """The small arm whose base collides with base_collision.stl and then with a piece of each name in `stems`."""
    assert COLLISION in ARM
    collision = tiny.parent / "meshes" / "collision"
    for stem in stems:
        shutil.copy(collision / "base_collision.stl", collision / f"{stem}.stl")
    tiny.write_text(ARM.replace(COLLISION, COLLISION + "".join(COLLISION.replace("base_collision", s) for s in stems)))
    return check(str(tiny))


def test_a_link_colliding_with_several_pieces_names_them_in_order(tiny):
    """Each piece a link collides with is a <collision> of its own - <link>_collision.stl, then
    <link>_collision_part_2.stl, _part_3 ... - as a simulator collides with each mesh's convex hull: pieces packed into
    one file would be hulled together, filling the room between them."""
    assert _pieces(tiny, "base_collision_part_2") == []
    assert _pieces(tiny, "base_collision_part_2", "base_collision_part_3") == []


@pytest.mark.parametrize("stem", ["base_collision_2", "base_collision_part_1", "base_collision_part_3",
                                  "base_collision_part_x", "base_collision_part_02", "base_part_2",
                                  "link_1_collision_part_2"])
def test_a_collision_piece_named_otherwise_is_said(tiny, stem):
    problems = _pieces(tiny, stem)
    assert any(f"{stem}.stl" in p and "not meshes/collision/base_collision.* (then base_collision_part_2, "
               "base_collision_part_3 ...)" in p for p in problems), problems


def test_a_collision_mesh_named_twice_is_said(tiny):
    tiny.write_text(ARM.replace(COLLISION, COLLISION * 2))
    assert "base names its collision mesh meshes/collision/base_collision.stl twice" in check(str(tiny))


@pytest.mark.parametrize("first,second,fine", [(RED, BLUE, True), (RED, RED, True), ("", "", True), (RED, "", False),
                                               ("", RED, False)])
def test_a_link_says_the_colour_of_each_of_its_visuals_or_of_none(tiny, first, second, fine):
    """MuJoCo gives a visual with no <material> the colour of the one before it on its link, so a link with one visual
    coloured and one not is seen in a colour its file never says. An arm that says no colour at all passes."""
    said = "base says the colour (<material>) of some of its visuals and not of others"
    assert _two(tiny, first=first, second=second) == ([] if fine else [said])


def test_a_visual_s_colour_is_its_material_s(tiny):
    """Its own <color>; or, where its material is a name alone, the one that name has at the top of the file; none
    where it has no material, or one with a picture."""
    top = '<material name="steel"><color rgba="0.2 0.3 0.4 1"/></material>'
    picture = '<material name="wood"><texture filename="wood.png"/></material>'
    for material, rgba in ((RED, (1.0, 0.0, 0.0, 1.0)), ('<material name="steel"/>', (0.2, 0.3, 0.4, 1.0)),
                           ("", None), ('<material name="nowhere"/>', None), (picture, None)):
        tiny.write_text(ARM.replace('<robot name="tiny">', f'<robot name="tiny">{top}')
                        .replace(VISUAL, VISUAL.replace("</visual>", material + "</visual>")))
        base = read_urdf(str(tiny)).links["base"]
        assert [g.rgba for g in base.visuals] == [rgba], material
        assert [g.rgba for g in base.collisions] == [None]


def test_not_a_urdf_is_said(tiny):
    tiny.write_text("<robot")
    assert check(str(tiny))[0].startswith("it does not read as a URDF")


def test_a_kinematics_only_arm_passes_and_says_it_has_no_meshes(tiny):
    """A real arm said by its lengths and turns alone, no meshes/ folder: it passes, and its reading says it has no
    shape a simulator could build."""
    tiny.write_text(re.sub(r"<(visual|collision)>.*?</\1>", "", ARM, flags=re.S))
    shutil.rmtree(tiny.parent / "meshes")
    assert check(str(tiny)) == []
    assert read(str(tiny)).meshes is False


def test_an_arm_with_its_meshes_says_so(tiny):
    assert read(str(tiny)).meshes is True


def test_a_fixed_joint_named_as_a_moving_one_is_said(tiny):
    """A fixed joint named joint_k, gripper or gripper_mimic_k is a problem said by its name, never an arm joint read
    past."""
    tiny.write_text(ARM.replace('<link name="tcp"/>', '<link name="tcp"/><link name="cover"/>').replace(
        "</robot>", '<joint name="joint_3" type="fixed"><parent link="link_2"/><child link="cover"/></joint>\n'
                    "</robot>"))
    assert "joint_3 named as a moving joint but fixed" in check(str(tiny))
    with pytest.raises(ValueError, match="joint_3 named as a moving joint but fixed"):
        read(str(tiny))



def test_a_fixed_part_below_a_follower_is_no_follower(tiny):
    """A fixed part below a follower - its link named for it, gripper_mimic_1_link_1, and its joint
    gripper_mimic_1_link_1_joint, as a gripper's pads are - is no follower: a gripper's followers are its moving joints
    named gripper_mimic_k alone."""
    tiny.write_text(ARM.replace('<link name="finger_right"/>',
                                '<link name="finger_right"/><link name="gripper_mimic_1_link_1"/>').replace(
        "</robot>", '<joint name="gripper_mimic_1_link_1_joint" type="fixed"><parent link="finger_right"/>'
                    '<child link="gripper_mimic_1_link_1"/></joint>\n</robot>'))
    assert check(str(tiny)) == []
    assert read(str(tiny)).gripper.mimic == [("gripper_mimic_1", 1.0, 0.0)]


def test_a_moving_joint_named_like_a_follower_but_none_is_said(tiny):
    """A moving joint whose name starts as a follower's and is none, gripper_mimic_one, is said by its name, as any
    moving joint with no GS name is."""
    tiny.write_text(ARM.replace('name="gripper_mimic_1"', 'name="gripper_mimic_one"'))
    assert any("no GS name" in said for said in check(str(tiny)))

# A longer arm: a fixed link between link_1 and joint_2, a continuous joint_3, the hand on a flange on link_3, and the
# wrist camera on that flange.
LONG = """<?xml version="1.0"?>
<robot name="long">
  <link name="base"/><link name="link_1"/><link name="link_1_cap"/><link name="link_2"/><link name="link_3"/>
  <link name="flange"/><link name="hand"/><link name="tcp"/><link name="wrist_camera"/><link name="finger"/>
  <joint name="joint_1" type="revolute"><origin xyz="0 0 0.1"/><parent link="base"/><child link="link_1"/>
    <axis xyz="0 0 2"/><limit lower="-2" upper="2" effort="10" velocity="1"/></joint>
  <joint name="cap" type="fixed"><origin xyz="0 0 0.2"/><parent link="link_1"/><child link="link_1_cap"/></joint>
  <joint name="joint_2" type="revolute"><origin xyz="0 0 0.05"/><parent link="link_1_cap"/><child link="link_2"/>
    <axis xyz="0 1 0"/><limit lower="-1" upper="1.5" effort="10" velocity="1"/></joint>
  <joint name="joint_3" type="continuous"><origin xyz="0.3 0 0"/><parent link="link_2"/><child link="link_3"/>
    <axis xyz="0 0 1"/><limit effort="10" velocity="1"/></joint>
  <joint name="mount" type="fixed"><origin xyz="0 0 0.05"/><parent link="link_3"/><child link="flange"/></joint>
  <joint name="hand_joint" type="fixed"><origin xyz="0 0 0.02" rpy="0 0 1.5707963"/><parent link="flange"/>
    <child link="hand"/></joint>
  <joint name="tcp_joint" type="fixed"><origin xyz="0 0 0.1"/><parent link="hand"/><child link="tcp"/></joint>
  <joint name="camera" type="fixed"><origin xyz="0.04 0 0" rpy="0 -0.5 0"/><parent link="flange"/>
    <child link="wrist_camera"/></joint>
  <joint name="gripper" type="revolute"><parent link="hand"/><child link="finger"/><axis xyz="1 0 0"/>
    <limit lower="0" upper="0.8" effort="5" velocity="1"/></joint>
</robot>
"""


def test_its_card_s_kinematics_place_each_joint_on_the_link_before_it(tmp_path):
    """chain(): each joint_k on base or link_{k-1}, its frame there with the fixed joints between taken in (joint_2 on
    link_1 at 0.2 + 0.05 up), its axis a unit vector (joint_1's 0 0 2 is 0 0 1), a continuous joint revolute with no
    limits; each joint's limits of speed and of force as its <limit> says them, the continuous one's too; the hand on
    link_3 through the flange; the tcp on the hand, its approach its z; the wrist camera on link_3, the nearest link of
    the chain above it."""
    path = tmp_path / "arm.urdf"
    path.write_text(LONG)
    assert check(str(path)) == []
    got = chain(str(path))
    one, two, three = got["joints"]
    assert one == {"name": "joint_1", "kind": "revolute", "lower": -2.0, "upper": 2.0, "parent": "base",
                   "child": "link_1", "origin": {"xyz": [0.0, 0.0, 0.1], "rpy": [0.0, 0.0, 0.0]},
                   "axis": [0.0, 0.0, 1.0], "velocity": 1.0, "effort": 10.0}
    assert (two["parent"], two["child"], two["origin"]["xyz"], two["axis"]) == ("link_1", "link_2", [0.0, 0.0, 0.25],
                                                                                  [0.0, 1.0, 0.0])
    assert (three["kind"], three["lower"], three["upper"], three["parent"]) == ("revolute", None, None, "link_2")
    assert (three["velocity"], three["effort"]) == (1.0, 10.0)                # no limits of its place, but these
    assert got["hand"] == {"link": "link_3", "xyz": [0.0, 0.0, 0.07], "rpy": [0.0, 0.0, 1.5707963]}
    assert got["tcp"] == {"link": "hand", "xyz": [0.0, 0.0, 0.1], "rpy": [0.0, 0.0, 0.0], "approach": [0.0, 0.0, 1.0]}
    assert got["wrist_camera"] == {"link": "link_3", "xyz": [0.04, 0.0, 0.05], "rpy": [0.0, -0.5, 0.0]}
    assert not any(isinstance(v, float) and math.copysign(1, v) < 0 and v == 0
                   for j in got["joints"] for v in j["origin"]["xyz"] + j["origin"]["rpy"])        # no -0.0
