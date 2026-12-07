# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
An arm's model file read on any machine, with numpy and the standard library: what `seq arm check` reads an arm's card
from, and what a real robot's code reads a GS arm URDF with (seq.arm.read_gs_urdf, check_gs_urdf).

    gs_urdf     a GS arm URDF read by its fixed names and held to its rules: its joints, gripper, hand, tool centre
                point and wrist camera, and its kinematics as an arm's card says it
    arm_urdf    any URDF read into memory: its links, its joints and the tree they make
    arm_reach   how far an arm's hand gets, by its URDF's or its MuJoCo XML's own kinematics: a card's reach_m
"""
