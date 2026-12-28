# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
An arm - one robot - as a folder its author pushes and its robot runs (@arm, connect(arm=)).

    package      an arm's folder as one .tar.gz, the same bytes for the same files, and its sha256 (pack, unpack)
    check        what a folder must be before it is pushed: its arm.py, its one @arm class, its URDF's four checks
    robot        an arm by its name loaded on a robot from the platform: downloaded, checked, cached, made (load)
    recorded     a dataset of a robot's own units read as its policy's, by its arm (Recorded)
    taken        the answers behind the steps a robot recorded with its arm, by the arm's own action() (Taken)
    description  what a robot is, as data an arm puts into its observations (robot_description)
    shapes       what each link of a robot looks like, from the meshes its URDF names
    arm_urdf     any URDF read into memory: its links, its joints and the tree they make
"""
