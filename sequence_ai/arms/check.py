# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What an arm's folder must be before it is pushed, and how its class is imported - here and on a robot.

In one sentence: `sequence arm check <folder>` and `sequence arm push <folder>` → check(folder): its arm.py imports,
names exactly one @seq.arm class with its two methods, its package can be made, and its URDF (hardware=) passes the four
checks any URDF is held to → every problem said at once, or the class's declaration handed back → a robot's
connect(arm=) imports the same arm.py from its download with arm_class.

The four checks are the ones that hold for any robot - a URDF that reads, one tree, finite limits on the joints that
need them, the meshes it names on disk - and nothing of how its links and joints are named, how many arms it has or
which side is which: the platform does not check an arm against a policy, nor an arm against a naming scheme. Whether
an arm suits a policy is for its robot to find out.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Union

from seq.errors import SeqAuthoringError

if TYPE_CHECKING:
    from seq.arm import ArmDeclaration

__all__ = ["ENTRY", "arm_class", "check", "check_urdf"]

# The file an arm's folder is entered by: the one its @seq.arm class is named in.
ENTRY = "arm.py"

PathLike = Union[str, "os.PathLike[str]"]


def _finite(value: Optional[float]) -> bool:
    """Whether a URDF limit is a number a robot can hold: said, and neither infinite nor NaN."""
    return value is not None and math.isfinite(value)


def _within(path: str, folder: Path) -> bool:
    """Whether the file `path` lies under `folder`, so its package carries it."""
    try:
        Path(path).resolve().relative_to(folder.resolve())
        return True
    except ValueError:
        return False


def check_urdf(path: PathLike, folder: Optional[PathLike] = None) -> List[str]:
    """What keeps the URDF at `path` from being a robot's, one sentence each - none, an empty list - by the four checks
    any URDF is held to: it reads; its links make one tree (each joint between two links of the file, each link moved
    by one joint at most, one root, every link reached from it); each revolute and prismatic joint has a finite lower
    and upper limit, the lower not above the upper - a continuous joint turns without end, as URDF defines it, and
    needs none; each mesh it names is a file on disk - and, with `folder` the arm's folder, a file in it, which its
    package carries. Raises nothing for a file it can read; one it cannot is its one problem.
    WHY none for a continuous joint: URDF gives it no position limit, and asking for one would refuse every wheel and
    every wrist that turns without end."""
    # imported here: arm_urdf needs numpy, which `import seq` never loads
    from sequence_ai.arms.arm_urdf import MOVING, read_urdf

    shown = os.fspath(path)
    try:
        robot = read_urdf(shown)
        tree = ET.parse(shown).getroot()
    except Exception as exc:  # noqa: BLE001 - a file that does not read is one problem to say, whatever its reason
        return [f"{shown} does not read as a URDF: {exc}"]
    problems: List[str] = []
    # names read twice are one link or joint to the reader, which keeps the last: said, as no tree has them
    for tag in ("link", "joint"):
        names = [el.get("name") for el in tree.findall(tag)]
        twice = sorted({n for n in names if names.count(n) > 1}, key=str)
        if twice:
            problems.append(f"{shown} names more than one {tag} {', '.join(map(str, twice))}: each {tag} has a name "
                            f"of its own")
    # one tree: each joint between two links the file has, each link moved by one joint at most
    moved_by: dict = {}
    for joint in robot.joints.values():
        unknown = [link for link in (joint.parent, joint.child) if link not in robot.links]
        if unknown:
            problems.append(f"joint {joint.name} joins {', '.join(unknown)}, which is no link of {shown}")
        moved_by.setdefault(joint.child, []).append(joint.name)
    for child, joints in moved_by.items():
        if len(joints) > 1:
            problems.append(f"link {child} is moved by {len(joints)} joints ({', '.join(joints)}): a link of a tree "
                            "hangs from one")
    roots = [link for link in robot.links if link not in moved_by]
    if len(roots) != 1:
        problems.append(f"{shown} has {len(roots)} root links ({', '.join(roots[:5]) or 'none'}): a tree has one, the "
                        "link no joint moves")
    else:
        # every link reached from the root, down its joints: one left out is in a loop, or in a tree of its own
        below: dict = {}
        for joint in robot.joints.values():
            below.setdefault(joint.parent, []).append(joint.child)
        reached, todo = {roots[0]}, [roots[0]]
        while todo:
            for child in below.get(todo.pop(), ()):
                if child not in reached:
                    reached.add(child)
                    todo.append(child)
        apart = [link for link in robot.links if link not in reached]
        if apart:
            problems.append(f"links {', '.join(apart[:5])} are not reached from the root link {roots[0]}: its links "
                            "make more than one tree, or a loop")
    # finite limits where URDF asks for them: a revolute or prismatic joint's travel; a continuous joint has none
    for joint in robot.joints.values():
        if joint.kind not in MOVING or joint.kind == "continuous":
            continue
        if not (_finite(joint.lower) and _finite(joint.upper)):
            problems.append(f"joint {joint.name} ({joint.kind}) has no finite lower and upper limit")
        elif joint.lower > joint.upper:
            problems.append(f"joint {joint.name} has its lower limit {joint.lower} above its upper {joint.upper}")
    # each mesh on disk - and in the arm's folder, which is all its package holds
    within = Path(folder) if folder is not None else None
    for link in robot.links.values():
        for kind, geoms in (("visual", link.visuals), ("collision", link.collisions)):
            for geom in geoms:
                if geom.kind != "mesh":
                    continue
                if not os.path.isfile(geom.filename):
                    problems.append(f"link {link.name}'s {kind} mesh {geom.filename} is not there")
                elif within is not None and not _within(geom.filename, within):
                    problems.append(f"link {link.name}'s {kind} mesh {geom.filename} is outside the arm's folder "
                                    f"{within}, so its package would not carry it")
    return problems


def arm_class(folder: PathLike) -> type:
    """The one @seq.arm class `folder`'s arm.py names, imported from that file - its folder first on sys.path, so the
    files beside it import as running it would import them. SeqAuthoringError where arm.py is not there, does not
    import, or names no @seq.arm class or more than one; what arm.py raises as it imports, said with its file.
    WHY a module name of the folder's own: two arms' arm.py are two modules, never the one `arm` the first import left
    in sys.modules."""
    from seq.arm import ARM_ATTR

    root = Path(folder).resolve()
    entry = root / ENTRY
    if not entry.is_file():
        raise SeqAuthoringError(f"{root} has no {ENTRY}: an arm's folder names its @seq.arm class in {ENTRY}")
    name = f"_seq_arm_{hashlib.sha256(str(root).encode()).hexdigest()[:16]}"
    spec = importlib.util.spec_from_file_location(name, entry)
    if spec is None or spec.loader is None:  # pragma: no cover - a .py file always has a loader
        raise SeqAuthoringError(f"{entry} cannot be imported")
    module = importlib.util.module_from_spec(spec)
    # its folder first: arm.py's own `import calibration` finds the file beside it, as a policy's folder is put first
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except SeqAuthoringError as exc:
        sys.modules.pop(name, None)
        raise SeqAuthoringError(f"{entry}: {exc}") from exc
    except Exception as exc:
        sys.modules.pop(name, None)
        raise SeqAuthoringError(f"{entry} does not import: {type(exc).__name__}: {exc}") from exc
    # each class arm.py names that @seq.arm decorated - its own mark, not one a base class passed down - once each
    found = list({id(v): v for v in vars(module).values()
                  if isinstance(v, type) and ARM_ATTR in v.__dict__}.values())
    if len(found) != 1:
        names = ", ".join(sorted(c.__name__ for c in found)) or "none"
        raise SeqAuthoringError(f"{entry} names {len(found)} @seq.arm classes ({names}): an arm's {ENTRY} names one")
    return found[0]


def check(folder: PathLike, name: Optional[str] = None) -> ArmDeclaration:
    """The declaration of the arm in `folder` - its `name`, its `hardware` and its folder - once the folder is one an
    arm is pushed as: its arm.py imports and names one @seq.arm class (with `name`, that name), whose observation and
    action are there; its package can be made (pack's files: no symlink, nothing but regular files); its URDF, where it
    says one (hardware=), is a file of the folder and passes the four checks of check_urdf. SeqAuthoringError saying
    every problem at once, a line each, where there is any. Imports arm.py: runs its code, as a robot will."""
    from seq.arm import ARM_ATTR
    from sequence_ai.arms.package import files_of

    root = Path(folder)
    if not root.is_dir():
        raise SeqAuthoringError(f"{folder}: no such folder")
    # its class first: without it there is no hardware to check, and its import's problem is the one to say
    cls = arm_class(root)
    decl = cls.__dict__[ARM_ATTR]
    problems: List[str] = []
    if name is not None and decl.name != name:
        problems.append(f"its @seq.arm class {cls.__name__} is named {decl.name}, not {name}")
    for method in ("observation", "action"):
        if not callable(getattr(cls, method, None)):
            problems.append(f"{cls.__name__} has no {method} method")
    try:
        files_of(root)
    except ValueError as exc:
        problems.append(str(exc))
    if decl.hardware is not None:
        urdf = root.joinpath(*decl.hardware.split("/"))
        if not urdf.is_file():
            problems.append(f"hardware={decl.hardware!r}: {urdf} is not there")
        else:
            problems += check_urdf(urdf, folder=root)
    if problems:
        raise SeqAuthoringError(f"{root} is not an arm to push yet:\n" + "\n".join(f"- {p}" for p in problems))
    return replace(decl, folder=root.resolve())
