

"""
seq.arm - one robot, as the code that turns what it observes into what its policy takes and what its policy answers
into the robot's commands: @sequence_ai.arm(name=..., hardware=...) on a class with two methods, in an arm's folder's
arm.py.

    @sequence_ai.arm(name="my-panda-user", hardware="robot.urdf")    # hardware: its URDF, said where it has one
    class MyPanda_user:
        def observation(self, raw):          # what the robot observed -> what its policy takes
            ...
        def action(self, native, state):     # what its policy answered, and the robot's raw state -> its commands
            ...
        def recorded(self, row):             # where it has one: a frame a dataset holds of the robot -> (raw, native),
            ...                              # which `sequence train --arm` trains its policy on
        def answered(self, command, state):  # where it has one: a step action() made -> the native it was made of, for
            ...                              # training on what the robot recorded with this arm

In one sentence: `sequence arm push <folder>` uploads the folder as what my-panda-user holds from then on, its
sha256 its own → a robot connects with sequence_ai.connect("<policy>", arm="my-panda-user") → a machine that keeps no
copy downloads the newest, checks its sha256 and keeps it, and one that keeps one runs that copy (`sequence arm pull
my-panda-user` moves it to the newest) → it runs in the robot's own process: each observe(raw) sends
observation(raw), and each act() returns action(<the policy's answer>, <the raw it last observed>).

What a policy says of an arm (@policy(arm=...)) is words for people, checked against nothing: an arm that does not
suit its policy is the robot's to find out. A new robot is a new arm, never its policy deployed again. One arm is one
whole robot - one arm, two, a torso and a head - its URDF any URDF, no part named, no side.
"""
from __future__ import annotations

import inspect
import json
import pathlib
import re
import sys
from dataclasses import dataclass
from typing import Any, Callable, Optional

from seq.errors import SeqAuthoringError

__all__ = ["ARM_ATTR", "ArmDeclaration", "arm", "check_report"]



_ID = re.compile(r"[a-z0-9][a-z0-9-]{1,39}")

ARM_ATTR = "__seq_arm__"

_METHODS = {"observation": ("raw",), "action": ("native", "state")}


@dataclass(frozen=True)
class ArmDeclaration:
    """What @seq.arm(...) said of an arm: its `name`, its URDF's path in its folder (`hardware`, None where it said
    none), and the folder of the file that said it. A push check can also describe the layouts of its recorded input."""

    name: str
    hardware: Optional[str]
    folder: pathlib.Path
    recording_layouts: Optional[list[dict]] = None


def _hardware(hardware: Any) -> Optional[str]:
    """`hardware=` as an arm's folder holds it: None, or a URDF's POSIX path within the folder - relative, ending in
    .urdf, never climbing out of it (`..`). SeqAuthoringError else."""
    if hardware is None:
        return None
    parts = hardware.split("/") if isinstance(hardware, str) else []
    if (not parts or not hardware.lower().endswith(".urdf") or hardware.startswith("/") or "\\" in hardware
            or any(part in ("", ".", "..") for part in parts)):
        raise SeqAuthoringError(f"@arm(hardware={hardware!r}): an arm's hardware is its URDF's path in its folder, "
                                "from the folder of its arm.py - robot.urdf, urdf/robot.urdf - or none")
    return hardware


def _takes(fn: Any, count: int) -> bool:
    """Whether the method `fn`, as its class holds it (a function, a staticmethod or a classmethod), can be called with
    `count` arguments past its instance; True for anything else callable, which is not read."""
    if isinstance(fn, staticmethod):
        target, n = fn.__func__, count
    elif isinstance(fn, classmethod):
        target, n = fn.__func__, count + 1
    elif inspect.isfunction(fn):
        target, n = fn, count + 1
    else:
        return True
    try:
        inspect.signature(target).bind(*([None] * n))
    except TypeError:
        return False
    except ValueError:
        return True
    return True


def reads_rows(cls: type) -> bool:
    """Whether the arm class `cls` has recorded(self, row), as a dataset is read with. A robot never calls it, so an arm
    with something else of that name connects as it is."""
    return _has(cls, "recorded", 1)


def says_answers(cls: type) -> bool:
    """Whether the arm class `cls` has answered(self, command, state), as a step it recorded is turned back with: no
    more its robot's than recorded is."""
    return _has(cls, "answered", 2)


def _has(cls: type, method: str, count: int) -> bool:
    return callable(getattr(cls, method, None)) and _takes(inspect.getattr_static(cls, method), count)


def _shaped(cls: type, name: str) -> None:
    """SeqAuthoringError where the @seq.arm class `cls` lacks observation(raw) or action(native, state), or cannot be
    made with no arguments: each said before its folder is pushed, not on the robot."""
    for method, args in _METHODS.items():
        fn = inspect.getattr_static(cls, method, None)
        if fn is None or not callable(getattr(cls, method, None)):
            raise SeqAuthoringError(f"@arm(name={name!r}): {cls.__name__} has no {method}(self, {', '.join(args)}) "
                                    "- an arm has observation(self, raw) and action(self, native, state)")
        if not _takes(fn, len(args)):
            raise SeqAuthoringError(f"@arm(name={name!r}): {cls.__name__}.{method} is called as "
                                    f"{method}(self, {', '.join(args)})")
    init = inspect.getattr_static(cls, "__init__", None)

    if inspect.isfunction(init) and not _takes(init, 0):
        raise SeqAuthoringError(f"@arm(name={name!r}): {cls.__name__} is made with no arguments - its calibration "
                                "is written in the arm, and another calibration is another arm, or this one pushed again")


def arm(name: str, *, hardware: Optional[str] = None) -> Callable[[type], type]:
    """@arm(name, hardware=None) on a class: one arm - one robot - in its folder's arm.py.

    `name`: the arm's name, as connect(arm=...) names it and as `sequence arm push` pushes it - lowercase letters,
    digits and dashes, 2 to 40 of them, never a dash first (my-panda-user). `hardware`: its URDF's path from the
    folder of its arm.py (robot.urdf), where the robot has one - any URDF and the meshes it names, held to the four
    checks any URDF is (`sequence arm check`): it reads, its links are one tree, its revolute and prismatic joints have
    finite limits, its meshes are there.

    The class has observation(self, raw) - what the robot observed, `raw`, as its policy takes it - and
    action(self, native, state) - what its policy answered, `native`, and the robot's last raw observation, `state`, as
    the robot's commands - and is made with no arguments. Both run in the robot's own process; what either raises is
    raised to the robot's code. A policy that needs to know the robot reads it from the data: put
    robot_description(...) into what observation returns.
    It may have recorded(self, row), the way back, for a dataset of the robot's own units: one frame of it, `row` ->
    (raw, native), what the robot observed as observation takes it, and what the policy would have answered for the
    command the frame holds, one step of it (sequence_ai.arms.recorded). What the robot recorded with this arm needs no
    recorded: action() itself says what each step was made of, or, for an arm whose steps do not say what the policy
    answered - a turn it makes angles of, a gripper it closes or opens whole -, answered(self, command, state): the
    answer behind one step, {"actions": [[...]]} (sequence_ai.arms.taken).
    SeqAuthoringError, as the class is decorated, for a name, a hardware path or a class that is none of these."""
    if not isinstance(name, str) or not _ID.fullmatch(name):
        raise SeqAuthoringError(f"@arm(name={name!r}): an arm's name is lowercase letters, digits and dashes, 2 to "
                                "40 of them, never a dash first (my-panda-user)")
    urdf = _hardware(hardware)

    def mark(cls: type) -> type:
        if not isinstance(cls, type):
            raise SeqAuthoringError(f"@arm(name={name!r}) decorates a class, not {type(cls).__name__}")
        _shaped(cls, name)
        try:
            where = inspect.getsourcefile(cls)
        except TypeError:
            where = None
        folder = pathlib.Path(where).resolve().parent if where else pathlib.Path.cwd()
        setattr(cls, ARM_ATTR, ArmDeclaration(name, urdf, folder))
        return cls

    return mark


def check_report(args: Any) -> int:
    """`sequence arm check [folder]`, where no plugin has `sequence arm`: the folder checked as it is pushed
    (sequence_ai.arms.check.check) and, once it passes, the arm and its package printed as JSON - its name, its
    hardware, its package's sha256, size and files, the notes on what was not checked here (a module its methods
    import that is not installed), and whether its observation and action ran on its sample() (`ran`); else what keeps
    it from being pushed, a line each. 0 with an arm, 2 without. Nothing is sent anywhere."""
    from sequence_ai.arms.check import checked
    from sequence_ai.arms.package import files_of, pack

    folder = pathlib.Path(args.folder)
    try:
        decl, notes, ran = checked(folder)
        data, sha = pack(folder)
    except (SeqAuthoringError, ValueError) as exc:
        print(f"sequence arm check: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"name": decl.name, "hardware": decl.hardware, "sha256": sha, "bytes": len(data),
                      "files": files_of(folder), "notes": notes, "ran": ran}, indent=2))
    return 0
