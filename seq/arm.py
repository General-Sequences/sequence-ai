

"""
seq.ArmCard - an arm as a benchmark is handed it: the arm as the platform holds it (its joints in order and their
limits, its gripper, its reach, its model files), and where each of its model files is on this machine.

In one sentence: an arm - one JSON a kind of arm, the platform's in its table of arms (`seq arm show <id>` prints it),
a user's sent with `seq deploy` → the platform hands a benchmark one ArmCard, `ArmCard(card, models={family: path})`
→ the benchmark reads `.card`, the arm's JSON whole, and `.model_path(family)`, its model file for the simulation
family the benchmark runs (mujoco, urdf or usd), and puts that arm in its world.

    class MyBenchmark_user:
        def __init__(self, arm: seq.ArmCard = "franka-panda"):    # by default the arm it was made with
            arm = seq.ArmCard.of(arm)                           # its id alone is an arm of that id and nothing more
            if arm.id != "franka-panda":
                xml = arm.model_path("mujoco")                  # refused, saying what it has, where it has none

seq.arm - an arm of your own: @seq.arm(...) on a class says its id and its GS arm URDF, and the arm is read from that
file - `seq arm check <folder>` prints it, or says each rule the file breaks.

    @seq.arm(name="my-arm-user", model="arm.urdf")      # base, joint_1..N, link_1..N, hand, tcp, gripper, wrist_camera
    class MyArm_user:
        pass

An arm's JSON carries its kinematics whole - each joint placed in its chain, its hand, its tcp, its wrist camera - so
a real robot reads that alone; a file with no meshes is a real arm's ("meshes": false), and a benchmark that builds
a simulation takes one with them. A benchmark reads the file itself by its fixed names: `seq.arm.read_gs_urdf(path)`,
and `seq.arm.check_gs_urdf(path)` says each rule a file breaks.

WHY `of`: a benchmark's default arm is written by its id, and the platform hands it the arm whole; `of` makes the two
one type, so the code after it reads one kind of thing.
WHY an arm is read from its model file, never typed: a joint order or a limit that differs between its JSON and the
file a simulator loads is a wrong action with no error. WHY fixed names: which joint drives the gripper, which end of
its travel is open and which frame a grasp is measured from are the file's own names (gripper's lower limit closed,
tcp), so none of them is guessed or said twice. WHY its gripper's
kind and where it starts are said on the decorator: a URDF says neither - by its joints, a three-finger hand whose
fingers have more than one each is a linkage - so its author says them; a kind not said is taken by its joints, and
noted.



"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import pathlib
import re
import sys
from dataclasses import dataclass
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple, Union

from seq.errors import SeqAuthoringError

__all__ = ["ARM_ATTR", "FAMILIES", "NEEDS", "ROBOSUITE", "ArmCard", "ArmDeclaration", "ArmFits", "GsArm", "GsGripper",
           "arm", "card_of", "check_gs_urdf", "check_report", "read_gs_urdf"]



FAMILIES = ("mujoco", "urdf", "usd")


NEEDS = ("wrist_camera", "gripper", "two_fingers")


_PLACE = ("parent", "child", "origin", "axis")

_ID = re.compile(r"[a-z0-9][a-z0-9-]{1,39}")


_MADE = re.compile(r"([a-z0-9][a-z0-9-]{1,39})\+([a-z0-9][a-z0-9-]{1,39})")


ARMS_DIR, ARMS_ROOT = "/opt/seq/arms", "SEQ_ARMS_ROOT"

ARM_ATTR = "__seq_arm__"


class ArmCard:
    """One arm as the platform holds it, and its model files on this machine. `card`: the arm as its JSON says it, an
    `id` at the least; `models`: each simulation family's model file here, where the platform placed one; `left` and
    `right`: a pair's two arms, each an ArmCard of its own - the arms its `pair` names - where it is handed them, or
    one arm twice (an eval's `piper:2`), each the arm itself."""

    def __init__(self, card: Mapping[str, Any], models: Optional[Mapping[str, Union[str, os.PathLike]]] = None, *,
                 left: Optional[ArmCard] = None, right: Optional[ArmCard] = None) -> None:
        arm_id = card.get("id") if isinstance(card, Mapping) else None
        made = _MADE.fullmatch(arm_id) if isinstance(arm_id, str) else None
        if not isinstance(arm_id, str) or not (_ID.fullmatch(arm_id) or made):
            raise ValueError(f"an arm's id is lowercase letters, digits and dashes, 2 to 40 of them, never a dash first "
                             f"- not {arm_id!r}")
        pair = card.get("pair") if isinstance(card.get("pair"), Mapping) else {}
        if made and (pair.get("left"), pair.get("right")) != (made[1], made[2]):
            raise ValueError(f"arm {arm_id} is two arms named by their sides, <left>+<right>: its pair is "
                             f"{made[1]} and {made[2]}")
        other = sorted(set(models or {}) - set(FAMILIES))
        if other:
            raise ValueError(f"model files for {', '.join(other)}: an arm's are for {', '.join(FAMILIES)}")
        if (left is None) != (right is None):
            raise ValueError(f"arm {arm_id}: a pair's arms are its left and its right, both or neither")
        if left is not None and "pair" not in card and not left.id == right.id == arm_id:
            raise ValueError(f"arm {arm_id} is one arm, with no pair: its left and its right are itself twice "
                             f"({arm_id}:2), or none - not {left.id} and {right.id}")


        if any(not isinstance(j, Mapping) or any(j.get(k) is None for k in _PLACE) for j in card.get("joints") or ()):
            raise ValueError(f"arm {arm_id} says its joints and not where each sits in its chain ({', '.join(_PLACE)}): "
                             "an arm's URDF says both, and seq arm check reads them from it")
        self.card: dict = dict(card)
        self._models = {family: pathlib.Path(path) for family, path in (models or {}).items()}
        self.left: Optional[ArmCard] = left
        self.right: Optional[ArmCard] = right

    @classmethod
    def of(cls, arm: Union[ArmCard, Mapping[str, Any], str]) -> ArmCard:
        """`arm` as an ArmCard: one as it is; an arm's JSON, with no model file here; an id alone, as an arm of that id
        and nothing more - a benchmark's default arm, which it writes by its id."""
        if isinstance(arm, ArmCard):
            return arm
        if isinstance(arm, str):
            return cls({"id": arm})
        if isinstance(arm, Mapping):
            return cls(arm)
        raise TypeError(f"an arm is a seq.ArmCard, the dict one is made of or its id, not {type(arm).__name__}")

    @property
    def id(self) -> str:
        """The arm's id, as `--arm` and `@seq.policy(arm=...)` name it."""
        return self.card["id"]

    def model_path(self, family: str) -> pathlib.Path:
        """The arm's model file for `family` - mujoco, urdf or usd - on this machine; refused, saying the families it
        has here, where it has none for that one."""
        if family not in FAMILIES:
            raise ValueError(f"no family {family!r}: an arm's model files are for {', '.join(FAMILIES)}")
        if family not in self._models:
            raise LookupError(f"arm {self.id} has no {family} model file here "
                              f"(it has: {', '.join(sorted(self._models)) or 'none'})")
        return self._models[family]

    def __repr__(self) -> str:
        return f"ArmCard({self.id!r})"


def placed(card: Mapping[str, Any]) -> dict:
    """Each simulation family's model file of `card` on this machine - the first the arm names of that family that is
    here - in the arm's folder (ARMS_DIR, or ARMS_ROOT's), at the path the arm names; a family with none here left
    out."""
    root = os.environ.get(ARMS_ROOT, "").strip()
    folder = (pathlib.Path(root, "arms") if root else pathlib.Path(ARMS_DIR)) / str(card.get("id"))
    found: dict = {}
    for model in card.get("models") or []:
        family, path = model.get("family"), pathlib.PurePosixPath(str(model.get("path") or ""))
        if family not in FAMILIES or family in found or path.is_absolute() or ".." in path.parts:
            continue
        if (folder / path).is_file():
            found[family] = folder / path
    return found


def said_on_act(said: Mapping[str, Any]) -> ArmCard:
    """The ArmCard of an arm as a robot's acts say it (the platform's contract's ActArm: connect(arm=)): the arm, with
    its model files here (placed), and two arms' left and right, each one of its own."""
    sides = {side: ArmCard(said[side], placed(said[side])) for side in ("left", "right")
             if isinstance(said.get(side), Mapping)}
    return ArmCard(said["card"], placed(said["card"]), **sides)


class ArmFits:
    """What a benchmark's arm parameter takes, beside its type - `Annotated[seq.ArmCard, seq.ArmFits(families=("urdf",),
    needs=("wrist_camera",), arms=("franka-panda", "ur5e"))]`: the simulation families whose model file it reads, what
    it needs of an arm (its `wrist_camera`; a `gripper`, of any kind; `two_fingers`, a gripper that closes two on a
    thing, never one jaw), and the arms it builds, by their ids, where it cannot build any - an eval of an arm
    without them, or of another, is refused before it starts. `builds`: the arms it builds itself, from its own models
    (LIBERO's six, robosuite's), taken whatever their own model files and meshes; any other arm needs a model file of
    its families with its meshes. The benchmark builds the arm a policy was made for and the policy runs on it there as
    it is: nothing converts one arm into another. Each left out: any family the benchmark's engine reads, nothing more,
    any arm, and none it builds itself."""

    def __init__(self, families: tuple = (), needs: tuple = (), arms: tuple = (), builds: tuple = ()) -> None:
        other = sorted(set(families) - set(FAMILIES))
        if other:
            raise ValueError(f"families {', '.join(other)}: an arm's model files are for {', '.join(FAMILIES)}")
        other = sorted(set(needs) - set(NEEDS))
        if other:
            raise ValueError(f"needs {', '.join(other)}: a benchmark may need an arm's {', '.join(NEEDS)}")
        bad = [a for a in arms if not (isinstance(a, str) and _ID.fullmatch(a))]
        if bad:
            raise ValueError(f"arms {', '.join(map(repr, bad))}: each is an arm's id - lowercase letters, digits and "
                             "dashes, 2 to 40 of them, never a dash first")
        bad = [a for a in builds if not (isinstance(a, str) and _ID.fullmatch(a))]
        if bad:
            raise ValueError(f"builds {', '.join(map(repr, bad))}: each is an arm's id - lowercase letters, digits and "
                             "dashes, 2 to 40 of them, never a dash first")
        self.families, self.needs = tuple(families), tuple(needs)
        self.arms, self.builds = tuple(arms), tuple(builds)


@dataclass(frozen=True)
class ArmDeclaration:
    """What @seq.arm(...) said of an arm - its id and its GS arm URDF's path, its title, maker, mount, home and its
    gripper's kind where it said them - and the folder of the file that said it, where that path starts."""

    name: str
    model: str
    folder: pathlib.Path
    title: Optional[str] = None
    maker: Optional[str] = None

    mount: Optional[Tuple[float, float, float]] = None

    home: Optional[Tuple[float, ...]] = None

    gripper: Optional[str] = None


def arm(name: str, *, model: str, title: Optional[str] = None, maker: Optional[str] = None,
        mount: Optional[dict] = None, home: Optional[Sequence[float]] = None,
        gripper: Optional[str] = None) -> Callable[[type], type]:
    """@seq.arm(name, model=...) on a class: an arm of your own, read from its GS arm URDF - `seq arm check`
    prints it.

    `name`: its id, as `--arm` and `@seq.policy(arm=...)` name it. `model`: its GS arm URDF (.urdf), its path from the
    class's file's folder - its joints base to tip, each placed in its chain, its gripper's two ends, its hand, its
    tcp, its wrist camera and whether it has meshes are read from it by their fixed names; check_gs_urdf says each rule
    a file breaks. `title`: what a list of arms calls it ("Franka Panda"), the arm's name - its id where none is said;
    `maker`: who makes it ("Franka Robotics"), where said. `mount`: how its base is turned so that the arm faces its
    work along +x, `{"rpy": [roll, pitch, yaw]}` in radians - said where its model's own +x does not face the work
    (one that reaches back along -x: `{"rpy": [0, 0, 3.14159]}`). `home`: where it starts, each joint's value base to
    tip - radians, metres for a prismatic joint - a pose clear of a table, which a benchmark sets before its first
    step; each within its joint's limits. `gripper`: its gripper's kind - two-finger, three-finger, one-jaw, linkage,
    suction or none - where said; not said, it is taken by its joints, the gripper and its followers (one a one-jaw,
    two a two-finger, three a three-finger, more a linkage; no gripper joint, none), and `seq arm check` notes it. A
    suction cup, or none, has no gripper joint in its file; every other kind is driven by one.
 


"""
    if not isinstance(name, str) or not _ID.fullmatch(name):
        raise SeqAuthoringError(f"@seq.arm(name={name!r}): an arm's name is its id - lowercase letters, digits and "
                                "dashes, 2 to 40 of them, never a dash first (my-arm-user)")
    if not isinstance(model, str) or pathlib.PurePath(model).suffix.lower() != ".urdf":
        raise SeqAuthoringError(f"@seq.arm(model={model!r}): its model file is a GS arm URDF (.urdf), its path from "
                                "the folder of the class's file")
    for said, value in (("title", title), ("maker", maker)):
        if value is not None and not (isinstance(value, str) and value.strip() and len(value) <= _WORDS):
            raise SeqAuthoringError(f"@seq.arm({said}={value!r}): its {said} is words, 1 to {_WORDS} characters")
    turn = None
    if mount is not None:
        rpy = mount.get("rpy") if isinstance(mount, dict) and set(mount) == {"rpy"} else None
        if not (isinstance(rpy, (list, tuple)) and len(rpy) == 3 and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in rpy)):
            raise SeqAuthoringError(f"@seq.arm(mount={mount!r}): how its base is turned is "
                                    '{"rpy": [roll, pitch, yaw]}, three finite numbers in radians')
        turn = (float(rpy[0]), float(rpy[1]), float(rpy[2]))
    start = None
    if home is not None:
        if not (isinstance(home, (list, tuple)) and 1 <= len(home) <= _JOINTS and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in home)):
            raise SeqAuthoringError(f"@seq.arm(home={home!r}): where it starts is each joint's value base to tip, 1 to "
                                    f"{_JOINTS} finite numbers - radians, metres for a prismatic joint")
        start = tuple(float(v) for v in home)
    if gripper is not None and gripper not in _KINDS:
        raise SeqAuthoringError(f"@seq.arm(gripper={gripper!r}): its gripper's kind is one of "
                                f"{', '.join(_KINDS[:-1])} or {_KINDS[-1]}")

    def mark(cls: type) -> type:
        if not isinstance(cls, type):
            raise SeqAuthoringError(f"@seq.arm(name={name!r}) decorates a class, not {type(cls).__name__}")
        try:
            where = inspect.getsourcefile(cls)
        except TypeError:
            where = None
        folder = pathlib.Path(where).resolve().parent if where else pathlib.Path.cwd()
        setattr(cls, ARM_ATTR, ArmDeclaration(name, model, folder, title=title, maker=maker, mount=turn, home=start,
                                              gripper=gripper))
        return cls

    return mark



_WORDS = 80

_JOINTS = 64

_KINDS = ("two-finger", "three-finger", "one-jaw", "linkage", "suction", "none")



_BY_JOINTS = {1: "one-jaw", 2: "two-finger", 3: "three-finger"}


def card_of(cls: type) -> Tuple[Optional[dict], List[str], List[str]]:
    """The arm an @seq.arm class makes, `(card, hints, problems)` - `card` its JSON: read from its GS arm URDF, held to
    its rules first (check_gs_urdf: each rule it breaks a line of `problems`, and no arm) - its joints base to tip,
    each placed in its chain, its gripper, its hand, its tcp, its wrist camera, its reach, whether it has meshes and the
    file itself (its path and sha256), each guess a line of `hints` - checked as the platform checks an arm
    (sequence-base's presets.arm.ArmCard), its sha256 its own."""
    decl = cls.__dict__.get(ARM_ATTR)
    if not isinstance(decl, ArmDeclaration):
        raise SeqAuthoringError(f"{cls.__name__} is not decorated @seq.arm")
    from sequence_ai.eval.embodiments import arm_reach, gs_urdf

    path = decl.folder / decl.model
    if not path.is_file():
        return None, [], [f"{path}: no such file"]
    problems = gs_urdf.check(str(path))
    if problems:
        return None, [], problems
    got, placed = gs_urdf.read(str(path)), gs_urdf.chain(str(path))
    hints: List[str] = []
    if got.gripper is None:
        kind = decl.gripper or "none"
        gripper = {"id": "none" if kind == "none" else f"{decl.name}-gripper", "kind": kind}
    else:
        joints = 1 + len(got.gripper.mimic)
        kind = decl.gripper or _BY_JOINTS.get(joints, "linkage")
        gripper = {"id": f"{decl.name}-gripper", "kind": kind, "drive": "gripper", "closed": got.gripper.closed,
                   "open": got.gripper.open}
        if decl.gripper is None:
            hints.append(f"gripper: taken as {kind} from its {joints} joint(s), gripper and its followers")


    card: dict = {"card": 1, "id": decl.name, "name": decl.title or decl.name, "arms": 1, "dof": len(got.joints),
                  "joints": placed["joints"], "gripper": gripper, "hand": placed["hand"], "tcp": placed["tcp"],
                  "meshes": got.meshes,
                  "models": [{"kind": "urdf", "family": "urdf", "path": decl.model,
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}]}
    if decl.maker is not None:
        card["maker"] = decl.maker
    if placed["wrist_camera"] is not None:
        card["wrist_camera"] = placed["wrist_camera"]
    if decl.mount is not None:
        card["mount"] = {"rpy": list(decl.mount)}
    if decl.home is not None:
        card["home"] = list(decl.home)


    reach = arm_reach.reach(arm_reach.chain(arm_reach.arm_model(card, 0, str(path))))
    card["reach_m"] = round(round(reach, 9), 3)
    card["hints"] = hints
    try:
        from sequence_base.presets.arm import ArmCard as _Card, card_sha256
    except ImportError:
        return None, hints, ["checking an arm takes sequence-base: Python 3.10 or later, pip install -U sequence-base"]
    card["sha256"] = card_sha256(card)
    try:
        _Card.model_validate(card)
    except ValueError as exc:
        return None, hints, [f"it is refused: {_refusal(exc)}"]
    return card, hints, []


def _refusal(exc: Exception) -> str:
    """A model's refusal as one line: its first error, where it is and what it says."""
    errors = getattr(exc, "errors", None)
    if callable(errors):
        first = errors()[0]
        at = ".".join(str(p) for p in first.get("loc", ()))
        return f"{at}: {first.get('msg')}" if at else str(first.get("msg"))
    return str(exc)


def check_report(args: Any) -> int:
    """`seq arm check <folder> [--name NAME]`: the folder's @seq.arm class (a file of it, too), the arm printed as JSON
    and what was guessed in making it, each a note; or what keeps it from being an arm, each a line. 0 with an arm,
    2 without."""
    from seq.loading import load_folder

    try:
        _, cls = load_folder(args.folder, getattr(args, "name", None), verb="arm check")
    except SeqAuthoringError as exc:
        print(f"seq arm check: {exc}", file=sys.stderr)
        return 2
    card, hints, problems = card_of(cls)
    for line in hints:
        print(f"note: {line}", file=sys.stderr)
    for line in problems:
        print(f"seq arm check: {line}", file=sys.stderr)
    if card is None:
        return 2
    print(json.dumps(card, indent=2))
    return 0




_GS = {"read_gs_urdf": "read", "check_gs_urdf": "check", "GsArm": "GsArm", "GsGripper": "GsGripper"}


def __getattr__(name: str) -> Any:
    """ROBOSUITE: each of robosuite's arms by its id ({"franka-panda": "Panda", ...}), the one table of them
    (sequence_ai.eval.embodiments.robosuite_arms); read_gs_urdf, check_gs_urdf, GsArm and GsGripper: a GS arm URDF's
    reader and its rules (sequence_ai.eval.embodiments.gs_urdf) - each read when asked for, so that `import seq` loads
    no engine and no numpy."""
    if name == "ROBOSUITE":
        from sequence_ai.eval.embodiments.robosuite_arms import ROBOSUITE

        return ROBOSUITE
    if name in _GS:
        from sequence_ai.eval.embodiments import gs_urdf

        return getattr(gs_urdf, _GS[name])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
