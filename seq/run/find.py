"""
Step 1 of `sequence run`: which arm and which cameras of this computer the policy was recorded with. No motor is written
to and nothing is billed.

In one sentence: the LeRobot in this terminal → the ports with an arm on them, of which the one that works by itself
(its calibration file says so) → the units its joints were recorded in, and whether it was calibrated again since → each
of the policy's cameras, by what it saw in the recordings.

WHY each doubt is a question: a leader taken for its follower, two cameras the wrong way round, degrees read as -100 to
100 raise no error anywhere. The arm moves wrong, or it only misses, and nobody finds out why.
"""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from seq.run import lerobot_here
from seq.run.kept import Answers
from seq.run.needs import DEGREES, PERCENT, Needs, same_calibration, units_of
from seq.run.robot import Arm, Cameras, Halt, Picture

Ask = Callable[[Sequence[str], Sequence[str]], int]
Say = Callable[..., None]


def lerobot_of(again: str) -> Any:
    """The LeRobot in this terminal. Halt says where else it is, or how to install it."""
    here = lerobot_here.here()
    if here is not None and here.drives:
        return here
    lerobot = f'    {lerobot_here.installs(Path(sys.prefix))} "lerobot[feetech]"'
    if here is not None:
        raise Halt("LeRobot is here, without the part that talks to this arm's motors. Paste these:", "",
                   lerobot, f"    {again}")
    other = lerobot_here.elsewhere()
    if other:
        there = other[0]
        enter = f"conda activate {there.name}" if there.conda else f"source {there.path}/bin/activate"
        raise Halt(f'LeRobot is not in this terminal, and it is what talks to your arm. It is in "{there.name}". '
                   "Paste these:", "", f"    {enter}", f"    {lerobot_here.updates(there.path)}", f"    {again}")
    raise Halt("LeRobot is not on this computer, and it is what talks to your arm. Paste these:", "",
               lerobot, f"    {again}")


@dataclass(frozen=True)
class Here:
    """The arm the policy moves, on this computer."""

    arm: Arm
    which: str
    units: str = ""
    found: Any = None


def arm_of(lerobot: Any, kind: Any, needs: Needs, answers: Answers, ask: Ask, say: Say) -> Here:
    """The arm the policy moves, open and as it lies."""
    from seq.run import arms

    strange = [n for joints in (needs.state, needs.action) for n in joints.names if n not in kind.joints]
    if strange:
        raise Halt(f"Your recordings have a joint this arm has not: {strange[0]}.")
    ports = arms.look(lerobot, kind)
    unknown = [p for p in ports if p.state == "unknown board"]
    if unknown and not any(p.state == "arm" for p in ports):
        port = unknown[0].port
        if ask([f"Is {port} your arm? A printer or another machine there would be disturbed."], ["yes", "no"]) == 0:
            ports = arms.look(lerobot, kind, ports=[port])
    found = _chosen([p.arm for p in ports if p.state == "arm"], answers, ask)
    if found is None:
        raise _none(ports)
    if found.missing:
        raise Halt(_missing(found.missing, len(kind.motors)))
    if not found.calibrated:
        raise Halt(f"{_name(found, 'The')} is not calibrated: its motors do not know where its joints are, and it "
                   "would go to the wrong places. Paste this, and do what it says:", "",
                   "    lerobot-calibrate --robot.type="
                   f"{'so100_follower' if needs.robot == 'so100_follower' else 'so101_follower'} "
                   f"--robot.port={found.port} --robot.id={found.name or 'my_arm'}", "",
                   "Once that is done, turn the arm's own power off and on again.")
    units = _units(needs, answers, ask)
    body = [not name.endswith("gripper.pos") for name in needs.state.names]
    counts = [found.counts[kind.joints.index(name)] for name in needs.state.names]
    if same_calibration(needs.state, units, body, counts) is False and not _anyway(found, answers, ask):
        raise Halt("Nothing was changed. Record and train again with the arm as it is calibrated now.")
    arm = arms.open_arm(lerobot, kind, found, units)
    say(f"       {'arm':<15} {_name(found)}, all {len(counts)} motors answer"
        + ("" if arm.loose() else ". It is holding itself up since last time"))
    return Here(arm, f"{units} {_marks(found)}", units, found)


def leader_of(lerobot: Any, kind: Any, found: Any) -> Optional[Any]:
    """The arm moved by hand that `found` was recorded with, plugged in as well: arms.Found. None: no other arm is."""
    from seq.run import arms

    there = [p.arm for p in arms.look(lerobot, kind) if p.arm is not None and p.arm.port != found.port]
    return next((arm for role in ("leader", None) for arm in there if arm.role == role), None)


def _chosen(found: List[Any], answers: Answers, ask: Ask) -> Optional[Any]:
    """The arm that works by itself; None where no arm is there."""
    working = [a for a in found if a.role == "follower"]
    for arm in (a for a in found if a.role is None):
        if answers.said.get("arm") == _marks(arm) or not working and ask(
                [f"Is the arm on {arm.port} the one that works by itself, or the one you move by hand?"],
                ["by itself", "by hand"]) == 0:
            answers.keep(arm=_marks(arm))
            working.append(arm)
    if len(working) > 1:
        known = [a for a in working if _marks(a) == answers.said.get("arm")]
        if len(known) == 1:
            return known[0]
        which = ask(["Two arms here could be it. Which one works by itself?"], [_name(a) for a in working[:9]])
        answers.keep(arm=_marks(working[which]))
        return working[which]
    if not working and found:
        raise Halt(f"The arm plugged in is {_name(found[0])}, the one you move by hand. "
                   "Plug in the one that works by itself.")
    return working[0] if working else None


def _marks(arm: Any) -> List[int]:
    """What tells this arm from another one tomorrow, on whichever port: its calibration, which is in its motors."""
    return [int(n) for n in arm.marks]


def _name(arm: Any, the: str = "the") -> str:
    return arm.name or f"{the} arm on {arm.port}"


def _none(ports: Sequence[Any]) -> Halt:
    """Why there is no arm to use, by what each port said."""
    by = {p.state: p for p in ports}
    if "busy" in by:
        return Halt("Another program is using the arm. Close it: a terminal with sequence run, lerobot-record "
                    "or lerobot-teleoperate, most likely.")
    if "no permission" in by:
        return Halt("This computer does not let you use the arm's USB port yet. Paste this, it asks for your password:",
                    "", f"    sudo chmod 666 {by['no permission'].port}")
    if "no power" in by:
        return Halt("The arm's USB cable is in, but none of its motors answer. Turn on the arm's own power: the USB "
                    "cable does not power the motors.")
    return Halt("No arm is plugged into this computer. It needs two cables: USB to the computer, and its own power.")


def _missing(missing: Sequence[Tuple[str, int]], motors: int) -> str:
    first, count = missing[0]
    names = " and ".join(name for name, _ in missing)
    where = (f"the {_nth(count)} counted from the base" if len(missing) == 1
             else f"the {_nth(count)} to the {_nth(missing[-1][1])} counted from the base")
    cable = ("the cable between its board and the 1st motor" if count == 1
             else f"the cable between the {_nth(count - 1)} and the {_nth(count)} motor")
    return (f"{motors - len(missing)} of the arm's {motors} motors answer. {names} "
            f"{'does' if len(missing) == 1 else 'do'} not, {where}. Turn the arm's power off, push in both ends of "
            f"{cable}, and turn it on.")


def _nth(n: int) -> str:
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n, 'th')}"


def _units(needs: Needs, answers: Answers, ask: Ask) -> str:
    known = needs.state.units or needs.action.units
    for joints in (needs.state, needs.action):
        known = known or units_of(joints, [not name.endswith("gripper.pos") for name in joints.names])
    if known is None and needs.robot in ("so100_follower", "so101_follower"):
        known = PERCENT
    was, recording = answers.said.get("units"), answers.said.get("recording") or {}
    under_way = recording and (answers.said.get("added") or [None])[0] != recording.get("id")
    if known is None and (answers.did()[0] or under_way):
        known = was
    if known not in (DEGREES, PERCENT):
        here = lerobot_here.here()
        newer = here is not None and here.release >= (0, 4, 4)
        days = ["before March 2026 (LeRobot older than 0.4.4", "in March 2026 or later (LeRobot 0.4.4 or newer"]
        wrong = (f"You picked {1 + (was == DEGREES)} last time. If the arm reached a centimeter or two beside "
                 "everything, pick the other one.") if was else (
                 "If you pick the wrong one, the arm reaches a centimeter or two beside everything. Then run this "
                 "again, and pick the other one.")
        known = (PERCENT, DEGREES)[ask(["When did you record?", wrong], [
            f"{day}{', as on this computer' * (here is not None and at == newer)})" for at, day in enumerate(days)])]
        answers.keep(units=known)
    return known


def _anyway(found: Any, answers: Answers, ask: Ask) -> bool:
    if answers.said.get("calibrated_again") == _marks(found):
        return True
    if ask([f"{_name(found, 'The')} was calibrated again after you recorded. It learned with the old calibration, so "
            "it can now miss", "by a centimeter or more. To be exact, record and train again."],
           ["go on anyway (nothing moves yet)", "leave it"]) != 0:
        return False
    answers.keep(calibrated_again=_marks(found))
    return True


class Eyes:
    """The policy's cameras (robot.py), open. `left`: the one that was taken because it was the only one left, and its
    picture showed nothing of its recordings: one on the arm sees something else until the arm is where they begin."""

    def __init__(self, cameras: Cameras, left: Optional[Tuple[Any, Any, int]] = None) -> None:
        self._cameras, self.left = cameras, left
        self._more, self._told = 0, left is None

    def latest(self) -> Dict[str, Picture]:
        pictures = self._cameras.latest()
        key = self.left[0].key if self.left is not None else ""
        if self._more and key in pictures:
            was = pictures[key]
            pictures[key] = Picture(np.ascontiguousarray(np.rot90(was.image, -self._more)), was.at)
        return pictures

    def close(self) -> None:
        self._cameras.close()

    def there(self, needs: Needs, samples: Mapping[str, Sequence[np.ndarray]], answers: Answers, ask: Ask) -> bool:
        """Whether the one that was left is the one it was taken for, now that the arm stands where the recordings
        begin: by its picture, else by who looks at it."""
        from seq.run import cameras as eyes

        if self._told or self.left is None:
            return True
        camera, seen, turns = self.left
        now = self.latest().get(camera.key)
        if now is None:
            return True
        found = eyes.match([eyes.Seen(seen.where, seen.name, now.image)], [camera], samples, {}).of.get(camera.key)
        if found is None and _asked(needs.policy, camera, samples.get(camera.key, ()),
                                    [eyes.Seen(seen.where, seen.name, now.image)], ask) is None:
            return False
        self._more = found[1] if found is not None else 0
        self._told = True
        _keep(answers, camera.key, seen, (turns + self._more) % 4)
        return True


def cameras_of(needs: Needs, samples: Mapping[str, Sequence[np.ndarray]], answers: Answers, ask: Ask,
               say: Say) -> Eyes:
    """The policy's cameras among those of this computer, open."""
    from seq.run import cameras as eyes

    wanted = needs.cameras
    if not wanted:
        raise Halt(f"{needs.policy} reads no camera, and sequence run drives an arm by what it sees.")
    largest = max(wanted, key=lambda c: c.height * c.width)
    seen = eyes.look(largest.height, largest.width, needs.hz)
    there = [s for s in seen if s.image is not None]
    if len(there) < len(wanted):
        names = " and ".join(c.name for c in wanted)
        broken = [s for s in seen if s.image is None and s.why]
        raise Halt(f"It looks through {len(wanted)} camera{'s' * (len(wanted) > 1)}, {names}, and this computer has "
                   f"{len(there) or 'none'}" + (" that work" if broken else "") + ". "
                   + (" ".join(f"{s.name}: {s.why}" for s in broken) if broken else "Plug in the other one."))
    kept = {}
    for camera in wanted:
        said, image = (answers.said.get("cameras") or {}).get(camera.key), answers.picture(camera.key)
        if said and image is not None:
            kept[camera.key] = eyes.Kept(where=said["where"], name=said["name"], turns=said["turns"], image=image)
    match = eyes.match(there, wanted, samples, kept)
    chosen, last = dict(match.of), None
    untold = [s for s in there if all(s is not taken for taken, _ in chosen.values())]
    if needs.any_order and len(there) == len(wanted) > len(chosen):
        for camera, taken in zip((c for c in wanted if c.key not in chosen), untold):
            chosen[camera.key] = taken, eyes.turns_of(taken, samples.get(camera.key, ()))
        say(f"       {'cameras':<15} {len(wanted)}, and either way round is fine")
        wanted = ()
    for camera in wanted:
        said = "matched to a camera in your recordings"
        if camera.key not in chosen:
            left = [s for s in there if all(s is not taken for taken, _ in chosen.values())]
            pictures = samples.get(camera.key, ())
            if pictures and match.of and len(left) == 1 and len(chosen) == len(wanted) - 1:
                chosen[camera.key] = left[0], eyes.turns_of(left[0], pictures)
                last, said = camera, "the other one. It is looked at again where your recordings begin"
            else:
                which = _asked(needs.policy, camera, pictures, left, ask)
                if which is None:
                    raise Halt(f"Then {not_there(camera, bool(pictures))}")
                chosen[camera.key], said = (which, eyes.turns_of(which, pictures)), "as you said"
        say(f"       {camera.name + ' camera':<15} {said}")
    opened = eyes.open_cameras(chosen, needs.cameras, needs.hz)
    for key, (s, turns) in chosen.items():
        if last is None or key != last.key:
            _keep(answers, key, s, turns)
    return Eyes(opened, None if last is None else (last, *chosen[last.key]))


def not_there(camera: Any, shown: bool = True) -> str:
    """`shown`: what it saw in the recordings was there to look at."""
    if not shown:
        return f"the {camera.name} camera is not plugged in. Plug it in, and stand it where it was when you recorded."
    return (f"the {camera.name} camera stands somewhere else than when you recorded, or it is not plugged in. Put it "
            "back so that it shows what the left picture shows.")


def _keep(answers: Answers, key: str, seen: Any, turns: int) -> None:
    """Which camera of this computer is `key`, known the next time by what it saw today as the arm lay."""
    cameras = {**(answers.said.get("cameras") or {}), key: {"where": seen.where, "name": seen.name, "turns": turns}}
    answers.keep(cameras=cameras)
    answers.keep_picture(key, seen.image)


def _asked(policy: str, camera: Any, samples: Sequence[np.ndarray], seen: Sequence[Any], ask: Ask) -> Optional[Any]:
    """Which one is `camera`, asked over a picture of them all; None for none of them."""
    from seq.run import cameras as eyes

    at = Path.cwd() / f"{policy}-{camera.name}.png"
    eyes.sheet(camera, samples, seen).save(at)
    opened = shown(at)
    which = ask([f'Which of these shows the same as "{camera.name}" in your recordings?' if samples else
                 f'Which of these is "{camera.name}"?',
                 f"The pictures are in {'a window that just opened, and in ' if opened else ''}{at}"],
                [f"{'ABCDEFGH'[i]}" for i in range(min(len(seen), 8))] + ["none of them"])
    return seen[which] if which < min(len(seen), 8) else None


def shown(path: Union[Path, str]) -> bool:
    """A picture, a folder or a page, shown by whatever shows those here. False over ssh and on a computer with no screen."""
    if sys.platform != "darwin" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    try:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return False
    return True
