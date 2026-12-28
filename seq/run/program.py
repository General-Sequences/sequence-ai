"""
For a robot `sequence run` does not drive: a program that does, beside whoever typed the command, with everything the
recordings say filled in - its joints in order and in their units, how far and how fast each goes, its cameras, its
goals a second - and two functions left: how that robot is read, and how it is moved.

In one sentence: Needs → whether its answers are places for the joints to go to (_places) → the table of its joints →
the program, which shows where the robot is beside where the recordings had it, takes it slowly to where they begin, and
then follows the policy no faster and no further than they went.

WHY what comes from the recordings goes in as literals of Python, or stripped to plain words (_plain): they may be
somebody else's, off the internet, and whoever runs this program runs all that is in it.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence

import numpy as np

from seq.run.needs import Joints, Needs

_PROGRAM = '''\
"""
<policy> on your <robot>. Fill in read() and move(), then run this file:  python <file>

The robot goes no further and no faster than it did in your recordings. Ctrl-C stops it.
"""
import time

import cv2  # pip install opencv-python
import numpy as np
import sequence_ai  # pip install sequence-ai

<tables>
CAMERAS = {  # which camera of this computer it is, 0, 1, 2 ..., then how wide and how high its pictures are
<cameras>
}
<task>HZ = <hz>  # goals a second

# Connect to your robot here, the way its own Python library does it.


def read():
    """<read>"""
    raise NotImplementedError("read() is yours to fill in")


def move(goal):
    """<move>"""
    # Universal Robots: servoJ, and servoStop when none comes for <late> s.
    raise NotImplementedError("move() is yours to fill in")


# ---- Nothing below is left to fill in. ----
<columns>
eyes = {}


def look(name):
    """What a camera sees now. It keeps up to four old pictures, and gives those first: the fifth is new."""
    for _ in range(5):
        if not eyes[name].grab():
            raise SystemExit(f"Camera {CAMERAS[name][0]} sends no picture for {name}. Is it another number in CAMERAS?")
    return cv2.cvtColor(cv2.resize(eyes[name].retrieve()[1], CAMERAS[name][1:]), cv2.COLOR_BGR2RGB)


def observe():
    """What the policy is sent each time it is asked."""
    return {<state><prompt>, **{name: look(name) for name in CAMERAS}}


now = np.array(read(), float)
if len(now) != len(<reads>):
    raise SystemExit(f"read() gave {len(now)} numbers, and <reads> has {len(<reads>)}.")
for name, at, low, high in zip(<reads>, now, <low>, <high>):
    print(f"{name:><wide>} is at {at:9.3f}, and was between {low:.3f} and {high:.3f} in your recordings")
far = np.maximum(<high> - <low>, np.median(<high> - <low>)) / 2
if not ((<low> - far <= now) & (now <= <high> + far)).all():
    raise SystemExit("That is far from your recordings. Are the order and the units of read() theirs? If they are, "
                     "bring the robot closer to where it was.")
for name, (number, width, height) in CAMERAS.items():
    eyes[name] = cv2.VideoCapture(number)
    eyes[name].set(cv2.CAP_PROP_FRAME_WIDTH, width)
    eyes[name].set(cv2.CAP_PROP_FRAME_HEIGHT, height)
time.sleep(1)  # a camera just opened finds how bright the room is
for name in CAMERAS:
    picture = f"{name.replace('/', '_')}-now.jpg"
    cv2.imwrite(picture, look(name)[:, :, ::-1])
    print(f"{picture} is what {name} sees now: it has to look like your recordings")

print("Starting its GPU, <price>. The robot does not move yet.")
limits = {"unit": "as recorded", "low": LOW, "high": HIGH, "max_step": STEP}
try:
    with sequence_ai.connect(<name>, observe=observe, move=move, limits=limits, pictures="auto") as policy:
        try:
<begin>
            policy.reset(goal)
            while True:
                rows = policy.act()[<action>][:policy.action_chunk_replan_at]
                due = time.monotonic()
                for row in rows:
                    goal = goal + np.clip(np.clip(row, LOW, HIGH) - goal, -STEP, STEP)
                    policy.move(goal)
                    due = max(due + 1 / HZ, time.monotonic() + 0.8 / HZ)  # a late one is not made up for in a rush
                    while time.monotonic() < due:
                        time.sleep(0.002)  # a Mac wakes late from a longer sleep
        except KeyboardInterrupt:
            print("\\nStopped. Nothing more is sent to the robot.")
except (KeyboardInterrupt, sequence_ai.SequencesError) as why:
    raise SystemExit(f"\\nStopped. {why}")
'''


_PLACES = {
    "tables": '''\
# Its joints, <units>.
# No goal is below low or above high, or further than step from the one before: as far and as fast as the robot went in
# your recordings. They begin at start.
JOINTS = {
<joints>
}''',
    "read": "Return where the joints are now: <count> numbers, in the order and the units of JOINTS.",
    "move": '''\
goal is where each joint is to be: <count> numbers, in the order and the units of JOINTS. Send them there and return
    at once: the next goal comes 1/<hz> of a second later. After Ctrl-C, or once the internet is gone, none comes any
    more, and nothing else tells the robot to stop: it has to stop by itself, in here.''',
    "columns": "LOW, HIGH, STEP, START = np.array(list(JOINTS.values()), float).T",
    "reads": "JOINTS", "low": "LOW", "high": "HIGH",
    "begin": '''\
            while input("The robot goes slowly to where your recordings begin, then works by itself until Ctrl-C.\\n"
                        "Stand clear, with its stop button in reach. Type go and press Enter: ").strip() != "go":
                pass
            now = np.array(read(), float)
            count = int(max(10 * HZ, 2 * (np.abs(START - now) / STEP).max()))  # in 10 s, or half as fast as recorded
            for n in range(1, count + 1):
                move(now + (START - now) * n / count)
                time.sleep(1 / HZ)
            goal = START''',
}



_OTHER = {
    "tables": '''\
# What read() gives, in the order and the units of your recordings: between which numbers each was in them.
STATE = {
<states>
}
# What move() is given, in the order and the units of your recordings. No number is below low or above high, or changes
# by more than step from one goal to the next: as in your recordings.
ACTION = {
<joints>
}''',
    "read": "Return what your recordings have as the robot's state, now: <reading> numbers, as STATE has them.",
    "move": '''\
goal is what your recordings have as the robot's action: <count> numbers, as ACTION has them. Do what they mean and
    return at once: the next goal comes 1/<hz> of a second later. After Ctrl-C, or once the internet is gone, none comes
    any more, and nothing else tells the robot to stop: it has to stop by itself, in here.''',
    "columns": '''\
LOW, HIGH, STEP = np.array(list(ACTION.values()), float).T
LEAST, MOST = np.array(list(STATE.values()), float).T''',
    "reads": "STATE", "low": "LEAST", "high": "MOST",
    "begin": '''\
            goal = np.clip(policy.act()[<action>][0], LOW, HIGH)
            print("The first goal:", ", ".join(f"{name} {number:.4g}" for name, number in zip(ACTION, goal)))
            while input("Bring the robot to where your recordings begin. It is sent goals like this until Ctrl-C.\\n"
                        "Stand clear, with its stop button in reach. Type go and press Enter: ").strip() != "go":
                pass''',
}


def write(needs: Needs, folder: Path, why: str, samples: Optional[Mapping[str, Sequence[np.ndarray]]] = None,
          price: str = "") -> List[str]:
    """The program in `folder`, and what to say of it, `why` first. One written before, and filled in since, is left as
    it is. `samples`, as Platform.samples() has them: a picture of each camera's recordings is put beside it. `price`:
    its GPU's, as Price.said() has it."""
    ask = "Or ask us: https://app.generalsequences.com/support/"
    if any(numbers is None for numbers in (needs.action.low, needs.action.high, needs.state.low, needs.state.high,
                                           needs.max_step, needs.start)) or not needs.max_step.any():
        return [why, "Its recordings do not say how far and how fast each joint went. Nothing would keep the robot "
                "from going further, so no program was written for it.", ask]
    at = folder / f"{_file(needs)}.py"
    wrote = not at.exists()
    if wrote:
        at.write_text(program(needs, price), encoding="utf-8")
    for camera in needs.cameras:
        for picture in list((samples or {}).get(camera.key, ()))[:1]:
            from PIL import Image

            Image.fromarray(picture).save(folder / f"{re.sub('[^A-Za-z0-9_.-]', '_', camera.key)}-recorded.jpg")
    return [why, (f"So here is a program for it: {at.name}, in this folder. Your joints, cameras and limits are in it."
                  if wrote else f"The program for it is {at.name}, in this folder."),
            "Two functions in it are for whoever programs your robot: read(), where its joints are, and move(), which "
            "sends them to a goal. With both filled in:", "",
            "    export SEQUENCES_API_KEY=...    (your key: https://app.generalsequences.com/keys/)",
            f"    python {at.name}", "", ask]


def program(needs: Needs, price: str = "") -> str:
    state, action, start, most = needs.state, needs.action, needs.start, needs.max_step
    assert action.low is not None and action.high is not None and most is not None and start is not None
    order = _places(needs)

    rows = [action.low, action.high, np.where(most > 0, most, most[most > 0].min())]
    if order is not None:
        rows.append(np.clip(start.mean[order], action.low, action.high))
    numbers = "np.array(read(), np.float32)"
    if order is not None and order != sorted(order):
        numbers += f"[{[order.index(i) for i in range(len(order))]}]"
    names = action.names if order is not None else state.names
    said = {
        "policy": _plain(needs.policy), "name": _quoted(needs.policy), "robot": _plain(needs.robot) or "robot",
        "file": f"{_file(needs)}.py", "hz": f"{needs.hz:g}", "action": _quoted(action.key), "units": _units(action),
        "price": price or "billed by the second", "late": f"{max(0.2, 3 / needs.hz):.1f}",
        "count": str(len(action.names)), "reading": str(len(state.names)), "wide": str(max(map(len, names))),
        "state": f"{_quoted(state.key)}: {numbers}",
        "joints": _table(action, rows, ["low", "high", "step", "start"][:len(rows)]),
        "states": _table(state, [state.low, state.high], ["low", "high"]),
        "cameras": "\n".join(f"    {_quoted(c.key)}: ({i}, {c.width}, {c.height}),"
                             for i, c in enumerate(needs.cameras)),
        "prompt": f", {_quoted(needs.task_key)}: TASK" if needs.task_key else "", "task": _task(needs),
    }
    text = _PROGRAM
    for here in (_PLACES if order is not None else _OTHER, said):
        text = re.sub(r"<(\w+)>", lambda m, here=here: here.get(m[1], m[0]), text)
    return text


def _places(needs: Needs) -> Optional[List[int]]:
    """For each number of the action, which of the state's is the same joint, where the action says where each is to go
    to; None where anything leaves that in doubt: a program that took steps for places would send a robot its own pose
    as the first step.

    Where the training did not say, the recordings have to show it, of every joint: it was told to go where it went. A
    step from where it is lies around 0, whatever the joint. The same names, or else the same place in line."""
    state, action = needs.state, needs.action
    said = str(needs.mode or "").strip().lower()
    if said and not said.startswith(("absolute", "position")) or len(state.names) != len(action.names):
        return None
    same = set(state.names) == set(action.names)
    order = [state.names.index(name) if same else i for i, name in enumerate(action.names)]
    assert state.low is not None and state.high is not None and action.low is not None and action.high is not None
    low, high = state.low[order], state.high[order]
    wide = np.maximum(high - low, action.high - action.low)

    near = np.maximum(wide / 3, np.median(wide) / 20)
    there = (np.abs(low - action.low) <= near) & (np.abs(high - action.high) <= near)
    return order if there.all() else None


def _units(joints: Joints) -> str:
    """How the table's numbers are to be read. Where the recordings name no unit, what the numbers look like: every
    joint but a gripper within a turn either way."""
    if any(joints.words):
        return "in the order of your recordings, each in the unit beside it"
    assert joints.low is not None and joints.high is not None
    body = [not re.search("grip|finger|hand|claw|jaw", name.lower()) for name in joints.names]
    most = np.maximum(np.abs(joints.low), np.abs(joints.high))[body]
    look = " (they look like radians)" if most.size and 1 < most.max() < 6.3 else ""
    return "in the order and the units of your recordings" + look


def _table(joints: Joints, columns: Sequence[Any], heads: Sequence[str]) -> str:
    """A line a joint, its numbers under their heads, and its unit where the recordings say one."""
    cells = [heads] + [[f"{float(n):.4g}" for n in row] for row in zip(*columns)]
    wide = [max(len(row[i]) for row in cells) for i in range(len(heads))]
    names = [f"{_quoted(name)}:" for name in joints.names]
    left = max(map(len, names))
    lines = [f"    #{' ' * left} " + "  ".join(head.rjust(w) for head, w in zip(heads, wide))]
    for name, row, word in zip(names, cells[1:], joints.words or [""] * len(names)):
        line = f"    {name:<{left}} ({', '.join(n.rjust(w) for n, w in zip(row, wide))}),"
        lines.append(line + (f"  # {_plain(word)}" if _plain(word) else ""))
    return "\n".join(lines)


def _task(needs: Needs) -> str:
    if not needs.task_key:
        return ""
    if not needs.tasks:
        return 'TASK = ""  # what it is to do: your recordings do not say\n'
    others = len(needs.tasks) - 1
    more = f"  # your recordings have {others} more" if others else ""
    return f"TASK = {_quoted(needs.tasks[0])}{more}\n"


def _file(needs: Needs) -> str:
    """Never a name that is also a package's: a policy called xarm, and `import xarm` in it would find this file."""
    return "run_" + (re.sub(r"[^A-Za-z0-9]+", "_", needs.policy).strip("_") or "robot")


def _quoted(words: str) -> str:
    """A literal of Python, in the quotes the rest of the program has."""
    return json.dumps(words, ensure_ascii=False) if words.isprintable() else repr(words)


def _plain(words: str) -> str:
    """Words of the recordings as they may stand in a comment: letters, digits and what cannot end one."""
    return " ".join(re.sub(r"[^\w .,:;()/%+-]", " ", words).split())[:60]
