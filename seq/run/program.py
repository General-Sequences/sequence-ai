"""
For a robot `sequence run` does not drive: a program that does, beside whoever typed the command, with everything the
recordings say filled in - its joints in order and in their units, how far and how fast each goes, its cameras, its
goals a second - and two functions left: how that robot is read, and how it is moved.

In one sentence: Needs → whether its answers are places for the joints to go to (_places) → the table of its joints →
the program, which shows where the robot is beside where the recordings had it, takes it slowly to where they begin, and
then follows the policy no faster and no further than they went, asking for its next goals while the robot still goes to
the last of these.

WHY what comes from the recordings goes in as literals of Python, or stripped to plain words (_plain): they may be
somebody else's, off the internet, and whoever runs this program runs all that is in it.
WHY a joint that the robot starts over after a turn is put in the recordings' turn as it is read, and back as it is sent
(_through): read() and move() are filled in with what the robot's own library has, and nobody has to know of it.
"""
from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from seq.run.needs import Joints, Needs, Turn, _and

_PROGRAM = '''\
"""
<policy> on your <robot>. Fill in read() and move(), then run this file:  python <file>

The robot goes no further and no faster than it did in your recordings. Ctrl-C stops it.
"""
import time
from concurrent.futures import ThreadPoolExecutor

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
<through>eyes = {}
pool = ThreadPoolExecutor(1)  # the policy is asked beside the robot's moves, not between them


def look():
    """What the cameras see now. Each keeps up to four old pictures, and gives those first: the fifth is new."""
    for name in [*CAMERAS] * 5:
        if not eyes[name].grab():
            raise SystemExit(f"Camera {CAMERAS[name][0]} sends no picture for {name}. Is it another number in CAMERAS?")
    return {name: cv2.cvtColor(cv2.resize(eyes[name].retrieve()[1], CAMERAS[name][1:]), cv2.COLOR_BGR2RGB)
            for name in CAMERAS}


def observe(sees, at):
    """What the policy is sent each time it is asked: what the cameras see, and where the robot is as they do."""
    return {<state><prompt>, **sees}


def ask(sees, at):
    """The policy's next goals, the first of them for now."""
    policy.observe(observe(sees, at))
    return np.clip(policy.act()[<action>][:policy.action_chunk_valid_len], LOW, HIGH)


def goals():
    """The policy's goals, one after another. The next ones are asked for while the last of these are still to go, so
    the robot does not wait for them. Where they come late, it stands still until they do. Where they are far from
    where it went meanwhile, it stands still as well, and asks again from there."""
    rows, n, sees, asked = ask(look(), read()), 0, None, None
    while True:
        if not (sees or asked) and n >= min(policy.action_chunk_replan_at or len(rows) // 2, len(rows)):
            sees = pool.submit(look)
        if sees and sees.done():
            asked, since, sees = pool.submit(ask, sees.result(), read()), n, None  # where it is as they see it
        if asked and asked.done():
            later, begins, asked = asked.result(), n - since, None  # on from the step it is at by now
            if (np.abs(later[begins:begins + 1] - goal) > np.maximum(10 * STEP, (HIGH - LOW) / 4)).any():
                later, begins = ask(look(), read()), 0
            rows, n = later, begins
        if n < len(rows):
            yield rows[n]
            n += 1
        else:
            time.sleep(0.002)


now = np.array(read(), float)
if len(now) != len(<reads>):
    raise SystemExit(f"read() gave {len(now)} numbers, and <reads> has {len(<reads>)}.")
<joined>for name, at, low, high in zip(<reads>, now, <low>, <high>):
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
for name, sees in look().items():
    picture = f"{name.replace('/', '_')}-now.jpg"
    cv2.imwrite(picture, sees[:, :, ::-1])
    print(f"{picture} is what {name} sees now: it has to look like your recordings")

print("<starts>. The robot does not move yet.")
limits = {"unit": "as recorded", "low": LOW, "high": HIGH, "max_step": STEP}
try:
    with sequence_ai.connect(<name>, move=<send>, limits=limits, pictures="auto", max_observation_age_s=5) as policy:
        try:
<begin>
            policy.reset(goal)
            due = time.monotonic()
            for row in goals():
                goal = goal + np.clip(row - goal, -STEP, STEP)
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
<over>JOINTS = {
<joints>
}''',
    "read": "Return where the joints are now: <count> numbers, in the order and the units of JOINTS.<read_over>",
    "move": '''\
goal is where each joint is to be: <count> numbers, in the order and the units of JOINTS. Send them there and return
    at once: the next goal comes 1/<hz> of a second later. After Ctrl-C, or once the internet is gone, none comes any
    more, and nothing else tells the robot to stop: it has to stop by itself, in here.<move_over>''',
    "columns": "LOW, HIGH, STEP, START = np.array(list(JOINTS.values()), float).T",
    "reads": "JOINTS", "low": "LOW", "high": "HIGH",
    "begin": '''\
            while input("The robot goes slowly to where your recordings begin, then works by itself until Ctrl-C.\\n"
                        "Stand clear, with its stop button in reach. Type go and press Enter: ").strip() != "go":
                pass
            now = <now>
            count = int(max(10 * HZ, 2 * (np.abs(START - now) / STEP).max()))  # in 10 s, or half as fast as recorded
            for n in range(1, count + 1):
                <send>(now + (START - now) * n / count)
                time.sleep(1 / HZ)
            goal = START''',
}



_OTHER = {
    "tables": '''\
# What read() gives, in the order and the units of your recordings: between which numbers each was in them.
<over>STATE = {
<states>
}
# What move() is given, in the order and the units of your recordings. No number is below low or above high, or changes
# by more than step from one goal to the next: as in your recordings.
<goal_over>ACTION = {
<joints>
}''',
    "read": '''\
Return what your recordings have as the robot's state, now: <reading> numbers, as STATE has them.<read_over>''',
    "move": '''\
goal is what your recordings have as the robot's action: <count> numbers, as ACTION has them. Do what they mean and
    return at once: the next goal comes 1/<hz> of a second later. After Ctrl-C, or once the internet is gone, none comes
    any more, and nothing else tells the robot to stop: it has to stop by itself, in here.<move_over>''',
    "columns": '''\
LOW, HIGH, STEP = np.array(list(ACTION.values()), float).T
LEAST, MOST = np.array(list(STATE.values()), float).T''',
    "reads": "STATE", "low": "LEAST", "high": "MOST",
    "begin": '''\
            goal = ask(look(), read())[0]
            print("The first goal:", ", ".join(f"{name} {number:.4g}" for name, number in zip(ACTION, goal)))
            while input("Bring the robot to where your recordings begin. It is sent goals like this until Ctrl-C.\\n"
                        "Stand clear, with its stop button in reach. Type go and press Enter: ").strip() != "go":
                pass''',
}


_STARTS = "Starting its GPU, billed by the second"


def write(needs: Needs, folder: Path, why: str, samples: Optional[Mapping[str, Sequence[np.ndarray]]] = None,
          starts: str = _STARTS, passed_on: bool = False) -> List[str]:
    """The program in `folder`, and what to say of it, `why` first. One written before, and filled in since, is left as
    it is. `samples`, as Platform.samples() has them: a picture of each camera's recordings is put beside it. `starts`:
    what it says as it asks for its GPU, as Price.starts() has it. `passed_on`: who reads this programs nothing, and is
    told whom to give it to."""
    ask = "Or ask us: https://app.generalsequences.com/support/"
    if any(numbers is None for numbers in (needs.action.low, needs.action.high, needs.state.low, needs.state.high,
                                           needs.max_step, needs.start)) or not needs.max_step.any():
        return [why, "Its recordings do not say how far and how fast each joint went. Nothing would keep the robot "
                "from going further, so no program was written for it.", ask]
    at = folder / f"{_file(needs)}.py"
    wrote = not at.exists()
    if wrote:
        at.write_text(program(needs, starts), encoding="utf-8")
    for camera in needs.cameras:
        for picture in list((samples or {}).get(camera.key, ()))[:1]:
            from PIL import Image

            Image.fromarray(picture).save(folder / f"{re.sub('[^A-Za-z0-9_.-]', '_', camera.key)}-recorded.jpg")
    if passed_on:
        here = "So here is a program for it:" if wrote else "The program for it is"
        return [why, f"{here} {at.name}, in {_where(folder)}.",
                "Give it to the company that installed your robot: they fill in two functions in it, and run it."]
    return [why, (f"So here is a program for it: {at.name}, in this folder. Your joints, cameras and limits are in it."
                  if wrote else f"The program for it is {at.name}, in this folder."),
            "Two functions in it are for whoever programs your robot: read(), where its joints are, and move(), which "
            "sends them to a goal. With both filled in:", "",
            "    export SEQUENCES_API_KEY=...    (your key: https://app.generalsequences.com/keys/)",
            f"    python {at.name}", "", ask]


def _where(folder: Path) -> str:
    """For whoever looks for it in a window, and not at a prompt."""
    home = Path.home()
    if home in folder.parents:
        return f"the folder {folder.relative_to(home)} of your home folder"
    return "your home folder" if folder == home else f"the folder {folder}"


def program(needs: Needs, starts: str = _STARTS) -> str:
    state, action, start, most = needs.state, needs.action, needs.start, needs.max_step
    assert action.low is not None and action.high is not None and most is not None and start is not None
    order = _places(needs)

    rows = [action.low, action.high, np.where(most > 0, most, most[most > 0].min())]
    if order is not None:
        rows.append(np.clip(start.mean[order], action.low, action.high))
    names = action.names if order is not None else state.names

    read = [state.turns[i] for i in order] if order is not None and state.turns else state.turns
    reads, moves = _alike(names, read), _alike(action.names, action.turns)
    numbers = f"np.array({'joined(at)' if reads else 'at'}, np.float32)"
    if order is not None and order != sorted(order):
        numbers += f"[{[order.index(i) for i in range(len(order))]}]"
    said = {
        "policy": _plain(needs.policy), "name": _quoted(needs.policy), "robot": _plain(needs.robot) or "robot",
        "file": f"{_file(needs)}.py", "hz": f"{needs.hz:g}", "action": _quoted(action.key), "units": _units(action),
        "starts": starts, "late": f"{max(0.2, 3 / needs.hz):.1f}",
        "count": str(len(action.names)), "reading": str(len(state.names)), "wide": str(max(map(len, names))),
        "state": f"{_quoted(state.key)}: {numbers}",
        "joints": _table(action, rows, ["low", "high", "step", "start"][:len(rows)]),
        "states": _table(state, [state.low, state.high], ["low", "high"]),
        "cameras": "\n".join(f"    {_quoted(c.key)}: ({i}, {c.width}, {c.height}),"
                             for i, c in enumerate(needs.cameras)),
        "prompt": f", {_quoted(needs.task_key)}: TASK" if needs.task_key else "", "task": _task(needs),
        "over": _over(reads or moves, [f"{what}()" for what, there in (("read", reads), ("move", moves)) if there]),
        "goal_over": _over(moves, ["move()"]), "read_over": _own(reads), "move_over": _own(moves, goes=True),
        "through": _through(names, read, action), "joined": "now = joined(now)\n" if reads else "",
        "now": "joined(read())" if reads else "np.array(read(), float)", "send": "send" if moves else "move",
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
    if needs.numbered:
        return None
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


def _alike(names: Sequence[str], turns: Sequence[Optional[Turn]]) -> List[Tuple[List[str], Turn]]:
    """The joints that start over, by their names, those together that do so alike."""
    alike: Dict[Turn, List[str]] = {}
    for name, turn in zip(names, turns):
        if turn:
            alike.setdefault(turn, []).append(_plain(name))
    return [(its, turn) for turn, its in alike.items()]


def _over(alike: Sequence[Tuple[List[str], Turn]], whose: Sequence[str]) -> str:
    """Above a table: which of its joints start over in the robot, a number of each kind as the robot has it and as the
    table does, and that `whose`, the functions to fill in, have it as the robot does."""
    lines = []
    for its, turn in alike:
        many = len(its) > 1
        ends = [turn.robot + share * turn.turn for share in (35 / 36, 1 / 36)]
        n = max(ends, key=lambda end: abs(_put(end, turn.turn, turn.here) - end))
        lines.append(textwrap.fill(
            f"{_and(its)} {'start' if many else 'starts'} over at {turn.robot + turn.turn:.4g} in your robot and "
            f"{'go' if many else 'goes'} on here: {n:.4g} is {_put(n, turn.turn, turn.here):.4g}. {_and(whose)} "
            f"{'have' if len(whose) > 1 else 'has'} {'them' if many else 'it'} as your robot does.",
            120, initial_indent="# ", subsequent_indent="# ") + "\n")
    return "".join(lines)


def _own(alike: Sequence[Tuple[List[str], Turn]], goes: bool = False) -> str:
    """In what read() and move() say of themselves: between which numbers the robot has the joints that start over.
    `goes`: and that one is not to go back all the way where it does."""
    lines = []
    for its, turn in alike:
        many, top, by = len(its) > 1, turn.robot + turn.turn, turn.turn / 360
        way = (f". From {top - by:.3g} to {turn.robot + by:.3g} {'they go' if many else 'it goes'} on by {2 * by:.3g}, "
               f"never back by {turn.turn - 2 * by:.3g}" if goes else "")
        lines.append("\n" + textwrap.fill(
            f"{_and(its)} as your robot has {'them' if many else 'it'}, {turn.robot:.4g} to {top:.4g}{way}.",
            120, initial_indent="    ", subsequent_indent="    "))
    return "".join(lines)


def _put(number: float, turn: float, least: float) -> float:
    return (number - least) % turn + least


def _through(names: Sequence[str], read: Sequence[Optional[Turn]], action: Joints) -> str:
    """The functions between the program and the two to fill in, each only where a joint starts over in it."""
    def lines(what: str, its: Sequence[str], turns: Sequence[Optional[Turn]], whose: str) -> str:
        each = [(f"{what}[{i}]", turn, _plain(name)) for i, (name, turn) in enumerate(zip(its, turns)) if turn]
        return "\n".join(f"    {one} = {_within(one, turn.turn, getattr(turn, whose))}  # {name}"
                         for one, turn, name in each)

    text = ""
    if any(read):
        text += f'''

def joined(at):
    """Where read() says the joints are, as your recordings have it."""
    at = np.array(at, float)
{lines("at", names, read, "here")}
    return at
'''
    if any(action.turns):
        text += f'''

def send(goal):
    """move() to a goal of these numbers, as your robot has them."""
    goal = np.array(goal, float)
{lines("goal", action.names, action.turns, "robot")}
    move(goal)
'''
    return text and text + "\n\n"


def _within(what: str, turn: float, least: float) -> str:
    """`what`, as Python puts it in the turn that begins at `least`: with % twice, as once makes 360 of a hair under 0,
    which a robot that has 0 to 360 may not take."""
    by, long = (repr(abs(number)).removesuffix(".0") for number in (least, turn))
    if not least:
        return f"{what} % {long} % {long}"
    return f"({what} {'+' if least < 0 else '-'} {by}) % {long} % {long} {'-' if least < 0 else '+'} {by}"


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
