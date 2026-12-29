

"""
In which units the joints of an SO-100 or an SO-101 were recorded, for recordings that are to be trained on together.

LeRobot 0.4.4 and newer record them in degrees, older ones from -100 to 100, and neither writes down which; `sequence run`
does, of the episodes that it keeps. Learned from both, a policy sends an arm to places that neither held.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from sequence_ai.errors import InvalidRequest

if TYPE_CHECKING:
    import numpy as np


def units_of(needs: Any) -> str | None:
    """seq.run.needs' DEGREES or PERCENT, as recordings that need `needs` say or as their own numbers prove; None for neither.
    A gripper is 0 to 100 in either, and tells nothing. Where no name says which one it is, any of an arm's six may be: one
    that is off the grid of degrees by itself proves nothing, and of more than six there may be more grippers than one."""
    from seq.run import needs as run

    body = ["gripper" not in name for name in needs.state.names]
    if needs.state.units or not all(body):
        return needs.state.units or run.units_of(needs.state, body)
    if len(body) > 6:
        return None
    without = {run.units_of(needs.state, [i != hand for i in range(len(body))]) for hand in range(len(body))}
    return run.DEGREES if run.DEGREES in without else run.PERCENT if without == {run.PERCENT} else None


def one_unit(named: Sequence, read: Sequence, profile: dict, say: Callable[[str], Any]) -> dict:
    """`profile`, the contract of the recordings `read`, one arm's, with their units where one of them says those and the rest
    prove them. InvalidRequest where two are in different ones, and where two call the arm by different names and one of them
    does not show its own: LeRobot changed those units just after the name. As it is for any other robot, and for one that
    nothing names once no two of them are in different ones: whose numbers prove no units may have others."""
    from seq.run.needs import DEGREES, Needs
    from seq.run.robot import Halt
    from sequence_ai.engine.robot_io import SO_ARMS, statistics

    robot = profile.get("robot_type")
    if len(read) < 2 or robot not in (None, *SO_ARMS):
        return profile

    def its_units(one: Any) -> str | None:
        try:
            return units_of(Needs.of("", statistics(one, one._profile, None)))
        except Halt:
            return None

    each = [its_units(one) for one in read]
    first, its = next(((d, units) for d, units in zip(named, each) if units), (None, None))
    for d, units in zip(named, each):
        if units and units != its:
            as_first = str(its == DEGREES).lower()
            raise InvalidRequest(f"the joints of {d} are {_so(units)}, and those of {first} {_so(its)}: record it again with "
                                 f"--robot.use_degrees={as_first} --teleop.use_degrees={as_first}, or train on one of them alone.")
    if robot is None:
        return profile
    says = next((one._profile for one in read if all("units" in one._profile[lane] for lane in ("state", "action"))), None)
    if None in each:
        untold = named[each.index(None)]
        if len({one._profile["robot_type"] for one in read}) > 1 or its is None and says is not None:
            raise InvalidRequest(f"{untold} does not show whether its joints are in degrees or from -100 to 100, and it is to be "
                                 "learned from with recordings that may be in the other: train on one of them alone, or write its "
                                 'units into its meta/info.json as `sequence run` does, "units" of observation.state and of action')
        say(f"{untold} does not show whether its joints are {_so(its)}, as those of {first} are: taken to be" if its else
            f"{untold} does not show whether its joints are in degrees or from -100 to 100: taken to be in the units of the others")
    if says is None:
        return profile
    if None in each:
        return {**profile, **{lane: {k: v for k, v in profile[lane].items() if k != "units"} for lane in ("state", "action")}}
    return {**profile, **{lane: {**profile[lane], "units": says[lane]["units"]} for lane in ("state", "action")}}


def throughout(d: Any, one: Any, *, pinned: Mapping | None = None) -> None:
    """Reject encoder readings that disagree across episodes or with the chosen training units."""
    from seq.run.needs import _units
    from sequence_ai.base.contract.robot_io import _UNKNOWN
    from sequence_ai.engine.robot_io import SO_ARMS

    profile = one._profile

    robot = profile.get("robot_type") or one.info.get("robot_type")
    robot = robot.strip().lower() if isinstance(robot, str) else ""
    known_so = robot in SO_ARMS
    unnamed = robot in _UNKNOWN and all(
        profile[lane].get("names_source") == "numbered" and len(profile[lane].get("names") or ()) == 6
        for lane in ("state", "action")
    )
    if not (known_so or unnamed):
        return
    state, action = (profile[lane].get("names") or [] for lane in ("state", "action"))
    grippers = {name for name in (*state, *action) if "gripper" in name.lower()}
    grippers.update(action[i] for i in profile["action"].get("grippers") or () if i < len(action))
    columns = one.columns()
    windows = list(zip(one._own_index, one.start, one.end))
    observed, actions = columns[("state",)], columns[("actions",)]
    seen = _different_grids(observed, profile["state"], grippers, windows)
    mode = str(profile["action"].get("mode") or "").lower()
    positions = not mode or mode.startswith(("position", "absolute"))
    moved = _different_grids(actions, profile["action"], grippers, windows) if positions else None
    if seen or moved:
        if seen == moved:
            issues = [_unit_issue("joints", seen, "robot", "teleop", known_so=known_so)]
        else:
            issues = [_unit_issue(label, groups, flag, known_so=known_so) for label, groups, flag in (
                ("observed joints", seen, "robot"), ("action targets", moved, "teleop")) if groups]
        raise InvalidRequest(f"{d}: {' '.join(issues)}")

    if pinned is None:
        return
    state_units = _units(pinned["state"].get("units"))
    action_units = _units(pinned["action"].get("units")) if positions else None
    wrong_state = state_units if state_units and _opposite_grid(observed, state, grippers, state_units) else None
    wrong_action = action_units if action_units and _opposite_grid(actions, action, grippers, action_units) else None
    if wrong_state and wrong_state == wrong_action:
        issues = [_contract_issue("joints", wrong_state, "robot", "teleop", known_so=known_so)]
    else:
        issues = [_contract_issue(label, units, flag, known_so=known_so) for label, units, flag in (
            ("observed joints", wrong_state, "robot"), ("action targets", wrong_action, "teleop")) if units]
    if issues:
        raise InvalidRequest(f"{d} {' '.join(issues)}")


def _opposite_grid(values: np.ndarray, names: Sequence[str], grippers: set[str], expected: str) -> bool:
    """Whether two joints prove that a recording is not in the units `expected`."""
    import numpy as np

    from seq.run.needs import DEGREES, _COUNT

    beyond = on = off = 0
    percent: list[set[float]] = []
    older = 4096 / 360
    for i, name in enumerate(names):
        if name in grippers:
            continue
        unique = np.unique(values[:, i]).astype(np.float64)
        if len(unique) < 8 or not np.isfinite(unique).all():
            continue
        offsets, outside = unique - unique[0], max(-unique[0], unique[-1]) > 100 + _COUNT / 2
        scales = _percent_scales(unique, _COUNT)
        if _on_grid(offsets, 1 / _COUNT):
            beyond += outside


            on += outside or scales == [2275 / 200]
        else:
            off += 1
            if scales and not outside and not _on_grid(offsets, older):
                percent.append(set(scales))
    if expected == DEGREES:

        return len(percent) >= 2 and not set.intersection(*percent)
    return beyond >= 2 or on >= 2 and off <= (not grippers)


def _different_grids(values: np.ndarray, vector: Mapping, grippers: set[str],
                     windows: Sequence[tuple[int, int, int]]) -> tuple[list[int], list[int], list[int]] | None:
    import numpy as np

    from seq.run.needs import _COUNT, _units

    if vector.get("units") and not _units(vector["units"]):
        return None
    names = vector["names"]
    body = [i for i, name in enumerate(names) if name not in grippers]
    if len(body) < 2:
        return None
    allowed = int(len(body) == len(names))
    degrees: dict[int, set[int]] = {}
    percent: dict[int, set[int]] = {}
    off_grid: dict[int, list[np.ndarray]] = {}
    for episode, start, stop in windows:
        readings = values[start:stop, body]
        on, off = set(), set()
        for i, joint in enumerate(readings.T):
            unique = np.unique(joint).astype(np.float64)
            if len(unique) >= 8:
                offsets = unique - unique[0]
                (on if _on_grid(offsets, 1 / _COUNT) else off).add(i)
        if len(off) > allowed:
            percent[episode] = off
            for i in off:
                off_grid.setdefault(i, []).append(values[start:stop, body[i]])
        elif on:
            degrees[episode] = on


    common = set().union(*degrees.values()) & off_grid.keys()
    if len(common) <= allowed:
        return None
    scales = {i: _percent_scales(np.unique(np.concatenate(off_grid[i])).astype(np.float64), _COUNT) for i in common}

    changed: dict[int, set[int]] = {}
    for episode, start, stop in windows:
        for i in common.intersection(degrees.get(episode, ())):
            if not scales[i]:
                continue
            samples = values[start:stop, body[i]].astype(np.float64)
            offsets = samples - samples[0]
            if not any(_on_grid(offsets, scale) for scale in scales[i]):
                changed.setdefault(episode, set()).add(i)
    common = set().union(*changed.values())
    if len(common) <= allowed:
        return None
    by_degrees = list(changed)
    if len(set().union(*(degrees[episode] for episode in by_degrees))) < 2:
        return None
    by_percent = [episode for episode, axes in percent.items() if axes & common]
    unclear = sorted({episode for episode, _, _ in windows} - set(by_degrees) - set(by_percent))
    return sorted(by_degrees), sorted(by_percent), unclear


def _percent_scales(unique: np.ndarray, degree_step: float) -> list[float]:
    import numpy as np

    gap = np.diff(unique).min()
    if not 0.048 < gap < 8.5 * degree_step:
        return []
    scales = np.arange(1, round(360 / degree_step) + 1) / 200
    counts = gap * scales
    candidates = scales[(counts >= 0.98) & (np.abs(counts - np.rint(counts)) < 0.02)]
    offsets = unique - unique[0]
    return [scale for scale in candidates.tolist() if _on_grid(offsets, scale)]


def _on_grid(offsets: np.ndarray, scale: float) -> bool:
    import numpy as np

    counts = offsets * scale
    return bool((np.abs(counts - np.rint(counts)) < 0.02).all())


def _unit_issue(label: str, groups: tuple[list[int], list[int], list[int]], *flags: str, known_so: bool = True) -> str:
    from seq.run.needs import DEGREES, PERCENT

    degree, percent, unclear = groups
    (earlier, first), (later, other) = sorted(((degree, DEGREES), (percent, PERCENT)), key=lambda group: group[0][0])
    if known_so:
        flag = str(first == DEGREES).lower()
        command = " ".join(f"--{name}.use_degrees={flag}" for name in flags)
        message = (f"episodes {_ranges(earlier)} hold their {label} {_so(first)}, "
                   f"and episodes {_ranges(later)} {_so(other)}. "
                   f"Choose one set, or record the other episodes again with the same calibration and {command}.")
    else:
        message = (f"episodes {_ranges(earlier)} and episodes {_ranges(later)} use different scales for their {label}. "
                   "Choose one set, or record the other episodes again with the same units and calibration.")
    if unclear:
        message += f" Unit unclear in episodes {_ranges(unclear)}. Check those episodes before training."
    return message


def _contract_issue(label: str, expected: str, *flags: str, known_so: bool) -> str:
    from seq.run.needs import DEGREES, PERCENT

    actual = PERCENT if expected == DEGREES else DEGREES
    message = f"has its {label} {_so(actual)}, and this training takes them {_so(expected)}."
    if not known_so:
        return f"{message} Train on recordings that are all {_so(expected)}, or start another training for this one."
    if len(flags) == 2:
        version = "older than 0.4.4" if actual == PERCENT else "0.4.4 or newer"
        message += f' Start another and, where it asks which LeRobot you recorded with, pick "{version}".'
    command = " ".join(f"--{name}.use_degrees={str(expected == DEGREES).lower()}" for name in flags)
    return f"{message} To train {_so(expected)}, record it again with {command}."


def _ranges(numbers: Any) -> str:
    """0 to 39, 41, 50 to 54."""
    out: list[list[int]] = []
    for n in sorted(map(int, numbers)):
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(str(a) if a == b else f"{a} to {b}" for a, b in out)


def _so(units: str) -> str:
    return "in degrees" if units == "degrees" else f"from {units}"
