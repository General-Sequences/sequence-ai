"""
seq.arm_scale - a benchmark's scene, set up for one arm, placed for another: the distances from the arm's base - to the
table, up to its top, to each thing on it - scale with the two arms' reaches, and nothing's own size changes.

In one sentence: factor(new, native) is the ratio of the two arms' reaches (each arm's `reach_m`; a pair's the
shorter of its two arms') → place(xyz, base_xyz, k) moves a point so that its offset from the arm's base is k times
what it was → a benchmark that takes any arm calls place() on the table's position, its top and each object's
position, never on a size, so an arm that reaches less far finds everything as far within its reach as the native arm
did. A thing on the table goes through place_on_table(xyz, base_xyz, k, table_top_z) instead: across as place() puts
it, up its height above the table's top kept, over the top placed at k.

WHY one file every benchmark calls: the scaling is the same rule whichever simulator places the scene, and the
benchmarks that take any arm (RoboTwin, RoboDojo, PolaRiS) take it at once, so it is written once.






An arm is one as the platform hands a benchmark one (the SDK's ArmCard, the arm's JSON whole on its `.card`) or that
JSON itself, a dict. It needs nothing else of the SDK, so it reads an arm from either.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any


def _card(card: Any) -> Mapping:
    """The arm's fields: an ArmCard's `.card`, or the arm's JSON itself."""
    inner = getattr(card, "card", card)
    if not isinstance(inner, Mapping):
        raise ValueError("an arm is a mapping of its fields (or an ArmCard holding one on .card), not "
                         f"{type(card).__name__}")
    return inner


def reach_of(card: Any) -> float:
    """How far an arm reaches, in metres: its `reach_m`. A pair has none of its own - its two arms do - so a pair
    reaches as far as its shorter arm, and whatever is placed is within both arms' reach. A pair's arms are read from
    an ArmCard's `.left` / `.right`, else from its `pair.left` / `pair.right` when those are arms whole; a pair that
    names its arms by id alone is said so, as it cannot say how far it reaches."""
    fields = _card(card)
    name = fields.get("id", "this arm")
    pair = fields.get("pair")
    if pair is not None and "reach_m" not in fields:
        left = getattr(card, "left", None) or (pair.get("left") if isinstance(pair, Mapping) else None)
        right = getattr(card, "right", None) or (pair.get("right") if isinstance(pair, Mapping) else None)
        if not (isinstance(_inner(left), Mapping) and isinstance(_inner(right), Mapping)):
            raise ValueError(f"{name} is a pair, and a pair reaches as far as its two arms: its pair names "
                             f"{_named(left)} and {_named(right)} by id alone - give each arm whole, a seq.ArmCard or "
                             "its JSON as `seq arm show <id>` prints it")
        return min(reach_of(left), reach_of(right))
    reach = fields.get("reach_m")
    if isinstance(reach, bool) or not isinstance(reach, (int, float)) or not math.isfinite(reach) or reach <= 0:
        raise ValueError(f"{name}: its reach_m is {reach!r}, where a benchmark scales its scene by it: it "
                         "must be the arm's reach in metres, above 0")
    return float(reach)


def _inner(card: Any) -> Any:
    return getattr(card, "card", card)


def _named(arm: Any) -> str:
    """An arm as a message names it: its id, or the id a pair names it by."""
    inner = _inner(arm)
    return str(inner.get("id")) if isinstance(inner, Mapping) else str(arm)


def factor(new: Any, native: Any) -> float:
    """k: how far the new arm reaches over how far the benchmark's own arm does (`new.reach_m / native.reach_m`) - the
    factor place() scales the scene's distances from the arm's base by."""
    return reach_of(new) / reach_of(native)


def place(xyz: Sequence[float], base_xyz: Sequence[float], k: float) -> list[float]:
    """A point placed for an arm that reaches k times as far: its offset from the arm's base - across and up alike -
    k times what it was. The table's position, its top's height and each object's position go through it; an object's
    own size never does. A plain list of three floats, whatever it is handed (a tuple, a NumPy array)."""
    if isinstance(k, bool) or not isinstance(k, (int, float)) or not math.isfinite(k) or k <= 0:
        raise ValueError(f"k must be a positive finite number (factor() gives it), not {k!r}")
    point, base = [float(v) for v in xyz], [float(v) for v in base_xyz]
    if len(point) != 3 or len(base) != 3:
        raise ValueError(f"a point and the arm's base are each x, y and z in metres: got {len(point)} and {len(base)} "
                         "coordinates")
    return [b + k * (p - b) for p, b in zip(point, base)]


def place_on_table(xyz: Sequence[float], base_xyz: Sequence[float], k: float, table_top_z: float) -> list[float]:
    """A thing on the table, placed for an arm that reaches k times as far: across, its offset from the arm's base k
    times what it was, as place() places it; up, its height above the table's top as it was - that height is the thing's
    own size - over the top placed at k times its height above the base. place() alone would scale that height too, and
    sink a thing into the table (k below 1) or lift it over it (k above 1). A pair's base is the middle of its two arms'
    bases. A plain list of three floats.
    
"""
    if isinstance(table_top_z, bool) or not isinstance(table_top_z, (int, float)) or not math.isfinite(table_top_z):
        raise ValueError(f"table_top_z is the table top's height in metres, not {table_top_z!r}")
    x, y, _ = place(xyz, base_xyz, k)
    base_z, top = float(base_xyz[2]), float(table_top_z)
    return [x, y, base_z + k * (top - base_z) + (float(xyz[2]) - top)]
