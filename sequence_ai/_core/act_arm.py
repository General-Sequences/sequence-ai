"""
The arm a robot is (connect(arm=)), as its acts say it to the worker its episode is on: the platform's contract's ActArm
(sequence-base contract/wire.py, contract 0.5.57) - {"arms": 1, "card"}, or two arms' {"arms": 2, "card", "left",
"right"}, a pair's two cards or one arm's twice.

In one sentence: connect(arm=) → act_arm: a seq.ArmCard (its card, and its left and right where it is two arms) or
one said already → DirectConnection hands it to each worker it reaches (worker_transport) → each act of an episode
carries it until one of them is answered there → the copy that serves the episode sets it as its episode.arm.
WHY no id here: an arm's id names a card of the platform's, which sequence-cloud reads with the account's key
(connect by a deployment's name, or its act_arm for a server of your own); this package carries no catalogue of cards.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from ..errors import InvalidRequest


def act_arm(arm: Any) -> Optional[dict]:
    """`arm` as an act says it: a seq.ArmCard - anything with its `card` and, two arms, its `left` and `right` - or a
    dict said so already ({"arms", "card", ...}); None for none. Refused, saying what it takes, for anything else."""
    if arm is None:
        return None
    if isinstance(arm, Mapping) and isinstance(arm.get("card"), Mapping):
        return dict(arm)
    card = getattr(arm, "card", None)
    if not isinstance(card, Mapping) or not isinstance(card.get("id"), str):
        raise InvalidRequest("arm= is the arm this robot is: a seq.ArmCard, or the id of one the platform holds, which "
                             f"sequence-cloud reads - not {type(arm).__name__}")
    left, right = getattr(arm, "left", None), getattr(arm, "right", None)
    if left is None or right is None:
        return {"arms": 1, "card": dict(card)}
    return {"arms": 2, "card": dict(card), "left": dict(left.card), "right": dict(right.card)}
