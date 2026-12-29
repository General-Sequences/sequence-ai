"""
Which of its trainings a policy runs on this computer. The line typed every day names the first of them; one trained again
since is a policy of its own, "chestnut-jar-v2".

In one sentence: what the platform says of the one that runs here - a newer one that the same key may run (`newer`), and
how far the hand of each was from its owner's in the same recordings, which neither learned from → offered once, before
anything moves → the answer kept beside this policy's others (kept.Answers) → once the arm lies again, how often each did
its job here, and going back is one key.

WHY asked, and never taken by itself: the newer one is not always the better one, and whoever stands at the arm sees which
is. The one before stays on the platform, so nothing is lost either way.
"""
from __future__ import annotations

from typing import Any, List, Mapping, Optional

from seq.run.kept import Answers

ENOUGH = 10
ALIKE = 0.002


class Newer:
    """`runs`: the policy that `typed` runs here now, itself or one trained again since."""

    def __init__(self, typed: str, answers: Answers) -> None:
        self.typed, self._answers, self._tried = typed, answers, False
        said = answers.said.get("newer")
        said = said if isinstance(said, dict) else {}
        self.runs = str(said.get("runs") or typed)
        self._before = [str(name) for name in said.get("before") or ()]
        self._left = [str(name) for name in said.get("left") or ()]
        self._weights = dict(said.get("weights") or {})
        self._settled = bool(said.get("settled"))

    def offered(self, newer: Any) -> Optional[str]:
        """The name of the newer one that the platform says of (`newer`), to ask about: None where it says of none, or of
        one that was left before."""
        name = newer.get("name") if isinstance(newer, Mapping) else None
        return name if isinstance(name, str) and name and name not in (self.runs, *self._left) else None

    def says(self, newer: Mapping) -> List[str]:
        """What there is to say of it. It is held against what runs here in the same recordings alone (`than`, of the one it
        names): how far a hand is off in others is another number."""
        added = newer.get("added")
        more = f", with {added} more recording{'' if added == 1 else 's'}" if type(added) is int and added > 0 else ""
        lines = [f"{newer['name']} is ready: {self.typed} trained again{more}."]
        tested = newer.get("tested")
        than = tested.get("than") if isinstance(tested, Mapping) else None
        if isinstance(than, Mapping) and than.get("name") == self.runs:
            its, now = _meters(than.get("hand_m")), _meters(than.get("was_m"))
            if its is not None and now is not None:
                lines += [f"In {than['episodes']} of your recordings that neither learned from, its hand is {_cm(its)} from "
                          "where yours was. The one you run now" + (
                              " comes about as close:" if abs(its - now) < ALIKE else f": {_cm(now)}.")]
                if abs(its - now) < ALIKE:
                    lines += ["only your table tells which of the two does the job more often."]
        return lines

    def take(self, name: str) -> None:
        self._before.append(self.runs)
        self.runs, self._settled, self._tried = name, False, False
        self._answers.keep(shown_learned=self._answers.said.get("shown") or 0)
        self._keep()

    def leave(self, name: str) -> None:
        self._left.append(name)
        self._keep()

    def gone(self) -> str:
        """The one that runs here is not there any more, or this key does not run it: `typed` runs again. What to say."""
        was, self.runs, self._before = self.runs, self.typed, []
        self._keep()
        return f"{was} is not there any more, or your key does not run it. This runs {self.typed}."

    def counted(self) -> None:
        """A try of the one that runs here was counted, the last of this policy's (Answers.tried)."""
        weights = self._answers.last()
        if weights is not None:
            self._tried, self._weights[self.runs] = True, weights
            self._keep()

    def compared(self) -> List[str]:
        """How often the one that runs here did its job, and the one before it: said once it was tried, and until it is
        kept for good. None: nothing to say, or to ask."""
        if not self._before or not self._tried or self._settled:
            return []
        its, was = self._did(self.runs), self._did(self._before[-1])
        return [f"{self.runs} did {its[0]} of {its[1]} here." + (
            f" {self._before[-1]}, the one before, did {was[0]} of {was[1]}." if was[1] else "")]

    @property
    def before(self) -> str:
        return self._before[-1] if self._before else self.typed

    def stays(self) -> None:
        self._settled = self._did(self.runs)[1] >= ENOUGH
        self._keep()

    def back(self) -> None:
        """The one before runs again, from the next time on; this one is not offered again."""
        self._left.append(self.runs)
        self.runs, self._settled = self._before.pop() if self._before else self.typed, True
        self._keep()

    def _did(self, name: str) -> Any:
        return self._answers.of(self._weights.get(name, ""))

    def _keep(self) -> None:
        self._answers.keep(newer={"runs": self.runs, "before": self._before, "left": self._left,
                                  "weights": self._weights, "settled": self._settled})


def tested(said: Any) -> Optional[str]:
    """How far the hand of what runs here was from its owner's, in recordings it did not learn from (`tested`): said before
    it works by itself. None where the platform does not know."""
    far = _meters(said.get("hand_m")) if isinstance(said, Mapping) else None
    if far is None or type(said.get("episodes")) is not int:
        return None
    many = said["episodes"]
    return (f"In {many} recording{'' if many == 1 else 's'} of yours that it did not learn from, its hand is {_cm(far)} from "
            "where yours was: it will miss some.")


def _meters(said: Any) -> Optional[float]:
    """None for an arm whose size the platform does not know."""
    return float(said) if type(said) in (int, float) and said >= 0 else None


def _cm(far: float) -> str:
    return f"{far * 100:.1f} cm"
