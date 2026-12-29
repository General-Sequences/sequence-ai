"""
Which of its trainings a policy runs on this computer. The line typed every day names the first of them; one trained again
since is a policy of its own, "chestnut-jar-v2".

In one sentence: what the platform says of the one that runs here - a newer one that the same key may run (`newer`) →
offered before anything moves, once, and each time to whoever went back from it → the answer kept beside this policy's
others (kept.Answers) → once the arm lies again, how often each did its job here, and going back is one key.

WHY asked, and never taken by itself: the newer one is not always the better one, and whoever stands at the arm sees which
is. The one before stays on the platform, so nothing is lost either way.
WHY nothing of how each did in its test, which the platform says too: that is ours to read, and where one misses, more
recordings are all that whoever runs it can do.
"""
from __future__ import annotations

from math import exp, lgamma, log
from typing import Any, List, Mapping, Optional, Tuple

from seq.run.kept import Answers

ENOUGH = 10
SURE = 0.95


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
        one that was not wanted when it was offered first."""
        name = newer.get("name") if isinstance(newer, Mapping) else None
        if not isinstance(name, str) or not name or name == self.runs:
            return None
        return name if name not in self._left or self.went_back_from(name) else None

    def went_back_from(self, name: str) -> bool:
        """Whether it ran here and was left for the one before: one not wanted as it was offered has no `weights`."""
        return name in self._left and name in self._weights

    def says(self, newer: Mapping) -> List[str]:
        """What there is to say of it."""
        added = newer.get("added")
        more = f", with {added} more recording{'' if added == 1 else 's'}" if type(added) is int and added > 0 else ""
        return [f"{newer['name']} is ready: {self.typed} trained again{more}."]

    def take(self, name: str) -> None:
        self._before.append(self.runs)
        self.runs, self._settled, self._tried = name, False, False
        if self.went_back_from(name):
            self._left.remove(name)
        else:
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

    def compared(self) -> Tuple[List[str], bool]:
        """The scores to show and whether more tries are needed to tell the two apart."""
        if not self._before or not self._tried or self._settled:
            return [], False
        its, was = self._did(self.runs), self._did(self.before)
        score = f"{self.runs} did {its[0]} of {its[1]} here."
        if not was[1]:
            return [score], False
        score += f" {self.before}, the one before, did {was[0]} of {was[1]}."
        chance = _better(its, was)
        if 1 - SURE < chance < SURE:
            return [score, "There are too few tries to tell which of the two does the job more often."], True
        better = self.runs if chance >= SURE else self.before
        return [score, f"These tries favor {better}."], False

    @property
    def before(self) -> str:
        return self._before[-1] if self._before else self.typed

    def stays(self) -> None:
        self._settled = self._did(self.runs)[1] >= ENOUGH
        self._keep()

    def back(self) -> None:
        """The one before runs again from the next time on, and this one is a key away then, though it never began here."""
        self._left.append(self.runs)
        self._weights.setdefault(self.runs, "")
        self.runs, self._settled = self._before.pop() if self._before else self.typed, True
        self._keep()

    def _did(self, name: str) -> Any:
        return self._answers.of(self._weights.get(name, ""))

    def _keep(self) -> None:
        self._answers.keep(newer={"runs": self.runs, "before": self._before, "left": self._left,
                                  "weights": self._weights, "settled": self._settled})


def _better(its: Tuple[int, int], was: Tuple[int, int]) -> float:
    """How likely the one of `its` tries, (did, of), is to do the job more often than the one of `was`, nothing known of either
    before them. WHY: of two that do it 83 and 76 times in 100, the better did it less often in ten tries each one time in
    four, and was left for the other."""
    a, b, c, d = 1 + was[0], 1 + was[1] - was[0], 1 + its[0], 1 + its[1] - its[0]
    beta = lambda x, y: lgamma(x) + lgamma(y) - lgamma(x + y)
    return sum(exp(beta(a + i, b + d) - log(d + i) - beta(1 + i, d) - beta(a, b)) for i in range(c))
