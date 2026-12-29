# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
Whether the two wrist cameras of a two-armed LeRobot dataset have each other's name, told by what moves.

    from sequence_ai.engine.lerobot_check import check
    from sequence_ai.engine.wrists import swapped

    swapped(check("towels"))    # None: they have not, or it cannot be told; else
    # {"left": "left_wrist", "right": "right_wrist", "seen": [{"episode": 12, "from": 7.1, "to": 9.0, "moves": "left"}]}

In one sentence: a frame's joints say when one arm moves and the other rests -> of either camera two pictures are read,
one as such a moment begins and one 0.4 s on -> all that the camera on the arm that moves sees changes, and of what the
other sees some stays -> where each of the two moves with the other's arm, in the last episodes by themselves too, their
names are swapped.

It is how github.com/Ilniczak/other-hand (MIT, Dominik Ilnicki) tells it, which looked at 940 public datasets, but for
which squares of a picture are asked, and that no camera on an arm that moves may stand.

WHY by the calmer squares of a picture, and never by its mean: cloth that is folded or the other hand passes before a
camera that stands and changes most of what it sees, though not all.
WHY only those with something in them: on a black mat, where many fold, most of a picture is black whichever way its
camera goes, and the camera's own fingers are in the rest and never move in it.
WHY the last episodes by themselves: whoever is told that two are swapped puts their robot right, and records on into
the same folder. To say it of all of that would have what is right made wrong.
WHY nothing is said where it is not clear: a name that is right and is said to be wrong costs its owner a robot.
"""
from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from .mp4 import Stills

if TYPE_CHECKING:
    from .lerobot_check import Found

__all__ = ["Wrists", "swapped"]

_CAMERA = "observation.images."  # what --camera has a camera's name without
_STEP_S = 0.4                   # between the two pictures of a moment
_MOVES, _RESTS = 0.35, 0.3      # of an arm's own fast pace, one that moves; and of what that one does, one that rests
_EACH, _FEW = 10, 4             # moments of either arm that are looked at, and too few of them to say anything by
_EPISODES = 24                  # as many are gone through for them, from the first to the last
_LAST = 6                       # and as many of the last by themselves
_SURE = 2                       # moments of an episode more for one way round than for the other, to tell it by
_JOINTS = 4                     # an arm of fewer is no arm
_CLEAR = 1.5                    # times as much as with the other arm, a camera changes with the one it is on
_NOISE = 0.5                    # shades that two pictures of what stands still are apart
_STANDS = 1.0, 0.25             # shades: a camera that sees no more change stands. One on an arm that moves does so in
#                                 no larger part of its moments, or it is on that arm in some episodes alone
_SMALL, _BLOCK = (80, 60), 10   # a picture is made small, and cut in squares
_ROUGH = 2.0                    # shades that a square with something in it is uneven by
_FINGERS = 1.5, 0.5             # shades: one with something in it that never changes by more is of the camera's own
#                                 fingers, where no larger part of them all is; else it is a camera that stands
_CALM = 30                      # of a hundred of its squares, how many change less than the one it is told by
_SQUARES = 4                    # of a picture, and too few of them to tell it by
_FRAMES_MOST = 8000             # of 640x480, decoded for one dataset: more of what no key frame is near is left
_LONGEST_S = 2.0                # of a moment, as it is shown to its owner

_SIDES = {"left": "left", "l": "left", "right": "right", "r": "right"}
_WRIST = re.compile("wrist|hand|grip|arm|eye")
# numbers of a state that move no camera, or that say how fast a joint is and not where
_NO_JOINT = re.compile("grip|jaw|finger|thumb|claw|vel|effort|torque|force|current|temp")


def swapped(found: Found, seconds: float = 20.0, bring: Optional[Callable[[dict], Any]] = None) -> Optional[dict]:
    """Whether the wrist cameras of the dataset that engine.lerobot_check.check() read have each other's name: `left`
    and `right`, the names of the two as it has them and `sequence train --camera` takes them, and `seen`, three moments
    at most that show it, the clearest first and one of the latest episode that does last: each the episode, from which
    second of it to which only one arm moves, and which arm that is. None where they have not, where the last episodes
    have them right, or it cannot be told. It never fails: what cannot be looked at says nothing, nor what is not in
    `seconds`. `bring` is handed what of the videos is read (Wrists.spans) before any of it is."""
    until, said = time.monotonic() + seconds, None

    def rows(its: Wrists) -> list:
        if bring is not None and its.moments:
            bring(its.spans())
        return its.rows(until - time.monotonic())

    try:
        its = Wrists(found)
        looked = rows(its)
        if not _is_swapped(looked):
            return None
        said = {**{arm: camera.removeprefix(_CAMERA) for arm, camera in its.cameras.items()},
                "seen": its.shown(looked)[:3]}
        its = Wrists(found, _LAST)
        looked = rows(its)
        latest, sure = next(((n, by) for n, by in _by_episode(looked) if abs(by) >= _SURE), (None, 0))
        if sure < 0:
            return None
        if sure:
            clearest = next(row for row, by in zip(looked, _times(looked)) if row[1] == latest and by > _CLEAR)
            [last] = its.shown([clearest])
            said["seen"] = [*[each for each in said["seen"] if each != last][:2], last]
    except Exception:  # noqa: BLE001 - anybody's videos, and nothing else waits for what they say
        pass
    return said


class Wrists:
    """The moments of a dataset, or of its `last` episodes, that would tell whose arm each of its wrist cameras is on,
    and what they tell: no moment of one that has no camera named after either arm, or whose joints name none."""

    def __init__(self, found: Found, last: Optional[int] = None) -> None:
        self.found, features = found, found.info["features"]
        self.fps, self._last = float(found.info["fps"]), last
        self.cameras, joints = _cameras(features, found.unread), _joints(features)
        self._stills: dict = {}
        # {(which arm moves, an episode, from which second of it on): of either camera, its video and two seconds of it}
        self.moments = self._filmed(self._choose(self._moved(joints))) if self.cameras and joints else {}

    # --- when one arm moves alone -------------------------------------------------------------------------------------
    def _moved(self, joints: Mapping) -> dict:
        """{an episode: {an arm: how far its joints have gone by each frame, from its first on}}."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        broken = {each["episode"] for each in self.found.wrong}
        whole = [n for n, held in sorted(self.found.videos.items())
                 if n not in broken and None not in broken and not set(self.cameras.values()) - held.keys()]
        whole = whole[-self._last:] if self._last else whole
        chosen = {whole[i] for i in np.linspace(0, len(whole) - 1, min(len(whole), _EPISODES)).astype(int)}
        out: dict = {}
        for file in {self.found.data[n]: None for n in sorted(chosen)}:
            table = pq.read_table(self.found.folder / file, columns=["episode_index", "observation.state"])
            whose = table["episode_index"].to_numpy()
            for n in (n for n in chosen if self.found.data[n] == file):
                held = table["observation.state"].filter(pa.array(whose == n)).to_pylist()
                steps = np.abs(np.diff(np.array(held, np.float64), axis=0))
                out[n] = {arm: np.append(0, np.cumsum(steps[:, own].sum(axis=1))) for arm, own in joints.items()}
        return out

    def _choose(self, paths: Mapping) -> list:
        """The clearest moments of either arm, in turn; of the `last` episodes, the last one's before another's."""
        step = max(1, round(_STEP_S * self.fps))
        went = {n: {arm: path[step:] - path[:-step] for arm, path in its.items()}
                for n, its in paths.items() if len(its["left"]) > step}
        fast = {}
        for arm in ("left", "right"):
            each = np.concatenate([its[arm] for its in went.values()] or [np.zeros(1)])
            moves = each[each > 0.05 * each.max()]
            if not len(moves):
                return []
            fast[arm] = float(np.percentile(moves, 90))
        out: dict = {"left": [], "right": []}
        self._alone: dict = {}
        for n, its in went.items():
            for arm, other in (("left", "right"), ("right", "left")):
                mine, theirs = its[arm] / fast[arm], its[other] / fast[other]
                alone, last = (mine > _MOVES) & (theirs < _RESTS * mine), -step
                self._alone[n, arm] = alone
                for k in np.flatnonzero(alone):
                    if k - last >= 2 * step:
                        out[arm].append((float(theirs[k] / mine[k]), n, k / self.fps))
                        last = k
        best = {arm: [(arm, n, at) for _, n, at in sorted(each, key=self._first)[:_EACH]] for arm, each in out.items()}
        if min(map(len, best.values())) < _FEW:
            return []
        return [each[i] for i in range(_EACH) for each in best.values() if i < len(each)]

    def _first(self, moment: tuple) -> tuple:
        clear, n, at = moment
        return (-n if self._last else 0, clear, n, at)

    # --- what the cameras see then ------------------------------------------------------------------------------------
    def _filmed(self, moments: list) -> dict:
        """`moments`, as __init__ has them: fewer of a video whose key frames are far apart, each picture of which takes
        all from the one before it, and none of a video that is not read here."""
        out: dict = {}
        frames = 0.0
        for arm, n, at in moments:
            films = []
            for camera in self.cameras.values():
                path, begin, _ = self.found.videos[n][camera]
                try:
                    still = self._stills[path] = self._stills.get(path) or Stills(self.found.folder / path)
                except (OSError, ValueError):
                    break
                films.append((path, (begin + at, begin + at + _STEP_S)))
                frames += still.frames(films[-1][1]) * self._pixels(camera) / (640 * 480)
            if frames > _FRAMES_MOST:
                break
            if len(films) == 2:
                out[arm, n, at] = films
        return out

    def _pixels(self, camera: str) -> int:
        return int(np.prod(sorted(self.found.info["features"][camera].get("shape") or [1])[-2:]))

    def spans(self) -> dict:
        """{a video of the dataset: [(from which byte, how many)]}: what of it rows() reads."""
        out: dict = {}
        for path, pair in (film for films in self.moments.values() for film in films):
            out.setdefault(path, []).extend(pair)
        return {path: self._stills[path].spans(seconds) for path, seconds in out.items()}

    def rows(self, seconds: float) -> list:
        """What the pictures of its moments say, as _rows gives it: past `seconds`, those of the clearest."""
        until, looked = time.monotonic() + seconds, {}
        for moment, films in self.moments.items():
            if time.monotonic() > until:
                break
            try:
                looked[moment] = [[_small(its[at]) for at in pair]
                                  for its, pair in ((dict(self._stills[path].at(pair)), pair) for path, pair in films)]
            except Exception:  # noqa: BLE001 - a part of a video that does not decode: the others may
                continue
        return _rows(looked)

    def shown(self, rows: list) -> list:
        """The moments that show it best, the longest first, of those in which the camera of the other's name moves and
        its own does not."""
        out = []
        for (arm, n, at, *_), by in zip(rows, _times(rows)):
            if by > _CLEAR:
                alone, k = self._alone[n, arm], round(at * self.fps)
                stops = np.flatnonzero(~alone[k:])
                ends = (k + int(stops[0]) if len(stops) else len(alone)) - 1      # the last frame it moves alone from
                out.append((1 / by, {"episode": n, "from": round(at, 3),
                                     "to": round(min(ends / self.fps + _STEP_S, at + _LONGEST_S), 3), "moves": arm}))
        return [its for _, its in sorted(out, key=lambda each: (each[1]["from"] - each[1]["to"], each[0]))]


def _small(picture: Any) -> np.ndarray:
    return picture.reformat(*_SMALL, format="gray").to_ndarray().astype(np.float32)


def _rows(looked: Mapping) -> list:
    """[(which arm moves, its episode, its second, how much the left camera changes, how much the right one)] of {a
    moment: of either camera, its two small pictures}, but for moments with too little in a picture to tell."""
    if not looked:
        return []
    pictures = np.array(list(looked.values()))                      # [moments, cameras, 2, 60, 80]
    changes = zip(*(_changes(pictures[:, camera, 0], pictures[:, camera, 1]) for camera in (0, 1)))
    return [(*moment, *map(float, each)) for moment, each in zip(looked, changes) if not np.isnan(each).any()]


def _times(rows: list) -> list:
    """Of each of `rows`, how many times as much as its own the camera of the other's name changes."""
    pairs = ((left, right) if arm == "left" else (right, left) for arm, _, _, left, right in rows)
    return [(other + _NOISE) / (own + _NOISE) for own, other in pairs]


def _by_episode(rows: list) -> list:
    """[(an episode, how many more of its moments show the two swapped than show them right)], the last one first."""
    out: Counter = Counter()
    for (_, n, *_), by in zip(rows, _times(rows)):
        out[n] += (by > _CLEAR) - (by < 1 / _CLEAR)
    return sorted(out.items(), reverse=True)


def _is_swapped(rows: list) -> bool:
    """Whether of moments, as _rows gives them, each camera changes with the other's arm: clearly more than with its
    own, and all but every time."""
    for camera, other in ((3, "right"), (4, "left")):
        across, own = (np.array([each[camera] for each in rows if (each[0] == other) is with_it])
                       for with_it in (True, False))
        if min(len(across), len(own)) < _FEW or np.mean(across <= _STANDS[0]) > _STANDS[1] or \
                np.median(across) + _NOISE <= _CLEAR * (np.median(own) + _NOISE):
            return False
    return True


def _changes(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """How much of what a camera sees changes where little does, in shades, from each of its small pictures `before` to
    the one `after`; NaN of one with too little in it. What a lamp changes in all of a picture is no change."""
    apart = after - before
    apart = np.abs(apart - np.median(apart, axis=(1, 2), keepdims=True))
    moved, rough = _squares(apart).mean(axis=2), np.maximum(*(_squares(each).std(axis=2) for each in (before, after)))
    held = rough >= _ROUGH
    often = np.flatnonzero(held.sum(axis=0) >= _FEW)
    fingers = [k for k in often if np.quantile(moved[held[:, k], k], 0.9) <= _FINGERS[0]]
    if len(fingers) <= _FINGERS[1] * len(often):
        held[:, fingers] = False
    return np.array([np.percentile(each[there], _CALM) if there.sum() >= _SQUARES else np.nan
                     for each, there in zip(moved, held)])


def _squares(pictures: np.ndarray) -> np.ndarray:
    """The shades of each square of each picture: [pictures, squares, shades]."""
    (w, h), b = _SMALL, _BLOCK
    return pictures.reshape(-1, h // b, b, w // b, b).swapaxes(2, 3).reshape(len(pictures), -1, b * b)


# --- which is whose ---------------------------------------------------------------------------------------------------
def _side(name: str) -> Any:
    """The arm that a name is of: "left", "right", "both", or None."""
    words = re.split(r"[^a-z]+", re.sub(r"([a-z])([A-Z])", r"\1_\2", name).lower())
    sides = {_SIDES[word] for word in words if word in _SIDES}
    return "both" if len(sides) == 2 else next(iter(sides), None)


def _short(camera: str) -> str:
    """A camera's name without what every column of its dataset begins with."""
    return camera.removeprefix("observation.").removeprefix("images.")


def _cameras(features: Mapping, unread: Mapping) -> Optional[dict]:
    """{"left": the column of the one camera on a hand that is named after the left arm, "right": the same}; None where
    either arm has none, or more."""
    out: dict = {}
    for name, feature in features.items():
        if feature["dtype"] == "video" and name not in unread and _WRIST.search(_short(name).lower()):
            side = _side(_short(name))
            if side == "both" or side in out:
                return None
            out[side] = name
    return {side: out[side] for side in ("left", "right")} if {"left", "right"} <= out.keys() else None


def _joints(features: Mapping) -> Optional[dict]:
    """{an arm: which numbers of observation.state are its joints}, by their names; None where they do not say."""
    from .lerobot_check import names_of

    out: dict = {"left": [], "right": []}
    for i, name in enumerate(names_of(features.get("observation.state") or {})):
        side = _side(name)
        if side in out and not _NO_JOINT.search(name.lower()):
            out[side].append(i)
    return out if min(map(len, out.values())) >= _JOINTS else None
