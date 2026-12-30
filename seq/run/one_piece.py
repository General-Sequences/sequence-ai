"""
Several things on the table and a policy that only ever saw one there: it is shown one of them at a time.

A PERSON'S HAND IS NEVER WHAT IT IS SHOWN. A hand is also "something that the empty table does not have", and the arm goes for
what it is shown. So a thing is only what is as large as the one in the recordings, of a colour of theirs, with the empty table
all around it (fingers hang on a hand), and lay still while it was looked at. With anything else in the picture not one pixel
is changed, nothing new is begun, and `other` says what it was. While the arm works, the first thing over the edge ends the
covering at once. And things of a colour that skin can have are not for this at all: table.sure is False.

In one sentence: the first and last pictures of the recordings say what the table is with nothing on it, how large a thing
is and where they are put (Table) → with the arm at its start, what today's picture has beside that is what is left
(Table.find) → all but one are painted over with the table around them (Cover), each step, till the arm is back at its start.

    table = Table(firsts, lasts, during)            # pictures of one camera that stands still, RGB uint8, (n, height, width, 3)
    eyes = OneAtATime(table)                        # or None if not table.sure: then the pictures go out as they are
    seen = eyes.step(now, frame, at_start)          # each step. seen.frame goes to the policy; seen.left, seen.sure, seen.other

WHY only at its start: there the arm stands where it stood in those pictures, and is no thing. On the way it is only covered.
WHY what is kept (tries, recordings to train on) is the frame that came in, never seen.frame: that one was painted on.
numpy alone. The camera to give it: stands_still().
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ACROSS = 160
TINT, DARK, LIGHT = 0.07, 0.45, 1.5
BLACK, NOISE = 90.0, 12.0
NEAR = 4
SEEN = 0.04
SMALL, LARGE, HIDDEN = 0.55, 1.7, 0.25
LONG, FULL = 2.6, 0.42
SKIN = (-15, 50), (0.12, 0.72)
FAINT, WIDE = 1 / 3, 1.5
EDGE, OVER = 2, 3
STILL_S, LOOKS = 1.0, 4
WIDER, SHADE, SHADOW = 2, 6, 0.88
SAME = 4.0
TRIES = 2
ARM = 45


def cells(rgb: np.ndarray) -> np.ndarray:
    """A picture as cells, each the mean of its pixels."""
    n = max(1, rgb.shape[1] // ACROSS)
    h, w = rgb.shape[0] // n, rgb.shape[1] // n
    return rgb[:h * n, :w * n].reshape(h, n, w, n, 3).mean(axis=(1, 3), dtype=np.float32)


def even(a: np.ndarray) -> np.ndarray:
    """Lit as any other: the middle of each colour at 128."""
    return a * (128 / np.maximum(np.median(a.reshape(-1, 3), axis=0), 1))


def tint(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(a.sum(axis=-1, keepdims=True), 30)


def alike(a: np.ndarray, b: np.ndarray, by: float = 1.0) -> np.ndarray:
    """Whether each colour of a is the like of b's: the same, in a shadow, or in a brighter light. Both even(). `by`: how far off it may be."""
    light, lit = a.sum(axis=-1), np.maximum(b.sum(axis=-1), 1)
    ratio = light / lit
    off = np.abs(a - b * ratio[..., None]).max(axis=-1)
    return ((off <= by * np.maximum(TINT * light, NOISE)) & (ratio >= DARK) & (ratio <= LIGHT)) | ((light < BLACK) & (lit < BLACK))


def skin(rgb: np.ndarray) -> np.ndarray:
    """Whether a hand can have this colour, as the camera gives it."""
    r, g, b = (rgb[..., k].astype(np.float32) for k in range(3))
    most, least = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    wide = np.maximum(most - least, 1e-6)
    hue = np.where(most == r, 60 * (g - b) / wide, np.where(most == g, 120 + 60 * (b - r) / wide, 240 + 60 * (r - g) / wide))
    much = (most - least) / np.maximum(most, 1)
    return (hue >= SKIN[0][0]) & (hue <= SKIN[0][1]) & (much >= SKIN[1][0]) & (much <= SKIN[1][1])


def new(now: np.ndarray, was: np.ndarray, near: int = NEAR, by: float = 1.0) -> np.ndarray:
    """Cells of `now` that look like nothing that `was` within `near` cells. Both even()."""
    h, w = now.shape[:2]
    odd = ~alike(now, was, by)
    left = np.argwhere(odd)
    for y, x in sorted(((y, x) for y in range(-near, near + 1) for x in range(-near, near + 1)), key=lambda at: at[0] ** 2 + at[1] ** 2)[1:]:
        if not len(left):
            break
        i, j = left.T
        left = left[~alike(now[i, j], was[np.clip(i + y, 0, h - 1), np.clip(j + x, 0, w - 1)], by)]
    odd[:] = False
    odd[tuple(left.T)] = True
    return odd


def inner(one: np.ndarray, shape: tuple) -> np.ndarray:
    """The cells of a thing that are not at its rim, where its colour is mixed with the table's: red and white make skin."""
    mask = np.zeros(shape, bool)
    mask[tuple(one.T)] = True
    core = np.argwhere(mask & ~grown(~mask, 1))
    return core if len(core) >= 4 else one


def blobs(mask: np.ndarray) -> list[np.ndarray]:
    """Cells that touch, corners too, one array (row, column) each."""
    left, out = set(map(tuple, np.argwhere(mask))), []
    while left:
        todo, one = [left.pop()], []
        while todo:
            y, x = todo.pop()
            one.append((y, x))
            near = {(y + i, x + j) for i in (-1, 0, 1) for j in (-1, 0, 1)} & left
            left -= near
            todo += near
        out.append(np.array(sorted(one)))
    return out


def grown(mask: np.ndarray, by: int) -> np.ndarray:
    """And the cells within so many of it."""
    out = np.pad(mask, by)
    for axis in (0, 1):
        out = np.any([np.roll(out, k, axis) for k in range(-by, by + 1)], axis=0)
    return out[by:-by, by:-by]


def split(one: np.ndarray, n: int) -> list[np.ndarray]:
    """n things that touch, each the cells nearest to its middle."""
    at = [one[0]]
    while len(at) < n:
        at.append(one[np.min([np.linalg.norm(one - c, axis=1) for c in at], axis=0).argmax()])
    at = np.array(at, float)
    for _ in range(20):
        mine = np.linalg.norm(one[:, None] - at[None], axis=2).argmin(axis=1)
        at = np.array([one[mine == k].mean(axis=0) if (mine == k).any() else at[k] for k in range(n)])
    return [one[mine == k] for k in range(n) if (mine == k).any()]


@dataclass
class Found:
    left: list[np.ndarray]
    put: list[np.ndarray]
    half: list[np.ndarray] = field(default_factory=list)
    other: str = ""
    faint: int = 0
    empty: np.ndarray | None = None


@dataclass
class Seen:
    frame: np.ndarray
    left: int | None
    sure: bool
    other: str = ""
    at: tuple | None = None


class Table:
    """What the recordings say: the table with nothing on it, how large a thing is, its colours, and where they are put."""

    def __init__(self, firsts: np.ndarray, lasts: np.ndarray, during: np.ndarray | None = None) -> None:
        plain = [cells(a) for a in firsts]
        first, last = np.stack([even(a) for a in plain]), np.stack([even(cells(a)) for a in lasts])
        self.bare = np.median(first, axis=0)
        self.h, self.w = self.bare.shape[:2]
        self.door, self.into, self.arm = np.zeros((3, self.h, self.w), bool)
        if during is not None and len(during):
            some = [even(cells(a)) for a in during]
            self.door = np.mean([new(a, self.bare) for a in some], axis=0) >= 0.01
            self.arm = np.mean([~alike(a, self.bare) for a in some], axis=0) >= 0.5
        self.size, self.colours, self.lasts, self.middle, self.reach, self.most = (0.0, 0.0, 0.0), np.zeros((0, 3)), last, np.array([-99.0, -99.0]), 0.0, np.inf
        begun, ended = ([self._largest(a, b) for a, b in zip(*some)] for some in ((first, last), (last, first)))
        moved = [a is not None or b is not None for a, b in zip(begun, ended)]
        put_away = [(one, a) for one, a in zip(ended, last) if one is not None]
        ended = [one for one, _ in put_away]
        as_seen = [np.median(raw[tuple(inner(one, raw.shape[:2]).T)], axis=0) for one, raw in zip(begun, plain) if one is not None]
        begun = [(one, a) for one, a in zip(begun, first) if one is not None]
        self.sure, self.why, self.wrong, self.unsure = False, "too few of its recordings show a thing at first that is gone at last", 1.0, 1.0
        if len(begun) < max(5, 0.8 * sum(moved)):
            return
        n, row = np.array([len(a) for a, _ in begun], float), np.array([a[:, 0].mean() for a, _ in begun])
        slope = np.polyfit(row, n, 1)[0] if len(n) >= 20 and np.ptp(row) >= 8 else 0.0
        self.size = (float(np.median(n - slope * row)), float(slope), float(np.median(n)))
        far = n / np.array([self.one(v) for v in row])
        self.small, self.large = max(SMALL, min(0.8, 0.85 * np.percentile(far, 5))), min(LARGE, max(1.35, 1.1 * np.percentile(far, 95)))
        fits = [(one, a) for (one, a), v in zip(begun, far) if self.small <= v <= self.large] or begun
        every = np.concatenate([tint(a[tuple(inner(one, a.shape[:2]).T)]) for one, a in fits])
        self.colours = every[::max(1, len(every) // 400)]
        self.tones = np.array([self._tone(a, one) for one, a in fits])
        gaps = np.abs(self.tones[:, None] - self.tones[None]).max(axis=2) + 9 * np.eye(len(self.tones))
        self.near = float(np.clip(1.5 * np.percentile(gaps.min(axis=1), 90), 0.01, 0.03))
        self.tones_put = np.concatenate([self.tones, *([self._tone(a, one)] for one, a in put_away)])
        if len(ended) >= 0.5 * sum(moved):
            ends = np.array([one.mean(axis=0) for one in ended])
            self.middle = np.median(ends, axis=0)
            by = np.linalg.norm(ends - self.middle, axis=1)
            most = min(np.percentile(by, 95), 3 * np.median(by) + 1)
            for one, off in zip(ended, by):
                self.into[tuple(one.T)] |= off <= most
            self.into, self.reach = grown(self.into, 1), float(most) + 0.5 * self.size[2] ** 0.5
        every = [(a, need) for some, need in ((first, 1), (last, 0)) for a, did in zip(some, moved) if did]
        self.halo = 0.0
        around = [n for a, one in ((a, self._largest(a, l)) for a, l in zip(first, last)) if one is not None for n in [self._around(a, self.bare, one, self.arm)]]
        self.halo = min(1.3 * float(np.percentile(around, 90)) + 3, 0.5 * self.size[2])
        self.most = max(WIDE * float(np.percentile([self._sort(a, True).faint for a, _ in every], 95)), self.size[2])
        got = [(self._sort(a), need) for a, need in every]
        wrong, unsure = sum(not g.other and len(g.left) + len(g.half) != need for g, need in got), sum(bool(g.other) for g, _ in got)
        self.wrong, self.unsure = wrong / len(got), unsure / len(got)
        self.like_skin = float(skin(np.array(as_seen)).mean())
        self.sure = wrong <= max(2, 0.03 * len(got)) and self.unsure <= 0.25 and self.like_skin <= 0.1
        self.why = f"of the {len(got)} first and last pictures of its own recordings, wrong in {self.wrong:.0%}, not sure in {self.unsure:.0%}"
        if self.like_skin > 0.1:
            self.why = f"its colour is too much like a hand's, in {self.like_skin:.0%} of its recordings"

    def _largest(self, a: np.ndarray, other: np.ndarray) -> np.ndarray | None:
        """The largest thing in one picture of a recording that its `other` one does not have there: neither the table's, nor the room's."""
        some = blobs(new(a, self.bare) & ~alike(a, other))
        best = max(some, key=len, default=None)
        return best if best is not None and len(best) >= 6 else None

    def one(self, row: float) -> float:
        """How many cells a thing has in this row: more, the nearer it is."""
        return max(self.size[0] + self.size[1] * row, 0.3 * self.size[2])

    def _moved(self, now: np.ndarray, things: np.ndarray) -> np.ndarray:
        """How far what they are put in was pushed, in cells: where its picture fits today's best, the things beside."""
        r, most = int(self.reach + 1.5 * self.size[2] ** 0.5) + 2, 8
        y, x = (int(round(v)) for v in self.middle)
        rows, cols = np.arange(max(0, y - r), min(self.h, y + r), 2), np.arange(max(0, x - r), min(self.w, x + r), 2)
        if len(rows) < 4 or len(cols) < 4:
            return np.zeros(2)
        was = self.bare[rows[:, None], cols[None]]

        def off(dy: int, dx: int) -> tuple:
            at = np.clip(rows + dy, 0, self.h - 1)[:, None], np.clip(cols + dx, 0, self.w - 1)[None]
            plain = ~things[at]
            return float((np.minimum(np.abs(now[at] - was), 60).mean(axis=2) * plain).sum() / max(plain.sum(), 1)) + 0.15 * (dy * dy + dx * dx) ** 0.5, dy, dx
        best = min(off(dy, dx) for dy in range(-most, most + 1, 2) for dx in range(-most, most + 1, 2))
        best = min(off(best[1] + dy, best[2] + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if max(abs(best[1] + dy), abs(best[2] + dx)) <= most)
        return np.array(best[1:], float)

    @staticmethod
    def _tone(a: np.ndarray, one: np.ndarray) -> np.ndarray:
        """The colour of a thing as a whole, and how light it is: one third more or less counts as much as 0.03 of a colour."""
        some = a[tuple(inner(one, a.shape[:2]).T)]
        return np.append(np.median(tint(some), axis=0), 0.1 * np.log(max(float(np.median(some.sum(axis=1))), 1.0) / 384))

    def _theirs(self, some: np.ndarray) -> np.ndarray:
        """Which of these tints a thing had in the recordings."""
        return (np.abs(self.colours[None] - some[:, None]).max(axis=2).min(axis=1) <= TINT / 2)

    def _odd(self, now: np.ndarray, odd: np.ndarray, pushed: np.ndarray) -> np.ndarray:
        """Cells of `now` that are neither the empty table's, nor there at the end of some recordings, nor what the things are
        put in, pushed that far."""
        odd = odd.copy()
        y, x = np.nonzero(odd)
        if not len(y):
            return odd
        dy, dx = (int(v) for v in pushed)
        r = self.reach + 1.5 * self.size[2] ** 0.5 + 8
        by = np.hypot(y - self.middle[0], x - self.middle[1])
        if dy or dx:
            moved = self.bare[np.clip(y - dy, 0, self.h - 1), np.clip(x - dx, 0, self.w - 1)]
            near = by <= r
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    moved = self.bare[np.clip(y - dy + i, 0, self.h - 1), np.clip(x - dx + j, 0, self.w - 1)]
                    odd[y[near], x[near]] &= ~alike(now[y[near], x[near]], moved[near])
        far = by > self.reach + 2
        seen = np.zeros((len(self.lasts), int(far.sum())), bool)
        for i, j in ((0, 0), (0, 1), (1, 0), (0, -1), (-1, 0)):
            seen |= alike(now[y[far], x[far]][None], self.lasts[:, np.clip(y[far] + i, 0, self.h - 1), np.clip(x[far] + j, 0, self.w - 1)])
        odd[y[far], x[far]] &= seen.mean(axis=0) < SEEN
        return odd

    def _around(self, now: np.ndarray, empty: np.ndarray, one: np.ndarray, may: np.ndarray) -> int:
        """How much of the ring around a thing, as wide as the thing, is not the empty table, not even quite, nor what `may` be there."""
        mask = np.zeros(may.shape, bool)
        mask[tuple(one.T)] = True
        wide = max(3, round(len(one) ** 0.5))
        ring = grown(mask, wide + 1) & ~grown(mask, 1) & ~may
        if not ring.any():
            return 0
        (y0, x0), (y1, x1) = np.maximum(one.min(axis=0) - wide - 4, 0), one.max(axis=0) + wide + 5
        box = slice(y0, y1), slice(x0, x1)
        shift = np.median(now[ring] / np.maximum(empty[ring], 1), axis=0)
        return int((new(now[box], empty[box] * (shift / max(shift.mean(), 1e-6)), 2, FAINT) & ring[box]).sum())

    def _empty(self, pushed: np.ndarray) -> np.ndarray:
        dy, dx = (int(v) for v in pushed)
        y, x = np.mgrid[:self.h, :self.w]
        there = np.hypot(y - dy - self.middle[0], x - dx - self.middle[1]) <= self.reach + 1.5 * self.size[2] ** 0.5 + 4
        return np.where(there[..., None], self.bare[np.clip(y - dy, 0, self.h - 1), np.clip(x - dx, 0, self.w - 1)], self.bare)

    def _sort(self, now: np.ndarray, learning: bool = False) -> Found:
        """What `now` (even()) has beside the empty table, each a thing left, a thing put away, or something else."""
        odd = new(now, self.bare)
        things = np.zeros_like(odd)
        y, x = np.nonzero(odd)
        things[y, x] = self._theirs(tint(now[y, x]))
        pushed = self._moved(now, grown(things, 1))
        odd = self._odd(now, odd, pushed)
        edge = np.ones_like(odd)
        edge[EDGE:-EDGE, EDGE:-EDGE] = False
        some, theirs = [one for one in blobs(odd) if len(one) >= 0.25 * self.one(one[:, 0].mean())], np.zeros_like(odd)
        dy, dx = (int(v) for v in pushed)
        y, x = np.mgrid[:self.h, :self.w]
        into = self.into[np.clip(y - dy, 0, self.h - 1), np.clip(x - dx, 0, self.w - 1)]
        for one in some:
            tones, near = (self.tones_put, 2 * self.near) if into[tuple(one.T)].mean() >= 0.5 else (self.tones, self.near)
            theirs[tuple(one.T)] = (self._theirs(tint(now[tuple(inner(one, odd.shape).T)])).mean() >= 0.6
                                    and np.abs(tones - self._tone(now, one)).max(axis=1).min() <= near)
        rest = new(now, self.bare, NEAR, FAINT) & ~grown(theirs, 3)
        faint = max(map(len, blobs(rest)), default=0)
        if learning:
            return Found([], [], faint=faint)
        if (odd & edge).sum() >= OVER:
            return Found([], [], other="something reaches in over the edge of the picture", faint=faint)
        if faint > self.most:
            return Found([], [], other=f"something large: {faint} cells, and no more than {self.most:.0f} in its recordings", faint=faint)
        hides = grown(into, 5) | grown(self.arm, 3)
        left, put, half = [], [], []
        for one in some:
            if not theirs[tuple(one[0])]:
                return Found([], [], other="something of a colour that no thing had", faint=faint)
            size = self.one(one[:, 0].mean())
            if len(one) > 2 * self.large * size and not into[tuple(one.T)].mean() >= 0.5:
                return Found([], [], other=f"something of another size: {len(one)} cells where a thing has {size:.0f}", faint=faint)
            for part in split(one, 2) if self.large * size < len(one) <= 2 * self.large * size else [one]:
                if into[tuple(part.T)].mean() >= 0.5:
                    put.append(part)
                    continue
                tall, wide = np.ptp(part, axis=0) + 1
                if len(part) >= self.small * size and len(part) <= self.large * size and max(tall, wide) <= LONG * min(tall, wide) and len(part) >= FULL * tall * wide:
                    left.append(part)
                elif HIDDEN * size <= len(part) < self.large * size and hides[tuple(part.T)].any():
                    half.append(part)
                else:
                    return Found([], [], other=f"something of another size: {len(part)} cells where a thing has {size:.0f}", faint=faint)
        empty = self._empty(pushed)
        every = np.zeros_like(odd)
        for one in some:
            every[tuple(one.T)] = True
        may = grown(every, 2) | grown(into, 5) | grown(self.arm, 3)
        for part in left + half:
            if (off := self._around(now, empty, part, may)) > self.halo:
                return Found([], [], other=f"something hangs on it: {off} cells, and no more than {self.halo:.0f} in its recordings", faint=faint)
        left, half = (sorted(some, key=lambda one: one[:, 1].mean()) for some in (left, half))
        return Found(left, put, half, "", faint, empty)

    def find(self, frame: np.ndarray) -> list[np.ndarray] | None:
        """What is left to pick up, from left to right, each its cells; None: not sure, leave the picture as it is."""
        if not self.sure:
            return None
        now = even(cells(frame))
        if now.shape != self.bare.shape:
            return None
        got = self._sort(now)
        return sorted(got.left + got.half, key=lambda one: one[:, 1].mean()) if not got.other else None


class Cover:
    """Paints over some things with the empty table of the recordings, as light as it is around them now, on each picture until
    the arm is back at its start."""

    def __init__(self, frame: np.ndarray, hide: list[np.ndarray], show: np.ndarray | None, empty: np.ndarray, put: list[np.ndarray] = ()) -> None:
        """hide: things on the table, and `put`, those put away. show: the one it is to see. empty: Found.empty."""
        n, small = max(1, frame.shape[1] // ACROSS), cells(frame)
        shown, mask = np.zeros((2, *empty.shape[:2]), bool)
        hidden = shown.copy()
        if show is not None:
            shown[tuple(show.T)] = True
        for one in (*hide, *put):
            hidden[tuple(one.T)] = True
        full, still = small.copy(), alike(even(small), empty) & ~grown(hidden | shown, WIDER)
        ratio = small / np.maximum(empty, 1)
        flat = np.median(small.reshape(-1, 3), axis=0) / 128
        for one in (*hide, *put):
            hole = np.zeros_like(mask)
            hole[tuple(one.T)] = True
            near = grown(hole, SHADE)
            at, rim = np.argwhere(near), np.argwhere(grown(hole, SHADE + 3) & ~near & still)
            if len(rim) >= 8:
                share = 1 / ((at[:, None] - rim[None]) ** 2).sum(axis=2).astype(np.float32)
                light = share @ ratio[tuple(rim.T)] / share.sum(axis=1, keepdims=True)
            else:
                light = np.broadcast_to(flat, (len(at), 3))
            lit = np.clip(empty[tuple(at.T)] * light, 0, 255)
            full[tuple(at.T)] = lit
            mask |= grown(hole, WIDER)
            if any(one is other for other in hide):
                now = small[tuple(at.T)]
                dark = alike(now, lit) & (now.sum(axis=1) < SHADOW * lit.sum(axis=1))
                if show is not None:
                    dark &= np.abs(at[:, None] - one[None]).max(axis=2).min(axis=1) < np.abs(at[:, None] - show[None]).max(axis=2).min(axis=1)
                mask[tuple(at[dark].T)] = True
        mask &= hidden | ~grown(shown, 1)
        soft = (mask.astype(np.float32) + (mask & ~grown(~mask, 1) | hidden & mask)) / 2
        wide = np.repeat(np.repeat(mask, n, 0), n, 1)
        self.mask = np.zeros(frame.shape[:2], bool)
        self.mask[:wide.shape[0], :wide.shape[1]] = wide
        self.at = np.nonzero(self.mask.reshape(-1))[0]
        was = frame.reshape(-1, 3)[self.at]
        self.was, self.shades, self.lit = was.astype(np.int16), tint(was.astype(np.float32)), was.sum(axis=1, dtype=np.int32)
        y, x = ((v + 0.5) / n - 0.5 for v in np.divmod(self.at, frame.shape[1]))
        y0, x0 = np.clip(np.floor(y).astype(int), 0, mask.shape[0] - 2), np.clip(np.floor(x).astype(int), 0, mask.shape[1] - 2)
        v, u = np.clip(y - y0, 0, 1)[:, None], np.clip(x - x0, 0, 1)[:, None]

        def between(a: np.ndarray) -> np.ndarray:
            return (1 - v) * ((1 - u) * a[y0, x0] + u * a[y0, x0 + 1]) + v * ((1 - u) * a[y0 + 1, x0] + u * a[y0 + 1, x0 + 1])
        self.paint, self.much = between(full).astype(np.float32), between(soft[..., None]).astype(np.float32)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        out = frame.copy()
        now = frame.reshape(-1, 3)[self.at]
        same = np.abs(now.astype(np.int16) - self.was).max(axis=1) < ARM
        shadow = (np.abs(tint(now.astype(np.float32)) - self.shades).max(axis=1) < TINT) & (now.sum(axis=1, dtype=np.int32) < self.lit)
        here = same | shadow
        out.reshape(-1, 3)[self.at[here]] = (now[here] + self.much[here] * (self.paint[here] - now[here])).round()
        return out


class Edge:
    """The cells along the edge of the pictures, against those of the one it was made of."""

    def __init__(self, frame: np.ndarray, door: np.ndarray) -> None:
        self.n = max(1, frame.shape[1] // ACROSS)
        self.h, self.w = door.shape
        self.door = np.concatenate([part.reshape(-1) for part in self._strips(door[..., None])]) > 0
        self.was = self._cells(frame)

    def _strips(self, a: np.ndarray, n: int = 1) -> tuple:
        h, w, d = self.h * n, self.w * n, EDGE * n
        return a[:d, :w], a[h - d:h, :w], a[d:h - d, :d], a[d:h - d, w - d:w]

    def _cells(self, frame: np.ndarray) -> np.ndarray:
        n = self.n
        return np.concatenate([part.reshape(part.shape[0] // n, n, part.shape[1] // n, n, 3).mean(axis=(1, 3), dtype=np.float32).reshape(-1, 3)
                               for part in self._strips(frame, n)])

    def crossed(self, frame: np.ndarray) -> bool:
        return int((~alike(self._cells(frame), self.was) & ~self.door).sum()) >= OVER


@dataclass
class OneAtATime:
    """Which one is shown, from the arm at its start to the arm at its start."""

    table: Table
    cover: Cover | None = None
    _looked: list = field(default_factory=list)
    _tried: list = field(default_factory=list)
    _left: int | None = None
    _edge: Edge | None = None
    _away: bool = False
    _other: str = ""
    _at: tuple | None = None
    _stuck: bool = False

    def step(self, now: float, frame: np.ndarray, at_start: bool) -> Seen:
        """`now` in seconds; `at_start`: the arm stands where its recordings began, and is told nothing else yet."""
        if not self.table.sure:
            return Seen(frame, None, False)
        if at_start and (self.cover is None or self._away):
            return self._look(now, frame)
        self._away, self._looked = self._away or not at_start, []
        if self.cover is None:
            return Seen(frame, None, False, self._other)
        if self._edge.crossed(frame):
            self.cover, self._other = None, "something reaches in over the edge of the picture"
            return Seen(frame, None, False, self._other)
        return Seen(self.cover(frame), self._left, True, "", self._at)

    def _look(self, now: float, frame: np.ndarray) -> Seen:
        small = even(cells(frame))
        got = self.table._sort(small)
        if got.other:
            self._looked, self.cover, self._other = [], None, got.other
            return Seen(frame, None, False, got.other)
        if self._looked:
            was, moved = self._looked[-1][1], new(small, self._looked[-1][2], 1)
            before, after = was.left + was.half, got.left + got.half
            if moved.sum() >= OVER or len(before) != len(after) or any(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)) > 1 for a, b in zip(before, after)):
                self._looked, self._other = [], "something moves"
        self._looked.append((now, got, small))
        if len(self._looked) < LOOKS or now - self._looked[0][0] < STILL_S:
            return Seen(frame, None, False, self._other)
        self._begin(frame, got)
        return Seen(self.cover(frame) if self.cover else frame, self._left, True, "", self._at)

    def _begin(self, frame: np.ndarray, got: Found) -> None:
        some = got.left + got.half
        at = [one.mean(axis=0) for one in some]
        for spot in self._tried:
            spot[1] += spot[2] and any(np.linalg.norm(a - spot[0]) < SAME for a in at)
            spot[2] = False
        self._left, self._edge, self._away, self._other, self._looked, self.cover, self._at = len(at), Edge(frame, self.table.door), False, "", [], None, None
        self._stuck = False
        if not at:
            return
        failed = [max((n for where, n, _ in self._tried if np.linalg.norm(a - where) < SAME), default=0) for a in at]
        self._stuck = min(failed) >= TRIES
        pick = min(range(len(at)), key=lambda i: (failed[i] >= TRIES, i >= len(got.left), failed[i], at[i][1]))
        spot = next((s for s in self._tried if np.linalg.norm(at[pick] - s[0]) < SAME), None)
        if spot is None:
            self._tried.append(spot := [at[pick], 0, False])
        spot[2] = True
        n = max(1, frame.shape[1] // ACROSS)
        self._at = tuple(float(v) for v in (at[pick] + 0.5) * n)
        self.cover = Cover(frame, [one for i, one in enumerate(some) if i != pick], some[pick], got.empty, got.put)

    @property
    def stuck(self) -> bool:
        """Each of those left was shown TRIES times and is still there: ask before the next round, it would begin with one of them again."""
        return self._stuck

    def clear(self, frame: np.ndarray) -> bool:
        """Whether nothing reaches in over the edge of the picture now, the arm wherever it stands."""
        return self._edge is None or not self._edge.crossed(frame)


def stands_still(firsts: np.ndarray, lasts: np.ndarray) -> float:
    """How much of the picture is the same from one recording to the next, 0 to 1: a camera on the arm sees another table
    each time, one that stands still sees the same. Take the camera with the most, and none below 0.9."""
    some = np.stack([even(cells(a)) for a in np.concatenate([firsts, lasts])])
    middle = np.median(some, axis=0)
    return float(np.mean([1 - new(a, middle).mean() for a in some]))


NOT_HERE = "your recordings are not on this computer"
ALL_MOVE = "none of the cameras in your recordings stands still"
LIKE_A_HAND = "its colour is too close to a hand's"
UNCLEAR = "in your recordings it is not clear enough what lies on the table"


def before_enter(seen: list) -> tuple[int | None, Table | None, str]:
    """
    Asked once, before the first Enter: may several lie on the table, or is it one at a time, and why?

    seen: what each camera saw in the recordings, (firsts, lasts, during), or None where there are none of it here.
    Several may: (which camera, its Table, ""). One at a time: (None, None, why), in words for the person, to stand after
    "one at a time: ". It takes the seconds that Table() takes.
    """
    here = [(stands_still(one[0], one[1]), i) for i, one in enumerate(seen) if one is not None and len(one[0])]
    if not here:
        return None, None, NOT_HERE
    still, i = max(here)
    if still < 0.9:
        return None, None, ALL_MOVE
    table = Table(*seen[i])
    if table.sure:
        return i, table, ""
    return None, None, LIKE_A_HAND if getattr(table, "like_skin", 0.0) > 0.1 else UNCLEAR
