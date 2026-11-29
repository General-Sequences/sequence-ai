# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The episodes one of whose observations failed - refused, unreadable, or never handed to the policy - in which no act is
answered until their robot ends them: an act after it would be answered from what the robot saw before it.

    failed = FailedEpisodes(kept=64)
    failed.add(episode_id, why)          # the first failure stands; what was let go of for it, each still failed
    failed.get(episode_id)               # why; LET_GO once `kept` later ones failed; None for one that has not failed
    failed.end(episode_id)               # its robot ended it

In one sentence: why each failed is kept for the latest `kept` of them → one let go of is marked in a filter of a fixed
size, which never loses a mark (a Bloom filter: HASHES of its BITS are set by each id) → an id whose bits are all set
has failed.

WHY none is ever forgotten: a robot whose episode failed and was forgotten goes on under the same id, its acts answered
from before the failure, or on a state it never reached.
WHY a filter: a client that ends none of its episodes would grow any list of them for good. This one takes 1 MiB, made
once the first is let go of. What it costs: an id that never failed may match one by chance - 1 in 200 million once
100,000 were let go of, 1 in 50 past a million - and is then refused as failed: its robot starts another episode. An id
let go of stays failed even once its robot ends it, so a new episode takes a new id, as every client's does.

Standard library only.
"""
from __future__ import annotations

import collections
import hashlib
from typing import Any, Optional

__all__ = ["BITS", "HASHES", "LET_GO", "SAID", "FailedEpisodes"]

BITS, HASHES = 1 << 23, 8                                        # 1 MiB, and how many of its bits each id sets
LET_GO = object()                                                # why an episode failed, where that was let go of
# what an act is told of an episode whose own failure was let go of
SAID = ("one of this episode's observations failed, and what failed is no longer kept: end the episode "
        "(end_episode()) and start a new one, under a new id")


class FailedEpisodes:
    """The episodes that failed (the module's docstring): why, for the latest `kept` of them, and that they did, for
    every other."""

    def __init__(self, kept: int = 4096) -> None:
        self._kept = max(1, int(kept))
        self._why: collections.OrderedDict = collections.OrderedDict()
        self._marks: Optional[bytearray] = None                  # made as the first is let go of

    def add(self, episode_id: Any, why: Any) -> list:
        """The episode failed, for `why` unless it had failed already. The episodes whose why is let go of for it."""
        if self.get(episode_id) is None:
            self._why[episode_id] = why
        gone = []
        while len(self._why) > self._kept:
            gone.append(self._why.popitem(last=False)[0])
            if self._marks is None:
                self._marks = bytearray(BITS // 8)
            for bit in _bits(gone[-1]):
                self._marks[bit >> 3] |= 1 << (bit & 7)
        return gone

    def get(self, episode_id: Any) -> Any:
        """Why the episode failed, LET_GO where that is no longer kept, or None for one that has not failed."""
        why = self._why.get(episode_id)
        if why is None and self._marks is not None and all(
                self._marks[bit >> 3] >> (bit & 7) & 1 for bit in _bits(episode_id)):
            return LET_GO
        return why

    def __contains__(self, episode_id: Any) -> bool:
        return self.get(episode_id) is not None

    def end(self, episode_id: Any) -> None:
        """Its robot ended the episode: a new one under its id may begin - but where its why was let go of."""
        self._why.pop(episode_id, None)


def _bits(episode_id: Any) -> list:
    """The bits of the filter `episode_id` sets."""
    digest = hashlib.blake2b(str(episode_id).encode("utf-8", "surrogatepass"), digest_size=4 * HASHES).digest()
    return [int.from_bytes(digest[at:at + 4], "little") % BITS for at in range(0, 4 * HASHES, 4)]
