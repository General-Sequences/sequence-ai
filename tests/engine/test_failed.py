# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The record of the episodes an observation of which failed (sequence_ai/engine/failed.py): why each did, its first
failure's, for the latest of them; that it did for every other, in a fixed size, however many fail after it; and what
its robot's end clears.

    python -m pytest -q tests/engine/test_failed.py
"""
from __future__ import annotations

import pytest

from sequence_ai.engine.failed import BITS, LET_GO, FailedEpisodes


def test_the_first_failure_of_an_episode_is_the_one_kept_and_its_end_clears_it():
    failed = FailedEpisodes()
    assert failed.get("e1") is None and "e1" not in failed
    assert failed.add("e1", "frame 1 was refused") == [] and failed.add("e1", "frame 2 was refused") == []
    assert failed.get("e1") == "frame 1 was refused" and "e1" in failed and "e2" not in failed
    failed.end("e1")
    failed.end("never failed")
    assert failed.get("e1") is None
    failed.add("e1", "frame 0 was refused")                     # a new one under its id fails anew
    assert failed.get("e1") == "frame 0 was refused"


def test_an_episode_let_go_of_is_still_failed_however_many_fail_after_it():
    failed, ids = FailedEpisodes(kept=4), [f"e-{n}" for n in range(20_000)]
    gone = [old for eid in ids for old in failed.add(eid, "why")]
    assert gone == ids[:-4]                                     # in the order they failed, each said once
    assert all(failed.get(eid) is LET_GO for eid in ids[:-4])
    assert [failed.get(eid) for eid in ids[-4:]] == ["why"] * 4
    # none of as many that never failed is taken for one that did
    assert not any(f"new-{n}" in failed for n in range(20_000))
    assert len(failed._marks) == BITS // 8 == 1 << 20           # 1 MiB, whatever was let go of


def test_the_end_of_an_episode_let_go_of_does_not_make_it_one_that_never_failed():
    """Its marks are others' too, so they stay: a new episode of its robot's takes a new id."""
    failed = FailedEpisodes(kept=1)
    failed.add("old", "why")
    failed.add("newer", "why")
    failed.end("old")
    assert failed.get("old") is LET_GO
    failed.end("newer")
    assert failed.get("newer") is None


@pytest.mark.parametrize("episode", ["", "e" * 4096, "\u6293\u676f\u5b50", "\ud800", None, 7])
def test_any_id_a_client_sends_is_kept(episode):
    failed = FailedEpisodes(kept=1)
    failed.add(episode, "why")
    failed.add("newer", "why")
    assert failed.get(episode) is LET_GO
