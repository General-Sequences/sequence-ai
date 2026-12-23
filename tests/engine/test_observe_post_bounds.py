# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What one post of a robot's observations may hold compressed, on serve() as on the platform's workers, which turn a post
back with the same code (sequence_ai.base.codec.compressed.expand_post): its compressed items turn back into 128 MiB at
most in all - what a server takes as a body, its limit= where it is given a smaller one - and it holds 4096 of them at
most. A post past either is refused 413 post_too_large at the first item past it, which the refusal names with the
limit, before any of the post is decompressed - its episode goes on, and an SDK sends those observations again in posts
of half as many; one up to both is taken, and one with an item that says it holds 0 is refused 400.

    python -m pytest -q tests/engine/test_observe_post_bounds.py
"""
from __future__ import annotations

import json
import tracemalloc

import pytest

pytest.importorskip("sequence_ai.base")         # serve() takes each robot's stream, which needs sequence-base
np = pytest.importorskip("numpy")

from sequence_ai.base.codec import compressed  # noqa: E402
from sequence_ai.base.constants.limits import MAX_STREAM_BYTES  # noqa: E402
from sequence_ai.engine.serve import App  # noqa: E402
from sequence_ai.network import msgpack_io  # noqa: E402
from tests.engine.test_serve import _OBSERVE, _request, _run  # noqa: E402

MOST, ITEMS = 2 * MAX_STREAM_BYTES, 4096        # what a post's items may come to turned back, and how many it may hold


def _posted(frames: list, **server) -> tuple:
    """`frames`, (seq, inputs), posted as one to a server of their own (App(**server)): its status, the body it
    answered, the most bytes this process held while it answered, and the post's own."""
    app = App(lambda o: {"x": 1}, **server)
    body = msgpack_io.pack({"episode_id": "e1", "frames": [{"seq": s, "inputs": v} for s, v in frames], "skipped": []})
    tracemalloc.start()
    try:
        status, _, said = _run(_request(app, "POST", "/observe", body, headers=_OBSERVE))
        held = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
        app.close()
    return status, json.loads(said), held, len(body)


def _cameras(count: int, side: int) -> dict:
    """`count` cameras' pictures as connect(pictures="exact") sends them, each a compressed item of side² zeros."""
    picture = compressed.compress(np.zeros((side, side), np.uint8), "zstd")
    return {f"camera_{c}": picture for c in range(count)}


def test_a_post_whose_items_turn_back_past_what_a_post_may_is_refused_at_that_item_before_any_is_decompressed():
    """64 observations of 4 cameras, each picture 1 MiB as it is - an item every worker takes - 256 MiB in all from a
    post of a few kilobytes: refused at the 129th, observation 32's first camera, the first past 128 MiB."""
    status, said, held, sent = _posted([(s, _cameras(4, 1024)) for s in range(64)])
    assert sent < 64 * 1024
    assert held < MOST, f"{held} bytes held to answer {status}: {said}"
    assert (status, said.get("details")) == (413, {"reason": "post_too_large"})
    assert ("compressed item 129 of the post (observation 32's) turns its items back into 135266304 bytes, past the "
            f"{MOST} a post's may come to") in said["detail"]


def test_a_post_of_more_items_than_a_post_may_hold_is_refused_at_the_first_past_them():
    """65 observations of 64 cameras, each picture 16 bytes: 4160 items, past the 4096 a post may hold at the first
    camera of observation 64."""
    status, said, _, _ = _posted([(s, _cameras(64, 4)) for s in range(65)])
    assert (status, said.get("details")) == (413, {"reason": "post_too_large"})
    assert f"compressed item 4097 of the post (observation 64's) is past the {ITEMS} a post may hold" in said["detail"]


def test_a_post_of_as_many_items_as_a_post_may_hold_is_taken():
    status, said, _, _ = _posted([(s, _cameras(64, 4)) for s in range(64)])
    assert (status, said) == (200, {"through": 63})


def test_a_server_takes_as_a_body_what_a_worker_of_the_platform_takes_and_a_post_turns_back_into_as_much():
    """serve()'s LIMIT is limits.MAX_POST_BYTES word for word: serve.py is read on Python 3.9, where the contract is
    not."""
    from sequence_ai.base.constants import limits
    from sequence_ai.engine import serve as serving

    assert serving.LIMIT == limits.MAX_POST_BYTES


def test_a_post_to_a_server_of_a_smaller_limit_turns_back_into_no_more_than_it_takes_as_a_body():
    """serve(limit=1 MiB): two pictures of 1 MiB as they are, a post of a few hundred bytes, refused at the second -
    compressed, a post holds no more than it may be sent as it is; one of them is taken."""
    status, said, _, sent = _posted([(s, _cameras(1, 1024)) for s in range(2)], limit=1 << 20)
    assert sent < 4096
    assert (status, said.get("details")) == (413, {"reason": "post_too_large"})
    assert ("compressed item 2 of the post (observation 1's) turns its items back into 2097152 bytes, past the "
            "1048576 a post's may come to") in said["detail"]
    assert _posted([(0, _cameras(1, 1024))], limit=1 << 20)[:2] == (200, {"through": 0})


def test_a_post_with_an_item_that_says_it_holds_nothing_is_refused_400_as_one_that_does_not_read():
    bomb = {**compressed.compress(b"\0" * 100_000, "zlib"), "n": 0}
    status, said, _, _ = _posted([(0, {"camera_0": bomb})])
    assert (status, said.get("details")) == (400, {"reason": "observe"})
    assert "compressed item 1 of the post (observation 0's) says it holds 0 bytes" in said["detail"]
