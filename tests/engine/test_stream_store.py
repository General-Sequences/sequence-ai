# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
engine.stream: an episode's observations kept in order and forwarded to the copy of its policy in order; an act waits
for the ones before it and is refused, from the first missing, when they do not come; a robot that moved here is whole
from the first frame it sends; numbers the robot left out count as had, and an act whose newest it left out is answered
from a newer one or not at all; an episode an observation of which failed answers no act until its robot ends it; an
episode or a server past what it keeps refuses a post - or, for a post that may shed, lets its oldest unread go; an
episode read back from its saved state begins after it. The same module the hosted platform's workers run.

    python -m pytest -q tests/engine/test_stream_store.py
"""
from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("sequence_ai.base")       # engine.stream reads the contract's codec and limits: Python 3.10+

from sequence_ai.engine import stream as stream_mod  # noqa: E402
from sequence_ai.engine.failed import SAID, FailedEpisodes  # noqa: E402
from sequence_ai.engine.stream import Deferred, EpisodeFailed, StreamError, StreamStore  # noqa: E402


def frames_through(observe):
    async def observe_frames(episode_id, frames, handed=None):
        answers = []
        for seq, inputs in frames:
            answers.append(await observe(episode_id, seq, inputs))
            if not (isinstance(answers[-1], dict) and answers[-1].get("ok")):
                break
        return answers
    return observe_frames


def _frames(*seqs):
    return [(s, {"frame": s}) for s in seqs]


async def _handed(store, episode):
    """The frames of `episode` kept in `store` handed to its replica, as (seq, frame) in order."""
    seen = []

    async def observe(eid, seq, inputs):
        seen.append((seq, inputs["frame"]))
        return {"ok": True}

    await store.forward(episode, frames_through(observe))
    return seen


def _observed(store, episode):
    return asyncio.run(_handed(store, episode))


def test_frames_go_to_the_replica_in_order_then_they_are_forgotten():
    store = StreamStore()
    assert store.put("e1", _frames(0, 1, 2), [], 300) == 2
    assert _observed(store, "e1") == [(0, 0), (1, 1), (2, 2)]
    assert store.bytes == 0                                      # gone: forgotten
    assert store.put("e1", _frames(3, 4), [], 200) == 4
    assert _observed(store, "e1") == [(3, 3), (4, 4)]
    assert _observed(store, "e1") == []                          # nothing since


def test_a_frame_sent_again_is_answered_never_kept_twice_and_gaps_wait_for_their_frames():
    store = StreamStore()
    assert store.put("e1", _frames(0, 2), [], 200) == 0          # 1 missing: whole through 0
    assert store.put("e1", _frames(0, 1), [], 200) == 2          # 0 again, 1 fills the gap
    assert store.bytes == 300                                    # 0, 1 and 2 once each
    assert _observed(store, "e1") == [(0, 0), (1, 1), (2, 2)]
    assert store.put("e1", _frames(1, 2), [], 200) == 2          # already gone: not kept
    assert store.bytes == 0


def test_skipped_numbers_are_not_waited_for():
    store = StreamStore()
    assert store.put("e1", _frames(0, 2), [1], 200) == 2
    assert _observed(store, "e1") == [(0, 0), (2, 2)]
    asyncio.run(asyncio.wait_for(store.before("e1", 3), timeout=1.0))


def test_an_act_waits_for_frames_on_their_way_and_one_that_never_comes_is_named():
    async def main():
        store = StreamStore(wait_s=1.0)

        async def observe(eid, seq, inputs):
            return {"ok": True}

        store.put("e1", _frames(0), [], 100)
        await store.forward("e1", frames_through(observe))
        waiting = asyncio.ensure_future(store.before("e1", 3))
        await asyncio.sleep(0.05)
        assert not waiting.done()
        store.put("e1", _frames(1, 2), [], 200)
        await store.forward("e1", frames_through(observe))
        await waiting
        quick = StreamStore(wait_s=0.1)
        quick.put("e2", _frames(0, 1), [], 200)
        await quick.forward("e2", frames_through(observe))
        with pytest.raises(StreamError) as missing:
            await quick.before("e2", 5)
        assert missing.value.missing and missing.value.first == 2
        await quick.before("e2", 2)                              # nothing waited for: its 0 and 1 went

    asyncio.run(main())


def test_frames_no_copy_could_take_go_again_as_an_act_of_their_episode_comes(monkeypatch):
    """An episode's frames no copy has room for wait to go again, longer each time - 30 s here. An act of the episode
    may be what makes the room (its robot has left the episode that holds the copy), so they go again as it comes: it
    waits for none of that."""
    monkeypatch.setattr(stream_mod, "_DEFERRED_FIRST_S", 30.0)
    room, tries = [], []

    async def observe(eid, frames, handed):
        tries.append(len(frames))
        if not room:
            raise Deferred("all replicas bound to active episodes (1)", no_place=True)
        return [{"ok": True}] * len(frames)

    async def main():
        store = StreamStore(wait_s=2.0)
        store.put("e2", _frames(0), [], 100)
        forwarding = asyncio.ensure_future(store.forward("e2", observe))
        while not tries:
            await asyncio.sleep(0)
        room.append(True)
        assert await store.before("e2", 1) == 1
        await forwarding
        assert tries == [1, 1]

    asyncio.run(main())


def test_an_episode_is_whole_from_the_first_frame_a_worker_is_sent():
    """A robot moved to this server sends what it kept since its last served act: frames 25 on, not 0 on."""
    async def main():
        store = StreamStore(wait_s=0.1)
        seen = []

        async def observe(eid, seq, inputs):
            seen.append(seq)
            return {"ok": True}

        with pytest.raises(StreamError) as missing:
            await store.before("e1", 30)                         # the act first, on a worker that has nothing
        assert missing.value.first == 0
        assert store.put("e1", _frames(25, 26, 27, 28, 29), [], 500) == 29
        await store.forward("e1", frames_through(observe))
        assert seen == list(range(25, 30))
        await store.before("e1", 30)

    asyncio.run(main())


@pytest.mark.parametrize("limits, size", [({"max_frames": 2}, 30), ({"max_bytes": 100}, 300),
                                          ({"max_worker_bytes": 100}, 300)])
def test_past_a_limit_a_post_is_refused_whole(limits, size):
    store = StreamStore(**limits)
    with pytest.raises(StreamError) as over:
        store.put("e1", _frames(0, 1, 2), [], size)
    assert not over.value.missing and store.bytes == 0
    assert store.put("e1", _frames(0), [], 10) == 0              # a smaller one is kept


async def _left_out(store, n: int, newest: int) -> str:
    """What an act at `n` is told where its robot left out `newest`, the newest before it, and sent none since."""
    with pytest.raises(StreamError) as none:
        await asyncio.wait_for(store.before("e1", n), timeout=2.0)
    assert none.value.left_out and not none.value.busy and not none.value.missing
    assert none.value.first == newest
    return str(none.value)


@pytest.mark.parametrize("limits", [{"max_frames": 2}, {"max_bytes": 250}, {"max_worker_bytes": 250}],
                         ids=["observations", "bytes", "the server's bytes"])
def test_an_act_whose_newest_observation_had_no_room_is_answered_from_a_newer_one_or_not_at_all(limits):
    """The robot's SDK sends the numbers of frames this refused as `skipped`: taken even when the episode is full, as
    they hold nothing. The act after them was served with the frames that were kept, each older than one its robot had
    sent (0.67.0). Where no newer one comes it is told to observe again, and why; once one does, it goes on."""
    async def main():
        store = StreamStore(wait_s=0.1, **limits)
        assert store.put("e1", _frames(0, 1), [], 200) == 1
        with pytest.raises(StreamError) as over:
            store.put("e1", _frames(2), [], 100)                 # past what it keeps: refused whole
        assert not over.value.missing
        assert store.put("e1", [], [2], 0) == 2                  # left out: whole through it
        assert await _handed(store, "e1") == [(0, 0), (1, 1)]    # which makes room
        assert await store.before("e1", 2) == 2                  # asked after 0 and 1 alone
        assert await _left_out(store, 3, 2) == (f"observation 2 of episode e1 was not taken ({over.value}), and no "
                                                "newer one came: observe() again, then act()")
        assert store.put("e1", _frames(3), [], 100) == 3         # a newer one, with room for it
        with pytest.raises(StreamError) as waits:
            await store.before("e1", 3)                          # its copy has not taken it: still not from before 2
        assert waits.value.busy
        assert await _handed(store, "e1") == [(3, 3)]
        assert await store.before("e1", 3) == 4                  # the act asked after 2 is answered from 3
        assert await store.before("e1", 4) == 4

    asyncio.run(main())


def test_a_newer_observation_refused_too_is_not_taken_for_one_that_came():
    """The act's newest, 1, had no room, nor had 2, which came after the act was asked."""
    async def main():
        store = StreamStore(max_frames=1, wait_s=0.1)
        store.put("e1", _frames(0), [], 100)
        for seq in (1, 2):
            with pytest.raises(StreamError):
                store.put("e1", _frames(seq), [], 100)
            store.put("e1", [], [seq], 0)
        assert await _handed(store, "e1") == [(0, 0)]
        await _left_out(store, 2, 1)
        await _left_out(store, 3, 2)
        store.put("e1", _frames(3), [], 100)
        assert await _handed(store, "e1") == [(3, 3)]
        assert [await store.before("e1", n) for n in (1, 2, 3, 4)] == [1, 4, 4, 4]

    asyncio.run(main())


def test_an_act_reads_the_newer_observation_its_newest_was_left_out_for():
    """A robot that observes while it acts: its observation 1 waited to be posted, 2 stood behind it, and its SDK left 1
    out for 2 (ObserveStream._newest) - after its act at 2 was asked. Nothing waited for 2, and the act was answered
    from 0. The copy of a batching policy is handed an act's frames up to the number this returns."""
    async def main():
        store = StreamStore(wait_s=2.0)
        free, handed_to = asyncio.Event(), []

        async def observe(eid, frames, handed=None):
            await free.wait()                                    # its copy in an earlier call
            handed_to.extend(s for s, _ in frames)
            return [{"ok": True} for _ in frames]

        async def queued(eid, frames, handed):
            handed()                                             # a batching policy's copy: in its queue, not read yet
            return await observe(eid, frames)

        for episode, copy in (("e1", observe), ("e2", queued)):
            free.set()
            store.put(episode, _frames(0), [], 100)
            await store.forward(episode, copy)
            assert await store.before(episode, 1) == 1
            free.clear()
            store.put(episode, _frames(2), [1], 100)
            act = asyncio.ensure_future(store.before(episode, 2))
            await asyncio.sleep(0.05)
            assert not act.done()                                # 2 is here, and no copy has it
            going = asyncio.ensure_future(store.forward(episode, copy))
            await asyncio.sleep(0.05)
            assert act.done() is (copy is queued)
            free.set()
            await going
            assert await act == 3
        assert handed_to == [0, 2, 0, 2]

    asyncio.run(main())


def test_an_act_waits_for_room_as_long_as_its_robot_goes_on_observing(monkeypatch):
    """Newer observations keep coming and are refused: it is the server that has no room, so the act is busy, which its
    robot waits out, and the first there is room for is the one it is answered from. Once none comes any more, it is
    told to observe again."""
    monkeypatch.setattr("sequence_ai.engine.stream._NEWER_S", 0.1)

    async def main():
        store = StreamStore(max_worker_bytes=250, wait_s=0.5)
        store.put("other", _frames(0, 1), [], 200)               # another robot's, its copy busy: no room for e1's
        room, store._awaited = store._awaited, lambda *_: False  # and its policy not free to take one past that
        numbers = iter(range(1000))

        async def observes(for_s):
            end = asyncio.get_running_loop().time() + for_s
            while asyncio.get_running_loop().time() < end:
                seq = next(numbers)
                try:
                    store.put("e1", _frames(seq), [], 100)
                    await store.forward("e1", frames_through(_take))
                except StreamError:
                    store.put("e1", [], [seq], 0)
                await asyncio.sleep(0.02)

        async def _take(eid, seq, inputs):
            taken.append(seq)
            return {"ok": True}

        taken = []
        robot = asyncio.ensure_future(observes(1.0))
        await asyncio.sleep(0.05)
        with pytest.raises(StreamError, match="was not taken, nor any newer one") as busy:
            await store.before("e1", 1)
        assert busy.value.busy and not busy.value.left_out
        act = asyncio.ensure_future(store.before("e1", 1))
        await asyncio.sleep(0.2)
        assert not act.done()
        store.end("other")                                       # room
        store._awaited = room
        assert await asyncio.wait_for(act, 1.0) == taken[0] + 1
        await robot

    asyncio.run(main())


def test_an_episode_left_idle_is_not_answered_from_before_what_its_robot_left_out():
    """Its record here goes after its TTL; its copy's observations may not. Its robot says again what it left out."""
    now = [0.0]
    store = StreamStore(max_frames=1, wait_s=0.1, ttl_s=10.0, clock=lambda: now[0])
    store.put("e1", _frames(0), [], 100)
    with pytest.raises(StreamError):
        store.put("e1", _frames(1), [], 100)
    store.put("e1", [], [1], 0)
    assert _observed(store, "e1") == [(0, 0)]
    now[0] = 11.0
    store.put("other", [], [], 0)
    assert "e1" not in store
    store.put("e1", [], [1], 0)
    assert _observed(store, "e1") == []

    async def act():
        waits = asyncio.ensure_future(store.before("e1", 2))
        await asyncio.sleep(0.02)
        now[0] += 1.0
        store.put("e1", [], [1], 0)                              # wakes it: the clock here is the test's
        return await waits

    with pytest.raises(StreamError) as none:
        asyncio.run(act())
    assert none.value.left_out


@pytest.mark.parametrize("limits", [{"max_frames": 4}, {"max_bytes": 400}, {"max_worker_bytes": 400}],
                         ids=["observations", "bytes", "the server's bytes"])
def test_the_observation_its_policy_waits_for_is_always_let_in(limits):
    """A robot whose client leaves nothing out: 4 to 7 were refused for want of room, and as its policy read, 8 to 11
    took it all - none of which it can read before 4. Each time 4 was sent again it was refused, and nothing more was
    ever read. It is let in, one post at a time, as its policy reads; and nothing kept is let go of."""
    async def main():
        store = StreamStore(wait_s=5.0, **limits)
        assert store.put("e1", _frames(0, 1, 2, 3), [], 400) == 3
        for _ in range(2):                                               # its policy has not read 0 yet: no more
            with pytest.raises(StreamError):
                store.put("e1", _frames(4, 5), [], 200)
        assert await _handed(store, "e1") == [(s, s) for s in range(4)]
        assert store.put("e1", _frames(8, 9, 10, 11), [], 400) == 3      # full again, 4 to 7 to come
        for later in ((12,), (5, 6)):                                    # neither is what it waits for
            with pytest.raises(StreamError):
                store.put("e1", _frames(*later), [], 100 * len(later))
        assert store.put("e1", _frames(4, 5), [], 200) == 5              # one post past the most it keeps ...
        with pytest.raises(StreamError):
            store.put("e1", _frames(6, 7), [], 200)                      # ... and no second, till its policy has it
        assert await _handed(store, "e1") == [(4, 4), (5, 5)]
        assert store.put("e1", _frames(6, 7), [], 200) == 11
        assert await _handed(store, "e1") == [(s, s) for s in (6, 7, 8, 9, 10, 11)]
        assert await store.before("e1", 12) == 12
        assert store.bytes == 0

    asyncio.run(main())


def test_robots_whose_observations_fill_a_server_together_each_get_what_their_policies_wait_for():
    """Each holds the room another's needs, and waits for one before all it holds."""
    async def main():
        store = StreamStore(wait_s=5.0, max_worker_bytes=600)
        for episode in ("e1", "e2", "e3"):
            assert store.put(episode, _frames(0), [], 10) == 0
            assert await _handed(store, episode) == [(0, 0)]
            assert store.put(episode, _frames(2, 3), [], 200) == 0
        for episode in ("e1", "e2", "e3"):
            with pytest.raises(StreamError):
                store.put(episode, _frames(4), [], 100)
        for episode in ("e1", "e2", "e3"):
            assert store.put(episode, _frames(1), [], 100) == 3
        for episode in ("e1", "e2", "e3"):
            assert await _handed(store, episode) == [(1, 1), (2, 2), (3, 3)]
        assert store.bytes == 0

    asyncio.run(main())


def test_a_post_of_more_than_a_server_keeps_is_refused_whatever_waits_for_it():
    """Its robot sends it in smaller ones, the first of which is let in."""
    store = StreamStore(max_frames=2, max_bytes=250, max_worker_bytes=10_000)
    for frames, size in ((_frames(0, 1, 2), 30), (_frames(0, 1), 300)):
        with pytest.raises(StreamError):
            store.put("e1", frames, [], size)
    assert store.put("e1", _frames(0), [], 250) == 0
    small = StreamStore(max_worker_bytes=100)
    with pytest.raises(StreamError):
        small.put("e1", _frames(0), [], 101)


# ── blocks ────────────────────────────────────────────────────────────────────────────────────────────────────────────

class _Cuts:
    """A robot's side of blocks: each observation's arrays cut as its SDK cuts them, its post carrying the contents its
    server does not hold as both count it - every one again from a number its server said it lacks."""

    def __init__(self, store):
        np = pytest.importorskip("numpy")
        self.blocks = pytest.importorskip("sequence_ai.base.codec.blocks")
        self.store, self.held, self.sent = store, self.blocks.Retention(), {}
        self.rng = np.random.default_rng(0)

    def array(self, kib: int):
        return self.rng.integers(0, 255, kib * 1024, "u1")

    def post(self, seq: int, value: dict, again: bool = False) -> int:
        encoded, contents, used = self.blocks.encode(value)
        self.sent[seq] = value
        carried = {b: bytes(contents[b]) for b in contents if again or not self.held.holds(b)}
        if not again:
            self.held.use(used)
        through = self.store.put("e1", [(seq, encoded)], [], 100 + sum(map(len, carried.values())), blocks=carried)
        self.carried = len(carried)
        return through


def test_an_observation_of_new_data_is_never_refused_for_the_ones_before_it():
    """Each holds 30 KiB its robot never sent before, and 3 of them are all an episode keeps: refusing the 4th, nothing
    would ever let one of the first three go."""
    async def main():
        store = StreamStore(max_bytes=100 * 1024)
        robot = _Cuts(store)
        static = robot.array(20)
        for seq in range(30):
            value = {"seq": seq, "new_user": robot.array(30), "map_user": static}
            assert robot.post(seq, value) == seq, seq                    # whole: turned back, nothing asked for again
            assert robot.carried == (2 if seq == 0 else 1)               # the one sent before went once
            assert store._block_bytes <= 100 * 1024
            seen = await _handed_whole(store)
            assert [s for s, _ in seen] == [seq]
            for key in ("new_user", "map_user"):
                assert (seen[0][1][key] == value[key]).all()
            assert await store.before("e1", seq + 1) == seq + 1

    asyncio.run(main())


async def _handed_whole(store):
    seen = []

    async def observe(eid, frames, handed=None):
        seen.extend(frames)
        return [{"ok": True}] * len(frames)

    await store.forward("e1", observe)
    return seen


def test_a_block_let_go_of_and_named_again_is_asked_for_and_never_taken_for_another():
    """Both count what the last 8 observations used as held, and an observation of the first's array names it alone."""
    async def main():
        store = StreamStore(max_bytes=100 * 1024, wait_s=0.2)
        robot = _Cuts(store)
        first = robot.array(30)
        for seq, array in enumerate((first, *(robot.array(30) for _ in range(3)))):
            assert robot.post(seq, {"a_user": array}) == seq
            assert [s for s, _ in await _handed_whole(store)] == [seq]
        assert robot.post(4, {"a_user": first}) == 3                     # its content is not here, nor in the post
        assert robot.carried == 0 and await _handed_whole(store) == []
        with pytest.raises(StreamError) as lacking:
            await store.before("e1", 5)
        assert lacking.value.missing and lacking.value.first == 4
        assert robot.post(4, robot.sent[4], again=True) == 4             # as its robot sends it again
        (seq, value), = await _handed_whole(store)
        assert seq == 4 and (value["a_user"] == first).all()
        assert await store.before("e1", 5) == 5

    asyncio.run(main())


def test_no_block_an_observation_here_is_yet_to_be_turned_back_from_makes_room():
    """3 to 5 wait for 2: the blocks they name are here, and each is what its array is turned back from - an older one
    that none of them names makes room, and where none is left an observation is refused, but the one they wait for."""
    async def main():
        store = StreamStore(max_bytes=100 * 1024, wait_s=0.2)
        robot = _Cuts(store)
        old = robot.array(20)
        values = [{"a_user": old}, {"a_user": robot.array(30)}]
        for seq, value in enumerate(values):
            assert robot.post(seq, value) == seq
            assert len(await _handed_whole(store)) == 1
        values += [{"a_user": robot.array(40)}, {"a_user": robot.array(20)},
                   {"a_user": robot.array(20), "b_user": old}, {"a_user": robot.array(20)}]
        for seq in (3, 4, 5):
            assert robot.post(seq, values[seq]) == 1
            assert robot.carried == 1                                    # old's content went with 0 alone
        with pytest.raises(StreamError, match="bytes of blocks"):
            robot.post(6, {"a_user": robot.array(30)})
        assert robot.post(2, values[2], again=True) == 5
        seen = await _handed_whole(store)
        assert [s for s, _ in seen] == [2, 3, 4, 5]
        for s, got in seen:
            assert set(got) == set(values[s]) and all((got[key] == values[s][key]).all() for key in got)
        assert await store.before("e1", 6) == 6

    asyncio.run(main())


@pytest.mark.parametrize("limits", [{"max_frames": 4}, {"max_bytes": 40}], ids=["observations", "bytes"])
@pytest.mark.parametrize("begins", [0, 1, 100])
def test_an_episode_begins_where_its_robots_first_post_does_though_it_was_refused(limits, begins):
    """More than there is room for at once, as an upload that begins with all its robot made while its connection
    opened. What comes after it waits for it, as it would for any the robot sends again: its policy reads nothing of
    the episode before its first observation, and an act says from which to send. An episode that began with the first
    post taken would answer those before it as had, and never hand them to an observe function."""
    store = StreamStore(**limits, wait_s=0.05)
    six, two = list(range(begins, begins + 6)), list(range(begins + 6, begins + 8))
    with pytest.raises(StreamError):
        store.put("e1", _frames(*six), [], 60)
    assert store.put("e1", _frames(*two), [], 20) == begins - 1
    assert _observed(store, "e1") == []
    with pytest.raises(StreamError) as missing:
        asyncio.run(store.before("e1", begins + 8))
    assert missing.value.first == begins
    assert store.room("e1", begins, 10)
    read = []
    for seq in six:                                                  # sent again, one a post: each let in
        store.put("e1", _frames(seq), [], 10)
        read += _observed(store, "e1")
    assert [seq for seq, _ in read] == [*six, *two]


def test_the_first_observation_of_an_episode_that_goes_on_here_is_let_in_whatever_waits_for_it():
    """It began elsewhere, so here with 100: what its policy waits for as much as 0 is."""
    store = StreamStore(max_frames=4)
    with pytest.raises(StreamError):
        store.put("e1", _frames(*range(100, 105)), [], 5)
    assert store.put("e1", _frames(105, 106, 107, 108), [], 4) == 99
    assert not store.room("e1", 109, 1) and store.room("e1", 100, 1)
    assert store.put("e1", _frames(100), [], 1) == 100 and _observed(store, "e1") == [(100, 100)]


def test_what_a_robot_is_told_of_room_is_what_its_post_meets(monkeypatch):
    """Asked before each of 4000 posts of one observation - of three robots, in and out of order, sent again, left out,
    of every size - while their policies read some: it says room exactly where the post is taken. Asking changes
    nothing: each is posted to a store that was asked nothing too, and the two stay alike."""
    import copy
    import random

    rng = random.Random(7)
    limits = dict(max_frames=6, max_bytes=100, max_worker_bytes=180)
    asked, silent = StreamStore(**limits), StreamStore(**limits)
    said = {True: 0, False: 0}

    def alike():
        def of(store):
            return {e: (ep.through, dict(ep.frames), set(ep.skipped), ep.bytes, ep.unkept, ep.forwarded, ep.handed)
                    for e, ep in store._eps.items()}
        return of(asked) == of(silent) and asked.bytes == silent.bytes

    for _ in range(4000):
        episode, what = rng.choice(["a", "b", "c"]), rng.random()
        if what < 0.05:
            for store in (asked, silent):
                store.end(episode)
        elif what < 0.25:
            for store in (asked, silent):
                _observed(store, episode)
        else:
            through = asked._eps[episode].through if episode in asked else -1
            seq, size = max(0, through + rng.choice([-1, 0, 1, 1, 1, 2, 3, 7])), rng.choice([1, 10, 30, 60, 99, 100])
            skipped = [seq + 1] if rng.random() < 0.1 else []
            before = copy.deepcopy(set(asked._eps))
            room = asked.room(episode, seq, size)
            assert set(asked._eps) == before
            took = []
            for store in (asked, silent):
                try:
                    store.put(episode, _frames(seq), skipped, size)
                    took.append(True)
                except StreamError:
                    took.append(False)
            assert took == [room, room], (episode, seq, size)
            said[room] += 1
        assert alike()
    assert min(said.values()) > 300, said                            # it said each often


def test_an_episode_not_here_is_told_the_same_of_room_whoevers_it_is():
    """By the name alone: one that was never here, one that ended and one another robot's name is kept under."""
    store = StreamStore(max_bytes=100, max_worker_bytes=150)
    store.put("theirs", _frames(0, 1), [], 100)
    store.put("ended", _frames(0), [], 10)
    store.end("ended")
    for seq in (0, 5):
        for size in (1, 50, 60, 100, 101):
            assert len({store.room(name, seq, size) for name in ("never", "ended", "theirs.other")}) == 1
        # what it would begin with: let in, though the whole server has 50 left
        assert store.room("never", seq, 100) and not store.room("never", seq, 101)
    assert not store.room("theirs", 2, 1) and set(store._eps) == {"theirs"}


def test_a_robot_that_asks_for_room_keeps_its_episode_here():
    """It waits for its policy to read, posting nothing meanwhile: its episode does not expire for that."""
    now = [0.0]
    store = StreamStore(max_frames=2, ttl_s=10.0, clock=lambda: now[0])
    store.put("e1", _frames(0, 1), [], 2)
    for _ in range(5):
        now[0] += 8.0
        assert not store.room("e1", 2, 1)
    assert "e1" in store and _observed(store, "e1") == [(0, 0), (1, 1)]
    assert store.room("e1", 2, 1)
    now[0] += 11.0
    assert store.room("e2", 0, 1) and "e1" not in store


def test_a_post_that_brings_nothing_new_needs_no_room():
    """An observation sent again, and a number left out, are taken where what its policy waits for took more than the
    episode keeps."""
    store = StreamStore(max_frames=4, max_bytes=100)
    store.put("e1", _frames(0), [], 10)
    _observed(store, "e1")
    store.put("e1", _frames(2), [], 90)                              # it waits for 1
    store.put("e1", _frames(1), [], 90)                              # let in, past what it keeps
    assert store.bytes == 180 and not store.room("e1", 3, 1)
    with pytest.raises(StreamError):
        store.put("e1", _frames(3), [], 1)
    assert store.room("e1", 1, 90) and store.put("e1", _frames(1), [], 90) == 2
    assert store.put("e1", [], [3], 0) == 3
    assert _observed(store, "e1") == [(1, 1), (2, 2)]


def test_one_observation_more_than_a_server_keeps_ends_its_episodes_acts():
    """No wait makes room for it: refused as one that does not read is, with its size and what a server keeps."""
    store = StreamStore(max_bytes=250, wait_s=0.1)
    assert store.put("e1", _frames(0), [], 100) == 0
    with pytest.raises(StreamError):
        store.put("e1", _frames(1), [], 300)
    store.put("e1", [], [1], 0)
    store.put("e1", _frames(2), [], 100)
    with pytest.raises(EpisodeFailed) as refused:
        asyncio.run(store.before("e1", 3))
    assert (refused.value.kind, refused.value.reason) == ("inputs", "observation")
    assert str(refused.value) == "observation 1 was refused: 300 bytes each, more than the 250 a server keeps of an " \
                                 "episode's"


def test_an_ended_episode_goes_and_an_idle_one_expires():
    now = [0.0]
    store = StreamStore(ttl_s=10.0, clock=lambda: now[0])
    store.put("e1", _frames(0, 1), [], 200)
    store.put("e2", _frames(0), [], 100)
    store.end("e1")
    assert len(store) == 1 and store.bytes == 100
    now[0] = 11.0
    store.put("e3", _frames(0), [], 100)                         # any post expires the idle ones
    assert len(store) == 1 and store.bytes == 100


def test_a_policy_that_observes_is_sent_each_frame_in_order_and_its_act_waits_for_them_to_go():
    async def main():
        store = StreamStore(wait_s=1.0)
        seen = []

        async def observe(eid, seq, inputs):
            await asyncio.sleep(0.01)
            seen.append((eid, seq, inputs["frame"]))
            return {"ok": True}

        store.put("e1", _frames(0, 1), [], 200)
        first = asyncio.ensure_future(store.forward("e1", frames_through(observe)))
        store.put("e1", _frames(2), [], 100)
        second = asyncio.ensure_future(store.forward("e1", frames_through(observe)))     # taken up by the one running
        await store.before("e1", 3)                                      # once 0..2 went
        await asyncio.gather(first, second)
        assert seen == [("e1", 0, 0), ("e1", 1, 1), ("e1", 2, 2)] and store.bytes == 0

    asyncio.run(main())


async def _busy(store, n: int) -> StreamError:
    """What an act at `n` is told where every observation before it is here and its copy has not taken them all."""
    with pytest.raises(StreamError) as busy:
        await asyncio.wait_for(store.before("e1", n), timeout=2.0)
    assert busy.value.busy and not busy.value.missing and not busy.value.left_out
    return busy.value


@pytest.mark.parametrize("first, begun", [(0, None), (1, None), (57, None), (0, -1)],
                         ids=["new", "its first left out", "moved here part way", "moved here with none of it saved"])
def test_an_act_whose_episode_no_copy_has_yet_is_told_that_and_of_no_earlier_call(first, begun):
    """The server is still finding the episode a copy: its observe has neither returned nor raised, and none of the
    observations is in a copy's queue. No copy is in a call of it, and more GPUs would not make it sooner."""
    async def main():
        store, placed = StreamStore(wait_s=0.1), asyncio.Event()

        async def observe(eid, frames, handed):
            await placed.wait()
            return [{"ok": True} for _ in frames]

        n = first + 2
        if begun is not None:
            store.resume("e1", begun)
        if first == 1:
            store.put("e1", [], [0], 0)                          # its number alone in a post: nothing for a copy
            await store.forward("e1", observe)
        store.put("e1", _frames(first, first + 1), [], 200)
        going = asyncio.ensure_future(store.forward("e1", observe))
        told = await _busy(store, n)
        assert "observations before this act are here" in str(told)
        assert "this server is still starting episode e1 on a copy of the policy" in str(told)
        assert "earlier call" not in str(told) and "max_gpus" not in str(told)
        assert not told.no_place                                 # its robot waits for it here
        placed.set()
        await going
        assert await store.before("e1", n) == n

    asyncio.run(main())


@pytest.mark.parametrize("has", ["read its first", "its first queued", "its state read back", "nothing forwarded"])
def test_an_act_whose_copy_has_its_episode_is_told_of_the_earlier_call(has):
    """Its newest observation waits for a copy that has the episode: one that read what came before, has it in its
    queue, or was given the state the episode goes on from. So is one whose observations nothing is forwarding."""
    async def main():
        store, free = StreamStore(wait_s=0.1), asyncio.Event()

        async def observe(eid, frames, handed):
            if has == "its first queued":
                handed()
            if frames[-1][0] > 0 or has == "its first queued":
                await free.wait()                                # its copy in an earlier call
            return [{"ok": True} for _ in frames]

        going = []
        if has == "its state read back":
            store.resume("e1", 0)
        for seq in (0, 1):
            store.put("e1", _frames(seq), [], 100)
            if has != "nothing forwarded":
                going.append(asyncio.ensure_future(store.forward("e1", observe)))
                await asyncio.sleep(0.01)
        told = await _busy(store, 2)
        assert "still busy with an earlier call" in str(told) and not told.no_place
        free.set()
        await asyncio.gather(*going)

    asyncio.run(main())


@pytest.mark.parametrize("no_place", [True, False], ids=["full for it", "its copy starting"])
def test_an_act_whose_episode_no_copy_can_take_yet_is_told_why(no_place):
    async def main():
        store = StreamStore(wait_s=0.1)

        async def observe(eid, frames, handed):
            raise Deferred("a place frees when an episode ends", no_place=no_place)

        store.put("e1", _frames(0, 1), [], 200)
        going = asyncio.ensure_future(store.forward("e1", observe))
        told = await _busy(store, 2)
        assert str(told) == ("the observations before this act are here, but no copy of the policy here can take "
                             "episode e1 yet: a place frees when an episode ends")
        assert told.no_place is no_place
        store.end("e1")
        await going

    asyncio.run(main())


def test_posts_after_an_episode_s_first_come_in_any_order_and_its_replica_is_handed_each_frame_in_order():
    """Once an episode's first post is answered, a robot has several on their way at once (the robot's
    observe_stream.IN_FLIGHT): a later one that comes first is kept, its frames waiting for the
    ones before them, and the replica is handed every frame in order, each once. The first goes alone, for the episode
    is whole from the first frame the server is sent (the test above)."""
    async def main():
        store = StreamStore(wait_s=1.0)
        seen = []

        async def observe(eid, seq, inputs):
            seen.append(seq)
            return {"ok": True}

        assert store.put("e1", _frames(0), [], 100) == 0              # its first, alone: the episode begins at 0
        await store.forward("e1", frames_through(observe))
        assert store.put("e1", _frames(3, 4), [], 200) == 0           # a later post first: kept, whole through 0
        await store.forward("e1", frames_through(observe))
        assert seen == [0]                                            # nothing goes past the frames not here
        assert store.put("e1", _frames(1, 2), [], 200) == 4
        await store.forward("e1", frames_through(observe))
        assert seen == [0, 1, 2, 3, 4] and store.bytes == 0
        await store.before("e1", 5)

    asyncio.run(main())


@pytest.mark.parametrize("answer, kind, reason, said", [
    ({"ok": False, "error": "frame 1 was refused: no", "reason": "reserved_key"}, "inputs", "reserved_key",
     "frame 1 was refused: no"),
    ({"ok": False, "error": "observe raised at frame 1: no", "reason": None}, "policy", None,
     "observe raised at frame 1: no"),
    ({"ok": False, "error": "its replica died", "cause": "crashed"}, "lost", None,
     "an observation of episode e1 did not reach its policy (its replica died); start a new episode, with a new "
     "episode_id"),
    ("no answer at all", "lost", None, "an observation of episode e1 did not reach its policy (no answer at all); "
                                       "start a new episode, with a new episode_id"),
], ids=["its robot's", "its policy's", "never handed over", "not an answer"])
def test_the_frame_a_copy_does_not_take_ends_its_episodes_frames_and_each_of_its_acts_until_its_end(
        answer, kind, reason, said):
    async def main():
        now = [0.0]
        store = StreamStore(wait_s=5.0, ttl_s=10.0, clock=lambda: now[0])
        seen = []

        async def observe(eid, frames, handed=None):
            seen.extend(seq for seq, _ in frames)
            return [{"ok": True} if seq != 1 else answer for seq, _ in frames]

        store.put("e1", _frames(0), [], 100)
        await store.forward("e1", observe)
        await store.before("e1", 1)
        waiting = asyncio.ensure_future(store.before("e1", 4))   # an act that waits for its observations: refused too
        await asyncio.sleep(0)
        store.put("e1", _frames(1), [], 100)
        await store.forward("e1", observe)
        with pytest.raises(EpisodeFailed):
            await asyncio.wait_for(waiting, timeout=1.0)
        for at in (0.0, 11.0):                                   # past its TTL, its record gone: refused all the same
            now[0] = at
            store.put("other", _frames(0), [], 100)
            assert ("e1" in store) is (at == 0.0)
            store.put("e1", _frames(2), [], 100)
            await store.forward("e1", observe)
            assert seen == [0, 1] and not store.stalled("e1")    # nothing after it ever goes
            for check in (lambda: store.check("e1"), None):
                with pytest.raises(EpisodeFailed) as refused:
                    check() if check else await store.before("e1", 3)
                assert (refused.value.kind, refused.value.reason) == (kind, reason)
                assert (str(refused.value), refused.value.episode_id) == (said, "e1")
                assert refused.value.cause == ("crashed" if "cause" in answer else "observation_lost")
        await store.caught_up("e1")                              # a planner's read is of what its copy has
        store.end("e1")                                          # its robot's end alone
        store.put("e1", _frames(0), [], 100)
        await store.forward("e1", observe)
        await store.before("e1", 1)
        assert seen == [0, 1, 0]

    asyncio.run(main())


def test_frames_a_copy_raised_on_or_did_not_all_answer_for_end_their_episodes_acts():
    """Nothing says which of them it read."""
    async def main():
        store = StreamStore(wait_s=1.0)

        async def raises(eid, frames, handed=None):
            raise OSError("its pipe broke")

        async def one_answer(eid, frames, handed=None):
            return [{"ok": True}]

        store.put("e1", _frames(0, 1), [], 200)
        with pytest.raises(OSError):
            await store.forward("e1", raises)
        with pytest.raises(EpisodeFailed, match=r"did not reach its policy \(OSError: its pipe broke\)"):
            await store.before("e1", 2)
        store.put("e2", _frames(0, 1), [], 200)
        await store.forward("e2", one_answer)
        with pytest.raises(EpisodeFailed, match="its policy's copy did not say it read it"):
            await store.before("e2", 2)

    asyncio.run(main())


def test_a_failed_episode_is_refused_however_many_fail_after_it_and_on_the_server_it_goes_on_at():
    store, moved = StreamStore(), StreamStore()
    store._failed = FailedEpisodes(kept=2)
    store.fail("e1", {"error": "frame 1 was refused: no", "reason": "reserved_key"})
    store.fail("e1", "a later failure")
    assert store.failure("e1") == {"error": "frame 1 was refused: no", "reason": "reserved_key"}
    assert store.failure("other") is None and store.failure(None) is None
    store.check("other")
    store.check(None)
    moved.fail("e1", store.failure("e1"))                        # what is saved of it, read back there
    with pytest.raises(EpisodeFailed, match="^frame 1 was refused: no$") as refused:
        moved.check("e1")
    assert (refused.value.kind, refused.value.reason) == ("inputs", "reserved_key")
    store.fail("lost", "its replica died")
    assert store.failure("lost") == {"error": "its replica died"}
    moved.fail("lost", store.failure("lost"))
    with pytest.raises(EpisodeFailed) as lost:
        moved.check("lost")
    assert lost.value.kind == "lost" and str(lost.value).count("did not reach its policy (its replica died)") == 1
    for n in range(50):
        store.fail(f"newer-{n}", "why")
    with pytest.raises(EpisodeFailed) as let_go:
        store.check("e1")
    assert (str(let_go.value), let_go.value.kind, let_go.value.reason) == (SAID, "inputs", "observation")
    assert store.failure("e1") == {"error": SAID, "reason": "observation"}



def test_an_episode_read_back_on_this_copy_begins_after_what_its_state_holds():
    """An episode read back from its saved state on a copy it was not on (a switch to its
    standby): its observations up to `through` went to its policy on the copy it left, so here it begins at through + 1
    - its robot, sending again from its last answered act, has the frames at or before it answered and not kept, never
    observed twice, and an act waits on those after it alone."""
    async def main():
        store = StreamStore(wait_s=0.5)
        seen = []

        async def observe(eid, seq, inputs):
            seen.append(seq)
            return {"ok": True}

        store.resume("e1", 4)
        assert store.put("e1", _frames(3, 4, 5, 6, 7), [], 500) == 7          # 3 and 4 answered, not kept
        await store.forward("e1", frames_through(observe))
        assert seen == [5, 6, 7]
        await store.before("e1", 8)                                            # nothing before 5 waited for
        assert store.bytes == 0

    asyncio.run(main())


@pytest.mark.parametrize("sent, lost", [(range(93, 99), False), (range(96, 99), False), (range(97, 99), True),
                                        (range(100, 101), True)], ids=["from before", "from the next", "one short",
                                                                        "four short"])
@pytest.mark.parametrize("every", [True, False], ids=["reads each", "reads the newest"])
@pytest.mark.parametrize("act_first", [True, False])
def test_an_episode_that_goes_on_from_a_state_its_robot_kept_too_little_after_is_lost(sent, lost, every, act_first):
    """Its state is as it was after its observation 95: none may be missing between that and the first its robot sends
    again, whatever its policy reads of them."""
    store = StreamStore(every=lambda: every, wait_s=1.0)
    store.holds("e1", 95)

    async def go_on():
        async def observe(eid, seq, inputs):
            read.append(seq)
            return {"ok": True}

        read: list = []
        act = asyncio.ensure_future(store.before("e1", sent[-1] + 1)) if act_first else None
        await asyncio.sleep(0)
        store.put("e1", _frames(*sent), [], 10)
        await store.forward("e1", frames_through(observe))
        return read, await (act or store.before("e1", sent[-1] + 1))

    if lost:
        with pytest.raises(EpisodeFailed) as told:
            asyncio.run(go_on())
        assert (told.value.kind, told.value.cause) == ("lost", "observation_lost")
        assert f"observations 96 to {sent[0] - 1} came after what its state holds" in str(told.value)
    else:
        assert asyncio.run(go_on()) == (list(sent), sent[-1] + 1)


@pytest.mark.parametrize("first, skipped, lost", [(0, [], False), (100, [], True), (None, [0, 1], False),
                                                  (None, [3], True)],
                         ids=["its first", "from 100", "its first left out", "past its first, left out"])
def test_an_episode_whose_state_holds_nothing_is_lost_from_past_its_first_whatever_it_says_and_whenever(
        first, skipped, lost):
    """A server whose policy holds a state of each episode, which never had this one: from 0 it goes on - its first left
    out too - and past it what its acts are told is said."""
    for told_after in (False, True):
        store = StreamStore(every=lambda: False, wait_s=0.2)
        if not told_after:
            store.holds("e1", -1, said="it began on another server", cause="not_saved")
        store.put("e1", _frames(first) if first is not None else [], skipped, 10)
        if told_after:
            store.holds("e1", -1, said="it began on another server", cause="not_saved")
        n = (first if first is not None else max(skipped)) + 1
        if lost:
            with pytest.raises(EpisodeFailed) as told:
                asyncio.run(store.before("e1", n))
            assert told.value.cause == "not_saved" and "it began on another server" in str(told.value)
        else:
            assert store.failure("e1") is None


def test_red_an_episode_that_failed_keeps_nothing_and_takes_all_its_robot_goes_on_sending():
    """Ten times what a server keeps of an episode: none of it is refused for want of room - its robot, told that, would
    hold back the act that says the episode failed - and none is kept, as no copy reads it."""
    store = StreamStore(every=lambda: True, max_frames=8, max_bytes=1000)
    store.put("e1", _frames(0, 1), [], 200)
    assert _observed(store, "e1") == [(0, 0), (1, 1)]
    store.put("e1", _frames(3, 4), [2], 200)
    assert _observed(store, "e1") == [] and store.bytes == 0             # 2 was left out: it failed
    for n in range(5, 85):
        store.put("e1", _frames(n), [], 100)
        assert store.bytes == 0
    with pytest.raises(EpisodeFailed) as told:
        asyncio.run(store.before("e1", 85))
    assert "observation 2 was left out" in str(told.value)


def test_an_episode_refused_at_its_first_and_sent_again_is_whole_from_it():
    """No room for its first as it came: what it holds of it is nothing, and it begins there all the same."""
    store = StreamStore(every=lambda: True, max_frames=1, wait_s=0.2)
    store.put("e0", _frames(0), [], 10)
    store.holds("e1", -1)
    with pytest.raises(StreamError):
        store.put("e1", _frames(0, 1), [], 20)
    store.end("e0")
    store.put("e1", _frames(0), [], 10)
    assert store.failure("e1") is None


def test_an_episode_whose_observations_were_read_back_with_its_state_waits_for_the_next():
    """resume, not holds: it begins past them, so one missing after them is waited for and named."""
    store = StreamStore(every=lambda: True, wait_s=0.05)
    store.resume("e1", 95)
    store.put("e1", _frames(100), [], 1)
    with pytest.raises(StreamError) as missing:
        asyncio.run(store.before("e1", 101))
    assert missing.value.first == 96


def test_a_post_that_may_shed_lets_the_oldest_unread_go_never_itself_and_no_act_waits_for_them():
    """A robot a person drives: its policy reads none of its observations, and past what a server keeps a post is not
    refused - the episode's oldest unread let go (counted, its bytes given back) - so its console's picture goes on; an
    act after them waits for none of those let go, and what comes after still goes to its replica in order. A post that
    may not shed is refused as ever."""
    store = StreamStore(max_frames=4, max_bytes=1000)
    for n in range(4):
        assert store.put("e1", _frames(n), [], 100, shed=True) == n
    assert store.put("e1", _frames(4), [], 100, shed=True) == 4       # past the limit: the oldest let go
    assert store.put("e1", _frames(5, 6), [], 200, shed=True) == 6
    assert store.shed("e1") == 3 and store.bytes == 400               # 3, 4, 5 and 6 kept
    with pytest.raises(StreamError, match="more than the 4"):
        store.put("e1", _frames(7), [], 100)                          # a post that may not shed: refused as ever
    assert _observed(store, "e1") == [(3, 3), (4, 4), (5, 5), (6, 6)]  # the kept ones go on, in order
    asyncio.run(asyncio.wait_for(store.before("e1", 7), 1.0))          # an act after them waits for none let go
    assert store.bytes == 0


def test_a_post_that_may_shed_makes_room_by_bytes_and_in_the_whole_worker_too():
    """By an episode's bytes and by the server's: the same - the post's own observations kept, its episode's oldest
    let go."""
    store = StreamStore(max_frames=100, max_bytes=300)
    store.put("e1", _frames(0, 1, 2), [], 300, shed=True)
    assert store.put("e1", _frames(3), [], 100, shed=True) == 3
    assert store.bytes == 300 and store.shed("e1") == 1
    whole = StreamStore(max_frames=100, max_bytes=10_000, max_worker_bytes=300)
    whole.put("e1", _frames(0, 1, 2), [], 300, shed=True)
    assert whole.put("e1", _frames(3), [], 100, shed=True) == 3
    assert whole.bytes == 300 and whole.shed("e1") == 1


# ── one its robot lost ───────────────────────────────────────────────────────────────────────────────────────────────
_LOOP = asyncio.new_event_loop()                     # one for the acts of a test: a store's are all on its server's


def _told(store, n, episode="e1"):
    """The number an act after `n` observations is told did not come - None where it is answered."""
    try:
        _LOOP.run_until_complete(store.before(episode, n))
    except StreamError as exc:
        assert exc.missing and not exc.busy and not exc.left_out, exc
        return exc.first
    return None


def _lost(**more):
    """A store whose episode has 0, 2, 3 and 4: its robot gave 1 a number and never sent it - sequence-ai to 0.78.0 lost
    one handed over as an act of another thread's connected again."""
    store = StreamStore(wait_s=0.02, **more)
    store.put("e1", _frames(0), [], 100)
    _observed(store, "e1")
    for s in (2, 3, 4):
        assert store.put("e1", _frames(s), [], 100) == 0
    return store


@pytest.mark.parametrize("again", [([2], []), ([2, 3, 4], []), ([4], [2, 3])], ids=["alone", "all", "left out since"])
def test_a_robot_that_sends_again_from_past_what_did_not_come_has_it_no_more(again):
    """Told that 1 did not come, it sends all it keeps from there on, in order - and begins at 2, which was here: an act
    goes on from its newest, 1 as one left out."""
    store = _lost()
    assert _told(store, 5) == 1
    frames, skipped = again
    assert store.put("e1", _frames(*frames), skipped, 100) == 4
    assert _observed(store, "e1") == [(2, 2), (3, 3), (4, 4)] and _told(store, 5) is None
    assert store.put("e1", _frames(1), [], 100) == 4 and _observed(store, "e1") == []       # come after all: not kept


def test_what_is_sent_again_from_past_it_is_handed_on_whole_with_its_blocks():
    """Each names blocks that came the first time: turned back as 1 is gone past, and left so as it is sent again."""
    store = StreamStore(wait_s=0.02)
    robot = _Cuts(store)
    values = [{"a_user": robot.array(20)} for _ in range(4)]
    robot.post(0, values[0])
    assert len(_LOOP.run_until_complete(_handed_whole(store))) == 1
    assert [robot.post(s, values[s]) for s in (2, 3)] == [0, 0] and _told(store, 4) == 1
    assert robot.post(2, values[2], again=True) == 3
    seen = _LOOP.run_until_complete(_handed_whole(store))
    assert [s for s, _ in seen] == [2, 3] and all((got["a_user"] == values[s]["a_user"]).all() for s, got in seen)


@pytest.mark.parametrize("every", [False, True], ids=["reads the newest", "reads each"])
def test_what_did_not_come_is_waited_for_until_its_robot_shows_that_it_has_it_no_more(every):
    """Neither one sent again before the robot was told, nor new ones, nor act after act - its network may hold what it
    sends, or what it is told - nor that it waits for room for 1 itself: sent again at last, 1 is read."""
    store = _lost(every=lambda: every)
    assert store.put("e1", _frames(2), [], 100) == 0                # twice before any act: a robot that connected again
    assert [_acts(store, 5).first for _ in range(4)] == [1, 1, 1, 1]
    assert store.put("e1", _frames(5), [], 100) == 0
    assert store.room("e1", 1, 100) and _acts(store, 6).first == 1
    assert store.put("e1", _frames(1), [], 100) == 5
    assert store.put("e1", _frames(2, 3, 4, 5), [], 400) == 5 and _acts(store, 6) == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("every", [False, True], ids=["reads the newest", "reads each"])
def test_one_there_was_no_room_for_as_it_was_sent_again_is_waited_for(every):
    """Told of 1, its robot sends it again and the rest right behind it, unheard: there is no room as 1 comes, and there
    is as 2 does. It has 1 still, and sends it once more."""
    store = _lost(every=lambda: every)
    assert _acts(store, 5).first == 1
    store._max_frames = 0
    with pytest.raises(StreamError):
        store.put("e1", _frames(1), [], 100)
    store._max_frames = 100
    assert store.put("e1", _frames(2, 3, 4), [], 300) == 0 and _acts(store, 5).first == 1
    assert store.put("e1", _frames(1), [], 100) == 4 and _acts(store, 5) == [1, 2, 3, 4]


def _acts(store, n, episode="e1"):
    """An act after `n` observations, what waits for it handed on meanwhile: the numbers its copy was handed, once it is
    answered - or, refused, the error."""
    seen = []

    async def observe(eid, frames, handed=None):
        seen.extend(s for s, _ in frames)
        return [{"ok": True} for _ in frames]

    async def act():
        await store.forward(episode, observe)
        try:
            await store.before(episode, n)
        except (StreamError, EpisodeFailed) as exc:
            return exc
        return seen
    return _LOOP.run_until_complete(act())


def _full(**more):
    """That store with room for no more: its robot asks for room for 5, the first it has to send."""
    store = _lost(max_bytes=300, **more)
    with pytest.raises(StreamError):
        store.put("e1", _frames(5), [], 100)
    assert not store.room("e1", 5, 100)
    return store


def test_a_robot_that_waits_for_room_for_one_past_it_has_it_no_more():
    """It sends nothing again whatever it is told, so it is not told: at the end of its act's wait that goes on from the
    newest here, and there is room. One that does not come later is waited for as any."""
    store = _full()
    assert _acts(store, 5) == [2, 3, 4] and store.put("e1", _frames(5), [], 100) == 5
    assert store.put("e1", _frames(7), [], 100) == 5 and _acts(store, 8).first == 6
    assert store.put("e1", _frames(6), [], 100) == 7 and _acts(store, 8) == [6, 7]


@pytest.mark.parametrize("every", [False, True], ids=["reads the newest", "reads each"])
@pytest.mark.parametrize("heard", [False, True], ids=["not heard yet", "asks for it again"])
def test_one_there_was_no_room_for_is_waited_for_though_its_robot_asked_for_one_past_it(every, heard):
    """1 and 2 go up together, and 3 is asked of behind them: there is no room as 1 comes, and there is as 2 does. Its
    robot has 1 still, and sends it again once it hears - on a slow line that takes longer than an act waits."""
    store = StreamStore(wait_s=0.02, max_bytes=100, every=lambda: every)
    store.put("e1", _frames(0), [], 100)
    with pytest.raises(StreamError):
        store.put("e1", _frames(1), [], 50)
    assert _observed(store, "e1") == [(0, 0)]
    assert store.put("e1", _frames(2), [], 50) == 0 and store.room("e1", 3, 50)
    if heard:
        store.room("e1", 1, 50)
    assert _acts(store, 3).first == 1
    assert store.put("e1", _frames(1), [], 50) == 2 and _acts(store, 3) == [1, 2]


def test_an_act_whose_newest_was_left_out_for_want_of_room_goes_on_too():
    """... and the newest before it left out, as its robot had newer ones waiting for room: it is answered from the one
    that comes once there is."""
    store = _full()
    store.put("e1", [], [5, 6], 0)

    async def main():
        acting = asyncio.ensure_future(store.before("e1", 7))
        while not store.room("e1", 7, 100):                          # what it asks every quarter of a second
            await asyncio.sleep(0.001)
        store.put("e1", _frames(7), [], 100)
        await store.forward("e1", store._eps["e1"].observe)
        return await acting
    assert _LOOP.run_until_complete(asyncio.wait_for(main(), 5)) == 8


def test_the_newest_lost_leaves_nothing_to_answer_from_until_a_newer_one_comes():
    store = StreamStore(wait_s=0.02)
    store.put("e1", _frames(0), [], 100)
    _observed(store, "e1")
    assert [_told(store, 2) for _ in range(3)] == [1, 1, 1]          # 1 lost, and none after it: never answered from 0
    assert store.room("e1", 2, 100) and _told(store, 2) == 1
    assert store.put("e1", _frames(2), [], 100) == 0 and _acts(store, 3) == [2]


@pytest.mark.parametrize("shown", ["sent again from past it twice", "waits for room for one past it"])
def test_a_policy_that_reads_each_is_told_which_was_lost_and_its_robot_begins_anew(shown):
    store = (_lost if shown.startswith("sent") else _full)(every=lambda: True)
    for _ in range(2 if shown.startswith("sent") else 0):
        assert _acts(store, 5).first == 1
        store.put("e1", _frames(2), [], 100)
        store.put("e1", _frames(3, 4), [], 200)
    failed = _acts(store, 5)
    assert isinstance(failed, EpisodeFailed) and "observation 1 never came, and its robot has it no more" in str(failed)
    assert failed.kind == "lost" and failed.cause == stream_mod.OBSERVATION_LOST


def test_one_lost_on_this_side_as_it_was_sent_again_ends_no_episode_of_a_policy_that_reads_each():
    """Told of 1, its robot sends all from 1 on again, and 1 is lost here: the rest looks as if it had none."""
    store = _lost(every=lambda: True)
    assert _acts(store, 5).first == 1
    assert store.put("e1", _frames(2), [], 100) == store.put("e1", _frames(3, 4), [], 200) == 0
    assert _acts(store, 5).first == 1
    assert store.put("e1", _frames(1), [], 100) == 4 and _acts(store, 5) == [1, 2, 3, 4]


def test_several_lost_one_after_another_and_apart():
    """1, 2 and 5 of 7: each stretch is told of, and gone past."""
    store = StreamStore(wait_s=0.02)
    store.put("e1", _frames(0), [], 100)
    _observed(store, "e1")
    for s in (3, 4, 6, 7):
        store.put("e1", _frames(s), [], 100)
    assert _told(store, 8) == 1
    assert store.put("e1", _frames(3), [], 100) == 4 and _observed(store, "e1") == [(3, 3), (4, 4)]
    assert _told(store, 8) == 5
    assert store.put("e1", _frames(6), [], 100) == 7 and _observed(store, "e1") == [(6, 6), (7, 7)]
    assert _told(store, 8) is None
