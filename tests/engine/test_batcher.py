# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The calls waiting for a model batched into one call to it (sequence_ai/engine/batcher.py): a full batch is dispatched at
once and a short one after its wait; the waiting calls are dispatched in the largest listed size they fill, and the
remainder as the next batch; while the model is busy they accumulate and are dispatched together as soon as it is
free; each call gets its own element back; a batch in which the model raised is re-run call by call, so only the call
that fails by itself fails; a call the model fails alone (Failed) fails alone, the rest keeping their outputs, and those
it failed together are the ones re-run; a plain function runs off the event loop; and, given `hold` and `first`, a batch
waits as long as hold says for its calls' keys, asked again as each call arrives and as the model frees, and the calls
first names go apart; and a round's calls (an eval's, X-Seq-Round) go as one batch the moment the round is in, its
missing call waited for at most settle_ms, two rounds arriving together once both are whole, a call naming none beside
them waiting no longer than alone.

    python -m pytest -q tests/engine/test_batcher.py
"""
from __future__ import annotations

import asyncio
import threading
import time

import pytest

from sequence_ai.engine.batcher import Batcher, Failed, output_of


def _model(seen: list, *, gate: asyncio.Event | None = None, bad=()):
    async def run(items: list) -> list:
        seen.append(list(items))
        if gate is not None:
            await gate.wait()
        if any(item in bad for item in items):
            raise RuntimeError(f"cannot do {sorted(set(items) & set(bad))}")
        return [item * 10 for item in items]
    return run


def test_a_full_batch_is_dispatched_at_once_and_each_call_gets_its_own_output():
    async def go():
        seen: list = []
        batcher = Batcher(_model(seen), sizes=[1, 2, 4], wait_ms=10_000)       # a wait no test would sit through
        got = await asyncio.wait_for(asyncio.gather(*(batcher(i) for i in range(4))), 2.0)
        return seen, got, dict(batcher.sent)

    assert asyncio.run(go()) == ([[0, 1, 2, 3]], [0, 10, 20, 30], {4: 1})


def test_a_short_batch_is_dispatched_after_its_wait_in_the_largest_listed_size_it_fills_then_the_rest():
    async def go():
        seen: list = []
        batcher = Batcher(_model(seen), sizes=[1, 2, 4], wait_ms=20)
        started = time.perf_counter()
        got = await asyncio.gather(*(batcher(i) for i in range(3)))
        return seen, got, time.perf_counter() - started

    seen, got, took = asyncio.run(go())
    assert seen == [[0, 1], [2]] and got == [0, 10, 20]                # 3 calls of sizes [1, 2, 4]: 2, then 1
    assert took >= 0.02                                                 # it waited for more first


def test_while_the_model_is_busy_calls_accumulate_and_are_dispatched_together_once_it_is_free():
    async def go():
        seen: list = []
        gate = asyncio.Event()
        batcher = Batcher(_model(seen, gate=gate), sizes=[1, 2, 4, 8], wait_ms=1)
        first = asyncio.ensure_future(batcher(0))
        await asyncio.sleep(0.02)                                       # the first is in the model, alone
        rest = [asyncio.ensure_future(batcher(i)) for i in (1, 2, 3)]
        await asyncio.sleep(0.05)                                       # long past wait_ms: the model is still busy
        gathered = [list(batch) for batch in seen]
        gate.set()
        return gathered, seen, await asyncio.gather(first, *rest)

    gathered, seen, got = asyncio.run(go())
    assert gathered == [[0]]                                            # nothing was cut off behind the busy model
    assert seen == [[0], [1, 2], [3]] and got == [0, 10, 20, 30]


def test_two_runners_take_two_batches_at_once():
    async def go():
        seen: list = []
        gate = asyncio.Event()
        batcher = Batcher(_model(seen, gate=gate), sizes=[1, 2], wait_ms=1, runners=2)
        calls = [asyncio.ensure_future(batcher(i)) for i in range(4)]
        await asyncio.sleep(0.05)
        at_once = len(seen)
        gate.set()
        return at_once, await asyncio.gather(*calls)

    assert asyncio.run(go()) == (2, [0, 10, 20, 30])


def test_a_batch_the_model_raised_in_is_run_again_call_by_call_so_only_its_own_call_fails():
    async def go():
        seen: list = []
        batcher = Batcher(_model(seen, bad={2}), sizes=[1, 2, 4], wait_ms=10_000)
        got = await asyncio.gather(*(batcher(i) for i in range(4)), return_exceptions=True)
        return seen, got, batcher.reruns

    seen, got, reruns = asyncio.run(go())
    assert seen == [[0, 1, 2, 3], [0], [1], [2], [3]] and reruns == 1
    assert got[:2] == [0, 10] and got[3] == 30
    assert isinstance(got[2], RuntimeError) and "cannot do [2]" in str(got[2])


def test_a_call_the_model_fails_alone_raises_its_own_error_and_the_rest_keep_their_outputs():
    """The model says which call it could not take (Failed): that caller gets its very error, the others their outputs
    from the one call - nothing is re-run, so a model that keeps state steps once."""
    refused = ValueError("call 2 was refused")

    async def go():
        seen: list = []

        def run(items: list) -> list:
            seen.append(list(items))
            return [Failed(refused) if item == 2 else item * 10 for item in items]

        batcher = Batcher(run, sizes=[1, 2, 4], wait_ms=10_000)
        got = await asyncio.gather(*(batcher(i) for i in range(4)), return_exceptions=True)
        return seen, got, batcher.reruns

    seen, got, reruns = asyncio.run(go())
    assert seen == [[0, 1, 2, 3]] and reruns == 0
    assert got == [0, 10, refused, 30] and got[2] is refused


def test_only_the_calls_the_model_failed_together_are_run_again_each_by_itself():
    """A model that took its batch as several calls of its own failed one of them: the calls in that one are re-run
    each by itself - whose error it was is not known - and the rest keep their outputs."""
    async def go():
        seen: list = []

        def run(items: list) -> list:
            seen.append(list(items))
            if len(items) == 4:
                both = Failed(RuntimeError("the second half does not run"), together=True)
                return [items[0] * 10, items[1] * 10, both, both]
            return [Failed(ValueError("cannot do 3")) if item == 3 else item * 10 for item in items]

        batcher = Batcher(run, sizes=[1, 2, 4], wait_ms=10_000)
        got = await asyncio.gather(*(batcher(i) for i in range(4)), return_exceptions=True)
        return seen, got, batcher.reruns

    seen, got, reruns = asyncio.run(go())
    assert seen == [[0, 1, 2, 3], [2], [3]] and reruns == 1
    assert got[:3] == [0, 10, 20] and isinstance(got[3], ValueError) and str(got[3]) == "cannot do 3"


def test_output_of_hands_an_output_on_and_raises_what_a_failed_call_failed_with():
    refused = ValueError("refused")
    assert output_of({"actions": [1]}) == {"actions": [1]} and output_of(None) is None
    with pytest.raises(ValueError) as raised:
        output_of(Failed(refused))
    assert raised.value is refused


def test_a_call_that_fails_alone_raises_what_the_model_raised_and_a_wrong_count_is_an_error():
    async def go():
        alone = Batcher(_model([], bad={7}), wait_ms=0)
        with pytest.raises(RuntimeError, match="cannot do"):
            await alone(7)

        async def short(items):
            return items[:-1]

        with pytest.raises(ValueError, match="returned 0 outputs for a batch of 1"):
            await Batcher(short, wait_ms=0)(1)

    asyncio.run(go())


def test_sizes_always_list_one():
    with pytest.raises(ValueError, match="must include 1"):
        Batcher(lambda items: items, sizes=[2, 4])


def test_a_plain_function_runs_on_a_thread_so_the_event_loop_keeps_running():
    def slow(items: list) -> list:
        time.sleep(0.2)                                                 # a forward pass
        return [threading.current_thread() is threading.main_thread() for _ in items]

    async def go():
        batcher = Batcher(slow, wait_ms=0)
        call = asyncio.ensure_future(batcher(1))
        turns = 0
        while not call.done():
            await asyncio.sleep(0.01)
            turns += 1
        return await call, turns

    on_main_thread, turns = asyncio.run(go())
    assert on_main_thread is False and turns >= 5                       # the loop turned while the model ran


def test_a_caller_that_left_does_not_break_its_batch():
    async def go():
        seen: list = []
        gate = asyncio.Event()
        batcher = Batcher(_model(seen, gate=gate), sizes=[1, 2], wait_ms=10_000)
        stays, leaves = asyncio.ensure_future(batcher(1)), asyncio.ensure_future(batcher(2))
        await asyncio.sleep(0.02)
        leaves.cancel()                                                 # its request was cancelled while the batch ran
        gate.set()
        return await stays, seen

    assert asyncio.run(go()) == (10, [[1, 2]])


def test_a_caller_cancelled_while_queued_is_skipped_when_the_model_frees():
    async def go():
        seen: list = []
        started = asyncio.Event()
        release = asyncio.Event()

        async def run(items):
            seen.append(items)
            if items == [0]:
                started.set()
                await release.wait()
            return [item * 10 for item in items]

        batcher = Batcher(run, sizes=[1, 2], wait_ms=0)
        active = asyncio.create_task(batcher(0))
        await started.wait()
        cancelled = asyncio.create_task(batcher(1))
        live = asyncio.create_task(batcher(2))
        await asyncio.sleep(0)
        cancelled.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert await asyncio.gather(active, live) == [0, 20]
        assert seen == [[0], [2]]
        assert dict(batcher.sent) == {1: 2}

    asyncio.run(go())


def test_cancelling_an_incomplete_round_releases_the_complete_round(monkeypatch):
    async def go():
        seen: list = []
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "time", lambda: 100.0)
        batcher = Batcher(_model(seen), sizes=[1, 2, 4], settle_ms=250)
        cancelled = asyncio.create_task(batcher(1, round=("incomplete", 2)))
        live = asyncio.create_task(batcher(2, round=("complete", 1)))
        await asyncio.sleep(0)
        assert seen == []
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        await asyncio.sleep(0)
        assert seen == [[2]]
        assert await live == 20

    asyncio.run(go())


# ── how long a batch waits and which calls go first, decided for each call (hold, first) ─────────────────────────────
def test_with_hold_a_batch_waits_as_long_as_hold_says_and_goes_as_soon_as_it_says_zero():
    async def go():
        seen: list = []
        asked: list = []

        def hold(keys: list) -> float:
            asked.append(list(keys))
            return 0.0 if keys == ["a", "b"] else 0.05             # wait for b, never longer than 50 ms

        batcher = Batcher(_model(seen), sizes=[1, 2, 4], wait_ms=10_000, hold=hold)
        started = time.perf_counter()
        a = asyncio.ensure_future(batcher(1, key="a"))
        await asyncio.sleep(0.01)
        both = await asyncio.gather(a, batcher(2, key="b"))
        joined = time.perf_counter() - started
        alone = time.perf_counter()
        one = await batcher(3, key="c")                            # nobody comes: it goes when its wait is over
        return seen, both, joined, one, time.perf_counter() - alone, asked

    seen, both, joined, one, alone_took, asked = asyncio.run(go())
    assert seen == [[1, 2], [3]] and both == [10, 20] and one == 30
    assert joined < 0.5                                             # b's arrival ended a's wait, not wait_ms (10 s)
    assert 0.04 <= alone_took < 0.5                                 # c waited what hold said, then went alone
    assert asked[:2] == [["a"], ["a", "b"]]                         # asked again as each call arrived


def test_with_hold_calls_that_arrive_while_the_model_is_busy_are_held_again_once_it_is_free():
    async def go():
        seen: list = []
        gate = asyncio.Event()
        asked: list = []

        def hold(keys: list) -> float:
            asked.append(list(keys))
            return 0.0 if len(keys) >= 2 else 10.0

        batcher = Batcher(_model(seen, gate=gate), sizes=[1, 2], wait_ms=0, hold=hold)
        first = asyncio.ensure_future(batcher(1, key="a"))         # held 10 s for another: none comes
        await asyncio.sleep(0.01)
        second = asyncio.ensure_future(batcher(2, key="b"))        # its arrival ends the wait: [1, 2] goes
        await asyncio.sleep(0.01)
        third = asyncio.ensure_future(batcher(3, key="c"))         # arrives while the model is busy: not asked yet
        await asyncio.sleep(0.01)
        busy_asks = len(asked)
        gate.set()
        await asyncio.gather(first, second)
        await asyncio.sleep(0.01)
        return seen, busy_asks, asked, third

    seen, busy_asks, asked, third = asyncio.run(go())
    assert seen == [[1, 2]] and busy_asks == 1                      # a full batch goes unasked; c, while it ran, too
    assert asked[-1] == ["c"]                                       # ... and was once it was free: held on


def test_first_names_the_calls_that_go_apart_and_the_rest_wait_on_as_hold_says():
    async def go():
        seen: list = []
        gate = asyncio.Event()

        def first(keys: list, free: bool):
            return [keys.index("far")] if "far" in keys else None  # the far robot's call goes first, alone

        batcher = Batcher(_model(seen, gate=gate), sizes=[1, 2, 4], wait_ms=0,
                          hold=lambda keys: 0.0 if "near-b" in keys else 10.0, first=first)
        calls = [asyncio.ensure_future(batcher(n, key=k)) for n, k in ((1, "near-a"), (2, "far"), (3, "near-b"))]
        await asyncio.sleep(0.02)
        gate.set()
        return await asyncio.gather(*calls), seen

    got, seen = asyncio.run(go())
    assert seen == [[2], [1, 3]] and got == [10, 20, 30]           # far apart, then the near ones as one batch


def test_first_naming_a_number_of_calls_that_is_not_a_listed_size_is_not_followed():
    async def go():
        seen: list = []
        batcher = Batcher(_model(seen), sizes=[1, 4], wait_ms=0, first=lambda keys, free: [0, 1])
        return await asyncio.gather(*(batcher(n, key=n) for n in range(4))), seen

    got, seen = asyncio.run(go())
    assert seen == [[0, 1, 2, 3]] and got == [0, 10, 20, 30]       # 2 is not a listed size: the four went as one


def _arrive(batcher, calls) -> list:
    """Each (item, round, seconds after the last) called in turn: their outputs, and when the last of them came."""
    async def one(item, round, after):
        await asyncio.sleep(after)
        return await batcher(item, round=round)

    async def go():
        total, tasks = 0.0, []
        for item, round, gap in calls:
            total += gap
            tasks.append(asyncio.ensure_future(one(item, round, total)))
        return await asyncio.wait_for(asyncio.gather(*tasks), 5.0)
    return go


def test_a_rounds_calls_go_as_one_batch_the_moment_its_last_arrives():
    seen: list = []
    batcher = Batcher(_model(seen), sizes=[1, 2, 4, 8], wait_ms=10_000)     # alone, a call would wait 10 s
    started = time.perf_counter()
    got = asyncio.run(_arrive(batcher, [(i, ("r1", 4), 0.005) for i in range(4)])())
    assert seen == [[0, 1, 2, 3]] and got == [0, 10, 20, 30] and time.perf_counter() - started < 1.0


def test_a_round_whose_call_never_comes_waits_for_it_at_most_settle_ms_then_goes():
    seen: list = []
    batcher = Batcher(_model(seen), sizes=[1, 2, 4], wait_ms=10_000, settle_ms=60)
    started = time.perf_counter()
    got = asyncio.run(_arrive(batcher, [(0, ("r2", 3), 0.0), (1, ("r2", 3), 0.0)])())
    took = time.perf_counter() - started
    assert seen == [[0, 1]] and got == [0, 10] and 0.05 <= took < 1.0


def test_two_rounds_arriving_together_go_once_both_are_whole():
    seen: list = []
    batcher = Batcher(_model(seen), sizes=[1, 2, 4], wait_ms=10_000)
    got = asyncio.run(_arrive(batcher, [(0, ("a", 2), 0.0), (1, ("b", 2), 0.005), (2, ("a", 2), 0.005),
                                        (3, ("b", 2), 0.03)])())
    assert seen == [[0, 1, 2, 3]] and got == [0, 10, 20, 30]


def test_a_call_naming_no_round_waits_no_longer_beside_a_round_than_alone():
    seen: list = []
    batcher = Batcher(_model(seen), sizes=[1, 2, 4], wait_ms=20, settle_ms=10_000)
    started = time.perf_counter()
    got = asyncio.run(_arrive(batcher, [(0, ("r3", 3), 0.0), (1, None, 0.0)])())
    assert seen == [[0, 1]] and got == [0, 10] and time.perf_counter() - started < 1.0


def test_a_late_round_keeps_an_ordinary_calls_dispatch_deadline(monkeypatch):
    async def go():
        seen: list = []
        loop = asyncio.get_running_loop()
        now = 100.0
        monkeypatch.setattr(loop, "time", lambda: now)
        batcher = Batcher(_model(seen), sizes=[1, 2, 4], wait_ms=100, settle_ms=250)
        ordinary = asyncio.create_task(batcher(1))
        await asyncio.sleep(0)
        now += 0.075
        evaluation = asyncio.create_task(batcher(2, round=("round", 2)))
        await asyncio.sleep(0)
        now = 100.101
        for _ in range(3):
            await asyncio.sleep(0)
        assert seen == [[1, 2]]
        assert await asyncio.gather(ordinary, evaluation) == [10, 20]

    asyncio.run(go())


def test_an_ordinary_call_queued_behind_a_busy_model_dispatches_when_it_frees(monkeypatch):
    async def go():
        seen: list = []
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "time", lambda: 100.0)
        started, release = asyncio.Event(), asyncio.Event()

        async def run(items):
            seen.append(items)
            if items == [0]:
                started.set()
                await release.wait()
            return items

        batcher = Batcher(run, sizes=[1, 2, 4], wait_ms=100, settle_ms=250)
        active = asyncio.create_task(batcher(0, round=("complete", 1)))
        await started.wait()
        evaluation = asyncio.create_task(batcher(1, round=("incomplete", 2)))
        ordinary = asyncio.create_task(batcher(2))
        await asyncio.sleep(0)
        release.set()
        for _ in range(3):
            await asyncio.sleep(0)
        assert seen == [[0], [1, 2]]
        assert await asyncio.gather(active, evaluation, ordinary) == [0, 1, 2]

    asyncio.run(go())
