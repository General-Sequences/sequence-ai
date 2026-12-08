"""
Contract 1 — `SeqFlags`: the lifecycle bitmask the SDK's `@seq.*` decorators write and the harness loader
reads back. One IntFlag, so a registration can carry several lifecycle entrypoints in one integer and
the harness recovers each by testing a bit.

One bit per lifecycle hook: load, infer, an episode boundary and shutdown for a policy; a warm-up hook and a
plan step; and the bits a benchmark's hooks had (SETUP, SCORE, RESET, CHECK, STEP), which nothing binds since
benchmarks went: each keeps its value, as bit 8192 - the older single-hook ROLLOUT - stays unused, so nothing serialized
before reads as a hook it never was.

The exact bit values are the contract: a registration serialized by one version must decode the same in
another. A member taking the wrong value, WARMUP collapsing back into LOAD, RESET/CHECK overlapping an
existing bit, or bit 8192 being given out again is caught bit-by-bit (see tests), not waved away with "an IntFlag
is naturally bit-composable".
"""
from __future__ import annotations

from enum import IntFlag


class SeqFlags(IntFlag):

    LOAD = 2
    SHUTDOWN = 8
    INFER = 16
    ON_EPISODE = 1024





    WARMUP = 1
    PLAN = 4

    SETUP = 4096
    SCORE = 16384
    RESET = 32768
    CHECK = 65536
    OBSERVE = 131072
    STEP = 262144





    SAMPLE = 524288







def seqflags_json_schema(contract_version: str) -> dict:
    """`SeqFlags` is an IntFlag, so `model_json_schema()` does not apply. Export it as an integer whose
    named members are enumerated, with `x-flag-names` giving name→value for every member. Every member is its own bit, so each is emitted once under its own name."""

    canonical = {m.value: m.name for m in SeqFlags}
    names = {name: value for value, name in sorted(canonical.items())}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "SeqFlags",
        "description": "Lifecycle bitmask (IntFlag). One bit per lifecycle entrypoint.",
        "type": "integer",
        "enum": sorted(canonical),
        "x-flag-names": names,
        "x-contract-version": contract_version,
    }
