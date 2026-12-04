# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
sequence_ai.eval.runner: each act carries the seed GS's platform gives it; an answer plays as an action list or an
action chunk, and one that is neither is refused, saying what to answer; and an episode run here plays, sends and ends
as the platform's loop runs it - the same rows played, the same calls and observations to the policy, the same act
bodies, the same result - at latency 0 and above it (loop_traces.json, recorded from the platform's loop by
tools/record_loop_traces.py, on the same point that moves and the same policy).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

from sequence_ai.eval.engines import Engine, EnvDescriptor, StepResult
from sequence_ai.eval.runner import EpisodeBroke, act_seed, rows_of, run_episode
from sequence_ai.eval.tasks import Episode

TRACES = Path(__file__).resolve().parent / "loop_traces.json"


def test_each_act_carries_the_seed_the_platform_gives_it():
    assert [act_seed(0, n) for n in range(3)] == [982075985, 166676428, 236721633]     # the platform's act_seed's
    assert act_seed(49, 7, repeat=2) == 1507274935 and act_seed(None, 4) is None


@pytest.mark.parametrize("answer, rows", [
    ([[0.1, 0.2], [0.3, 0.4]], [[0.1, 0.2], [0.3, 0.4]]),
    ({"steps": [{"values": [1.0]}, {"values": [2.0]}]}, [[1.0], [2.0]]),
])
def test_an_answer_plays_as_an_action_list_or_an_action_chunk(answer, rows):
    assert rows_of(answer) == rows


def test_an_answer_that_is_no_list_of_actions_is_refused_saying_what_to_answer():
    """No key of an answer is read for its actions: a dict that holds them - {"actions": ...}, {"outputs": ...} - is
    refused as any other dict is, as the platform's evals refuse it."""
    for answer in ({"actions": [[1.0], [2.0]]}, {"outputs": [[1.0], [2.0]]}, {"actions": [[0.1]], "logits": [0.3]},
                   {"joints": [[0.1]]}, 0.5):
        with pytest.raises(EpisodeBroke, match=r"answer a list of them, one a step \(or a preset's ActionChunk\)"):
            rows_of(answer)
    # a list of dicts, each one step's action as the engine's step takes it; an array, its first dimension time
    assert rows_of([{"joints": [0.1]}, {"joints": [0.2]}]) == [{"joints": [0.1]}, {"joints": [0.2]}]
    assert len(rows_of(np.zeros((10, 7)))) == 10


class Line(Engine):
    """The platform's test point: it starts at the seed, moves by each action, and is done - a success - at 10."""

    def __init__(self) -> None:
        self.x, self.played, self.done = 0.0, [], False

    def get_tasks(self):
        return ["reach"]

    def describe(self, task):
        return EnvDescriptor("toy", "cartesian_velocity", 20.0, 10**6, "Point", {"dtype": "float32", "shape": (1,)})

    def reset(self, episode):
        self.x, self.played, self.done = float(episode.seed), [], False
        return {"x": self.x, "task": episode.task}

    def step(self, action):
        self.played.append(action)
        self.x += float(action)
        self.done = self.x >= 10
        return {"x": self.x}

    def make_obs(self, raw, task):
        return raw

    def get_step_result(self, raw):
        return StepResult(done=self.done, success=self.done)

    def get_action_spec(self):
        return {"dtype": "float32", "shape": (1,)}

    def get_observation_spec(self):
        return {"x": {"dtype": "float64", "shape": ()}}

    def get_hold_action(self):
        return [0.0]


class RulePolicy:
    """The platform's test policy as connect() fronts one: what the episode sent, in order, and each act a chunk of 15
    rows - 0.5 while the newest observation it has holds x under 5, 1.5 after."""

    def __init__(self, hz: float, n: Optional[int], k: Optional[int]) -> None:
        self.hz, self.action_chunk_valid_len, self.action_chunk_replan_at = hz, n, k
        self.calls, self.seen, self.acts = [], {}, []

    def observe(self, inputs, *, episode_id=None):
        j = len(self.seen)
        self.calls.append(["observe", j])
        self.seen[str(j)] = dict(inputs)

    def act(self, *, episode_id=None, seed=None):
        seq = len(self.seen)
        self.calls.append(["act", seq])
        self.acts.append({"call": "act", "seq": seq, **({"seed": seed} if seed is not None else {})})
        return [0.5 if self.seen[str(seq - 1)]["x"] < 5 else 1.5] * 15


# The scenarios the traces hold: the policy's (action_chunk_valid_len, action_chunk_replan_at), its hz, the episode's
# time limit and eval.latency_ms - three episodes each, seeds 0, 3 and 6 of the task "reach"
SCENARIOS = {
    "(8, 8)": {"chunk": (8, 8)},
    "(8, 2)": {"chunk": (8, 2)},
    "every row": {"chunk": (None, None)},
    "(3, 1)": {"chunk": (3, 1)},
    "(15, 8)": {"chunk": (15, 8)},
    "out of time": {"chunk": (8, 2), "max_s": 0.4},
    "(8, 2), 50 ms": {"chunk": (8, 2), "latency_ms": 50.0},
    "(8, 8), 60 ms": {"chunk": (8, 8), "latency_ms": 60.0},
    "(15, 8), 55 ms at 100 Hz": {"chunk": (15, 8), "hz": 100.0, "latency_ms": 55.0},
    "every row, 30 ms at 100 Hz": {"chunk": (None, None), "hz": 100.0, "latency_ms": 30.0},
    "out of time, 50 ms": {"chunk": (8, 2), "max_s": 0.4, "latency_ms": 50.0},
}
SEEDS = (0, 3, 6)
# What of a result the platform and the runner both report, the same however fast the machines run. Not its timing
# (act_ms, wall_s), nor its count of acts: the platform counts those whose answers it took before the episode ended -
# an act still out at the end goes uncounted as the wall's clock has it - and the runner every act it sent. Which acts
# went, and with what, is in each episode's calls and act bodies, compared whole.
RESULT = ("max_seconds", "metrics", "seconds", "seed", "steps", "success", "task", "terminated", "truncated")


def by_runner(chunk, max_s=100.0, hz=20.0, latency_ms=0.0) -> dict:
    """The scenario's three episodes on the runner, in the traces' form."""
    played, episodes = {}, []
    for seed in SEEDS:
        engine, policy = Line(), RulePolicy(hz, *chunk)
        result = run_episode(engine, policy, Episode("reach", seed=seed), max_seconds=max_s, latency_ms=latency_ms)
        played[str(seed)] = engine.played
        episodes.append({"calls": policy.calls, "seen": policy.seen, "acts": policy.acts,
                         "result": {k: result[k] for k in RESULT}})
    return json.loads(json.dumps({"played": played, "episodes": episodes}, sort_keys=True))


def by_worlds(chunk, max_s=100.0, hz=20.0, latency_ms=0.0) -> dict:
    """The scenario's three episodes at once, on three worlds stepped together (run_worlds), in the traces' form."""
    from sequence_ai.eval.runner import EpisodeRun, run_worlds

    worlds = {w: (Line(), RulePolicy(hz, *chunk)) for w in range(len(SEEDS))}
    left, results = list(enumerate(SEEDS)), {}

    def next_run(w):
        if not left or left[0][0] != w:
            return None
        _, seed = left.pop(0)
        engine, policy = worlds[w]
        return EpisodeRun(engine, policy, Episode("reach", seed=seed), max_seconds=max_s, latency_ms=latency_ms)

    def ended(run, error):
        assert error is None, error
        results[run.episode.seed] = run.result()

    run_worlds(next_run, len(SEEDS), ended)
    episodes = [{"calls": worlds[w][1].calls, "seen": worlds[w][1].seen, "acts": worlds[w][1].acts,
                 "result": {k: results[seed][k] for k in RESULT}} for w, seed in enumerate(SEEDS)]
    played = {str(seed): worlds[w][0].played for w, seed in enumerate(SEEDS)}
    return json.loads(json.dumps({"played": played, "episodes": episodes}, sort_keys=True))


def test_episodes_run_at_once_on_worlds_stepped_together_play_each_as_alone():
    want = json.loads(TRACES.read_text())
    for name, scenario in SCENARIOS.items():
        assert by_worlds(**scenario) == want[name], name


def test_an_episode_plays_sends_and_ends_as_the_platforms_loop_runs_it():
    want = json.loads(TRACES.read_text())
    assert sorted(want) == sorted(SCENARIOS)
    for name, scenario in SCENARIOS.items():
        assert by_runner(**scenario) == want[name], name
    stood = [name for name, s in SCENARIOS.items() if s.get("latency_ms")]
    assert all(sum(e["result"]["steps"] for e in want[n]["episodes"]) > sum(len(p) for p in want[n]["played"].values())
               for n in stood)                     # above 0 the robot stood still on some steps: no row played there
