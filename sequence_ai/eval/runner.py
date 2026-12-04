# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
Running an eval's episodes on your own machine: an engine (sequence_ai.eval.engines) steps each one, and a policy server
answers it - one of your own (`seq serve`) or any connect() reaches - by the rules GS's platform runs its evals by, so
an episode run here and there plays the same rows and comes to the same result.

    import sequence_ai
    from sequence_ai.eval import tasks
    from sequence_ai.eval.engines.libero import LiberoEngine
    from sequence_ai.eval.runner import run_episode

    task = tasks.catalog().task("turn-on-stove")
    with sequence_ai.connect("http://localhost:8000", pictures="exact") as policy:
        policy.wait_until_ready()
        result = run_episode(LiberoEngine(), policy, task.episodes()[0], max_seconds=task.max_seconds)

In one sentence: the engine starts the episode and its first observation goes to the policy, then the first act → the
policy's timeline (sequence_ai.eval.timeline: a Timeline, or a Realtime with eval.latency_ms above 0) says at each step
which row of which answer the engine plays, and which observations go to the policy before each act → each act carries
the seed the platform gives it (act_seed) → the episode ends when the engine says it is over or once the robot's clock
passes its time limit, and its result is the platform's: steps, seconds, terminated, truncated, success, metrics.

WHY the answers are waited for at once: a policy's answer depends only on what it was sent, in what order, and each
act's seed - which the timeline fixes whatever the answer's wall time - so waiting for each one as it is asked plays
the same episode as a robot that steps on while it waits, and is the simplest to follow.
WHY pictures="exact": the platform sends an observation's arrays as they are, and connect() sends a camera picture you
did not mark as a lossy video keyframe by default; exact, the policy reads what it reads on the platform.
"""
from __future__ import annotations

import hashlib
import inspect
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

from sequence_ai.eval.tasks import Episode
from sequence_ai.eval.timeline import STAND, Realtime, Sender, Timeline

__all__ = ["EpisodeBroke", "EpisodeRun", "act_seed", "rows_of", "run_episode", "run_worlds"]


class EpisodeBroke(RuntimeError):
    """An episode that cannot go on: its policy's answer plays no action, or its engine has no row to play."""


def act_seed(seed: Optional[int], n: int, repeat: int = 0) -> Optional[int]:
    """The seed act `n` (0, 1, ...) of an episode whose seed is `seed` carries: a 31-bit hash of both - the same on
    every run of the episode, different from act to act, as GS's platform gives it. None when the episode has no seed.

    WHY not the episode's seed on every act: a policy that draws its noise from the seed (flow matching, diffusion)
    would start every replan of an episode from the same noise, and a state it is stuck in would stay stuck.
    `repeat`: the how-manieth time an eval runs this start again, hashed in so that a start run again draws noise of
    its own; its first run's seeds are the ones it always has."""
    if seed is None:
        return None
    key = f"{int(seed)}/{int(n)}" + (f"/{int(repeat)}" if repeat else "")
    digest = hashlib.blake2b(key.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") & 0x7FFFFFFF


def rows_of(answer: Any) -> list:
    """The actions an answer plays, one a step, each as the engine's step takes it: the policy's answer itself when it
    is a list of them (an array too, its first dimension time; a list of dicts, each one step's), or a preset's
    ActionChunk's steps ({"steps": [{"values": ...}]}). No key of an answer is read for its actions - there is no
    standard form -, so a dict that holds them ({"actions": ...}, {"outputs": ...}) is refused, as the platform's
    evals refuse it."""
    if isinstance(answer, dict) and isinstance(answer.get("steps"), list):
        rows = [s.get("values") for s in answer["steps"]]
    else:
        rows = answer
    if isinstance(rows, dict) or isinstance(rows, (str, bytes)) or not hasattr(rows, "__len__"):
        raise EpisodeBroke("the policy's answer is not a sequence of actions: answer a list of them, one a step "
                           "(or a preset's ActionChunk)")
    return list(rows)


class EpisodeRun:
    """One episode on one world, as run_worlds steps it: its timeline and sender, what the engine returned that the
    policy has not been sent yet, the chunks answered, and its act out when one is due (`due`: sent in the next round).

    `engine`: a sequence_ai.eval.engines.Engine. `policy`: connect()'s Policy, or anything with its observe(inputs,
    episode_id=), act(episode_id=, seed=) and the declaration it read (hz, action_chunk_valid_len,
    action_chunk_replan_at) - connected, so the declaration is known. `max_seconds`: the task's time limit, on the
    robot's clock. `latency_ms`: eval.latency_ms. The policy is sent the engine's observations as they are and its
    answers play as the engine's step takes them. `observed`: told each observation j and its value as it goes to the
    policy, as an eval's record holds it."""

    def __init__(self, engine: Any, policy: Any, episode: Episode, *, max_seconds: float, latency_ms: float = 0.0,
                 repeat: int = 0, episode_id: Optional[str] = None,
                 observed: Optional[Callable[[int, Any], None]] = None) -> None:
        hz = policy.hz
        if not hz:
            raise EpisodeBroke("the policy declares no hz (@seq.policy(hz=...)): connect, and wait_until_ready(), "
                               "first")
        n, k = policy.action_chunk_valid_len, policy.action_chunk_replan_at
        self.timeline = Realtime(hz, n, k, latency_ms) if latency_ms > 0 else Timeline(hz, n, k)
        self.sender = Sender(self.timeline)
        self.engine, self.policy, self.episode, self.max_seconds = engine, policy, episode, float(max_seconds)
        self.repeat, self.observed = repeat, observed
        self.episode_id = episode_id or (f"{episode.task}#{episode.seed}" if episode.seed is not None else
                                         f"{episode.task}#{episode.initial_state}")
        self.observations: Dict[int, Any] = {}
        self.chunks: List[list] = []
        self.acts, self.act_ms = 0, []
        self.steps = self.moved = 0
        self.done = self.truncated = self.ended = self.due = False
        self.success: Optional[bool] = None
        self.metrics: Dict[str, float] = {}
        self.seen: Any = None
        self.started = time.perf_counter()
        try:                                   # connect()'s Policy names its acts' round (X-Seq-Round) for the batch
            self._names_round = "round" in inspect.signature(policy.act).parameters
        except (TypeError, ValueError):
            self._names_round = False

    def start(self) -> None:
        """The engine's reset: observation 0 to the policy, and the first act due."""
        self.engine.open_task(self.episode.task)
        self.seen = self.engine.make_obs(self.engine.reset(self.episode), self.episode.task)
        self.observations[0] = self.seen
        self._take(self.sender.start())

    def act(self, round: Optional[Tuple[str, int]] = None) -> Any:
        """The act due, sent and its answer waited for: what the policy answered. `round`: the round it goes in, (its
        id, how many acts the round sends), which a server serving an eval (seq serve --eval) batches as one."""
        t0 = time.perf_counter()
        named = {"round": round} if round is not None and self._names_round else {}
        answer = self.policy.act(episode_id=self.episode_id, seed=act_seed(self.episode.seed, self.acts, self.repeat),
                                 **named)
        self.act_ms.append((time.perf_counter() - t0) * 1000.0)
        self.acts += 1
        return answer

    def answered(self, answer: Any) -> None:
        """The act out came back with `answer`: its rows to play, and what that lets go to the policy."""
        self.due = False
        rows = rows_of(answer)
        if not rows:
            raise EpisodeBroke(f"act {self.acts - 1}'s answer plays no action")
        self.chunks.append(rows)
        self._take(self.sender.answered(len(rows)))

    def ready(self) -> bool:
        """Whether its next step can be played: a row in hand, or the robot standing still."""
        return self.timeline.row(self.steps) is not None

    def step(self) -> None:
        """One step on the robot's clock: the timeline's row played by the engine, or the robot standing still - no
        engine step, it sees what it saw - then what the policy is sent of it; the episode ends done or out of time."""
        at = self.timeline.row(self.steps)
        if at is None:
            raise EpisodeBroke("the episode had no chunk to play and none asked for")
        if at is STAND:
            self.steps += 1
        else:
            raw = self.engine.step(self.chunks[at[0]][at[1]])
            result = self.engine.get_step_result(raw)
            self.steps, self.moved = self.steps + 1, self.moved + 1
            self.seen = self.engine.make_obs(raw, self.episode.task)
            self.done, self.success, self.metrics = bool(result.done), result.success, dict(result.metrics)
        self.observations[self.steps] = self.seen
        time_up = self.timeline.elapsed_s(self.steps) >= self.max_seconds
        self.truncated = time_up and not self.done
        self._take(self.sender.observed(self.steps, last=self.done or time_up))
        if self.done or time_up:
            self._take(self.sender.flush())
            self.ended = True

    def result(self) -> Dict[str, Any]:
        """Its result, as GS's platform reports an episode's - its steps and seconds on the robot's clock, the engine
        steps among them (moved: all but those it stood still at), whether it ended done (terminated) or out of time
        (truncated), its success and metrics, the acts it sent and how long each took to answer. Its acts are every act
        it sent, where the platform counts those whose answers it took before the episode ended - an act still out at
        the end goes uncounted there as the wall's clock has it; which acts went, and with what, is the same."""
        e = self.episode
        out: Dict[str, Any] = {"task": e.task, "seed": e.seed, "max_seconds": self.max_seconds, "steps": self.steps,
                               "seconds": round(self.timeline.elapsed_s(self.steps), 3), "moved": self.moved,
                               "wall_s": round(time.perf_counter() - self.started, 3)}
        shown = dict(self.metrics)
        if self.success is not None:
            shown["success"] = 1.0 if self.success else 0.0
        out.update({"metrics": shown, "terminated": self.done, "truncated": self.truncated,
                    "success": bool(self.success), "acts": self.acts})
        if self.act_ms:
            out["act_ms"] = round(sum(self.act_ms) / len(self.act_ms), 2)
            out["act_ms_max"] = round(max(self.act_ms), 2)
        if e.initial_state is not None:
            out["initial_state"] = e.initial_state
        return out

    def _take(self, calls: List[tuple]) -> None:
        # the sender's calls in order: each observation to the policy now (observe() never blocks), an act - always
        # the last of its calls - due for the next round
        for call in calls:
            if call[0] == "act":
                self.due = True
                continue
            j = call[1]
            value = self.observations.pop(j)
            if self.observed is not None:
                self.observed(j, value)
            self.policy.observe(value, episode_id=self.episode_id)


def run_worlds(next_run: Callable[[int], Optional[EpisodeRun]], worlds: int,
               ended: Callable[[EpisodeRun, Optional[BaseException]], None]) -> None:
    """Up to `worlds` episodes at once, each on its own world, stepped together: each round the acts due go to the
    policy side by side, every answer waited for, then each world whose next step can be played plays it. An ended
    episode is handed to `ended` (its error, where one ended it) and its world takes the next run `next_run(world)`
    makes, until it makes none.

    WHY a round's acts go side by side, each naming its round (X-Seq-Round): a policy server that batches
    (@seq.concurrent) and serves an eval (seq serve --eval) answers them in one forward, as GS's platform has a round's
    acts answered. WHY one episode's error ends that episode alone: the others' have
    nothing of it."""
    running: Dict[int, EpisodeRun] = {}
    pool = ThreadPoolExecutor(max_workers=worlds) if worlds > 1 else None

    def end(w: int, error: Optional[BaseException]) -> None:
        run = running.pop(w)
        ended(run, error)

    def fill() -> None:
        for w in range(worlds):
            while w not in running:
                run = next_run(w)
                if run is None:
                    return
                running[w] = run
                try:
                    run.start()
                except Exception as exc:  # noqa: BLE001 - the engine's or the policy's: this episode ends on it
                    end(w, exc)

    named = secrets.token_hex(4)               # this run's rounds' ids: <named>-<round>
    rounds = 0

    def asked(run: EpisodeRun, round: Tuple[str, int]) -> Tuple[Any, Optional[BaseException]]:
        try:
            return run.act(round), None
        except Exception as exc:  # noqa: BLE001 - the policy's: this episode ends on it
            return None, exc

    try:
        fill()
        while running:
            due = [w for w, r in running.items() if r.due]
            if due:
                rounds += 1
                round = (f"{named}-{rounds}", len(due))
                answers = list(pool.map(lambda w, rd=round: asked(running[w], rd), due)) if pool is not None and \
                    len(due) > 1 else [asked(running[w], round) for w in due]
                for w, (answer, error) in zip(due, answers):
                    try:
                        if error is not None:
                            raise error
                        running[w].answered(answer)
                    except Exception as exc:  # noqa: BLE001 - an answer it cannot play ends its episode
                        end(w, exc)
            ready = [w for w, r in running.items() if not r.due or r.ready()]
            for w in ready:
                run = running[w]
                if not run.ready():
                    end(w, EpisodeBroke("the episode had no chunk to play and none asked for"))
                    continue
                try:
                    run.step()
                except Exception as exc:  # noqa: BLE001 - the engine's own: this episode ends on it
                    end(w, exc)
                    continue
                if run.ended:
                    end(w, None)
            fill()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def run_episode(engine: Any, policy: Any, episode: Episode, *, max_seconds: float, latency_ms: float = 0.0,
                repeat: int = 0, episode_id: Optional[str] = None,
                observed: Optional[Callable[[int, Any], None]] = None) -> Dict[str, Any]:
    """One episode, from the engine's reset to its end, on one world: its result (EpisodeRun.result). Its engine's
    error, or its policy's, is raised."""
    runs = [EpisodeRun(engine, policy, episode, max_seconds=max_seconds, latency_ms=latency_ms, repeat=repeat,
                       episode_id=episode_id, observed=observed)]
    out: Dict[str, Any] = {}

    def ended(run: EpisodeRun, error: Optional[BaseException]) -> None:
        if error is not None:
            raise error
        out.update(run.result())

    run_worlds(lambda w: runs.pop() if runs else None, 1, ended)
    return out
