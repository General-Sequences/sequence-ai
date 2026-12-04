# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
An eval run on this machine: `seq eval run POLICY --task ... --local`, the episodes of the tasks named run by
sequence_ai.eval.runner on the open engines, the policy answering from a server of your own, and the report in
GS's platform's form - so the same command without --local, on the platform, says the same of the same episodes.

    seq eval run http://localhost:8000 --task turn-on-stove --local                 # a server you run (seq serve)
    seq eval run ./my_policy --benchmark libero-long --local --out runs/a           # a folder served here for the eval
    seq eval run ./my_policy --task turn-on-stove --task two-mugs-on-two-plates --local --param eval.latency_ms=50
    seq eval run ./my_policy --task turn-on-stove --local --arm ur5e                # on another arm, by its id

In one sentence: --task names tasks, sources (every task of one) or suites, by their names, and --benchmark every task
of one source (seq tasks ls) → each task's episodes - one a seed, or one an initial state - go into the --out folder's
queue (queue.sqlite), each ended episode's result written there as it ends, and are said and reported by their task's
name → the policy is the address given (with --worlds above 1, a server started seq serve --eval), a folder or file with
@seq.policy served for the eval by seq serve --eval on 127.0.0.1, or a deployment's name (sequence-cloud), sent the
engine's observations as they are and answering in its own actions → the arm the eval runs (--arm, else the first the
policy takes) is read once by its id, by sequence-cloud with the account's own key, and said by each connection, so the
policy reads it as episode.arm from each episode's first frame - nothing read for an eval of no arm, and one that cannot
be read stopping the eval before its first episode → --worlds N episodes run at once, a round's acts batched as one →
each runs on its source's engine (sequence_ai.eval.engines), its time limit eval.max_seconds, else the engine's own,
else the task's, the engine refused first where a package it runs on is outside its range → the report, report.json, is
the platform's, by the platform's calculation: each metric's mean in each task over its episodes that ended without an
error, and overall the simple mean of the tasks' → details.json is the platform's details: how the eval ran (manifest:
the policy, the tasks and their versions, what ran it, its engines' versions, the machine) and each episode. Run the
same command with the same --out again and it runs what is left.

WHY a queue on disk: an eval of a few hundred episodes runs for hours, and a run stopped half way - a Ctrl-C, a machine
asleep - goes on from where it stood rather than from the start.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

from sequence_ai._core.plugins import INSTALL
from sequence_ai.eval import tasks as _tasks
from sequence_ai.eval.embodiments import robosuite_arms as _arms
from sequence_ai.eval.tasks import Episode, Task, TaskError

__all__ = ["DESCRIPTION", "EPISODE_KEYS", "MANIFEST_KEYS", "PARAMS", "Queue", "Served", "add_arguments", "arm_for",
           "episodes_of", "main", "manifest_of", "params_of", "report", "revision_of", "tasks_of"]

DESCRIPTION = ("Run an eval's episodes on this machine: the open engines step them and a policy server of your own "
               "answers them, and its report is GS's platform's.")

# The parameters a local eval takes (--param KEY=VALUE), each with what it is.
PARAMS = {
    "eval.latency_ms": "every answer this late on the robot's clock, in milliseconds (0: the world waits for it)",
    "eval.max_seconds": "each episode's time limit on the robot's clock, in seconds, in place of its task's",
}


class _Joined(argparse.Action):
    """--task A --task B, as --tasks A,B: one comma-separated spec (tasks_of)."""

    def __call__(self, parser: Any, namespace: Any, values: Any, option_string: Optional[str] = None) -> None:
        before = getattr(namespace, self.dest)
        setattr(namespace, self.dest, values if before is None else f"{before},{values}")


def add_arguments(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """`seq eval run`'s arguments for a run on this machine."""
    p.add_argument("policy", help="the policy: its server's address (http://...), a folder or .py file with "
                                  "@seq.policy, served here for the eval, or a deployment's name on GS's platform")
    p.add_argument("--task", "--tasks", dest="tasks", action=_Joined, default=None, metavar="NAME",
                   help="a task by its name, a source or a suite - give it again for more, or comma-separated; "
                        "seq tasks ls lists them")
    p.add_argument("--benchmark", default=None, metavar="NAME",
                   help="every task of one source (libero-long); with --task, only those of its tasks")
    p.add_argument("--local", action="store_true", help="run here, on this machine's engines")
    p.add_argument("--worlds", type=int, default=1, metavar="N",
                   help="episodes run at once, each on its own world and its own connection to the policy, stepped "
                        "together: a round's acts go side by side, which a policy that batches answers in one "
                        "forward (default 1)")
    p.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                   help="; ".join(f"{k}: {v}" for k, v in PARAMS.items()))
    p.add_argument("--arm", default=None, metavar="ARM",
                   help="the arm the engine runs, by its id - LIBERO: " + ", ".join(_arms.ROBOTS) +
                        ", each started where Panda starts -, which the policy reads as episode.arm from each "
                        "episode's first frame, read from GS's platform with your account's own key (sequence-cloud) "
                        "(default: the first arm the policy takes, or for one that says none, the engine's own, "
                        "franka-panda on LIBERO, and nothing read)")
    p.add_argument("-o", "--out", type=Path, default=None,
                   help="the folder of its queue, results and report (seq-eval-<date>-<time>); the same command with "
                        "the same --out runs what is left")
    return p


def tasks_of(catalog: _tasks.Catalog, spec: Optional[str], benchmark: Optional[str] = None) -> List[Task]:
    """The tasks --task names, in its order, each once: a task by its name, a source (its every task) or a suite (its
    tasks, in its order); with `benchmark`, that source's every task, or those of them `spec` names. TaskError names one
    that is none of them, or not of the benchmark."""
    out: Dict[str, Task] = {}
    within = {t.id: t for t in catalog.tasks(source=benchmark)} if benchmark is not None else None
    suites = {s.name: s for s in catalog.suites()}
    for item in (part.strip() for part in (spec or "").split(",")):
        if not item:
            continue
        if item in suites:
            chosen = catalog.tasks(suite=item)
        elif item in catalog.sources():
            chosen = catalog.tasks(source=item)
        else:
            chosen = [catalog.task(item)]
        for t in chosen:
            if within is not None and t.id not in within:
                raise TaskError(f"{t.name} is a task of {t.source}, not of {benchmark}")
        out.update((t.id, t) for t in chosen if t.id not in out)
    if not out and within is not None:
        out = within
    if not out:
        raise TaskError("name the tasks, --task NAME (seq tasks ls lists them), or a benchmark, --benchmark NAME")
    return list(out.values())


def params_of(given: List[str]) -> Dict[str, Any]:
    """{key: value} of --param KEY=VALUE: the latency and the time limit as numbers. ValueError says which one it
    cannot take, and of benchmark.robot, which named the arm until 0.68, that --arm names it."""
    out: Dict[str, Any] = {}
    for item in given:
        key, eq, value = item.partition("=")
        if key == "benchmark.robot":
            raise ValueError(f"--param {key} is no parameter since 0.68: name the arm with --arm, its id "
                             f"(LIBERO: {', '.join(_arms.ROBOTS)})")
        if not eq or key not in PARAMS:
            raise ValueError(f"--param {item!r}: a local eval takes {', '.join(f'{k}=...' for k in PARAMS)}")
        try:
            number = float(value)
        except ValueError:
            raise ValueError(f"--param {key}={value!r}: a number") from None
        if number < 0 or (key == "eval.max_seconds" and number == 0):
            raise ValueError(f"--param {key}={value}: " + ("above 0" if key == "eval.max_seconds" else "0 or more"))
        out[key] = number
    return out


class Queue:
    """A local eval's episodes in its folder's queue.sqlite: one row each, its result or its error written as it
    ends. A folder holds one eval: another command's episodes are refused there, naming what it holds."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path))
        self._db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        self._db.execute("CREATE TABLE IF NOT EXISTS episodes (id INTEGER PRIMARY KEY, task TEXT, seed INTEGER, "
                         "initial_state TEXT, result TEXT, error TEXT)")
        self._db.commit()

    def plan(self, episodes: List[Episode], eval_spec: Dict[str, Any]) -> int:
        """The eval's episodes, put in once; the same eval again finds them there. The episodes left to run."""
        held = self._db.execute("SELECT value FROM meta WHERE key = 'eval'").fetchone()
        spec = json.dumps(eval_spec, sort_keys=True)
        if held is None:
            self._db.execute("INSERT INTO meta VALUES ('eval', ?)", (spec,))
            self._db.executemany("INSERT INTO episodes (task, seed, initial_state) VALUES (?, ?, ?)",
                                 [(e.task, e.seed, e.initial_state) for e in episodes])
            self._db.commit()
        elif held[0] != spec:
            raise ValueError(f"this --out holds another eval's episodes ({held[0]}): name another --out, or run that "
                             "eval's command to go on with it")
        return len(self.left())

    def left(self) -> List[Tuple[int, Episode]]:
        """(id, episode) of those with no result yet - an episode that ended in an error runs again."""
        rows = self._db.execute("SELECT id, task, seed, initial_state FROM episodes WHERE result IS NULL ORDER BY id")
        return [(i, Episode(task, seed=seed, initial_state=state)) for i, task, seed, state in rows.fetchall()]

    def ended(self, episode_id: int, result: Optional[Dict[str, Any]] = None, error: Optional[str] = None) -> None:
        """Episode `episode_id` ended: its result, or the error it ended in, written at once."""
        self._db.execute("UPDATE episodes SET result = ?, error = ? WHERE id = ?",
                         (json.dumps(result) if result is not None else None, error, episode_id))
        self._db.commit()

    def results(self) -> List[Dict[str, Any]]:
        """Every episode's result, or {task, seed, error} for one whose last run ended in an error; none for one not
        run yet."""
        return [result for _, result in self.indexed()]

    def indexed(self) -> List[Tuple[int, Dict[str, Any]]]:
        """(its place among the eval's episodes, from 0; what results() gives of it), for each episode results()
        gives, in the eval's order."""
        out = []
        for row, task, seed, state, result, error in self._db.execute(
                "SELECT id, task, seed, initial_state, result, error FROM episodes ORDER BY id").fetchall():
            # rows are numbered from 1 as the plan put them in, once
            if result is not None:
                out.append((row - 1, json.loads(result)))
            elif error is not None:
                out.append((row - 1, {"task": task, "seed": seed, "initial_state": state, "error": error}))
        return out

    def total(self) -> int:
        """How many episodes the eval holds, run or not."""
        return int(self._db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])

    def close(self) -> None:
        """Let the queue's file go."""
        self._db.close()


def report(results: List[Dict[str, Any]], selected: int, names: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """The eval's report, as GS's platform writes one (sequence_base's EvalReport), by the calculation the platform's
    report makes (aggregate_metrics): each metric's mean in each task over its episodes that ended without an error,
    and overall the simple mean of those - each task once, however many episodes it ran; incomplete where fewer ended
    so than the eval selected. `names`: each task's name by its id, which it is said by."""
    from sequence_base.contract.eval import EvalReport, EvalStatus, aggregate_metrics

    names = names or {}
    scored = [r for r in results if r.get("error") is None]
    metrics = aggregate_metrics((names.get(r["task"], r["task"]), r.get("metrics") or {}) for r in scored)
    errors = [f"{names.get(r['task'], r['task'])} "
              f"{'seed ' + str(r['seed']) if r.get('seed') is not None else r.get('initial_state')}: {r['error']}"
              for r in results if r.get("error") is not None]
    done = len(results) == selected
    out = EvalReport(status=EvalStatus.COMPLETED if done else EvalStatus.RUNNING, metrics=metrics, cost_usd=0.0,
                     dashboard_url="", incomplete=len(scored) < selected, errors=errors)
    return out.model_dump(mode="json", exclude_none=True)


# An episode's row in details.json: the keys of GS's platform's own rows (GET /v1/eval/{id}/details' episodes) that a
# local eval has, so the two line up key by key. A task that starts from initial states adds `initial_state`.
EPISODE_KEYS = ("index", "task", "seed", "repeat", "max_seconds", "seconds", "paused", "metrics", "steps",
                "terminated", "success", "wall_s", "acts", "truncated", "error")
# details.json's manifest: the keys of the platform's own (its details' manifest) that a local eval has, and what both
# keep to run an eval again - what ran it (harness), each task's version and digest, the versions its engines ran on
# and the machine it ran on.
MANIFEST_KEYS = ("model", "model_revision", "arm", "benchmark", "benchmark_version", "tasks", "episodes", "seeds",
                 "seed_policy", "params", "harness", "task_versions", "engines", "machine")


def episodes_of(indexed: List[Tuple[int, Dict[str, Any]]], names: Optional[Mapping[str, str]] = None
                ) -> List[Dict[str, Any]]:
    """Each episode's row as the platform's details give it (EPISODE_KEYS), from Queue.indexed(): its place, task (by
    its name, `names`) and seed; its time limit and the seconds it ran on the robot's clock, and of them those it waited
    for a seat (paused); its metrics and steps; whether it ended done, succeeded or ran out of time; its seconds on the
    wall's clock, the acts it sent, and its error where it ended in one - its success None."""
    rows = []
    for index, r in indexed:
        errored = r.get("error") is not None
        row = {"index": index, "task": (names or {}).get(r["task"], r["task"]), "seed": r.get("seed"), "repeat": 0,
               "max_seconds": r.get("max_seconds"), "seconds": r.get("seconds"),
               # a seat no eval's robot waits for, here as on the platform: its standing still with eval.latency_ms is
               # in its steps and seconds
               "paused": 0,
               "metrics": dict(r.get("metrics") or {}), "steps": int(r.get("steps") or 0),
               "terminated": bool(r.get("terminated")), "success": None if errored else bool(r.get("success")),
               "wall_s": r.get("wall_s"), "acts": r.get("acts"), "truncated": bool(r.get("truncated")),
               "error": r.get("error")}
        if r.get("initial_state") is not None:
            row["initial_state"] = r["initial_state"]
        rows.append(row)
    return rows


def _git(folder: Path, *args: str) -> str:
    """git's answer in `folder`, "" where git cannot give one."""
    try:
        got = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    return got.stdout.strip() if got.returncode == 0 else ""


def revision_of(path: Path) -> Optional[Dict[str, Any]]:
    """{commit, dirty} of the git checkout whose files `path` (a folder or a file) is: the commit it has out, and
    whether its files there differ from it. None where they are no checkout's own - a package installed in a project's
    environment sits inside that project's checkout, untracked."""
    from sequence_ai.eval.engines.base import commit_of

    folder = path if path.is_dir() else path.parent
    commit = commit_of(folder)
    if commit is None or not _git(folder, "ls-files", "--", "."):
        return None
    return {"commit": commit, "dirty": bool(_git(folder, "status", "--porcelain", "--", "."))}


def manifest_of(policy: str, chosen: List[Task], params: Dict[str, Any],
                engines: Dict[str, Dict[str, Optional[str]]], arm: Optional[str] = None) -> Dict[str, Any]:
    """details.json's manifest (MANIFEST_KEYS): the policy as named and, for a folder or file, the commit it was at; the
    arm, {"id": its id} as the platform's manifest says it (None: the engine's own);
    the benchmark and its version where every task is of one source; the tasks, how many episodes and their seeds; the
    parameters; what ran it - sequence-ai's version, and its commit where it runs from a checkout; each task's version
    and digest; each source's engine and the versions it ran on (`engines`, from Engine.check_versions; no image here);
    and the machine."""
    import platform

    import sequence_ai

    sources = sorted({t.source for t in chosen})
    one = chosen[0] if len(sources) == 1 else None          # the platform's benchmark: one source
    path = Path(policy)
    local = not policy.startswith(("http://", "https://")) and path.exists()
    harness = revision_of(Path(sequence_ai.__file__).parent) or {"commit": None, "dirty": None}
    return {"model": policy, "model_revision": revision_of(path) if local else None,
            "arm": {"id": arm} if arm is not None else None,
            "benchmark": one.source if one else None, "benchmark_version": one.version if one else None,
            "tasks": [t.name for t in chosen], "episodes": sum(len(t.episodes()) for t in chosen),
            "seeds": sorted({s for t in chosen for s in t.seeds}), "seed_policy": "every declared seed",
            "params": dict(params), "harness": {"name": "sequence-ai", "version": sequence_ai.__version__, **harness},
            "task_versions": {t.name: {"version": t.version, "sha256": t.sha256} for t in chosen},
            "engines": {s: {"engine": next(t.engine for t in chosen if t.source == s), "versions": engines.get(s) or {},
                            "image": None} for s in sources},
            "machine": {"system": platform.system(), "release": platform.release(), "arch": platform.machine(),
                        "python": platform.python_version()}}



def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _quiet(_stale: Any) -> None:
    """connect()'s word for an arm whose answer ran out, said to no one: an eval's robot plays by its timeline, never
    by the wall's clock."""


class Served(list):
    """The policy's connections, one a world, and the arms it takes - its GET /ping's `arm`: one, a list of them, or
    None where it says none -, which the eval picks its arm by (arm_for)."""

    def __init__(self, handles: Iterable[Any] = (), arm: Any = None) -> None:
        super().__init__(handles)
        self.arm = arm


def arm_for(named: Optional[str], declared: Any) -> Optional[str]:
    """The arm a local eval runs, as the platform picks it (sequence-base's arms_of and takes_arm): the one --arm names,
    which must be one the policy takes - ValueError, naming them, where it is not -, else the first the policy takes;
    None where it names none and the policy declares none, which runs the benchmark's own."""
    from sequence_base.contract.policy import arms_of, takes_arm

    arms = list(arms_of(declared))
    if named is None:
        return arms[0] if arms else None
    if not takes_arm(declared, named):
        those = f"the arm {arms[0]}" if len(arms) == 1 else f"the arms {', '.join(arms[:-1])} and {arms[-1]}"
        raise ValueError(f"--arm {named}: the policy takes {those}, not {named} - name one of them with --arm, or "
                         f"declare {named} in its @seq.policy(arm=...)")
    return named


def _pinged_arm(url: str) -> Any:
    """The arms the policy served at `url` takes - its GET /ping's `arm` -; None where it says none or answers not."""
    import httpx

    try:
        answer = httpx.get(f"{url}/ping", timeout=10.0)
        return answer.json().get("arm") if answer.status_code == 200 else None
    except (httpx.HTTPError, ValueError, AttributeError):
        return None


@contextlib.contextmanager
def served_at(where: str, log: Path, *, ready_s: float = 1800.0) -> Iterator[Tuple[str, Any]]:
    """The policy ready to answer, and the arms it takes: its address - served here by seq serve where `where` is a
    folder or a .py file (its output in `log`), until this ends - or the deployment's name (sequence-cloud), and the
    arms its GET /ping says once it is ready (Served.arm), none known of a deployment by its name."""
    import sequence_ai

    served = None
    if not where.startswith(("http://", "https://")) and Path(where).exists():
        port = _free_port()
        out = open(log, "ab")
        served = subprocess.Popen([sys.executable, "-m", "seq", "serve", where, "--host", "127.0.0.1", "--port",
                                   str(port), "--eval"], stdout=out, stderr=subprocess.STDOUT)
        out.close()
        where, began = f"http://127.0.0.1:{port}", time.monotonic()
        while True:                                     # its port open, or the server gone, said with its log
            if served.poll() is not None:
                raise RuntimeError(f"seq serve exited ({served.returncode}) before it listened: its output is in {log}")
            with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), timeout=1.0):
                break
            if time.monotonic() - began > ready_s:
                served.terminate()
                raise TimeoutError(f"seq serve did not listen within {ready_s:g} s: its output is in {log}")
            time.sleep(0.5)
    try:
        takes = None
        if where.startswith(("http://", "https://")):
            # what it takes is said once it is ready, and the eval's connections say the arm it picks of them from
            # their first frame: a connection of its own waits for that, and goes
            with sequence_ai.connect(where, pictures="exact", on_stale=_quiet, on_resume=_quiet) as waits:
                waits.wait_until_ready(timeout_s=ready_s)
            takes = _pinged_arm(where)
        yield where, takes
    finally:
        if served is not None:
            served.terminate()
            try:
                served.wait(timeout=15)
            except subprocess.TimeoutExpired:
                served.kill()


@contextlib.contextmanager
def connected(where: str, *, worlds: int = 1, arm: Any = None, ready_s: float = 1800.0) -> Iterator[List[Any]]:
    """The policy at `where` connected and ready, once a world - as many robots, each its own connection, each saying
    `arm`, the arm it is (connect(arm=); None: none)."""
    import sequence_ai

    with contextlib.ExitStack() as stack:
        handles = [stack.enter_context(sequence_ai.connect(where, pictures="exact", on_stale=_quiet, on_resume=_quiet,
                                                           arm=arm)) for _ in range(worlds)]
        for handle in handles:
            handle.wait_until_ready(timeout_s=ready_s)
        yield handles


def _arm_said(arm: str, act_arm: Optional[Callable[[str], Any]]) -> Any:
    """The arm an eval runs, by its id, as its connections say it (connect(arm=)): read by `act_arm`, sequence-cloud's,
    with the account's own key. ValueError, saying the arm and why, where it is not read: the eval runs that arm, or
    none of its episodes."""
    if act_arm is None:
        raise ValueError(f"arm {arm} could not be read: sequence-cloud reads the platform's arms, with your account's "
                         f"own key - {INSTALL}")
    try:
        return act_arm(arm)
    except Exception as exc:  # noqa: BLE001 - what kept it from being read, said: no key, no answer, no such arm
        raise ValueError(f"arm {arm} could not be read: {exc}") from exc


def main(args: argparse.Namespace, *, catalog: Optional[_tasks.Catalog] = None, policy: Any = None,
         say: Callable[[str], Any] = print, act_arm: Optional[Callable[[str], Any]] = None) -> int:
    """`seq eval run ... --local`: its episodes run, each said as it ends, and its report written and said. 0 when every
    episode ended without an error, 1 otherwise. `catalog` and `policy` stand in for the package's and the one
    --policy names (tests). `act_arm(id)`: the arm the eval runs, by its id, as each of its connections to the policy
    says it (connect(arm=)) - sequence-cloud's, read with the account's own key; without it, an eval of an arm stops
    before its first episode, saying so."""
    from seq.errors import SeqAuthoringError
    from sequence_ai.eval.engines import engine_for
    from sequence_ai.eval.engines.base import BackendVersionError

    catalog = catalog or _tasks.catalog()
    worlds = int(getattr(args, "worlds", 1) or 1)
    named = getattr(args, "arm", None)
    versions: Dict[str, Dict[str, Optional[str]]] = {}     # each source's engine's packages, as installed here
    notes: List[str] = []
    try:
        if worlds < 1:
            raise ValueError(f"--worlds {worlds}: 1 or more")
        chosen, params = tasks_of(catalog, args.tasks, getattr(args, "benchmark", None)), params_of(args.param)
        for source in sorted({t.source for t in chosen}):
            # an engine on a package outside its range is refused before any episode runs, not at its first; a
            # source with no open engine refused here too, as not ready yet where it is not listed
            listed = all(t.listed for t in chosen if t.source == source)
            versions[source], said = engine_for(source, listed=listed).check_versions()
            notes += [n for n in said if n not in notes]
            if named is not None:
                engine_for(source)(arm=named).close()    # an arm it does not run, refused here naming the ones it does
    except (TaskError, ValueError, KeyError, BackendVersionError, SeqAuthoringError, ImportError) as exc:
        print(f"seq eval run: {exc.args[0] if exc.args else exc}", file=sys.stderr)
        return 2
    out = args.out or Path(time.strftime("seq-eval-%Y%m%d-%H%M%S"))
    queue = Queue(out / "queue.sqlite")
    try:
        with contextlib.ExitStack() as held:
            if policy is not None:
                answering = policy if isinstance(policy, Served) else \
                    Served(list(policy) if isinstance(policy, (list, tuple)) else [policy] * worlds)
                where, takes = None, answering.arm
            else:
                where, takes = held.enter_context(served_at(args.policy, out / "serve.log"))
            try:
                # the arm it runs, as the platform picks it: the one --arm names, one the policy takes, else the first
                # the policy takes - one picked so refused where an engine does not run it, as a named one was above
                arm = arm_for(named, takes)
                if arm is not None and named is None:
                    for source in sorted({t.source for t in chosen}):
                        engine_for(source)(arm=arm).close()
                if where is not None:
                    # each of its connections says it, so the policy reads it from each episode's first frame: read
                    # once, before any opens - nothing read where the eval runs none
                    said = None if arm is None else _arm_said(arm, act_arm)
                    answering = Served(held.enter_context(connected(where, worlds=worlds, arm=said)), arm=takes)
                # the arm is the eval's as its parameters are: a folder holds one arm's episodes
                left = queue.plan([e for t in chosen for e in t.episodes()],
                                  {"policy": args.policy, "tasks": [t.name for t in chosen], "params": params,
                                   **({"arm": arm} if arm is not None else {})})
            except (ValueError, KeyError, BackendVersionError, SeqAuthoringError, ImportError) as exc:
                print(f"seq eval run: {exc.args[0] if exc.args else exc}", file=sys.stderr)
                return 2
            total = queue.total()
            say(f"{total} episodes of {len(chosen)} tasks, {left} to run; results in {out}")
            for note in notes:
                say(f"note: {note}")
            _run(queue, catalog, answering, params, total, say, arm)
        results = queue.results()
        names = {t.id: t.name for t in chosen}
        written = report(results, total, names)
        (out / "report.json").write_text(json.dumps(written, indent=2) + "\n")
        # the platform's details beside its report: how the eval ran (manifest) and each episode
        details = {"manifest": manifest_of(args.policy, chosen, params, versions, arm),
                   "episodes": episodes_of(queue.indexed(), names)}
        (out / "details.json").write_text(json.dumps(details, indent=2) + "\n")
        _said(written, say)
        say(f"report: {out / 'report.json'}, its episodes and how it ran: {out / 'details.json'}")
        return 0 if not written.get("errors") and not written.get("incomplete") else 1
    finally:
        queue.close()


def _run(queue: Queue, catalog: _tasks.Catalog, policies: List[Any], params: Dict[str, Any], total: int,
         say, arm: Optional[str] = None) -> None:
    from sequence_ai.eval.engines import engine_for
    from sequence_ai.eval.engines.base import check_specs
    from sequence_ai.eval.runner import EpisodeRun, run_worlds

    engines: Dict[Tuple[int, str], Any] = {}         # each world's engine of each source, built when first needed
    told: set = set()
    left = queue.left()
    rows: Dict[int, int] = {}                        # id(run) -> its row in the queue
    latency = float(params.get("eval.latency_ms", 0.0))

    def name_of(episode: Episode) -> str:
        task = catalog.task(episode.task).name
        return f"{task} seed {episode.seed}" if episode.seed is not None else f"{task} {episode.initial_state}"

    def next_run(w: int) -> Optional[EpisodeRun]:
        while left:
            row, episode = left.pop(0)
            task = catalog.task(episode.task)
            engine = engines.get((w, task.source))
            if engine is None:
                kwargs = {"arm": arm} if arm is not None else {}
                engine = engines[(w, task.source)] = engine_for(task.source)(**kwargs)
            if task.source not in told:
                told.add(task.source)
                for sentence in check_specs(engine.describe(task.id), policies[w]):
                    say(f"note: {sentence}")
            limit = (params.get("eval.max_seconds") or engine.time_limit_s(task.id) or task.max_seconds
                     or (task.step_lim / float(policies[w].hz) if task.step_lim and policies[w].hz else None))
            if limit is None:
                queue.ended(row, error=f"ValueError: {task.name} has no time limit: set one with --param "
                                       "eval.max_seconds=N")
                say(f"[{total - len(queue.left())}/{total}] {name_of(episode)}: error - it has no time limit")
                continue
            run = EpisodeRun(engine, policies[w], episode, max_seconds=float(limit), latency_ms=latency)
            rows[id(run)] = row
            return run
        return None

    def ended(run: EpisodeRun, error: Optional[BaseException]) -> None:
        row = rows.pop(id(run))
        name = name_of(run.episode)
        if error is not None:
            queue.ended(row, error=f"{type(error).__name__}: {error}"[:400])
            say(f"[{total - len(queue.left())}/{total}] {name}: error - {type(error).__name__}: {error}"[:400])
            if len(policies) > 1 and type(error).__name__ == "Unavailable" and "seat" in str(error) \
                    and "seated" not in told:
                told.add("seated")             # a server holding robots by their time: an eval's own goes by rounds
                say("note: with --worlds above 1, start the policy's server with seq serve --eval: a server for "
                    "robots seats them by their time, and refuses the worlds it cannot answer in time")
            return
        result = run.result()
        queue.ended(row, result=result)
        said = "success" if result["success"] else ("out of time" if result["truncated"] else "failure")
        say(f"[{total - len(queue.left())}/{total}] {name}: {said}, {result['steps']} steps ({result['seconds']:g} s)")

    try:
        run_worlds(next_run, len(policies), ended)
    finally:
        for engine in engines.values():
            engine.close()


def _said(written: Dict[str, Any], say) -> None:
    for key, agg in sorted((written.get("metrics") or {}).items()):
        tasks = ", ".join(f"{t['task']} {t['value']:g}" for t in agg.get("per_task", []))
        say(f"{key}: {agg['overall']:g} over {agg['n']} episodes ({tasks})")
    for error in written.get("errors") or []:
        say(f"error: {error}")
