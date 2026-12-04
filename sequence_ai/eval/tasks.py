# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The tasks an eval can run, and the suites that gather them: each a record read from a JSON file, never code - so
`seq tasks ls` and `seq tasks show` list them on a machine with none of their simulators installed.

    seq tasks ls                          # every task: its name, source, engine, time limit, episodes and description
    seq tasks ls --suite NAME             # a suite's tasks, in its order
    seq tasks show stack-blocks           # one task, every field it has

    from sequence_ai.eval import tasks
    every = tasks.catalog()                          # sequence-ai's own, and those of your include_path
    task = every.task("stack-blocks")
    for episode in task.episodes():                  # one a seed, or one an initial state
        ...

In one sentence: a source of tasks - a benchmark such as RoboDojo, RoboTwin or PolaRiS - is one file,
benchmarks/<key>.json, holding its tasks by id (<key>/<slug>) and, where its users call it otherwise, the name they do
(public_name): each task a name of its own in the whole catalog, a scene and an instruction, the states its episodes
start from (its seeds, or its initial states), its time limit and how its success is judged, with no robot in it → a
suite is one file, suites/<name>.json, an ordered list of task ids scored together → catalog() reads this package's
files and those of each include_path directory (and SEQ_TASKS_PATH's) into Task, Episode and Suite records, and refuses
a file it cannot read, a task, name or source two files hold, and a suite that names a task none holds.

WHY no robot in a task: an episode is the same scene, instruction and starting state whichever arm runs it, so a
benchmark can build any arm in it; which arm, is the policy's.
WHY a version made of parts, and a digest: a task's episodes are the same only on the same engine, image and assets,
so its source's version goes up whenever one of its PARTS does - the versions its engine runs, the versions it was
checked on, the image the platform runs it in, its assets' revision - and `sha256` covers every field of its record
besides, so two runs can tell they ran the same task even where a version did not move.
WHY this package's files are the platform's: an episode run here and one run on GS's platform are the same episode -
the same ids, seeds, initial states and limits - so a score here and one there say the same thing.
WHY a name and an id: a task is named, chosen and reported by its name, which says what it asks and no source - an eval
runs tasks of several at once -, while its id is the key its records are kept by, which never changes.
WHY a source's file may say "listed": false: GS's platform keeps a benchmark out of its lists until it can run it, and
this package lists what the platform does - so `seq tasks ls` leaves its tasks out, and every suite with one of them;
a task, source or suite named is found all the same.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import AbstractSet, Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union

__all__ = ["CATALOG", "DESCRIPTION", "PARTS", "PATH_ENV", "Catalog", "Episode", "Suite", "Task", "TaskError",
           "add_commands", "catalog", "main", "report"]

# The tasks and suites this package carries: benchmarks/<name>.json and suites/<name>.json, as GS's platform has them.
CATALOG = Path(__file__).resolve().parent / "catalog"
# What a source's version is made of, each a key of its file's spec where the catalog gives it: the versions its engine
# runs (pip specifiers by package), the versions its episodes were checked on, the image GS's platform runs it in (a
# digest) and its assets' revision. Any of them changed, its version goes up.
PARTS = ("engine_versions", "tested_versions", "image", "asset_revision")
# A task's name, and the name a source's users call it by: lowercase words joined by single dashes.
NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
# Directories of your own tasks, os.pathsep apart, each holding benchmarks/*.json and suites/*.json as CATALOG does.
PATH_ENV = "SEQ_TASKS_PATH"

DESCRIPTION = ("The tasks an eval can run and the suites that gather them - each one's engine, episodes, time limit "
               "and description - read without any simulator installed.")


class TaskError(ValueError):
    """A task file the catalog cannot read, a task or suite it does not hold, or a task or source two files hold."""


@dataclass(frozen=True)
class Episode:
    """One episode as a record: the task it runs, by its id, and the state it starts from - one of the task's seeds, or
    one of its initial states. The same record starts the same episode wherever it runs."""

    task: str
    seed: Optional[int] = None
    initial_state: Optional[str] = None

    @property
    def id(self) -> str:
        """`<task>#<seed>`, or `<task>#<initial state>`, the task by its id."""
        return f"{self.task}#{self.seed if self.initial_state is None else self.initial_state}"


@dataclass(frozen=True)
class Task:
    """One task: a scene, its instruction, the states its episodes start from, its time limit (max_seconds on the
    robot's clock, or a step limit, step_lim) and how its success is judged - no robot in it. `name` is what it is
    called, its own in the whole catalog (its id where its file gives it none); `source` the benchmark it is of, as its
    users call it; `arms` how many arms it takes, 1 or 2 (none where its file says none): two arms run any task, one arm
    the tasks of one. `fields` is every field its file gives it, those its source alone has among them (success_ref,
    original_robot, original_cameras, assets, sim_real_agreement ...). `listed` is whether `seq tasks ls` lists it:
    false where its source's file says so."""

    id: str
    source: str
    version: int
    engine: str
    description: str
    max_seconds: Optional[float] = None
    step_lim: Optional[int] = None
    seeds: Tuple[int, ...] = ()
    initial_states: Tuple[str, ...] = ()
    success_kind: Optional[str] = None
    success_threshold: Optional[float] = None
    fields: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False, repr=False)
    # its source's version, part by part (PARTS), as its file's spec gives them: none where the catalog gives none yet
    parts: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False, repr=False)
    # its source's file's "listed" (default true): false keeps it out of the lists while it cannot run yet, as GS's
    # platform keeps its benchmark out of its own; not the task's record, so neither its equality nor its sha256
    listed: bool = field(default=True, compare=False)
    name: str = ""
    arms: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.name:
            object.__setattr__(self, "name", self.id)

    def episodes(self) -> List[Episode]:
        """Its episodes: one a seed - or one an initial state, for a task that starts from those."""
        if self.initial_states:
            return [Episode(self.id, initial_state=state) for state in self.initial_states]
        return [Episode(self.id, seed=seed) for seed in self.seeds]

    @property
    def sha256(self) -> str:
        """Its record's digest: its id, source, version and engine, every field its file gives it - its name among
        them - and its version's parts - any change to the task changes it, whether or not its version went up."""
        record = {"id": self.id, "source": self.source, "version": self.version, "engine": self.engine,
                  "fields": dict(self.fields), "parts": dict(self.parts)}
        # one spelling for one record: keys in order, no spaces
        return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def as_dict(self) -> Dict[str, Any]:
        """Its id, name, source, version, every field its file gives it, its version's parts and its digest: what
        `seq --json tasks show` prints."""
        return {"id": self.id, "name": self.name, "source": self.source, "version": self.version,
                **{k: v for k, v in self.fields.items() if k != "name"}, **self.parts, "sha256": self.sha256}


@dataclass(frozen=True)
class Suite:
    """Tasks scored together, in their order - its score, the mean of their success rates. `directions` names what
    each of its tasks asks for (pick-and-place, ...). `listed` is whether `seq tasks` lists it: not where its file says
    "listed": false, nor where one of its tasks is not listed."""

    name: str
    display_name: str
    version: str
    score: str
    task_ids: Tuple[str, ...]
    directions: Mapping[str, str] = field(default_factory=dict, compare=False, hash=False, repr=False)
    # its file's "listed", and false as well where one of its tasks is not listed (catalog()): a suite is scored on
    # every one of its tasks, so one that cannot run yet holds the whole suite back
    listed: bool = field(default=True, compare=False)

    def as_dict(self) -> Dict[str, Any]:
        """Its name, display name, version, score, task ids and directions, as `seq --json tasks ls --suite` prints."""
        return {"name": self.name, "display_name": self.display_name, "version": self.version, "score": self.score,
                "task_ids": list(self.task_ids), "directions": dict(self.directions)}


class Catalog:
    """Tasks and suites, read (catalog()): each task by its name and its id, each suite by its name, each source's
    display name - those not listed among them (Task.listed, Suite.listed), each found as any other. `renamed` is each
    source's key its users call otherwise, and what they call it."""

    def __init__(self, tasks: Mapping[str, Task], suites: Mapping[str, Suite], sources: Mapping[str, str],
                 renamed: Optional[Mapping[str, str]] = None) -> None:
        self._tasks, self._suites, self._sources = dict(tasks), dict(suites), dict(sources)
        self._named = {t.name: t for t in self._tasks.values()}
        self._renamed = dict(renamed or {})

    def tasks(self, *, suite: Optional[str] = None, source: Optional[str] = None,
              engine: Optional[str] = None) -> List[Task]:
        """Its tasks - a suite's in the suite's order, else source by source, each in its file's order - those of
        `source` or on `engine` alone where named."""
        if source is not None and source not in self._sources:
            if source in self._renamed:
                raise TaskError(f"no source {source} here: it is {self._renamed[source]} now")
            raise TaskError(_unknown("source", source, self._sources))
        chosen = [self._tasks[t] for t in self.suite(suite).task_ids] if suite else list(self._tasks.values())
        return [t for t in chosen if source in (None, t.source) and engine in (None, t.engine)]

    def task(self, name: str) -> Task:
        """The task of that name, or of that id; TaskError, with the names nearest it, where there is none."""
        found = self._named.get(name) or self._tasks.get(name)
        if found is None and name in self._renamed:
            raise TaskError(f"no task {name} here: it is a source, {self._renamed[name]} now")
        if found is None:
            raise TaskError(_unknown("task", name, self._named))
        return found

    def suites(self) -> List[Suite]:
        """Its suites, by name."""
        return [self._suites[name] for name in sorted(self._suites)]

    def suite(self, name: str) -> Suite:
        """The suite `name` names; TaskError, with the names it has, where none has it."""
        if name not in self._suites:
            raise TaskError(_unknown("suite", name, self._suites))
        return self._suites[name]

    def sources(self) -> Dict[str, str]:
        """{source: its display name}, by source: libero-long is LIBERO-Long."""
        return {name: self._sources[name] for name in sorted(self._sources)}


def catalog(include_path: Iterable[Union[str, os.PathLike]] = ()) -> Catalog:
    """sequence-ai's tasks and suites (CATALOG), then those of each directory of `include_path` and of SEQ_TASKS_PATH:
    the benchmarks/*.json and suites/*.json in each, written as this package's are. TaskError names a directory or file
    it cannot read, a task, a name or a source two files hold, and a suite that names a task none holds."""
    named = [CATALOG, *(Path(d) for d in include_path),
             *(Path(d) for d in os.environ.get(PATH_ENV, "").split(os.pathsep) if d)]
    dirs = list({d.resolve(): d for d in reversed(named)}.values())[::-1]     # each once, where it is first named
    tasks: Dict[str, Task] = {}
    sources: Dict[str, str] = {}
    renamed: Dict[str, str] = {}                # each source's key its users call otherwise -> what they call it
    held: Dict[str, Path] = {}                  # each task id and source, by key and by name -> the file that holds it
    names: Dict[str, str] = {}                  # each task's name -> its id
    suite_files: List[Path] = []
    for d in dirs:
        if not d.is_dir():
            raise TaskError(f"{d}: no directory of tasks here (benchmarks/*.json and suites/*.json in it)")
        for path in sorted((d / "benchmarks").glob("*.json")):
            key, name, display, read = _source(path)
            for k in {key: 0, name: 0, **read}:
                if k in held:
                    raise TaskError(f"{path}: {k} is held by {held[k]} already")
                held[k] = path
            for task in read.values():
                if task.name in names:
                    raise TaskError(f"{path}: task {task.id}: {task.name} is {names[task.name]}'s name already")
                names[task.name] = task.id
            sources[name] = display
            if name != key:
                renamed[key] = name
            tasks.update(read)
        suite_files += sorted((d / "suites").glob("*.json"))
    suites: Dict[str, Suite] = {}
    for path in suite_files:
        suite = _suite(path)
        missing = [t for t in suite.task_ids if t not in tasks]
        if missing:
            raise TaskError(f"{path}: suite {suite.name} names tasks no file holds: {', '.join(missing)}")
        # listed where its file says so and every one of its tasks is (Suite.listed)
        suite = replace(suite, listed=suite.listed and all(tasks[t].listed for t in suite.task_ids))
        if suite.name in suites:
            raise TaskError(f"{path}: suite {suite.name} is held by another file already")
        suites[suite.name] = suite
    return Catalog(tasks, suites, sources, renamed)


def _read(path: Path, kind: str) -> Tuple[str, str, str, dict, bool]:
    """A file's name, the name its users call what it holds by, display name, spec and whether it is listed, as one of
    `kind` ("benchmark", "suite") holds them."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TaskError(f"{path}: not read - {exc}") from None
    if not isinstance(doc, dict) or doc.get("kind") != kind or not isinstance(doc.get("spec"), dict):
        raise TaskError(f'{path}: not a {kind} file - one is {{"name", "kind": "{kind}", "display_name", "spec"}}')
    if doc.get("name") != path.stem:
        raise TaskError(f"{path}: its name is {doc.get('name')!r}, and a file is named for what it holds: "
                        f"{doc.get('name')}.json")
    # "listed" absent is listed; anything but true or false refused, so a "no" never lists what it meant to keep out
    if not isinstance(doc.get("listed", True), bool):
        raise TaskError(f"{path}: listed is true or false (false: in no list seq tasks prints)")
    called = doc.get("public_name", doc["name"])
    if not isinstance(called, str) or (called != doc["name"] and not NAME.fullmatch(called)):
        raise TaskError(f"{path}: public_name is the name its users call it by, lowercase words joined by single "
                        f"dashes, not {called!r}")
    return doc["name"], called, str(doc.get("display_name") or called), doc["spec"], doc.get("listed", True)


def _source(path: Path) -> Tuple[str, str, str, Dict[str, Task]]:
    key, name, display, spec, listed = _read(path, "benchmark")
    version, engine, rows = spec.get("version"), spec.get("engine"), spec.get("tasks")
    if not isinstance(version, int) or isinstance(version, bool) or not isinstance(rows, dict) or not rows:
        raise TaskError(f"{path}: its spec has no version (a whole number) or no tasks ({{task id: its fields}})")
    parts = {key: spec[key] for key in PARTS if spec.get(key) is not None}     # the source's, each of its tasks'
    read: Dict[str, Task] = {}
    for task_id, row in rows.items():
        def bad(why: str, task_id: str = task_id) -> TaskError:
            return TaskError(f"{path}: task {task_id}: {why}")
        if not isinstance(row, dict) or not str(task_id).startswith(f"{key}/") or task_id == f"{key}/":
            raise bad(f"a task is its id - {key}/<slug> - and its fields")
        called = row.get("name")
        if called is not None and not (isinstance(called, str) and NAME.fullmatch(called)):
            raise bad(f"its name is lowercase words joined by single dashes, not {called!r}")
        arms = row.get("arms")
        if arms is not None and (type(arms) is not int or arms not in (1, 2)):
            raise bad(f"its arms are 1 or 2, how many it takes, not {arms!r}")
        if not isinstance(row.get("description"), str) or not row["description"].strip():
            raise bad("no description")
        seeds, states = row.get("seeds") or [], row.get("initial_states") or []
        if not (all(isinstance(s, int) and not isinstance(s, bool) for s in seeds)
                and all(isinstance(s, str) for s in states) and (seeds or states)):
            raise bad("its episodes start from its seeds (whole numbers) or its initial states (names): it has none")
        limit, steps = row.get("max_seconds"), row.get("step_lim")
        if not ((isinstance(limit, (int, float)) and not isinstance(limit, bool) and limit > 0)
                or (isinstance(steps, int) and not isinstance(steps, bool) and steps > 0)):
            raise bad("no time limit: max_seconds (seconds on the robot's clock) or step_lim (steps), above 0")
        read[task_id] = Task(id=task_id, source=name, version=version, engine=str(row.get("engine") or engine),
                             description=row["description"],
                             max_seconds=float(limit) if isinstance(limit, (int, float)) else None,
                             step_lim=steps if isinstance(steps, int) else None, seeds=tuple(seeds),
                             initial_states=tuple(states), success_kind=row.get("success_kind"),
                             success_threshold=row.get("success_threshold"), fields=dict(row), parts=parts,
                             listed=listed, name=called or task_id, arms=arms)
    return key, name, display, read


def _suite(path: Path) -> Suite:
    name, _, display, spec, listed = _read(path, "suite")
    ids, directions = spec.get("task_ids"), spec.get("directions") or {}
    if not (isinstance(ids, list) and ids and all(isinstance(t, str) for t in ids) and isinstance(directions, dict)):
        raise TaskError(f"{path}: a suite's spec holds task_ids, the tasks it scores in their order")
    return Suite(name=name, display_name=display, version=str(spec.get("version") or ""),
                 score=str(spec.get("score") or "mean of task success rates"), task_ids=tuple(ids),
                 directions=dict(directions), listed=listed)


def _unknown(what: str, name: str, held: Mapping[str, Any]) -> str:
    near = difflib.get_close_matches(name, list(held), n=3, cutoff=0.5)
    return (f"no {what} {name} here" + (f": {', '.join(near)}?" if near else f" (seq tasks ls lists every {what})"))


# -- seq tasks ------------------------------------------------------------------------------------------------------

def add_commands(sub: Any) -> None:
    """`ls` and `show`, on `seq tasks` and on python -m sequence_ai.eval.tasks: `sub` is the subparsers they go on."""
    ls = sub.add_parser("ls", help="every task, or a suite's: its name, engine, time limit, episodes and description",
                        description="Every task an eval can run - a suite's in its order with --suite - by its name, "
                                    "each with its source, its engine, its time limit on the robot's clock, its "
                                    "episodes and its description.")
    ls.add_argument("--suite", metavar="NAME", help="a suite's tasks, in its order")
    ls.add_argument("--source", metavar="NAME", help="one source's tasks (robodojo, robotwin, polaris, ...)")
    ls.add_argument("--engine", metavar="NAME", help="the tasks one engine runs (mujoco, sapien, isaac)")
    show = sub.add_parser("show", help="one task: every field it has, and the suites it is in",
                          description="One task: its description, the states its episodes start from, its time limit, "
                                      "how its success is judged, every other field its source gives it, and the "
                                      "suites it is in.")
    show.add_argument("task", metavar="TASK", help="its name, as `seq tasks ls` lists it")
    for p in (ls, show):
        p.add_argument("--include", action="append", default=[], metavar="DIR",
                       help=f"a directory of your own tasks as well, benchmarks/*.json and suites/*.json in it "
                            f"(repeatable; {PATH_ENV} names more, {os.pathsep!r} apart)")


def report(args: argparse.Namespace, available: Optional[AbstractSet[str]] = None) -> int:
    """`seq tasks ls` or `seq tasks show`, printed - as JSON with seq's --json - and its exit status: 0, or 1 with what
    it could not read or find said. `available`, where given, is the task ids GS's platform runs now: `ls` marks each
    of them (on_platform in JSON), and says nothing of the platform without it. A task, source or suite not listed is in
    neither's lists - `ls`'s rows with no source and no suite named, `show`'s suites - and found by its name."""
    try:
        every = catalog(args.include)
        if args.tasks_cmd == "show":
            task = every.task(args.task)
            suites = [s.name for s in every.suites() if s.listed and task.id in s.task_ids]
            print(json.dumps({**task.as_dict(), "suites": suites}, indent=2) if getattr(args, "json", False)
                  else _shown(task, every.sources().get(task.source, task.source), suites))
            return 0
        chosen = every.tasks(suite=args.suite, source=args.source, engine=args.engine)
        if not (args.suite or args.source):       # the lists: the listed alone; a source or suite named, all it holds
            chosen = [t for t in chosen if t.listed]
        suite = every.suite(args.suite) if args.suite else None
    except TaskError as exc:
        print(f"seq tasks: {exc}", file=sys.stderr)
        return 1
    if getattr(args, "json", False):
        rows = [{**t.as_dict(), **({} if available is None else {"on_platform": t.id in available})} for t in chosen]
        print(json.dumps({**({"suite": suite.as_dict()} if suite else {}), "tasks": rows}, indent=2))
        return 0
    print(_listed(chosen, suite, available))
    return 0


def main(argv: Optional[List[str]] = None) -> None:
    """python -m sequence_ai.eval.tasks, which `seq tasks` is too: the module's docstring."""
    ap = argparse.ArgumentParser(prog="python -m sequence_ai.eval.tasks", description=DESCRIPTION)
    ap.add_argument("--json", action="store_true", help="print what it read as JSON, for scripts")
    add_commands(ap.add_subparsers(dest="tasks_cmd", metavar="<command>", required=True))
    raise SystemExit(report(ap.parse_args(argv)))


def _count(n: int, what: str) -> str:
    return f"{n} {what}" + ("" if n == 1 else "s")


def _limit(task: Task) -> str:
    return f"{task.max_seconds:g} s" if task.max_seconds is not None else f"{task.step_lim} steps"


def _episodes(task: Task, states: str = "initial states") -> str:
    n = len(task.initial_states) or len(task.seeds)
    return f"{n} {states if task.initial_states else 'seeds'}" if n != 1 else \
        f"1 {states[:-1] if task.initial_states else 'seed'}"


def _listed(tasks: List[Task], suite: Optional[Suite], available: Optional[AbstractSet[str]] = None) -> str:
    """The tasks a row each - name, source where they are of several, how many arms it takes where any says it, engine,
    time limit, episodes, description - under one line saying what they are; with `available`, a * before each the
    platform runs now."""
    sources = sorted({t.source for t in tasks})
    head = (f"{suite.display_name} ({suite.name} {suite.version}): {len(tasks)} tasks, its score the {suite.score}"
            if suite else f"{_count(len(tasks), 'task')} from {_count(len(sources), 'source')}"
            + (f": {', '.join(sources)}" if 0 < len(sources) <= 3 else ""))   # none: no ": " left hanging
    if available is not None:
        head += f"; the {sum(t.id in available for t in tasks)} marked * run on GS's platform now"
    if not tasks:
        return head

    def name(t: Task) -> str:
        return t.name if available is None else ("* " if t.id in available else "  ") + t.name

    of = [] if len(sources) == 1 else ["SOURCE"]
    said = ["ARMS"] if any(t.arms for t in tasks) else []
    titles = ("TASK" if available is None else "  TASK", *of, *said, "ENGINE", "LIMIT", "EPISODES", "DESCRIPTION")
    rows = [(name(t), *([t.source] if of else []), *([str(t.arms or "-")] if said else []), t.engine, _limit(t),
             _episodes(t, "states"), t.description) for t in tasks]
    widths = [max(len(r[i]) for r in [*rows, titles]) for i in range(len(titles) - 1)]
    room = max(40, shutil.get_terminal_size((120, 24)).columns - sum(widths) - 2 - 2 * len(widths))

    def line(cells: Tuple[str, ...]) -> str:
        said = cells[-1] if len(cells[-1]) <= room else cells[-1][:room - 3].rstrip() + "..."
        return "  " + "  ".join(c.ljust(w) for c, w in zip(cells, widths)) + "  " + said

    return "\n".join([head, "", line(titles), *map(line, rows)])


def _spans(seeds: Tuple[int, ...]) -> str:
    """0-49, or 0-9, 20-29: the seeds as runs."""
    runs: List[List[int]] = []
    for s in seeds:
        if runs and s == runs[-1][1] + 1:
            runs[-1][1] = s
        else:
            runs.append([s, s])
    return ", ".join(f"{a}-{b}" if b > a else str(a) for a, b in runs)


def _shown(task: Task, source: str, suites: List[str]) -> str:
    """One task's fields, a line each, under its name and description."""
    more = ", ..." if len(task.initial_states) > 6 else ""
    starts = (f"{_episodes(task)}: {', '.join(task.initial_states[:6])}{more}" if task.initial_states
              else f"{_episodes(task)}: {_spans(task.seeds)}")
    limit = (f"{task.max_seconds:g} s on the robot's clock" if task.max_seconds is not None
             else f"{task.step_lim} steps")
    success = task.success_kind or "-"
    if task.success_threshold is not None:
        success += f" (at least {task.success_threshold:g})"
    if task.fields.get("success_ref"):
        success += f": {task.fields['success_ref']}"
    rows = [("episodes", starts), ("time limit", limit), ("success", success)]
    shown = {"name", "description", "engine", "max_seconds", "step_lim", "seeds", "initial_states", "success_kind",
             "success_threshold", "success_ref"}
    for key, value in task.fields.items():
        if key not in shown:
            rows.append((key.replace("_", " "), ", ".join(map(str, value)) if isinstance(value, list) else str(value)))
    for key, value in task.parts.items():          # its version's parts: a package's versions as `name spec`
        said = ", ".join(f"{k} {v}" for k, v in value.items()) if isinstance(value, dict) else str(value)
        rows.append((key.replace("_", " "), said))
    rows.append(("sha256", task.sha256))
    rows.append(("suites", ", ".join(suites) or "none"))
    width = max(len(k) for k, _ in rows)
    return "\n".join([f"{task.name} - {source} v{task.version}, on {task.engine}", f"  {task.description}", "",
                      *(f"  {k.ljust(width)}  {v}" for k, v in rows)])


if __name__ == "__main__":
    main()
