# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
sequence_ai.eval.tasks: the tasks an eval can run and the suites that gather them, read from files with no simulator -
every task of the package's catalog with its name, its episodes and its time limit, each name its own in the whole
catalog, a source called what its file says its users call it, a suite of tasks the catalog holds, a directory of your
own beside them, and a file it cannot read, a task or name held twice or a suite naming a task none holds, refused
naming it - and `seq tasks ls` / `seq tasks show`, the same as python -m sequence_ai.eval.tasks, which say each task by
its name; a source whose file says "listed": false, and a suite with one of its tasks, in no list they print and found
by name.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from sequence_ai.eval import tasks

# `seq tasks` and the lists it prints go through seq, which needs sequence-base: the Python 3.9 leg installs the
# robot's side alone
pytest.importorskip("sequence_base")

ROOT = Path(__file__).resolve().parents[2]


def _held(kind: str) -> dict:
    """{name: its document} of the package's own files of `kind` (benchmarks, suites)."""
    return {p.stem: json.loads(p.read_text()) for p in (tasks.CATALOG / kind).glob("*.json")}


def test_the_catalog_holds_each_source_s_tasks_each_with_its_episodes_and_its_time_limit():
    every, sources = tasks.catalog(), _held("benchmarks")
    assert len(every.tasks()) == sum(len(d["spec"]["tasks"]) for d in sources.values()) > 0
    assert every.sources() == {name: shown for name, shown in sorted(
        (d.get("public_name") or key, d.get("display_name") or d.get("public_name") or key)
        for key, d in sources.items())}
    for task in every.tasks():
        assert task.id.partition("/")[0] in sources and task.description and task.episodes()
        assert task.max_seconds or task.step_lim
    libero = every.task("soup-and-tomato-sauce-in-basket")
    assert (libero.engine, libero.max_seconds, libero.seeds[:3], libero.version) == ("mujoco", 52.0, (0, 1, 2), 1)
    assert libero.episodes()[7] == tasks.Episode(libero.id, seed=7) and libero.episodes()[7].id == f"{libero.id}#7"
    isaac = every.tasks(engine="isaac")
    assert isaac and {t.engine for t in isaac} == {"isaac"} and every.tasks(source="polaris", engine="mujoco") == []


# the five benchmarks an eval is offered: every task of them has a name
NAMED = ("libero-goal", "libero-long", "libero-object", "libero-spatial", "robodojo")


def test_each_task_has_a_name_of_its_own_in_the_whole_catalog_and_is_found_by_it():
    """Each task has a name - lowercase words joined by single dashes, no benchmark's before it - or, where its file
    gives it none, its id; every task of the five benchmarks an eval is offered has one, no two tasks share one, and a
    task is found by its name, and by its id too (what a kept eval's request says)."""
    every = tasks.catalog()
    names = [t.name for t in every.tasks()]
    assert len(set(names)) == len(names)
    for task in every.tasks():
        assert every.task(task.name) == every.task(task.id) == task
        if task.source in NAMED:
            assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", task.name) and task.name == task.fields["name"], task
    assert {t.source for t in every.tasks() if t.name != t.id} == set(NAMED)
    stove = every.task("turn-on-stove")
    assert (stove.source, stove.description) == ("libero-goal", "turn on the stove")
    assert every.task("stack-blocks").source == "robodojo"


def test_a_source_is_called_what_its_users_call_it_and_its_old_name_says_so():
    """libero-10's file says its users call it libero-long: the source is libero-long, LIBERO-Long, wherever it is
    said or named, and libero-10 is no source any more, refused saying what it is called now."""
    every = tasks.catalog()
    long = every.tasks(source="libero-long")
    assert len(long) == 10 and {t.source for t in long} == {"libero-long"}
    assert every.sources()["libero-long"] == "LIBERO-Long" and "libero-10" not in every.sources()
    with pytest.raises(tasks.TaskError, match="^no source libero-10 here: it is libero-long now$"):
        every.tasks(source="libero-10")
    with pytest.raises(tasks.TaskError, match="^no task libero-10 here: it is a source, libero-long now$"):
        every.task("libero-10")                                # as a local eval's --task libero-10 names it


def test_a_task_none_has_says_the_names_nearest_it():
    every = tasks.catalog()
    with pytest.raises(tasks.TaskError, match=r"^no task turn-on-stov here: turn-on-stove(, [a-z0-9-]+)*\?$"):
        every.task("turn-on-stov")


def test_what_the_platform_alone_needs_of_a_task_is_not_in_this_packages_files():
    """The name a task has inside the platform's image of its benchmark, and the template that image is built from, are
    how the platform runs it, and in no file here."""
    for doc in _held("benchmarks").values():
        for task_id, row in doc["spec"]["tasks"].items():
            assert "container_task" not in row and "GS template" not in json.dumps(row), task_id


def test_a_suite_is_tasks_the_catalog_holds_in_its_order():
    every = tasks.catalog()
    for name, doc in _held("suites").items():
        suite = every.suite(name)
        assert [t.id for t in every.tasks(suite=name)] == list(suite.task_ids) == doc["spec"]["task_ids"]
    general = every.suite("gs-general")
    assert general.display_name == "GS-General" and set(general.directions) == set(general.task_ids)


def test_the_catalog_is_read_with_no_simulator_imported():
    code = ("import sys; from sequence_ai.eval import tasks; tasks.catalog().tasks(); print(sorted(m for m in "
            "sys.modules if m.split('.')[0] in {'mujoco', 'sapien', 'isaacsim', 'isaaclab', 'omni', 'robosuite', "
            "'libero', 'mani_skill', 'torch', 'jax', 'numpy'}))")
    path = os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                         env={**os.environ, "PYTHONPATH": path})
    assert run.returncode == 0 and run.stdout.strip() == "[]", run.stdout + run.stderr


def _own(tmp_path: Path, tasks_of: dict, suite: list | None = None) -> Path:
    """A directory of one's own: reach_user's tasks, and a suite of `suite`'s tasks."""
    (tmp_path / "benchmarks").mkdir(exist_ok=True)
    (tmp_path / "benchmarks" / "reach_user.json").write_text(json.dumps(
        {"name": "reach_user", "kind": "benchmark", "display_name": "Reach", "spec": {"engine": "mujoco", "version": 2,
                                                                                       "tasks": tasks_of}}))
    if suite is not None:
        (tmp_path / "suites").mkdir(exist_ok=True)
        (tmp_path / "suites" / "mine_user.json").write_text(json.dumps(
            {"name": "mine_user", "kind": "suite", "display_name": "Mine",
             "spec": {"version": "v1", "task_ids": suite}}))
    return tmp_path


RED = {"reach_user/red_cube": {"description": "reach the red cube", "max_seconds": 10, "seeds": [0, 1, 2],
                               "success_kind": "binary"}}
# the same with a name, and one that starts from initial states
NAMED_RED = {"reach_user/red_cube": {**RED["reach_user/red_cube"], "name": "reach-red-cube"}}
POSES = {"reach_user/poses": {"description": "reach from each pose", "max_seconds": 10, "success_threshold": 1.0,
                              "initial_states": ["pose_000", "pose_001"]}}


def test_a_task_says_how_many_arms_it_takes_and_the_lists_say_it(tmp_path, monkeypatch, capsys):
    """A task's file may say how many arms it takes, 1 or 2 (`arms`): Task.arms, a column of `seq tasks ls` where any of
    its tasks says it - a dash where one does not -, a line of `seq tasks show`, and its --json; anything else
    refused."""
    from seq import cli

    both = {"reach_user/fold": {**RED["reach_user/red_cube"], "name": "fold-user", "arms": 2},
            "reach_user/reach": {**RED["reach_user/red_cube"], "name": "reach-user", "arms": 1},
            "reach_user/other": {**RED["reach_user/red_cube"], "name": "other-user"}}
    own = _own(tmp_path, both)
    every = tasks.catalog([own])
    assert [every.task(t).arms for t in ("fold-user", "reach-user", "other-user")] == [2, 1, None]
    monkeypatch.setenv("COLUMNS", "120")
    assert cli.main(["tasks", "ls", "--source", "reach_user", "--include", str(own)]) == 0
    rows = [line.split() for line in capsys.readouterr().out.splitlines()[2:]]
    assert rows[0][:5] == ["TASK", "ARMS", "ENGINE", "LIMIT", "EPISODES"]
    assert [r[:2] for r in rows[1:]] == [["fold-user", "2"], ["reach-user", "1"], ["other-user", "-"]]
    assert cli.main(["tasks", "show", "fold-user", "--include", str(own)]) == 0
    assert any(line.split() == ["arms", "2"] for line in capsys.readouterr().out.splitlines())
    assert cli.main(["--json", "tasks", "show", "fold-user", "--include", str(own)]) == 0
    assert json.loads(capsys.readouterr().out)["arms"] == 2
    _own(tmp_path, {"reach_user/blue": {"description": "reach blue", "max_seconds": 5, "seeds": [0]}})
    assert cli.main(["tasks", "ls", "--source", "reach_user", "--include", str(own)]) == 0
    assert "ARMS" not in capsys.readouterr().out                  # none of its tasks says it
    for wrong in (0, 3, "2", True, 1.0):
        _own(tmp_path, {"reach_user/fold": {**RED["reach_user/red_cube"], "arms": wrong}})
        with pytest.raises(tasks.TaskError, match="task reach_user/fold: its arms are 1 or 2, how many it takes, not "):
            tasks.catalog([own])


def test_a_task_of_your_own_is_found_by_its_name_and_one_that_starts_from_states_has_an_episode_each(tmp_path):
    every = tasks.catalog([_own(tmp_path, {**NAMED_RED, **POSES})])
    red = every.task("reach-red-cube")
    assert (red.id, red.name, red.source) == ("reach_user/red_cube", "reach-red-cube", "reach_user")
    assert red.as_dict()["name"] == "reach-red-cube" and red.as_dict()["id"] == "reach_user/red_cube"
    poses = every.task("reach_user/poses")                      # no name in its file: its id is its name
    assert poses.name == poses.id and poses.success_threshold == 1.0
    assert [e.id for e in poses.episodes()] == ["reach_user/poses#pose_000", "reach_user/poses#pose_001"]


def test_a_directory_of_your_own_adds_its_tasks_and_suites_by_include_path_or_its_variable(tmp_path, monkeypatch):
    own = _own(tmp_path, RED, suite=["reach_user/red_cube", "libero-10/0"])      # a suite names its tasks by their ids
    every = tasks.catalog([own])
    red = every.task("reach_user/red_cube")
    assert (red.source, red.version, red.max_seconds, [e.id for e in red.episodes()]) == (
        "reach_user", 2, 10.0, ["reach_user/red_cube#0", "reach_user/red_cube#1", "reach_user/red_cube#2"])
    assert [t.id for t in every.tasks(suite="mine_user")] == ["reach_user/red_cube", "libero-10/0"]
    monkeypatch.setenv(tasks.PATH_ENV, str(own))
    assert tasks.catalog().task("reach_user/red_cube") == red
    assert tasks.catalog([own]).tasks() == tasks.catalog().tasks()        # one directory named twice is read once


@pytest.mark.parametrize("change, said", [
    (lambda own: (own / "benchmarks" / "libero-10.json").write_text((tasks.CATALOG / "benchmarks"
                                                                      / "libero-10.json").read_text()),
     "libero-10 is held by"),
    (lambda own: (own / "benchmarks" / "reach_user.json").write_text("{not json"), "reach_user.json: not read"),
    (lambda own: (own / "benchmarks" / "other_user.json").write_text(json.dumps(
        {"name": "reach_user", "kind": "benchmark", "spec": {"version": 1, "tasks": RED}})),
     "a file is named for what it holds"),
    (lambda own: _own(own, {"reach_user/blue": {"description": "reach blue", "max_seconds": 5}}),
     "task reach_user/blue: its episodes start from its seeds"),
    (lambda own: _own(own, {"reach_user/blue": {"description": "reach blue", "seeds": [0]}}),
     "task reach_user/blue: no time limit"),
    (lambda own: _own(own, {"blue": {"description": "reach blue", "seeds": [0], "max_seconds": 5}}),
     "task blue: a task is its id - reach_user/<slug>"),
    (lambda own: _own(own, RED, suite=["reach_user/red_cube", "reach_user/green_user"]),
     "names tasks no file holds: reach_user/green_user"),
    (lambda own: _own(own, {"reach_user/blue": {**RED["reach_user/red_cube"], "name": "turn-on-stove"}}),
     "task reach_user/blue: turn-on-stove is libero-goal/7's name already"),
    (lambda own: _own(own, {**NAMED_RED, "reach_user/blue": {**RED["reach_user/red_cube"], "name": "reach-red-cube"}}),
     "task reach_user/blue: reach-red-cube is reach_user/red_cube's name already"),
    (lambda own: _own(own, {"reach_user/blue": {**RED["reach_user/red_cube"], "name": "Reach Blue"}}),
     "task reach_user/blue: its name is lowercase words joined by single dashes, not 'Reach Blue'"),
    (lambda own: (own / "benchmarks" / "reach_user.json").write_text(json.dumps(
        {"name": "reach_user", "kind": "benchmark", "public_name": "libero-long",
         "spec": {"engine": "mujoco", "version": 1, "tasks": RED}})), "libero-long is held by"),
    (lambda own: (own / "benchmarks" / "reach_user.json").write_text(json.dumps(
        {"name": "reach_user", "kind": "benchmark", "public_name": 7,
         "spec": {"engine": "mujoco", "version": 1, "tasks": RED}})), "public_name is the name its users call it by"),
])
def test_a_file_it_cannot_read_a_task_held_twice_or_a_suite_naming_none_is_refused_naming_it(tmp_path, change, said):
    own = _own(tmp_path, RED)
    change(own)
    with pytest.raises(tasks.TaskError, match=said.replace("(", r"\(").replace(")", r"\)")):
        tasks.catalog([own])
    with pytest.raises(tasks.TaskError, match="no directory of tasks"):
        tasks.catalog([tmp_path / "nowhere"])


def test_seq_tasks_is_python_m_sequence_ai_eval_tasks_and_seq_help_lists_it(capsys, monkeypatch):
    from seq import cli

    monkeypatch.setenv("COLUMNS", "120")
    for argv in (["ls", "--suite", "gs-general"], ["show", "stack-blocks"], ["ls", "--source", "robotwin"]):
        with pytest.raises(SystemExit) as ended:
            tasks.main(argv)
        by_module = capsys.readouterr().out
        assert cli.main(["tasks", *argv]) == ended.value.code == 0
        assert capsys.readouterr().out == by_module
    listed = by_module.splitlines()
    assert listed[0].startswith("50 tasks from 1 source: robotwin") and listed[2].split()[:5] == [
        "TASK", "ARMS", "ENGINE", "LIMIT", "EPISODES"] and len(listed) == 3 + 50
    assert {row.split()[1] for row in listed[3:]} == {"2"}                   # RoboTwin's tasks take two arms
    # the open package's own overview, whatever this machine has installed: both doors sequence-cloud comes in by
    # emptied, as test_open_package.py reads it - with sequence-cloud, `seq --help` is its overview in this one's place
    from seq import cli_parser
    from sequence_ai._core import plugins

    monkeypatch.setattr(plugins, "loaded", lambda group: ())
    monkeypatch.setattr(cli_parser, "loaded", lambda group: ())
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "\n  tasks ls | show           the tasks an eval can run" in capsys.readouterr().out


def test_seq_json_tasks_prints_what_it_read_and_a_task_none_holds_ends_1_naming_the_nearest(capsys):
    from seq import cli

    assert cli.main(["--json", "tasks", "ls", "--suite", "gs-general"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["suite"]["name"] == "gs-general" and [t["id"] for t in listed["tasks"]] == listed["suite"]["task_ids"]
    assert cli.main(["--json", "tasks", "show", "fold-clothes"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert (shown["id"], shown["name"], shown["source"], shown["engine"], shown["suites"]) == (
        "robodojo/fold_clothes", "fold-clothes", "robodojo", "isaac", ["gs-general"])
    assert cli.main(["tasks", "show", "turn-on-stov"]) == 1
    assert capsys.readouterr().err.startswith("seq tasks: no task turn-on-stov here: turn-on-stove")


def test_seq_tasks_says_each_task_by_its_name_and_the_source_it_is_of(capsys, monkeypatch):
    """`seq tasks ls` gives each task by its name, with the source it is of beside it where it lists several, and
    `seq tasks show` a task by its name: no id of a task that has a name is in either. --json has both."""
    from seq import cli

    monkeypatch.setenv("COLUMNS", "120")
    assert cli.main(["tasks", "ls", "--source", "libero-long"]) == 0
    said = capsys.readouterr().out
    rows = said.splitlines()
    assert rows[0] == "10 tasks from 1 source: libero-long" and rows[2].split()[:5] == [
        "TASK", "ARMS", "ENGINE", "LIMIT", "EPISODES"]
    assert rows[3].split()[0] == "soup-and-tomato-sauce-in-basket" and "libero-10" not in said
    assert cli.main(["tasks", "ls", "--engine", "isaac"]) == 0
    said = capsys.readouterr().out
    assert said.splitlines()[2].split()[:6] == ["TASK", "SOURCE", "ARMS", "ENGINE", "LIMIT", "EPISODES"]
    assert any(line.split()[:3] == ["stack-blocks", "robodojo", "2"] for line in said.splitlines())
    assert cli.main(["tasks", "show", "soup-and-tomato-sauce-in-basket"]) == 0
    said = capsys.readouterr().out
    assert said.splitlines()[0] == "soup-and-tomato-sauce-in-basket - LIBERO-Long v1, on mujoco"
    assert "libero-10" not in said and "libero_10" not in said
    assert cli.main(["--json", "tasks", "ls", "--source", "libero-long"]) == 0
    first = json.loads(capsys.readouterr().out)["tasks"][0]
    assert (first["id"], first["name"], first["source"]) == ("libero-10/0", "soup-and-tomato-sauce-in-basket",
                                                             "libero-long")
    assert cli.main(["tasks", "ls", "--source", "libero-10"]) == 1
    assert capsys.readouterr().err == "seq tasks: no source libero-10 here: it is libero-long now\n"


# The sources GS's platform keeps out of its lists while their tasks cannot run yet, each file saying "listed": false as
# the platform's own catalogue does
HIDDEN = {"libero-90"}


def test_a_source_not_listed_and_a_suite_with_one_of_its_tasks_are_in_no_list_seq_tasks_prints(capsys, monkeypatch):
    from seq import cli

    assert {name for name, d in _held("benchmarks").items() if d.get("listed") is False} == HIDDEN
    every = tasks.catalog()
    assert {t.source for t in every.tasks() if not t.listed} == HIDDEN
    assert [s.name for s in every.suites() if not s.listed] == []
    shown = [t for t in every.tasks() if t.source not in HIDDEN]
    monkeypatch.setenv("COLUMNS", "120")
    assert cli.main(["tasks", "ls"]) == 0
    rows = capsys.readouterr().out.splitlines()
    assert rows[0] == f"{len(shown)} tasks from 7 sources"
    assert [r.split()[0] for r in rows[3:]] == [t.name for t in shown]
    assert cli.main(["--json", "tasks", "ls"]) == 0
    assert [t["id"] for t in json.loads(capsys.readouterr().out)["tasks"]] == [t.id for t in shown]


def test_each_task_says_how_many_arms_it_takes_and_no_benchmark_taken_off_the_platform_is_carried():
    """Each task of the catalog says how many arms it takes, as the platform's catalogue does: RoboDojo's and RoboTwin's
    two, every other source's one. robosuite, RoboCasa and ManiSkill3, taken off the platform, are no source of it."""
    every = tasks.catalog()
    assert {(t.source, t.arms) for t in every.tasks()} == {
        ("libero-90", 1), ("libero-goal", 1), ("libero-long", 1), ("libero-object", 1), ("libero-spatial", 1),
        ("polaris", 1), ("robodojo", 2), ("robotwin", 2)}
    assert not {"robosuite", "robocasa", "maniskill3"} & set(_held("benchmarks"))


def test_a_source_not_listed_is_found_by_its_name():
    every = tasks.catalog()
    assert len(every.tasks(source="libero-90")) == 90 and every.tasks(source="libero-90")[0].listed is False
    assert every.task("turn-on-stove").listed is True


def test_a_directory_of_your_own_lists_by_the_same_rule(tmp_path):
    own = _own(tmp_path, RED, suite=["libero-10/0", "reach_user/red_cube"])
    doc = json.loads((own / "benchmarks" / "reach_user.json").read_text())
    (own / "benchmarks" / "reach_user.json").write_text(json.dumps({**doc, "listed": False}))
    every = tasks.catalog([own])
    # one task not listed, and a suite with it is not
    assert every.task("reach_user/red_cube").listed is False and every.suite("mine_user").listed is False
    (own / "benchmarks" / "reach_user.json").write_text(json.dumps(doc))
    (own / "suites" / "only_user.json").write_text(json.dumps(
        {"name": "only_user", "kind": "suite", "display_name": "Only", "listed": False,
         "spec": {"version": "v1", "task_ids": ["reach_user/red_cube"]}}))
    every = tasks.catalog([own])
    assert every.suite("mine_user").listed is True and every.suite("only_user").listed is False
    (own / "benchmarks" / "reach_user.json").write_text(json.dumps({**doc, "listed": "no"}))
    with pytest.raises(tasks.TaskError, match=r"reach_user\.json: listed is true or false"):
        tasks.catalog([own])


def test_the_helps_name_the_benchmarks_the_platform_opens_and_none_that_is_gone(capsys):
    """`seq tasks`'s helps name RoboDojo, RoboTwin and PolaRiS where they give an example: no benchmark the platform
    took down, nor one it put away."""
    said = ""
    for argv in (["ls", "--help"], ["show", "--help"]):
        with pytest.raises(SystemExit):
            tasks.main(argv)
        said += capsys.readouterr().out
    assert "robodojo, robotwin, polaris" in said
    head = tasks.__doc__.split("In one sentence")[0]
    assert not re.search(r"libero|robosuite|robocasa|maniskill|vlabench", said + head, re.IGNORECASE)
