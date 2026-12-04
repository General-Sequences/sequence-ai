# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
sequence_ai.eval.local, `seq eval run ... --local`: --task names tasks by their names, sources and suites, --benchmark
every task of one source, and a name that is none is refused; --param takes the latency and the time limit alone, and
--arm the arm the engine runs, which the policy reads from each episode's first frame - read by its id once, an eval of
none reading nothing, and one that cannot be read stopping the eval before any episode; the queue holds an eval's
episodes once, runs what is left - an episode that ended in an error again - and refuses another eval's; the report is
the platform's - each metric's mean over the episodes that ended without an error, and each task's, every task by its
name; and an eval run to its end, stopped half way and run again, runs each episode once and reports them all.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import threading
import time
from dataclasses import replace

import pytest

from sequence_ai.eval import engines, local, tasks
from sequence_ai.eval.tasks import Episode, Task, TaskError
from tests.eval.test_runner import Line, RulePolicy

# an eval's run and its report go through seq, which needs sequence-base: the Python 3.9 leg installs the robot's side
# alone
pytest.importorskip("sequence_base")


def _catalog() -> tasks.Catalog:
    """Two tasks of a point that moves (tests.eval.test_runner's Line): reach-near, seeds 0 and 3; reach-far, seed 6."""
    near = Task(id="line/near", source="line", version=1, engine="toy", description="reach 10 from near",
                max_seconds=100.0, seeds=(0, 3), name="reach-near")
    far = Task(id="line/far", source="line", version=1, engine="toy", description="reach 10 from far",
               max_seconds=100.0, seeds=(6,), name="reach-far")
    both = tasks.Suite(name="line-all", display_name="Line", version="1", score="mean",
                       task_ids=("line/far", "line/near"))
    return tasks.Catalog({t.id: t for t in (near, far)}, {"line-all": both}, {"line": "Line"})


def test_task_names_tasks_by_their_names_sources_and_suites_each_once_in_its_order():
    catalog = _catalog()
    assert [t.name for t in local.tasks_of(catalog, "reach-far")] == ["reach-far"]
    assert [t.name for t in local.tasks_of(catalog, "line")] == ["reach-near", "reach-far"]
    assert [t.name for t in local.tasks_of(catalog, "line-all, reach-near")] == ["reach-far", "reach-near"]
    assert [t.name for t in local.tasks_of(catalog, "line/far,reach-far")] == ["reach-far"]      # its id: the same task
    with pytest.raises(TaskError, match=r"^no task reach-fa here: reach-far\?$|^no task reach-fa here: reach-far, "):
        local.tasks_of(catalog, "reach-fa")
    for none in (None, "", " , "):
        with pytest.raises(TaskError, match=r"^name the tasks, --task NAME \(seq tasks ls lists them\), or a "
                                            r"benchmark, --benchmark NAME$"):
            local.tasks_of(catalog, none)


def test_benchmark_names_every_task_of_one_source_and_with_task_only_those_of_its_tasks():
    line = _catalog()
    dot = Task(id="dot/one", source="dot", version=1, engine="toy", description="stay", max_seconds=1.0, seeds=(0,),
               name="stay-put")
    catalog = tasks.Catalog({t.id: t for t in (*line.tasks(), dot)}, {}, {"line": "Line", "dot": "Dot"})
    assert [t.name for t in local.tasks_of(catalog, None, "line")] == ["reach-near", "reach-far"]
    assert [t.name for t in local.tasks_of(catalog, "reach-far", "line")] == ["reach-far"]
    with pytest.raises(TaskError, match="^stay-put is a task of dot, not of line$"):
        local.tasks_of(catalog, "reach-far,stay-put", "line")
    with pytest.raises(TaskError, match="^no source lines here: line"):
        local.tasks_of(catalog, None, "lines")


def test_the_command_takes_task_more_than_once_and_tasks_comma_separated_the_same():
    p = local.add_arguments(argparse.ArgumentParser())
    for argv in (["--task", "reach-far", "--task", "reach-near"], ["--tasks", "reach-far,reach-near"],
                 ["--task", "reach-far", "--tasks", "reach-near"]):
        assert p.parse_args(["http://p", *argv, "--local"]).tasks == "reach-far,reach-near"
    args = p.parse_args(["http://p", "--benchmark", "line", "--local"])
    assert (args.tasks, args.benchmark) == (None, "line")
    said = " ".join(p.format_help().split())
    assert "--benchmark" in said and "libero-long" in said and "libero-10" not in said


def test_param_takes_the_latency_and_the_time_limit_alone_and_names_arm_for_the_arm():
    assert local.params_of(["eval.latency_ms=50", "eval.max_seconds=12"]) == {
        "eval.latency_ms": 50.0, "eval.max_seconds": 12.0}
    for bad, said in (("policy.temperature=0.5", "a local eval takes"), ("eval.latency_ms=soon", "a number"),
                      ("eval.max_seconds=0", "above 0"), ("eval.latency_ms=-1", "0 or more"),
                      ("eval.latency_ms", "a local eval takes"),
                      ("benchmark.robot=UR5e", "benchmark.robot is no parameter since 0.68: name the arm with --arm, "
                                               "its id \\(LIBERO: franka-panda, ur5e, kinova3")):
        with pytest.raises(ValueError, match=said):
            local.params_of([bad])


def test_the_queue_holds_an_eval_once_runs_what_is_left_and_refuses_anothers(tmp_path):
    episodes = [Episode("line/near", seed=0), Episode("line/near", seed=3)]
    spec = {"policy": "http://p", "tasks": ["line/near"], "params": {}}
    queue = local.Queue(tmp_path / "queue.sqlite")
    assert queue.plan(episodes, spec) == 2
    (first, _), (second, _) = queue.left()
    queue.ended(first, result={"task": "line/near", "seed": 0, "metrics": {"success": 1.0}})
    queue.ended(second, error="RuntimeError: gone")
    queue.close()
    again = local.Queue(tmp_path / "queue.sqlite")
    assert again.plan(episodes, spec) == 1 and again.left() == [(second, Episode("line/near", seed=3))]
    assert again.results() == [{"task": "line/near", "seed": 0, "metrics": {"success": 1.0}},
                               {"task": "line/near", "seed": 3, "initial_state": None, "error": "RuntimeError: gone"}]
    with pytest.raises(ValueError, match="holds another eval's episodes"):
        again.plan(episodes, {**spec, "params": {"eval.latency_ms": 50.0}})


def test_the_report_is_each_metrics_mean_in_each_task_and_overall_the_mean_of_the_tasks():
    # a: 1 of 2, b: 1 of 1 - over every episode 2 of 3, over the tasks (0.5 + 1.0) / 2: each task counts once
    results = [{"task": "x/a", "metrics": {"success": 1.0, "progress": 0.5}},
               {"task": "x/a", "metrics": {"success": 0.0}}, {"task": "x/b", "metrics": {"success": 1.0}},
               {"task": "x/b", "seed": 4, "error": "RuntimeError: gone"}]
    said = local.report(results, selected=4, names={"x/a": "a", "x/b": "b"})       # each task by its name
    assert said["metrics"]["success"] == {"overall": 0.75, "n": 3, "per_task": [{"task": "a", "value": 0.5, "n": 2},
                                                                               {"task": "b", "value": 1.0, "n": 1}]}
    assert said["metrics"]["progress"]["overall"] == 0.5 and said["metrics"]["progress"]["n"] == 1
    assert said["incomplete"] is True and said["errors"] == ["b seed 4: RuntimeError: gone"]
    assert said["status"] == "completed" and said["cost_usd"] == 0.0


def _args(tmp_path, **given) -> argparse.Namespace:
    p = local.add_arguments(argparse.ArgumentParser())
    return p.parse_args(["http://p", "--tasks", "line-all", "--local", "--out", str(tmp_path / "run"),
                         *sum((["--param", f"{k}={v}"] for k, v in given.items()), [])])


def test_an_eval_runs_each_episode_once_through_a_stop_half_way_and_reports_them_all(tmp_path, monkeypatch):
    monkeypatch.setitem(engines.ENGINES, "line", "tests.eval.test_runner:Line")
    said: list = []

    class StopsAfter(RulePolicy):                     # the run is stopped as its second episode starts
        acts = 0

        def act(self, **kwargs):
            StopsAfter.acts += 1
            if StopsAfter.acts == 3:
                raise KeyboardInterrupt
            return super().act(**kwargs)

    with pytest.raises(KeyboardInterrupt):
        local.main(_args(tmp_path), catalog=_catalog(), policy=StopsAfter(20.0, 8, 2), say=said.append)
    assert said[0] == f"3 episodes of 2 tasks, 3 to run; results in {tmp_path / 'run'}"
    assert local.Queue(tmp_path / "run" / "queue.sqlite").total() == 3
    said.clear()
    assert local.main(_args(tmp_path), catalog=_catalog(), policy=RulePolicy(20.0, 8, 2), say=said.append) == 0
    assert said[0] == f"3 episodes of 2 tasks, 2 to run; results in {tmp_path / 'run'}"
    assert [line.split(":")[0] for line in said[1:3]] == ["[2/3] reach-near seed 0", "[3/3] reach-near seed 3"]
    written = json.loads((tmp_path / "run" / "report.json").read_text())
    assert written["metrics"]["success"]["overall"] == 1.0 and written["metrics"]["success"]["n"] == 3
    assert [t["task"] for t in written["metrics"]["success"]["per_task"]] == ["reach-far", "reach-near"]
    assert not any("line/" in line for line in said)           # nothing printed says a task by its id
    assert said[-1] == (f"report: {tmp_path / 'run' / 'report.json'}, its episodes and how it ran: "
                        f"{tmp_path / 'run' / 'details.json'}")
    details = json.loads((tmp_path / "run" / "details.json").read_text())
    rows, manifest = details["episodes"], details["manifest"]
    assert [tuple(r) for r in rows] == [local.EPISODE_KEYS] * 3 and tuple(manifest) == local.MANIFEST_KEYS
    assert [(r["index"], r["task"], r["seed"], r["success"], r["paused"]) for r in rows] == [
        (0, "reach-far", 6, True, 0), (1, "reach-near", 0, True, 0), (2, "reach-near", 3, True, 0)]
    assert (manifest["model"], manifest["tasks"], manifest["episodes"], manifest["seeds"]) == (
        "http://p", ["reach-far", "reach-near"], 3, [0, 3, 6])
    assert (manifest["benchmark"], manifest["benchmark_version"], manifest["model_revision"]) == ("line", 1, None)
    assert manifest["task_versions"]["reach-far"] == {"version": 1, "sha256": _catalog().task("reach-far").sha256}
    assert manifest["engines"] == {"line": {"engine": "toy", "versions": {}, "image": None}}
    assert manifest["harness"]["name"] == "sequence-ai" and set(manifest["harness"]) == {"name", "version", "commit",
                                                                                         "dirty"}
    assert set(manifest["machine"]) == {"system", "release", "arch", "python"}


class OldLine(Line):
    """Line on a package outside the range it runs: pytest below 1."""

    VERSIONS = {"pytest": ("<1", "0.1")}


class ArmedLine(Line):
    """Line on one of two arms, point (its own) and point-2: each arm it is built on, kept."""

    built: list = []

    def __init__(self, arm: str = "point") -> None:
        if arm not in ("point", "point-2"):
            raise ValueError(f"arm {arm!r}: Line runs here with point, point-2")
        super().__init__()
        ArmedLine.built.append(arm)



def test_an_engine_on_a_package_outside_its_range_refuses_the_eval_before_any_episode(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(engines.ENGINES, "line", "tests.eval.test_local:OldLine")
    assert local.main(_args(tmp_path), catalog=_catalog(), policy=RulePolicy(20.0, 8, 2), say=lambda *_: None) == 2
    assert "OldLine runs on pytest <1 - here: pytest " in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_episodes_run_on_two_worlds_at_once_end_as_they_do_one_at_a_time(tmp_path, monkeypatch):
    monkeypatch.setitem(engines.ENGINES, "line", "tests.eval.test_runner:Line")
    timing = ("wall_s", "act_ms", "act_ms_max")
    ran = {}
    for worlds in (1, 2):
        args = _args(tmp_path / str(worlds))
        args.worlds = worlds
        policies = [RulePolicy(20.0, 8, 2) for _ in range(worlds)]
        assert local.main(args, catalog=_catalog(), policy=policies, say=lambda *_: None) == 0
        queue = local.Queue(tmp_path / str(worlds) / "run" / "queue.sqlite")
        ran[worlds] = [{k: v for k, v in r.items() if k not in timing} for r in queue.results()]
    assert ran[2] == ran[1] and len(ran[1]) == 3


def test_an_eval_of_another_param_in_the_same_folder_is_refused_and_one_of_a_source_without_engine_too(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(engines.ENGINES, "line", "tests.eval.test_runner:Line")
    assert local.main(_args(tmp_path), catalog=_catalog(), policy=RulePolicy(20.0, 8, 2), say=lambda *_: None) == 0
    assert local.main(_args(tmp_path, **{"eval.latency_ms": 50}), catalog=_catalog(), policy=RulePolicy(20.0, 8, 2),
                      say=lambda *_: None) == 2
    said = capsys.readouterr().err
    assert "holds another eval's episodes" in said and "reach-far" in said and "line/" not in said
    monkeypatch.delitem(engines.ENGINES, "line")
    assert local.main(_args(tmp_path / "b"), catalog=_catalog(), policy=RulePolicy(20.0, 8, 2),
                      say=lambda *_: None) == 2
    assert "line's tasks run on GS's platform alone" in capsys.readouterr().err


def test_arm_builds_every_world_s_engine_on_it_and_one_the_engine_does_not_run_is_refused_before_any_episode(
        tmp_path, monkeypatch, capsys):
    """--arm names the arm the engine runs, by its card's id: every world's engine is built on it, the manifest names
    it, and its folder holds that arm's eval alone; an arm the engine does not run is refused before any episode,
    naming the ones it does; with no --arm the engine runs its own, and the manifest names none."""
    monkeypatch.setitem(engines.ENGINES, "line", "tests.eval.test_local:ArmedLine")
    # the class the engine is built from, by its module's name - which need not be this module object, as pytest
    # imported it
    armed = importlib.import_module("tests.eval.test_local").ArmedLine
    monkeypatch.setattr(armed, "built", [])
    p = local.add_arguments(argparse.ArgumentParser())

    def on(arm, out):
        return p.parse_args(["http://p", "--tasks", "line-all", "--local", "--worlds", "2",
                             "--out", str(tmp_path / out), *(["--arm", arm] if arm else [])])

    def run(args):
        return local.main(args, catalog=_catalog(), policy=[RulePolicy(20.0, 8, 2), RulePolicy(20.0, 8, 2)],
                          say=lambda *_: None)

    assert run(on("point-2", "run")) == 0
    assert set(armed.built) == {"point-2"}
    assert json.loads((tmp_path / "run" / "details.json").read_text())["manifest"]["arm"] == {"id": "point-2"}
    assert run(on("point", "run")) == 2
    assert "holds another eval's episodes" in capsys.readouterr().err
    assert run(on("baxter", "b")) == 2
    assert capsys.readouterr().err == "seq eval run: arm 'baxter': Line runs here with point, point-2\n"
    assert not (tmp_path / "b").exists()
    armed.built.clear()
    assert run(on(None, "c")) == 0
    assert set(armed.built) == {"point"}
    assert json.loads((tmp_path / "c" / "details.json").read_text())["manifest"]["arm"] is None


def test_an_eval_of_a_source_not_listed_is_refused_as_not_ready_to_run_yet(tmp_path, capsys):
    # a source kept out of the lists (Task.listed) runs nowhere yet, and is said so: one with no open engine that is
    # listed runs on GS's platform alone (the test above)
    shown = _catalog()
    hidden = tasks.Catalog({t.id: replace(t, listed=False) for t in shown.tasks()},
                           {s.name: replace(s, listed=False) for s in shown.suites()}, shown.sources())
    assert local.main(_args(tmp_path), catalog=hidden, policy=RulePolicy(20.0, 8, 2), say=lambda *_: None) == 2
    assert capsys.readouterr().err == (
        "seq eval run: line is not ready to run yet, on GS's platform or here: the open engines run libero-goal, "
        "libero-long, libero-object, libero-spatial\n")


class ArmLine(Line):
    """A line whose engine is built for the arm an eval runs (None: its own), each kept to be read."""

    built: list = []

    def __init__(self, arm=None) -> None:
        super().__init__()
        ArmLine.built.append(arm)


def test_a_local_eval_runs_the_first_arm_the_policy_takes_unless_it_names_one_of_them(tmp_path, monkeypatch, capsys):
    """As the platform picks it: --arm left out, the first arm the policy takes (its GET /ping's arm); named, one of
    them, and one it does not take refused before an episode runs, naming them; a policy that takes none, the
    benchmark's own arm. The manifest says the arm it ran."""
    monkeypatch.setitem(engines.ENGINES, "line", f"{__name__}:ArmLine")      # this module as pytest holds it
    six = ["franka-panda", "ur5e", "kinova3", "kuka-iiwa7", "sawyer", "jaco"]

    def run(out, named=None, arm=six):
        args = _args(tmp_path / out)
        args.arm = named
        ArmLine.built.clear()
        rc = local.main(args, catalog=_catalog(), policy=local.Served([RulePolicy(20.0, 8, 2)], arm=arm),
                        say=lambda *_: None)
        manifest = json.loads((tmp_path / out / "run" / "details.json").read_text())["manifest"] if rc == 0 else None
        return rc, set(ArmLine.built), manifest

    rc, built, manifest = run("first")
    assert rc == 0 and built == {"franka-panda"} and manifest["arm"] == {"id": "franka-panda"}
    rc, built, manifest = run("named", named="kinova3")
    assert rc == 0 and built == {"kinova3"} and manifest["arm"] == {"id": "kinova3"}
    rc, _, _ = run("not-taken", named="xarm7")
    assert rc == 2 and capsys.readouterr().err.strip() == (
        "seq eval run: --arm xarm7: the policy takes the arms franka-panda, ur5e, kinova3, kuka-iiwa7, sawyer and "
        "jaco, not xarm7 - name one of them with --arm, or declare xarm7 in its @seq.policy(arm=...)")
    rc, built, manifest = run("none", arm=None)
    assert rc == 0 and built == {None} and manifest["arm"] is None


ARMS = {"so100": {"id": "so100", "name": "SO-100", "dof": 6}, "so101": {"id": "so101", "name": "SO-101", "dof": 6}}
BEGAN: list = []           # what each episode's @seq.on_episode start read of its arm, on the server's copy


class ReadsItsArm:
    """A policy each episode's start of which notes the arm it reads; each act moves the point 1, fifteen rows of it."""

    def on_episode(self, episode):
        if episode.phase == "start":
            BEGAN.append(episode.arm.id if episode.arm is not None else None)

    def update(self, obs, episode):
        pass

    def act(self, episode):
        return [1.0] * 15


@contextlib.contextmanager
def _serving(arm=None):
    """seq serve --eval of ReadsItsArm at 20 Hz, made for `arm` (None: it takes any), on a port of its own: its
    address."""
    pytest.importorskip("uvicorn")
    pytest.importorskip("sequence_base")
    from sequence_base import SeqFlags

    from sequence_ai.engine import serve as serving
    from tests.engine.test_episodes import _copy

    BEGAN.clear()
    copy = _copy(ReadsItsArm, {SeqFlags.INFER: "act", SeqFlags.OBSERVE: "update", SeqFlags.ON_EPISODE: "on_episode"},
                 arm=arm, hz=20.0, action_chunk_valid_len=8, action_chunk_replan_at=2)
    app = serving.App(copy.call, copy=copy, batch=copy.batch, eval=True)
    server = serving._uvicorn(app, "warning")
    sockets = serving._listen("127.0.0.1", 0)
    thread = threading.Thread(target=server.run, kwargs={"sockets": sockets}, daemon=True)
    thread.start()
    try:
        began_at = time.monotonic()
        while not server.started and time.monotonic() - began_at < 10.0:
            time.sleep(0.01)
        yield serving._url(sockets[0])
    finally:
        server.should_exit = True
        thread.join(10)
        app.close()


def _at(tmp_path, url, arm=None) -> argparse.Namespace:
    p = local.add_arguments(argparse.ArgumentParser())
    return p.parse_args([url, "--tasks", "line-all", "--local", "--out", str(tmp_path / "run"),
                         *(["--arm", arm] if arm else [])])


def test_each_episode_reads_the_arm_the_eval_runs_at_its_first_frame_read_once_by_its_id(tmp_path, monkeypatch):
    """A policy at its address: the arm the eval runs - the one --arm names, else the first the policy takes - is read
    by its id once, before any of the eval's connections opens, and each of them says it (connect(arm=)), so each
    episode's @seq.on_episode start reads it at its first frame, before any act."""
    monkeypatch.setitem(engines.ENGINES, "line", f"{__name__}:ArmLine")
    asked: list = []

    def act_arm(arm):
        asked.append(arm)
        return {"arms": 1, "card": ARMS[arm]}

    began = {}
    with _serving(["so100", "so101"]) as url:
        for out, named in (("named", "so101"), ("first", None)):
            BEGAN.clear()
            rc = local.main(_at(tmp_path / out, url, named), catalog=_catalog(), say=lambda *_: None, act_arm=act_arm)
            began[out] = (rc, list(BEGAN))
    assert began == {"named": (0, ["so101"] * 3), "first": (0, ["so100"] * 3)}
    assert asked == ["so101", "so100"]


def test_an_eval_of_no_arm_reads_none_and_its_episodes_read_none(tmp_path, monkeypatch):
    """A policy that takes any arm, run with no --arm: nothing is read, and each episode reads no arm."""
    monkeypatch.setitem(engines.ENGINES, "line", f"{__name__}:ArmLine")

    def act_arm(arm):
        raise AssertionError(f"{arm} read")

    with _serving() as url:
        rc = local.main(_at(tmp_path, url), catalog=_catalog(), say=lambda *_: None, act_arm=act_arm)
    assert (rc, BEGAN) == (0, [None] * 3)


def test_an_arm_that_cannot_be_read_stops_the_eval_before_any_episode_saying_which_and_why(tmp_path, monkeypatch,
                                                                                          capsys):
    """No key, no answer, no such arm - or nothing here to read one: the eval stops before its first episode, saying
    which arm and why, and the policy sees no episode of it."""
    from sequence_ai.errors import NotFound

    monkeypatch.setitem(engines.ENGINES, "line", f"{__name__}:ArmLine")

    def act_arm(arm):
        raise NotFound(f"no arm {arm}")

    with _serving(["so100", "so101"]) as url:
        rcs = [local.main(_at(tmp_path / "unread", url, "so101"), catalog=_catalog(), say=lambda *_: None,
                          act_arm=act_arm),
               local.main(_at(tmp_path / "nothing", url, "so101"), catalog=_catalog(), say=lambda *_: None)]
    assert (rcs, BEGAN) == ([2, 2], [])
    assert capsys.readouterr().err.splitlines() == [
        "seq eval run: arm so101 could not be read: no arm so101",
        "seq eval run: arm so101 could not be read: sequence-cloud reads the platform's arms, with your account's own "
        "key - sequence-cloud comes with sequence-ai on Python 3.10 or later: pip install -U sequence-ai"]
    for out in ("unread", "nothing"):
        assert local.Queue(tmp_path / out / "run" / "queue.sqlite").total() == 0
