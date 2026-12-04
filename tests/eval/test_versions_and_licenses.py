# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What a task's version is made of and what an engine of this open package may run on: an engine refuses a package
outside the range it runs (BackendVersionError) and says which inside it are not the versions it was checked on; a
checkout's commit is read where git can; a source's version goes up whenever one of its parts does (pinned below, per
source and version); the LIBERO engine declares the versions its extra installs; every engine runs on code and assets
anyone may use commercially and pass on, and the package carries no asset of any.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from importlib import metadata
from pathlib import Path

import pytest

from sequence_ai.eval import engines, tasks
from sequence_ai.eval.engines.base import OPEN_LICENSES, BackendVersionError, commit_of
from sequence_ai.eval.engines.libero import INSTALL, LIBERO_COMMIT, LiberoEngine
from tests.eval.test_runner import Line

ROOT = Path(__file__).resolve().parents[2]
PYTEST = metadata.version("pytest")          # a package every run of these tests has, at a version it can name


class Pinned(Line):
    VERSIONS = {"pytest": (f"=={PYTEST}", PYTEST)}


def test_an_engine_on_the_versions_it_was_checked_on_says_them_and_nothing_else():
    assert Pinned.check_versions() == ({"pytest": PYTEST}, [])


def test_inside_its_range_but_not_the_version_checked_on_it_runs_and_says_so():
    class Wider(Line):
        VERSIONS = {"pytest": (">=1", "1.0")}

    versions, notes = Wider.check_versions()
    assert versions == {"pytest": PYTEST}
    assert notes == [f"pytest {PYTEST} is not the version its episodes were checked on (1.0): they may differ from "
                     "the platform's"]


def test_outside_its_range_or_not_installed_it_refuses_naming_each():
    class Outside(Line):
        VERSIONS = {"pytest": ("<1", "0.1"), "no-such-package-user": ("==1.0", "1.0")}

    with pytest.raises(BackendVersionError) as got:
        Outside.check_versions()
    said = str(got.value)
    assert f"pytest {PYTEST} (<1)" in said and "no-such-package-user is not installed (==1.0)" in said


def test_a_checkout_is_held_to_its_commit_where_git_can_read_it(tmp_path, monkeypatch):
    class Checked(Line):
        VERSIONS = {"Source": ("8f1084e3", "8f1084e3")}

    monkeypatch.setattr(Checked, "installed", classmethod(lambda cls: {"Source": None}))
    assert Checked.check_versions() == ({"Source": None}, [])          # no git there: unknown, not refused
    monkeypatch.setattr(Checked, "installed", classmethod(lambda cls: {"Source": "8f1084e3" + "0" * 32}))
    assert Checked.check_versions()[1] == []
    monkeypatch.setattr(Checked, "installed", classmethod(lambda cls: {"Source": "deadbeef" + "0" * 32}))
    with pytest.raises(BackendVersionError, match="Source at deadbeef0000"):
        Checked.check_versions()


def test_commit_of_reads_a_checkout_and_says_none_elsewhere(tmp_path):
    run = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    (tmp_path / "f.txt").write_text("x")
    run("add", "f.txt")
    run("-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-q", "-m", "one")
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    assert commit_of(tmp_path) == head and len(head) == 40
    assert commit_of(tmp_path / "missing_user") is None and commit_of(None) is None


def _parts_sha256(task: tasks.Task) -> str:
    return hashlib.sha256(json.dumps(dict(task.parts), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# Each source's version and the digest of its parts at it (tasks.PARTS: the versions its engine runs and was checked
# on, the platform's image, its assets' revision). A part changed and its version did not: the test says so. Its
# version up (the platform catalogue's, then tools/sync_eval_catalog.py): add the new version's digest here.
NO_PARTS = "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
VERSION_PARTS = {source: {1: NO_PARTS} for source in (
    "libero-90", "libero-goal", "libero-long", "libero-object", "libero-spatial", "polaris", "robodojo", "robotwin")}


def test_a_sources_version_goes_up_whenever_one_of_its_parts_does():
    every = tasks.catalog()
    wrong = []
    for source in every.sources():
        first = every.tasks(source=source)[0]
        pinned = VERSION_PARTS.get(source, {}).get(first.version)
        if pinned is None:
            wrong.append(f"{source} v{first.version} is pinned nowhere: add its parts' digest {_parts_sha256(first)}")
        elif pinned != _parts_sha256(first):
            wrong.append(f"{source}'s parts ({', '.join(sorted(first.parts)) or 'none'}) changed at v{first.version}: "
                         "its version goes up with them")
    assert not wrong, "\n".join(wrong)


def test_where_the_catalog_gives_a_sources_engine_versions_they_are_its_open_engines():
    # the platform's catalogue and the engine here name the same versions, or a task's version would mean two things
    every = tasks.catalog()
    for source in engines.ENGINES:
        parts, declared = every.tasks(source=source)[0].parts, engines.engine_for(source).VERSIONS
        if "engine_versions" in parts:
            assert parts["engine_versions"] == {name: runs for name, (runs, _) in declared.items()}, source
        if "tested_versions" in parts:
            assert parts["tested_versions"] == {name: checked for name, (_, checked) in declared.items()}, source


def test_a_tasks_digest_moves_with_any_field_or_part_and_its_parts_come_from_its_sources_spec(tmp_path):
    spec = {"engine": "mujoco", "version": 3, "image": "sha256:" + "a" * 64, "asset_revision": "Scene@1234abcd",
            "tasks": {"scene_user/0": {"description": "put the block on the plate", "max_seconds": 10.0,
                                       "seeds": [0, 1]}}}
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "suites").mkdir()

    def read(changed: dict) -> tasks.Task:
        doc = {"name": "scene_user", "kind": "benchmark", "spec": changed}
        (tmp_path / "benchmarks" / "scene_user.json").write_text(json.dumps(doc))
        return tasks.catalog([tmp_path]).task("scene_user/0")

    task = read(spec)
    assert dict(task.parts) == {"image": "sha256:" + "a" * 64, "asset_revision": "Scene@1234abcd"}
    assert task.as_dict()["image"] == spec["image"] and task.as_dict()["sha256"] == task.sha256
    assert re.fullmatch(r"[0-9a-f]{64}", task.sha256) and read(spec).sha256 == task.sha256
    longer = {**spec, "tasks": {"scene_user/0": {**spec["tasks"]["scene_user/0"], "max_seconds": 12.0}}}
    other_image = {**spec, "image": "sha256:" + "b" * 64}
    assert len({task.sha256, read(longer).sha256, read(other_image).sha256}) == 3


def test_libero_declares_the_versions_its_extra_and_its_install_line_put_in_place():
    pins = dict(re.findall(r'"([a-z]+)==([0-9.]+);', (ROOT / "pyproject.toml").read_text()))
    assert LiberoEngine.VERSIONS["mujoco"] == ("==" + pins["mujoco"], pins["mujoco"])
    assert LiberoEngine.VERSIONS["numpy"][1] == pins["numpy"]
    robosuite = re.search(r"robosuite==([0-9.]+)", INSTALL).group(1)
    assert LiberoEngine.VERSIONS["robosuite"] == ("==" + robosuite, robosuite)
    assert LiberoEngine.VERSIONS["LIBERO"] == (LIBERO_COMMIT[:8], LIBERO_COMMIT) and LIBERO_COMMIT[:8] in INSTALL


def test_every_engine_runs_on_code_and_assets_anyone_may_use_commercially_and_pass_on():
    for source, ref in engines.ENGINES.items():
        engine = engines.engine_for(source)
        assert engine.LICENSES, f"{ref} declares no LICENSES"
        closed = {name: kind for name, kind in engine.LICENSES.items() if kind not in OPEN_LICENSES}
        assert not closed, f"{ref} runs on {closed}: an engine of this package runs on {sorted(OPEN_LICENSES)} alone"


# A simulator's assets, by their files' kinds: models, scenes, meshes, textures, task files and recorded states.
ASSETS = {".xml", ".urdf", ".mjcf", ".mjb", ".usd", ".usda", ".usdc", ".usdz", ".stl", ".obj", ".dae", ".glb", ".gltf",
          ".ply", ".fbx", ".png", ".jpg", ".jpeg", ".ktx", ".hdr", ".bddl", ".pruned_init", ".hdf5", ".npz", ".pkl"}


def test_the_open_eval_package_carries_no_asset_of_any_engine():
    package = ROOT / "sequence_ai" / "eval"
    found = [str(p.relative_to(ROOT)) for p in package.rglob("*") if p.is_file() and p.suffix.lower() in ASSETS]
    assert not found, f"assets in the open package: {found} - an engine's assets come from its own source"
