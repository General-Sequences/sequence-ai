# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What a server keeps on disk so that the next one starts sooner (kept.py). Each test pins one guarantee:
  JAX's compiled programs go in our folder before JAX is imported, unless JAX was told its own folder or none, or runs
  on a CPU, where a second start answers as the first did; a folder that cannot be written leaves JAX as it was, said,
  and never stops a start; the folder is held to its size, what was unused longest going first;
  a second process reads what the first compiled and answers the same, byte for byte, and compiles again, answering
  the same, when every file it reads is damaged;
  a policy checked once is put in place by the next start and not checked again, its outputs as eager mode's;
  it is checked again when its weights, its code, its observations, its batch sizes, the switches, the GPU, the driver
  or a version it runs on change, when its file is damaged, and when what it kept cannot be put in place, which leaves
  nothing of it behind;
  a switch that changes the outputs is checked at every start;
  a check that turned nothing on is kept for a week, and one that failed (no memory, a capture refused) not at all.

The checks run with no GPU: the CUDA graph is a stand-in (tests/engine/test_optimize.py's), on its own clock.

    python -m pytest -q tests/engine/test_kept.py
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

from sequence_ai.engine import kept

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from sequence_ai.engine import cuda_graphs  # noqa: E402
from sequence_ai.engine.optimize import Optimized  # noqa: E402
from tests.engine.test_optimize import _eager, _examples, _Flow, _policy_of, _Replay, _Slowly, clock  # noqa: E402,F401

SEEDS = [7, 8, 9, 10]


# ── JAX's compiled programs ──────────────────────────────────────────────────────────────────────────────────────────
def machine(monkeypatch, driver="580.95.05", *packages):
    """One whose NVIDIA driver says `driver`, "" for none, with `packages`, name==version, installed."""
    held = [SimpleNamespace(metadata={"Name": name}, version=version) for name, version in
            (each.split("==") for each in packages or ("jax==0.5.3", "jaxlib==0.5.3", "jax-cuda12-plugin==0.5.3"))]
    monkeypatch.setattr(kept, "_driver", lambda: driver)
    monkeypatch.setattr("importlib.metadata.distributions", lambda: iter(held))


@pytest.fixture
def card(monkeypatch):
    machine(monkeypatch)


def test_jax_keeps_its_compiled_programs_in_our_folder(tmp_path, card):
    environ: dict = {}
    folder = tmp_path / "cache" / "jax"
    assert kept.jax_cache(environ, folder=folder) == folder and folder.is_dir()
    assert environ == {"JAX_COMPILATION_CACHE_DIR": str(folder), "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none"}
    assert os.listdir(folder) == []                                # what tried whether it can be written is gone
    if os.name == "posix":                                         # what is read there is run: no one else writes it
        assert folder.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("told", [{"JAX_COMPILATION_CACHE_DIR": "/mine"}, {"JAX_COMPILATION_CACHE_DIR": ""},
                                  {"JAX_ENABLE_COMPILATION_CACHE": "false"}, {"JAX_ENABLE_COMPILATION_CACHE": "0"}])
def test_jax_told_its_own_folder_or_none_is_left_as_it_is(tmp_path, told):
    environ = dict(told)
    assert kept.jax_cache(environ, folder=tmp_path / "jax") is None
    assert environ == told and not (tmp_path / "jax").exists()


@pytest.mark.parametrize("told, here", [
    ({}, [""]), ({"JAX_PLATFORMS": "cpu"}, []), ({"JAX_PLATFORMS": "cpu,cuda"}, []), ({"CUDA_VISIBLE_DEVICES": ""}, []),
    ({}, ["580.95.05", "jax==0.5.3", "jaxlib==0.5.3", "torch==2.7.1+cu126"]),
], ids=["no GPU", "told to", "told to first", "shown no GPU", "a jax that uses none"])
def test_where_jax_runs_on_a_cpu_nothing_is_kept(tmp_path, monkeypatch, told, here):
    machine(monkeypatch, *here)
    environ = dict(told)
    assert kept.jax_on_a_cpu(environ) and kept.jax_cache(environ, folder=tmp_path / "jax") is None
    assert environ == told and not (tmp_path / "jax").exists()


@pytest.mark.parametrize("plugin", ["jax-cuda12-plugin==0.5.3", "jax_cuda13_plugin==0.12.2",
                                    "jaxlib==0.4.20+cuda12.cudnn89"])
def test_a_jax_with_cuda_of_its_own_runs_on_the_gpu(monkeypatch, plugin):
    machine(monkeypatch, "580.95.05", "jax==0.5.3", plugin)
    assert not kept.jax_on_a_cpu({}) and not kept.jax_on_a_cpu({"JAX_PLATFORMS": "cuda,cpu"})


def test_a_folder_that_cannot_be_written_leaves_jax_as_it_was_and_says_so(tmp_path, card):
    (tmp_path / "file").write_text("not a folder")
    environ, said = {}, []
    assert kept.jax_cache(environ, folder=tmp_path / "file" / "jax", say=said.append) is None
    assert environ == {} and len(said) == 1 and str(tmp_path / "file" / "jax") in said[0]


def test_the_folder_is_held_to_its_size_what_was_unused_longest_going_first(tmp_path):
    for i, name in enumerate(["oldest-cache", "older-cache", "sub/new-cache"]):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"x" * 100)
        os.utime(path, (1_000_000 + i, 1_000_000 + i))
    os.utime(tmp_path / "oldest-cache", (2_000_000, 1_000_000))     # written first, and read since the others
    kept.trim(tmp_path, 250)
    left = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if p.is_file())
    assert left == ["oldest-cache", "sub/new-cache"]
    kept.trim(tmp_path, 250)                                        # under its size: nothing more goes
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if p.is_file()) == left
    kept.trim(tmp_path / "no-such-folder", 1)                       # nothing there: nothing to do


JAX_POLICY = textwrap.dedent("""
    import hashlib, json, os, sys
    from pathlib import Path
    from sequence_ai.engine import kept
    if "as on a GPU" in sys.argv:                              # whose programs are kept: this CPU's stand in for them
        kept.jax_on_a_cpu = lambda environ: False
    folder = kept.jax_cache(folder=Path(sys.argv[1])) if len(sys.argv) > 1 else None
    import jax, jax.numpy as jnp
    import numpy as np
    read = []
    jax.monitoring.register_event_listener(lambda event, **_: read.append(event))

    @jax.jit
    def sample(weights, state, key):
        x = jax.random.normal(key, (8, 32))
        def step(i, x):
            return x + 0.1 * jnp.tanh((x + state) @ weights) * jnp.cos(i)
        return jax.lax.fori_loop(0, 10, step, x)

    @jax.jit
    def denoised(x, time):                                      # as flow matching samples its actions
        return jax.lax.while_loop(lambda c: c[1] > 0.05, lambda c: (c[0] + jnp.sin(c[1]), c[1] - 0.1), (x, time))[0]

    weights = jax.random.normal(jax.random.key(0), (32, 32))
    actions = [np.asarray(sample(weights, jnp.full((8, 32), i / 10), jax.random.key(i))) for i in range(4)]
    print(json.dumps({"digest": hashlib.sha256(b"".join(a.tobytes() for a in actions)).hexdigest(),
                      "hits": sum(e.endswith("compilation_cache/cache_hits") for e in read),
                      "denoised": round(float(denoised(jnp.zeros((64, 64)), 1.0)[0, 0]), 4),
                      "folder": str(folder) if folder else None}))
""")


def _start(folder=None, *more) -> dict:
    """A policy server's process: its actions' digest, and how many programs it read that another compiled."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("JAX_")}
    env["JAX_PLATFORMS"] = "cpu"
    if folder is not None:                          # every program kept, however quickly it compiled
        env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env["PYTHONPATH"] = os.pathsep.join([root, env.get("PYTHONPATH", "")])
    got = subprocess.run([sys.executable, "-c", JAX_POLICY, *([str(folder)] if folder is not None else []), *more],
                         capture_output=True, text=True, env=env, timeout=300)
    assert got.returncode == 0, got.stderr[-2000:]
    return json.loads(got.stdout.strip().splitlines()[-1])


def test_a_second_start_reads_what_the_first_compiled_and_acts_the_same_and_a_damaged_one_compiles_again(tmp_path):
    """The actions of a start that compiled, of one that read what it compiled, of one whose every kept program is
    damaged, and of one that kept none: the same, byte for byte."""
    pytest.importorskip("jax")
    folder = tmp_path / "jax"
    first = _start(folder, "as on a GPU")
    programs = [p for p in folder.rglob("*") if p.is_file()]
    assert first["hits"] == 0 and programs and first["folder"] == str(folder)
    second = _start(folder, "as on a GPU")
    assert second["hits"] > 0
    for path in programs:
        path.write_bytes(b"damaged")
    damaged = _start(folder, "as on a GPU")
    assert damaged["hits"] == 0
    assert {run["digest"] for run in (first, second, damaged, _start())} == {first["digest"]}


def test_a_second_start_on_a_cpu_answers_as_the_first(tmp_path):
    """With no GPU. jaxlib 0.5.3, which official templates have, reads back a loop over 4,096 numbers that ends where it
    began: 0.0 here."""
    pytest.importorskip("jax")
    runs = [_start(tmp_path / "jax") for _ in range(2)]
    assert [run["denoised"] for run in runs] == [5.0139] * 2 and runs[0]["digest"] == runs[1]["digest"]
    assert [run["hits"] for run in runs] == [0, 0]


# ── what optimize()'s checks kept ────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def checks(monkeypatch):
    """The checks run, counted: optimize() itself, as it is."""
    module = sys.modules["sequence_ai.engine.optimize"]
    real, ran = module.optimize, []
    monkeypatch.setattr(module, "optimize", lambda *args, **kwargs: ran.append(kwargs) or real(*args, **kwargs))
    return ran


def _start_on(folder, model=None, *, examples=None, capture=_Replay, **options):
    """A server's start on a policy built again: its report, the policy and what it said."""
    said: list = []
    policy = _policy_of(model if model is not None else _Flow().eval())
    fast = kept.checked_once(policy, _examples() if examples is None else examples, folder=folder, capture=capture,
                             say=said.append, **options)
    return fast, said


def _one(folder):
    (path,) = [p for p in folder.iterdir()]
    return path


def test_a_policy_checked_once_is_put_in_place_at_the_next_start_and_not_checked_again(tmp_path, checks):
    first, _ = _start_on(tmp_path)
    assert first.on == ["cuda_graphs", "whole_graph"] and len(checks) == 1
    model = _Flow().eval()
    want = _eager(_policy_of(model), _examples(), SEEDS)
    again, said = _start_on(tmp_path, model)
    assert again.on == first.on and len(checks) == 1
    assert isinstance(vars(model.dit)["forward"], cuda_graphs.Graphed)
    assert said == ["optimize: cuda_graphs, whole_graph on, as an earlier check kept them"]
    assert all(torch.equal(a, b) for a, b in zip(_eager(again, _examples(), SEEDS), want))
    assert len(said) > 1 and said[1].startswith("cuda graphs: captured ")      # its graphs say what they do, as they do


def _other_weights(monkeypatch, options):
    model = _Flow().eval()
    with torch.no_grad():
        model.dit.lin.weight[0, 0] += 1e-3
    options["model"] = model


def _other_model(monkeypatch, options):
    model = _Flow().eval()
    model.extra = torch.nn.Identity()
    options["model"] = model


def _on(name, value):
    def change(monkeypatch, options):
        real = kept._machine
        monkeypatch.setattr(kept, "_machine", lambda roots: {**real(roots), name: value})
    return change


@pytest.mark.parametrize("change", [
    _other_weights, _other_model,
    lambda monkeypatch, options: options.update(examples=_examples(5)),
    lambda monkeypatch, options: options.update(whole_graph=False),
    _on("gpus", ["NVIDIA L4"]), _on("driver", "570.1"), _on("torch", "9.9"), _on("cuda", "99"),
    _on("sequence-ai", "0.0.1"),
], ids=["weights", "model", "observations", "switches", "gpu", "driver", "torch", "cuda", "sequence-ai"])
def test_it_is_checked_again_when_what_it_was_checked_on_changes(tmp_path, checks, monkeypatch, change):
    _start_on(tmp_path)
    options: dict = {}
    change(monkeypatch, options)
    _start_on(tmp_path, **options)
    assert len(checks) == 2 and len(list(tmp_path.iterdir())) == 2


def test_it_is_checked_again_when_torch_compile_is_turned_on_or_told_to_launch_graphs_of_its_own(tmp_path, checks):
    """By a setting that no file of its code holds: the graphs kept without it, put in front of what is compiled now,
    would end the server at each start."""
    def model(compiled):
        flow = _Flow().eval()
        if compiled is not None:
            flow.dit.compile(backend="eager")
            vars(flow.dit)["_compiled_call_impl"].get_compiler_config = lambda: compiled
        return flow

    for checked, compiled in enumerate((None, {}, {"triton.cudagraphs": True}), 1):
        _start_on(tmp_path, model(compiled))
        _start_on(tmp_path, model(compiled))                       # put in place as it is
        assert len(checks) == checked


def test_it_is_checked_again_when_a_package_its_model_comes_from_is_another_version(tmp_path, checks, monkeypatch):
    """A package's other files are its model's code too, and its version says they changed."""
    _start_on(tmp_path)
    package = sys.modules["tests"]
    monkeypatch.setattr(package, "__version__", "2.0", raising=False)
    _start_on(tmp_path)
    assert len(checks) == 2


def test_a_weight_is_measured_a_piece_at_a_time_and_a_change_in_any_piece_is_told(monkeypatch):
    """A large tensor's copy in float32 is never large: the GPU may have no room for one beside the policy."""
    monkeypatch.setattr(kept, "PIECE", 8)
    sizes: list = []
    real = torch.Tensor.float
    monkeypatch.setattr(torch.Tensor, "float", lambda self: sizes.append(self.numel()) or real(self))
    weight = torch.arange(30, dtype=torch.float16).reshape(5, 6)
    first = kept._measured(weight)
    assert max(sizes) == 8 and first == kept._measured(weight.clone())
    for place in ((0, 0), (2, 3), (4, 5)):
        other = weight.clone()
        other[place] += 0.5
        assert kept._measured(other) != first
    assert kept._measured(torch.tensor([True, False])) != kept._measured(torch.tensor([False, False]))
    assert kept._measured(torch.zeros(0)) == kept._measured(torch.zeros(0))


def test_it_is_checked_again_at_each_batch_size_it_was_not(tmp_path, checks):
    def start(sizes):
        one = _policy_of(_Flow().eval())
        return kept.checked_once(lambda observations: [one(o) for o in observations], _examples(), batch=sizes,
                                 folder=tmp_path, capture=_Replay, say=lambda line: None)

    start([1, 2])
    start([2, 1])
    assert len(checks) == 1                                         # the same sizes
    start([1, 2, 4])
    assert len(checks) == 2


def test_it_is_checked_again_when_the_code_of_its_model_changes(tmp_path, checks, monkeypatch):
    """The file a module's class is in, whatever folder or package it is in."""
    code = tmp_path / "my_model.py"
    code.write_text(textwrap.dedent("""
        import torch
        from tests.engine.test_optimize import _Flow

        class MyFlow(_Flow):
            pass
    """))
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        made = importlib.import_module("my_model").MyFlow
        _start_on(tmp_path / "kept", made().eval())
        _start_on(tmp_path / "kept", made().eval())
        assert len(checks) == 1
        code.write_text(code.read_text() + "\n# changed\n")
        _start_on(tmp_path / "kept", made().eval())
        assert len(checks) == 2
    finally:
        sys.modules.pop("my_model", None)


@pytest.mark.parametrize("damage", ["", "not json", "[]", "{}", '{"format": 1, "report": []}',
                                    '{"format": 0, "report": {"on": [], "switches": {}}}'])
def test_a_damaged_file_is_checked_again_and_written_again(tmp_path, checks, damage):
    _start_on(tmp_path)
    path = _one(tmp_path)
    whole = json.loads(path.read_text())
    path.write_text(damage)
    again, _ = _start_on(tmp_path)
    assert len(checks) == 2 and again.on == ["cuda_graphs", "whole_graph"]
    assert json.loads(path.read_text())["report"]["on"] == whole["report"]["on"]


def test_what_cannot_be_put_in_place_is_taken_out_and_the_policy_checked_again(tmp_path, checks):
    """A file that names a call this policy does not have: what it did put in place is taken out, so the check begins
    from the model as it is."""
    _start_on(tmp_path)
    path = _one(tmp_path)
    found = json.loads(path.read_text())
    found["report"]["switches"]["whole_graph"]["call"] = "model.no_such_call"
    path.write_text(json.dumps(found))
    model = _Flow().eval()
    seen: list = []
    module = sys.modules["sequence_ai.engine.optimize"]
    counted = module.optimize

    def looked(policy, *args, **kwargs):
        seen.append("forward" in vars(model.dit))
        return counted(policy, *args, **kwargs)

    module.optimize = looked
    try:
        again, said = _start_on(tmp_path, model)
    finally:
        module.optimize = counted
    assert seen == [False] and len(checks) == 2 and again.on == ["cuda_graphs", "whole_graph"]
    assert any("could not be put in place" in line for line in said)
    assert json.loads(path.read_text())["report"]["switches"]["whole_graph"]["call"] == "model.sample"


def test_a_put_in_place_that_raises_never_stops_a_start(tmp_path, checks, monkeypatch):
    _start_on(tmp_path)

    def raises(*args, **kwargs):
        raise RuntimeError("no")

    monkeypatch.setattr(sys.modules["sequence_ai.engine.optimize"], "apply", raises)
    again, _ = _start_on(tmp_path)
    assert len(checks) == 2 and again.on == ["cuda_graphs", "whole_graph"]


def test_a_switch_that_changes_the_outputs_is_checked_at_every_start_and_nothing_is_kept(tmp_path, monkeypatch):
    """optimize() itself is a stand-in here, so nothing is compiled."""
    asked: list = []
    report = {"on": ["torch_compile", "cuda_graphs"],
              "switches": {"torch_compile": {"on": True}, "cuda_graphs": {"on": True, "modules": ["model.dit"]}}}
    monkeypatch.setattr(sys.modules["sequence_ai.engine.optimize"], "optimize",
                        lambda policy, *args, **kwargs: asked.append(kwargs) or Optimized(policy, report))
    for _ in range(2):
        _start_on(tmp_path / "kept", torch_compile=True, tolerance=1e-3)
    assert [kwargs["torch_compile"] for kwargs in asked] == [True, True] and not (tmp_path / "kept").exists()


def test_a_check_that_turned_nothing_on_is_kept_for_a_week(tmp_path, checks, monkeypatch):
    first, _ = _start_on(tmp_path, capture=_Slowly, whole_graph=False)
    assert first.on == [] and len(checks) == 1
    again, said = _start_on(tmp_path, capture=_Slowly, whole_graph=False)
    assert again.on == [] and len(checks) == 1
    assert len(said) == 1 and said[0].startswith("optimize: nothing turned on, as a check on ")
    now = kept._now()
    monkeypatch.setattr(kept, "_now", lambda: now + 8 * 24 * 3600)
    _start_on(tmp_path, capture=_Slowly, whole_graph=False)
    assert len(checks) == 2


@pytest.mark.parametrize("why", ["model.dit: its capture failed (OutOfMemoryError: CUDA out of memory)",
                                 "the policy raised with it on: RuntimeError: no", "model.sample could not be graphed"])
def test_a_check_that_failed_is_not_kept(tmp_path, monkeypatch, why):
    report = {"on": [], "switches": {"cuda_graphs": {"on": False, "why": why},
                                     "whole_graph": {"on": False, "why": "turned off"}}}
    monkeypatch.setattr(sys.modules["sequence_ai.engine.optimize"], "optimize",
                        lambda policy, *args, **kwargs: Optimized(policy, report))
    _start_on(tmp_path / "kept")
    assert not (tmp_path / "kept").exists()


def test_nothing_is_kept_where_nothing_can_be_tried(tmp_path, checks):
    """No GPU, no observation, or no torch module: optimize() says so at once, so there is nothing to keep."""
    _start_on(tmp_path / "kept", capture=None)
    _start_on(tmp_path / "kept", examples=[])
    kept.checked_once(lambda observation: observation, _examples(), folder=tmp_path / "kept", capture=_Replay,
                      say=lambda line: None)
    assert len(checks) == 3 and not (tmp_path / "kept").exists()


def test_a_folder_that_cannot_be_written_only_means_checking_again(tmp_path, checks):
    (tmp_path / "file").write_text("not a folder")
    for _ in range(2):
        fast, _ = _start_on(tmp_path / "file" / "kept")
        assert fast.on == ["cuda_graphs", "whole_graph"]
    assert len(checks) == 2


def test_the_files_are_held_to_their_size(tmp_path, monkeypatch):
    _start_on(tmp_path)
    first = _one(tmp_path)
    os.utime(first, (1_000_000, 1_000_000))
    monkeypatch.setattr(kept, "VERDICTS_MOST", first.stat().st_size * 3 // 2)      # one of them, not two
    _start_on(tmp_path, examples=_examples(5))
    assert _one(tmp_path) != first
