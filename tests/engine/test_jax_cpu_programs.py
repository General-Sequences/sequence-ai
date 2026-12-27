# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What a policy computes on its machine's CPU, where JAX keeps what it compiles for the next start
(kept.leave_out_cpu_programs): jaxlib 0.5.1 to 0.6.0 reads some such programs back wrong, and nothing says so. A policy
is started twice here, each time by a process of its own, as `sequence serve` and a worker of the platform start one:
  it answers at its second start as at its first, on a machine with a GPU too, whether its code sets JAX to the CPU or
  computes a part there, in its constructor or as its file is imported, and wherever JAX was told to keep its programs;
  a GPU's programs are kept and read back as they were, and so are a CPU's by any other jaxlib;
  told again, or with a jaxlib that does not say which it is, nothing changes; a class handed to seq.train is told too,
  and a JAX that another thread is still importing is waited for.

With no GPU, one is stood in for: JAX is asked whether a program of one is kept, as it asks itself of each it compiles.

    python -m pytest -q tests/engine/test_jax_cpu_programs.py
    uv run --no-project --python 3.11 --with-editable . --with pytest --with jax==0.5.3 \
        python -m pytest -q tests/engine/test_jax_cpu_programs.py     # on a jaxlib that reads them back wrong
"""
from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import textwrap
from importlib import metadata
from types import SimpleNamespace

import pytest

from sequence_ai.engine import kept

pytest.importorskip("jax")
READS_THEM_RIGHT = not (0, 5, 1) <= tuple(map(int, metadata.version("jaxlib").split(".")[:3])) < (0, 6, 1)

# As flow matching samples its actions. jaxlib 0.5.3 reads this loop back ending where it began: 0.0.
DENOISED = """
def denoised(x, time):
    return jax.lax.while_loop(lambda c: c[1] > 0.05, lambda c: (c[0] + jnp.sin(c[1]), c[1] - 0.1), (x, time))[0]
"""
POLICY = """
import numpy as np
import sequence_ai
{at_its_top}

@sequence_ai.policy(name="part_on_the_cpu_user", hz=15)
class PartOnTheCpuUser:
    def __init__(self):
        import jax                                      # here, as the official π0.5 templates import it
        import jax.numpy as jnp
        from jax._src import compilation_cache

{denoised}
        self.read_back = []
        jax.monitoring.register_event_listener(lambda event, **_: self.read_back.append(event))
{in_its_constructor}

    @sequence_ai.infer
    def act(self, obs):
        return {{"action": round(float(np.asarray(self.action)[0, 0]), 4), "a_gpus_is_kept": self.a_gpus_is_kept(),
                "read_back": sum(event.endswith("compilation_cache/cache_hits") for event in self.read_back)}}
"""
# a machine whose JAX runs on its GPU, and has asked for the first program it compiled there whether it is kept
ON_A_GPU = """
from types import SimpleNamespace
jax.default_backend = lambda: "gpu"
self.a_gpus_is_kept = lambda: compilation_cache.is_cache_used(SimpleNamespace(platform="gpu", runtime_type="cuda"))
self.a_gpus_is_kept()
"""
SET_TO_THE_CPU = """
jax.config.update("jax_platforms", "cpu")
self.a_gpus_is_kept = lambda: None
"""
# np's zeros: jnp's are a program of their own, for the GPU of a machine that has one
ITS_PART = "self.action = jax.jit(denoised, backend='cpu')(np.zeros((64, 64), 'float32'), 1.0)"
WAYS = {
    "JAX set to the CPU": dict(in_its_constructor=SET_TO_THE_CPU + ITS_PART.replace(", backend='cpu'", "")),
    "jit(backend='cpu')": dict(in_its_constructor=ON_A_GPU + ITS_PART),
    "default_device(cpu)": dict(in_its_constructor=ON_A_GPU + "with jax.default_device(jax.devices('cpu')[0]):\n    "
                                + ITS_PART.replace(", backend='cpu'", "")),
    "as its file is imported": dict(
        at_its_top="import jax\nimport jax.numpy as jnp\njax.config.update('jax_platforms', 'cpu')\n" + DENOISED
                   + "\nACTION = jax.jit(denoised)(np.zeros((64, 64), 'float32'), 1.0)\n",
        in_its_constructor=SET_TO_THE_CPU + "self.action = ACTION"),
    "a real GPU, and a part on the CPU": dict(in_its_constructor="""
assert jax.default_backend() == "gpu"
self.a_gpus_is_kept = lambda: None
def on_the_gpu(x):
    return jnp.tanh(x @ x).sum()
jax.jit(on_the_gpu)(jnp.ones((64, 64))).block_until_ready()
""" + ITS_PART)}

# `jaxlib`: the version said to be installed, "" for the one that is
STARTS = """
import json, sys
from importlib import metadata

from seq import serve_local
from sequence_ai.engine import kept

folder, jaxlib = sys.argv[1:]
version = metadata.version
metadata.version = lambda name: jaxlib if jaxlib and name == "jaxlib" else version(name)
kept.jax_on_a_cpu = lambda environ=None: False          # a machine with a GPU, and a JAX that uses it
kept.jax_cache()                                        # as `sequence serve` does before it builds the policy
print(json.dumps(serve_local.build(folder).call({"state": [0.0]})))
"""


def _folder(root, way: str):
    parts = {"at_its_top": "", "denoised": textwrap.indent(DENOISED, " " * 8), **WAYS[way]}
    parts["in_its_constructor"] = textwrap.indent(parts["in_its_constructor"], " " * 8)
    root.mkdir()
    (root / "policy.py").write_text(POLICY.format(**parts))
    return root


def _starts(tmp_path, way: str, *, told: bool, jaxlib: str = "0.5.3") -> "tuple[list[dict], list[str]]":
    """The answers of a policy started twice, and the names of the programs JAX kept: in a folder it was told (`told`),
    as on the platform's workers, or in ours."""
    folder, programs = _folder(tmp_path / "mine", way), tmp_path / "home" / ".cache" / "sequence-ai" / "jax"
    env = {k: v for k, v in os.environ.items() if not k.startswith("JAX_")}
    # every program kept, however quickly it compiled
    env.update(JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0", HOME=str(tmp_path / "home"))
    if told:
        programs = tmp_path / "told"
        env["JAX_COMPILATION_CACHE_DIR"] = str(programs)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env["PYTHONPATH"] = os.pathsep.join([root, env.get("PYTHONPATH", "")])
    answers = []
    for _ in range(2):
        ran = subprocess.run([sys.executable, "-c", STARTS, str(folder), jaxlib], env=env, capture_output=True,
                             text=True, timeout=600)
        assert ran.returncode == 0, ran.stderr[-3000:]
        answers.append(json.loads(ran.stdout.strip().splitlines()[-1]))
    return answers, sorted(p.name.partition("-")[0] for p in programs.rglob("*-cache"))


@pytest.mark.parametrize("way, told", [
    ("JAX set to the CPU", False), ("JAX set to the CPU", True), ("jit(backend='cpu')", True),
    ("default_device(cpu)", False), ("as its file is imported", True)])
def test_what_a_policy_computes_on_the_cpu_is_the_same_at_its_second_start(tmp_path, way, told):
    answers, programs = _starts(tmp_path, way, told=told)
    assert [answer["action"] for answer in answers] == [5.0139] * 2
    assert [answer["read_back"] for answer in answers] == [0, 0] and programs == []
    assert all(answer["a_gpus_is_kept"] is not False for answer in answers)


@pytest.mark.skipif(not READS_THEM_RIGHT, reason="this jaxlib reads them back wrong")
def test_with_any_other_jaxlib_what_it_computes_on_the_cpu_is_kept_and_read_back(tmp_path):
    answers, programs = _starts(tmp_path, "jit(backend='cpu')", told=True, jaxlib="")
    assert [answer["action"] for answer in answers] == [5.0139] * 2 and "jit_denoised" in programs
    assert answers[0]["read_back"] == 0 < answers[1]["read_back"]


@pytest.mark.skipif(kept.jax_on_a_cpu(), reason="a GPU, and a JAX that uses it")
def test_on_a_gpu_its_programs_are_read_back_and_the_part_on_the_cpu_is_compiled_again(tmp_path):
    answers, programs = _starts(tmp_path, "a real GPU, and a part on the CPU", told=True, jaxlib="")
    assert [answer["action"] for answer in answers] == [5.0139] * 2
    assert answers[0]["read_back"] == 0 < answers[1]["read_back"] and "jit_on_the_gpu" in programs
    assert ("jit_denoised" in programs) == READS_THEM_RIGHT


@pytest.fixture
def asks(monkeypatch):
    """The module of JAX's that says whether a program is kept, imported already and its functions checked by a type
    checker, as beartype checks each package it is told of; jaxlib 0.5.3 is said to be installed."""
    from jax._src import compilation_cache

    version, used = metadata.version, compilation_cache.is_cache_used
    monkeypatch.setattr(metadata, "version", lambda name: "0.5.3" if name == "jaxlib" else version(name))
    monkeypatch.setattr(compilation_cache, "is_cache_used", functools.wraps(used)(lambda backend: used(backend)))
    return compilation_cache


CPU, GPU = (SimpleNamespace(platform=name, runtime_type=name) for name in ("cpu", "gpu"))


def test_a_jax_imported_already_leaves_out_a_cpus_too_and_called_again_nothing_changes(asks):
    assert asks.is_cache_used(CPU) and asks.is_cache_used(GPU)
    kept.leave_out_cpu_programs()
    told = asks.is_cache_used
    kept.leave_out_cpu_programs()
    assert asks.is_cache_used is told and not told(CPU) and told(GPU)


# another thread is importing JAX as it is told, as a program of your own may beside its training
WHILE_IT_IS_IMPORTED = """
import sys, threading, time
from types import SimpleNamespace

from sequence_ai.engine import kept

importing = threading.Thread(target=__import__, args=(kept.JAX_ASKS,))
importing.start()
while kept.JAX_ASKS not in sys.modules:
    time.sleep(0.001)
kept.leave_out_cpu_programs()
importing.join()
print([sys.modules[kept.JAX_ASKS].is_cache_used(SimpleNamespace(platform=name)) for name in ("cpu", "gpu")])
"""


def test_a_jax_that_another_thread_is_still_importing_is_waited_for(tmp_path):
    asked = "import time\ntime.sleep(0.5)\n\n\ndef is_cache_used(backend):\n    return True\n"
    says = "Metadata-Version: 2.1\nName: jaxlib\nVersion: 0.5.3\n"
    for name, text in {"jax/__init__.py": "", "jax/_src/__init__.py": "", "jax/_src/compilation_cache.py": asked,
                       "jaxlib-0.5.3.dist-info/METADATA": says}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ran = subprocess.run([sys.executable, "-c", WHILE_IT_IS_IMPORTED], capture_output=True, text=True, timeout=60,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), root])})
    assert ran.stdout.strip() == "[False, True]", ran.stderr[-2000:]


def test_a_jaxlib_that_does_not_say_which_it_is_stops_no_start_and_changes_nothing(asks, monkeypatch):
    def version(name):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "its METADATA is damaged")

    monkeypatch.setattr(metadata, "version", version)
    was = asks.is_cache_used
    kept.leave_out_cpu_programs()
    assert asks.is_cache_used is was


def test_a_class_handed_to_a_training_is_told_too(asks):
    """One of a program of your own, that no command loaded: before anything of it is built, or its data read."""
    import seq
    from seq.errors import SeqAuthoringError
    from sequence_ai.errors import MissingPackage

    @seq.policy(name="towels_user", hz=15, action_chunk_valid_len=8)
    class TowelsUser(seq.Policy):
        @seq.loss(steps=1, batch_size=1)
        def loss(self, obs, actions):
            return 0.0

        @seq.infer
        def act(self, obs):
            return {}

    with pytest.raises((SeqAuthoringError, MissingPackage)):            # no such data, or here no torch to train with
        seq.train(TowelsUser, dataset="no-such-data")
    assert not asks.is_cache_used(CPU) and asks.is_cache_used(GPU)
