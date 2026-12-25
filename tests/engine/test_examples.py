# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The inference layer's examples run: batching, graphing a module, three components together, a fleet on a clock, a
PyTorch policy built as `sequence serve` builds it, and one trained and then served. Each component's own example is run
by tests/network/test_examples.py. An example that stops running is a line in the README that stopped being true.
"""
import importlib.util
import os
import pathlib
import subprocess
import sys

import pytest

EXAMPLES = pathlib.Path(__file__).resolve().parents[2] / "examples"
RUN = ["quickstart_batching.py", "graph_a_module.py", "serve_with_replicas.py", "fleet_on_a_clock.py"]
NEEDS_TORCH = {"graph_a_module.py", "serve_with_replicas.py"}


@pytest.mark.parametrize("name", RUN)
def test_the_example_runs(name):
    if name in NEEDS_TORCH and importlib.util.find_spec("torch") is None:
        pytest.skip("needs torch")
    paths = filter(None, [str(EXAMPLES.parent), os.environ.get("PYTHONPATH")])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths)}
    done = subprocess.run([sys.executable, str(EXAMPLES / name)], capture_output=True, text=True, timeout=300,
                          cwd=EXAMPLES.parent, env=env)      # the checkout under test, whatever is installed
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip()


def test_the_pytorch_policy_answers_as_seq_serve_builds_it():
    """examples/pytorch_policy: its class built as `sequence serve` builds it, and its sample's first observation
    answered with a chunk of 8 steps of 7 joints."""
    for need in ("torch", "pydantic"):          # the contract, sequence_ai.base, stands on pydantic
        if importlib.util.find_spec(need) is None:
            pytest.skip(f"needs {need}")
    paths = filter(None, [str(EXAMPLES.parent), os.environ.get("PYTHONPATH")])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths)}
    script = ("from seq import serve_local\n"
              "served = serve_local.build('examples/pytorch_policy')\n"
              "print(tuple(served.call(served.example).shape))\n")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300,
                          cwd=EXAMPLES.parent, env=env)
    if done.returncode and "requires gpu=" in done.stderr:
        pytest.xfail("@seq.policy without gpu= is served by a release in which gpu= is optional")
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "(8, 7)"


TRAIN = """
import numpy as np
from seq import cli, serve_local
from sequence_ai._core.dataset import write_steps

rng, rows = np.random.default_rng(0), {"first": [], "second": []}
for episode, items in rows.items():
    for step in range(20):
        seen = {"observation.image": rng.integers(0, 255, (96, 96, 3)).astype(np.uint8),
                "observation.state": rng.uniform(0, 512, 2).astype(np.float32)}
        items += [{"kind": "observe", "episode_id": episode, "step": step, "ts": step / 10, "observation": seen},
                  {"kind": "act", "episode_id": episode, "step": step, "ts": step / 10, "outputs":
                   {"actions": [[step, step]]}}]
write_steps(rows, {}, "demonstrations", hz=10)
assert cli.main(["train", ".", "--dataset", "demonstrations"]) == 0
one, other = (serve_local.build(".", weights=["pusht-trained"]) for _ in range(2))
answers = [np.asarray(built.call([one.example])[0]) for built in (one, other)]
print(answers[0].shape, np.array_equal(*answers))
"""


@pytest.mark.parametrize("line, says", [
    ("", "training 413K numbers in 12 weights on 40 frames, 3 steps of 4"),
    ("@sequence_ai.lora(rank=4)\n    ", "(LoRA of rank 4 on 3 layers) on 40 frames, 3 steps of 4"),
], ids=["every weight", "a lora"])
def test_a_policy_is_trained_and_served_by_its_one_class(tmp_path, line, says):
    """examples/train_policy: `sequence train` takes a few of its steps on a small dataset and writes ./pusht-trained,
    and the class built with it, as `sequence serve --weights` builds it, answers 16 steps of an x and a y, the same
    from each build. Its network begins as random numbers: a line of @sequence_ai.lora over them serves as well."""
    for need in ("torch", "pydantic", "pyarrow", "safetensors"):
        if importlib.util.find_spec(need) is None:
            pytest.skip(f"needs {need}")
    whole = (EXAMPLES / "train_policy" / "policy.py").read_text()
    few = whole.replace("@sequence_ai.loss(steps=1_000, batch_size=64)",
                        line + "@sequence_ai.loss(steps=3, batch_size=4)")
    assert few != whole
    (tmp_path / "policy.py").write_text(few)
    paths = filter(None, [str(EXAMPLES.parent), os.environ.get("PYTHONPATH")])
    done = subprocess.run([sys.executable, "-c", TRAIN], capture_output=True, text=True, timeout=300, cwd=tmp_path,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)})
    assert done.returncode == 0, done.stderr[-2000:]
    assert says in done.stdout
    assert done.stdout.strip().splitlines()[-1] == "(16, 2) True"
