# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The inference layer's examples run: batching, graphing a module, three components together, a fleet on a clock, a
PyTorch policy built as `sequence serve` builds it, one trained and then served, and a training loop whole. Each
component's own example is run by tests/network/test_examples.py. An example that stops running is a line in the README
that stopped being true.
"""
import contextlib
import importlib
import importlib.util
import inspect
import os
import pathlib
import re
import socket
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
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


def _needs(*modules):
    for need in modules:
        if importlib.util.find_spec(need) is None:
            pytest.skip(f"needs {need}")


def test_the_training_loop_learns_from_what_its_robot_did(tmp_path):
    """examples/training_loop, two of its rounds: the untrained policy served and tried, each try recorded and labelled,
    those it missed shown, and the policy trained on that served in its turn: it reaches cups it never saw. Its arm is
    five times as fast here, for the test's time."""
    _needs("torch", "pydantic", "pyarrow", "safetensors", "uvicorn")
    few = (EXAMPLES / "training_loop" / "loop.py").read_text()
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    for its, ours in (("in range(4)", "in range(2)"), ("1 / 50", "1 / 250"), ("8123", str(port))):
        assert its in few
        few = few.replace(its, ours)
    (tmp_path / "loop.py").write_text(few)
    (tmp_path / "bin").mkdir()                                      # `sequence`, as installing the checkout makes it
    command = tmp_path / "bin" / "sequence"
    command.write_text(f"#!{sys.executable}\nfrom seq_launch import main\nraise SystemExit(main())\n")
    command.chmod(0o755)
    # one thread: at a network this small torch's own wait for each other at every step, minutes of it on a busy machine
    env = {**os.environ, "OMP_NUM_THREADS": "1", "TMPDIR": str(tmp_path),
           "PATH": f"{command.parent}{os.pathsep}{os.environ['PATH']}",
           "PYTHONPATH": os.pathsep.join(filter(None, [str(EXAMPLES.parent), os.environ.get("PYTHONPATH")]))}
    done = subprocess.run([sys.executable, str(tmp_path / "loop.py")], capture_output=True, text=True, timeout=600,
                          cwd=tmp_path, env=env)
    [folder] = tmp_path.glob("training-loop-*")
    assert done.returncode == 0, done.stderr[-2000:] + (folder / "serve.log").read_text()[-2000:]
    before, after = (int(n) for n in re.findall(r"round \d: it reached (\d+) of 40 cups", done.stdout))
    assert before <= 2 and after >= 5, done.stdout
    from seq import data_show

    for n, reached in enumerate((before, after)):
        shown = data_show(folder / f"loop-example-round-{n}")
        assert (shown["episodes"], shown["succeeded"], shown["failed"]) == (48, reached + 8, 40 - reached)


def test_the_training_loop_on_the_platform_puts_trains_and_deploys_by_name(tmp_path, monkeypatch):
    """examples/training_loop --gpu L4: the same rounds, each call to the platform one that its own function takes, and
    the class one that a deploy takes. No call leaves this machine."""
    _needs("torch", "pydantic")
    api = pytest.importorskip("sequence_cloud.seq.api")
    if not hasattr(api, "volume_put"):
        pytest.skip("needs a sequence-cloud with volume_put")
    from sequence_cloud.seq.deploy import deployment_request

    monkeypatch.syspath_prepend(str(EXAMPLES / "training_loop"))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr("tempfile.tempdir", None)
    loop = importlib.import_module("loop")
    monkeypatch.setitem(sys.modules, "loop", loop)
    calls = []

    def asked(name, answers=lambda: None):
        takes = inspect.signature(getattr(api, name))

        def call(*args, **kwargs):
            calls.append((name, dict(takes.bind(*args, **kwargs).arguments)))
            return answers()
        return call

    @contextlib.contextmanager
    def connect(where, *, observe, move, record):
        calls.append(("connect", {"where": where, "record": record.name}))
        yield SimpleNamespace(act=lambda: np.zeros((10, 2), np.float32), move=lambda step, intervention=False: None,
                              end_episode=lambda success: None)

    versions = ["example-v1", "example-v2", "example-v3"]
    trained = iter(versions)
    monkeypatch.setattr(loop, "sequence_ai", SimpleNamespace(
        volume_put=asked("volume_put"), deploy=asked("deploy"), connect=connect,
        train=asked("train", lambda: next(trained))))
    loop.main_user(0, "L4")
    assert [name for name, _ in calls] == ["deploy", "connect", *["volume_put", "train", "deploy", "connect"] * 3]
    runs = [f"loop-example-round-{n}" for n in range(4)]
    assert [a["record"] for n, a in calls if n == "connect"] == runs
    assert [(a["name"], a["folder"].name) for n, a in calls if n == "volume_put"] == [(r, r) for r in runs[:3]]
    assert [a["dataset"] for n, a in calls if n == "train"] == [runs[:1], runs[:2], runs[:3]]
    assert [a["deployment"]["weights"] for n, a in calls if n == "deploy"] == [None, *versions]
    assert {a["where"] for n, a in calls if n == "connect"} == {deployment_request(loop.Reach_user, gpu="L4").name}
