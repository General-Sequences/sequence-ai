# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
One start of a server that runs examples/openpi_fast.py (tests/engine/test_openpi.py runs it twice, on one JAX cache):
`python _openpi_read_ahead.py <observations in each call> ...` calls infer_batch with each number of observations in
turn, waits for what the first call started, and prints, as JSON: the batch sizes its model was traced at once that had
ended, those it was traced at in all, whether it started anything, and each call's answers.

openpi is stood in for by what infer_batch reads, its model jitted as openpi's nnx_utils.module_jit jits one: deep
enough that JAX keeps its program. {openpi src/openpi/shared/nnx_utils.py `return jitted_fn(state, *args, **kwargs)`}
"""
import importlib.util
import json
import pathlib
import sys
import threading
import types

import jax
import jax.numpy as jnp
import numpy as np

KEYS = ("base_0_rgb", "left_wrist_0_rgb")
TRACED: list = []


def _sample(state, rng, observation, *, num_steps, noise):
    TRACED.append(int(observation["state"].shape[0]))
    taken = sys.modules["openpi.models.model"].preprocess_observation(None, observation, train=False)
    x = noise + observation["state"][:, None, :] + len(taken["image"]) + observation["tokenized_prompt"].sum() * 0.0
    for _ in range(300):                                   # a program of a second's compiling or so
        x = jnp.tanh(x @ state["w"]) + 0.1 * x
    return x


def module_jit(fun, state):
    jitted_fn = jax.jit(fun)

    def wrapper(*args, **kwargs):
        return jitted_fn(state, *args, **kwargs)

    return wrapper


class Policy:
    def __init__(self):
        self._rng, self._sample_kwargs = jax.random.key(0), {"num_steps": 10}
        self._sample_actions = module_jit(_sample, {"w": jnp.eye(8) * 0.5})

    def _input_transform(self, x):
        return {"state": np.asarray(x["state"], np.float32), "image": {k: np.zeros((4, 4, 3), np.uint8) for k in KEYS},
                "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.False_},
                "tokenized_prompt": np.ones(200, np.int32), "tokenized_prompt_mask": np.arange(200) < 20}

    def _output_transform(self, x):
        return x


def main() -> None:
    model = types.ModuleType("openpi.models.model")

    def preprocess_observation(rng, observation, *, train=False, image_keys=KEYS):
        return {**observation, "image": {key: observation["image"][key] for key in image_keys}}

    model.preprocess_observation = preprocess_observation
    model.Observation = types.SimpleNamespace(from_dict=dict)
    for name in ("openpi", "openpi.models"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["openpi"].models, sys.modules["openpi.models"].model = sys.modules["openpi.models"], model
    sys.modules["openpi.models.model"] = model
    spec = importlib.util.spec_from_file_location(
        "openpi_fast", pathlib.Path(__file__).resolve().parents[2] / "examples" / "openpi_fast.py")
    fast = importlib.util.module_from_spec(spec)
    sys.modules["openpi_fast"] = fast
    spec.loader.exec_module(fast)

    policy, answers, begun = Policy(), [], []
    for n in map(int, sys.argv[1:]):
        noises = [np.full((3, 8), float(i), np.float32) for i in range(n)]
        got = fast.infer_batch(policy, [{"state": np.full(8, float(i))} for i in range(n)], noises, sizes=(1, 2, 4, 8))
        answers.append([np.asarray(a["actions"]).tolist() for a in got])
        if not begun:
            threads = [t for t in threading.enumerate() if t.name == "openpi-fast-read-ahead"]
            for thread in threads:
                thread.join(120)
            begun = [len(threads), sorted(TRACED)]
    print(json.dumps({"started": begun[0], "ready": begun[1], "traced": sorted(TRACED), "answers": answers}))


if __name__ == "__main__":
    main()
