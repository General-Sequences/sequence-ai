# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
examples/openpi_fast.py, the one file a user copies beside an openpi policy, and examples/serve_openpi_batched.py, which
serves with it:

- infer_batch: one call to the model for several observations, each its own answer in order, the dict infer() gives it;
  one observation sampled as infer() samples it; each its own noise, or the model's; padded to the sizes listed; the
  prompts' padding cut where several run together, each alone where one needs more; an image no observation shows left
  out, and openpi's preprocess_observation as before everywhere else; a PyTorch policy one at a time; a policy that is
  not openpi's refused; served by serve() in its batches.
- openpi's type check left out for openpi's observations alone.
- create_trained_policy and load_model (flax and jax themselves; the tests skip without them): each network's layers
  apart, answering what openpi's loop over the stacked weights answers, bit for bit, and so again after a retrace at
  other batch sizes; another flax model of the process and a model openpi loads itself, as before; loaded under the type
  check, called without; params read from params.load, and shared by a machine's copies; a loop openpi's code does not
  run, a checkpoint of more or of fewer layers than its config's, and a gemma.py of another nn, refused in plain words.

openpi is stood in for by small modules written as its code is (its gemma.py and siglip.py, its load and its check of
the params); jax is too in the first groups.

    python -m pytest -q tests/engine/test_openpi.py
    uv run --no-project --python 3.12 --with-editable . --with pytest --with flax==0.10.2 --with jax==0.5.3 \
        python -m pytest -q tests/engine/test_openpi.py       # all of it: flax and jax at openpi's own pins
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import types

import numpy as np
import pytest

EXAMPLES = pathlib.Path(__file__).resolve().parents[2] / "examples"
IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")   # openpi's model.IMAGE_KEYS


def _example(name: str, monkeypatch):
    """An example's file as its own module, as a policy beside it imports it: in sys.modules by its name, where flax's
    dataclasses read a module's own names."""
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fast(monkeypatch):
    """examples/openpi_fast.py, loaded afresh: nothing of another test's process-wide changes in it."""
    return _example("openpi_fast", monkeypatch)


def _register(monkeypatch, modules: dict) -> None:
    """Modules put in sys.modules for the test alone, each a parent's attribute too, as an import leaves them."""
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
        parent, _, child = name.rpartition(".")
        if parent in modules:
            setattr(modules[parent], child, module)


def _tree_map(f, tree, *rest):
    if isinstance(tree, dict):
        return {key: _tree_map(f, tree[key], *(other[key] for other in rest)) for key in tree}
    if isinstance(tree, (list, tuple)):
        return type(tree)(_tree_map(f, item, *(other[i] for other in rest)) for i, item in enumerate(tree))
    return f(tree, *rest)


@pytest.fixture
def openpi(monkeypatch):
    """jax and openpi as far as infer_batch reads them: jax's tree map, arrays and key split - the keys split recorded -
    and openpi's Observation and preprocess_observation, which takes the images `image_keys` names, in that order, and
    refuses an observation without one of them, as openpi's does.
    {openpi src/openpi/models/model.py:144-158 `image_keys: Sequence[str] = IMAGE_KEYS`; `if not
     set(image_keys).issubset(observation.images): raise ValueError(f"images dict missing keys: ...")`}"""
    splits = []

    def split(key):
        splits.append(key)
        return key + 1, 1000 + key

    def preprocess_observation(rng, observation, *, train=False, image_keys=IMAGE_KEYS, image_resolution=(224, 224)):
        if not set(image_keys).issubset(observation["image"]):
            raise ValueError(f"images dict missing keys: expected {image_keys}, got {list(observation['image'])}")
        return {**observation, "image": {key: observation["image"][key] for key in image_keys}}

    jnp = types.ModuleType("jax.numpy")
    jnp.asarray, jnp.stack = np.asarray, np.stack
    jax = types.ModuleType("jax")
    jax.tree = types.SimpleNamespace(map=_tree_map)
    jax.random = types.SimpleNamespace(split=split)
    model = types.ModuleType("openpi.models.model")
    model.IMAGE_KEYS, model.preprocess_observation = IMAGE_KEYS, preprocess_observation
    model.Observation = types.SimpleNamespace(from_dict=lambda batch: dict(batch))
    _register(monkeypatch, {"jax": jax, "jax.numpy": jnp, "openpi": types.ModuleType("openpi"),
                            "openpi.models": types.ModuleType("openpi.models"), "openpi.models.model": model})
    return types.SimpleNamespace(splits=splits, model=model)


class Policy:
    """openpi's Policy as infer() reads it. Its input transform makes π0.5's inputs of an observation {"state",
    "tokens", "seen"}: three pictures, the third masked out unless `seen`, and a prompt of `tokens` tokens padded to
    `length`, as openpi's tokenizer pads it. Its model takes the images openpi's preprocess_observation gives it, as
    π0's sample_actions does, and answers each row its state's sum plus its own noise - its row of `noise`, or half its
    row's number where it is given none; its output transform keeps 8 of each step's 32 numbers.
    {openpi src/openpi/models/pi0.py:225 `observation = _model.preprocess_observation(None, observation, train=False)`;
     src/openpi/models/tokenizer.py:35-38 `mask = [True] * tokens_len + padding`}"""

    def __init__(self, length: int = 200):
        self._rng = 7
        self._sample_kwargs = {"num_steps": 10}
        self.length = length
        self.calls = []

    def _input_transform(self, x):
        tokens, at = x.get("tokens", 10), np.arange(self.length)
        picture = np.zeros((2, 2, 3), np.uint8)
        return {"state": np.asarray(x["state"], np.float32) * 2, "image": {key: picture for key in IMAGE_KEYS},
                "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_,
                               "right_wrist_0_rgb": np.bool_(x.get("seen", False))},
                "tokenized_prompt": np.where(at < tokens, 100 + at, 0), "tokenized_prompt_mask": at < tokens}

    def _sample_actions(self, rng, observation, **kwargs):
        taken = sys.modules["openpi.models.model"].preprocess_observation(None, observation, train=False)
        state = np.asarray(observation["state"])
        self.calls.append({"rng": rng, "batch": len(state), "images": tuple(taken["image"]),
                           "prompt": np.asarray(observation["tokenized_prompt"]).shape, "observation": observation,
                           **kwargs})
        noise = kwargs.get("noise")
        noise = np.arange(len(state))[:, None, None] * 0.5 if noise is None else np.asarray(noise)
        return np.broadcast_to(state.sum(axis=1)[:, None, None], (len(state), 10, 32)) + noise

    def _output_transform(self, x):
        return {"state": x["state"], "actions": x["actions"][:, :8]}


def _states(n: int) -> list:
    return [{"state": np.full(4, float(i))} for i in range(n)]


def test_a_batch_samples_once_and_each_observation_gets_the_answer_infer_gives_it(fast, openpi):
    policy = Policy()
    answers = fast.infer_batch(policy, _states(3), sizes=(1, 2, 4))

    assert len(policy.calls) == 1                                              # one call to the model
    call = policy.calls[0]
    assert (call["rng"], call["batch"], call["num_steps"]) == (1007, 4, 10)     # a key split from the policy's; 3 → 4
    assert openpi.splits == [7] and policy._rng == 8                            # which moves on, as infer()'s does
    for i, answer in enumerate(answers):
        assert set(answer) == {"state", "actions", "policy_timing"}
        assert np.array_equal(answer["state"], np.full(4, 2.0 * i))             # its own row, transformed
        assert answer["actions"].shape == (10, 8)                               # through the output transform
        assert np.allclose(answer["actions"], 8.0 * i + 0.5 * i)                # its state and its own row's noise
        assert answer["policy_timing"]["infer_ms"] >= 0
    assert answers[0]["policy_timing"] == answers[2]["policy_timing"]           # the batch's time, shared


def test_one_observation_is_sampled_as_infer_samples_it(fast, openpi):
    """infer() makes a batch of one, splits the key and hands the noise on with an axis of one, the prompt whole: so
    here, but for the image no token sees. {openpi src/openpi/policies/policy.py:74-88 `jnp.asarray(x)[np.newaxis,
    ...]`; `if noise.ndim == 2: ... noise = noise[None, ...]`}"""
    policy = Policy()
    (answer,) = fast.infer_batch(policy, [{"state": np.ones(4), "tokens": 30}], [np.full((10, 32), 3.0)])
    call = policy.calls[0]
    assert (call["batch"], call["rng"], call["prompt"]) == (1, 1007, (1, 200))
    assert call["noise"].shape == (1, 10, 32) and np.all(call["noise"] == 3.0)
    assert call["images"] == IMAGE_KEYS[:2]                                     # the third, masked out, left out
    assert np.allclose(answer["actions"], 8.0 + 3.0)
    fast.infer_batch(policy, [{"state": np.ones(4)}], [np.full((1, 10, 32), 3.0)])   # a batch of one, as infer() takes
    assert policy.calls[1]["noise"].shape == (1, 10, 32)


def test_each_observation_keeps_its_own_noise_whichever_shared_its_batch(fast, openpi):
    policy = Policy()
    noises = [np.full((10, 32), float(k)) for k in (5, 6, 7)]
    together = fast.infer_batch(policy, _states(3), noises, sizes=(4,))
    sent = policy.calls[0]["noise"]
    assert sent.shape == (4, 10, 32) and sent.dtype == np.float32 and np.all(sent[3] == 7.0)   # padded with the last's
    alone = fast.infer_batch(policy, _states(3)[1:2], noises[1:2])
    assert np.array_equal(alone[0]["actions"], together[1]["actions"])
    # none given: the model draws them, each row its own
    drawn = fast.infer_batch(policy, [{"state": np.zeros(4)}] * 3, sizes=(4,))
    assert "noise" not in policy.calls[-1] and [float(a["actions"][0, 0]) for a in drawn] == [0.0, 0.5, 1.0]


@pytest.mark.parametrize("n, sizes, batches", [(1, (1, 2, 4), [1]), (3, (4, 2, 1), [4]), (3, (8, 8, 2), [8]),
                                               (9, (1, 2, 4), [4, 4, 1])])     # past the largest: in batches of it
def test_a_batch_is_padded_to_the_smallest_size_that_holds_it(fast, openpi, n, sizes, batches):
    policy = Policy()
    answers = fast.infer_batch(policy, _states(n), sizes=sizes)
    assert [call["batch"] for call in policy.calls] == batches
    assert [float(a["state"][0]) for a in answers] == [2.0 * i for i in range(n)]       # each its own, in order


def test_noises_are_one_each_and_sizes_one_or_more(fast, openpi):
    with pytest.raises(ValueError, match="2 noises for 3 observations"):
        fast.infer_batch(Policy(), _states(3), [np.zeros((10, 32))] * 2)
    with pytest.raises(ValueError, match="batch sizes of 1 or more"):
        fast.infer_batch(Policy(), _states(1), sizes=(0, 2))
    assert fast.infer_batch(Policy(), []) == []


@pytest.mark.parametrize("tokens, ran", [
    ((44,), [(1, 200)]),                                       # alone: its whole prompt
    ((44, 20, 64), [(4, 64)]),                                 # 64 hold them: three as a batch of four, on 64
    ((44, 65), [(1, 200), (1, 200)]),                          # 65 do not: each alone, whole
])
def test_several_run_as_one_without_their_prompts_padding(fast, openpi, tokens, ran):
    policy = Policy()
    noises = [np.full((10, 32), float(k)) for k in range(len(tokens))]
    answers = fast.infer_batch(policy, [{"state": np.zeros(4), "tokens": t} for t in tokens], noises)
    assert [float(a["actions"][0, 0]) for a in answers] == [float(k) for k in range(len(tokens))]   # in order
    assert [call["prompt"] for call in policy.calls] == ran
    rows = [(list(row), list(mask)) for call in policy.calls
            for row, mask in zip(call["observation"]["tokenized_prompt"], call["observation"]["tokenized_prompt_mask"])]
    for t, (row, mask) in zip(tokens, rows):                    # every token of it, masked as openpi masked it
        assert row[:t] == [100 + i for i in range(t)] and mask == [i < t for i in range(len(mask))]


def test_prompts_shorter_than_64_by_openpis_own_length_run_whole(fast, openpi):
    policy = Policy(length=48)
    fast.infer_batch(policy, [{"state": np.zeros(4), "tokens": 40}] * 2)
    assert policy.calls[0]["prompt"] == (2, 48)


def test_a_prompt_of_more_than_its_tokens_and_their_mask_is_not_cut(fast, openpi):
    """pi0-FAST's inputs carry their prompt's autoregressive and loss masks besides: its prompts run whole."""
    policy = Policy()
    transform = policy._input_transform
    policy._input_transform = lambda x: {**transform(x), "token_ar_mask": np.zeros(200, np.int32),
                                         "token_loss_mask": np.zeros(200, bool)}
    fast.infer_batch(policy, [{"state": np.zeros(4)}] * 2)
    assert policy.calls[0]["prompt"] == (2, 200)


def test_an_image_no_observation_shows_is_left_out_and_one_any_shows_stays(fast, openpi):
    policy = Policy()
    fast.infer_batch(policy, [{"state": np.zeros(4)}, {"state": np.zeros(4)}])
    fast.infer_batch(policy, [{"state": np.zeros(4)}, {"state": np.zeros(4), "seen": True}])
    assert [call["images"] for call in policy.calls] == [IMAGE_KEYS[:2], IMAGE_KEYS]
    assert set(policy.calls[0]["observation"]["image"]) == set(IMAGE_KEYS[:2])    # not even sent to the model
    # an image openpi's model does not take, seen: not taken, as before
    transform = policy._input_transform
    policy._input_transform = lambda x: {**transform(x), "image": {**transform(x)["image"], "extra": np.zeros(1)},
                                         "image_mask": {**transform(x)["image_mask"], "extra": np.True_}}
    fast.infer_batch(policy, [{"state": np.zeros(4)}] * 2)
    assert policy.calls[-1]["images"] == IMAGE_KEYS[:2]


def test_openpis_preprocess_observation_is_as_before_outside_infer_batch(fast, openpi):
    """Wrapped once infer_batch has run, it takes openpi's images in openpi's order, refuses an observation without one
    of them - a camera a transform forgot is never left out without a word - and takes no other."""
    fast.infer_batch(Policy(), _states(1))
    pre, picture = openpi.model.preprocess_observation, np.zeros((1, 2, 2, 3))
    with pytest.raises(ValueError, match="images dict missing keys"):
        pre(None, {"image": {key: picture for key in IMAGE_KEYS[:2]}})
    taken = pre(None, {"image": {"extra": picture, **{key: picture for key in reversed(IMAGE_KEYS)}}})
    assert tuple(taken["image"]) == IMAGE_KEYS
    fast.infer_batch(Policy(), _states(1))
    assert openpi.model.preprocess_observation is pre                             # wrapped once


def test_the_observations_are_copied_before_the_transforms(fast, openpi):
    policy = Policy()
    transform = policy._input_transform

    def in_place(x):
        x["state"] = x["state"] + 1                       # a transform that writes into what it is given
        return transform(x)

    policy._input_transform = in_place
    observation = {"state": np.zeros(4)}
    fast.infer_batch(policy, [observation])
    assert np.array_equal(observation["state"], np.zeros(4))


def test_a_pytorch_model_runs_one_observation_at_a_time_through_infer(fast):
    class TorchPolicy:
        _is_pytorch_model = True

        def __init__(self):
            self.seen = []

        def infer(self, observation, *, noise=None):
            self.seen.append((observation["i"], noise))
            return {"actions": observation["i"]}

    policy = TorchPolicy()
    assert fast.infer_batch(policy, [{"i": 1}, {"i": 2}]) == [{"actions": 1}, {"actions": 2}]
    assert fast.infer_batch(policy, [{"i": 3}], ["its noise"]) == [{"actions": 3}]
    assert policy.seen == [(1, None), (2, None), (3, "its noise")]


def test_what_is_not_an_openpi_policy_is_refused_naming_what_it_lacks(fast):
    class Other:
        def infer(self, observation):
            return observation

    with pytest.raises(TypeError, match="takes an openpi Policy .* this Other has no _input_transform, "
                                        "_output_transform, _sample_actions, _sample_kwargs, _rng"):
        fast.infer_batch(Other(), [{}])


def test_importing_it_imports_nothing_heavy_and_changes_nothing():
    """A policy imports it at its top: that alone loads no jax, flax, openpi, numpy or torch, and changes nothing; what
    it changes in openpi it changes as it loads a policy."""
    import subprocess

    script = ("import sys; sys.path.insert(0, sys.argv[1]); import openpi_fast; "
              "print(sorted(m for m in sys.modules if m.split('.')[0] in "
              "{'jax', 'flax', 'openpi', 'jaxtyping', 'numpy', 'torch'}))")
    done = subprocess.run([sys.executable, "-c", script, str(EXAMPLES)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "[]"


def test_openpis_observations_go_unchecked_and_every_other_class_keeps_its_check(fast, monkeypatch):
    """jaxtyping calls _check_dataclass_annotations by its module's name as each of its dataclasses is made; openpi's
    array_typing.py makes it read the whole call stack. {openpi src/openpi/shared/array_typing.py:34-43}"""
    checked = []
    decorator = types.ModuleType("jaxtyping._decorator")
    decorator._check_dataclass_annotations = lambda self, typechecker: checked.append(type(self).__name__)
    model = types.ModuleType("openpi.models.model")
    model.Observation = type("Observation", (), {})
    _register(monkeypatch, {"jaxtyping": types.ModuleType("jaxtyping"), "jaxtyping._decorator": decorator,
                            "openpi": types.ModuleType("openpi"), "openpi.models": types.ModuleType("openpi.models"),
                            "openpi.models.model": model})
    fast._skip_type_check()
    fast._skip_type_check()                                       # twice: one wrapper
    decorator._check_dataclass_annotations(model.Observation(), None)
    decorator._check_dataclass_annotations(type("Mine", (), {})(), None)
    assert checked == ["Mine"]


def test_served_with_batch_the_waiting_observations_reach_the_model_together(fast, openpi):
    """infer_batch as serve() calls it, with serve()'s batches: the observations that waited while the policy ran reach
    it together, none held for others, and each robot its own row back."""
    pytest.importorskip("sequence_ai.base")                 # serve() takes each robot's stream: it needs the contract
    import asyncio
    import json
    import threading

    from sequence_ai.engine.serve import App
    from sequence_ai.network import msgpack_io

    policy = Policy()
    gate, started, sample = threading.Event(), threading.Event(), policy._sample_actions

    def held_first(rng, observation, **kwargs):
        if not started.is_set():
            started.set()
            gate.wait(5)                            # the first act holds the policy while the others come
        return sample(rng, observation, **kwargs)

    policy._sample_actions = held_first

    async def go():
        app = App(lambda observations: fast.infer_batch(policy, observations, sizes=(1, 2, 4)), batch=[1, 2, 4])
        batcher, reached = app._batcher, []

        class Reached:                              # the app's batcher, counting the calls that reached it
            async def __call__(self, *args, **kwargs):
                reached.append(1)
                return await batcher(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(batcher, name)

        app._batcher = Reached()
        try:
            async def request(path, body, kind):
                sent: list = []
                parts = [body]

                async def receive():
                    return {"type": "http.request", "body": parts.pop(0) if parts else b"", "more_body": False}

                async def send(message):
                    sent.append(message)

                scope = {"type": "http", "method": "POST", "path": path,
                         "headers": [(b"content-length", str(len(body)).encode()), (b"content-type", kind),
                                     (b"accept", msgpack_io.MEDIA_TYPE.encode())]}
                await app(scope, receive, send)
                return sent[1]["body"]

            async def observe(i):                   # each robot's observation, on its own episode
                frame = {"seq": 0, "inputs": {"state": np.full(4, float(i))}}
                await request("/observe", msgpack_io.pack({"episode_id": f"robot{i}", "frames": [frame], "skipped": [],
                                                           "blocks": {}}), msgpack_io.MEDIA_TYPE.encode())

            async def act(i):                       # and its act after it
                call = json.dumps({"call": "act", "episode_id": f"robot{i}", "seq": 1}).encode()
                return msgpack_io.unpack(await request("/act", call, b"application/json"))["outputs"]

            await asyncio.gather(*(observe(i) for i in range(5)))
            first = asyncio.ensure_future(act(4))
            while not started.is_set():
                await asyncio.sleep(0.01)
            rest = [asyncio.ensure_future(act(i)) for i in range(4)]
            # the four wait for the policy, each in the batcher before it is let go: a loaded machine hands them over
            # slowly, and a fixed sleep let it go with three in (they were seen split 1, 2, 1)
            while len(reached) < 5:
                await asyncio.sleep(0.01)
            gate.set()
            return await asyncio.gather(*rest), await first
        finally:
            app.close()

    outputs, alone = asyncio.run(asyncio.wait_for(go(), 10))
    assert [c["batch"] for c in policy.calls] == [1, 4]      # the first alone; the four that waited for it, together
    assert [float(o["actions"][0, 0]) for o in outputs] == [8.0 * i + 0.5 * i for i in range(4)]
    assert float(alone["actions"][0, 0]) == 8.0 * 4


# --- create_trained_policy and load_model, on flax and jax themselves ------------------------------------------------

# A layer as openpi's are: wrapped by nn.remat, its last input `deterministic` a Python bool it branches on, an output
# for each layer beside what it carries on; and each run of its Python recorded.
LAYER = '''
import flax.linen as nn
import jax.numpy as jnp

TRACED = []


def _layer(deterministic_at):
    class Layer(nn.Module):
        width: int

        @nn.compact
        def __call__(self, x, *inputs):
            TRACED.append(self.name)
            *_, deterministic = inputs
            assert deterministic is True
            y = jnp.tanh(nn.Dense(self.width, name="mlp")(x))
            if len(inputs) > 1 and inputs[0] is not None:       # its own part of the cache, the mask whole
                y = y * inputs[1] + inputs[0][0] - inputs[0][1]
            return x + y, (y, 2 * y)

    return nn.remat(Layer, prevent_cse=False, static_argnums=(deterministic_at,))
'''
# openpi's gemma.py: nn.scan over its layers in setup, a cache with a part for each, the rest whole; `extra` is more of
# nn.scan's arguments, for a loop openpi's code does not run. {openpi src/openpi/models/gemma.py:359-377}
GEMMA = LAYER + '''

class Module(nn.Module):
    depth: int = 4
    extra: tuple = ()

    def setup(self):
        self.layers = nn.scan(_layer(4), variable_axes={"params": 0}, split_rngs={"params": True, "dropout": True},
                              in_axes=(0, nn.broadcast, nn.broadcast), length=self.depth, **dict(self.extra))(width=8)

    def __call__(self, x, cache=None, mask=1.0):
        return self.layers(x, cache, mask, True)
'''
# openpi's siglip.py: nn.scan in __call__, named by its caller. {openpi src/openpi/models/siglip.py:126-146}
SIGLIP = LAYER + '''

class Module(nn.Module):
    depth: int = 3

    @nn.compact
    def __call__(self, x):
        x, outs = nn.scan(_layer(2), variable_axes={"params": 0}, split_rngs={"params": True, "dropout": True},
                          in_axes=nn.broadcast, length=self.depth)(name="encoderblock", width=8)(x, True)
        return nn.LayerNorm(name="encoder_norm")(x), outs
'''


@pytest.fixture
def real(monkeypatch, tmp_path):
    """openpi's modules as far as loading reads them, on flax and jax themselves: gemma.py and siglip.py as above; its
    model module - restore_params (a checkpoint's params, in the dtype asked), a config whose load is openpi's
    BaseModelConfig.load (the model made under eval_shape, the params intersected with its own and checked against it,
    then put in), a model of the two networks through flax's nnx bridge, as π0's; its policy_config's
    create_trained_policy; and jaxtyping's _decorator. `save` writes a checkpoint, `own` loads as openpi itself does,
    `answer` runs a model jitted, as openpi's policy runs it.
    {openpi src/openpi/models/model.py:233-241 BaseModelConfig.load; src/openpi/models/pi0.py:73-91;
     src/openpi/policies/policy_config.py:57}"""
    jax = pytest.importorskip("jax")
    pytest.importorskip("flax")
    import jax.numpy as jnp
    from flax import nnx, traverse_util
    from flax.nnx import bridge

    def module(name, source=""):
        made = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, made)         # as an import leaves it, before its classes are made
        exec(compile(source, f"<{name}>", "exec", dont_inherit=True), made.__dict__)
        return made

    gemma, siglip = module("openpi.models.gemma", GEMMA), module("openpi.models.siglip", SIGLIP)
    model, policy_config = types.ModuleType("openpi.models.model"), types.ModuleType("openpi.policies.policy_config")
    decorator, checkpoints, restored, loaded_under = types.ModuleType("jaxtyping._decorator"), {}, [], []
    decorator._check_dataclass_annotations = lambda self, typechecker: None
    model.Observation = type("Observation", (), {})

    def restore_params(params_path, *, restore_type=None, dtype=None, sharding=None):
        restored.append(str(params_path))
        return jax.tree.map(lambda a: a if dtype is None else a.astype(dtype), checkpoints[str(params_path)])

    def check_pytree_equality(*, expected, got, check_shapes=False, check_dtypes=False):
        # openpi's check, in its words: the structure first, then each shape
        # {openpi src/openpi/shared/array_typing.py:64-89 "PyTrees have different structure:\n"; "Shape mismatch at"}
        want, have = traverse_util.flatten_dict(expected), traverse_util.flatten_dict(got)
        if set(want) != set(have):
            raise ValueError("PyTrees have different structure:\n" + "\n".join(
                f"   - at keypath '{'/'.join(key)}': expected {'a leaf' if key in want else 'none'}, got "
                f"{'a leaf' if key in have else 'none'}.\n" for key in sorted(set(want) ^ set(have))))
        for key in want if check_shapes else ():
            if want[key].shape != have[key].shape:
                raise ValueError(f"Shape mismatch at {key}: expected {want[key].shape}, got {have[key].shape}")

    class Model(nnx.Module):
        def __init__(self, config, rngs):
            x = jnp.zeros((1, 5, 8))
            llm = bridge.ToNNX(gemma.Module(depth=config.gemma, extra=config.extra))
            llm.lazy_init(x, rngs=rngs)
            img = bridge.ToNNX(siglip.Module(depth=config.siglip))
            img.lazy_init(x, rngs=rngs)
            self.PaliGemma = nnx.Dict(llm=llm, img=img)

        def __call__(self, x, cache=None):
            seen, by_layer = self.PaliGemma.img(x)
            return seen, by_layer, *self.PaliGemma.llm(seen, cache, 0.5)

    @dataclasses.dataclass(frozen=True)
    class Config:
        gemma: int = 4
        siglip: int = 3
        extra: tuple = ()

        def create(self, rng):
            return Model(self, nnx.Rngs(rng))

        def load(self, params, *, remove_extra_params=True):
            loaded_under.append(decorator._check_dataclass_annotations)
            made = nnx.eval_shape(self.create, jax.random.key(0))
            graphdef, state = nnx.split(made)
            if remove_extra_params:       # orbax's intersect_trees: the keys of both, the values of the last
                want = traverse_util.flatten_dict(state.to_pure_dict())
                params = traverse_util.unflatten_dict(
                    {k: v for k, v in traverse_util.flatten_dict(params).items() if k in want})
            check_pytree_equality(expected=state.to_pure_dict(), got=params, check_shapes=True, check_dtypes=False)
            state.replace_by_pure_dict(params)
            return nnx.merge(graphdef, state)

    def create_trained_policy(train_config, checkpoint_dir, **kwargs):
        made = train_config.model.load(model.restore_params(pathlib.Path(checkpoint_dir) / "params",
                                                            dtype=jnp.bfloat16))
        return types.SimpleNamespace(_model=made, _is_pytorch_model=False, kwargs=kwargs)

    model.restore_params, model.Config = restore_params, Config
    policy_config.create_trained_policy = create_trained_policy
    _register(monkeypatch, {"openpi": types.ModuleType("openpi"), "openpi.models": types.ModuleType("openpi.models"),
                            "openpi.models.gemma": gemma, "openpi.models.siglip": siglip,
                            "openpi.models.model": model, "openpi.policies": types.ModuleType("openpi.policies"),
                            "openpi.policies.policy_config": policy_config,
                            "jaxtyping": types.ModuleType("jaxtyping"), "jaxtyping._decorator": decorator})

    def save(config=Config(), name="checkpoint", orbax=False):
        """A checkpoint of `config`'s model, its params stacked as openpi saves them, in float32."""
        folder = tmp_path / name
        (folder / "params").mkdir(parents=True)
        if orbax:
            (folder / "params" / "_METADATA").write_text("{}")
        made = config.create(jax.random.key(1))
        checkpoints[str(folder / "params")] = nnx.state(made).to_pure_dict()
        return folder

    def own(config, folder):
        """The model as openpi itself loads it: its restore_params looked up on its module, as its create_trained_policy
        looks it up, whatever this file put there."""
        return config.load(model.restore_params(folder / "params", dtype=jnp.bfloat16))

    runs = {}

    def answer(made, batch, cache=False):
        """The model's answers to a batch of `batch`, jitted once for each model: a new batch size is traced anew."""
        graphdef, state = nnx.split(made)
        run = runs.setdefault(id(made), jax.jit(lambda state, x, kv: nnx.merge(graphdef, state)(x, kv)))
        rng = np.random.default_rng(batch)
        x = jnp.asarray(rng.standard_normal((batch, 5, 8)), jnp.float32)
        kv = tuple(jnp.asarray(rng.standard_normal((4, batch, 5, 8)), jnp.float32) for _ in range(2)) if cache else None
        return jax.tree.map(np.asarray, run(state, x, kv))

    def stacks(made):
        """Each param of the model by its path."""
        return traverse_util.flatten_dict(nnx.state(made).to_pure_dict())

    return types.SimpleNamespace(jax=jax, gemma=gemma, siglip=siglip, model=model, Config=Config, save=save, own=own,
                                 answer=answer, stacks=stacks, restored=restored, loaded_under=loaded_under,
                                 decorator=decorator)


def _same(a, b) -> bool:
    import jax

    return jax.tree.structure(a) == jax.tree.structure(b) and all(
        np.array_equal(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


@pytest.mark.parametrize("cache", [False, True])
def test_the_layers_apart_answer_what_openpis_loop_over_the_stack_does(fast, real, cache):
    folder = real.save()
    openpis = real.answer(real.own(real.Config(), folder), 2, cache)           # before anything of this file's
    policy = fast.create_trained_policy(types.SimpleNamespace(model=real.Config()), folder, sample_kwargs={"n": 1})
    real.gemma.TRACED.clear()
    real.siglip.TRACED.clear()
    assert _same(real.answer(policy._model, 2, cache), openpis)                 # bit for bit
    assert (real.gemma.TRACED, real.siglip.TRACED) == (["layer0"], ["layer0"])   # one trace for all the layers
    params = real.stacks(policy._model)
    layers = sorted({key[3] for key in params if key[2] in ("layers", "encoderblock")})
    assert layers == ["layer0", "layer1", "layer2", "layer3"]                  # gemma's four; siglip's three of them
    assert all(a.ndim == 1 + ("kernel" in key) for key, a in params.items() if "mlp" in key)   # no array a stack
    assert policy.kwargs == {"sample_kwargs": {"n": 1}}                        # openpi's own arguments, handed on


def test_after_a_retrace_at_other_batch_sizes_the_layers_are_apart_and_right(fast, real):
    """A batch size the model was not traced at runs linen's setup again: the layers are made apart again, where a
    scan put back after loading would loop over stacks the params no longer are."""
    folder = real.save()
    openpis = real.own(real.Config(), folder)
    policy = fast.create_trained_policy(types.SimpleNamespace(model=real.Config()), folder)
    for batch in (1, 3, 4):
        assert _same(real.answer(policy._model, batch, True), real.answer(openpis, batch, True)), batch


def test_another_flax_model_of_the_process_runs_its_scan_as_before(fast, real, monkeypatch):
    import flax.linen as nn

    gemma = types.ModuleType("mine")                   # a network of the user's own, its nn flax.linen
    monkeypatch.setitem(sys.modules, "mine", gemma)
    exec(compile(GEMMA, "<mine>", "exec", dont_inherit=True), gemma.__dict__)
    x = real.jax.numpy.ones((2, 5, 8))
    params = gemma.Module().init(real.jax.random.key(3), x)
    before = gemma.Module().apply(params, x)
    fast.create_trained_policy(types.SimpleNamespace(model=real.Config()), real.save())
    assert gemma.nn is nn and nn.scan.__module__.startswith("flax")
    again = gemma.Module().init(real.jax.random.key(3), x)
    assert _same(again, params) and "layer0" not in again["params"]["layers"]  # stacked, as flax's own scan keeps them
    assert _same(gemma.Module().apply(params, x), before)


def test_a_model_openpi_loads_itself_in_the_same_process_runs_as_before(fast, real):
    folder = real.save()
    first = real.own(real.Config(), folder)
    want = [real.answer(first, batch) for batch in (1, 2)]
    fast.create_trained_policy(types.SimpleNamespace(model=real.Config()), folder)
    second = real.own(real.Config(), folder)                                    # openpi's own load, after this file's
    assert not any(key[3].startswith("layer") for key in real.stacks(second) if key[2] == "layers")   # stacked
    assert all(_same(real.answer(second, batch), answer) for batch, answer in zip((1, 2), want))
    assert _same(real.answer(first, 4), real.answer(second, 4))                 # and traced anew, the same


def test_loading_twice_gives_gemma_and_siglip_one_nn(fast, real):
    folder = real.save()
    fast.create_trained_policy(types.SimpleNamespace(model=real.Config()), folder)
    nns = (real.gemma.nn, real.siglip.nn)
    fast.create_trained_policy(types.SimpleNamespace(model=real.Config()), folder)
    assert (real.gemma.nn, real.siglip.nn) == nns and nns[0].scan.__func__ is type(nns[0]).scan


def test_load_model_loads_as_create_trained_policy_loads(fast, real):
    folder = real.save()
    openpis = real.answer(real.own(real.Config(), folder), 2, True)
    made = fast.load_model(real.Config(), folder)
    assert _same(real.answer(made, 2, True), openpis) and ("PaliGemma", "llm", "layers", "layer3", "mlp", "bias") in \
        real.stacks(made)


def test_the_policy_loads_under_the_type_check_and_its_calls_go_without(fast, real):
    check = real.decorator._check_dataclass_annotations
    fast.create_trained_policy(types.SimpleNamespace(model=real.Config()), real.save())
    assert real.loaded_under == [check]                                         # loaded under openpi's check
    assert real.decorator._check_dataclass_annotations(real.model.Observation(), None) is None
    assert real.decorator._check_dataclass_annotations is not check             # its calls go without


@pytest.mark.parametrize("extra, said", [((("reverse", True),), "reverse=True"), ((("unroll", 2),), "unroll=2")])
def test_a_loop_openpis_code_does_not_run_is_refused_in_plain_words(fast, real, extra, said):
    """gemma.py is the user's to change: a loop of theirs the other way round, or unrolled, is refused where it would
    be run apart, and runs as flax runs it where it is loaded by openpi's own code."""
    config = real.Config(extra=extra)
    folder = real.save(config)
    with pytest.raises(fast.OpenpiMismatch, match=f"openpi.models.gemma's nn.scan of its layers: .* finds {said}. "
                                                  ".*from openpi.policies.policy_config import create_trained_policy"):
        fast.create_trained_policy(types.SimpleNamespace(model=config), folder)
    real.answer(real.own(config, folder), 2)


def test_a_checkpoint_of_more_layers_than_its_config_is_refused_as_openpi_refuses_it(fast, real):
    folder = real.save(real.Config(gemma=5))
    with pytest.raises(ValueError, match="Shape mismatch"):                     # openpi's own: a stack of 5, not 4
        real.own(real.Config(), folder)
    with pytest.raises(fast.OpenpiMismatch, match="the checkpoint's PaliGemma/llm/layers/mlp/(kernel|bias): this file "
                                                  "reads as many layers as the model built from this config has there, "
                                                  "and finds 5 layers, where the model has 4"):
        fast.create_trained_policy(types.SimpleNamespace(model=real.Config()), folder)


def test_a_checkpoint_of_fewer_layers_is_refused_with_openpis_words_in_plain_ones(fast, real):
    folder = real.save(real.Config(gemma=3))
    with pytest.raises(fast.OpenpiMismatch, match="openpi's check of the checkpoint's params .* PyTrees have different "
                                                  "structure.*layer3.*import create_trained_policy") as raised:
        fast.create_trained_policy(types.SimpleNamespace(model=real.Config()), folder)
    assert str(raised.value.__cause__).startswith("PyTrees have different structure")


def test_a_gemma_whose_nn_is_not_flax_linen_is_refused(fast, real):
    folder = real.save()
    real.gemma.nn = types.SimpleNamespace(scan=None)
    with pytest.raises(fast.OpenpiMismatch, match="openpi.models.gemma.nn: this file reads flax.linen there"):
        fast.create_trained_policy(types.SimpleNamespace(model=real.Config()), folder)


def test_the_params_are_read_from_params_load_beside_the_checkpoint(fast, real):
    from sequence_ai.engine import load

    folder = real.save()
    openpis = real.answer(real.own(real.Config(), folder), 2)
    stacked = real.restored and real.model.restore_params(folder / "params", dtype=real.jax.numpy.bfloat16)
    load.pack({"/".join(key): np.asarray(a) for key, a in
               __import__("flax").traverse_util.flatten_dict(stacked).items()}, folder / "params.load")
    real.restored.clear()
    policy = fast.create_trained_policy(types.SimpleNamespace(model=real.Config()), folder)
    assert real.restored == [] and _same(real.answer(policy._model, 2), openpis)   # read from the file alone
    load.pack({"/".join(key): np.asarray(a, np.float32) for key, a in
               __import__("flax").traverse_util.flatten_dict(stacked).items()}, folder / "params.load")
    fast.create_trained_policy(types.SimpleNamespace(model=real.Config()), folder)
    assert real.restored == [str(folder / "params")]                             # float32: not read in its place


def test_a_machines_copies_share_one_copy_of_the_params(fast, real, monkeypatch, tmp_path):
    folder = real.save(orbax=True)
    openpis = real.answer(real.own(real.Config(), folder), 2)
    monkeypatch.setenv("SEQ_REPLICAS", "2")
    monkeypatch.setenv("SEQ_JIT_CACHE_DIR", str(tmp_path / "kept"))
    real.restored.clear()
    first = fast.create_trained_policy(types.SimpleNamespace(model=real.Config()), folder)
    saved = list((tmp_path / "kept" / "params-bf16").glob("*/params.load"))
    second = fast.create_trained_policy(types.SimpleNamespace(model=real.Config()), folder)
    assert real.restored == [str(folder / "params")] and len(saved) == 1       # restored once, by the first copy
    assert _same(real.answer(first._model, 2), openpis) and _same(real.answer(second._model, 2), openpis)


def test_a_server_started_again_has_the_larger_batches_ready_before_they_are_needed(tmp_path):
    """A restarted server reads cached programs for sizes two and four after its first answer. Size eight still traces
    on demand. The cold start reads nothing ahead and the answers from both starts are identical in this fixture."""
    pytest.importorskip("jax")
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("JAX_")}, "JAX_PLATFORMS": "cpu",
           "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "jax"), "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0.2",
           "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "0"}

    def start(*calls):
        ran = subprocess.run([sys.executable, str(EXAMPLES.parent / "tests" / "engine" / "_openpi_read_ahead.py"),
                              *map(str, calls)], env=env, capture_output=True, text=True, timeout=240)
        assert ran.returncode == 0, ran.stderr[-3000:]
        return json.loads(ran.stdout.splitlines()[-1])

    first = start(1, 2, 4, 8)
    assert (first["started"], first["ready"], first["traced"]) == (0, [1], [1, 2, 4, 8])
    again = start(1, 2, 4, 1, 8)
    assert again["started"] == 1 and again["ready"] == [1, 2, 4], again
    assert again["traced"] == [1, 2, 4, 8]                      # the calls of two and of four traced nothing
    assert [again["answers"][i] for i in (0, 1, 2, 4)] == first["answers"]
