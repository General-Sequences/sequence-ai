# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
openpi_fast.py - openpi's π0 and π0.5 served faster: the same model and the same operations, answered sooner. Put this
file beside your policy.py and import from it where you imported openpi's create_trained_policy; you do not need to
change anything in it. It needs openpi, as your policy does; with sequence-ai installed it also reads the weights
faster.

    from openpi_fast import create_trained_policy, infer_batch  # was: from openpi.policies.policy_config import ...

    policy = create_trained_policy(config, checkpoint_dir)      # openpi's arguments, openpi's Policy
    answers = infer_batch(policy, observations)                 # [policy.infer(o) for o in observations], one pass
    answers = infer_batch(policy, observations, noises)         # each with its own (action_horizon, action_dim) noise

    model = load_model(model_config, checkpoint_dir)            # a Policy you build yourself: its model, loaded as
                                                                # model_config.load(restore_params(...)) loads it

In one sentence: create_trained_policy runs openpi's own create_trained_policy → while it loads, the params come from a
contiguous file beside the checkpoint where there is one, each array holding all of a network's layers is taken apart
into one array a layer, and openpi's gemma.py and siglip.py run their layers one after another on those → once it is
loaded, openpi's type check of each observation is left out → infer_batch passes each observation through the policy's
input transform, leaves out an image that no observation of the batch shows, cuts the padding off the prompts where
several run together, stacks them in memory, pads them to one of `sizes`, samples them in one call, and passes each row
through the output transform → a server started again reads the programs of the larger batches from JAX's cache as soon
as it has answered one observation.

Measured on an NVIDIA L4, π0.5 on DROID, one action at a time: 178 ms (the median of 19) with openpi's own loading and
a batch function that already left out the unseen camera, 122 ms (the median of 16) with this file; the General
Sequences platform then seated four robots on one L4 where it seated two.

WHY layers apart: openpi keeps a network's layers' weights stacked in one array per weight and runs the layers as a
loop (flax's nn.scan) that first copies each layer's weights out of the stack. Run one after another, each on arrays of
its own, there is nothing to copy, and XLA plans the network as a whole: 162 ms → 122 ms of the above.
WHY the type check goes: openpi checks the types in each observation it makes by reading the process's whole call
stack (16 ms of an action's 178 on an L4); the actions are the same, bit for bit, without it.
WHY an image and the prompts' padding are left out: they are masked, so no token attends to them, and their positions
are counted from the mask: the model computes the same actions on fewer tokens.
WHY a lone observation keeps its whole prompt, and so do several where one prompt is longer, each alone: that is the
shape a server warmed up on one observation has compiled, so no robot's action waits for a compilation.

WHY the larger batches' programs are read ahead: JAX traces the model again for each batch size before it reads the
program from its cache, some 5 s on an L4, in the first call of that size - the first two robots to act together stood
still for it.

What changes in the answers: the operations are the same, but XLA compiles another layout with other kernels, so the
actions are not the same bits. Measured on the same L4 against the code before, they differed by at most 0.0015 for
one action, 0.0023 for two together and 0.0077 for four (an action's values are about 0.04 in the median), where
openpi's own code, compiled a second time, differs from itself by 0.0015 for one and 0.0022 for two. One compiled
program gives the same actions every time, bit for bit.

What it changes in the process: only openpi, and only for the models this file loads. Its first load gives openpi's
gemma.py and siglip.py a `nn` of their own, whose `scan` runs a model's layers apart where the model was loaded apart
and is flax's own scan for every other model (flax.linen itself is left as it is), and an openpi restore_params that
gives the params apart only to a load of this file's, in its thread; once loaded, openpi's Observation is made without
its type check. infer_batch lets openpi's preprocess_observation leave out the images it left out of its batch, and
nothing else. Importing this file changes nothing.

Where your openpi is not the one this file reads - a gemma.py or siglip.py changed, another version - it raises
OpenpiMismatch, saying where, what it expected and what it found, and never runs a model differently without a word:
load with openpi's own create_trained_policy instead (`from openpi.policies.policy_config import
create_trained_policy`).

Adapted from Physical-Intelligence/openpi src/openpi/policies/policy.py (Apache-2.0): infer_batch is its Policy.infer
for a list of observations, and create_trained_policy calls its create_trained_policy
(src/openpi/policies/policy_config.py). It reads what infer() reads, which openpi keeps private (_input_transform,
_sample_actions, _sample_kwargs, _rng, _output_transform).
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import logging
import os
import threading
import time

__all__ = ["create_trained_policy", "infer_batch", "load_model", "OpenpiMismatch"]

PROMPT_TOKENS = 64          # the prompt tokens several observations run on together: some 20 words and a robot's state
READ_AHEAD = 4              # the batches made ready before they are needed: up to this many observations
STACKED = ("layers", "encoderblock")  # where gemma.py and siglip.py keep their layers' weights, stacked
READS = ("_input_transform", "_output_transform", "_sample_actions", "_sample_kwargs", "_rng")  # what infer() reads
# While this file loads a model, in the thread that loads it: the stacks of layers it took apart, else None.
_LOADING = contextvars.ContextVar("openpi_fast_loading", default=None)
# The images infer_batch left out of the batch it samples, for openpi's preprocess_observation (_see_present_images).
_LEFT_OUT = contextvars.ContextVar("openpi_fast_left_out", default=frozenset())
_MADE: dict = {}            # the linen module _Linen.scan makes, defined once flax is imported
_READ: list = []            # one for each program JAX read from its cache on disk, since _read_from_cache first asked
_CALLED: set = set()        # the policies infer_batch has called, by id


class OpenpiMismatch(RuntimeError):
    """openpi is not as this file reads it: the message says where, what it expected, what it found, and how to load
    with openpi's own create_trained_policy instead."""


def create_trained_policy(train_config, checkpoint_dir, **kwargs):
    """openpi's `create_trained_policy(train_config, checkpoint_dir, **kwargs)` - the same arguments, the same Policy
    back - loaded faster and answering sooner: its params from params.load beside the checkpoint where there is one
    (_params), each network's layers apart (_layers_apart, _apart), and openpi's type check of each observation left out
    once it is loaded (_skip_type_check). A PyTorch checkpoint (model.safetensors) loads as openpi loads it.
    OpenpiMismatch where openpi is not as this file reads it.
    {openpi src/openpi/policies/policy_config.py:57
     `model = train_config.model.load(_model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16))`}"""
    from openpi.models import model as _model
    from openpi.policies import policy_config

    # openpi's own function, while its restore_params and its two networks' nn.scan are this file's
    with _loading(_model) as split:
        policy = policy_config.create_trained_policy(train_config, checkpoint_dir, **kwargs)
    if not getattr(policy, "_is_pytorch_model", False):
        _all_layers_loaded(policy._model, split)
    _skip_type_check()                  # loaded under openpi's check; its calls go without
    return policy


def load_model(model_config, checkpoint_dir):
    """openpi's `model_config.load(restore_params(<checkpoint_dir>/params, dtype=jnp.bfloat16))` - the model
    create_trained_policy puts in a Policy - loaded as create_trained_policy here loads it: for a Policy you build
    yourself, with transforms of your own. OpenpiMismatch where openpi is not as this file reads it."""
    import pathlib

    import jax.numpy as jnp
    from openpi.models import model as _model

    with _loading(_model) as split:
        # restore_params is the one _loading put in place: the params apart, for this load
        model = model_config.load(_model.restore_params(pathlib.Path(checkpoint_dir) / "params", dtype=jnp.bfloat16))
    _all_layers_loaded(model, split)
    _skip_type_check()
    return model


def infer_batch(policy, observations, noises=None, sizes=(1, 2, 4, 8, 16)):
    """A list of observations → the list of what `policy.infer` answers each, in order, from one forward pass: each
    observation through the policy's input transform, as infer() does; an image masked out in every one of them left
    out; where several run together, their prompts on their first 64 tokens (or openpi's own length, if shorter) - and
    where one prompt needs more, each observation alone, on all of them; stacked in memory and padded to the smallest of
    `sizes` that holds them, with copies of the last; sampled once, with a key split from the policy's own as infer()
    splits it; each row through the output transform. More observations than the largest size run in batches of it.
    One observation is computed as `policy.infer` computes it.

    `noises`: None, and the model draws a separate flow-matching noise row for each observation. You can also supply
    one noise array per observation, of shape (action_horizon, action_dim), as `policy.infer(observation, noise=...)`
    takes it.

    `sizes` are the batch sizes the model is compiled at: each new size compiles once, on its first call. Each answer's
    `policy_timing.infer_ms` is its batch's time in the model, until the actions are read back (infer() measures the
    call alone, which with JAX returns before the actions are computed).

    A PyTorch policy answers one observation at a time, through `policy.infer` itself. TypeError for a policy without
    what infer() reads; OpenpiMismatch where openpi is not as this file reads it.
    {openpi src/openpi/policies/policy.py:68-106 Policy.infer: `inputs = jax.tree.map(lambda x: x, obs)`;
     `self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)`;
     `outputs = self._output_transform(outputs)`; `outputs["policy_timing"] = {"infer_ms": model_time * 1000}`}"""
    observations = list(observations)
    if noises is not None:
        noises = list(noises)
        if len(noises) != len(observations):
            raise ValueError(f"infer_batch: {len(noises)} noises for {len(observations)} observations: give one "
                             "noise for each observation, or none")
    sizes = sorted({int(size) for size in sizes})
    if not sizes or sizes[0] < 1:
        raise ValueError(f"infer_batch: sizes={sizes!r}: batch sizes of 1 or more")
    if not observations:
        return []
    if getattr(policy, "_is_pytorch_model", False):        # no batched path for openpi's PyTorch model here
        if noises is None:
            return [policy.infer(observation) for observation in observations]
        return [policy.infer(observation, noise=noise) for observation, noise in zip(observations, noises)]
    missing = [name for name in READS if not hasattr(policy, name)]
    if missing:
        raise TypeError(f"infer_batch() takes an openpi Policy (openpi.policies.policy.Policy), whose infer() it runs "
                        f"on a batch; this {type(policy).__name__} has no {', '.join(missing)}")
    if len(observations) > sizes[-1]:                      # more than the largest size: in batches of it
        step = sizes[-1]
        return [answer for at in range(0, len(observations), step)
                for answer in infer_batch(policy, observations[at:at + step],
                                          None if noises is None else noises[at:at + step], sizes)]
    import jax
    from openpi.models import model as _model

    _see_present_images(_model)
    # a copy of each, as infer() makes: the transforms may change what they are given
    inputs = [policy._input_transform(jax.tree.map(lambda x: x, observation)) for observation in observations]
    if len(inputs) > 1 and _plain_prompt(inputs[0]) and any(_prompt_needs_more(x) for x in inputs):
        # one prompt needs more than several run on: each observation alone, on its whole prompt
        return [answer for i, x in enumerate(inputs)
                for answer in _sample(policy, [x], None if noises is None else [noises[i]], sizes)]
    return _sample(policy, inputs, noises, sizes)


def _sample(policy, inputs: list, noises, sizes: list) -> list:
    """infer_batch's one forward pass, of inputs the policy's input transform made: stacked as one batch (_batch),
    sampled once, each row through the output transform with the batch's time."""
    import jax
    import numpy as np
    from openpi.models import model as _model

    batch, kwargs, left_out = _batch(policy, inputs, noises, next(s for s in sizes if s >= len(inputs)))
    policy._rng, rng = jax.random.split(policy._rng)        # the policy's key moves on, as infer() moves it
    first = id(policy) not in _CALLED
    _CALLED.add(id(policy))
    read, started = _read_from_cache(), time.monotonic()
    shown = _LEFT_OUT.set(left_out)                         # what openpi's preprocess_observation is to do without
    try:
        actions = policy._sample_actions(rng, _model.Observation.from_dict(batch), **kwargs)
    finally:
        _LEFT_OUT.reset(shown)
    actions = np.asarray(actions)                           # waits for them
    took_ms = (time.monotonic() - started) * 1000
    if first and len(inputs) == 1 and _read_from_cache() > read:     # compiled by an earlier process: the larger too
        threading.Thread(target=_read_ahead, args=(policy, inputs, noises, sizes), daemon=True,
                         name="openpi-fast-read-ahead").start()
    state = np.asarray(batch["state"])
    answers = []
    for i in range(len(inputs)):
        answer = policy._output_transform({"state": state[i], "actions": actions[i]})
        answer["policy_timing"] = {"infer_ms": took_ms}
        answers.append(answer)
    return answers


def _batch(policy, inputs: list, noises, size: int) -> tuple:
    """Inputs as one batch of `size`: the images none of them shows left out, several on the first PROMPT_TOKENS of
    their prompts, stacked in memory and padded - (the batch, what the model is called with besides, the names of the
    images left out)."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    n = len(inputs)
    inputs, left_out = _without_unseen(inputs)
    if n > 1 and _plain_prompt(inputs[0]):
        keep = min(PROMPT_TOKENS, len(inputs[0]["tokenized_prompt"]))
        inputs = [{**x, "tokenized_prompt": x["tokenized_prompt"][:keep],
                   "tokenized_prompt_mask": x["tokenized_prompt_mask"][:keep]} for x in inputs]
    inputs += [inputs[-1]] * (size - n)                     # padded with copies of the last, answered to no one
    batch = jax.tree.map(lambda *rows: jnp.asarray(np.stack(rows)), *inputs)   # stacked in memory, then sent at once
    kwargs = dict(policy._sample_kwargs)
    if noises is not None:
        rows = [_one_noise(np, noise) for noise in noises]
        kwargs["noise"] = jnp.asarray(np.stack(rows + [rows[-1]] * (size - n)))
    return batch, kwargs, left_out


def _read_ahead(policy, inputs: list, noises, sizes: list) -> None:
    """The programs of the larger batches, up to READ_AHEAD observations, read from JAX's cache on disk before any is
    needed: each takes some seconds, most of them JAX tracing the model again, and the first observations to come
    together waited for them. `inputs` and `noises` are one observation's, to make each batch of; no batch is computed.
    On a thread of its own, started by a policy's first call where that read its own program from the cache - a server
    started again - and over at the first size the cache does not hold. That size compiles on its first call."""
    from openpi.models import model as _model

    try:
        # the jitted function and the model's state, which openpi keeps in its wrapper alone
        # {openpi src/openpi/shared/nnx_utils.py module_jit: `return jitted_fn(state, *args, **kwargs)`}
        call = policy._sample_actions
        kept = dict(zip(call.__code__.co_freevars, (cell.cell_contents for cell in call.__closure__)))
        for size in (s for s in sizes if 1 < s <= READ_AHEAD):
            read, started = _read_from_cache(), time.monotonic()
            batch, kwargs, left_out = _batch(policy, inputs * size, noises and list(noises) * size, size)
            shown = _LEFT_OUT.set(left_out)
            try:
                kept["jitted_fn"].lower(
                    kept["state"], policy._rng, _model.Observation.from_dict(batch), **kwargs
                ).compile()
            finally:
                _LEFT_OUT.reset(shown)
            if _read_from_cache() == read:
                return
            logging.getLogger(__name__).info("a batch of %d is ready: its program read in %.1f s", size,
                                             time.monotonic() - started)
    except Exception as exc:  # noqa: BLE001 - openpi or JAX not as this reads them: each size at its first call, as before
        logging.getLogger(__name__).debug("no larger batch's program was read ahead: %s", exc)


def _read_from_cache() -> int:
    """How many programs JAX has read from its cache on disk since this was first asked."""
    import jax

    if not _READ:
        _READ.append("asked")
        listen = getattr(getattr(jax, "monitoring", None), "register_event_listener", lambda heard: None)
        listen(lambda event, **_: _READ.append(event) if event == "/jax/compilation_cache/cache_hits" else None)
    return len(_READ)


def _one_noise(np, noise):
    """One observation's noise as infer() takes it - (action_horizon, action_dim), or that with a batch of one - as a
    row of the batch's."""
    noise = np.asarray(noise, dtype=np.float32)
    return noise[0] if noise.ndim == 3 and noise.shape[0] == 1 else noise


def _plain_prompt(x) -> bool:
    """Whether an input transform's output holds π0's and π0.5's prompt alone - its tokens and their mask - whose
    padding several observations can run without. pi0-FAST's prompt holds more than these two, and runs whole."""
    return (x.get("tokenized_prompt") is not None and x.get("tokenized_prompt_mask") is not None
            and x.get("token_ar_mask") is None and x.get("token_loss_mask") is None)


def _prompt_needs_more(x) -> bool:
    """Whether a prompt holds more tokens than several observations run on: openpi pads every prompt to the model's
    max_token_len, its padding masked out and last.
    {openpi src/openpi/models/tokenizer.py:35-38 `mask = [True] * tokens_len + padding`}"""
    import numpy as np

    return bool(np.asarray(x["tokenized_prompt_mask"])[PROMPT_TOKENS:].any())


def _without_unseen(inputs: list) -> tuple:
    """The inputs without an image masked out in every one of them, and the names of the images left out. A DROID or
    LIBERO observation gives π0.5 three camera slots and fills the third with zeros, masked out: no token attends to it,
    and the positions of the others are counted from the mask, so the model computes the same actions without it, on
    fewer tokens. An image that any input shows stays, in all of them.
    {openpi src/openpi/policies/droid_policy.py:51 `image_masks = (np.True_, np.True_, np.False_)`;
     src/openpi/models/pi0.py:236 `positions = jnp.cumsum(prefix_mask, axis=1) - 1`}"""
    masks = [x.get("image_mask") for x in inputs]
    if not masks or any(m is None for m in masks):          # inputs without masks: every image is seen
        return inputs, frozenset()
    # masked out in every input; a name missing from an input's masks counts as seen there
    unseen = frozenset(k for k in masks[0] if not any(bool(m.get(k, True)) for m in masks))
    if not unseen:
        return inputs, unseen
    return [{**x, "image": {k: v for k, v in x["image"].items() if k not in unseen},
             "image_mask": {k: v for k, v in x["image_mask"].items() if k not in unseen}} for x in inputs], unseen


def _see_present_images(model) -> None:
    """openpi's preprocess_observation, given no image_keys, takes every image of its default (IMAGE_KEYS) and refuses
    an observation without one of them. From here on, given none, it takes them without those infer_batch left out of
    the batch it is sampling (_LEFT_OUT), in their order: everywhere else exactly as before, an image missing from an
    observation refused as before. openpi's models look it up on its module each time they are traced, so it reaches
    every batch size. Once a process.
    {openpi src/openpi/models/model.py:156 `if not set(image_keys).issubset(observation.images):`;
     src/openpi/models/pi0.py:225 `observation = _model.preprocess_observation(None, observation, train=False)`}"""
    import inspect

    pre = model.preprocess_observation
    if getattr(pre, "openpi_fast", False):                  # this process did it already
        return
    try:
        default = tuple(inspect.signature(pre).parameters["image_keys"].default)
    except (KeyError, TypeError, ValueError):
        raise _mismatch("openpi.models.model.preprocess_observation",
                        "a keyword image_keys, a list of names by default", "none") from None

    @functools.wraps(pre)
    def present(rng, observation, *, image_keys=None, **kwargs):
        # given none: openpi's default, without what infer_batch left out of the batch being traced
        if image_keys is None:
            left_out = _LEFT_OUT.get()
            image_keys = tuple(key for key in default if key not in left_out)
        return pre(rng, observation, image_keys=image_keys, **kwargs)

    present.openpi_fast = True
    model.preprocess_observation = present


def _skip_type_check() -> None:
    """From here on, openpi's Observation is made without jaxtyping's check of its fields' types, which openpi's
    array_typing.py makes read the process's whole call stack each time: 16 ms of an action's 178 on an L4. The actions
    are the same, bit for bit. Every other class keeps its check. Once a process.
    {openpi src/openpi/shared/array_typing.py:34-43 `for frame in inspect.stack()`;
     `jaxtyping._decorator._check_dataclass_annotations = _check_dataclass_annotations`}"""
    import jaxtyping._decorator as decorator
    from openpi.models import model as _model  # imports array_typing, whose check is put in place first

    check = getattr(decorator, "_check_dataclass_annotations", None)   # jaxtyping calls it by this name
    if check is None:
        raise _mismatch("jaxtyping._decorator", "_check_dataclass_annotations, which openpi replaces", "none")
    if getattr(check, "skips", None) is _model.Observation:  # this process did it already
        return

    @functools.wraps(check)
    def checked(self, *args, **kwargs):
        if isinstance(self, _model.Observation):             # openpi's observation alone goes unchecked
            return None
        return check(self, *args, **kwargs)

    checked.skips = _model.Observation
    decorator._check_dataclass_annotations = checked


@contextlib.contextmanager
def _loading(model):
    """While this file loads a model in this thread: openpi's gemma.py and siglip.py make its layers apart
    (_layers_apart) and its restore_params gives their params apart (_restore_apart), the stacks taken apart put in the
    list this yields. openpi's check of the params against the model, failing, becomes OpenpiMismatch."""
    _layers_apart()
    _restore_apart(model)
    split: list = []
    loading = _LOADING.set(split)
    try:
        yield split
    except ValueError as exc:
        said = _openpis_check(exc)
        if said is None:                                     # not openpi's check: its own error, as it is
            raise
        raise OpenpiMismatch(
            f"openpi_fast: openpi's check of the checkpoint's params against the model it builds from this config "
            f"failed, the params taken apart layer by layer: {said}. This file reads openpi's gemma.py and siglip.py "
            f"as they run each network's layers (nn.scan over weights stacked under \"layers\" and \"encoderblock\"); "
            f"where yours differ, or where this checkpoint does not fit this config, load with openpi's own: from "
            f"openpi.policies.policy_config import create_trained_policy (its error says which).") from exc
    finally:
        _LOADING.reset(loading)


def _openpis_check(exc: ValueError):
    """openpi's check_pytree_equality's words in `exc`, the first few of them; None for any other error.
    {openpi src/openpi/shared/array_typing.py:71 `"PyTrees have different structure:\\n"`; :84
     `raise ValueError(f"Shape mismatch at {jax.tree_util.keystr(kp)}: expected {x.shape}, got {y.shape}")`}"""
    text = str(exc)
    if not text.startswith(("PyTrees have different structure", "Shape mismatch at")):
        return None
    lines = [line.strip(" -") for line in text.splitlines() if line.strip(" -")]
    return "; ".join(lines[:4]) + (f"; and {len(lines) - 4} more" if len(lines) > 4 else "")


def _mismatch(where: str, expected: str, found: str) -> OpenpiMismatch:
    """The error for an openpi that is not as this file reads it: where, what it reads there, what it found, and what
    to do instead."""
    return OpenpiMismatch(f"openpi_fast: {where}: this file reads {expected} there, and finds {found}. It was written "
                          f"for openpi as openpi's own repository has it, and does not run a model it cannot run as "
                          f"openpi does: load with openpi's own (from openpi.policies.policy_config import "
                          f"create_trained_policy) and call policy.infer for each observation.")


def _restore_apart(model) -> None:
    """openpi's restore_params, from here on: for a load of this file's in this thread (_LOADING), the params read the
    fastest way there is (_params) and taken apart layer by layer (_apart); for any other, openpi's own, as it was - a
    thread loading with openpi's own create_trained_policy meanwhile gets what it always got. Once a process."""
    restore = model.restore_params
    if getattr(restore, "openpi_fast", False):              # this process did it already
        return

    @functools.wraps(restore)
    def restore_params(params_path, **kwargs):
        split = _LOADING.get()
        if split is None:                                   # not a load of this file's: openpi's own
            return restore(params_path, **kwargs)
        return _apart(_params(params_path, restore, **kwargs), split)

    restore_params.openpi_fast = True
    model.restore_params = restore_params


def _layers_apart() -> None:
    """openpi's gemma.py and siglip.py read `nn` from here on through _Linen, whose scan runs a model's layers one after
    another, each on weights of its own, where the model was loaded apart. flax.linen itself, and every other module's
    nn, are left as they are: another flax model of the process runs as before. Once a process. Their own nn.scan is
    looked up each time a model is traced - linen runs `setup` again - so it stays in place for good: put back after
    loading, a batch size traced later would loop over the stacks again, which the params no longer are.
    {openpi src/openpi/models/gemma.py:365-376 `self.layers = nn.scan(block_cls, ..., length=self.configs[0].depth)`;
     src/openpi/models/siglip.py:133-140 `x, scan_out = nn.scan(block, ..., length=self.depth)(name="encoderblock",`}"""
    import flax.linen as linen
    from openpi.models import gemma, siglip

    for module in (gemma, siglip):
        nn = getattr(module, "nn", None)
        if isinstance(nn, _Linen):                          # this process did it already
            continue
        if nn is not linen:                                 # a gemma.py or siglip.py that is not openpi's
            raise _mismatch(f"{module.__name__}.nn", "flax.linen", repr(nn))
        module.nn = _Linen(linen, module.__name__)


class _Linen:
    """flax.linen as one of openpi's modules reads it from _layers_apart on: its scan _Linen.scan, every other name
    flax.linen's own."""

    def __init__(self, linen, origin: str):
        self._linen, self._origin = linen, origin

    def __getattr__(self, name):
        return getattr(self._linen, name)

    def scan(self, target, *args, **how):
        """In place of `flax.linen.scan(target, *args, **how)`, called as openpi calls it, `(**made_with)` next: a
        module that runs `target`'s layers apart where its model was loaded apart, and is flax's own scan where it was
        not (_layers)."""
        layers = _layers(self._linen)
        return lambda name=None, **made_with: layers(target, args, how, made_with, self._origin, name=name)


def _runs_apart(module) -> bool:
    """Whether a _layers module runs its layers apart: as its model is made, while this file loads it (_LOADING); as it
    runs, where its params are apart, layer0 among them."""
    if module.is_initializing():
        return _LOADING.get() is not None
    return "layer0" in module.variables.get("params", {})


def _layers(linen):
    """The linen module _Linen.scan makes: `layer`'s layers, as `nn.scan(layer, *args, **how)(**made_with)` runs them.

    Where they run apart (_runs_apart), each layer runs on its own: Python traces one, and XLA runs it once a layer,
    its inputs of axis 0 each layer's part (the KV cache), the others whole (nn.broadcast), its outputs stacked as
    nn.scan stacks them. Anywhere else it is flax's own scan, of the same arguments, in this module's place
    (nn.share_scope, as flax shows it in setup): the same params and the same answers as openpi's own code."""
    if "Layers" in _MADE:
        return _MADE["Layers"]
    import jax
    import jax.numpy as jnp

    class Layers(linen.Module):
        layer: object               # the layer's class, as openpi hands it to nn.scan
        args: tuple                 # nn.scan's other arguments
        how: dict
        made_with: dict             # what each layer is made with
        origin: str                 # the openpi module whose nn.scan this is

        def setup(self):
            if not _runs_apart(self):
                self.scanned = linen.scan(self.layer, *self.args, **self.how)(**self.made_with)
                linen.share_scope(self, self.scanned)       # its params where openpi's own scan keeps them

        @linen.compact
        def __call__(self, x, *inputs):
            if not _runs_apart(self):
                return self.scanned(x, *inputs)
            axes = _axes(linen, self.args, self.how, len(inputs), self.origin)
            # one trace for every layer; static, the Python bools openpi's layers branch on (`deterministic`)
            static = tuple(i + 2 for i, value in enumerate(inputs) if isinstance(value, bool))
            traced, outs = linen.jit(self.layer, static_argnums=static), []
            for i in range(self.how["length"]):            # openpi's own number of layers: nn.scan's length
                own = [jax.tree.map(lambda part, i=i: part[i], value) if axis == 0 else value
                       for value, axis in zip(inputs, axes)]
                x, out = traced(**self.made_with, name=f"layer{i}")(x, *own)
                outs.append(out)
            return x, jax.tree.map(lambda *each: jnp.stack(each), *outs)   # as nn.scan stacks them, layer first

    _MADE["Layers"] = Layers
    return Layers


def _axes(linen, args: tuple, how: dict, inputs: int, origin: str) -> tuple:
    """Each input's axis, as openpi's nn.scan gives it: 0, a part for each layer, or nn.broadcast, the whole to each.
    What else nn.scan can be asked - to run its layers backwards, to carry other variables, an output's other axis - is
    not run apart: OpenpiMismatch, naming it. split_rngs only seeds the layers' random init and dropout, which a loaded
    model at inference has neither of."""
    where = f"{origin}'s nn.scan of its layers"
    reads = "nn.scan(layer, variable_axes={'params': 0}, split_rngs=..., in_axes=<0 or nn.broadcast each>, length=<n>)"
    other = sorted(set(how) - {"variable_axes", "split_rngs", "in_axes", "length"})
    if args or other:
        raise _mismatch(where, reads, ", ".join([*(repr(a) for a in args), *(f"{k}={how[k]!r}" for k in other)]))
    if dict(how.get("variable_axes") or {}) != {"params": 0}:
        raise _mismatch(where, reads, f"variable_axes={how.get('variable_axes')!r}")
    length = how.get("length")
    if not isinstance(length, int) or length < 1:
        raise _mismatch(where, reads, f"length={length!r}")
    in_axes = how.get("in_axes", 0)
    axes = tuple(in_axes) if isinstance(in_axes, (tuple, list)) else (in_axes,) * inputs
    if len(axes) != inputs or any(not (axis is linen.broadcast or axis == 0) for axis in axes):
        raise _mismatch(where, reads, f"in_axes={in_axes!r} for {inputs} inputs")
    return axes


def _apart(params: dict, split: list) -> dict:
    """The checkpoint's params with each array that holds every layer's weights - under "layers" (gemma.py) or
    "encoderblock" (siglip.py) - taken apart into one array a layer, under layer0, layer1, ... as _layers reads them;
    each stack taken apart put in `split` as (the path before its layers, the path after, how many). One array at a
    time, the params handed in let go of: the device never holds the stacks and their layers whole twice."""
    import jax.numpy as jnp
    from flax import traverse_util

    stacked, apart = traverse_util.flatten_dict(params), {}
    params.clear()
    while stacked:
        path, array = stacked.popitem()
        at = next((i for i, key in enumerate(path, 1) if key in STACKED), None)
        if at is None:
            apart[path] = array
            continue
        if getattr(array, "ndim", 0) < 1:                   # nothing stacked to take apart
            raise _mismatch("/".join(map(str, path)), "each layer's weights stacked on a first axis", "a scalar")
        layers = jnp.unstack(array)
        for i, own in enumerate(layers):
            apart[(*path[:at], f"layer{i}", *path[at:])] = own
        split.append((path[:at], path[at:], len(layers)))
    return traverse_util.unflatten_dict(apart)


def _all_layers_loaded(model, split: list) -> None:
    """Every layer of each stack the checkpoint holds and the model reads is in the model loaded. openpi's load keeps
    only the params its model has a place for (remove_extra_params), so a checkpoint of more layers than its config's
    would lose the rest without a word, where openpi's own loading refuses it, its stack the longer: OpenpiMismatch. A
    param the model has no place for at all is left out, as openpi leaves it out.
    {openpi src/openpi/models/model.py:238-239 `params = ocp.transform_utils.intersect_trees(state.to_pure_dict(),
     params)`; `at.check_pytree_equality(expected=state.to_pure_dict(), got=params, check_shapes=True, ...)`}"""
    from flax import nnx, traverse_util

    have = set(traverse_util.flatten_dict(nnx.state(model).to_pure_dict()))
    for head, tail, count in split:
        if (*head, "layer0", *tail) not in have:            # a param the model does not read: left out, as openpi does
            continue
        held = sum((*head, f"layer{i}", *tail) in have for i in range(count))
        if held != count:
            raise _mismatch(f"the checkpoint's {'/'.join(map(str, (*head, *tail)))}",
                            "as many layers as the model built from this config has",
                            f"{count} layers, where the model has {held}")


def _params(path, restore, **kw):
    """The params openpi's `restore_params(path, **kw)` gives, read the fastest way there is: from params.load beside
    the checkpoint where it holds them in bfloat16, as create_trained_policy restores them; else, on a machine that
    starts several copies of the policy (SEQ_REPLICAS, with SEQ_JIT_CACHE_DIR, as the General Sequences platform sets
    them), from the copy the first one saved; else restored as openpi restores them, and on such a machine saved for the
    others. A params.load is read with sequence-ai's fast loading (sequence_ai.engine.load); without it, or where one
    cannot be read, the params are restored as openpi restores them. On an L4, π0.5's 6.7 GB of params read in 16 s
    where restore_params took 25 s from a cold disk, and in 4.8 s against 7.5 s from memory."""
    import pathlib

    import jax.numpy as jnp

    load, cache = _fast_loading(), None
    if load is not None and kw == {"dtype": jnp.bfloat16}:
        beside = pathlib.Path(path).parent / "params.load"
        if beside.is_file() and _packed_as(load, beside, "bfloat16"):
            read = _read_params(load, beside)
            if read is not None:
                return read
        cache = _params_cache(pathlib.Path(path)) if _copies() > 1 else None
        if cache is not None and (cache / "params.load").is_file():
            read = _read_params(load, cache / "params.load")
            if read is not None:
                return read
    params = restore(path, **kw)
    if cache is not None:
        _save_params(load, params, cache)
    return params


def _fast_loading():
    """sequence-ai's fast loading (sequence_ai.engine.load), where sequence-ai is installed; None where it is not."""
    try:
        from sequence_ai.engine import load
    except ImportError:
        return None
    return load


def _copies() -> int:
    """How many copies of this policy start on this machine: SEQ_REPLICAS where the platform sets it, else one."""
    return int(os.environ.get("SEQ_REPLICAS") or 1)


def _params_cache(params):
    """Where the copy of the params in folder `params` shared by a machine's copies is kept, named by what the
    checkpoint holds - each file's name, size and time, the small ones whole and 16 pieces of each large one - so that
    other weights never meet it; None where there is no folder for it (SEQ_JIT_CACHE_DIR) or the folder is not an orbax
    checkpoint."""
    import hashlib
    import pathlib

    root = os.environ.get("SEQ_JIT_CACHE_DIR")
    if not root or not (params / "_METADATA").is_file():
        return None
    digest = hashlib.sha256()
    for f in sorted(p for p in params.rglob("*") if p.is_file()):
        stat = f.stat()
        digest.update(f"{f.relative_to(params)}\0{stat.st_size}\0{stat.st_mtime_ns}\0".encode())
        with open(f, "rb") as data:
            if stat.st_size <= 1 << 20:                      # the small files whole: what names the arrays
                digest.update(data.read())
                continue
            for k in range(16):                              # a large one by 16 pieces through it
                data.seek(k * (stat.st_size - 4096) // 15)
                digest.update(data.read(4096))
    return pathlib.Path(root) / "params-bf16" / digest.hexdigest()[:24]


def _packed_as(load, path, dtype: str) -> bool:
    """Whether a params.load holds its floating-point arrays in `dtype`: a file packed in another one is not read in
    place of what restore_params gives."""
    try:
        tensors = load.header(str(path))["tensors"]
    except (OSError, ValueError, KeyError):      # not a packed file: the checkpoint is restored as openpi restores it
        return False
    return all(t["dtype"] == dtype for t in tensors if "float" in t["dtype"])


def _read_params(load, path):
    """The params of a params.load (_loaded_params), or None where it cannot be read - another copy removing an older
    one as it is opened, a file cut short - said in the log: the params are then restored as openpi restores them."""
    try:
        return _loaded_params(load, path)
    except Exception as exc:  # noqa: BLE001 - restore_params gives the same params, only slower
        logging.getLogger(__name__).warning("openpi_fast: %s not read, the checkpoint restored instead: %s", path, exc)
        return None


def _loaded_params(load, path):
    """The params of a params.load, as openpi's restore_params gives them: read into memory in parallel
    (sequence_ai.engine.load), each array put on this process's devices as restore_params puts it (replicated), in
    openpi's tree. A file packed from the checkpoint itself (load.pack_from) names its arrays as orbax holds them -
    under the checkpoint's items, of which restore_params reads "params", and each ending in "value" in a training
    state's checkpoint, which restore_params takes away: so are they here. {openpi src/openpi/models/model.py:311
    `sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())`; :315 `item = {"params":
    metadata["params"]}`; :330 `if all(kp[-1] == "value" for kp in flat_params):`}"""
    import jax
    from flax import traverse_util

    sharding = jax.sharding.NamedSharding(jax.sharding.Mesh(jax.devices(), ("x",)), jax.sharding.PartitionSpec())
    flat = {tuple(name.split("/")): a for name, a in load.load(str(path), device="cpu", to="numpy").items()}
    if any(key[0] == "params" for key in flat):                  # the checkpoint's items: its "params" alone
        flat = {key[1:]: a for key, a in flat.items() if key[0] == "params"}
    if flat and all(key[-1] == "value" for key in flat):         # a training state's leaves
        flat = {key[:-1]: a for key, a in flat.items()}
    return traverse_util.unflatten_dict({key: jax.device_put(a, sharding) for key, a in flat.items()})


def _save_params(load, params, cache) -> None:
    """The params saved for the machine's other copies, as one params.load in `cache` (sequence_ai.engine.load.pack):
    written by one copy at a time and moved into place whole, the copies of earlier checkpoints removed. Best effort: a
    copy not written costs the next start a restore."""
    import shutil
    import uuid

    import jax
    import numpy as np
    from flax import traverse_util

    lock, part = cache.parent / f"{cache.name}.lock", cache.parent / f"{cache.name}.{uuid.uuid4().hex}"
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        if lock.exists() and time.time() - lock.stat().st_mtime > 600:    # a copy that died while writing it
            lock.unlink(missing_ok=True)
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except OSError:
        return                                   # another copy is writing it, or the folder cannot be written
    try:
        part.mkdir()
        load.pack({"/".join(str(k) for k in key): np.asarray(jax.device_get(leaf))
                   for key, leaf in traverse_util.flatten_dict(params).items()}, part / "params.load")
        os.rename(part, cache)
        for other in cache.parent.iterdir():     # earlier checkpoints' copies: the newest kept alone
            if other != cache and ((other / "params.load").is_file() or (other / "index.json").is_file()):
                shutil.rmtree(other, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001 - the policy is loaded either way; the next start restores again
        logging.getLogger(__name__).warning("openpi_fast: params not saved for the other copies: %s", exc)
        shutil.rmtree(part, ignore_errors=True)
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)
