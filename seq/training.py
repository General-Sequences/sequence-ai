

"""
How a policy trains, written on the policy itself: the method that gives its loss, the one that makes its optimizer,
and LoRA.

    @seq.policy(name="towels", hz=30, action_chunk_valid_len=50, weights="hf://org/base",
                init={"weights_dir": "{weights}"})
    class Towels_user(seq.Policy):
        def __init__(self, weights_dir): ...

        @seq.infer
        def infer(self, obs): ...                       # an observation in, its actions out

        @seq.lora(rank=16)                              # without this line every weight is trained
        @seq.loss(steps=20_000, batch_size=64)
        def loss(self, obs, actions): ...               # the same observations, the actions that followed -> the loss

        @seq.optimizer
        def optimizer(self, params):
            return torch.optim.AdamW(params, lr=1e-4)

        @seq.step                                       # for a training step of its own: without it, a batch a step
        def step(self, batches, optimizers):
            for _ in range(4):                          # four batches, and then one step of the optimizer
                loss = self.loss(**next(batches))
                (loss / 4).backward()
            optimizers.step()
            return loss

        @seq.stats                                      # for a policy that normalizes by the data it is trained on
        def stats(self, stats):
            self.norm = stats                           # {"observation.state": {"mean", "std", ...}, "actions": ...}

        @seq.trained                                    # for a policy that answers with no torch module: in JAX, say
        def trained(self, changed):
            for name, change in changed.items():
                self.params[name] = change(self.params[name])

        @seq.merged                                     # for one trained on the platform to start as soon as before it
        def merged(self, folder):
            np.savez(f"{folder}/params.npz", **self.params)

`sequence train <folder> --dataset <dataset>` trains it. The recipe is the policy's code; the data and the GPU are the
command's. A constructor with a parameter `training` - def __init__(self, weights_dir, *, training=False) - is handed
True there: gradient checkpointing, weights kept in float32, or, for a policy that answers with no torch module, the
torch module of the same model that is trained, which serving has no use for.

The marks ride on the methods, as @seq.concurrent's does: no worker reads them, so a policy that trains deploys as one
that does not.
"""
from __future__ import annotations

import functools
import inspect
import re
from dataclasses import dataclass
from typing import Any, Callable

from seq.errors import PolicyDefinitionError
from sequence_ai.base.by_name import takes_by_name

__all__ = ["HOW_LOSS", "Lora", "Recipe", "lora", "loss", "merged", "optimizer", "recipe", "stats", "step",
           "trained"]

_LOSS, _OPTIMIZER, _LORA, _STATS = "__seq_loss__", "__seq_optimizer__", "__seq_lora__", "__seq_stats__"
_TRAINED, _STEP, _MERGED = "__seq_trained__", "__seq_step__", "__seq_merged__"

HOW_LOSS = "@loss(steps=20_000, batch_size=64) on the method that returns the loss"
_HOW = {_LOSS: HOW_LOSS,
        _OPTIMIZER: "@optimizer on the method that returns the optimizer",
        _STEP: "@step on the method that takes a training step: def step(self, batches, optimizers)",
        _LORA: "@lora(rank=16) on the @loss method",
        _STATS: "@stats on a method that takes the statistics: def stats(self, stats)",
        _TRAINED: "@trained on a method that takes what training changed: def trained(self, changed)",
        _MERGED: "@merged on a method that writes the policy's weights in a folder: def merged(self, folder)"}

_CALLED = {_LOSS: ("the observations", ("actions", "mask", "success", "intervention"), "(self, obs, actions)"),
           _OPTIMIZER: ("the weights to train", ("steps",), "(self, params)"),
           _STEP: ("the batches", ("optimizers", "n"), "(self, batches, optimizers)"),
           _STATS: ("the statistics", (), "(self, stats)"),
           _TRAINED: ("what training changed", (), "(self, changed)"),
           _MERGED: ("the folder to write in", (), "(self, folder)")}


@dataclass(frozen=True)
class Lora:
    """LoRA as @seq.lora(...) said it."""

    rank: int
    alpha: float
    on: str | None
    whole: str | None


@dataclass(frozen=True)
class Recipe:
    """How a policy class trains: the names of its loss and optimizer methods, and their numbers; and of its own
    training step, where it writes one."""

    loss: str
    steps: int
    batch_size: int
    action_chunk_len: int | None
    optimizer: str
    clip_norm: float | None
    lora: Lora | None
    skip_idle_start: bool | None = None
    step: str | None = None
    observation_chunk_len: int | None = None
    action_column: str | None = None
    observation_offsets: tuple[int, ...] | None = None
    action_chunk_start: int = 0


def _written_as(attr: str) -> Callable[[Any], Any]:
    """On a decorator of this file: called with arguments it has not, it says how it is written."""
    def wrap(decorator: Any) -> Any:
        signature = inspect.signature(decorator)

        @functools.wraps(decorator)
        def checked(*args: Any, **kwargs: Any) -> Any:
            try:
                signature.bind(*args, **kwargs)
            except TypeError as exc:
                raise PolicyDefinitionError(f"{_seq(attr)}: {exc}: write {_HOW[attr]}") from None
            return decorator(*args, **kwargs)

        return checked

    return wrap


@_written_as(_LOSS)
def loss(fn: Any = None, *, steps: Any = None, batch_size: Any = None,
         action_chunk_len: Any = None, skip_idle_start: Any = None,
         observation_chunk_len: Any = None, action_column: str | None = None,
         observation_offsets: tuple[int, ...] | list[int] | None = None,
         action_chunk_start: int = 0) -> Callable[[Any], Any]:
    """`@sequence_ai.loss(steps=20_000, batch_size=64)` on the method that returns a batch's loss, def loss(self, obs,
    actions).

    `obs` is a batch of observations as infer is handed them - each array with a first axis of batch_size, text a list -
    and `actions` their chunks of demonstrated actions, (batch_size, steps, numbers a step), a torch tensor on the policy's
    device: as many steps as an answer is played, action_chunk_valid_len, or `action_chunk_len` for a model that
    answers more than are. It returns one number, a torch tensor, or (that, {name: number}) with more to log. By name
    it may also take `mask`, (batch_size, steps), True for actions inside the episode: outside it the nearest action is
    repeated; `success`, (batch_size,), whether the example is from a successful episode; and `intervention`,
    (batch_size, steps), whether a person drove each step. A loss that takes either of these two is handed every step
    there is; any other, none of a failure, and of an episode a person took over the chunks they drove whole. Any other
    argument is a column of the dataset, by its name - `advantage`, or `reward` for next.reward -, at each of those
    steps: (batch_size, steps), and one more axis for a column of several numbers. One with a default keeps it.
    `action_chunk_start=-10` begins each chunk 10 steps before the example's frame, of which it always holds the action
    (default: 0, the chunk begins with it).
    `observation_chunk_len` gives `obs` a time axis after the batch axis, starting at the example's frame and
    sampled at the policy's rate. Text is one list of strings per example, in frame order. The loss is given
    only complete observation windows within one episode. `observation_offsets=(-10, -5, 0)` gives `obs` that axis for
    the frames 10 and 5 steps before the example's and its own, and leaves no example out: outside the episode its
    nearest frame is repeated, and a loss may take `observation_mask`, (batch_size, number of offsets), True for those
    inside it. With neither, the loss sees one observation per example.
    `action_column` gives the exact field containing the demonstrated actions where the dataset uses its own name.
    `skip_idle_start=True`: no step of an episode before its robot moves, for a policy that learned to stand still from
    the seconds a person took to begin. False: every step, which it learns without it too, and whoever trains it is then
    not told how many episodes begin so."""
    if fn is not None or steps is None or batch_size is None:
        raise PolicyDefinitionError(f"@loss needs its steps and batch size: write {HOW_LOSS}")
    if action_column is not None and (not isinstance(action_column, str) or not action_column.strip()):
        raise PolicyDefinitionError("@loss(action_column=...) needs the name of a column of demonstrated actions")
    if isinstance(action_chunk_start, bool) or not isinstance(action_chunk_start, int):
        raise PolicyDefinitionError("@loss(action_chunk_start=...) is a whole number of the policy's steps, such as "
                                    f"-10, got {action_chunk_start!r}")
    if observation_offsets is not None:
        if observation_chunk_len is not None:
            raise PolicyDefinitionError("@loss takes either observation_chunk_len or observation_offsets")
        if not isinstance(observation_offsets, (list, tuple)) or not observation_offsets or any(
                isinstance(offset, bool) or not isinstance(offset, int) for offset in observation_offsets):
            raise PolicyDefinitionError("@loss(observation_offsets=...) is a tuple of whole numbers of the policy's "
                                        f"steps, such as (-10, -5, 0), got {observation_offsets!r}")
    said = {"steps": _whole("@loss(steps=...)", steps),
            "batch_size": _whole("@loss(batch_size=...)", batch_size),
            "action_chunk_len": None if action_chunk_len is None else
            _whole("@loss(action_chunk_len=...)", action_chunk_len),
            "observation_chunk_len": None if observation_chunk_len is None else
            _whole("@loss(observation_chunk_len=...)", observation_chunk_len), "skip_idle_start": skip_idle_start,
            "action_column": action_column}
    if observation_offsets is not None:
        said["observation_offsets"] = tuple(observation_offsets)
    if action_chunk_start:
        said["action_chunk_start"] = action_chunk_start
    if skip_idle_start is not None and not isinstance(skip_idle_start, bool):
        raise PolicyDefinitionError(f"@loss(skip_idle_start=...) is True or False, got {skip_idle_start!r}")
    return _mark(_LOSS, said)


@_written_as(_OPTIMIZER)
def optimizer(fn: Any = None, *, clip_norm: Any = None) -> Any:
    """`@sequence_ai.optimizer` on the method that makes the optimizer: `def optimizer(self, params)`, handed the
    weights that are trained, returns any torch optimizer. Several - Muon for the matrices and AdamW for the rest - and
    their learning rate schedulers go in a tuple; each is stepped once a step. One that takes `steps` by name is handed
    how many there are. `@sequence_ai.optimizer(clip_norm=1.0)`: the gradients scaled down where their norm, all
    together, is above it (default: never)."""
    mark = _mark(_OPTIMIZER, {"clip_norm": _above_0("@optimizer(clip_norm=...)", clip_norm)})
    return mark if fn is None else mark(fn)


@_written_as(_STEP)
def step(fn: Any) -> Any:
    """`@sequence_ai.step` on the method that takes one training step, def step(self, batches, optimizers), for a
    training that is not one batch, its loss and each optimizer once: several batches a step, two networks in turn, a
    target network, a moving average.

        @sequence_ai.step
        def step_user(self, batches, optimizers):
            loss_user = self.loss_user(**next(batches))
            loss_user.backward()
            optimizers.step()
            return loss_user

    `next(batches)` is the next batch: a dict, by the names the @loss method takes, of what it takes. A step may take
    any number of them. `optimizers` is what the @optimizer method returned: the one it did, or, of several, a tuple of
    them; its learning rate schedulers are moved after each step. `n`, where the method takes it, is which step this is,
    from 1. It returns what is logged as the loss: a number, or (that, {name: number}). The gradients are let go of
    after each step. The rest is the run's, as without it: the order of the data, checkpoints, and going on after a
    stop, with the weights and buffers of the policy's modules as the step left them."""
    return _mark(_STEP, {})(fn)


@_written_as(_LORA)
def lora(fn: Any = None, *, rank: Any = None, alpha: Any = None, on: Any = None,
         whole: Any = None) -> Callable[[Any], Any]:
    """`@sequence_ai.lora(rank=16)` on the @sequence_ai.loss method, above it or below: the policy's weights stay as
    they are, and what is trained is two small matrices on each linear layer, of this rank. `whole="action_head"`: the
    weights whose name holds it are trained themselves (default: none). `on`: what the names of the layers that get a
    LoRA must hold (default: every linear layer). Both are regular expressions, and a name is where the weight is on the
    policy, model.action_head.0.weight for self.model's. `alpha`: the two are scaled by alpha / rank (default: rank, a
    scale of 1). It is of that one method: a policy built on another, whose loss is written again without it, trains
    every weight."""
    if fn is not None or rank is None:
        raise PolicyDefinitionError(f"@lora needs its rank: write {_HOW[_LORA]}")
    rank = _whole("@lora(rank=...)", rank)
    alpha = _above_0("@lora(alpha=...)", alpha)
    for what, given in (("on", on), ("whole", whole)):
        try:
            re.compile(given or "")
        except (TypeError, re.error) as exc:
            raise PolicyDefinitionError(f"@lora({what}=...) is a regular expression, got {given!r}: "
                                        f"{exc}") from None
    return _mark(_LORA, {"rank": rank, "alpha": alpha or float(rank), "on": on, "whole": whole})


@_written_as(_STATS)
def stats(fn: Any) -> Any:
    """`@sequence_ai.stats` on the method that keeps what the policy normalizes by: `def stats(self, stats)`, called
    before training with the statistics of the data - {"observation.state": {"mean", "std", "min", "max", "q01", "q99"},
    ..., "actions": {...}, "relative_actions": {"observation.state": {...}}, "relative_actions_by_step": {...}}, numpy
    arrays named as the observations are, the last two of the actions less the observation they were answered from: of
    all their steps together, and of each step apart, a row a step - and again, with the same, wherever the trained
    policy is built to serve. Without it a policy normalizes as its own code does, trained or not."""
    return _mark(_STATS, {})(fn)


@_written_as(_TRAINED)
def trained(fn: Any) -> Any:
    """`@sequence_ai.trained` on the method by which a policy that answers with no torch module - in JAX, in TensorFlow,
    in an engine of its own - takes what training changed: `def trained(self, changed)`, called where the trained policy
    is built to serve, once its constructor has read the weights it was trained from.

    What is trained is a torch module of the same model, which the constructor makes where it is handed
    `training=True`. `changed` is {name: change}: each weight training changed, by its name in that module,
    "model.layers.0.weight" for self.model's, and a function from what it was to what it is. `change(was)` takes the
    weight as this policy has it, any array, with its axes in the order that module has them, and returns it as it is
    now, a LoRA added, in the precision and the kind it was handed. A weight that is not what the training began from is
    refused, and so is a policy that leaves one as it was."""
    return _mark(_TRAINED, {})(fn)


@_written_as(_MERGED)
def merged(fn: Any) -> Any:
    """`@sequence_ai.merged` on the method that writes the weights the policy answers with, every file its constructor
    reads: `def merged(self, folder)`, `folder` an empty one. Where the platform keeps those files of a policy trained
    there, each of its starts is from them alone, as soon as it was before it was trained: without them, from the
    weights it was trained from, with what training changed laid over them.

    It is called once, as a training there ends, on the policy built to serve with all it learned. The policy is then
    built again from what was written, and where one weight is not the same, what was written is let go of and the policy
    starts as it does without this. A start from those files alone does not call `@sequence_ai.trained`: what that
    method does beside taking the weights, the constructor has to do."""
    return _mark(_MERGED, {})(fn)


def trains(cls: type) -> bool:
    """Whether `cls` says a loss to train it by."""
    return _marked(cls, _LOSS) is not None


def merges(cls: type) -> bool:
    """Whether `cls` says how the weights it answers with are written."""
    return _marked(cls, _MERGED) is not None


def recipe(cls: type) -> Recipe | None:
    """How `cls` trains, from its marks - its own methods' and those it inherits, the nearest first - or None for a
    policy with no @seq.loss. PolicyDefinitionError, saying what to write, for marks that do not make a recipe."""
    found = {attr: _marked(cls, attr) for attr in (_LOSS, _OPTIMIZER, _STEP, _LORA, _STATS, _TRAINED, _MERGED)}
    if found[_LOSS] is None:
        for attr, marked in found.items():
            if marked is not None:
                raise PolicyDefinitionError(f"{cls.__name__} has {_seq(attr)} and no loss to train: write {HOW_LOSS}")
        return None
    name, method = found[_LOSS]
    for klass in cls.__mro__:
        for other, fn in vars(klass).items():
            if hasattr(fn, _LORA) and not hasattr(fn, _LOSS):
                raise PolicyDefinitionError(f"{klass.__name__}.{other}: @lora goes on the @loss method, {name}")
    if found[_OPTIMIZER] is None:
        raise PolicyDefinitionError(f"{cls.__name__} has a @loss and no optimizer: add\n"
                                    "    @sequence_ai.optimizer\n"
                                    "    def optimizer(self, params):\n"
                                    "        return torch.optim.AdamW(params, lr=1e-4)")
    for attr in _CALLED:
        if found[attr] is not None:
            _callable_as(getattr(cls, found[attr][0]), attr)
    lora_said, numbers = getattr(method, _LORA, None), getattr(found[_OPTIMIZER][1], _OPTIMIZER)
    own = found[_STEP] and found[_STEP][0]
    if own and numbers["clip_norm"] is not None:
        raise PolicyDefinitionError(f"{cls.__name__}.{own} takes the step itself, and @optimizer(clip_norm=...) would "
                                    f"clip nothing in it: write @optimizer, and in {own}, before the optimizer's "
                                    f"step, torch.nn.utils.clip_grad_norm_(self.model.parameters(), "
                                    f"{numbers['clip_norm']:g})")
    return Recipe(loss=name, optimizer=found[_OPTIMIZER][0], lora=Lora(**lora_said) if lora_said else None, step=own,
                  **numbers, **getattr(method, _LOSS))


def _seq(attr: str) -> str:
    """A mark's decorator as an error names it: "@loss"."""
    return f"@{attr.strip('_').removeprefix('seq_')}"


def _marked(cls: type, attr: str) -> tuple[str, Any] | None:
    """(its name, it) of the method of `cls` marked `attr`; two in one class are refused."""
    for klass in cls.__mro__:
        found = [(n, f) for n, f in vars(klass).items() if inspect.isfunction(f) and hasattr(f, attr)]
        if len(found) > 1:
            raise PolicyDefinitionError(f"{klass.__name__} marks {' and '.join(n for n, _ in found)} {_seq(attr)}: "
                                        "it goes on one method")
        if found:
            return found[0]
    return None


def _callable_as(fn: Any, attr: str) -> None:
    """PolicyDefinitionError, saying what to write, unless the method `fn` can be called as the one `attr` marks is."""
    first, by_name, written = _CALLED[attr]
    what, how = fn.__qualname__.rpartition("<locals>.")[2], f"write def {fn.__name__}{written}"
    params = list(inspect.signature(fn).parameters.values())[1:]
    if attr == _LOSS:
        if getattr(fn, _LOSS, {}).get("observation_offsets") is not None:
            by_name = (*by_name, "observation_mask")
        if not any(p.name == "actions" or p.kind is p.VAR_KEYWORD for p in params):
            raise PolicyDefinitionError(f"{what} takes no actions: {how} - the actions that followed each observation")
        if takes_by_name(params, frozenset(by_name)):
            return
    if attr == _STEP and not any(p.name == "optimizers" or p.kind is p.VAR_KEYWORD for p in params):
        raise PolicyDefinitionError(f"{what} takes no optimizers: {how}")
    where = [p for p in params if p.kind not in (p.KEYWORD_ONLY, p.VAR_KEYWORD)][:1]
    if not where or where[0].name in by_name:
        raise PolicyDefinitionError(f"{what} is handed {first} first: {how}")
    if attr == _LOSS:
        return
    asks = [p.name for p in params if p not in where and p.name not in by_name and p.default is p.empty
            and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    if asks:
        may = f"beside its first argument it may take {', '.join(by_name)}" if by_name else how
        raise PolicyDefinitionError(f"{what} asks for {' and '.join(asks)}, which nothing hands it: {may}")


def _whole(what: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise PolicyDefinitionError(f"{what} is a whole number from 1, got {value!r}")
    return value


def _above_0(what: str, value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise PolicyDefinitionError(f"{what} is a number above 0, got {value!r}")
    return float(value)


def _mark(attr: str, said: dict) -> Callable[[Any], Any]:
    def decorator(target: Any) -> Any:
        fn = getattr(target, "raw_fn", target)
        if not inspect.isfunction(fn):
            raise PolicyDefinitionError(f"write {_HOW[attr]}, not on {type(target).__name__} {target!r}")
        if attr in _CALLED:
            _callable_as(fn, attr)
        setattr(fn, attr, dict(said))
        return target

    return decorator
