

"""
`sequence train [folder] --dataset <dataset>`: the folder's @seq.policy trained on this machine, by the loss and the
optimizer its own class has.

In one sentence: the folder's class found, imported and built with its weights as `sequence serve` does it
(seq.serve_local) -> its @seq.loss, @seq.optimizer and @seq.lora read (seq.training) -> each dataset a folder here: the
one named, or an hf:// one downloaded by huggingface_hub - and, with an arm, one of the robot's own units turned into
the policy's by it (sequence_ai.arms.recorded) -> engine.train takes the steps, going on where a run that was
stopped had got to -> what training changed is in one folder, which `sequence serve <folder> --weights <it>` serves the
policy with.
"""
from __future__ import annotations

import inspect
import os
import traceback
from collections.abc import Callable, Sequence
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from seq import hub
from seq.errors import MissingPackage, PolicyDefinitionError
from seq.training import HOW_LOSS, recipe

__all__ = ["dataset_dir", "train", "train_folder"]


def train_folder(folder: str | os.PathLike, name: str | None = None, *, dataset: str | Sequence[str],
                 arm: str | os.PathLike | None = None, weights: list[str] | None = None,
                 out: str | os.PathLike | None = None, api_key: str | None = None, base_url: str | None = None,
                 say: Callable[[str], Any] = print) -> Path:
    """The folder's @seq.policy trained (train), found as `sequence serve` finds it."""
    from seq.loading import load_folder

    _, cls = load_folder(folder, name, verb="train")
    return train(cls, dataset=dataset, arm=arm, weights=weights, out=out, api_key=api_key, base_url=base_url, say=say)


def train(cls: type, *, dataset: str | Sequence[str], arm: str | os.PathLike | None = None,
          weights: list[str] | None = None, out: str | os.PathLike | None = None, api_key: str | None = None,
          base_url: str | None = None, say: Callable[[str], Any] = print) -> Path:
    """Train a @seq.policy class on this machine, by its own @seq.loss and @seq.optimizer: the folder that holds what
    training changed, which `sequence serve --weights` takes.

    `dataset`: a LeRobot dataset, a folder here or hf://org/name, or several to train on together. `arm`: the arm of
    the robot they were recorded on, where they hold its own units - a teleoperated recording, a public dataset - as
    connect(arm=) takes it: its recorded(row) turns each frame into the policy's (default: they hold the policy's; what
    `sequence data export` wrote always does). `weights`: as
    `sequence serve --weights` takes them (default: those the class declares); a folder an earlier training wrote is
    where this one begins. `out`: the folder to write (default: ./<the policy's name>-trained); one that holds a run
    that was stopped is gone on with."""
    from types import SimpleNamespace

    from seq.data_local import left_out_lines
    from seq.registry import registration
    from seq.serve_local import built_from, goes_over, secrets_said, weights_dirs, weights_given
    from sequence_ai.arms import recorded
    from sequence_ai.engine import train as engine_train
    from sequence_ai.engine.adapter import RegisteredAdapter
    from sequence_ai.engine.lerobot import Episodes, Together

    reg = registration(cls)
    spec, how = reg.spec, recipe(cls)
    if how is None:
        raise PolicyDefinitionError(f"{spec.name} says no loss to train by: write {HOW_LOSS}")
    horizon = how.action_chunk_len or spec.action_chunk_valid_len
    if horizon is None:
        raise PolicyDefinitionError(f"{spec.name} does not say how many steps of actions an answer holds, which its "
                                    "loss is handed: write @seq.policy(action_chunk_valid_len=50)")
    out = Path(out) if out is not None else Path(f"{spec.name}-trained")

    if find_spec("torch") is None:
        raise MissingPackage("training needs torch", hint="pip install 'sequence-ai[train]' torch")
    engine_train.not_finished(out)
    own, before = weights_given(spec, weights)
    if before is not None and os.path.realpath(before) == os.path.realpath(out):
        raise PolicyDefinitionError(f"{out} is the folder this run writes: leave it out of --weights to go on with the "
                                    "run in it, or name another with --out")
    robot = None if arm is None else recorded.load(arm, api_key=api_key, base_url=base_url)
    named = [dataset] if isinstance(dataset, (str, os.PathLike)) else list(dataset)
    if not named:
        raise PolicyDefinitionError("name a dataset to train on: a LeRobot dataset's folder, or hf://org/name")
    read = [Episodes(dataset_dir(d, say=say), hz=spec.hz, horizon=horizon) for d in named]
    for d, one in zip(named, read):
        for line in (*(f"{d}: {column} is not read: {why}" for column, why in one.unread.items()),
                     *left_out_lines(d, one)):
            say(line)
    for i, d in enumerate(named if robot else ()):
        if read[i].exported:
            say(f"{d} holds what the policy read and answered, in its own units: read as it is, not through the arm")
            continue
        say(f"turning {d} into {spec.name}'s units with the arm {robot.name}")
        read[i] = recorded.Recorded(read[i], robot)
    data = read[0] if len(read) == 1 else Together(read)
    _read_by_name(cls, how.loss, data)
    if spec.secrets:
        say(secrets_said(spec, "sequence train", "trains"))
    adapter = RegisteredAdapter(cls, SimpleNamespace(registration=reg, cls=cls))
    adapter.load(weights_dirs(spec, own, api_key=api_key, base_url=base_url, say=say), training=True)
    if before is not None:
        say(goes_over(spec, before))
    try:
        engine_train.run(adapter.built, data, loss=how.loss, optimizer=how.optimizer, steps=how.steps,
                         batch_size=how.batch_size, lora=how.lora and asdict(how.lora), clip_norm=how.clip_norm,
                         out=out, begin=before,
                         about={"policy": spec.name, "weights": built_from(spec, own, before),
                                "datasets": [str(d) for d in named], **({"arm": robot.said} if robot else {})}, say=say)
    except engine_train.Stopped as stopped:
        stopped.out = out
        raise
    except KeyError as exc:
        line = _line_in(exc, getattr(cls, how.loss))
        if line is None:
            raise
        raise PolicyDefinitionError(f"{cls.__name__}.{how.loss} looked up {exc}, which was not there ({line}). It is "
                                    f"handed {how.batch_size} at a time of: {_held(data[0]['observation'])}") from exc
    finally:
        adapter.shutdown()
    return out


def _read_by_name(cls: type, loss: str, data: Any) -> None:
    """PolicyDefinitionError where the loss takes an observation's keys by name, and the data's are others: before the
    policy is built."""
    from sequence_ai.base.by_name import takes_by_name

    method = getattr(cls, loss)
    by_name = takes_by_name(list(inspect.signature(method).parameters.values())[1:],
                            frozenset({"actions", "mask", "success"}))
    if by_name is None:
        return
    try:
        by_name.call(data[0]["observation"], f"{cls.__name__}.{loss}")
    except ValueError as exc:
        raise PolicyDefinitionError(f"{exc} - to take them whole, write def {loss}(self, obs, actions)") from None


def _line_in(exc: BaseException, method: Any) -> str | None:
    """The line of the file of `method` that raised `exc` as `method` was called, "policy.py, line 41". None for one
    that any other code raised, whose traceback says more than its line."""
    code, frames = inspect.unwrap(method).__code__, list(traceback.walk_tb(exc.__traceback__))
    last, line = frames[-1]
    if last.f_code.co_filename != code.co_filename or all(frame.f_code is not code for frame, _ in frames):
        return None
    return f"{Path(code.co_filename).name}, line {line}"


def _held(value: Any, at: str = "") -> str:
    """What an observation holds, each as a loss reads it: ['cameras']['top'] (480, 640, 3) uint8, ['task'] str."""
    if isinstance(value, (dict, list)):
        each = value.items() if isinstance(value, dict) else enumerate(value)
        return ", ".join(_held(v, f"{at}[{k!r}]") for k, v in each)
    return f"{at} {value.shape} {value.dtype}" if hasattr(value, "shape") else f"{at} {type(value).__name__}"


def dataset_dir(named: str | os.PathLike, *, say: Callable[[str], Any] = print) -> Path:
    """A dataset as a folder of this machine: the folder itself, or an hf://org/name[@revision] one downloaded."""
    named = os.fspath(named)
    if not named.startswith("hf://"):
        if not os.path.isdir(named):
            raise PolicyDefinitionError(f"{named}: no such folder - a dataset is a LeRobot dataset's folder, or "
                                        "hf://org/name")
        return Path(named)
    return Path(hub.folder(named, dataset=True, say=say))
