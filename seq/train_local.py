

"""
`sequence train [folder] --dataset <dataset>`: the folder's @seq.policy trained on this machine, by the loss and the
optimizer its own class has.

In one sentence: the folder's class found, imported and built with its weights as `sequence serve` does it
(seq.serve_local) -> its @seq.loss, @seq.optimizer, @seq.step and @seq.lora read (seq.training) -> each dataset a folder
here: the one named, or an hf:// one downloaded by huggingface_hub - and, with an arm, one of the robot's own units
turned into the policy's by it (sequence_ai.arms.recorded) -> engine.train takes the steps, going on where a run that
was stopped had got to -> what training changed is in one folder, which `sequence serve <folder> --weights <it>` serves
the policy with.
"""
from __future__ import annotations

import inspect
import json
import os
import re
import sys
import traceback
import unicodedata
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from itertools import chain
from pathlib import Path
from typing import Any

from seq import hub
from seq.errors import MissingPackage, PolicyDefinitionError
from seq.recorded_units import check_checkpoint_units, fixed_degrees, keep_checkpoint_units, one_unit, throughout
from seq.torch_fits import unfit
from seq.training import HOW_LOSS, Recipe, recipe
from sequence_ai._core.printable import printed, shell_word
from sequence_ai.base.constants.limits import MAX_TRAINING_TASK_CHARS
from sequence_ai.errors import InvalidRequest

__all__ = ["called", "dataset_dir", "how_it_trains", "train", "train_folder"]


_BESIDE = {"learning_rate": "choosing the learning rate of a training", "budget_usd": "training for so many dollars",
           "online": "putting what a training learns online by itself"}


def train_folder(folder: str | os.PathLike, name: str | None = None, *, dataset: str | Sequence[str],
                 arm: str | os.PathLike | None = None, cameras: Mapping[str, str] | None = None,
                 task: str | None = None, weights: str | list[str] | None = None, hold_out: int | None = None,
                 out: str | os.PathLike | None = None, api_key: str | None = None, base_url: str | None = None,
                 say: Callable[[str], Any] = print, prints: bool = False) -> Path:
    """The folder's @seq.policy trained (train), found as `sequence serve` finds it. `prints`: what its loss or its step
    raises is printed on stderr with each call on the way there, for the command, which says one line of an error;
    Python prints that for who calls the function."""
    from seq.loading import installed, its_packages, load_folder

    installed(folder, say)
    _needs(_each(dataset))
    _, cls = load_folder(folder, name, verb="train")
    try:
        with its_packages(folder):
            return train(cls, dataset=dataset, arm=arm, cameras=cameras, task=task, weights=weights, hold_out=hold_out,
                         out=out, api_key=api_key, base_url=base_url, say=say)
    except PolicyDefinitionError as exc:
        its = exc.__cause__
        if prints and its is not None and _raised_in(its, cls, recipe(cls)) is not None:
            traceback.print_exception(its)
        raise


def _counts(hold_out: int | None) -> None:
    """InvalidRequest for a `hold_out` that is no number of episodes."""
    if hold_out is not None and (isinstance(hold_out, bool) or not isinstance(hold_out, int) or hold_out < 1):
        raise InvalidRequest(f"--hold-out is how many episodes to keep out of the training: a whole number from 1, got "
                             f"{hold_out!r}")


def _these() -> tuple[str, ...]:
    """The episodes that the platform would have held out before any other, by their digests (lerobot.digests): those that the
    policy's training before this one was tested on, for the two to be told apart by the same. () where it says none."""
    said = os.environ.get("SEQ_HOLD_OUT_THESE", "")
    return tuple(said.split(",")) if re.fullmatch(r"[0-9a-f]{12}(,[0-9a-f]{12}){0,999}", said) else ()


def _left_by(said: dict, data: Any, named: Sequence) -> tuple[str, ...]:
    """The previous training's holdout by digest. An old checkpoint names only episode numbers, whose test the end of this
    training checks against that checkpoint's logged result."""
    from sequence_ai.engine import lerobot

    if known := said.get("held_out_digests"):
        return tuple(chain(*known))
    were = {os.path.normpath(name): held for name, held in zip(said.get("datasets") or (), said.get("held_out") or ())}
    its = lerobot.places(data, [were.get(os.path.normpath(str(name)), []) for name in named])
    known = lerobot.digests(data) if its else ()
    return tuple(known[e] for e in its or ())


def _begun_with(out: Path, data: Any) -> list[int] | None:
    """The episodes a saved run in `out` held out, which must stay out as it learned from every other episode."""
    from sequence_ai.engine import lerobot, train

    held = train.held_out_in(out)
    return lerobot.places(data, held) if held else None


def _asked(task: Any) -> str | None:
    """The task every episode is to be asked, with no space around it; None for none given. InvalidRequest for one that is
    no line of text."""
    if task is None:
        return None
    said = task.strip() if isinstance(task, str) else ""
    if not said:
        raise InvalidRequest(f"--task is what the robot is asked to do, in words (--task \"fold the towel\"), not {task!r}")
    if len(said) > MAX_TRAINING_TASK_CHARS:
        raise InvalidRequest(f"--task is {len(said):,} characters long: {MAX_TRAINING_TASK_CHARS} at most")
    unseen = next((c for c in said if unicodedata.category(c) in ("Cc", "Cs", "Zl", "Zp")), None)
    if unseen is not None:
        raise InvalidRequest(f"--task is one line of words, and this has {unseen!r} in it")
    return said


def on_the_platform(hold_out: int | None = None, cameras: Mapping[str, str] | None = None,
                    by: Mapping[str, Any] | None = None, task: str | None = None) -> Callable[..., Any]:
    """sequence-cloud's train. MissingPackage without it, and with one that would not hear of `hold_out` - it would have
    the policy learn from the episodes it is to be tested on -, of `cameras`, of `task` or of what is in `by`, such as its
    method and its steps."""
    from sequence_ai._core.plugins import first, needs_cloud

    _counts(hold_out)
    _asked(task)
    there = getattr(first("seq.api"), "train", None)
    if there is None:
        raise MissingPackage(needs_cloud("train(gpu=...)"))
    takes = inspect.signature(there).parameters
    for name, asked, doing in (("hold_out", hold_out is not None, "holding episodes out of a training"),
                               ("cameras", bool(cameras), "reading a camera by another name in a training"),
                               ("task", task is not None, "giving every episode of a training one task"),
                               *((name, True, _BESIDE.get(name) or f"choosing the {name} of a training")
                                 for name in by or ())):
        if asked and name not in takes and all(p.kind is not p.VAR_KEYWORD for p in takes.values()):
            raise MissingPackage(f"{doing} on the platform needs a newer sequence-cloud",
                                 hint="pip install -U sequence-ai sequence-cloud")
    return there


def _called_by(named: Sequence, folders: Sequence[Path], cameras: Mapping[str, str]) -> list[Mapping[str, str]]:
    """`cameras` for each of the datasets in `folders`. Of several, two wrist cameras that it has trade names do so in
    those where they look swapped (engine.wrists) and in no other: what a robot recorded since it was put right has
    each by its own. Where they look so in none, in every one, as it is asked."""
    from sequence_ai.engine.lerobot_check import check
    from sequence_ai.engine.wrists import swapped

    if len(folders) < 2 or not any(name != own and cameras.get(own) == name for name, own in cameras.items()):
        return [cameras] * len(folders)
    look = []
    for d, folder in zip(named, folders):
        with called(d, folder):
            its = swapped(check(folder)) or {}
        pair = {its.get("left"): its.get("right"), its.get("right"): its.get("left")}
        look.append(pair if pair.items() <= cameras.items() else None)
    pair = next(filter(None, look), {})
    others = {name: own for name, own in cameras.items() if name not in pair}
    return [others if pair and its is None else cameras for its in look]


def how_it_trains(cls: type) -> tuple[Recipe, int]:
    """A policy class's recipe, and how many steps of actions its loss is handed. PolicyDefinitionError, saying what to
    write, for a class that does not say one of them."""
    from seq.registry import registration

    spec, how = registration(cls).spec, recipe(cls)
    if how is None:
        raise PolicyDefinitionError(f"{spec.name} says no loss to train by: write {HOW_LOSS}")
    horizon = how.action_chunk_len or spec.action_chunk_valid_len
    if horizon is None:
        raise PolicyDefinitionError(f"{spec.name} does not say how many steps of actions an answer holds, which its "
                                    "loss is handed: write @policy(action_chunk_valid_len=50)")
    if not -horizon < how.action_chunk_start <= 0:
        raise PolicyDefinitionError(f"{spec.name}: @loss(action_chunk_start=...) is from {1 - horizon} to 0, for its "
                                    f"{horizon} actions to hold the one of the example's own frame, got "
                                    f"{how.action_chunk_start}")
    return how, horizon


def train(policy: type | str | os.PathLike, *, dataset: str | Sequence[str], arm: str | os.PathLike | None = None,
          cameras: Mapping[str, str] | None = None, task: str | None = None, gpu: str | None = None,
          weights: str | list[str] | None = None, max_usd: float | None = None, hold_out: int | None = None,
          method: str | None = None, steps: int | str | None = None, learning_rate: float | None = None,
          budget_usd: float | None = None,
          online: bool = False, out: str | os.PathLike | None = None, api_key: str | None = None,
          base_url: str | None = None, say: Callable[[str], Any] = print) -> Path | str:
    """Train a policy - a @sequence_ai.policy class, or the folder that holds one - by its own @sequence_ai.loss and
    @sequence_ai.optimizer: the folder that holds what training changed, which `sequence serve --weights` takes.

    `dataset`: a LeRobot dataset, a folder here or hf://org/name, or several to train on together. `arm`: the arm of
    the robot they were recorded on, as connect(arm=) takes it, where they hold its own units: what it recorded with
    that arm (connect(arm=, record=)), or a teleoperated recording or a public dataset, which the arm's recorded(row)
    reads (default: they hold the policy's; what `sequence data export` wrote always does). `cameras`: {the name the arm
    or the policy reads a camera by: the one a dataset has for it}, {"top": "up"}, for those that differ. `task`: what the
    robot is asked to do in every episode, "fold the towel", in place of what the datasets say. `weights`: as
    `sequence serve --weights` takes them (default: those the class declares); a folder an earlier training wrote is
    where this one begins. `hold_out`: how many episodes, evenly spaced, to keep out of the training and test the policy
    on once it is trained: how far its answers are from what was done in them, and how far they were before (default:
    none). `out`: the folder to write (default: ./<the policy's name>-trained); one that holds a run that was stopped is
    gone on with.

    `gpu="H100"` trains on that GPU of GS's platform, or `gpu="auto"`, for an official template, on the one it is best
    trained on, with sequence-cloud installed, and returns the name it is kept under there, "towels-v3": a dataset is
    then one of yours there, by its name, or hf://org/name, `arm` one that is there, by its name, `weights` the name of
    an earlier training, and `max_usd` the most this one may spend. There, `method` is "lora" or "full", for all of its
    weights, and `steps` how many, in place of what its code says; "auto", for either, leaves it to the platform.
    `learning_rate`: a positive, finite rate for a supported template (default: the recipe's rate).
    `budget_usd`: train for as many steps as that much pays for. `online`: what it learns is put online by itself."""
    _counts(hold_out)
    task = _asked(task)
    by = {name: said for name, said in (("method", method), ("steps", steps), ("learning_rate", learning_rate),
                                        ("budget_usd", budget_usd), ("online", online or None)) if said is not None}
    if gpu is not None or max_usd is not None or by:
        return on_the_platform(hold_out, cameras, by, task)(
            policy, dataset=dataset, arm=arm, gpu=gpu, weights=weights, max_usd=max_usd, out=out, api_key=api_key,
            base_url=base_url, say=say, **({} if hold_out is None else {"hold_out": hold_out}),
            **({"cameras": dict(cameras)} if cameras else {}), **({} if task is None else {"task": task}), **by)
    if not isinstance(policy, type):
        return train_folder(policy, dataset=dataset, arm=arm, cameras=cameras, task=task, weights=weights,
                            hold_out=hold_out, out=out, api_key=api_key, base_url=base_url, say=say)
    from types import SimpleNamespace

    import numpy as np

    from seq import lerobot_checkpoint
    from seq.data_local import column_lines, left_out_lines, still_lines
    from seq.registry import registration
    from seq.serve_local import _declared, built_from, goes_over, secrets_said, weights_dirs, weights_given
    from sequence_ai.arms import recorded
    from sequence_ai.arms.robot import kept_of
    from sequence_ai.engine import train as engine_train
    from sequence_ai.engine import trained
    from sequence_ai.engine.adapter import RegisteredAdapter
    from sequence_ai.engine.handed import WITH_HISTORY, asked, hand
    from sequence_ai.engine.kept import compiled_dir, leave_out_cpu_programs
    from sequence_ai.engine.lerobot import Episodes, Together, digests, held_out, trades
    from sequence_ai.engine.lerobot_check import _and

    leave_out_cpu_programs()
    say = printed(say)
    cls, reg = policy, registration(policy)
    spec, (how, horizon) = reg.spec, how_it_trains(cls)
    fields = {} if how.observation_offsets is None else {"batch_fields": WITH_HISTORY}
    shift = {"action_chunk_start": how.action_chunk_start} if how.action_chunk_start else {}
    history = {"observation_offsets": how.observation_offsets} if how.observation_offsets is not None else {}
    out = Path(out) if out is not None else Path(f"{spec.name}-trained")
    named = _each(dataset)

    _needs(named)
    engine_train.not_finished(out)
    lerobot_checkpoint.deployed_alone(weights, cls)
    own, before = weights_given(spec, weights)
    _needs([uri for part, uri in _declared(spec).items() if part not in own])
    if (refused := unfit()) is not None:

        refused.hint += "; or, to train on the CPU, hide the GPU: CUDA_VISIBLE_DEVICES= sequence train ..."
        raise refused
    if before is not None and os.path.realpath(before) == os.path.realpath(out):
        raise PolicyDefinitionError(f"{out} is the folder this run writes: leave it out of --weights to go on with the "
                                    "run in it, or name another with --out")
    raw_io = callable(getattr(cls, "use_robot_io", None))
    if raw_io and arm is not None:
        raise PolicyDefinitionError(f"{spec.name} trains directly on the recording: leave out --arm.")
    if raw_io and how.action_column is not None:
        raise PolicyDefinitionError(f"{spec.name} reads its action column from the robot I/O contract: "
                                    "leave action_column out of @loss.")
    robot = None if arm is None else recorded.load(arm, api_key=api_key, base_url=base_url)
    if not named:
        raise PolicyDefinitionError("name a dataset to train on: a LeRobot dataset's folder, or hf://org/name")
    folders = [dataset_dir(d, say=say) for d in named]
    captures = [] if raw_io else [_capture(folder) for folder in folders]
    for d, capture in zip(named, captures):
        its_arm = capture and capture.get("arm")
        typed = shell_word(its_arm)
        if its_arm and robot is None:
            raise PolicyDefinitionError(f"{d} holds a robot's own units, as its arm {its_arm} takes them, and the "
                                        f"policy learns from its own: add --arm {typed}, or that arm's folder")
        if its_arm and its_arm != robot.name:
            raise PolicyDefinitionError(f"{d} was recorded with the arm {its_arm}, and --arm is {robot.name}, which is "
                                        f"in other units: train on it with --arm {typed}, or that arm's folder")
        if capture is None and robot is not None:
            recorded.needs_recorded(robot)
    profile = pinned = None
    read, takes = [], list(inspect.signature(getattr(cls, how.loss)).parameters.values())[1:]
    if raw_io:
        from sequence_ai.engine.robot_io import (
            RobotEpisodes,
            checkpoint_profile,
            line_up_numbered_axes,
            one_robot,
            platform_profile,
            profile_for,
            roles_and_trades,
            said_of,
            with_names_traded,
        )

        pinned = platform_profile()

        called_by = _called_by(named, folders, cameras or {}) if pinned is None else [cameras or {}] * len(folders)
        previous = trained.about(before).get("robot_io") if pinned is None and before is not None else None
        checkpoint = (before, previous) if isinstance(previous, Mapping) else None
        declared, traded = [], []
        for d, folder, names in zip(named, folders, called_by):
            with called(d, folder):
                roles, both = roles_and_trades(folder, names) if pinned is None else (names, {})
                traded.append(both)
                own_profile = with_names_traded(profile_for(folder, cameras=roles, supplied=pinned, says=said_of(cls),
                                                            keep_robot_type=True), both)
                if isinstance(previous, Mapping):
                    check_checkpoint_units(d, before, previous, own_profile)
                declared.append(own_profile)
        profiles = line_up_numbered_axes(declared) if pinned is None else declared
        for i, (d, folder, own_profile) in enumerate(zip(named, folders, declared)):
            with called(d, folder):

                aligned = profiles[i]
                unlike = next((before for before, one in zip(named, profiles[:i]) if not one_robot(aligned, one)), None)
                if unlike is not None:
                    raise InvalidRequest(f"{folder}: its robot I/O differs from {unlike}. Train together on "
                                         "recordings with the same observation and action layout.")
                read.append(RobotEpisodes(folder, profile=own_profile, horizon=horizon, traded=traded[i]))
                throughout(d, read[-1], pinned=pinned, weights=checkpoint)
        profile = profiles[0]
        if pinned is None:
            profile = checkpoint_profile(one_unit(named, read, profile, say))
            if checkpoint is not None:
                profile = keep_checkpoint_units(profile, checkpoint[1])
    else:
        called_by = _called_by(named, folders, cameras or {})
        manifest = getattr(sys.modules.get(cls.__module__), "TRAINING_DATA", None)
        its = manifest if isinstance(manifest, Mapping) else {}
        columns, fps = its.get("columns"), its.get("recording_fps")
        own_columns = isinstance(columns, list) and columns and all(isinstance(column, str) for column in columns)
        recording_fps = fps if own_columns and type(fps) is int and fps > 0 else None
        resample = (its.get("resample_next_state_actions") is True and recording_fps is not None
                    and {"observation.state", "action"}.issubset(columns))
        for d, folder, names in zip(named, folders, called_by):
            with called(d, folder):
                one = Episodes(folder, hz=spec.hz, horizon=horizon, cameras=names, action_column=how.action_column,
                               recording_fps=recording_fps, resample_next_state_actions=resample, training_data=its)
                if robot is None and spec.arm in ("so100", "so101") and isinstance(manifest, Mapping):
                    fixed_degrees(d, one, manifest)
                read.append(one)
        for name in cameras or ():
            if all(name in one.passed_by for one in read):
                with called(named[0], folders[0]):
                    raise InvalidRequest(read[0].passed_by[name])
    for d, one in zip(named, read):
        if task is not None:
            with called(d, one.folder):
                one.ask(task)
        for line in (*column_lines(d, one, arm=robot is not None, handed=asked(takes, **fields)),
                     *left_out_lines(d, one),
                     *still_lines(d, one)):
            say(line)
        if one.late:
            say(f"{d}: {one.late}")
    if cameras:


        so: dict = {}
        for d, one, names in zip(named, read, called_by):
            both = trades({name: own for name, own in names.items() if name != own}) if pinned is None else {}
            for robots, its in ((": your robot must send them that way round too", both),
                                (": your robot still sends each by its name in the dataset" if raw_io else "",
                                 {name: own for name, own in names.items() if name not in both})):
                if its := [f"{own} as {name}" for name, own in its.items() if name not in one.passed_by]:
                    so.setdefault((_and(its), robots), []).append(str(d))
        for (its, robots), of in so.items():
            say(f"reading its camera {its}{robots}" if len(named) == 1 else
                f"{_and(of)}: reading {'its' if len(of) == 1 else 'their'} camera {its}{robots}")
        for d, names in zip(named, called_by):
            if as_they_are := [name for name in cameras if name not in names]:
                say(f"{d}: {_and(as_they_are)} do not look swapped, and are read as they are")
    if task is not None:
        say(f"every episode is asked to {_cut(task)}, whatever the dataset says of it")
        if raw_io and said_of(cls).get("task") is False:
            say(f"{spec.name} reads no task: what an episode is asked changes nothing")
    for i, d in enumerate(named if robot else ()):
        if captures[i] is not None and not captures[i].get("arm"):
            say(f"{d} holds what the policy read and answered, in its own units: read as it is, not through the arm")
            continue
        say(f"turning {d} into {spec.name}'s units with the arm {robot.name}")
        used = (captures[i] or {}).get("arm_sha256") or [robot.sha256]
        if used != [robot.sha256]:
            some = f"some episodes of {d} were" if robot.sha256 in used else f"{d} was"
            was = kept_of(used[0]) if len(used) == 1 else None
            say(f"{some} recorded with {robot.name} as it was then, and its files have changed since: every frame is "
                "read with the arm as it is now, so if its calibration changed, train with the arm as it was"
                + (f": --arm {shell_word(was)}" if was else ""))
        with called(d, folders[i]):
            read[i] = recorded.Recorded(read[i], robot)
        for line in read[i].notes:
            say(line)
        if task is not None and task not in (told := recorded.words(read[i][0]["observation"])):
            say(f"{robot.name} hands {spec.name} "
                + (f"{_cut(', '.join(told))} for it" if told else "no words: what an episode is asked changes nothing"))
    data = read[0] if len(read) == 1 else Together(read, named)
    if (untold := getattr(data, "untold", None)) is not None:
        say(f"{untold.dataset} says nothing of what its robot was asked to do: {spec.name} learns from all of them "
            "with no task, and stops if its loss reads one")
    try:
        hand(takes, f"{cls.__name__}.{how.loss}", data, named, **fields)
    except InvalidRequest as exc:
        raise PolicyDefinitionError(exc.message) from None
    kept = ()
    if hold_out is not None:
        begun = _begun_with(out, data)
        if begun is not None and len(begun) == hold_out:
            kept = begun
        else:
            earlier = trained.about(before) if before is not None else {}
            left, said = _left_by(earlier, data, named), _these()

            inherited = bool(earlier.get("held_out_digests")) and (bool(said) or hold_out <= len(left))
            there = set(digests(data)) if said else set()
            if inherited:
                there.intersection_update(left)
            these = tuple(digest for digest in said if digest in there)
            kept = held_out(data, hold_out, bool(how.skip_idle_start), these if len(these) >= hold_out else left or these,
                            only_these=inherited, **shift)
            if begun is not None and len(begun) == len(kept):
                kept = begun
    if spec.secrets:
        say(secrets_said(spec, "sequence train", "trains"))
    dirs = weights_dirs(spec, own, api_key=api_key, base_url=base_url, say=say)
    compiled_dir(spec.name)
    adapter = RegisteredAdapter(cls, SimpleNamespace(registration=reg, cls=cls))
    adapter.load(dirs, training=True)
    if before is not None:
        say(goes_over(spec, before))
    try:
        engine_train.run(adapter.built, data, loss=how.loss, optimizer=how.optimizer, step=how.step, steps=how.steps,
                         batch_size=how.batch_size, lora=how.lora and asdict(how.lora), clip_norm=how.clip_norm,
                         skip_idle=how.skip_idle_start, observation_chunk_len=how.observation_chunk_len,
                         hold_out=kept, out=out, begin=before,
                         about={"policy": spec.name, "weights": built_from(spec, own, before),
                                **({} if task is None else {"task": task}),
                                "datasets": [str(d) for d in named], **({"arm": robot.said} if robot else {}),
                                **({"cameras": dict(cameras)} if cameras else {}),
                                **({"robot_io": profile} if profile is not None else {})}, say=say, **history, **shift)
    except engine_train.Stopped as stopped:
        stopped.out = out
        raise
    except (KeyError, ValueError) as exc:
        where = _raised_in(exc, cls, how)
        if where is None:
            raise
        name, line = where
        said = f"looked up {exc}, which was not there" if isinstance(exc, KeyError) else \
            f"raised {type(exc).__name__}: {exc}"
        if name == how.loss:
            n = how.observation_chunk_len
            first = int(data.observations_fit(np.arange(len(data)), n).argmax()) if n else 0
            one = data.example(first, n, **history)["observation"]
            handed = f"It is handed {how.batch_size} at a time of: {_held(one)}"
        else:
            takes = [p.name for p in list(inspect.signature(getattr(cls, how.loss)).parameters.values())[1:]
                     if p.kind is not p.VAR_KEYWORD]
            handed = f"A batch holds what {how.loss} takes: {', '.join(takes)}"
        raise PolicyDefinitionError(f"{cls.__name__}.{name} {said} ({line}). {handed}") from exc
    finally:
        adapter.shutdown()
    if len(kept):
        from seq.held_out import tell

        del adapter
        checked_profile = trained.about(out).get("robot_io") if profile is not None else None

        def built(over: Any) -> Any:
            serves = RegisteredAdapter(cls, SimpleNamespace(registration=reg, cls=cls))
            serves.load(dirs, trained=over)
            if checked_profile is not None and (over is None or "robot_io" not in trained.about(over)):
                trained.hand_robot_io(serves.built, checked_profile)
            return serves

        plays = min(spec.action_chunk_replan_at or spec.action_chunk_valid_len or horizon, horizon)
        tell(built, data, kept, out, steps=how.steps, plays=plays, begin=before, skip_idle=bool(how.skip_idle_start), say=say)
    elif hold_out is not None:
        from seq.held_out import tell_none

        tell_none(out, steps=how.steps, say=say)
    return out


def _cut(words: str) -> str:
    """Someone's words in a line of the log: quoted, and no more than the first 80 characters of them."""
    return json.dumps(words if len(words) <= 80 else f"{words[:77]}...", ensure_ascii=False)


def _each(dataset: str | os.PathLike | Sequence) -> list:
    return [dataset] if isinstance(dataset, (str, os.PathLike)) else list(dataset)


def _needs(named: Sequence) -> None:
    """MissingPackage for all at once of what a training lacks that reads `named`, folders and hf:// repos."""
    from sequence_ai.engine.train import needs

    hugging = any(os.fspath(each).startswith("hf://") for each in named)
    needs("torch", "pyarrow", "safetensors", *["huggingface_hub"] * hugging)


def _capture(folder: Path) -> dict | None:
    """What the platform's SDK says of a dataset it wrote, the "arm" its robot was recorded with among it; None for any
    other dataset."""
    capture = folder / "meta" / "capture.json"
    return json.loads(capture.read_text()) if capture.is_file() else None


def _raised_in(exc: BaseException, cls: type, how: Recipe) -> tuple[str, str] | None:
    """(the method that raised `exc`, the policy's loss or its own step, and its line); None where neither did."""
    each = ((name, _line_in(exc, getattr(cls, name))) for name in (how.loss, how.step) if name)
    return next(((name, line) for name, line in each if line is not None), None)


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


@contextmanager
def called(named: str | os.PathLike, folder: Path) -> Iterator[None]:
    """What is wrong of the dataset in `folder` said of it as its user named it: one of Hugging Face's is in a folder
    that nobody did."""
    try:
        yield
    except InvalidRequest as exc:
        if exc.message.startswith(str(folder)):
            exc.message = os.fspath(named).rstrip("/") + exc.message[len(str(folder)):]
            exc.args = (exc.message,)
        raise


def dataset_dir(named: str | os.PathLike, *, say: Callable[[str], Any] = print) -> Path:
    """A dataset as a folder of this machine: the folder itself, or an hf://org/name[@revision] one downloaded."""
    named = os.fspath(named)
    if not named.startswith("hf://"):
        if not os.path.isdir(named):
            raise PolicyDefinitionError(f"{named}: no such folder - a dataset is a LeRobot dataset's folder, or "
                                        "hf://org/name")
        return Path(named)
    return Path(hub.folder(named, dataset=True, say=say))
