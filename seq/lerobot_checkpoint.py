

"""
A policy that `lerobot-train` trained, written as `sequence train` writes one: what is deployed, served and trained on
from then on is one kind of file.

    lerobot_checkpoint.learned("hf://org/act_pencil", Act, "act-learned")          # there, as Act trained

In one sentence: LeRobot's model.safetensors -> the same bytes, each weight under the name the class has it by -> the
means and spreads of its processor, as the class is handed statistics -> which robot it is for, read off the recording
it learned from as a training here reads one -> act-learned/trained.safetensors. No torch: a machine that only deploys
may have none.

The class's module says that it is one of LeRobot's networks, in a line of its own:

    LEROBOT_CHECKPOINT = {"type": "act", "weights": "_policy.", "config": {"dim_model": 512, "n_heads": 8}}

`type`, the policy's in its config.json; `weights`, what goes before LeRobot's own names; `config`, what else has to be
so there for it to be the network the class builds. A class that runs LeRobot's own network, whatever the checkpoint
says of it, writes three more: `does`, the steps of LeRobot's that it runs beside the ones that scale; `scales`, how a
kind is scaled where that is not by its mean and its spread; `settings`, the files of LeRobot's, beside the class, whose
classes name what a config.json may hold. use_robot_io() is then handed the checkpoint's words too (_own).
"""
from __future__ import annotations

import ast
import glob
import json
import os
import re
import shutil
import sys
from collections.abc import Callable, Mapping
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Optional

import numpy as np

from seq import hub
from seq.errors import PolicyDefinitionError
from seq.registry import registration
from sequence_ai._core.printable import printed, shell_word
from sequence_ai.engine import robot_io, trained
from sequence_ai.errors import InvalidRequest, MissingPackage

__all__ = ["adopt", "deployed_alone", "is_one", "learned", "recording_of"]

_WEIGHTS, _LORA = "model.safetensors", "adapter_model.safetensors"
_LORAS = "adapter_config.json"

_PLACES = ("", "pretrained_model", "checkpoints/last/pretrained_model")
_HEADER = 100_000_000
_STATE, _ACTION, _PICTURE = "observation.state", "action", "observation.images."


_IN = ("policy_preprocessor.json", "normalizer_processor", ("STATE", "VISUAL"), "what it is handed")
_OUT = ("policy_postprocessor.json", "unnormalizer_processor", ("ACTION",), "what it answers")
_MERGE = "https://generalsequences.com/docs/lerobot/#lora"
_WRAP = "https://generalsequences.com/docs/lerobot/#lerobot-wrap"
_TEMPLATES = ("act", "smolvla")

_PLAIN = {"rename_observations_processor", "to_batch_processor", "device_processor"}
_IMAGENET = {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}

_FROM_ITS_BASE = re.compile(r"observation\.images\.(?:empty_)?camera_?\d+")


def learned(weights: str, policy: type, out: str | os.PathLike, *, recording: Optional[str] = None,
            say: Callable[[str], Any] = print) -> Optional[dict]:
    """What `weights` - hf://org/name, or a folder here - says of its robot (adopt), where it is a checkpoint of
    LeRobot's and `policy` one that takes them: it is then in `out`, as `policy` trained. None where it is not.
    `recording`: what it learned from, a folder or hf://org/name too, by default what its trainer wrote down; of Hugging
    Face's, all but its videos is downloaded."""
    there = weights.startswith("hf://")
    if _takes(policy) is None or not (there or os.path.isdir(weights)):
        return None
    given, say = weights, printed(say)
    if there:
        _can_read()
        given, weights = _downloaded(weights, say)
    folder = given and _found(given, weights)
    if not folder:
        return None
    named, recording = recording, recording or recording_of(folder)
    _whole(folder, weights, recording)
    if recording is None:
        raise InvalidRequest(f"{weights} does not say what it learned from, which says what robot it is for: name that "
                             "recording with --dataset, a folder here or hf://org/name")
    its, frames = recording, recording
    if recording.startswith("hf://"):
        _can_read()
        its = recording.partition("@")[0]
        try:
            frames = hub.folder(recording, dataset=True, only=("meta/*", "data/*"), say=say)
        except PolicyDefinitionError as exc:
            if named:
                raise
            raise PolicyDefinitionError(f"{exc}. {weights} learned from it, and it says what robot that is: if you "
                                        "have it elsewhere, name it with --dataset, a folder here or hf://org/name"
                                        ) from exc
    robot = adopt(folder, policy, frames, out)
    say(f"robot       {_robot(robot)}, as recorded in {its}")
    return robot


def deployed_alone(weights: Any, policy: type) -> None:
    """PolicyDefinitionError where one of `weights`, as sequence serve and sequence train on this machine take them, is
    a checkpoint of LeRobot's and `policy` one that takes those: a deploy alone writes one as training does."""
    if _takes(policy) is None:
        return
    for given in map(os.fspath, [weights] if isinstance(weights, (str, os.PathLike)) else weights or ()):
        if given.startswith("hf://") or _found(given, given) is not None:
            typed = shell_word(given)
            raise PolicyDefinitionError(f"--weights {typed}: a policy that LeRobot trained goes to the platform as it "
                                        f"is, with sequence deploy <the policy's folder> --weights {typed}; here "
                                        "--weights takes what sequence train wrote")


def is_one(folder: str | os.PathLike) -> bool:
    """Whether `folder` is a checkpoint of LeRobot's: the pretrained_model its trainer writes, or a repo of one."""
    return (Path(folder) / _WEIGHTS).is_file() and isinstance(_said(folder, "config.json").get("type"), str)


def recording_of(folder: str | os.PathLike) -> Optional[str]:
    """The recording a checkpoint learned from, hf://org/name, as its trainer wrote it down; None where it does not say
    one."""
    data = _said(folder, "train_config.json").get("dataset")
    repo = data.get("repo_id") if isinstance(data, Mapping) else None
    if not isinstance(repo, str) or repo.count("/") != 1:
        return None
    return f"hf://{repo}@{data['revision']}" if data.get("revision") else f"hf://{repo}"


def adopt(folder: str | os.PathLike, policy: type, recording: str | os.PathLike, out: str | os.PathLike) -> dict:
    """The checkpoint in `folder` as `policy` trained, in `out`, and what it says of its robot. `recording`: what it
    learned from, of which its videos may be left out. InvalidRequest, saying which, where it is another network than
    `policy` builds, was handed anything but its robot's own numbers, scaled, or learned from another recording."""
    folder, spec = Path(folder), registration(policy).spec
    config, name = _said(folder, "config.json"), spec.name
    takes = _network(config, policy, name)
    _plays(config, spec)
    _whole(folder, "this checkpoint", recording)
    numbers, steps = _scales(folder, config, name, takes)

    says = {word: said for word, said in robot_io.said_of(policy).items() if word not in {"most_pixels", "max_cameras"}}
    profile, own = robot_io.profile_for(Path(recording), says=says), {}
    if "does" in takes:
        profile, own = _own(config, numbers, profile, steps, recording)
    else:
        _of_the_same_robot(config, profile, recording)
    frames = robot_io.RobotEpisodes(Path(recording), profile=profile, horizon=spec.action_chunk_valid_len, videos=False)
    profile = robot_io.statistics(frames, profile, None)
    _as_recorded(numbers, frames, profile, recording)
    stats = {ours: {k: numbers[theirs][k] for k in ("mean", "std")}
             for ours, theirs in (("state", _STATE), ("actions", _ACTION))}
    _write(folder / _WEIGHTS, takes["weights"], Path(out),
           {"format": 1, "lora": None, "began": {}, "over": {}, "complex": [], "stats": trained._listed(stats),
            "robot_io": profile, **own})
    return profile


def _can_read() -> None:
    """MissingPackage where what reads a download is not here, a plain install having neither: said before the download,
    of both at once."""
    if lacks := [p for p in ("huggingface_hub", "pyarrow") if find_spec(p) is None]:
        raise MissingPackage("a policy that LeRobot trained, and the recording it learned from, are read here with "
                             + " and ".join(lacks), hint="pip install 'sequence-ai[data]'")


def _downloaded(weights: str, say: Callable[[str], Any]) -> tuple[Optional[str], str]:
    """(The checkpoint that `weights`, hf://org/name, names, in a folder here; the address of that one): it alone of a
    repo that holds a whole training's, 900 MB each. (None, `weights`) where it holds none; InvalidRequest where it holds
    several, and none in a place of its own (_PLACES)."""
    paths = hub.files(weights)
    if paths is None:
        return hub.folder(weights, say=say), weights
    names: dict = {}
    for path in paths:
        names.setdefault(os.path.dirname(path), set()).add(os.path.basename(path))
    held = sorted(at for at, its in names.items() if "config.json" in its and its & {_WEIGHTS, _LORA})
    if not held:
        return None, weights
    its = next((at for at in _PLACES if at in held), held[0] if len(held) == 1 else None)
    if its is None:
        one = shell_word(f"{weights.rstrip('/')}/{held[-1]}")
        raise InvalidRequest(f"{weights} holds {len(held)} checkpoints, each in a folder of its own. Name one: --weights "
                             f"{one}")
    if its:
        weights = f"{weights.rstrip('/')}/{its}"
    return hub.folder(weights, say=say, only=() if its else tuple(map(glob.escape, sorted(names[""])))), weights


def _found(given: str | os.PathLike, called: str) -> Optional[Path]:
    """The checkpoint in `given`, which its owner calls `called`: itself, or further down where it is what LeRobot's
    trainer was told to write in. InvalidRequest where LeRobot would answer with what a LoRA training added to a
    policy."""
    for at in (Path(given, place) for place in _PLACES):
        whole, lora = is_one(at), any((at / file).is_file() for file in (_LORAS, _LORA))
        if whole and not (lora and _said(at, "config.json").get("use_peft")):
            return at
        if lora:
            base = _said(at, _LORAS).get("base_model_name_or_path") or "the policy it began from"

            its = (f"its config.json says use_peft, and LeRobot answers with what training added to {base}, not with the "
                   f"{_WEIGHTS} beside it" if whole else f"it holds only what training added to {base}")
            raise InvalidRequest(f"{called} is a LoRA: {its}. Merge the two first, then deploy the folder that makes: "
                                 f"{_MERGE}")
    return None


def _whole(folder: Path, called: str, recording: Any) -> None:
    """InvalidRequest, with what to run, where the checkpoint in `folder` lacks a file that says how it scales, as all
    did before LeRobot 0.4. `called`: what its owner calls it; `recording`: what it learned from, None where that is not
    known: what LeRobot writes again does not say it."""
    for side, _, _, what in (_IN, _OUT):
        if _said(folder, side).get("steps"):
            continue
        repo = called.removeprefix("hf://").rstrip("/") if called.startswith("hf://") else ""

        its = shell_word(repo if re.fullmatch("[^/@]+/[^/@]+", repo) else folder)
        to = shell_word(f"./{Path(repo.partition('@')[0] or folder.resolve()).name}_migrated")
        learned_from = shell_word(recording) if recording else "<the recording it learned from>"
        raise InvalidRequest(
            f"{called} has no {side}, which says how it scales {what}: LeRobot wrote none before 0.4. Have LeRobot write it "
            f"again:\n    python -m lerobot.processor.migrate_policy_normalization --pretrained-path {its} --output-dir "
            f"{to}\nThen deploy with --weights {to} --dataset {learned_from}")


def _takes(policy: type) -> Optional[Mapping]:
    """What the class's module says of the checkpoints of LeRobot's that it takes; None where it takes none."""
    return getattr(sys.modules.get(policy.__module__), "LEROBOT_CHECKPOINT", None)


def _network(config: Mapping, policy: type, name: str) -> Mapping:
    """`policy`'s LEROBOT_CHECKPOINT, once `config` is seen to be the network it builds."""
    takes = _takes(policy)
    kind = config.get("type")
    if takes is None or takes["type"] != kind:
        its = "no checkpoint of LeRobot's" if takes is None else f"LeRobot's {takes['type']}"
        then = (f"sequence init {shell_word(kind)} {shell_word(f'my_{kind}')} makes one that takes it" if kind in _TEMPLATES else
                f"wrap it in a class of your own, {_WRAP}")
        raise InvalidRequest(f"this is a{'n' if str(kind)[:1] in 'aeiou' else ''} {kind} that LeRobot trained, and {name} "
                             f"takes {its}: {then}")
    for key, built in takes.get("config", {}).items():
        if config.get(key, built) != built:
            raise InvalidRequest(f"this checkpoint is another network than {name} builds: its {key} is {config[key]}, "
                                 f"and {name}'s is {built}")
    if strange := _strange(config, policy, takes):
        raise InvalidRequest(f"this checkpoint's config.json has {_words(strange)}, which the LeRobot in "
                             "third_party/lerobot does not know: another LeRobot trained it. Put that one's source there, "
                             "and deploy again")
    return takes


def _strange(config: Mapping, policy: type, takes: Mapping) -> list[str]:
    """What `config` holds that no class of the class's `settings` names, which LeRobot refuses to read; none where those
    files are not beside it (`sequence init --no-source`)."""
    knows, beside = {"type"}, Path(getattr(sys.modules[policy.__module__], "__file__", None) or "").parent
    try:
        parsed = [ast.parse((beside / file).read_text(encoding="utf-8")) for file in takes.get("settings", ())]
    except (OSError, SyntaxError):
        return []
    knows |= {line.target.id for file in parsed for one in file.body if isinstance(one, ast.ClassDef)
              for line in one.body if isinstance(line, ast.AnnAssign) and isinstance(line.target, ast.Name)}
    return sorted(set(config) - knows) if parsed else []


def _plays(config: Mapping, spec: Any) -> None:
    """InvalidRequest where a robot would play the checkpoint's answers otherwise than LeRobot does: on past the steps
    of one that LeRobot plays before it asks again, or each for itself where LeRobot averages them."""
    steps, name = config.get("chunk_size"), spec.name
    plays = spec.action_chunk_valid_len
    asks = spec.action_chunk_replan_at or plays
    if (averaged := config.get("temporal_ensemble_coeff")) is not None:
        raise InvalidRequest(f"this checkpoint's temporal_ensemble_coeff is {averaged}: LeRobot asks it at every step and "
                             f"averages what it answered for that one, and {name} plays each answer for itself. To have "
                             "it so, put null for it in the checkpoint's config.json, and for its n_action_steps how "
                             f"many of an answer's {steps} steps to play before it is asked again")
    first = config.get("n_action_steps", steps)
    if steps != plays or first < asks:
        ask = min(first, max(1, steps * asks // plays))
        raise InvalidRequest(f"this checkpoint answers {steps} steps at a time, of which LeRobot plays {first}, and "
                             f"{name} is written for {plays}, asking again at step {asks}: in policy.py put {steps} for "
                             f"its action_chunk_valid_len and {ask} for its action_chunk_replan_at")


def _scales(folder: Path, config: Mapping, name: str, takes: Mapping) -> tuple[dict, dict]:
    """{a feature: its "mean" and "std"} that the checkpoint scales by: its state's and its cameras' as it is handed
    them, its action's as it answers one. And {a step of its processors that the class runs too: what it was told}."""
    read, told, does, scales = {}, {}, takes.get("does", ()), takes.get("scales", {})
    for (side, scaler, kinds, what), features in ((_IN, "input_features"), (_OUT, "output_features")):
        steps = _said(folder, side)["steps"]
        for step in steps:
            kind, said = step.get("registry_name") or step.get("class"), step.get("config") or {}
            if kind not in (*_PLAIN, *does, scaler) or said.get("rename_map") and kind not in does:
                raise InvalidRequest(f"this checkpoint's robot goes through its {kind} before it is read or moved, which "
                                     f"{name} does not do")
            if kind in does:
                told[kind] = said
        scaled = next((step for step in steps if step["registry_name"] == scaler), {})
        how = (scaled.get("config") or {}).get("norm_map") or {}
        for kind in kinds:
            if how.get(kind) != (its := scales.get(kind, "MEAN_STD")):
                raise InvalidRequest(f"this checkpoint scales {kind} by {how.get(kind) or 'nothing'}, and {name} by "
                                     + ("its mean and its spread alone" if its == "MEAN_STD" else its))
        numbers = _beside(folder, scaled.get("state_file"), side)
        held = _header(numbers)
        for feature, said in (config.get(features) or {}).items():
            if _is_camera(feature, said) and "VISUAL" in scales:
                continue
            read[feature] = at = {k: _numbers(numbers, held, f"{feature}.{k}") for k in ("mean", "std")}
            if feature.startswith(_PICTURE):
                if not all(v is not None and v.shape == (3,) and np.allclose(v, _IMAGENET[k], atol=1e-4)
                           for k, v in at.items()):
                    raise InvalidRequest(f"this checkpoint scales its camera {feature.removeprefix(_PICTURE)} by other "
                                         f"numbers than ImageNet's, which are {name}'s: train it with LeRobot's "
                                         "--dataset.use_imagenet_stats=true, its default")
            elif any(v is None for v in at.values()):
                raise InvalidRequest(f"{numbers.name} does not hold the mean and the spread of {feature}, which this "
                                     f"checkpoint scales {what} by: copy the checkpoint again")
    return read, told


def _beside(folder: Path, name: Any, side: str) -> Path:
    """The file of the checkpoint that its `side` names, in the checkpoint's own folder: where a name or a link leads
    out of it, InvalidRequest. In Hugging Face's cache each file is a link to the blobs beside its repo's snapshots, and
    from huggingface_hub 1.32 on a large one's blob is a link to those that the cache keeps once for all its repos."""
    at, home = folder / str(name), folder.resolve()
    own = [home]
    if repo := next((up.parent for up in home.parents if up.name == "snapshots"), None):
        own += [repo / "blobs", *([repo.parent / "blobs"] if repo.name.startswith("models--") else [])]
    if not name or ".." in Path(name).parts or not any(at.resolve().is_relative_to(place) for place in own):
        raise InvalidRequest(f"this checkpoint's {side} takes its numbers from {name or 'no file'}, which is outside "
                             "its folder: copy the checkpoint again, whole")
    return at


def _of_the_same_robot(config: Mapping, profile: Mapping, recording: Any) -> None:
    """InvalidRequest where the recording's joints or cameras are not those the checkpoint reads and moves."""
    its = {**config.get("input_features", {}), **config.get("output_features", {})}
    seen = {_STATE: tuple(profile["state"]["shape"]), _ACTION: tuple(profile["action"]["shape"])}
    for camera in profile["cameras"]:
        shape = tuple(camera["shape"])
        high, wide = shape[:2] if shape[-1] == 3 else shape[1:]
        seen[_PICTURE + camera["key"]] = (3, high, wide)
    for feature in dict.fromkeys((*its, *seen)):
        read, has = tuple((its.get(feature) or {}).get("shape") or ()), seen.get(feature, ())

        if read != has and not (len(has) == 3 and read == (3, *(n + n % 2 for n in has[1:]))):
            raise InvalidRequest(f"{recording} is not what this checkpoint learned from: it has {_shaped(has)} for "
                                 f"{feature}, and the checkpoint {_shaped(read)}. Name the recording it learned from")


def _own(config: Mapping, numbers: Mapping, profile: Mapping, steps: Mapping, recording: Any) -> tuple[dict, dict]:
    """(`profile` with the cameras that the network reads, each as it was recorded, which is what a robot sends it by;
    beside it "lerobot", what the class makes the network of: the checkpoint's own config, and what each of `steps` was
    told, which LeRobot goes by where the config says another; no word for a robot).
    The network makes each picture the size it reads, and LeRobot leaves dark a camera that it has from the policy it went
    on from and the recording has not. InvalidRequest where the recording is another robot's, or lacks a camera that the
    checkpoint was shown: its arm would only move worse."""
    renamed = steps.get("rename_observations_processor", {}).get("rename_map") or {}
    its = [name for name, said in (config.get("input_features") or {}).items() if _is_camera(name, said)]
    has, was = [camera["feature"] for camera in profile["cameras"]], {now: name for name, now in renamed.items()}
    fed = {renamed.get(name, name) for name in has}
    lost = [name for name in its if name not in fed and (name in was or not _FROM_ITS_BASE.fullmatch(name))]
    seen = [camera for camera in profile["cameras"] if renamed.get(camera["feature"], camera["feature"]) in its]
    if lost or not seen:
        reads = [was.get(name, name) for name in its if name in fed or name in lost] or its
        raise InvalidRequest(
            f"{recording} is not what this checkpoint learned from: its cameras are {_cameras(has)}, and the checkpoint "
            f"reads {_cameras(reads)}. Name the recording it learned from" + (
                f". If it learned without {_cameras([was.get(name, name) for name in lost])}, take {_cameras(lost)} out of "
                "input_features in its config.json" if seen else ""))

    joints = {feature: {"shape": numbers[feature]["mean"].shape} for feature in (_STATE, _ACTION) if feature in numbers}
    _of_the_same_robot({"input_features": joints}, {**profile, "cameras": []}, recording)
    return {**profile, "cameras": seen}, {"lerobot": {"config": dict(config), "steps": dict(steps)}}


def _as_recorded(numbers: Mapping, frames: Any, profile: Mapping, recording: Any) -> None:
    """InvalidRequest where a joint is somewhere else in the recording than the checkpoint was taught: another robot's,
    or the same one's in other units, whose reach would be taken for this one's. A recording that has grown since is
    the same robot's still. LeRobot takes a spread in float32, from squares: of a joint that hardly moved it is
    roundings, up to a few hundredths of where it stood, and the recording's own statistics have the same."""
    columns, wrote = frames.columns(), _said(recording, "meta/stats.json")
    for at, feature in ((("state",), _STATE), (("actions",), _ACTION)):
        here, mean, std = columns[at].reshape(len(frames), -1), *(numbers[feature][k] for k in ("mean", "std"))
        own, spread = here.mean(0, dtype=np.float64), here.std(0, dtype=np.float64)
        room = np.maximum(std, 1e-3 * np.maximum(1.0, np.abs(mean)))
        its = (wrote.get(feature) or {}).get("std")
        rounded = np.isclose(std, its if np.shape(its) == std.shape else np.nan, rtol=1e-4, atol=0) & (
            std < 0.05 * np.abs(mean))
        odd = np.flatnonzero((np.abs(own - mean) > room) | (spread > 2 * room) | (2 * spread + 1e-3 < std) & ~rounded)
        if len(odd):
            joint = profile["state" if feature == _STATE else "action"]["names"][odd[0]]
            raise InvalidRequest(f"{recording} is not what this checkpoint learned from: {joint} is {own[odd[0]]:.4g} "
                                 f"on average there, give or take {spread[odd[0]]:.4g}, and was {mean[odd[0]]:.4g}, "
                                 f"give or take {std[odd[0]]:.4g}, as it learned. Name the recording it learned from")


def _write(weights: Path, before: str, out: Path, about: Mapping) -> None:
    """The weights of `weights` in trained.FILE of `out`, each under its name after `before`, the bytes as they are."""
    out.mkdir(parents=True, exist_ok=True)
    held = _header(weights)
    said = {"__metadata__": {"sequence_ai": json.dumps(about)}, **{before + name: t for name, t in held[0].items()}}
    head = json.dumps(said, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    new = out / f".{trained.FILE}"
    with open(weights, "rb") as there, open(new, "wb") as here:
        there.seek(held[1])
        here.write(len(head).to_bytes(8, "little") + head)
        shutil.copyfileobj(there, here, 1 << 24)
        here.flush()
        os.fsync(here.fileno())
    os.replace(new, out / trained.FILE)


def _header(path: Path) -> tuple[dict, int]:
    """({a tensor's name: its "dtype", "shape" and "data_offsets"}, where those count from) of a safetensors file."""
    try:
        with open(path, "rb") as f:
            size = int.from_bytes(f.read(8), "little")
            held = json.loads(f.read(size)) if size < min(_HEADER, os.fstat(f.fileno()).st_size) else None
    except (OSError, ValueError):
        held = None
    if not isinstance(held, dict):
        raise InvalidRequest(f"{path} is not there, or is no safetensors file: copy the checkpoint again")
    held.pop("__metadata__", None)
    return held, 8 + size


def _numbers(path: Path, held: tuple[dict, int], name: str) -> Optional[np.ndarray]:
    """A small tensor of a safetensors file, flat, in float64; None where it has none of that name."""
    said, start = held
    if name not in said:
        return None
    (begin, end), kind = said[name]["data_offsets"], {"F32": "<f4", "F64": "<f8", "F16": "<f2"}.get(said[name]["dtype"])
    if kind is None:
        return None
    with open(path, "rb") as f:
        f.seek(start + begin)
        return np.frombuffer(f.read(end - begin), kind).astype(np.float64)


def _said(folder: str | os.PathLike, name: str) -> dict:
    """What a file of JSON in `folder` says; {} where there is none, or it is no JSON."""
    try:
        said = json.loads((Path(folder) / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return said if isinstance(said, dict) else {}


def _is_camera(feature: str, said: Mapping) -> bool:
    """Whether a feature of a config.json is a camera: LeRobot's own pusht calls its one observation.image."""
    return said.get("type") == "VISUAL" or feature.startswith(_PICTURE)


def _cameras(features: list[str]) -> str:
    return _words([feature.removeprefix(_PICTURE) for feature in features])


def _words(names: list[str]) -> str:
    """Names in a sentence: "top", "top and wrist", "top, side and wrist"."""
    return " and ".join(filter(None, (", ".join(names[:-1]), *names[-1:])))


def _robot(profile: Mapping) -> str:
    """A robot as its owner recorded it: "6 joints, cameras top and wrist, 30 frames a second"."""
    moves, cameras = len(profile["action"]["names"]), [camera["key"] for camera in profile["cameras"]]

    joints = sum(len(arm["action"]) for arm in profile["arms"] or ())
    sees = f", camera{'s' * (len(cameras) > 1)} {_words(cameras)}" if cameras else ""
    return (f"{moves} joints" if joints == moves else f"an action of {moves} numbers") + (
        f"{sees}, {profile['fps']:g} frames a second")


def _shaped(shape: tuple) -> str:
    """A feature's shape in words: "6 numbers", "640x480", "nothing"."""
    return f"{shape[2]}x{shape[1]}" if len(shape) == 3 else f"{shape[0]} numbers" if shape else "nothing"
