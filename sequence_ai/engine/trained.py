# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What training changed of a policy, in one file, and that file laid over the policy again.

    from sequence_ai.engine import trained

    weights = trained.trainable(policy, lora={"rank": 16, "alpha": 16.0, "on": None, "whole": "action_head"})
    ...                                                           # {name: parameter}: train them
    trained.save(policy, weights, "towels-trained")               # what changed: towels-trained/trained.safetensors
    trained.lay("towels-trained", another_policy)                 # built from the same weights: now the trained one
    trained.apart({"base": "pi05", "mine": "towels-trained"})     # ("towels-trained", {"base": "pi05"})

In one sentence: a policy's torch modules are found through its attributes, as the engine finds them to make them
faster, so each weight has one name wherever the policy is built (policy.model.layers.0.q_proj.weight) -> what is
trained is those that take a gradient, or, with LoRA, two small matrices on each linear layer and the parts named to be
trained whole -> save writes them by name, and with them what else the policy answers by and its own weights do not
give: the buffers of its state, and a weight that moved with those trained, as an average of them does -> lay copies
each into a policy built from its own weights, a LoRA pair added to its layer's weight, or hands them to the
@seq.trained method of one that answers with no torch module: in JAX, say, or an engine of its own.

WHY what changed and not a checkpoint of the policy's own form: how a policy writes its weights is its own code, which
serves and never needed to; by name nothing more has to be written, the policy's class stays as it is, and a LoRA run
is a few megabytes laid over weights a machine already has.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..errors import InvalidRequest
from .cuda_graphs import modules_of
from .kept import PIECE

__all__ = ["FILE", "Trained", "about", "apart", "begin", "buffers_of", "changed", "hand_stats", "holds", "lay",
           "others", "prints", "put", "read", "save", "stats_of", "takes_stats", "tensors_of", "trainable"]

FILE = "trained.safetensors"
_A, _B = ".lora_A", ".lora_B"
# A safetensors file's dtypes, as torch names them.
_DTYPES = {"F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16", "BOOL": "bool",
           "I64": "int64", "I32": "int32", "I16": "int16", "I8": "int8",
           "U64": "uint64", "U32": "uint32", "U16": "uint16", "U8": "uint8"}
_PRINTED = 32                   # how many of a weight's numbers tell it (prints)


class Trained(dict):
    """The weights training changes, {name: tensor}, with `lora` as trainable() was given it (None: the weights
    themselves), `dtypes`, the dtype each had before it was trained in float32, `began`, every weight of the policy as
    prints() told it before the training, its axes too, `over`, those that are not trained so told, which these are
    nothing without, and `still`, the bits of those, added up: one that is another later moved with these. `counts`,
    where the policy takes its own steps (None: it does not): torch's count of the changes made to each of those, which
    a step may put in another order and leave its sum as it was."""

    lora: Optional[dict] = None
    dtypes: dict = {}
    began: dict = {}
    over: dict = {}
    still: dict = {}
    counts: Optional[dict] = None


def tensors_of(policy: Any) -> dict:
    """{name: parameter} of every weight of `policy`'s torch modules; one that two names lead to has the first."""
    found, seen = {}, set()
    for path, root in modules_of(policy).items():
        for name, weight in root.named_parameters():
            if id(weight) not in seen:
                seen.add(id(weight))
                found[_name(path, name)] = weight
    return found


def buffers_of(policy: Any) -> dict:
    """{name: (the module that has it, its name there)} of every buffer of `policy`'s torch modules that is of its
    state, as their state_dict tells it: the running statistics of a normalization, say. One not made yet, None, too."""
    found, seen = {}, set()
    for path, root in modules_of(policy).items():
        for name, module in root.named_modules():
            if id(module) not in seen:
                seen.add(id(module))
                found.update({_name(path, name, key): (module, key) for key in module._buffers
                              if key not in module._non_persistent_buffers_set})
    return found


def _name(*parts: str) -> str:
    """A name on the policy, the same whether or not a module in it is compiled: torch.compile wraps one in another."""
    return ".".join(part for part in ".".join(parts).split(".") if part and part != "_orig_mod")


def prints(tensors: Mapping, axes: bool = False) -> dict:
    """{name: characters} that tell each of `tensors` from the same weight of another checkpoint (others): a few of its
    numbers, in bfloat16. `axes`: and from itself with its axes, or the heads along one, in another order (_across)."""
    import torch

    if not tensors:
        return {}
    with torch.no_grad():
        some = [(_across(t.detach()) if axes else t.detach().reshape(-1)[:: max(1, t.numel() // _PRINTED)][:_PRINTED])
                .to(torch.bfloat16) for t in tensors.values()]
        bits = torch.cat([s.to("cpu") for s in some]).view(torch.int16).numpy().astype("<i2")
    ends = np.cumsum([len(s) for s in some])
    return {name: bits[end - len(s): end].tobytes().hex() for name, s, end in zip(tensors, some, ends)}


def _across(tensor: Any) -> Any:
    """_PRINTED of `tensor`'s numbers, from places all over it. Those at even steps are, in a matrix with a multiple of
    _PRINTED rows, all of its first column, which is the same where the others are in another order."""
    import torch

    count, shape = tensor.numel(), tuple(tensor.shape) or (1,)
    if not count:
        return tensor.reshape(-1)
    places = np.arange(min(count, _PRINTED)) * (int(count * 0.618034) | 1 if count > _PRINTED else 1) % count
    return tensor.reshape(shape)[tuple(torch.from_numpy(i).to(tensor.device) for i in np.unravel_index(places, shape))]


def others(were: Mapping, these: Mapping) -> str:
    """Which weights, as prints() tells them, are not in `these` what they `were`: "3 of 8 differ, model.0.weight among
    them", or "" for none. One checkpoint is the same in float32, bfloat16 and float16."""
    other = [n for n, was in were.items() if not _alike(was, these.get(n, ""))]
    return f"{len(other)} of {len(were)} differ, {other[0]} among them" if other else ""


def _alike(was: str, now: str) -> bool:
    if len(was) != len(now):
        return False
    a, b = (np.frombuffer(bytes.fromhex(bits), "<u2") for bits in (was, now))
    x, y = ((bits.astype(np.uint32) << 16).view(np.float32) for bits in (a, b))
    with np.errstate(invalid="ignore"):
        # what rounding to float16, whose least step is 6e-8, and to bfloat16, one after the other, can put between them
        return bool(((a == b) | (np.abs(x - y) <= np.maximum(2.0 ** -7 * np.abs(x), 6e-8))).all())


def trainable(policy: Any, lora: Optional[Mapping] = None) -> Trained:
    """
    The weights of `policy` to train, made ready: with `lora` ({"rank", "alpha", "on", "whole"}), two matrices on each
    linear layer whose name holds the regular expression `on` (None: every one), each weight whose name holds `whole`
    as it is (None: none), all else kept; without, every weight that takes a gradient, as the policy's own code left
    them. In float32 whatever the policy runs in: in half precision a small step rounds to none.

    InvalidRequest where there is nothing to train.
    """
    import torch

    if not modules_of(policy):
        raise InvalidRequest(f"{type(policy).__name__} holds no torch module in its attributes: what is trained is the "
                             "weights of one, self.model = .... A policy that answers in JAX, say, makes one of the "
                             "same model where its __init__ is handed training=True, and takes what that one learned "
                             "by @sequence_ai.trained")
    _out_of_inference_mode(policy)
    out, held = Trained(), tensors_of(policy)
    out.lora, out.dtypes = None if lora is None else dict(lora), {}
    on, whole = (None, None) if lora is None else (lora["on"], lora.get("whole"))
    if lora is not None:
        for name, weight in held.items():
            weight.requires_grad_(whole is not None and re.search(whole, name) is not None)
    for name, weight in held.items():
        if weight.requires_grad:
            out.dtypes[name] = weight.dtype
            _in_full(weight)
            out[name] = weight
    if lora is None and not out:
        raise InvalidRequest("no weight of the policy takes a gradient: leave requires_grad on for those to train, "
                             "or train a LoRA, @lora(rank=16)")
    if whole is not None and not out:
        raise InvalidRequest(f"no weight of the policy has {whole!r} in its name: they begin {_begin(held)}")
    for name, (module, key) in buffers_of(policy).items():
        if isinstance(module, torch.nn.modules.batchnorm._NormBase) and module._buffers[key] is not None:
            out.dtypes[name] = module._buffers[key].dtype
            for tensor in (module._buffers[key], *module._parameters.values()):     # it computes with all in one
                _in_full(tensor)
    rest = {n: t for n, t in held.items() if n not in out}
    out.began, out.over, out.still = prints(held, axes=True), prints(rest), _bits(rest)
    if lora is None:
        return out
    shared = _shared(policy)
    pairs = {}
    for path, root in modules_of(policy).items():
        for name, layer in root.named_modules():
            name = _name(path, name)
            # one whose weight is its own, under that name, is one a pair can be added to where the policy serves
            if isinstance(layer, torch.nn.Linear) and re.search(on or "", name) and f"{name}.weight" in rest \
                    and layer.weight.is_floating_point() and id(layer.weight) not in shared:
                pairs[name + _A], pairs[name + _B] = _pair(layer, int(lora["rank"]), lora["alpha"] / lora["rank"])
    if not pairs:
        raise InvalidRequest(f"no linear layer of the policy has {on!r} in its name: its weights begin {_begin(held)}"
                             if on else "the policy has no linear layer for a LoRA: train its weights, without "
                             "@lora")
    out.update(pairs)
    return out


def _in_full(tensor: Any) -> None:
    """`tensor`, where it is in half precision, in float32."""
    import torch

    if tensor is not None and tensor.dtype in (torch.float16, torch.bfloat16):
        tensor.data = tensor.data.float()


def _bits(tensors: Mapping) -> dict:
    """{name: the bits of each of its numbers, added up} of `tensors`, asked of their device once.
    WHY PIECE of them at a time: torch adds whole numbers up in a copy of 8 bytes each, which of a language model's
    embedding is 4 GB, and a GPU that trains may have none left: the run would end as it saves, its every step done."""
    import torch

    whole = {1: torch.int8, 2: torch.int16, 4: torch.int32}
    sums = []
    for t in tensors.values():
        if not t.numel():
            sums.append(torch.zeros((), dtype=torch.int64, device=t.device))
            continue
        size = t.element_size()
        dtype = whole.get(size, torch.int64)
        # An element wider than int64 counts as several words toward the reduction's memory limit.
        count = max(1, PIECE // max(1, size // 8))
        partial = []
        for piece in _flat_pieces(t.detach(), count):
            # A dtype view needs adjacent words, including for a singleton sliced out of a strided weight.
            if piece.stride(0) != 1:
                piece = piece.clone(memory_format=torch.contiguous_format)
            partial.append(piece.view(dtype).sum())
        sums.append(torch.stack(partial).sum())
    return dict(zip(tensors, torch.stack([s.to(sums[0].device) for s in sums]).tolist())) if sums else {}


def _flat_pieces(tensor: Any, count: int) -> Iterator[Any]:
    """Flatten a strided weight in bounded slices: taking its bits never needs a contiguous copy of the whole weight."""
    if tensor.is_contiguous() or tensor.numel() <= count:
        yield from tensor.reshape(-1).split(count)
        return
    # Slicing the longest axis makes progress even if one slice still holds more than count numbers.
    axis = max(range(tensor.ndim), key=tensor.size)
    per_slice = tensor.numel() // tensor.size(axis)
    for part in tensor.split(max(1, count // per_slice), dim=axis):
        yield from _flat_pieces(part, count)


def _shared(policy: Any) -> set:
    """The ids of the weights two modules hold - a language model's last layer, its embedding's too. A LoRA on one of
    them would be laid over both."""
    held = [id(p) for module in {id(m): m for root in modules_of(policy).values() for m in root.modules()}.values()
            for p in module._parameters.values() if p is not None]
    return {i for i in held if held.count(i) > 1} if len(set(held)) < len(held) else set()


def _begin(names: Any) -> str:
    """How `names` begin, for a message: model.vision, model.expert."""
    begins = list(dict.fromkeys(".".join(n.split(".")[:2]) for n in names))
    return ", ".join(begins[:6]) + (", ..." if len(begins) > 6 else "")


def _pair(layer: Any, rank: int, scale: float) -> tuple:
    """LoRA's two matrices on `layer`, which answers as before until they are trained: the second starts at zero."""
    import torch

    weight = layer.weight
    a = torch.nn.Parameter(torch.empty(rank, layer.in_features, device=weight.device, dtype=torch.float32))
    b = torch.nn.Parameter(torch.zeros(layer.out_features, rank, device=weight.device, dtype=torch.float32))
    torch.nn.init.kaiming_uniform_(a, a=5 ** 0.5)
    layer.register_parameter("lora_A", a)
    layer.register_parameter("lora_B", b)
    linear = torch.nn.functional.linear

    def add(module: Any, args: tuple, kwargs: dict, out: Any) -> Any:
        x = args[0] if args else kwargs["input"]
        return out + (linear(linear(x.to(a.dtype), a), b) * scale).to(out.dtype)

    layer.register_forward_hook(add, with_kwargs=True)
    return a, b


def _out_of_inference_mode(policy: Any) -> None:
    """Each weight a policy loaded under torch.inference_mode, which no gradient can pass, as an ordinary one."""
    import torch

    made: dict = {}
    for root in modules_of(policy).values():
        for module in root.modules():
            for name, p in module._parameters.items():
                if p is not None and p.is_inference():
                    if id(p) not in made:
                        made[id(p)] = torch.nn.Parameter(p.clone(), requires_grad=p.requires_grad)
                    module._parameters[name] = made[id(p)]
            for name, b in module._buffers.items():
                if b is not None and b.is_inference():
                    module._buffers[name] = b.clone()


def begin(folder: str | os.PathLike, policy: Any, weights: Trained) -> None:
    """`weights` (trainable's, of `policy`) put where an earlier training left them (`folder`, save's), to be trained on
    from there. InvalidRequest where that one trained others, or began from other weights than the policy has."""
    said, was_left = about(folder), read(folder)
    if said.get("lora") != weights.lora or not set(weights) <= set(was_left) or _no_place(policy, was_left):
        raise InvalidRequest(f"{folder} trained other weights than this policy trains now: its @lora or its "
                             "model has changed. Leave it out to train from the policy's own weights")
    _over_these(said["over"], weights.over)
    put(policy, was_left)


def _no_place(policy: Any, held: Mapping) -> list:
    """The names of `held`, {name: tensor}, that `policy` has no weight of that shape, and no buffer, for."""
    ours, buffers = tensors_of(policy), buffers_of(policy)
    return [n for n, t in held.items() if (ours[n].shape != t.shape if n in ours else n not in buffers)]


def put(policy: Any, held: Mapping, as_it_was: bool = False) -> None:
    """Each of `held`, {name: tensor}, as the weight or the buffer `policy` has of that name: in the precision of what
    is there, or, `as_it_was`, a buffer in its own, for a run to go on by the same numbers."""
    import torch

    ours, buffers = tensors_of(policy), buffers_of(policy)
    with torch.inference_mode():                                # a weight loaded under it is written under it alone
        for name, value in held.items():
            module, key = buffers.get(name, (None, None))
            there = ours[name] if name in ours else module._buffers[key]
            if name in ours or there is not None and there.shape == value.shape \
                    and (there.dtype == value.dtype or not as_it_was):
                there.copy_(value)
                continue
            # one the policy makes as it runs: there is none yet, or one of another shape
            like = next(iter(ours.values())) if there is None else there
            as_there = not as_it_was and like.is_floating_point() == value.is_floating_point()
            with torch.inference_mode(False):
                module._buffers[key] = value.to(like.device, like.dtype if as_there else value.dtype, copy=True)


def takes_stats(policy: Any) -> bool:
    """Whether `policy` has a @seq.stats method."""
    return _marked(policy, "__seq_stats__") is not None


def hand_stats(policy: Any, stats: Mapping) -> bool:
    """`stats`, of the data a policy is trained on, handed to its @seq.stats method; False for a policy with none."""
    takes = _marked(policy, "__seq_stats__")
    if takes is not None:
        takes(stats)
    return takes is not None


def hand_robot_io(policy: Any, profile: Mapping) -> bool:
    """Hand a policy its recorded I/O once its base weights are loaded."""
    takes = getattr(policy, "use_robot_io", None)
    if not callable(takes):
        return False
    if not isinstance(profile, Mapping) or type(profile.get("version")) is not int or profile["version"] != 1:
        raise InvalidRequest("Its trained robot I/O contract has an unknown version.")
    fps = profile.get("fps")
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise InvalidRequest("Its trained robot I/O contract has no valid frame rate.")
    takes(copy.deepcopy(profile))
    return True


def _marked(policy: Any, mark: str) -> Any:
    """`policy`'s method that a decorator of seq/training.py marked `mark`, bound to it; None where it has none."""
    return next((getattr(policy, name) for klass in type(policy).__mro__ for name, method in vars(klass).items()
                 if hasattr(method, mark)), None)


def changed(policy: Any, weights: Trained) -> dict:
    """{name: tensor} of all that `policy`, once its `weights` (trainable's) are trained, answers by and its own do not
    give: these, the buffers of its state, and each weight that takes no gradient and moved with them."""
    ours, counts = tensors_of(policy), weights.counts
    rest = {n: t for n, t in ours.items() if n in weights.still}
    moved = {n: rest[n] for n, bits in _bits(rest).items() if bits != weights.still[n]
             or counts is not None and (rest[n].is_inference() or counts[n] != rest[n]._version)}
    # a step of the policy's own may have made a network anew, a target one, whose weights are not those of `weights`
    now = weights if counts is None else {n: ours.get(n, t) for n, t in weights.items()}
    buffers = {n: module._buffers[key] for n, (module, key) in buffers_of(policy).items()}
    return {**now, **moved, **{n: b for n, b in buffers.items() if b is not None}}


def save(policy: Any, weights: Trained, folder: str | os.PathLike, about: Optional[Mapping] = None,
         stats: Optional[Mapping] = None) -> Path:
    """What training its `weights` (trainable's) changed of `policy` in `folder`, each in the dtype the policy had it
    in, `about` beside them, and the `stats` the policy was handed: the file's path, there whole or not at all."""
    import torch
    from safetensors.torch import save_file

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    held = {name: t.detach().to("cpu", weights.dtypes.get(name, t.dtype))
            for name, t in changed(policy, weights).items()}
    paired = [name for name, t in held.items() if t.is_complex()]         # not every safetensors has a complex dtype
    held = {name: (torch.view_as_real(t.resolve_conj()) if name in paired else t).contiguous().clone()
            for name, t in held.items()}
    said = {"format": 1, "lora": weights.lora, "began": weights.began, "over": weights.over, "complex": paired,
            "stats": _listed(stats), **(about or {})}
    path, new = folder / FILE, folder / f".{FILE}"
    new.touch()
    ordinary = new.stat().st_mode                          # save_file's own file is its owner's alone to read
    save_file(held, new, metadata={"sequence_ai": json.dumps(said)})
    new.chmod(ordinary)
    with open(new, "rb+") as f:
        os.fsync(f.fileno())                               # on the disk: a run that ends removes its checkpoint next
    os.replace(new, path)
    return path


def holds(folder: Any) -> bool:
    """Whether `folder` holds what training changed (save), and not a policy's own checkpoint, whatever its files are
    called."""
    try:
        return "sequence_ai" in _head(folder)[0]
    except (OSError, ValueError):
        return False


def apart(weights: Any, spec: Any = None) -> tuple[Any, Any]:
    """
    (the folder training wrote, the policy's own weights) of all the weights a policy is given: one folder, or
    {name: folder}. What training wrote is told by what is in the folder, whatever it is called; where none is, None and
    the weights as they were given.

    With `spec`, a PolicySpec, its own beside one that training wrote are as its class declares them, which its
    constructor is handed: {name: folder}, one folder where they have no names, or None. InvalidRequest for one that is
    neither declared nor training's.
    """
    folders = dict(weights) if isinstance(weights, Mapping) else {} if weights is None else {None: weights}
    wrote = [name for name, folder in folders.items() if holds(folder)]
    if len(wrote) > 1:
        raise InvalidRequest(f"{' and '.join(map(str, wrote))} each hold what sequence train wrote, which goes over "
                             "the policy's own weights: name one")
    if not wrote:
        return None, weights
    changed = folders.pop(wrote[0])
    if spec is None:
        return changed, folders
    # a policy whose weights have no names is given them first, under a name that is not its own
    first = list(folders)[:1] if spec.weights and not spec.weights_name else []
    other = [name for name in folders if name not in (spec.weights_name, *(spec.extra_weights or {}), *first)]
    if other:
        raise InvalidRequest(f"the policy is given weights {other[0]!r}, which its class does not declare and sequence "
                             f"train did not write: there is no {FILE} in them")
    return changed, folders if spec.weights_name else next(iter(folders.values()), None)


def about(folder: str | os.PathLike) -> dict:
    """What save() wrote beside the weights in `folder`: its `lora` and what else it was told. InvalidRequest where a
    newer version wrote it, or it says what no version writes."""
    said, path = json.loads(_head(folder)[0].get("sequence_ai", "{}")), Path(folder) / FILE
    if said.get("format", 1) != 1:
        raise InvalidRequest(f"{path} was written by a newer sequence-ai than this one: pip install -U sequence-ai")
    rank = (said.get("lora") or {"rank": 1}).get("rank")
    if type(rank) is not int or rank < 1:
        raise InvalidRequest(f"this file of trained weights is damaged: its LoRA is of rank {rank} ({path})")
    return said


def read(folder: str | os.PathLike) -> dict:
    """{name: tensor} of the file save() wrote in `folder`, each read from the disk as it is used."""
    import torch

    (_, held, start), paired, path = _head(folder), about(folder).get("complex") or (), Path(folder) / FILE
    data = np.memmap(path, np.uint8, "c")
    if len(data) < start + max((t["data_offsets"][1] for t in held.values()), default=0):
        raise InvalidRequest(f"{path} is cut short: copy it again from where it was trained")
    tensors = {name: torch.from_numpy(data[start + t["data_offsets"][0]: start + t["data_offsets"][1]])
               .view(getattr(torch, _DTYPES[t["dtype"]])).reshape(t["shape"]) for name, t in held.items()}
    # a complex number is copied out: torch reads one from a multiple of 16 bytes, where a file has it at one of 8
    return {name: torch.view_as_complex(t.clone()) if name in paired else t for name, t in tensors.items()}


def _head(folder: str | os.PathLike) -> tuple[dict, dict, int]:
    """(its metadata, {name: its "dtype", "shape" and "data_offsets"}, where those count from) of the file in `folder`,
    which is read here and not by safetensors: a machine that only serves the policy may not have it installed."""
    path = Path(folder) / FILE
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        held = json.loads(f.read(size)) if size < os.fstat(f.fileno()).st_size else None
    if not isinstance(held, dict):
        raise ValueError(f"{path} is no safetensors file")
    return held.pop("__metadata__", None) or {}, held, 8 + size


def stats_of(folder: str | os.PathLike) -> Optional[dict]:
    """The statistics the policy trained into `folder` was handed; None for a policy that takes none."""
    said = about(folder).get("stats")
    return None if said is None else _arrays(said)


def _listed(stats: Optional[Mapping], at: tuple = ()) -> Optional[list]:
    """`stats` as JSON has them, [[the keys that lead to it, {"mean": [...], ...}], ...]: a key may be a number, the
    place of an arm in a list of them, and JSON has none but text."""
    if stats is None:
        return None
    if at and not any(isinstance(v, Mapping) for v in stats.values()):
        return [[list(at), {k: v.tolist() for k, v in stats.items()}]]
    return [one for key, inside in stats.items() for one in _listed(inside, (*at, key))]


def _arrays(listed: list) -> dict:
    out: dict = {}
    for (*above, key), numbers in listed:
        inside = out
        for k in above:
            inside = inside.setdefault(k, {})
        inside[key] = {k: np.asarray(v, np.float32) for k, v in numbers.items()}
    return out


def lay(folder: str | os.PathLike, policy: Any, *, on_robot_io: Callable[[Mapping], None] | None = None) -> int:
    """What training changed (`folder`, save's) laid over `policy`, built from the weights it was trained from, once the
    statistics of what it was trained on are handed to its @seq.stats method: how many weights changed. One that holds
    none of the module that was trained is handed them by its @seq.trained method (_handed). InvalidRequest, and none
    changed, where it holds one the policy has no place for, or the policy was built from other weights: but for those
    of a module that the training alone had, and did not change, a teacher. None for a policy whose own weights have
    them already (engine.merged), which is handed all but the weights."""
    said = about(folder)
    held = {} if said.get("merged") else read(folder)
    if "robot_io" in said:
        # what a checkpoint of LeRobot's says of its network (lerobot_checkpoint) is its class's to read, no robot's
        own = {"lerobot": said["lerobot"]} if "lerobot" in said else {}
        if hand_robot_io(policy, {**said["robot_io"], **own}) and on_robot_io is not None:
            on_robot_io(said["robot_io"])
    if said.get("stats") is not None:
        hand_stats(policy, stats_of(folder))                    # first: a policy may make a module of them
    if said.get("merged"):
        return 0
    import torch

    ours, lora, over = tensors_of(policy), said.get("lora"), said.get("over") or {}
    began = said.get("began") or {}
    # {a layer's weight: the LoRA to add to it}; a policy with a weight of such a name of its own has it as any other
    pairs = {f"{n[: -len(_A)]}.weight": (held[n], held.get(n[: -len(_A)] + _B)) for n in held
             if n.endswith(_A) and n not in ours and n not in began}
    rest = {n: t for n, t in held.items() if n in ours or n in began or not n.endswith((_A, _B))}
    if not any(n in ours for n in (*pairs, *rest)):
        takes = _marked(policy, "__seq_trained__")
        if takes is not None:
            return _handed(takes, pairs, rest, began or over, bool(began), lora)
        if not ours:
            raise InvalidRequest(f"{type(policy).__name__} holds no torch module for the trained weights to go over: "
                                 "write how it takes them,\n"
                                 "    @sequence_ai.trained\n"
                                 "    def trained(self, changed):\n"
                                 "        for name, change in changed.items():\n"
                                 "            self.params[name] = change(self.params[name])")
    lost = [*(n for n, (_, b) in pairs.items() if n not in ours or b is None), *_no_place(policy, rest)]
    alone = _training_alone(policy, {*lost, *over}, began)
    if lost:
        part = next((alone[n] for n in lost if n in alone), None)
        raise InvalidRequest(f"the trained weights are of another version of this policy: {len(lost)} of its "
                             f"{len(pairs) + len(rest)} weights have no place in it, {lost[0]} among them" + (
                                 f". Training changed {part}, which this policy has none of: make it in the "
                                 "constructor whether or not that is handed `training`" if part else ""))
    _over_these({n: was for n, was in over.items() if n not in alone}, prints({n: ours[n] for n in over if n in ours}))
    put(policy, rest)
    with torch.inference_mode():
        for name, (a, b) in pairs.items():
            weight = ours[name]
            weight.copy_(_with(weight, a, b, lora))
    return len(pairs) + len(rest)


def _training_alone(policy: Any, names: set, began: Mapping) -> dict:
    """{name: its part of the policy} of those of `names` that are of a module only the training had, a teacher or a
    critic, which `policy` makes where its constructor is handed `training`: none of its modules is where theirs was.
    None of them where its constructor takes no `training`, or where it has a weight that is not one of those the
    training `began` with, a module by another name: it is another version."""
    from sequence_ai.base.construct import taken

    if not taken(type(policy), {"training": True}) or not set(tensors_of(policy)) <= set(began):
        return {}
    has = [path for root, module in modules_of(policy).items()
           for path in ([_name(root)] if root else [name for name, _ in module.named_children()])]
    alone = [n for n in (*began, *names) if n in names and "." in n and not any(n.startswith(f"{p}.") for p in has)]

    def part(name: str) -> str:
        """The first of the modules it is in that none of the policy's are in too: nets.critic beside nets.actor."""
        words = name.split(".")
        return next(at for at in (".".join(words[:i + 1]) for i in range(len(words)))
                    if not any(p == at or p.startswith(f"{at}.") for p in has))

    return {name: part(name) for name in alone}


def _with(weight: Any, a: Any, b: Any, lora: Mapping) -> Any:
    """A layer's `weight` with the LoRA trained on it, in float32."""
    a, b = a.to(weight.device), b.to(weight.device)
    # the LoRA is laid in memory as the weight is, columns or rows first: across, the sum takes ten times as long
    added = (a.T @ b.T).T if weight.stride(0) < weight.stride(1) else b @ a
    return weight.float() + added * (lora["alpha"] / lora["rank"])


def _handed(takes: Any, pairs: Mapping, rest: Mapping, were: Mapping, axes: bool, lora: Optional[Mapping]) -> int:
    """
    What training changed handed to `takes`, the policy's method for it, as {name: change}: how many. `change(was)` is
    given the weight of that name as the policy has it, an array with its axes in the order the module that was trained
    has them, and gives back what it is now, in its precision and its kind.

    InvalidRequest where `was` is of another shape, or is not what the training began from, as `were` tells it
    (prints, with its `axes` or without): the policy was built from another checkpoint, or its axes are in another
    order. And where a weight was never asked for: a policy that answers with a part of what it learned answers as
    nobody trained it to.
    """
    left, method = dict.fromkeys((*pairs, *rest)), takes.__qualname__.rpartition("<locals>.")[2]

    def change_of(name: str) -> Any:
        a, b = pairs.get(name) or (None, None)
        shape = tuple(rest[name].shape) if a is None else (len(b), a.shape[1])

        def change(was: Any) -> Any:
            if tuple(was.shape) != shape:
                raise InvalidRequest(f"{name} is {shape} in the module that was trained, and {method}() hands it as "
                                     f"{tuple(was.shape)}: turn its axes the way that module has them")
            weight, back = _tensor_of(was)
            if name in were and not _alike(were[name], prints({name: weight}, axes)[name]):
                raise InvalidRequest(f"{name}, as {method}() hands it, is not what it was before the training: build "
                                     "the policy from the weights it was trained from, and hand each with its axes in "
                                     "the order the module that was trained has them")
            now = rest[name].to(weight.device) if a is None else _with(weight, a, b, lora)
            left.pop(name, None)
            return back(now.to(weight.dtype, copy=now is rest.get(name)))

        return change

    takes({name: change_of(name) for name in left})
    weights = [n for n in left if n in were or n in pairs or not were]
    if weights:
        raise InvalidRequest(f"{method}() left {len(weights)} of the {len(pairs) + len(rest)} weights that were "
                             f"trained as they were, {weights[0]} among them: ask each change for its weight")
    if left:
        from .adapter import _say

        _say(f"trained: {method}() did not take {len(left)} of the buffers of the module that was trained: "
             + ", ".join(list(left)[:3]) + (", ..." if len(left) > 3 else ""))
    return len(pairs) + len(rest)


def _tensor_of(array: Any) -> tuple:
    """(`array` as a tensor, how to give one back as it came): a torch tensor, or what numpy makes an array of, a JAX
    array say. bfloat16, which numpy has from ml_dtypes and torch takes from no array, by its bits."""
    import torch

    if isinstance(array, torch.Tensor):
        return array.detach(), lambda tensor: tensor
    held = np.asarray(array)
    dtype = held.dtype
    held = held if held.flags.writeable else held.copy(order="K")       # torch warns of one it could not write
    if dtype.name != "bfloat16":
        return torch.from_numpy(held), lambda tensor: tensor.numpy()
    return (torch.from_numpy(held.view(np.int16)).view(torch.bfloat16),
            lambda tensor: tensor.view(torch.int16).numpy().view(dtype))


def _over_these(were: Mapping, these: Mapping) -> None:
    """InvalidRequest where the weights a policy was trained over (prints: `were`) are not the ones it has (`these`)."""
    differ = others(were, these)
    if differ:
        raise InvalidRequest(f"the trained weights were trained from other weights than these ({differ}): build the "
                             "policy from the ones they were trained from")
