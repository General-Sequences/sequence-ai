# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
A trained policy's weights in one set of files: those its constructor reads, with all that training changed in them.

    from sequence_ai.engine import merged

    merged.write(policy, "towels-trained", "towels-merged")     # policy: built to serve, towels-trained laid over it
    again.load({"weights": "towels-merged/weights", "trained": "towels-merged/trained"})
    merged.weights(again.built, "towels-trained") == merged.weights(policy, "towels-trained")       # the same policy

In one sentence: the policy's @seq.merged method writes every file its constructor reads in <out>/weights -> beside
them, in <out>/trained, goes the file that training wrote with no weight in it: the statistics the policy is handed,
and the word that its weights are merged -> what builds a policy from its weights and a training's file builds it from
these, and lays nothing (trained.lay) -> which is held to the policy they were written from, weight by weight (weights).

WHY two folders of the kinds there were, and no third kind: a worker of an earlier release builds the policy from them
too.
WHY every weight is compared, and not those alone that training changed: a constructor may change what it reads, and do
it once more as it reads that again.
WHY the file says whether the constructor draws of torch's random numbers: what it makes of them and holds beside its
weights is compared with nothing, and has to be drawn as it was; and importing torch for one that draws none takes a JAX
policy seconds, at every start.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from sequence_ai.errors import InvalidRequest

from . import trained

__all__ = ["TRAINED", "WEIGHTS", "weights", "write"]

WEIGHTS, TRAINED = "weights", "trained"


def write(policy: Any, folder: str | os.PathLike, out: str | os.PathLike, *, draws: bool = True) -> bool:
    """`policy`'s weights as they are, what the training in `folder` changed laid over them, written in `out` as a
    policy's own weights and a training's file. `draws`: whether its constructor drew of torch's random numbers
    (RegisteredAdapter.draws). False, and nothing written, for one with no @seq.merged method."""
    from safetensors.torch import save_file

    method = trained._marked(policy, "__seq_merged__")
    if method is None:
        return False
    whole, beside = Path(out) / WEIGHTS, Path(out) / TRAINED
    whole.mkdir(parents=True)
    method(str(whole))
    if not any(path.is_file() for path in whole.rglob("*")):
        raise InvalidRequest(f"{_named(method)}() wrote no file in the folder it was handed: write there every file "
                             "the policy's constructor reads")
    beside.mkdir()
    said = {**trained.about(folder), "began": {}, "over": {}, "complex": [], "merged": True, "draws": draws}
    save_file({}, beside / trained.FILE, metadata={"sequence_ai": json.dumps(said)})
    return True


def weights(policy: Any, folder: str | os.PathLike) -> dict:
    """{name: sha256} of every weight `policy` has of the module that was trained into `folder`, and of the buffers of
    its state: those of its own torch modules, or, for a policy that answers with none, what its @seq.trained method
    hands for each name, and is handed back as it was."""
    names = trained.about(folder).get("began") or {}
    ours, takes = trained.tensors_of(policy), trained._marked(policy, "__seq_trained__")
    if takes is None or any(name in ours for name in names):
        held = {name: module._buffers[key] for name, (module, key) in trained.buffers_of(policy).items()}
        return {name: _sha256(tensor) for name, tensor in {**ours, **held}.items() if tensor is not None}
    told: dict = {}

    def read(name: str) -> Any:
        def change(was: Any) -> Any:
            told[name] = _sha256(trained._tensor_of(was)[0])
            return was

        return change

    takes({name: read(name) for name in names})
    left = [name for name in names if name not in told]
    if left or not names:
        raise InvalidRequest(f"{_named(takes)}() hands {len(told)} of the {len(names)} weights of the module that was "
                             f"trained, {left[0] if left else 'none'} is not among them: what the policy answers with "
                             "cannot be held to what was trained")
    return told


def _named(method: Any) -> str:
    return method.__qualname__.rpartition("<locals>.")[2]


def _sha256(tensor: Any) -> str:
    """Of its numbers in their order, its shape and its precision."""
    import torch

    held = tensor.detach().to("cpu").contiguous()
    digest = hashlib.sha256(f"{held.dtype} {tuple(held.shape)} ".encode())
    digest.update(held.reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()
