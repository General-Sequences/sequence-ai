# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
One of the three processes tests/engine/test_pipeline_parallel.py starts, as torchrun starts each (RANK, WORLD_SIZE 3,
MASTER_ADDR, MASTER_PORT): what each process tells the others through pipeline_parallel - a value of each kind, of a
length that grows with its rank, given back to each as the list of every process's in rank order, kept as Python
writes it beside what JSON gives back of that list; a toy model's blocks split in three, timed at its first call - the
shares, and its output beside the whole model's; the same blocks where timing them raises on ranks 1 and 2; and last a
value that is no JSON from rank 1 - written to <out>/<rank>.json.

    RANK=0 WORLD_SIZE=3 MASTER_ADDR=127.0.0.1 MASTER_PORT=29511 python tests/engine/_pipeline_parallel_three.py <out>
"""
from __future__ import annotations

import datetime
import json
import os
import pathlib
import sys

import numpy as np
import torch
import torch.distributed as dist

from sequence_ai.engine import pipeline_parallel

SIZE, WIDTH, BLOCKS = 3, 16, 6
KINDS = ("none", "text", "numbers", "long", "some", "tuple")


def value(kind: str, rank: int):
    """Process `rank`'s value of one kind, longer for each rank."""
    return {"none": None,
            "text": f"rank {rank}: ValueError: ✓ \"quoted\"\n" * (rank + 1),
            "numbers": [float("inf"), -0.0, 0.1 + 0.2, 1e-300, rank * 1.5],
            "long": [rank * 1.0] * (100 * rank + 1),
            "some": None if rank % 2 == 0 else f"error of rank {rank}",
            "tuple": (rank, "a tuple")}[kind]


class Chain(torch.nn.Module):
    """Blocks its forward calls one after another, each on the one before's output."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(WIDTH, WIDTH) for _ in range(BLOCKS)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def main(out: pathlib.Path) -> None:
    rank = int(os.environ["RANK"])
    # a short timeout: a process left waiting for another fails the test in seconds, not in half an hour
    dist.init_process_group("gloo", init_method="env://", timeout=datetime.timedelta(seconds=20))
    grp = dist.group.WORLD
    found: dict = {"said": {}}
    for kind in KINDS:
        got = pipeline_parallel._everyones(value(kind, rank), grp, rank, SIZE)
        want = json.loads(json.dumps([value(kind, r) for r in range(SIZE)]))
        found["said"][kind] = [repr(got), repr(want)]

    torch.manual_seed(0)
    model, x = Chain().eval(), torch.randn(3, 4, WIDTH)
    with torch.inference_mode():
        whole = model(x)
        timed = pipeline_parallel.install({"model": model}, "model.blocks", form="layers", parts=3)
        split = model(x)                           # the first call: every block timed, then the pass in three parts
        found["stages"] = timed.stages
        if rank == 0:
            found["max_abs"] = float((split - whole).abs().max())
        pipeline_parallel.uninstall(timed)

        failing = pipeline_parallel.install({"model": model}, "model.blocks", form="layers", parts=3)
        if rank > 0:
            def boom(*args, **kwargs):
                raise ValueError(f"timing fails on rank {rank}")

            failing._own[0] = boom                 # its timing raises on ranks 1 and 2: rank 0's times beside Nones
        try:
            model(x)
            found["timed"] = None
        except RuntimeError as e:
            found["timed"] = str(e)
        pipeline_parallel.uninstall(failing)

    try:                                           # last: a numpy number, which JSON cannot write, from rank 1 alone
        pipeline_parallel._everyones(np.float32(1.5) if rank == 1 else float(rank), grp, rank, SIZE)
        found["no_json"] = None
    except Exception as e:  # noqa: BLE001 - what each process raised, for the test to read
        found["no_json"] = f"{type(e).__name__}: {e}"
    (out / f"{rank}.json").write_text(json.dumps(found))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
