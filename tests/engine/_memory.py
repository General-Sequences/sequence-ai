# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""How much memory torch takes for a piece of code, counted on the CPU: there it makes the copies it makes on a GPU."""


def most_beside(run) -> int:
    """The most bytes torch held at once while `run()` ran, beside what it held before."""
    import torch

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as seen:
        run()
    taken = sorted((e for e in seen.profiler.kineto_results.events() if e.name() == "[memory]"),
                   key=lambda e: e.start_ns())
    assert taken, "torch told of no memory it took"
    held = most = 0
    for one in taken:                                       # less than none, where it is given back
        held += one.nbytes()
        most = max(most, held)
    return most
