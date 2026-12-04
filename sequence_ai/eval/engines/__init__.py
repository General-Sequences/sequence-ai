# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The engines an eval runs its tasks on: the interface each one is written against (Engine, EnvDescriptor, StepResult,
check_specs and as_benchmark, in base) and the engines, one a module - libero, LIBERO on MuJoCo. Importing this
package imports no simulator: an engine imports its own when it opens a task.
"""
import importlib

from sequence_ai.eval.engines.base import Engine, EnvDescriptor, StepResult, as_benchmark, check_specs

__all__ = ["ENGINES", "Engine", "EnvDescriptor", "StepResult", "as_benchmark", "check_specs", "engine_for"]

# The catalog's sources an open engine runs (sequence_ai.eval.tasks), each its engine as "module:Class", imported only
# when an eval runs one of its tasks.
ENGINES = {source: "sequence_ai.eval.engines.libero:LiberoEngine"
           for source in ("libero-spatial", "libero-object", "libero-goal", "libero-long")}


def engine_for(source: str, listed: bool = True) -> type:
    """The engine class that runs `source`'s tasks; KeyError, naming the sources an open engine runs, for one whose
    engine is not open - GS's platform runs it, or, for a source not `listed` (Task.listed), it is not ready to run
    yet, there either."""
    try:
        where = ENGINES[source]
    except KeyError:
        opened = ", ".join(sorted(ENGINES))
        if not listed:
            # kept out of the lists while it cannot run: not on GS's platform yet either, so not said to run there
            raise KeyError(f"{source} is not ready to run yet, on GS's platform or here: the open engines run "
                           f"{opened}") from None
        raise KeyError(f"{source}'s tasks run on GS's platform alone, where its engine is: the open engines run "
                       f"{opened}") from None
    module, _, name = where.partition(":")
    return getattr(importlib.import_module(module), name)
