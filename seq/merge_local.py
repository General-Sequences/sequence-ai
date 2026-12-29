

"""
What a training changed merged into its policy's own weights, on this machine (engine.merged): what follows a training
on the platform once what it learned is kept, so that the policy's workers read one set of files at their start.

In one sentence: the folder's class found, and built to serve with what the training changed laid over its weights, as
`sequence serve --weights` does it -> each of its weights is told by its sha256, and its @seq.merged method writes them
whole -> it is let go of, and the policy built again from what was written, as a worker will -> where one weight is
another, what was written goes (merge).

WHY one after the other, and both in this process: a GPU that a model was trained on has room for one of them.
WHY told before they are written: a method that changes what the policy answers by, as it writes it, would be held to
itself.
"""
from __future__ import annotations

import gc
import os
import shutil
import sys
from collections.abc import Callable, Sequence
from typing import Any

__all__ = ["merge"]


def merge(folder: str | os.PathLike, name: str | None = None, *, weights: Sequence[str] = (),
          trained: str | os.PathLike, out: str | os.PathLike, say: Callable[[str], Any] = print) -> bool:
    """The policy of `folder` with what the training in the folder `trained` changed, its weights written whole in
    `out` (engine.merged.write). `weights`: its own, as `sequence serve --weights` names them. False, nothing left in
    `out` and `say` told why, for a policy that cannot be merged, or that what it wrote does not build again."""
    from types import SimpleNamespace

    from seq.loading import load_folder
    from seq.registry import registration
    from seq.serve_local import weights_dirs, weights_given
    from seq.training import merges
    from sequence_ai.engine import merged
    from sequence_ai.engine.adapter import RegisteredAdapter
    from sequence_ai.engine.kept import compiled_apart

    _, cls = load_folder(folder, name, verb="train")
    reg = registration(cls)
    spec = reg.spec
    as_before = "it starts from {} and what training changed"
    if not merges(cls):
        say(f"{spec.name} has no @sequence_ai.merged method: {as_before.format('its weights')}")
        return False
    dirs = weights_dirs(spec, weights_given(spec, weights)[0], api_key=None, base_url=None, say=say)
    if isinstance(dirs, dict) and len(dirs) > 1:
        say(f"{spec.name} has {len(dirs)} folders of weights, and its merged method writes one: "
            f"{as_before.format('them')}")
        return False

    def told(own: Any, over: Any, *, writes: bool) -> dict:
        """The weights of the policy built of `own` and `over`; `writes`: written then in `out`."""
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        serves = RegisteredAdapter(cls, SimpleNamespace(registration=reg, cls=cls))
        with compiled_apart():
            serves.load(own, trained=over)
            try:
                held = merged.weights(serves.built, trained)
                if writes:
                    merged.write(serves.built, trained, out, draws=serves.draws)
                return held
            finally:
                serves.shutdown()

    there = False
    try:
        was = told(dirs, trained, writes=True)
        whole = os.path.join(out, merged.WEIGHTS)
        now = told({part: whole for part in dirs} if isinstance(dirs, dict) else whole,
                   os.path.join(out, merged.TRAINED), writes=False)
        every = {**was, **now}
        other = [n for n in every if was.get(n) != now.get(n)]
        if other:
            say(f"what {spec.name}'s merged method wrote builds another policy: {len(other)} of its {len(every)} "
                f"weights {'is' if len(other) == 1 else 'are'} not the same, {other[0]}")
        there = not other
        return there
    finally:
        if not there:
            shutil.rmtree(out, ignore_errors=True)
