"""
What a policy that keeps its episodes' state on the platform is handed (PolicySpec.episodes "shared"): its infer
declares `episode` and gets that episode's Episode - its id, how many of its acts were answered, and `state`, a dict of
the policy's own.

In one sentence: an episode's first act → the copy it is placed on makes its Episode (its id, steps 0, state and local
empty) and runs @seq.on_episode with its phase "start" → every act of it hands infer that same object, one more step
after each answer → at the episode's end @seq.on_episode runs with its phase "end", and the copy drops it.

WHY a class of the platform's rather than a dict: the id and the step count come with it, and what the policy keeps has
a place of its own - `state` - that no field the platform adds later can collide with.

WHY nothing in it is serialized: it lives in the process of the copy serving its episode and is handed by reference,
so anything goes in `state` - tensors, a model's cache - and an act costs no more for it.
WHY `state` and `local`, two dicts of the episode's own: what is in `state` is saved off any act's path - for the
standby a robot switches to (every 2 s), and with capture - so it should be small, and an episode's is kept to
constants.serving.MAX_EPISODE_STATE_BYTES; what is in `local` is never saved nor sent anywhere - a frame history, a
GPU cache, what only this copy can use - so a standby that takes the episode on starts it empty. Each episode its
own: a copy that batches several episodes hands each its own two, and saves and reads back each by its id alone.


WHY `phase`: one @seq.on_episode runs as an episode begins ("start") and as it ends ("end"), which @seq.reset
did before it went - the hook reads which it is from its episode.

"""
from __future__ import annotations

from typing import Any, Literal, get_args

__all__ = ["STOPPED", "Episode", "Stopped", "answered", "at"]






Stopped = Literal["done", "spend", "turns", "time", "away", "failed", "refused", "unknown_task", "observation"]
STOPPED: tuple = get_args(Stopped)


class Episode:
    """One episode, as its policy's functions see it: `id` - the episode's id; `steps` - how many acts of it were
    answered before this one (0 on its first; an act, however many control steps its answer is played as); `phase` -
    "start" while @seq.on_episode runs as it begins, "end" while it runs as it ends, None in an act; `state` - a dict
    for the policy's own that is saved (for a standby, and with capture), empty on the first act and the same object
    on every act after; `local` - a dict for the policy's own that is never saved or sent; `stopped` - why it stopped,
    as the policy says it (one of STOPPED), None until it says. `id`, `steps` and `phase` are the platform's: they are
    read, never set."""

    __slots__ = ("_id", "_steps", "_phase", "_stopped", "state", "local")

    def __init__(self, id: str) -> None:
        object.__setattr__(self, "_id", id)
        object.__setattr__(self, "_steps", 0)
        object.__setattr__(self, "_phase", None)
        object.__setattr__(self, "_stopped", None)
        object.__setattr__(self, "state", {})
        object.__setattr__(self, "local", {})

    @property
    def id(self) -> str:
        return self._id

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def phase(self) -> str | None:
        return self._phase

    @property
    def stopped(self) -> str | None:
        return self._stopped

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("state", "local"):
            object.__setattr__(self, name, value)
        elif name == "stopped":
            if value is not None and value not in STOPPED:
                raise ValueError(f"why an episode stopped is one of {', '.join(STOPPED)}, or None: not {value!r}")
            object.__setattr__(self, "_stopped", value)
        elif name in ("id", "steps", "phase"):
            raise AttributeError(f"Episode.{name} is the platform's: read it, never set it")
        else:
            raise AttributeError(f"an Episode keeps what a policy puts in it in its state, a dict: "
                                 f"episode.state[{name!r}] = ... (or episode.local, never saved)")

    def __repr__(self) -> str:
        return f"Episode(id={self._id!r}, steps={self._steps})"


def at(episode: Episode, phase: str | None) -> None:
    """The episode's phase as its @seq.on_episode runs - "start" as it begins, "end" as it ends - None in its acts:
    the platform's."""
    if phase not in (None, "start", "end"):
        raise ValueError(f"an episode's phase is 'start', 'end' or None, never {phase!r}")
    object.__setattr__(episode, "_phase", phase)


def answered(episode: Episode) -> None:
    """One more act of the episode answered - the platform's, once its infer returned."""
    object.__setattr__(episode, "_steps", episode._steps + 1)
