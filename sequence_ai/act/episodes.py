"""
A Policy's episodes: the one a call goes under, the names its robot gives them and the ids they are opened under, and
end_episode(). A mixin `Policy` inherits (sequence_ai/act/policy.py).
"""
from __future__ import annotations

import secrets
import string
import threading
import time
import uuid
from typing import Any

from .._core import direct_episode as _direct_episode
from .._core import told_to_stop as _stop
from ..errors import InvalidRequest



_OWN, _OWN_LEN = string.ascii_lowercase + string.digits, 12
_NAME_MOST = 256 - 1 - _OWN_LEN

_NAMES_KEPT = 256


_ACT_ENDS_S = 0.5


def _id_for(name: Any) -> str:
    """The id of an episode opened under `name`, the robot's own: the name, "-" and random characters of its own.
    InvalidRequest for a name no worker would take with them - never cut, which could make two names one.
    WHY its own each time it is opened: a server keeps an episode by its id, each observation by its number, and one
    whose number it has is one sent again. Under the name alone, a program started again - one that ended without
    close(), or was killed - would have its observations from 0 taken for the last program's, and its acts answered from
    the last one of those until its numbers pass them; a second robot of that name would act on the first one's; all
    200."""
    if not isinstance(name, str) or not 1 <= len(name) <= _NAME_MOST:
        raise InvalidRequest(f"episode_id is a name of 1 to {_NAME_MOST} characters, not "
                             + (f"one of {len(name)}" if isinstance(name, str) else f"{name!r:.80}"))
    return f"{name}-{''.join(secrets.choice(_OWN) for _ in range(_OWN_LEN))}"


class _Episodes:
    """A Policy's episodes, for `Policy` (the module's docstring)."""

    def _catches_up(self, yes: bool) -> None:
        """connect(catch_up=), told to the connection (_core/direct_episode._skip_waited)."""
        self._t.catches_up = yes

    def _episode_for(self, episode_id: str | None, *, acts: bool = False) -> str:
        """The id of the episode a call goes under: the one open under the name `episode_id`, or whose id that is -
        opened now under the name where none is (_id_for), and this handle's current episode from now on - else the
        current one, opened now by the first observe() or act() after none was, or after end_episode(): so its
        observations reach the policy's observe method, in order, before the act that follows them, with no episode
        named. `acts`: the call is an act, told to stats() (act/cost.py) under the lock, so none is told once its episode
        ended."""
        if getattr(getattr(self, "_chain_local", None), "reading", False):
            return episode_id
        recording = getattr(self, "_recording", None)
        with self._episode_lock:
            if recording is not None:
                recording.acting()
            if episode_id is not None:
                opened = self._open_as(episode_id)
                if opened is None:
                    opened = _id_for(episode_id)
                    self._named[episode_id], self._names[opened] = opened, episode_id
                self._episode = opened
            elif self._episode is None:
                opened = self._episode = uuid.uuid4().hex
                self._named[opened] = self._names[opened] = opened
            if acts:
                self._cost.acts(self._episode)
            return self._episode

    def _open_as(self, episode_id: Any) -> str | None:
        """Under _episode_lock: the id of the open episode the robot calls `episode_id`, or whose id that is - what
        label() returns and on_stale says, of one it did not name."""
        if not isinstance(episode_id, str):
            return None
        if episode_id in self._named:
            return self._named[episode_id]
        return episode_id if self._named.get(self._names.get(episode_id, "")) == episode_id else None

    def _id_of(self, episode_id: str) -> str:
        """The id of the episode the robot calls `episode_id`: the open one, else the last it called so, of those still
        known (_NAMES_KEPT) - else `episode_id` itself, an id."""
        with self._episode_lock:
            return (self._open_as(episode_id)
                    or next((i for i, name in reversed(self._names.items()) if name == episode_id), episode_id))

    def _name_of(self, episode: str | None) -> str | None:
        """What the robot calls the episode of id `episode`: the name it gave it, else the id."""
        with self._episode_lock:
            return self._names.get(episode, episode) if episode is not None else None

    @_stop.ours
    def end_episode(self, episode_id: str | None = None, *, success: bool | None = None) -> str | None:
        """End an episode on its worker now - this handle's current one (the one its observe() and act() calls go under
        when they name none, or the last they named), unless `episode_id` names another; the next call opens a new one -
        so a policy that keeps an episode's state frees it at once (its end runs) and its copy is free for the robot's
        next episode. close() ends the one left open.
        With another thread in an act() of it: one not sent yet never is, and raises Unavailable (details.reason
        "episode_ended"), so a loop that asks again on one goes on with the next episode; one its worker has is answered
        all the same, and waited for here, a few seconds at most. That thread is out of act() as this returns, so the
        next episode may begin on this one.
        Where the robot's network is out it returns in a few seconds all the same, that act perhaps waiting still: its
        worker is told once the network is back, before the next episode begins there.
        Returns the id it ended - its name first, where the robot gave it one; after a reset (its copy stopped, the
        robot moved) the new one it went on under - which its policy's episode.id begins with; None when none was open.
        With connect(record=), the steps moved since its first act() or observe(), or since the first a person drove,
        are an episode of the recording, labelled by `success`: whether the robot did what it was asked to, or None for
        no label. Without record=, it does nothing.
        Never raises.

            for episode in episodes:
                for obs in episode.observations():
                    policy.observe(obs)
                    if time_to_act():
                        robot.play(policy.act())
                policy.end_episode()

        WHY: a loop of act() calls has no other way to end its episode, and a policy of one copy would hold it until the
        worker's idle time runs out: the next episode's first act would wait for it."""
        until = time.monotonic() + _direct_episode._EPISODE_END_S
        recording = getattr(self, "_recording", None)
        with self._episode_lock:
            episode = ((self._open_as(episode_id) or episode_id) if episode_id
                       else self._episode or getattr(self._t, "open_episode", None))

            getattr(self, "_raw", {}).pop(episode, None)
            getattr(self, "_handed_at", {}).pop(episode, None)

            current = episode_id is None or self._episode in (None, episode)

            another = not current and (episode in self._names or episode in self._names.values())
            if current:

                self._episode = None
            if episode:
                self._ended_on = threading.get_ident()

            name = self._names.get(episode) if episode else None
            if name is not None and self._named.get(name) == episode:
                del self._named[name]
            while len(self._names) > _NAMES_KEPT + len(self._named):
                self._names.pop(next(i for i, n in self._names.items() if self._named.get(n) != i))
            if recording is not None:
                recording.end(success, episode_id, another)

        late = getattr(self, "_late", None)
        if late is not None:
            late.end_run("episode_end")
        stale = getattr(self, "_stale", None)
        if stale is not None:
            stale.ended()
        pace = getattr(self, "_pace", None)
        if pace is not None:
            pace.ended()


        self._playing_ends = self._playing_took = self._playing_rows = self._playing_again = None
        end = getattr(self._t, "end_episode", None)
        if not episode or end is None:
            return None
        self._cost.ended(episode)
        driver = getattr(self, "_driver", None)
        ended = end(episode, until=until) or episode
        if driver is not None and driver[0] != threading.get_ident():

            driver[1].wait(min(_ACT_ENDS_S, max(0.0, until - time.monotonic())))
        return ended
