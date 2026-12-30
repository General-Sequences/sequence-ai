"""
What `sequence run` asks the platform: what the policy reads and answers, the pictures its cameras took as it was
recorded, what it costs. All of it is read with no GPU started; connect() alone starts one.
"""
from __future__ import annotations

import math
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np

from seq.run.needs import Needs
from sequence_ai._core.money import price as amount
from sequence_ai._core.names import segment
from sequence_ai._core.transport import Transport
from sequence_ai.base.constants.serving import IDLE_S
from sequence_ai.errors import PermissionDenied, SequencesError, Unavailable


CONSOLE = "https://app.generalsequences.com"


@dataclass(frozen=True)
class Price:
    """What the policy's GPU, or its machine where it runs on none, costs while it is on."""

    card: Optional[float]
    hour: Optional[float]
    idle_s: float
    most: bool = False

    @property
    def what(self) -> str:
        """What it is the price of, in the words of who pays it. With no price known, a GPU."""
        return "machine" if self.hour and not self.card else "GPU"

    def starts(self) -> str:
        return f"Starting its {self.what}, {self.said()}"

    def said(self) -> str:
        if (rest := self._rest()) > 0:
            return f"{amount(self.card)} an hour + {self._up_to()}{amount(rest)} for its CPU and memory"
        if self.hour:
            return f"{amount(self.hour)} an hour" + ("" if self.idle_s else ", only while your arm is connected")
        return "billed by the second"

    def told(self) -> str:
        """The same for whoever never heard of a GPU. An hour after each amount: the second was taken for a second's."""
        if (rest := self._rest()) > 0:
            return (f"It costs {amount(self.card)} an hour, and {self._up_to()}{amount(rest)} an hour more for its CPU "
                    "and memory")
        return f"It costs {amount(self.hour)} an hour" if self.hour else "It is billed by the second"

    def _rest(self) -> float:
        """What its hour is besides the card's, as the page has both."""
        return (self._cents(self.hour) - self._cents(self.card)) / 100 if self.card and self.hour else 0

    def of(self, seconds: float) -> Optional[str]:
        """What `seconds` of it come to, to the cent: "about $0.08". None where the platform gave no price."""
        if not self.hour:
            return None
        cents = round(self.hour * max(0.0, seconds) / 36)
        return f"about ${cents / 100:.2f}" if cents else "less than $0.01"

    def _up_to(self) -> str:
        return "up to " if self.most else ""

    def _cents(self, usd: float) -> int:
        return math.ceil(usd * 100 - 1e-6) if self.most else round(usd * 100)


class Bill:
    """The seconds of a GPU this run is billed for: from when one is on for it until it is given back, and then for as
    long as that one stays on with no robot - in which a connection made again finds the same one."""

    def __init__(self, price: Price) -> None:
        self.price = price
        self._before, self._since, self._off = 0.0, None, None

    def on(self, at: float) -> None:
        if self._off is None or at >= self._off:
            self._before = self.seconds(at)
            self._since = at
        self._off = None

    def given_back(self, at: float) -> None:
        self._off = at + self.price.idle_s

    def seconds(self, now: float) -> float:
        return self._before + (max(0.0, min(now, self._off or now) - self._since) if self._since is not None else 0.0)

    def so_far(self) -> Optional[str]:
        return self.price.of(self.seconds(time.time()))

    def in_all(self) -> Tuple[Optional[float], Optional[float]]:
        """Once it is given back: when its GPU is off, time.time(), and the dollars this run then came to, to the cent."""
        if not self.billed or self._off is None:
            return None, None
        return self._off, round(self.price.hour * self.seconds(self._off) / 3600, 2) if self.price.hour else None

    def is_on(self) -> bool:
        """Whether a GPU is on for it now, or for a while yet."""
        return self.billed and (self._off is None or time.time() < self._off)

    def left(self) -> float:
        """For how many seconds it stays on yet with no robot: from now where it is given back only now, else from when it was."""
        return 0.0 if not self.is_on() else self.price.idle_s if self._off is None else self._off - time.time()

    @property
    def billed(self) -> bool:
        return self._since is not None


class Platform:
    """The platform as a key that runs policies alone may ask it - the one kind to leave on a robot's computer: besides
    connecting, one route and the pictures it names."""

    def __init__(self, key: str, base_url: Optional[str] = None) -> None:
        self._key, self._base_url = key, base_url
        self._t = Transport(key, base_url)
        self.newer: Any = None
        self.update: Optional[str] = None
        self.mails_to: Optional[str] = None

    def close(self) -> None:
        self._t.close()

    @property
    def console(self) -> str:
        """Where its pages are: beside its API."""
        base = self._t.base_url
        return re.sub(r"^https://api", "https://app", base) if base.startswith("https://api") else CONSOLE

    def of(self, name: str) -> Tuple[Optional[Needs], Price]:
        """What `name` reads and answers - None for a policy that was not trained from recordings, which says neither -
        and what its GPU costs."""
        said = self._robot_io(name)
        self.newer = said.get("newer")
        mails = said.get("mails_to")
        self.mails_to = mails if isinstance(mails, str) and "@" in mails else None
        newest = said.get("update_to")
        self.update = newest if isinstance(newest, str) and re.fullmatch(r"\d+\.\d+\.\d+", newest) else None
        price, robot_io, idle = said.get("price") or {}, said.get("robot_io"), said.get("idle_timeout")
        return Needs.of(name, robot_io) if robot_io else None, Price(
            card=_number(price.get("gpu_usd_per_hour")), hour=_number(price.get("usd_per_hour")),
            idle_s=0.0 if idle == 0 else _number(idle) or IDLE_S, most=bool(price.get("at_most")))

    def on_since(self, name: str, asked: float) -> Optional[float]:
        """Since when this run is billed for a GPU of `name`: `asked`, when it asked for one, or later, when one started
        for it; None while none is on. Both time.time()."""
        on = _when(self._robot_io(name).get("on_since"))
        return None if on is None else max(asked, on)

    def ended(self, name: str, said: Dict[str, Any]) -> Dict[str, Any]:
        """What came of an arm left alone, for the mail to its owner: {"state": "sent", "to"}, whom it went to, or "recorded" where
        none goes out any more today. The same `id` again is the same mail."""
        receipt = dict(said)
        reason = receipt.pop("billing_reason", None)

        headers = {"X-Seq-Run-Billing-Reason": reason} if reason else None
        return self._t.post(f"/v1/deployments/{segment(name)}/runs", receipt, headers=headers)

    def recording_ended(self, name: str, said: Dict[str, Any]) -> Dict[str, Any]:
        """Report a pause or finish to the owner of this policy using its robot key."""
        return self._t.post(f"/v1/deployments/{segment(name)}/recording-reports", said)

    def trains(self, name: str, goes: bool = False) -> Dict[str, Any]:
        """Of its next training: "record", how many more recordings make it do its job, and "least", how many it takes before one is
        worth it, 0 once there are; "by_itself", whether its owner has the platform begin each, and "once", the next one alone; "asks_at",
        the training on whose page they say so of that one, where they have not; "seconds" and "usd", about what it takes, and "most_usd",
        where that one stops; "goes", one that is under way, and "with_added", whether that has what this key added last; "said", why none
        begins. `goes`: with no price, which takes a while to reckon. {} for a policy that is trained otherwise, and of a platform from before."""
        said = self._t.get(f"/v1/deployments/{segment(name)}/robot-io?trains={'goes' if goes else 1}").get("trains")
        return said if isinstance(said, dict) else {}

    def adds(self, name: str, folder: Path) -> Iterator[Tuple[float, bool]]:
        """The recordings in `folder` into the account, beside those that `name` learned from: how much of them is there, and whether
        this computer reaches the platform, until all are. The one thing besides running it that a key made for `name` may do."""
        from seq.run.adds import adds

        return adds(self._t, name, folder)

    def _robot_io(self, name: str) -> Dict[str, Any]:
        return self._t.get(f"/v1/deployments/{segment(name)}/robot-io")

    def left(self) -> Optional[float]:
        """What the account may still spend, in dollars; None with a key that runs policies alone, which is not told."""
        if not self._key.startswith("seq_admin_"):
            return None
        try:
            return _number((self._t.get("/v1/account").get("balance") or {}).get("spendable"))
        except SequencesError:
            return None

    def names(self) -> Optional[List[str]]:
        """The account's own policies, by name; None with a key that runs policies alone, which is not told."""
        try:
            rows = self._t.get("/v1/deployments").get("data") or []
        except PermissionDenied:
            return None
        return sorted(str(row["name"]) for row in rows if isinstance(row, dict) and row.get("name"))

    def answers(self) -> bool:
        """Whether the platform is reached from this computer now."""
        try:
            self.names()
        except Unavailable:
            return False
        except SequencesError:
            pass
        return True

    def samples(self, needs: Needs) -> Dict[str, List[np.ndarray]]:
        """What each camera saw as a few of the recordings began, by the key the policy reads it by; a camera with none
        is not there, and none is where they cannot be had: a person then says which camera is which. Read at the
        platform's own address alone: the account's key goes with it."""
        import base64
        import io

        from PIL import Image

        out: Dict[str, List[np.ndarray]] = {}
        if not needs.samples or not needs.samples.startswith("/v1/"):
            return out
        try:
            for key, pictures in (self._t.get(needs.samples).get("cameras") or {}).items():
                for jpeg in pictures:
                    with Image.open(io.BytesIO(base64.b64decode(jpeg))) as image:
                        out.setdefault(key, []).append(np.asarray(image.convert("RGB")))
        except (SequencesError, OSError, ValueError, TypeError, AttributeError) as exc:
            print(f"no pictures of the recordings: {exc!r}", file=sys.stderr)
            return {}
        return out

    def connect(self, name: str, waiting: Callable[[Optional[int]], None]) -> Any:
        """A connection to `name`, not waited for: `waiting` is told, every few seconds of its wait, how many robots are
        ahead of this one in line, or None while its GPU starts. Its pictures go as they are where the line carries
        that, else as video: two cameras are 40 Mbit/s, and a shop's line has a tenth of it up."""
        import sequence_ai

        policy = sequence_ai.connect(name, api_key=self._key, base_url=self._base_url, wait=False, pictures="auto",
                                     on_warming=lambda waited_s, retry_s: waiting(None),
                                     on_queue=lambda position, eta_s, waited_s, reason: waiting(position))
        policy._cameras_shown = True
        return policy


def _number(said: Any) -> Optional[float]:
    return float(said) if isinstance(said, (int, float)) and not isinstance(said, bool) and said > 0 else None


def _when(said: Any) -> Optional[float]:
    try:
        at = datetime.fromisoformat(str(said).replace("Z", "+00:00"))
    except ValueError:
        return None
    return min(time.time(), (at if at.tzinfo else at.replace(tzinfo=timezone.utc)).timestamp())
