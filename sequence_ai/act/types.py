"""
What `Policy.ready()` answers (Ready).

An act's own answer is what the policy's act function returned, as it returned it: nothing here wraps it.
"""

from __future__ import annotations


class Ready(tuple):
    """
    What `Policy.ready()` answers: `(ready, eta_s)`, unpacked - `ready, eta = policy.ready()` - and, once a
    worker serves, the card it runs on, read as attributes:

    - `card`: the deployment's card ("L4", "H100:2");
    - `gpu_usd_per_hour`: what its card costs an hour, all of them where it names more (the price `sequence policy status`
      says for it), its CPU and memory billed on top;
    - `usd_per_hour`: what one worker comes to an hour on it, as billed, its CPU and memory included.

    Each None while no worker serves, or for a worker on CPU.

    While this robot waits in line for a slot - its connect put it there: the deployment holds its `max_gpus` with every
    slot taken, or has its `max_robots` connected - `ready` is False and these say where it stands:

    - `queued`: True while it waits in line;
    - `queue_position`: its place (1 = next to be served).

    About how long, and why, its connect's answer says - `wait_until_ready()` prints it, and hands it to `on_queue`: a
    poll only looks, and leaves both out (`eta_s` None).

    While a worker starts for it, `eta_s` counts down to when the start should serve, from when it has its GPU, and only
    ever down: while its start is getting its GPU it is None, with `eta_unknown` "waiting_for_card", since how long that
    takes is not known in advance; past what its start should take it is None, with `eta_unknown` "past_expected", or
    "no_history" for a deployment that has started fewer than three times. A deployment on CPU does the same, with a
    machine in place of the GPU.
    Printed, it says its card's own price alone.
    """

    card: str | None
    gpu_usd_per_hour: float | None
    usd_per_hour: float | None
    queued: bool
    queue_position: int | None
    eta_unknown: str | None

    def __new__(cls, ready: bool, eta_s: float | None, card: dict | None = None,
                body: dict | None = None) -> "Ready":
        self = super().__new__(cls, (bool(ready), eta_s))
        said = card if isinstance(card, dict) else {}
        self.card = said.get("name")
        self.gpu_usd_per_hour = said.get("gpu_usd_per_hour")
        self.usd_per_hour = said.get("usd_per_hour")
        b = body if isinstance(body, dict) else {}
        self.queued = b.get("status") == "queued"
        self.queue_position = b.get("queue_position") if self.queued else None

        self.eta_unknown = b.get("eta_unknown") if eta_s is None and not bool(ready) else None
        return self

    @property
    def ready(self) -> bool:
        return self[0]

    @property
    def eta_s(self) -> float | None:
        return self[1]

    def __repr__(self) -> str:
        if self.queued:
            eta = f", eta_s={self[1]!r}" if self[1] is not None else f" ({self.eta_unknown})" if self.eta_unknown else ""
            return f"Ready(ready=False, queued=True, queue_position={self.queue_position!r}{eta})"
        on = f", card={self.card!r}, gpu_usd_per_hour={self.gpu_usd_per_hour!r}" if self.card else ""
        why = f" ({self.eta_unknown})" if self.eta_unknown else ""
        return f"Ready(ready={self[0]!r}, eta_s={self[1]!r}{why}{on})"
