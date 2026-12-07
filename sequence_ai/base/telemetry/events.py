"""
The cold-start stage vocabulary: one spelling per phase a worker reports while it starts.

Why a byte count and not a wall-clock deadline drives the heartbeat: a heavy model can legitimately
take 6-13 minutes to cold start and we never know the ceiling, so a fixed "stuck after N s" either
kills a slow-but-fine start or lets a hung one sit. A byte count that STOPS ADVANCING needs no
ceiling — that is why HEARTBEAT detail carries bytes.


`Stage` is the CLOSED, canonical vocabulary: one spelling per phase, shared verbatim by
every reader of a worker's stages.
`ready` — never `replica_ready` — is the single terminal spelling; a reader filtering on the wrong
string silently drops rows, which is the exact bug this closed set exists to prevent. The set enumerates
every phase G8/G9 need: provision_start → heartbeat* → provision_done → load_start → load_done → ready,
with `error` on any failure.
"""
from __future__ import annotations



class Stage:
    """Cold-start stages, in order — ONE canonical spelling each.

    provision_start -> (heartbeat every HEARTBEAT_S through the long weight fetch) -> provision_done
    -> load_start -> load_done -> ready. `error` fires on any failure along the way.

    load_done carries the child-measured @seq.load duration (`load_ms`); `ready` is the single terminal
    stage (the older `replica_ready` spelling is retired — it drifted from the documented `ready` and
    made the admin reader silently drop rows).
    """
    PROVISION_START = "provision_start"
    HEARTBEAT = "heartbeat"
    PROVISION_DONE = "provision_done"
    LOAD_START = "load_start"
    LOAD_DONE = "load_done"
    READY = "ready"
    ERROR = "error"




STAGES = frozenset({
    Stage.PROVISION_START,
    Stage.HEARTBEAT,
    Stage.PROVISION_DONE,
    Stage.LOAD_START,
    Stage.LOAD_DONE,
    Stage.READY,
    Stage.ERROR,
})
