"""
The data plane: what a robot and the worker serving its policy say to each other, from the robot's connection to each
answer - written as the platform's worker speaks it, so that every server of a policy can speak it the same and a
robot's code works against any of them unchanged.

In one sentence: a robot opens one WebSocket to its worker, GET /stream, its token in Authorization and its session in
X-Seq-Session → each request of the robot - its observations (POST /observe), its acts (POST /act), the end of an
episode (POST /act/episode_end) - goes on it in the order it was made, cut into pieces of at most PIECE_BYTES → the
worker joins each request's pieces into the HTTP request it was and serves it as any other, an act on a task of its own
so that its answer goes first, and answers it on the stream under the request's number; an observation post it takes is
answered by nothing, the next answer's X-Seq-Stream-Through saying how far it has taken them → an act sent again under
its request id runs once, and its second send gets the first one's answer → between requests the robot's SDK sends a
heartbeat, a message that takes no number and has no answer.

WHY one connection: an act and the observations before it went on different connections, and the act often reached the
worker before them; on one stream, written in order, an act always comes after the observations made before it.

The routes, each a request on the robot's stream (or over plain HTTP for the version's own secret):

    GET  /stream             the robot's connection (WebSocket); refused: closed with STREAM_REFUSED, its upgrade 403
    POST /observe            contract.observe ObserveRequest → ObserveResponse {"through"}
    POST /act                contract.wire ActRequest → ActResponse: an act is {"call": "act", "episode_id", "seq"},
                             no data - the platform's own acts as a robot's
    POST /act/episode_end    EpisodeEndRequest → EpisodeEndAnswer
    POST /act/episode_label  410 gone, its sentence saying so: labelling went with recording
    GET  /ping               PingAnswer, unauthenticated, always 200: its `status` says how the worker is
    GET  /health             the machine's own health, unauthenticated

A robot's token over plain HTTP is answered 400 invalid_request, reason "http_gone": a robot's requests go on its
stream alone.

The stream (format STREAM_FORMAT): each WebSocket message is a binary frame of msgpack. A request's piece is {"i": its
number, "m": its method, "p": its path, "h": its headers - these three on its first piece - "b": a part of its body of
at most PIECE_BYTES, "more": whether a piece of it follows}; an answer's is {"i": the request's number, "s": its status,
"h": its headers - on its first piece -, "b", "more"}. The connection's Authorization, X-Seq-Session, User-Agent and Host
go with every request on it (CARRIED), so a piece need not send them. POST /act is served on a task of its own and
answered ahead of the rest (ON_A_TASK); every other request, GET /ping and POST /act/episode_end among them, is served
in order, STREAM_QUEUED at most waiting, and an episode's end waits for the acts that came before it. A POST
/observe served with a 2xx is answered by no piece (SILENT); every answer's first piece carries X-Seq-Stream-Through,
the number of the last such request served. A message with "t" and no "i" is no request - a heartbeat -: nothing answers
it, and no number goes by. A piece the worker cannot read is answered {"i": UNREAD_PIECE, "s": 400}, after which the
robot's SDK closes the stream; a request the worker raised on is answered 500, its body the error's words as text. The
worker pings the stream every STREAM_PING_EVERY_S and closes it when no pong came in STREAM_PING_TIMEOUT_S; the robot's
SDK pings it every 0.1 s while it is idle, from its first observation to a minute after its last act.

The headers a robot sends:
    Authorization          Bearer and the version's own secret, or a token for the robot - exactly one
    X-Seq-Request-Id       an act's id, the same on each send of one act: the SDK's are "r-" and 8 lowercase hex; a
                           worker takes REQUEST_ID_PATTERN, mints its own for any other, and says it on the answer
    X-Seq-Session          the robot, SESSION_PATTERN; a robot's token signs its own, which its state is kept under
    X-Seq-Outside-Ms       what its acts spend outside the worker: the nearest-rank p90 of its connection's last
                           OUTSIDE_WINDOW acts, each its time less the answer's perf.handler_ms - before OUTSIDE_FIRST,
                           the most of them and the connection's opening - in whole ms, OUTSIDE_MAX_MS at most
    X-Seq-Chunk-Left-Ms    what is left of the answer it plays as it asks: that answer's valid steps at hz, from when
                           the act that brought it was sent, less the time since, in whole ms, 0 at least; none on a
                           connection's first act, or for a policy that declares no hz or chunk length
    X-Seq-Switched         "1" on an episode's posts and acts once the robot carried it to this worker, until an act of
                           it is answered: the worker reads the episode's checkpoint back, where it says RESUME_FORMAT
    Content-Type, Accept   application/x-seq-msgpack (msgpack_io), else JSON; an act whose Accept names msgpack is
                           answered in msgpack, its arrays as arrays and its bytes as bytes
A worker reads a number of ms only as ASCII digits within its range (OUTSIDE_MAX_MS, CHUNK_LEFT_MAX_MS), any other value
as nothing said. It holds an act for a batch by the robot's round trip, and by what is left of its answer in place of
its policy's (N - k) / hz; it seats robots on a copy by their round trips.

The headers a worker sends:
    X-Seq-Request-Id       on an act's answer, and on an error that names a request
    X-Seq-Act-Formats      on its answers, its stream's upgrade among them: what it takes (FORMATS), always
                           STREAM_FORMAT; LATEST_FORMAT where its policy reads the latest observation
                           alone, RESUME_FORMAT where it reads an episode's checkpoint back, PICTURE_DIFF_FORMAT where
                           it turns back a camera's picture sent as its differences (codec.compressed), which a robot
                           sends on no stream whose upgrade did not name it, TEXT_FORMAT where a text of an observation
                           may come as a block however short it is (codec.blocks): sent again another way, it is the
                           same observation to it. A robot goes by the latest
                           answer that says it, takes an error without it as one from in front of the worker, and uses
                           no worker that does not name STREAM_FORMAT
    X-Seq-Leaving          why its version no longer serves (LEAVING_MAX ASCII characters at most): its robots move to
                           another worker
    Retry-After            on a 429 or 503 with retry_after_s: whole seconds, rounded up, 1 at least; the body keeps the
                           number as it is
    X-Seq-Stream-Through   on a stream's answers, as above

An act sent again (its answers): an act is known by its X-Seq-Session, its X-Seq-Request-Id and its Authorization's
digest together; one that names no session or no request id of its own is never taken for another's second send, and
another session's act under the same id is an act of its own. A second send while the first runs waits for it and gets
its answer - the first runs on a task of its own, on after its sender has gone -; one after it gets that answer again:
the same status, body and headers. Kept are the answers of acts whose act function ran (kept): any 2xx, a policy_error,
a timeout - not a refusal, on whose words a robot sends its act again. They are kept answers_keep_s(the deployment's
request timeout), ANSWERS_MOST and ANSWERS_MOST_BYTES at most, the oldest let go first; GET /ping?act=<request id> says
whether an act runs, or was answered (PingAct). A worker that lost its identity answers every act 424, a second send
too.

Errors: every refusal of a route is a contract.errors ErrorBody, its `details.reason` one of REASONS - but an unknown
route or method (404, 405, {"detail"}), the stream's own answers (text), and 401, one constant body with no request id.

Episodes: an act's `episode_id`, a non-empty string, pins it to the copy holding its episode's state, and keys its
observations, its recording and its checkpoint; its `seq` is how many observations the episode sent before it - an act
takes no number, and several may come at one `seq` - and names its `episode_id`. A connection's new episode takes the
place of its old one where the old one holds the only copy, whose next act is answered episode_lost, cause "replaced".
An act and a post of observations say nothing of an arm: a robot's arm runs on the robot, and the worker is handed the
observations it made.
An episode no act came for in its idle time is ended (cause "idle"): constants.serving EPISODE_IDLE_S, raised to
EPISODE_IDLE_FACTOR times its robot's own gap between acts, EPISODE_IDLE_MAX_S at most; one whose robot left the worker
before it asked an act of it - its last stream there over for some seconds - as soon as a new episode needs its place.
POST /act/episode_end ends an episode: its observations are dropped, its checkpoint saved no more, its copy runs
@seq.on_episode and returns to the pool, and it is answered episode_lost no more; an episode the worker does not hold is
answered the same. A top-level key of an observation that starts with RESERVED_PREFIX is the platform's own: the
worker's policy refuses the observation,
and the episode's next act is answered 400 "reserved_key", naming the key - 400 "observation" where a preset types the
policy's inputs, as for any key the preset does not name. Of an act's body the worker reads ACT_KEYS alone, and refuses one that carries inputs: 400
"call".

The heartbeat (Heartbeat): a message on the stream, sent every HEARTBEAT_EVERY_S from a robot's first observe() or act()
to its close(), while it has a worker and its stream is open; one that fails is one not heard. The worker reads its
known fields alone, each held to its range, and drops one over HEARTBEAT_MOST_BYTES or of no session, unanswered. It
keeps each robot's latest, says when a robot went stale and when it resumed, and keeps a robot's place on a copy between
two of its episodes for BETWEEN_EPISODES_S while it hears from it; it counts for no act, no seat, no idle time and no
bill.

Written here so far: the routes, the stream's pieces, the headers, the formats, an act's answers kept, the errors, the
episodes and the heartbeat, as the worker serves them. The observation stream's own rules beyond contract.observe -
which observations a robot sends again after a reconnect, what a worker that takes the latest observation alone keeps,
how a marked item's keyframe comes back after a frame was lost - are still to be written.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from sequence_ai.base.constants.serving import HEARTBEAT_ACT_WAITS_MOST, HEARTBEAT_WINDOW_S
from sequence_ai.base.contract.changes import WorkerChange
from sequence_ai.base.contract.policy import ArmRef, ArmRefs, check_arm

__all__ = [
    "ACT_KEYS", "ACT_PATH", "ANSWERED_MOST", "ANSWERS_EXTRA_S", "ANSWERS_KEEP_S", "ANSWERS_MOST", "ANSWERS_MOST_BYTES",
    "BETWEEN_EPISODES_S", "CALL_ACT", "CARRIED", "CHUNK_LEFT_MAX_MS", "EPISODE_END_PATH",
    "EPISODE_LABEL_PATH", "EpisodeEndAnswer", "EpisodeEndRequest",
    "FORMATS", "HEALTH_PATH", "HEARTBEAT_EVERY_S", "HEARTBEAT_MOST_BYTES", "HEARTBEAT_STATES", "Heartbeat",
    "HeartbeatStale", "KEPT_CODES", "LATEST_FORMAT", "LEAVING_MAX", "OBSERVE_PATH", "ON_A_TASK",
    "OUTSIDE_FIRST", "OUTSIDE_MAX_MS", "OUTSIDE_WINDOW", "OverRobot", "PICTURE_DIFF_FORMAT", "PIECE_BYTES", "PING_PATH",
    "PING_STATUSES",
    "Perf", "PingAct", "PingAnswer", "REASONS", "REQUEST_ID_PATTERN", "RESERVED_PREFIX",
    "RESUME_FORMAT",
    "Reason", "SESSION_PATTERN", "SILENT", "STALE_REASONS", "STREAM_FORMAT", "STREAM_PATH",
    "STREAM_PING_EVERY_S", "STREAM_PING_TIMEOUT_S", "STREAM_QUEUED", "STREAM_REFUSED", "UNAUTHENTICATED_PATHS",
    "TEXT_FORMAT", "UNREAD_PIECE", "answers_keep_s", "kept",
]


STREAM_PATH = "/stream"
OBSERVE_PATH = "/observe"
ACT_PATH = "/act"
EPISODE_END_PATH = "/act/episode_end"
EPISODE_LABEL_PATH = "/act/episode_label"
PING_PATH = "/ping"
HEALTH_PATH = "/health"
UNAUTHENTICATED_PATHS = frozenset({PING_PATH, HEALTH_PATH})


STREAM_FORMAT = "x-seq-stream/3"
PIECE_BYTES = 16 * 1024
STREAM_QUEUED = 64
STREAM_REFUSED = 1008
UNREAD_PIECE = -1
CARRIED = ("authorization", "x-seq-session", "user-agent", "host")
ON_A_TASK = frozenset({("POST", ACT_PATH)})
SILENT = frozenset({("POST", OBSERVE_PATH)})
STREAM_PING_EVERY_S = 60.0
STREAM_PING_TIMEOUT_S = 310.0


LATEST_FORMAT = "x-seq-latest/1"
RESUME_FORMAT = "x-seq-resume/1"
PICTURE_DIFF_FORMAT = "x-seq-picture-diff/1"
TEXT_FORMAT = "x-seq-text/1"
FORMATS = (STREAM_FORMAT, LATEST_FORMAT, RESUME_FORMAT, PICTURE_DIFF_FORMAT, TEXT_FORMAT)


SESSION_PATTERN = r"[A-Za-z0-9_-]{1,128}"
REQUEST_ID_PATTERN = r"[A-Za-z0-9._-]{1,64}"
OUTSIDE_MAX_MS = 5000
OUTSIDE_WINDOW = 20
OUTSIDE_FIRST = 3
CHUNK_LEFT_MAX_MS = 600_000
CALL_ACT = "act"
ACT_KEYS = ("call", "inputs", "seed", "episode_id", "params", "seq", "arm")
RESERVED_PREFIX = "seq."
LEAVING_MAX = 32


ANSWERS_EXTRA_S = 10.0
ANSWERS_KEEP_S = 40.0
ANSWERS_MOST = 1024
ANSWERS_MOST_BYTES = 64 * 2**20
ANSWERED_MOST = 4 * ANSWERS_MOST
KEPT_CODES = frozenset({"policy_error", "timeout"})


def answers_keep_s(request_timeout_s: Optional[float]) -> float:
    """How long an act's answer is kept for its second send: the deployment's request timeout and ANSWERS_EXTRA_S, or
    ANSWERS_KEEP_S where it sets none."""
    return float(request_timeout_s) + ANSWERS_EXTRA_S if request_timeout_s else ANSWERS_KEEP_S


def kept(status: int, code: Optional[str]) -> bool:
    """Whether an answer is kept for the act's second send: its act function ran - any 2xx, a policy_error, a timeout."""
    return 200 <= status < 300 or code in KEPT_CODES



HEARTBEAT_EVERY_S = HEARTBEAT_WINDOW_S / 5
HEARTBEAT_MOST_BYTES = 2048
HEARTBEAT_STATES = ("acting", "waiting", "stale")
STALE_REASONS = ("late", "failed", "not asked")
BETWEEN_EPISODES_S = 3.0


class HeartbeatStale(BaseModel):
    """The stretches a robot's actions ran out in: why the latest did (late: an act was on its way, its request_id;
    failed: the act before raised; not asked: none was), how many there were, the seconds of all of them, and of the
    one going on (for_s)."""
    model_config = ConfigDict(extra="forbid")

    reason: Literal["late", "failed", "not asked"]
    events: int = Field(ge=0)
    stale_s: float = Field(ge=0.0, le=86400.0)
    for_s: Optional[float] = Field(default=None, ge=0.0, le=86400.0)
    request_id: Optional[str] = Field(default=None, pattern=f"^{REQUEST_ID_PATTERN}$")


class HeartbeatActWait(BaseModel):
    """How long a robot waited for an answer that came past its policy's max_wait_for_batch, by the id echoed on it: from
    the send of the try that was answered, the way of its pictures included and no connection's opening, to the
    answer."""
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(pattern=f"^{REQUEST_ID_PATTERN}$")
    elapsed_ms: float = Field(strict=True, ge=0.0, le=86_400_000.0, allow_inf_nan=False)


class Heartbeat(BaseModel):
    """A robot's heartbeat, a message on its stream: the window it is held to, how it is (acting: asking ahead, its
    deadline watched; waiting; stale), and its stale stretches, if it had any. Act waits can be sent beside that state
    for logging. A worker reads the fields it knows and leaves out any other."""
    model_config = ConfigDict(extra="forbid")

    t: Literal["heartbeat"] = "heartbeat"
    window_s: float = Field(default=HEARTBEAT_WINDOW_S, ge=0.1, le=60.0)
    state: Literal["acting", "waiting", "stale"]
    stale: Optional[HeartbeatStale] = None
    act_wait: Optional[list[HeartbeatActWait]] = Field(default=None, max_length=HEARTBEAT_ACT_WAITS_MOST)



PING_STATUSES = ("not-ready", "failed", "draining", "healthy", "error", "loading")


class PingAct(BaseModel):
    """GET /ping?act=<request id>: whether that act runs, for how long; else whether it was answered."""
    model_config = ConfigDict(extra="forbid")

    running: bool
    for_s: Optional[float] = None
    answered: Optional[bool] = None


class OverRobot(BaseModel):
    """A robot its copy cannot hold in time, its session's first 8 characters: its round trip, the episodes it began;
    `moved_off`, one moved off this worker that it keeps off."""
    model_config = ConfigDict(extra="forbid")

    session: str
    outside_ms: Optional[float] = None
    episodes: Optional[int] = None
    moved_off: Optional[bool] = None


class PingAnswer(BaseModel):
    """GET /ping's answer, always 200 and asked with no token: the worker's status, its policy, why it failed to load if
    it did - in a sentence, as {"reason", "details"} when it failed, and what its load raised ({"type", "message",
    "traceback"}) -, and how long its oldest act runs; once healthy, when it became so; for a policy that batches, the
    robots it seats and those over them; with ?act=, that act; for a model across several machines, its group; for a
    debug machine, where its run is; from a worker built before an arm ran on its robot, the arms its policy takes
    (`arm`), which nothing reads now; and where the worker is in a change of its deployment put in place
    (`change`, a WorkerChange: the state it runs, applying, ready or failed), which the gateway answers a robot that
    connects meanwhile by; a worker from before such changes says none.

"""
    model_config = ConfigDict(extra="forbid")

    status: Literal["not-ready", "failed", "draining", "healthy", "error", "loading"]
    policy: Optional[str] = None
    load_error: Optional[str] = None
    oldest_act_s: Optional[float] = None
    ready_at: Optional[float] = None
    robots: Optional[int] = None
    over: Optional[list[OverRobot]] = None
    reason: Optional[str] = None
    details: Optional[dict[str, Any]] = None
    load_exception: Optional[dict[str, Any]] = None
    act: Optional[PingAct] = None
    group: Optional[dict[str, Any]] = None
    debug: Optional[str] = None
    arm: ArmRef | ArmRefs | None = None

    change: Optional[WorkerChange] = None


    fits: Optional[bool] = None

    @field_validator("arm", mode="before")
    @classmethod
    def _arm_checked(cls, v: Any) -> Any:
        return check_arm(v)



class EpisodeEndRequest(BaseModel):
    """POST /act/episode_end: the episode a robot ended."""
    model_config = ConfigDict(extra="forbid")

    episode_id: str = Field(min_length=1)


class EpisodeEndAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: Literal[True] = True
    episode_id: str



class Perf(BaseModel):
    """What an act took in the worker, each in ms, None where it was not measured: handler_ms, from its first byte read
    to its answer made (its body's upload in it, the answer's packing not), which a robot takes off its own time to know
    what it spent outside; inference_ms, its replica's call; queue_wait_ms, waiting for a free replica; batch_wait_ms,
    waiting for its batch to leave; batch_size, the acts answered in the same call; frames_wait_ms, waiting for the
    observations its robot sent before it to come in - in handler_ms, and its robot's network's all the same. A second
    send's is the first's."""
    model_config = ConfigDict(extra="forbid")

    handler_ms: Optional[float] = None
    inference_ms: Optional[float] = None
    queue_wait_ms: Optional[float] = None
    batch_wait_ms: Optional[float] = None
    frames_wait_ms: Optional[float] = None
    decode_ms: Optional[float] = None
    parse_ms: Optional[float] = None
    child_infer_ms: Optional[float] = None
    ipc_ms: Optional[float] = None
    model_load_ms: Optional[float] = None
    replicas: Optional[int] = None
    seeded: Optional[bool] = None
    resident: Optional[list[str]] = None
    batch_size: Optional[int] = None
    transport: Optional[str] = None



@dataclass(frozen=True)
class Reason:
    """One `details.reason` of a worker's refusal: its status, its contract.errors code, when it is said, and what the
    platform's SDK does on it."""
    status: int
    code: str
    when: str
    then: str


REASONS: dict[str, Reason] = {
    "body": Reason(400, "invalid_request", "an act's body is not an object", "raise"),
    "msgpack": Reason(400, "invalid_request", "a msgpack body does not read, or a map key is not a string", "raise"),
    "call": Reason(400, "invalid_request", "an act's body is not the call alone: its call is not \"act\", or it "
                   "carries data, which goes before it by POST /observe", "raise"),
    "reserved_key": Reason(400, "invalid_request", "an observation of the act's episode holds a top-level key that "
                           "starts with RESERVED_PREFIX, the platform's own", "raise"),
    "inputs": Reason(400, "invalid_request", "an act carried data: its observations go before it, by POST /observe",
                     "raise"),
    "seq": Reason(400, "invalid_request", "the number of observations an act names (its `seq`) is not a whole number "
                  "from 0, or comes with no episode_id", "raise"),
    "params": Reason(400, "invalid_request", "an act or an observation post carries parameters, or not as the policy "
                     "declares them", "raise"),
    "rejected": Reason(400, "invalid_request", "the worker refused the act's inputs before its policy", "raise"),
    "observation": Reason(400, "invalid_request", "the policy refused an observation of the act's episode", "raise"),
    "no_observation": Reason(400, "invalid_request", "an act of an episode with no observation yet", "raise"),
    "http_gone": Reason(400, "invalid_request", "a robot's token over plain HTTP: its requests go on its stream",
                        "raise"),
    "episode_id": Reason(400, "invalid_request", "an episode's end names no episode_id", "raise"),
    "observe": Reason(400, "invalid_request", "an observation post does not read", "raise"),
    "frames_missing": Reason(409, "conflict", "observations before the act did not reach its policy in STREAM_WAIT_S, "
                             "or one names a block the worker does not hold; details.from, the first missing",
                             "send the observations again from details.from, then the act, once a call"),
    "episode_lost": Reason(409, "conflict", "the episode's state went with its copy; details.episode_id and "
                           "details.cause (constants.serving DEATH_CAUSES, or batch_failed, idle, replaced)",
                           "the act again in a new episode, once a call"),
    "frames_over_limit": Reason(413, "payload_too_large", "an observation post past what the episode or the worker "
                                "holds (constants.limits)", "stop posting"),
    "post_too_large": Reason(413, "payload_too_large", "an observation post holding more compressed items, or items "
                             "turning back into more bytes, than a post may (constants.limits MAX_POST_ITEMS, "
                             "MAX_POST_BYTES)", "send its observations again in posts of fewer"),
    "secret_deleted": Reason(424, "dependency_missing", "a secret the deployment names was deleted: the worker serves "
                             "nothing", "raise"),
    "no_place": Reason(429, "busy", "no copy takes the act's new episode", "give its seat back and connect again"),
    "copy_busy": Reason(429, "busy", "the episode's observations are here, and its copy still runs an earlier call, or "
                        "its worker is still starting the episode on one", "again after a backoff"),
    "draining": Reason(503, "unavailable", "the worker shuts down", "move to its standby, or connect again"),
    "gpu_out_of_memory": Reason(503, "unavailable", "the copy serving the act ran out of GPU memory",
                                "the act again in a new episode, once"),
    "host_out_of_memory": Reason(503, "unavailable", "the copy serving the act ran out of host memory",
                                 "the act again in a new episode, once"),
    "crashed": Reason(503, "unavailable", "the copy serving the act died", "the act again in a new episode, once"),
    "copy_stuck": Reason(503, "unavailable", "a call ran past ten times its copy's p99 and 10 s, and the copy was "
                         "restarted; details.ran_s, usual_ms, acts", "move to its standby, or connect again"),
    "not_seated": Reason(503, "unavailable", "a server of the robot's own (serve(hz=...)) cannot answer it in time "
                         "beside the robots it serves, or serves as many as its largest batch holds; its detail says "
                         "which, and how far each is", "raise"),
}
