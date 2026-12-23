"""HTTP header names, part of the contract - one source, so sdk / gateway / container never spell them differently.
What each says on the data plane, and who reads it, is contract.dataplane's."""

REQUEST_ID = "X-Seq-Request-Id"
AUTH_SCHEME = "Bearer"


SESSION = "X-Seq-Session"
OUTSIDE_MS = "X-Seq-Outside-Ms"
CHUNK_LEFT_MS = "X-Seq-Chunk-Left-Ms"
SWITCHED = "X-Seq-Switched"


ACT_FORMATS = "X-Seq-Act-Formats"
LEAVING = "X-Seq-Leaving"
STREAM_THROUGH = "X-Seq-Stream-Through"


SEATED = "X-Seq-Seated"


MEASURE = "X-Seq-Measure"

