# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The uvicorn server serve() runs, told to stop - by Ctrl-C, a SIGTERM, a warm-up that failed: it answers the HTTP
requests it has in hand, however long that takes, and waits 2 s for a peer that says nothing.

In one sentence: uvicorn closes each connection - a robot's stream at once, an HTTP one as the request on it is
answered - and ends once all are gone → over HTTPS one goes only as its peer says goodbye too, which a client keeping it
for its next request does not, nobody reading it till then, nor a robot whose network is gone → each that nothing has
moved on for GOODBYE_S is dropped.

WHY: asyncio waits 30 s for that goodbye, on Python 3.10 for good, and one such connection held the whole server.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

# A connection with no request in hand is waited for GOODBYE_S: a peer that is there says goodbye within a round trip.
# One whose answer or request is still on its way is, until SLOW_S: docker stop kills a server not ended in 10 s.
GOODBYE_S, SLOW_S = 2.0, 8.0


def server(config: Any) -> Any:
    """The uvicorn server of `config`, whose http= is network.one_write's."""
    import uvicorn

    class Server(uvicorn.Server):
        async def shutdown(self, sockets: Any = None) -> None:
            # Closed here, and none left for uvicorn to wait on at its end: from Python 3.12 on that waits for each
            # client still to finish its TLS handshake too, a minute at most.
            listening, self.servers = self.servers, []
            for each in listening:
                each.close()
            letting_go = asyncio.ensure_future(_let_go(self.server_state.connections))
            try:
                await super().shutdown(sockets)
                if self.force_exit:              # uvicorn tells the app nothing then: its plans go on, its ranks wait
                    await self.lifespan.shutdown()
            finally:
                letting_go.cancel()

    return Server(config)


async def _let_go(connections: Any) -> None:
    """Drop each of `connections` with no request in hand once nothing has moved on it for GOODBYE_S."""
    began, still = time.monotonic(), {}          # by connection: where it was, and since when
    while True:
        now = time.monotonic()
        for connection in list(connections):
            if not connection.transport.is_closing():
                connection.shutdown()            # as uvicorn told those there: one whose handshake has ended since, too
            request = getattr(connection, "cycle", None)               # an HTTP connection's: a robot's stream has none
            if request is not None and not request.response_complete and not request.more_body:
                still.pop(connection, None)
                continue
            link = getattr(connection, "_sequence_ai_link", None)
            at, had = (connection.transport.unsent(), link and link.last_in), still.get(connection)
            if had is None or (at != had[0] and now - began < SLOW_S):
                still[connection] = at, now
            elif now - had[1] >= GOODBYE_S:
                connection.transport.abort()
        await asyncio.sleep(0.1)
