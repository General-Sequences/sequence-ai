"""
The observation stream: every observation a robot makes is sent to its worker as it is made (POST /observe), and its
act carries none.

In one sentence: the robot's SDK numbers each observation of an episode from 0 → posts them as they come, each post the
ones that came while the last was on its way (ObserveRequest) → the worker keeps them by episode, answers how far it has
every one (ObserveResponse.through) and hands each to the policy in order → an act names how many came before it
(ActRequest.seq) → the worker waits for those to reach the policy, STREAM_WAIT_S at most, then calls its act function.

WHY: an act was the only upload, so every frame between two acts waited for the next one - 24 frames, 1304 KB and a read
p50 of 425 ms from a robot at home. Sent as they are made, they
are on the worker before the act is.

What a policy declares of what it reads (its cameras, how many a second, when its upload falls behind) is plan 87's
first layer, which waits for the comparison of each part: the stream here is the transport alone, for
a policy handed every observation as its robot sends it (an @seq.observe method's, or the newest kept for its act).

"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from sequence_ai.base.contract.wire import ActArm

__all__ = ["FRAMES_MISSING", "FRAMES_OVER_LIMIT", "ObserveFrame", "ObserveRequest", "ObserveResponse"]




FRAMES_MISSING = "frames_missing"
FRAMES_OVER_LIMIT = "frames_over_limit"


class ObserveFrame(BaseModel):
    """One observation of an episode: its number in it, from 0, and the inputs, as the policy's infer() takes one."""

    model_config = ConfigDict(extra="forbid")

    seq: int = Field(..., ge=0, description="The observation's number in its episode, from 0")
    inputs: Any = Field(..., description="One observation, exactly as the robot's code built it")


class ObserveRequest(BaseModel):
    """POST /observe: the observations of one episode that came since the last post, and the numbers the robot left out
    on purpose, which the worker then does not wait for."""

    model_config = ConfigDict(extra="forbid")

    episode_id: str = Field(..., min_length=1, max_length=256)
    frames: list[ObserveFrame] = Field(default_factory=list)
    skipped: list[int] = Field(default_factory=list, description="Numbers left out on purpose, never to come")


    blocks: dict[bytes, Any] = Field(default_factory=dict,
                                     description="Block contents by id, for the references in the frames")



    params: dict[str, Any] | None = Field(default=None, description="An eval arm's inference parameters; none from a robot")



    arm: ActArm | None = Field(default=None, description="The arm of its episode's observations, on its posts until "
                                                          "one is answered")


class ObserveResponse(BaseModel):
    """200 from POST /observe: the highest number up to which the worker holds every observation of the episode, or has
    been told one is skipped (-1: none yet). A number sent again is answered the same, never kept twice."""

    model_config = ConfigDict(extra="forbid")

    through: int = Field(..., ge=-1)
