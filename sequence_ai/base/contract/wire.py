"""
The /act wire, version 2 — opaque. The platform carries a policy's inputs and outputs; it never reads them.

In one sentence: the robot's own code (a template's `client.py`) preprocesses raw sensor data into observations → the SDK
posts each to the worker as it is made (POST /observe, contract.observe) → an act is a call, which carries no data and
names how many observations came before it → the worker hands the policy every one of them, unchanged, then calls its
act function → whatever that returns comes back as `outputs`, unchanged. The platform's own acts (a worker's warm-up,
its build's check) are calls too, on the observations they post first. What the observations and `outputs` hold is
agreed between the two halves of the user's own code, never by the platform.


Alongside the payload the envelope carries only what the platform itself acts on: a seed (determinism), the episode
(per-episode state and `/act/episode_end`) and the declared inference parameters. Nothing of an arm: a robot's arm runs
on the robot (connect(arm=)), and its policy is handed the observations that arm made.

"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from sequence_ai.base.episode import Stopped

__all__ = ["ActRequest", "ActResponse"]


class ActRequest(BaseModel):
    """POST /act, version 2: an act is a call ({"call": "act"}) and carries no data - its observations came before it
    (POST /observe), as many as its `seq` says. A body that carries `inputs` is refused (dataplane.REASONS "inputs")."""

    model_config = ConfigDict(extra="forbid")

    call: Literal["act"] = Field(..., description="\"act\": the policy's act function, on its episode's observations")
    seed: int | None = Field(default=None, description="Sampling seed, passed to infer() for a reproducible answer")
    episode_id: str | None = Field(default=None, description="The episode this call belongs to (per-episode state)")
    params: dict[str, Any] | None = Field(default=None,
                                          description="Values for the inference parameters the policy declares")


    seq: int | None = Field(default=None, ge=0,
                            description="How many observations its episode sent before it (POST /observe)")


class ActResponse(BaseModel):
    """200 from /act, version 2. `outputs` is infer()'s return value, unchanged; the rest is platform metadata."""

    model_config = ConfigDict(extra="forbid")

    outputs: Any = Field(..., description="infer()'s return value, exactly as the policy returned it")
    perf: dict[str, Any] | None = Field(default=None, description="Per-phase timings of this call")
    usage: dict[str, Any] | None = Field(default=None, description="What this call counted towards the account")
    request_id: str | None = Field(default=None, description="This call's id; quote it when reporting a problem")
    stopped: Stopped | None = Field(default=None, description="Why the act's episode stopped, as its policy said it "
                                                              "(Episode.stopped); none until it says")
