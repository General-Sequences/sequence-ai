"""
A planner, gone: planning is part of the policy (a @seq.plan method of its @seq.policy class). What is left is what an
old deploy of a @seq.planner is told (PLANNERS_GONE) and the spec the stored versions of one still hold (PlannerSpec,
PolicySpec.planner), read back until the gateway refuses them as retired (stored.RETIRED).


"""
from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator


NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
MOST_MEMBERS = 64


MOST_LAYERS = 3

PLANNERS_GONE = ("@seq.planner is gone: planning is part of the policy now. Put a @seq.plan method in your @seq.policy "
                 "class - def plan(self, robot), returning the next step - and connect to the policy by its name, "
                 "connect(\"<policy>\").")


def check_name(value: str, what: str) -> str:
    """`value` as a planner's or a member's name, else ValueError saying the rule."""
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise ValueError(f"{what} {value!r} is not a name: 1 to 64 letters, digits, '.', '_' or '-', starting with a "
                         "letter or a digit")
    return value


class PlannerSpec(BaseModel):
    """What `@seq.planner(members=[...])` says on the planner's spec (PolicySpec.planner): the policies and planners it
    plans for, by name, each once - deployed ones of its account, of its tier, in no other planner, making no loop, at
    most MOST_LAYERS planners above a policy (the gateway checks those at its deploy)."""

    model_config = ConfigDict(extra="forbid")

    members: list[str] = Field(..., min_length=1, max_length=MOST_MEMBERS,
                               description="the policies and planners this planner plans for, by name")

    @field_validator("members")
    @classmethod
    def _names(cls, v: list[str]) -> list[str]:
        for name in v:
            check_name(name, "a planner's member")
        if len(set(v)) != len(v):
            raise ValueError("a planner names each of its members once")
        return v
