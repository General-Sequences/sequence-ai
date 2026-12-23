"""
The top-level keys of an observation that say what a robot should do. An observation is the user's own and the platform
reads none of it, but for a robot connected through a planner: its worker keeps these from its policy's code and hands
them to the planner, whose plans are all the policy is told. Other names, nested keys and words in an image are the
policy's own to leave alone. The same keys `sequence data` reads an episode's task under.
"""
from __future__ import annotations

PROMPT_KEYS = ("instruction", "task", "prompt", "language_instruction")
