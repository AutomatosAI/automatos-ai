"""The longest input one agent run takes: a setting of the install (PRD-274 §8-8, PRD-293 §4.8).

``POST /api/agents/{id}/execute`` (``api/agent_execute.py``) stores its ``input`` as the run's ticket
brief (``board_tasks.raw_prompt``, a text column with no limit of its own). How long that input may be is
the setting ``agent_runs.input_max_chars``: on Settings → Limits (its Advanced card), else the environment
(``AGENT_RUN_INPUT_MAX_CHARS``), else ``INPUT_MAX_DEFAULT`` (20,000, the cap the route had in code).

Whatever the source, the value used is held between ``INPUT_MAX_FLOOR`` and ``INPUT_MAX_CEILING``; a save on
the screen outside them is refused (the register's range, ``core/settings_register/limits.py``).

- **The floor, 1,000:** a brief of a few paragraphs always fits, so no install can set the route into
  refusing ordinary requests.
- **The ceiling, 100,000:** the run sends the whole input to the agent's model as one message, guarded once
  before the first call (``modules/agents/factory/run_fit.py``); nothing on the way shortens it. So the
  bound is the model's window: 100,000 characters is about 25,000 tokens at four characters a token,
  under a fifth of the 128,000-token window the platform assumes for a model it does not know
  (``core/context_guard._DEFAULT_CONTEXT_WINDOW``), leaving the system prompt, the tools and the answer
  their room. It is also far under the 10 MB request body limit (``main.MAX_BODY_SIZE``).

Read per request through the settings resolver (a cached read, about 30 seconds), so a change applies
without a restart. The reader is a plain ``def`` route, run in FastAPI's threadpool, never the event loop.
"""
from __future__ import annotations

from config import config

INPUT_MAX_CATEGORY = "agent_runs"
INPUT_MAX_KEY = "input_max_chars"
INPUT_MAX_ENV = "AGENT_RUN_INPUT_MAX_CHARS"
INPUT_MAX_DEFAULT = 20_000
INPUT_MAX_FLOOR = 1_000
INPUT_MAX_CEILING = 100_000


def held(value: int) -> int:
    """``value`` held between the floor and the ceiling."""
    return min(max(int(value), INPUT_MAX_FLOOR), INPUT_MAX_CEILING)


def input_max_chars() -> int:
    """The longest input one run takes, in characters: the setting, held between the floor and the ceiling."""
    from core.settings_register.resolver import setting_value  # imported here: the register imports this module

    value = setting_value(INPUT_MAX_CATEGORY, INPUT_MAX_KEY, config.AGENT_RUN_INPUT_MAX_CHARS, INPUT_MAX_DEFAULT)
    return held(value)


__all__ = [
    "INPUT_MAX_CATEGORY", "INPUT_MAX_CEILING", "INPUT_MAX_DEFAULT", "INPUT_MAX_ENV", "INPUT_MAX_FLOOR",
    "INPUT_MAX_KEY", "held", "input_max_chars",
]
