"""PRD-293 US-413 (D12): the value a setting only the environment sets has in this process.

Such a setting (``SettingEntry.changed_by == "environment"``) is read when the process starts, from its
environment variable, never from its row. A screen shows what the process runs with, not the stored row:
the value logging made of ``LOG_FORMAT`` (``core/monitoring/log_settings.py``: ``text`` unless it says
``json``), else the text of ``config``'s attribute of the variable's name, else the register's default.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional, Tuple

from config import config
from core.monitoring import log_settings


def _log_format() -> str:
    return log_settings.log_format(config.LOG_FORMAT)


# How a process reads a setting the environment sets, where it does more than take the text as it is.
PROCESS_READS: Mapping[Tuple[str, str], Callable[[], str]] = MappingProxyType({
    ("system_logging", "log_format"): _log_format,
})


def _as_text(raw: Any) -> str:
    if raw is None:
        return ""
    return (str(raw).lower() if isinstance(raw, bool) else str(raw)).strip()


def running_value(entry: Any) -> Optional[str]:
    """The value this process runs with for the setting ``entry`` names (a setting only the environment
    sets); None when there is none to show."""
    read = PROCESS_READS.get((entry.category, entry.key))
    if read is not None:
        return read()
    env = getattr(entry, "env", None)
    text = _as_text(getattr(config, env, None)) if env else ""
    return text or getattr(entry, "default", None)


__all__ = ["PROCESS_READS", "running_value"]
