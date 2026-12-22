"""PRD-282 US-301: what ``LOG_FORMAT`` and ``LOG_LEVEL`` may be, read when logging starts.

Each container's own config module reads both as the text in the environment
(``orchestrator/config.py``; the workspace worker's ``worker_config.py``), and each
``setup_logging`` reads them here, before the first handler is made.

* ``LOG_FORMAT``: ``text`` (the default) or ``json``, one JSON record per line.
* ``LOG_LEVEL``: a level name (``DEBUG``, ``INFO``, ``WARNING`` or ``WARN``, ``ERROR``,
  ``CRITICAL`` or ``FATAL``); ``INFO`` is the default.

Both are read without regard to case or surrounding spaces, and an empty value is the
default, so an install that sets neither, or sets one empty, logs exactly as before.

A value logging cannot use (a misspelling, ``NOTSET``, a number) never stops a service:
the default is used, and ``unusable`` gives the one warning ``setup_logging`` writes for
it, which names the setting and what it may be, never the value.

It imports nothing but ``logging``. The workspace worker's image holds only its own folder,
so it keeps a byte-identical copy (``services/workspace-worker/log_settings.py``).
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

LOG_FORMAT_TEXT = "text"
LOG_FORMAT_JSON = "json"
LOG_FORMATS = (LOG_FORMAT_TEXT, LOG_FORMAT_JSON)
DEFAULT_LOG_FORMAT = LOG_FORMAT_TEXT

# The names Python's logging gives its levels, two of them aliases; NOTSET is left out,
# since a root logger at NOTSET writes every line of every library.
LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
    "FATAL": logging.CRITICAL,
}
DEFAULT_LOG_LEVEL = "INFO"

TRUTHY_VALUES = ("1", "true", "yes", "on")

UNUSABLE = "{name} is not one of {allowed}: using {default}."
DEBUG_REFUSED = (
    "LOG_LEVEL=DEBUG is refused outside local edition: using INFO "
    "(set ALLOW_DEBUG_LOGS=true to override)."
)


def is_truthy(raw: Optional[str]) -> bool:
    """True when ``raw`` is one of ``TRUTHY_VALUES``, ignoring case and surrounding spaces."""
    return (raw or "").strip().lower() in TRUTHY_VALUES


def _format_of(raw: Optional[str]) -> Optional[str]:
    """``text`` or ``json`` for ``raw``; the default for empty; None for any other value."""
    value = (raw or "").strip().lower() or DEFAULT_LOG_FORMAT
    return value if value in LOG_FORMATS else None


def _level_name_of(raw: Optional[str]) -> Optional[str]:
    """The level name for ``raw``; the default for empty; None for any other value."""
    value = (raw or "").strip().upper() or DEFAULT_LOG_LEVEL
    return value if value in LOG_LEVELS else None


def log_format(raw: Optional[str]) -> str:
    """``text`` or ``json`` for the ``LOG_FORMAT`` text ``raw``; ``text`` for anything else."""
    return _format_of(raw) or DEFAULT_LOG_FORMAT


def log_level(raw: Optional[str]) -> int:
    """The ``logging`` level for the ``LOG_LEVEL`` text ``raw``; ``INFO`` for anything else."""
    return LOG_LEVELS[_level_name_of(raw) or DEFAULT_LOG_LEVEL]


def debug_allowed(edition: Optional[str], allow_debug: bool) -> bool:
    """True when ``DEBUG`` logging is permitted for ``edition`` (fails closed on ``None``)."""
    return bool(allow_debug) or (isinstance(edition, str) and edition.strip().lower() == "local")


def effective_log_level(
    raw: Optional[str],
    *,
    edition: Optional[str] = "",
    allow_debug: bool = False,
) -> Tuple[int, Optional[str]]:
    """The effective ``logging`` level for ``raw`` and a warning when ``DEBUG`` is refused."""
    resolved = log_level(raw)
    if resolved == logging.DEBUG and not debug_allowed(edition, allow_debug):
        return logging.INFO, DEBUG_REFUSED
    return resolved, None


def unusable(format_raw: Optional[str], level_raw: Optional[str]) -> Tuple[str, ...]:
    """The warning for each of the two settings that holds a value logging cannot use."""
    warnings = []
    if _format_of(format_raw) is None:
        warnings.append(UNUSABLE.format(name="LOG_FORMAT", allowed=", ".join(LOG_FORMATS),
                                        default=DEFAULT_LOG_FORMAT))
    if _level_name_of(level_raw) is None:
        warnings.append(UNUSABLE.format(name="LOG_LEVEL", allowed=", ".join(LOG_LEVELS),
                                        default=DEFAULT_LOG_LEVEL))
    return tuple(warnings)


__all__ = [
    "DEBUG_REFUSED", "DEFAULT_LOG_FORMAT", "DEFAULT_LOG_LEVEL", "LOG_FORMATS", "LOG_FORMAT_JSON",
    "LOG_FORMAT_TEXT", "LOG_LEVELS", "TRUTHY_VALUES", "UNUSABLE", "debug_allowed",
    "effective_log_level", "is_truthy", "log_format", "log_level", "unusable",
]
