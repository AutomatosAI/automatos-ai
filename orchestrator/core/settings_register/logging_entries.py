"""PRD-293 §4.8 and D12: the Logging section.

The level applies within about a minute in every API process (``core/monitoring/log_level_sync.py``).
The format is chosen when a process starts, from ``LOG_FORMAT`` (``core/monitoring/automatos_logging.py``
and ``log_settings.py``): it is shown as set by the environment and never changed on a screen.
"""
from __future__ import annotations

from core.settings_register.entry import ENVIRONMENT, OPERATOR, SettingEntry, seed_fields

SECTION = "logging"
SYSTEM_LOGGING = "system_logging"

LOGGING_ENTRIES: tuple[SettingEntry, ...] = (
    SettingEntry(
        category=SYSTEM_LOGGING, key="log_level", section=SECTION, label="Log level", changed_by=OPERATOR,
        readers=("orchestrator/core/monitoring/log_level_sync.py",), default="INFO", env="LOG_LEVEL",
        help="The least serious message the server writes to its log; a change applies within about a minute.",
        seed=seed_fields(
            "string", "System logging level.", rules={"options": ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]},
        ),
    ),
    SettingEntry(
        category=SYSTEM_LOGGING, key="log_format", section=SECTION, label="Log format", changed_by=ENVIRONMENT,
        readers=("orchestrator/core/monitoring/automatos_logging.py",), default="text", env="LOG_FORMAT",
        help="How each log line is written, as text or as one JSON record; LOG_FORMAT sets it when each "
             "process starts.",
        seed=seed_fields(
            "string",
            "Log format: text, or json for one JSON record per line. Set by the environment "
            "(LOG_FORMAT) when each process starts.",
            rules={"options": ["text", "json"]},
        ),
    ),
)

__all__ = ["LOGGING_ENTRIES"]
