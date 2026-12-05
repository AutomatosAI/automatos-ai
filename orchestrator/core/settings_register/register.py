"""PRD-293 §4.8 (US-306): the register's entries, every section's joined in one order.

A module of its own, beside the modules that hold each section's entries, so that the settings seed
imports a file: the boot's seed fingerprint (``core/seeds/fingerprint.py``) hashes every file in this
directory, and a change to any entry runs the seed again.
"""
from __future__ import annotations

from core.settings_register.auto import AUTO_ENTRIES
from core.settings_register.entry import SettingEntry
from core.settings_register.install_rows import INSTALL_ROW_ENTRIES
from core.settings_register.limits import LIMIT_ENTRIES
from core.settings_register.logging_entries import LOGGING_ENTRIES
from core.settings_register.models_advanced import MODEL_ADVANCED_ENTRIES
from core.settings_register.models_callers import CALLER_ENTRIES
from core.settings_register.models_embeddings import EMBEDDING_ENTRIES
from core.settings_register.models_retrieval import RETRIEVAL_ENTRIES
from core.settings_register.models_tiers import TIER_ENTRIES
from core.settings_register.workspace import WORKSPACE_ENTRIES

REGISTER: tuple[SettingEntry, ...] = (
    *TIER_ENTRIES,
    *EMBEDDING_ENTRIES,
    *MODEL_ADVANCED_ENTRIES,
    *CALLER_ENTRIES,
    *RETRIEVAL_ENTRIES,
    *AUTO_ENTRIES,
    *LIMIT_ENTRIES,
    *LOGGING_ENTRIES,
    *INSTALL_ROW_ENTRIES,
    *WORKSPACE_ENTRIES,
)

__all__ = ["REGISTER"]
