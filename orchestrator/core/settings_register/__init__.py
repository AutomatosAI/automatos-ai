"""PRD-293 §4.8 (US-306): the settings register, one entry for every setting.

The seed list became the register: ``core/seeds/seed_system_settings.py`` seeds the entries that
carry ``seed`` and nothing else, so an install-wide setting cannot be seeded without an entry.
``scripts/dump_settings_register.py`` writes it to ``reports/settings-register.json`` for the web
app's search and its own checks.

The entries are split by Settings section over the modules beside this one. To add a setting: add
its entry to the module of its section (with ``seed`` when the seed should create its row), name
the files that read it, write its one sentence of ``help``, and regenerate the dump.
"""
from __future__ import annotations

from typing import Optional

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

_BY_PLACE: dict[tuple[str, str], SettingEntry] = {(entry.category, entry.key): entry for entry in REGISTER}


def entry_for(category: str, key: str) -> Optional[SettingEntry]:
    """The register's entry for ``category`` and ``key``, or None when the register has none."""
    return _BY_PLACE.get((category, key))


def entries_in(section: str) -> tuple[SettingEntry, ...]:
    """The entries a Settings section draws, in register order."""
    return tuple(entry for entry in REGISTER if entry.section == section)


__all__ = ["REGISTER", "SettingEntry", "entries_in", "entry_for"]
