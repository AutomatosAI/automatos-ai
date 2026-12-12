"""PRD-293 §4.1: the 26 Settings section ids a register entry may name.

The backend's one copy of the list is ``core/settings_links.SETTINGS_SECTION_IDS`` (the addresses the server
writes); the web app's is ``SETTINGS_SECTION_IDS`` in ``frontend/lib/settings/sections.ts``, in the same order.
Every register entry names one of these; the register's tests hold it to this list.
"""
from __future__ import annotations

from core.settings_links import SETTINGS_SECTION_IDS

SECTION_IDS: tuple[str, ...] = SETTINGS_SECTION_IDS

__all__ = ["SECTION_IDS"]
