"""PRD-293 §4.1: the 24 Settings section ids, the backend's one copy of the list.

The web app's list is ``SETTINGS_SECTION_IDS`` in ``frontend/lib/settings/sections.ts``, in the same
order. Every register entry names one of these; the register's tests hold it to this list.
"""
from __future__ import annotations

SECTION_IDS: tuple[str, ...] = (
    "profile", "notifications", "phones-devices", "theme",
    "auto", "models", "modules", "themes", "billing",
    "channels", "credentials", "voice", "socials",
    "api-keys", "webhooks", "widget",
    "prompts", "limits", "logging", "blocked-actions", "icons", "session-mode", "cloud-sync", "about",
)

__all__ = ["SECTION_IDS"]
