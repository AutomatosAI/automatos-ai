"""PRD-293 §4.3 (US-305): the address of a Settings section, as the server writes it.

Settings has one address per section, ``/settings/<section>`` (§4.1), the same ids as the web
app's ``frontend/lib/settings/sections.ts`` (``SettingsSectionId``, ``settingsSectionHref``).
Every address the server writes from now on into an answer, a notice, an email or a prompt (a
readiness fix, Stripe's return address, a plan's purchase path) is built here. An address written
before in the old ``/settings?tab=<name>`` form keeps working: the web app redirects it to its
section with its other parameters and its anchor.
"""
from __future__ import annotations

from typing import FrozenSet, Mapping, Optional, Tuple
from urllib.parse import urlencode

SETTINGS_HREF = "/settings"

SECTION_PHONES_DEVICES = "phones-devices"
SECTION_AUTO = "auto"
SECTION_MODELS = "models"
SECTION_BILLING = "billing"
SECTION_CHANNELS = "channels"

# Every section of §4.1, by its address segment, in the list's order: the backend's one copy of the list
# (the settings register names its sections from it, ``core/settings_register/sections.py``).
SETTINGS_SECTION_IDS: Tuple[str, ...] = (
    "profile", "notifications", SECTION_PHONES_DEVICES, "theme", "look",
    SECTION_AUTO, SECTION_MODELS, "modules", "themes", "workspace-look", "limits", SECTION_BILLING,
    "move-workspace",
    SECTION_CHANNELS, "credentials", "voice", "socials",
    "api-keys", "webhooks", "widget",
    "prompts", "logging", "blocked-actions", "icons", "session-mode", "cloud-sync", "about",
)
SETTINGS_SECTIONS: FrozenSet[str] = frozenset(SETTINGS_SECTION_IDS)


def settings_section_href(section: str, params: Optional[Mapping[str, str]] = None,
                          anchor: Optional[str] = None) -> str:
    """``/settings/<section>``, with ``params`` as its query (values encoded) and ``anchor`` as its hash.

    Raises ``ValueError`` for a section §4.1 does not have, so a wrong address fails where it is written.
    """
    if section not in SETTINGS_SECTIONS:
        raise ValueError(f"Settings has no section {section!r}")
    query = f"?{urlencode(dict(params))}" if params else ""
    fragment = f"#{anchor}" if anchor else ""
    return f"{SETTINGS_HREF}/{section}{query}{fragment}"
