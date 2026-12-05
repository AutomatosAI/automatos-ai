"""PRD-293 §4.8: install-wide rows their own Alembic revisions seed, not ``seed_system_settings``.

Voice (``prd207_voice_live``), Socials and the Composio deny list (``prd251_socials``,
``prd251_wave1``). Their entries carry no ``seed``: the revisions stay the one place that writes
them. The two Socials allowlists have no screen and sit in Socials' Advanced card (D30). A JSON
list's default is the list its revision seeds, so the entry names none.
"""
from __future__ import annotations

from core.settings_register.entry import OPERATOR, SettingEntry

_VOICE_SETTINGS = "orchestrator/modules/voice/live_settings.py"

_VOICE = (
    SettingEntry(
        category="voice", key="live_enabled", section="voice", label="Auto Live on this install",
        changed_by=OPERATOR, readers=(_VOICE_SETTINGS,), default="false",
    ),
    SettingEntry(
        category="voice", key="retell_api_key", section="voice", label="Voice provider's key",
        changed_by=OPERATOR, readers=(_VOICE_SETTINGS,), secret=True,
    ),
    SettingEntry(
        category="voice", key="retell_webhook_secret", section="voice", label="Voice provider's webhook secret",
        changed_by=OPERATOR, readers=(_VOICE_SETTINGS,), secret=True,
    ),
    SettingEntry(
        category="voice", key="retell_agent_id", section="voice", label="Voice provider's agent id",
        changed_by=OPERATOR, readers=(_VOICE_SETTINGS,), default="",
    ),
)

_SOCIALS = (
    SettingEntry(
        category="socials", key="enabled", section="socials", label="Socials on this install",
        changed_by=OPERATOR, readers=("orchestrator/modules/socials/settings.py",), default="true",
    ),
    SettingEntry(
        category="socials", key="media_actions", section="socials", label="Media actions Socials may call",
        changed_by=OPERATOR, readers=("orchestrator/modules/socials/capabilities.py",), advanced=True,
    ),
    SettingEntry(
        category="socials", key="post_actions", section="socials", label="Actions that publish a post",
        changed_by=OPERATOR, readers=("orchestrator/core/composio/post_gate.py",), advanced=True,
    ),
)

_BLOCKED_ACTIONS = SettingEntry(
    category="composio", key="denied_actions", section="blocked-actions", label="Blocked actions",
    changed_by=OPERATOR, readers=("orchestrator/core/composio/deny_list.py",),
)

INSTALL_ROW_ENTRIES: tuple[SettingEntry, ...] = (*_VOICE, *_SOCIALS, _BLOCKED_ACTIONS)

__all__ = ["INSTALL_ROW_ENTRIES"]
