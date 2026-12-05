"""PRD-293 §4.8: install-wide rows their own Alembic revisions seed, not ``seed_system_settings``.

Voice (``prd207_voice_live``), Socials and the Composio deny list (``prd251_socials``,
``prd251_wave1``). Their entries carry no ``seed``: the revisions stay the one place that writes
them. The two Socials allowlists have no screen and sit in Socials' Advanced card (D30). A JSON
list's default is the list its revision seeds, so the entry names none.

``REVISION_ROW_FIELDS`` holds the type each revision gives its row (none gives a validation rule),
which ``shape.py`` reads for these entries as it reads ``seed`` for the others.

The deny list's key and the post list's key are the constants of the two modules that read them
(``core/composio/deny_list.py``, ``core/composio/post_gate.py``): each name is written in one place, and
the tests that hold each list to one reader stay as they are.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping, Tuple

from core.composio.deny_list import KEY_DENIED_ACTIONS
from core.composio.post_gate import KEY_POST_ACTIONS
from core.settings_register.entry import OPERATOR, SettingEntry

_VOICE_SETTINGS = "orchestrator/modules/voice/live_settings.py"

_VOICE = (
    SettingEntry(
        category="voice", key="live_enabled", section="voice", label="Auto Live on this install",
        changed_by=OPERATOR, readers=(_VOICE_SETTINGS,), default="false",
        help="Talking to Auto by voice for the whole install; each workspace also has its own switch.",
    ),
    SettingEntry(
        category="voice", key="retell_api_key", section="voice", label="Voice provider's key",
        changed_by=OPERATOR, readers=(_VOICE_SETTINGS,), secret=True,
        help="The voice provider's API key.",
    ),
    SettingEntry(
        category="voice", key="retell_webhook_secret", section="voice", label="Voice provider's webhook secret",
        changed_by=OPERATOR, readers=(_VOICE_SETTINGS,), secret=True,
        help="The secret the voice provider signs its calls to this install with.",
    ),
    SettingEntry(
        category="voice", key="retell_agent_id", section="voice", label="Voice provider's agent id",
        changed_by=OPERATOR, readers=(_VOICE_SETTINGS,), default="",
        help="The voice provider's agent that answers Auto Live calls.",
    ),
)

_SOCIALS = (
    SettingEntry(
        category="socials", key="enabled", section="socials", label="Socials on this install",
        changed_by=OPERATOR, readers=("orchestrator/modules/socials/settings.py",), default="true",
        help="Socials for the whole install; each workspace also has its own switch.",
    ),
    SettingEntry(
        category="socials", key="media_actions", section="socials", label="Media actions Socials may call",
        changed_by=OPERATOR, readers=("orchestrator/modules/socials/capabilities.py",), advanced=True,
        help="Which actions of each connected media tool Socials may call, as a JSON object by tool.",
    ),
    SettingEntry(
        category="socials", key=KEY_POST_ACTIONS, section="socials", label="Actions that publish a post",
        changed_by=OPERATOR, readers=("orchestrator/core/composio/post_gate.py",), advanced=True,
        help="Actions that publish a post: with Socials on, an agent drafts the post for a person to approve "
             "instead of calling them.",
    ),
)

_BLOCKED_ACTIONS = SettingEntry(
    category="composio", key=KEY_DENIED_ACTIONS, section="blocked-actions", label="Blocked actions",
    changed_by=OPERATOR, readers=("orchestrator/core/composio/deny_list.py",),
    help="Actions no agent may run in any workspace.",
)

INSTALL_ROW_ENTRIES: tuple[SettingEntry, ...] = (*_VOICE, *_SOCIALS, _BLOCKED_ACTIONS)


def _typed(value_type: str) -> Mapping[str, Any]:
    return MappingProxyType({"value_type": value_type})


REVISION_ROW_FIELDS: Mapping[Tuple[str, str], Mapping[str, Any]] = MappingProxyType({
    ("voice", "live_enabled"): _typed("boolean"),
    ("voice", "retell_api_key"): _typed("string"),
    ("voice", "retell_webhook_secret"): _typed("string"),
    ("voice", "retell_agent_id"): _typed("string"),
    ("socials", "enabled"): _typed("boolean"),
    ("socials", "media_actions"): _typed("json"),
    ("socials", KEY_POST_ACTIONS): _typed("json"),
    ("composio", KEY_DENIED_ACTIONS): _typed("json"),
})

__all__ = ["INSTALL_ROW_ENTRIES", "REVISION_ROW_FIELDS"]
