"""
Settings → Voice: the install card's facts (PRD-293 §4.9, US-211)
=================================================================

The Voice section shows the workspace's own Auto Live switch to everyone who may open it, and the
install's switch as one true or false (``GET /api/voice/live-status``'s ``platform_enabled``). The
operator gets one more card, "For the whole install": the install's switch, the provider's API key,
its webhook signing key and the agent id. This module builds that card, and only the operator's
answer carries it.

For each of the provider's secrets the card says whether it is set, when, and the name of the person
who set it (``system_settings.set_at`` and ``set_by``, PRD-293 §4.6); never its value (§4.7). The
agent id is not a secret: its value is shown. A row nobody seeded reads as not set.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional

from modules.voice import live_settings

# The provider's two secrets: their values never leave the server.
SECRET_KEYS = (live_settings.KEY_RETELL_API_KEY, live_settings.KEY_RETELL_WEBHOOK_SECRET)
# Every row the card reads, all in the ``voice`` category.
CARD_KEYS = (live_settings.KEY_LIVE_ENABLED, *SECRET_KEYS, live_settings.KEY_RETELL_AGENT_ID)


def _card_rows(db: Any) -> Dict[str, Any]:
    """The install's ``voice`` rows the card reads, by key (a missing row is absent)."""
    from core.models.system_settings import SystemSetting

    rows = (
        db.query(SystemSetting)
        .filter(
            SystemSetting.category == live_settings.VOICE_SETTINGS_CATEGORY,
            SystemSetting.key.in_(CARD_KEYS),
        )
        .all()
    )
    return {row.key: row for row in rows}


def _setter_names(db: Any, rows: Iterable[Any]) -> Mapping[int, str]:
    """The names of the people who last set ``rows``, read for all of them at once."""
    from services.rooms.roster import names_of

    names, _ = names_of(db, [row.set_by for row in rows if getattr(row, "set_by", None) is not None], [])
    return names


def _when_and_who(row: Optional[Any], names: Mapping[int, str]) -> Dict[str, Optional[str]]:
    """When a person last set ``row`` (ISO 8601) and their name; both null when nobody did."""
    set_at = getattr(row, "set_at", None)
    set_by = getattr(row, "set_by", None)
    return {
        "set_at": set_at.isoformat() if set_at is not None else None,
        "set_by_name": names.get(set_by) if set_by is not None else None,
    }


def _held(row: Optional[Any]) -> str:
    """The row's value, trimmed; empty when there is no row or no value. Read here, never answered for a secret."""
    return str(getattr(row, "value", None) or "").strip()


def install_card(db: Any, *, live_enabled: bool, armed: bool) -> Dict[str, Any]:
    """The operator's "For the whole install" card for Settings → Voice.

    ``live_enabled`` and ``armed`` are the facts the status read already holds (the install's switch, and
    whether all three provider values are present). Shape::

        {"armed": bool,
         "live_enabled": {"on": bool, "set_at": str|None, "set_by_name": str|None},
         "retell_api_key": {"is_set": bool, "set_at": ..., "set_by_name": ...},
         "retell_webhook_secret": {"is_set": bool, "set_at": ..., "set_by_name": ...},
         "retell_agent_id": {"value": str|None, "is_set": bool, "set_at": ..., "set_by_name": ...}}
    """
    rows = _card_rows(db)
    names = _setter_names(db, rows.values())
    agent_row = rows.get(live_settings.KEY_RETELL_AGENT_ID)
    agent_id = _held(agent_row)
    secrets = {
        key: {"is_set": bool(_held(rows.get(key))), **_when_and_who(rows.get(key), names)}
        for key in SECRET_KEYS
    }
    return {
        "armed": armed,
        live_settings.KEY_LIVE_ENABLED: {
            "on": live_enabled,
            **_when_and_who(rows.get(live_settings.KEY_LIVE_ENABLED), names),
        },
        **secrets,
        live_settings.KEY_RETELL_AGENT_ID: {
            "value": agent_id or None,
            "is_set": bool(agent_id),
            **_when_and_who(agent_row, names),
        },
    }
