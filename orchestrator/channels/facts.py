"""What Settings → Channels shows of each channel (PRD-293 US-209, US-210).

``GET /api/channels`` answers each fact from where it already lives: one read of the workspace's rows and,
when there are rows, one read of its notification settings and one of its settings. Nothing here calls a
platform.

* ``connected_as``: the account named by the verify metadata the driver stored on the row
  (``ChannelDriver.account_of``). None where the platform names none (the Webhook URL channel) or before a
  verify passed.
* ``state``: ``connected`` (the row is active, or its poller runs on any worker), ``error`` or
  ``not_connected``. ``last_error`` is the row's error text with nothing secret left in it (``clean_error``).
* When it was connected (``created_at``), its last message (``last_activity_at``) and its connection mode
  (``mode``) are the row's own columns.
* ``last_test``: the outcome and time of the last Test (``last_test_ok``, ``last_test_at``); None until one ran.
* ``used_by``: Auto's questions, which go to the first channel of the platform the workspace's settings
  send them to, resolved as the readiness item resolves it (``services.readiness.questions_channel``), so
  the list and "What Auto needs" never disagree; the notification events delivered through it (the
  dispatcher hands a platform's notices to the workspace's first channel of that platform,
  ``channels.sender._load_connection``); and its default agent, when that agent is the workspace's own.
* ``set_at`` and ``set_by_name``: when a person last set the channel's credentials, and that person's name.
  :func:`credential_set_values` is the one rule for when a write records them: only a change to a
  credential (any config value but ``trigger_mode``) does.

Every time is answered in UTC with its offset written out. The naive columns (``created_at``,
``last_activity_at``) hold UTC: ``record_channel_activity`` writes ``utcnow`` and the server's sessions run
in UTC.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import timezone
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Tuple

from sqlalchemy import text

from channels.drivers import UnknownPlatform, get_driver
from channels.slack_app.tokens import is_shared_app, waits_for_add_to_slack
from core.models.secret_set import secret_set_values
from core.monitoring.request_log_guard import REDACTED, without_paths
from services.ingress_gate import trigger_mode_of
from services.readiness.questions_channel import question_platform, workspace_settings

logger = logging.getLogger(__name__)

ACTIVE = "active"            # the row's status while the channel works
ERROR = "error"              # the row's status after a failed verify
DEFAULT_MODE = "webhook"     # the row's mode when none is stored (the column's default)
STATE_CONNECTED = "connected"
STATE_ERROR = "error"
STATE_NOT_CONNECTED = "not_connected"

USE_AUTO_QUESTIONS = "auto_questions"
USE_NOTIFICATIONS = "notifications"
USE_AGENT = "agent"
CHANNEL_DESTINATION = "channel"     # a notification setting that names one channel
TRIGGER_MODE_KEY = "trigger_mode"   # the one config key that is not a credential (services.ingress_gate)
SECRET_MIN_CHARS = 6                # a shorter config value is not looked for in an error's text

# A token shaped like a platform's, wherever it sits in a text, and what replaces it.
_TOKEN_PATTERNS = (
    (re.compile(r"\d{5,}:[A-Za-z0-9_-]{20,}"), REDACTED),                       # a Telegram bot token
    (re.compile(r"\bxox[a-z]-[A-Za-z0-9-]+", re.IGNORECASE), REDACTED),         # a Slack token
    (re.compile(r"(\bBearer\s+)\S+", re.IGNORECASE), r"\g<1>" + REDACTED),      # an Authorization header
)

LIST_CHANNELS = text("""
    SELECT c.id, c.platform, c.status, c.mode, c.webhook_url, c.last_verified, c.last_error,
           c.metadata, c.config, c.default_agent_id, c.message_count, c.last_activity_at, c.created_at,
           c.last_test_at, c.last_test_ok, c.set_at,
           a.name AS default_agent_name,
           COALESCE(NULLIF(u.name, ''), u.username) AS set_by_name,
           c.id = (
               SELECT f.id FROM channel_connections f
               WHERE f.workspace_id = c.workspace_id AND f.platform = c.platform
               ORDER BY f.created_at ASC LIMIT 1
           ) AS first_of_platform
    FROM channel_connections c
    LEFT JOIN agents a ON a.id = c.default_agent_id AND a.workspace_id = c.workspace_id
    LEFT JOIN users u ON u.id = c.set_by
    WHERE c.workspace_id = :ws_id
    ORDER BY c.created_at DESC
""")
_CHANNEL_STATUSES = text("SELECT id, platform, status FROM channel_connections WHERE workspace_id = :ws_id")
# A database ``create_all`` built has no notification settings table (it has no model): nothing is notified.
_PREFERENCES_PRESENT = text("SELECT to_regclass('notification_preferences') IS NOT NULL")
_NOTIFIED = text("""
    SELECT DISTINCT p.event_type, p.destination, c.platform AS channel_platform
    FROM notification_preferences p
    LEFT JOIN channel_connections c ON c.id = p.channel_connection_id AND c.workspace_id = p.workspace_id
    WHERE p.workspace_id = :ws_id AND p.enabled
""")


def _mapping(value: Any) -> Mapping[str, Any]:
    """A JSON column's value as a mapping: an older row may hold JSON text; anything else is empty."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def credentials_of(config: Any) -> Dict[str, Any]:
    """The channel's credentials: every config value but ``trigger_mode``, which is no credential."""
    return {key: value for key, value in _mapping(config).items() if key != TRIGGER_MODE_KEY}


def credential_set_values(stored: Any, written: Any, user_pk: Optional[int]) -> Dict[str, Any]:
    """The ``set_at`` and ``set_by`` a channel's config write records (PRD-293 US-210), for every writer
    (``PUT /api/channels/{id}`` and Auto's channel tool): none at all when the write changes no credential;
    else now and ``user_pk`` for a person, both cleared when no person is behind it."""
    if credentials_of(stored) == credentials_of(written):
        return {}
    return secret_set_values(user_pk)


def _credential_values(config: Any) -> List[str]:
    """The channel's credential values worth looking for in a text, longest first, so a value that holds
    another is replaced whole."""
    values = {value for value in credentials_of(config).values()
              if isinstance(value, str) and len(value) >= SECRET_MIN_CHARS}
    return sorted(values, key=len, reverse=True)


def clean_error(error: Optional[str], config: Any) -> Optional[str]:
    """``error`` with nothing secret left in it: each of the channel's credential values, any token shaped
    like a platform's, and every URL's path and query (Telegram's API address carries the bot's token, an
    inbound address the workspace's key). None for no error."""
    if not error:
        return None
    cleaned = str(error)
    for value in _credential_values(config):
        cleaned = cleaned.replace(value, REDACTED)
    for pattern, replacement in _TOKEN_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return without_paths(cleaned)


def state_of(status: Optional[str]) -> str:
    """The channel's state in words, from its status as the list reports it."""
    if status == ACTIVE:
        return STATE_CONNECTED
    if status == ERROR:
        return STATE_ERROR
    return STATE_NOT_CONNECTED


def connected_as(platform: str, metadata: Any) -> Optional[str]:
    """The account the channel is connected as, from its stored verify metadata; None for a platform with
    no driver or metadata that names no account."""
    try:
        driver = get_driver(platform)
    except UnknownPlatform:
        return None
    return driver.account_of(_mapping(metadata))


def status_reader() -> Callable[[Any], str]:
    """A row's status as the list reports it: ``active`` while its poller runs on any worker
    (``ChannelManager.is_running`` reads the set the polling worker publishes), else the row's own."""
    try:
        from channels.manager import get_channel_manager

        manager = get_channel_manager()
    except Exception:  # noqa: BLE001 — without a manager the rows' own status is the answer
        logger.exception("[channels] the channel manager could not be read; rows report their own status")
        return lambda row: row.status
    return lambda row: ACTIVE if manager.is_running(str(row.id)) else row.status


def connected_platforms(db: Any, workspace_id: Any, status_of: Callable[[Any], str]) -> FrozenSet[str]:
    """The platforms on which this workspace has a connected channel; none when there is no workspace."""
    if workspace_id is None:
        return frozenset()
    rows = db.execute(_CHANNEL_STATUSES, {"ws_id": str(workspace_id)}).fetchall()
    return frozenset(row.platform for row in rows if status_of(row) == ACTIVE)


def _notifying_platforms() -> FrozenSet[str]:
    """The platforms the notification dispatcher delivers to."""
    from core.services.notification_dispatcher import EXTERNAL_DESTINATIONS

    return EXTERNAL_DESTINATIONS


def notified_events(db: Any, workspace_id: Any) -> Mapping[str, Tuple[str, ...]]:
    """For each platform, the notification events this workspace's enabled settings deliver through it,
    whether a setting names the platform or one of its channels; sorted."""
    present = db.execute(_PREFERENCES_PRESENT).fetchone()
    if not present or not present[0]:
        return {}
    notifying = _notifying_platforms()
    found: Dict[str, set] = {}
    for row in db.execute(_NOTIFIED, {"ws_id": str(workspace_id)}).fetchall():
        platform = row.channel_platform if row.destination == CHANNEL_DESTINATION else row.destination
        if platform in notifying:
            found.setdefault(platform, set()).add(row.event_type)
    return {platform: tuple(sorted(events)) for platform, events in found.items()}


def used_by(row: Any, notified: Mapping[str, Tuple[str, ...]],
            questions_platform: Optional[str]) -> List[Dict[str, Any]]:
    """What uses the channel: Auto's questions (``questions_platform``, None while they stay in the app)
    and notifications go to the first channel of a platform; the default agent is named only when it is
    the workspace's own (the read joins on the workspace)."""
    first = bool(row.first_of_platform)
    uses: List[Dict[str, Any]] = []
    if first and questions_platform is not None and row.platform == questions_platform:
        uses.append({"use": USE_AUTO_QUESTIONS})
    if first and notified.get(row.platform):
        uses.append({"use": USE_NOTIFICATIONS, "events": list(notified[row.platform])})
    if row.default_agent_name:
        uses.append({"use": USE_AGENT, "agent_id": row.default_agent_id, "name": row.default_agent_name})
    return uses


def _iso(moment: Any) -> Optional[str]:
    """A time in UTC with its offset written out; a naive column's value is UTC already."""
    if not moment:
        return None
    utc = moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)
    return utc.isoformat()


def last_test_of(row: Any) -> Optional[Dict[str, Any]]:
    """The last Test's outcome and time; None until one ran."""
    if row.last_test_at is None:
        return None
    return {"ok": bool(row.last_test_ok), "at": _iso(row.last_test_at)}


def needs_reconnect(config: Any, status: str) -> bool:
    """Whether "Add to Slack" is what brings the channel back (PRD-314 §4.5): one of the shared app whose
    token is gone, because the app was removed in Slack, or no longer works."""
    return waits_for_add_to_slack(config) or (is_shared_app(config) and status == ERROR)


def channel_view(row: Any, status: str, address_shown: bool, notified: Mapping[str, Tuple[str, ...]],
                 questions_platform: Optional[str]) -> Dict[str, Any]:
    """One row of ``LIST_CHANNELS`` as ``GET /api/channels`` answers it. No credential leaves: of the
    config only ``trigger_mode`` (PRD-225 US-006), and the error text cleaned of every secret.
    ``shared_app``: connected with "Add to Slack"."""
    return {
        "id": str(row.id),
        "platform": row.platform,
        "status": status,
        "state": state_of(status),
        "connected_as": connected_as(row.platform, row.metadata),
        "mode": row.mode or DEFAULT_MODE,
        "webhook_url": row.webhook_url if address_shown else None,
        "last_verified": _iso(row.last_verified),
        "last_error": clean_error(row.last_error, row.config),
        "last_test": last_test_of(row),
        "metadata": row.metadata or {},
        "trigger_mode": trigger_mode_of(row.config),
        "default_agent_id": row.default_agent_id,
        "used_by": used_by(row, notified, questions_platform),
        "message_count": row.message_count or 0,
        "last_activity_at": _iso(row.last_activity_at),
        "created_at": _iso(row.created_at),
        "set_at": _iso(row.set_at),
        "set_by_name": row.set_by_name,
        "shared_app": is_shared_app(row.config),
        "reconnect": needs_reconnect(row.config, status),
    }


def list_channel_views(db: Any, workspace_id: Any, address_shown: bool) -> List[Dict[str, Any]]:
    """Every channel of this workspace, newest first, as ``GET /api/channels`` answers it."""
    rows = db.execute(LIST_CHANNELS, {"ws_id": str(workspace_id)}).fetchall()
    if not rows:
        return []
    status_of = status_reader()
    notified = notified_events(db, workspace_id)
    questions_platform = question_platform(workspace_settings(db, workspace_id))
    return [channel_view(row, status_of(row), address_shown, notified, questions_platform) for row in rows]


__all__ = [
    "STATE_CONNECTED", "STATE_ERROR", "STATE_NOT_CONNECTED", "USE_AGENT", "USE_AUTO_QUESTIONS",
    "USE_NOTIFICATIONS", "clean_error", "connected_as", "connected_platforms", "credential_set_values",
    "credentials_of", "list_channel_views", "status_reader",
]
