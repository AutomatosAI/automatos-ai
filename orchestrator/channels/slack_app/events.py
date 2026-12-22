"""What one of Slack's event bodies asks for (PRD-314 §4.3), decided from the body alone.

Read only after its signature passed. A message counts when a person wrote it to the bot: a mention
(``app_mention``) or a direct message (``message`` with ``channel_type`` ``im``). The bot's own messages,
other bots', edits, deletions and joins do not. ``app_uninstalled`` and ``tokens_revoked`` say the app was
removed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

ADDRESS_CHECK = "url_verification"
MENTION = "app_mention"
MESSAGE = "message"
DIRECT = "im"
APP_UNINSTALLED = "app_uninstalled"
TOKENS_REVOKED = "tokens_revoked"
# A message subtype a person's own words arrive with; every other is an edit, a deletion, a join or a bot.
_PERSON_SUBTYPES = frozenset({None, "", "file_share"})
_SLACKBOT = "USLACKBOT"
# What the queued job keeps of the envelope: never Slack's deprecated verification token.
_KEPT_KEYS = ("type", "team_id", "api_app_id", "event_id", "event_time")


@dataclass(frozen=True)
class SlackEvent:
    """One event callback: which install it is for, and the event itself."""

    team_id: str
    app_id: str
    event_id: str
    event_time: float
    event: Mapping[str, Any]
    body: Mapping[str, Any]

    @property
    def kind(self) -> str:
        return str(self.event.get("type") or "")


def _installed_team(body: Mapping[str, Any]) -> str:
    """The team whose install the event is for. In a channel shared between companies ``team_id`` may be the
    other company's, so the authorization Slack names comes first."""
    authorizations = body.get("authorizations")
    first = authorizations[0] if isinstance(authorizations, list) and authorizations else None
    named = first.get("team_id") if isinstance(first, Mapping) else None
    return str(named or body.get("context_team_id") or body.get("team_id") or "")


def _seconds(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def read_event(body: Mapping[str, Any]) -> Optional[SlackEvent]:
    """The event in an ``event_callback`` body; None for anything else, or one with no team or id."""
    event = body.get("event")
    if body.get("type") != "event_callback" or not isinstance(event, Mapping):
        return None
    team_id, event_id = _installed_team(body), str(body.get("event_id") or "")
    if not team_id or not event_id:
        return None
    return SlackEvent(team_id=team_id, app_id=str(body.get("api_app_id") or ""), event_id=event_id,
                      event_time=_seconds(body.get("event_time")), event=event, body=body)


def removes_the_app(event: SlackEvent) -> bool:
    """Whether the event says the bot's token no longer works. ``tokens_revoked`` may name only a person's
    token, which this app does not use."""
    if event.kind == APP_UNINSTALLED:
        return True
    tokens = event.event.get("tokens")
    return event.kind == TOKENS_REVOKED and isinstance(tokens, Mapping) and bool(tokens.get("bot"))


def _to_the_bot(event: Mapping[str, Any]) -> bool:
    kind = event.get("type")
    return kind == MENTION or (kind == MESSAGE and event.get("channel_type") == DIRECT)


def is_from_a_person(event: Mapping[str, Any], bot_user_id: Optional[str]) -> bool:
    """Whether a person wrote this to the bot."""
    author = event.get("user")
    if not _to_the_bot(event) or event.get("bot_id") or event.get("bot_profile"):
        return False
    if event.get("subtype") not in _PERSON_SUBTYPES or not event.get("channel"):
        return False
    return bool(author) and author not in (bot_user_id, _SLACKBOT)


def job_body(event: SlackEvent, bot_user_id: Optional[str]) -> Dict[str, Any]:
    """The body the work runs on: the envelope's own keys and the event, without the bot's leading mention
    when words follow it."""
    text = str(event.event.get("text") or "")
    mention = f"<@{bot_user_id}>"
    words = text.strip().removeprefix(mention).strip() if bot_user_id else text
    kept = {key: event.body[key] for key in _KEPT_KEYS if key in event.body}
    return {**kept, "event": {**event.event, "text": words or text}}


__all__ = ["ADDRESS_CHECK", "SlackEvent", "is_from_a_person", "job_body", "read_event", "removes_the_app"]
