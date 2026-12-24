"""PRD-293 US-213 and US-208 (§4.1, §4.5, D20, D29, D33): two cheap reads for Settings' section list.

Routes (registered through ``RouterSpec("api.settings_overview")`` in ``router_manifest.py``):

================================  ==================================================================
``GET /api/settings/edition``     What this install's edition offers, so the web app asks the server
                                  instead of testing the edition in the browser. Every answer is
                                  ``editions.current()``'s (``edition_facts``).
``GET /api/settings/attention``   ``{"sections": [{"section", "word", "detail"}]}``: each Settings
                                  section the caller may see that holds something relied on that
                                  cannot work, with the short word drawn beside its name.
================================  ==================================================================

Who: any member of the workspace (``members:read``, every role). Neither answer carries a secret,
and the attention read looks at the caller's own workspace only.

**Which sections a caller sees** (§4.1, D29, D20; ``sections_for``): everyone sees the You group, and
Workspace and Connections (editors and viewers read them); Billing, Credentials and the Developer
group are for managers (owners and admins, ``workspace:manage``); the Platform group is for the
operator (``caller_is_admin``). Billing needs the ``billing`` capability; the Developer group needs an
edition several people share (``multi_person``: hosted and enterprise, D20); Session mode needs
``session_mode``; Cloud sync needs ``calls_cloud_sync``.

**What needs attention** (``attention_marks``) reuses what the code already checks, and nothing here
calls outside the install or calls a model:

* readiness (``services/readiness``): the workspace's held check while it is held, else one check of
  every item, run under the workspace's lock and held (``held_or_checked``, the readiness read's own
  path), so this read never starts more than one check of a workspace at a time and reuses the result.
  A finding that says a thing cannot work marks the section its fix opens: no model chosen (Auto,
  "No model"); Auto's model, memory or web search with no key (Models, "No key"); phone notifications
  not yet answered on an install that asks (Phones & devices, "Not set up"); the channel chosen for
  Auto's questions not connected (Channels, "Not connected"; none chosen is ready, since the questions
  stay in the app). An item that timed out or could not be read marks nothing and logs one warning
  naming it. The request holds no database connection while it waits for a check, and a held check
  past half its window is renewed after the answer is sent, so the next read finds one held.
* channels: a channel set up in this workspace that is not connected (its row is not ``active`` and
  no polling adapter runs it, as the channels list reads it) marks Channels, "Not connected". When the
  channel manager cannot be read there is no channel mark and a warning is logged; a channel whose
  adapter could not be asked about is not marked.

One entry per section, the first found. Plain ``def`` routes (AGENTS.md).
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, Header
from sqlalchemy import text
from sqlalchemy.orm import Session

from core import editions
from config import config as app_config
from core.auth.dependencies import RequestContext
from core.auth.roles import caller_is_admin
from core.auth.workspace_permission import require_workspace_permission, workspace_permission_granted
from core.database.database import get_db
from core.database.read_release import release_if_read_only
from modules.proactive.locale import request_locale
from services.readiness import items as readiness
from services.readiness import service as readiness_service
from services.readiness.items import Finding
from services.readiness.strings import say

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/settings", tags=["settings"])

# Every workspace role holds it. Module-level so a test can read the exact dependency.
MEMBER_PERMISSION = "members:read"
MANAGER_PERMISSION = "workspace:manage"
_MEMBER = require_workspace_permission(MEMBER_PERMISSION)

# --------------------------------------------------------------------------- the edition


def edition_facts() -> Dict[str, Any]:
    """What this install's edition offers, from ``editions.current()`` alone.

    ``developer`` is Webhooks and Widget, the Developer group's sections but API keys: the editions several
    people share (D20: hosted and enterprise, not local). API keys is on every edition (22 Dec 2026, the
    maintainer's decision): a self-hosted install's CLI, MCP client or product server signs in with a server key.
    ``profile_editable`` is false where the sign-in provider owns a person's profile (``sign_in``
    names it: ``clerk`` shows its account panel, ``oidc`` is the organisation's own).
    """
    capabilities = editions.current()
    return {
        "edition": editions.current_name(),
        "sign_in": capabilities.sign_in,
        "billing": capabilities.billing,
        "session_mode": capabilities.session_mode,
        "cloud_sync": capabilities.calls_cloud_sync,
        "profile_editable": capabilities.profile_editable,
        "multi_person": capabilities.multi_person,
        "developer": capabilities.multi_person,
        "image_profile": app_config.AUTOMATOS_IMAGE_PROFILE,
    }


# --------------------------------------------------------------------------- who sees which section

EVERYONE = "everyone"
MANAGER = "manager"
OPERATOR = "operator"


@dataclass(frozen=True)
class SectionRule:
    """Who may see a section (at least read it), and the fact of ``edition_facts`` it needs, if any."""

    reader: str
    needs: Optional[str] = None


_ALL = SectionRule(EVERYONE)
_MANAGERS = SectionRule(MANAGER)
_OPERATOR = SectionRule(OPERATOR)

# §4.1, in the list's order (the section ids of frontend/lib/settings/sections.ts).
SECTION_RULES: Mapping[str, SectionRule] = MappingProxyType({
    "profile": _ALL, "notifications": _ALL, "phones-devices": _ALL, "appearance": _ALL,
    "auto": _ALL, "models": _ALL, "modules": _ALL, "workspace-appearance": _ALL,
    "limits": _ALL,  # PRD-307: the workspace's own; the install's part of it is its operator's
    "billing": SectionRule(MANAGER, "billing"),
    "channels": _ALL, "credentials": _MANAGERS, "voice": _ALL, "socials": _ALL,
    "api-keys": _MANAGERS,
    "webhooks": SectionRule(MANAGER, "developer"),
    "widget": SectionRule(MANAGER, "developer"),
    "prompts": _OPERATOR, "logging": _OPERATOR, "blocked-actions": _OPERATOR,
    "icons": _OPERATOR,
    "session-mode": SectionRule(OPERATOR, "session_mode"),
    "cloud-sync": SectionRule(OPERATOR, "cloud_sync"),
    "about": _OPERATOR,
})


def sections_for(facts: Mapping[str, Any], *, manager: bool, operator: bool) -> FrozenSet[str]:
    """The sections a caller sees: their audience holds them and the edition has them."""
    holds = {EVERYONE: True, MANAGER: manager, OPERATOR: operator}
    return frozenset(
        section for section, rule in SECTION_RULES.items()
        if holds[rule.reader] and (rule.needs is None or facts[rule.needs] is True)
    )


# --------------------------------------------------------------------------- what needs attention

AUTO_SECTION = "auto"
MODELS_SECTION = "models"
DEVICES_SECTION = "phones-devices"
CHANNELS_SECTION = "channels"

WORD_NO_MODEL = "No model"
WORD_NO_KEY = "No key"
WORD_NOT_SET_UP = "Not set up"
WORD_NOT_CONNECTED = "Not connected"
CHANNELS_DETAIL = "Set up and not connected: {platforms}."
PLATFORM_SEPARATOR = ", "

# A readiness finding that says a thing cannot work: the section its fix opens, and the word.
READINESS_MARKS: Mapping[str, Tuple[str, str]] = MappingProxyType({
    readiness.MODEL_UNSET: (AUTO_SECTION, WORD_NO_MODEL),
    readiness.MODEL_NO_KEY: (MODELS_SECTION, WORD_NO_KEY),
    readiness.EMBEDDINGS_NONE: (MODELS_SECTION, WORD_NO_KEY),
    readiness.SEARCH_NONE: (MODELS_SECTION, WORD_NO_KEY),
    readiness.PUSH_UNANSWERED: (DEVICES_SECTION, WORD_NOT_SET_UP),
    readiness.QUESTIONS_NOT_CONNECTED: (CHANNELS_SECTION, WORD_NOT_CONNECTED),
})
# The readiness items those findings come from.
ATTENTION_ITEMS: FrozenSet[str] = frozenset({
    readiness.MODEL_ROUTE, readiness.EMBEDDINGS, readiness.WEB_SEARCH, readiness.PUSH,
    readiness.QUESTIONS_CHANNEL,
})

CONNECTED_STATUS = "active"
_CHANNELS_SQL = text(
    "SELECT id, platform, status FROM channel_connections WHERE workspace_id = :ws_id ORDER BY platform"
)


@dataclass(frozen=True)
class Mark:
    """One section that holds something relied on that cannot work."""

    section: str
    word: str
    detail: str


def _was_checked(result: Any) -> bool:
    """False, with one warning naming the item, for an item that timed out or could not be read."""
    finding = result.finding
    if finding.state != readiness.NOT_CHECKED and finding.detail != readiness.UNREADABLE:
        return True
    logger.warning("settings attention: the readiness item %s could not be checked (%s)",
                   result.item.id, finding.detail)
    return False


def readiness_findings(workspace_id: UUID) -> Tuple[Finding, ...]:
    """The findings of ``ATTENTION_ITEMS`` that were checked, from the readiness read's own path
    (``held_or_checked``): the held check while it is held, else one check of every item, run under the
    workspace's lock and held, so reads at the same time wait for it and later ones reuse it."""
    checked = readiness_service.held_or_checked(workspace_id)
    return tuple(result.finding for result in checked.results
                 if result.item.id in ATTENTION_ITEMS and _was_checked(result))


RunningReader = Callable[[str], Optional[bool]]


def _channel_running() -> Optional[RunningReader]:
    """Whether a channel's polling adapter runs on any worker, as the channels list reads it: None when
    the channel manager cannot be read, and None for a channel whose answer could not be read."""
    try:
        from channels.manager import get_channel_manager

        manager = get_channel_manager()
    except Exception:  # noqa: BLE001 — logged; the channel mark is skipped, never guessed
        logger.warning("settings attention: the channel manager could not be read; no channel mark",
                       exc_info=True)
        return None

    def running(channel_id: str) -> Optional[bool]:
        try:
            return bool(manager.is_running(channel_id))
        except Exception:  # noqa: BLE001 — logged; this channel is not marked on a guess
            logger.warning("settings attention: whether channel %s runs could not be read", channel_id,
                           exc_info=True)
            return None

    return running


def unconnected_platforms(db: Session, workspace_id: UUID) -> Tuple[str, ...]:
    """The platforms of this workspace's channels that are set up and known not to be connected, each once.
    A channel whose polling adapter may be running, as far as anyone could read, is never counted."""
    rows = db.execute(_CHANNELS_SQL, {"ws_id": str(workspace_id)}).fetchall()
    waiting = [row for row in rows if row.status != CONNECTED_STATUS]
    if not waiting:
        return ()
    running = _channel_running()
    if running is None:
        return ()
    return tuple(sorted({row.platform for row in waiting if running(str(row.id)) is False}))


_OPTIONAL_SETUP_MARKS = frozenset({readiness.SEARCH_NONE, readiness.PUSH_UNANSWERED})


def _readiness_marks(workspace_id: UUID, locale: str) -> Tuple[Mark, ...]:
    suppress = frozenset() if editions.current().optional_setup_in_attention else _OPTIONAL_SETUP_MARKS
    return tuple(
        Mark(*READINESS_MARKS[finding.detail], detail=say(locale, finding.detail))
        for finding in readiness_findings(workspace_id)
        if finding.state == readiness.NEEDS_SETUP
        and finding.detail in READINESS_MARKS
        and finding.detail not in suppress
    )


def _channel_marks(db: Session, workspace_id: UUID) -> Tuple[Mark, ...]:
    platforms = unconnected_platforms(db, workspace_id)
    if not platforms:
        return ()
    detail = CHANNELS_DETAIL.format(platforms=PLATFORM_SEPARATOR.join(platforms))
    return (Mark(CHANNELS_SECTION, WORD_NOT_CONNECTED, detail),)


def first_per_section(marks: Sequence[Mark]) -> Tuple[Mark, ...]:
    """One mark per section, the first found, in the order found."""
    seen: Dict[str, Mark] = {}
    for mark in marks:
        seen.setdefault(mark.section, mark)
    return tuple(seen.values())


def attention_marks(db: Session, workspace_id: UUID, locale: str) -> Tuple[Mark, ...]:
    """Every section of this workspace that holds something relied on that cannot work."""
    return first_per_section(_readiness_marks(workspace_id, locale) + _channel_marks(db, workspace_id))


# --------------------------------------------------------------------------- the routes


@router.get("/edition")
def get_edition(_ctx: RequestContext = Depends(_MEMBER)) -> Dict[str, Any]:
    """What this install's edition offers (``edition_facts``)."""
    return edition_facts()


@router.get("/attention")
def get_attention(
    background: BackgroundTasks,
    accept_language: Optional[str] = Header(None),
    ctx: RequestContext = Depends(_MEMBER),
    db: Session = Depends(get_db),
) -> Dict[str, List[Dict[str, str]]]:
    """The sections the caller sees that need attention, each with its word; none outside their sight."""
    if ctx.workspace_id is None:
        return {"sections": []}
    visible = sections_for(
        edition_facts(),
        manager=workspace_permission_granted(db, ctx, MANAGER_PERMISSION),
        operator=caller_is_admin(ctx.user),
    )
    release_if_read_only(db)  # a check can take seconds, on sessions of its own
    marks = attention_marks(db, ctx.workspace_id, request_locale(accept_language))
    if readiness_service.renewal_due(ctx.workspace_id):
        release_if_read_only(db)  # the request's session stays open until its background work is done
        background.add_task(readiness_service.renew, ctx.workspace_id)
    return {"sections": [asdict(mark) for mark in marks if mark.section in visible]}


__all__ = ["edition_facts", "router", "sections_for"]
