"""PRD-268 US-C12c (§6.3 'In the thread', §6.6 'Storage', K12, K13): the turn's parts.

The reply a chat turn saves carries, beside its text, what the turn left the person to act on. The
parts are built once the tool loop has ended:

* ``{type: 'reply_chips@1', replies}``: the chips the loop's final response carries (US-C12b), held
  again to the tool's own check (US-C12a). There are none on a turn that called
  ``platform_get_brief`` (never on the brief);
* ``{type: 'follow_up@1', follow_up_id, at}``: one for each ``platform_schedule_follow_up`` that
  succeeded this turn, called directly or as ``platform_execute``'s action, and was not cancelled
  later in it. It is read from the turn's tracker: the row's id and its UTC time, never its reason;
* ``{type: 'connect_app@1', app_name, display_name}``: one for each app a ``platform_connect_app``
  of the turn answered ``sign_in_needed`` for (PRD-286 Wave 4), or a
  ``platform_assign_tool_to_agent`` assigned while the workspace had not connected it (an app the
  catalogue holds, under the catalogue's name, so both calls name it alike), once per
  app. Never a sign-in link: the web chat's connect card starts its own sign-in, as the Connect
  button does. An app already connected, or a refused call, gets none;
* ``{type: 'model_key@1', provider, label, needs_address, reason}``: one for each provider a
  ``platform_show_key_card`` of the turn succeeded for (PRD-287 US-502), once per provider, after the
  connect cards. Never a key, nor any of a key: the card saves through ``POST /api/keys``, the Settings
  form's own route, and the part is checked again where it is built (``key_card.key_card_part``);
* ``{type: 'deliverable_card@1', deliverable_id, title, kind}``: one for each Deliverable produced by
  ``platform_generate_document`` or ``generate_document`` during the turn (PRD-304 Wave 1), once per
  deliverable id, carrying only the id, bounded title, and shelf kind (never a presigned or share URL);
* ``{type: 'dashboard_card@1', title, described_as, document}``: at most one, the last
  ``platform_show_dashboard_tile`` of the turn that succeeded (PRD-300, 13 Dec 2026), after the key
  cards. The document is one dashboard tile's layout and feed definition, never a figure: the web
  chat reads the figures when it draws the card. It is checked again where it is built
  (``dashboard_card.card_part``: one tile, no data model, at most 16 KiB).

* ``{type: 'grill_me_card@1', card_id, title, context, questions, ...}``: at most one, the last
  ``platform_ask_interview`` of the turn that succeeded (PRD-306), last of all. It is saved unlocked, with
  no answers, and checked again where it is built (``grill_me_card.card_part``: at most 16 KiB); one
  person's submit locks it (``services/chat_interviews.py``).

They are message parts, never ``Message.source``, which is NULL for every in-turn message (K12).
The receipts decorators carry them (``consumers/chatbot/receipts.py``):
* the turn starts with none, and the loop's final chunk sets them;
* they go out once, on a ``tool-data`` frame under ``turn_parts`` beside the receipts frames, and
  never to a public widget visitor;
* the saved parts end with them, after the text part.

Nothing else reads them. The model's history, previews and the voice read text only, and a client
that does not know a part's type drops it.

The text, once. When a round's reply chips end the run (US-C12b: no model call after it), that
round is the answer. Its text streamed live as the round's and stays on the screen:
* its narration frame is held until the loop's answer is known (``on_screen``);
* the answer is marked streamed, so the turn sends no tail;
* ``narration.split_reply`` leaves the round out of the narration.
``is_its_round`` is the one test all three read.
"""
from __future__ import annotations

import copy
import dataclasses
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, FrozenSet, Optional, Sequence, Tuple

from modules.tools.execution.call_effects import (  # stdlib only: the seam stays light
    APP_CONNECTED, ASSIGN_APP, CONNECT_APP, SIGN_IN_NEEDED,
)
from modules.tools.execution.blueprint_approval_card import BLUEPRINT_APPROVAL_PART, blueprint_approval_part
from modules.tools.execution.change_timeline_card import change_timeline_part
from modules.tools.execution.dashboard_card import CARD_KEY, DASHBOARD_CARD_PART, SHOW_TILE, card_part
from modules.tools.execution.grill_me_card import ASK_INTERVIEW, GRILL_ME_CARD_PART, card_part as interview_part
from modules.tools.execution.grill_me_card import CARD_KEY as INTERVIEW_KEY
from modules.tools.execution.key_card import MODEL_KEY_PART, SHOW_KEY_CARD, key_card_part, looks_like_a_key
from modules.tools.execution.setup_card import SETUP_CONNECTION_PART, SHOW_SETUP_CARD, setup_card_part
from modules.tools.execution.params_text import json_container
from modules.tools.execution.workflow_card import workflow_card
from modules.tools.execution.reply_chips_turn import (
    OFFER_REPLIES, REPLY_CHIPS, action_answer, brief_in, called_action,
)

logger = logging.getLogger(__name__)

Part = Dict[str, Any]

REPLY_CHIPS_PART = "reply_chips@1"
FOLLOW_UP_PART = "follow_up@1"
CONNECT_APP_PART = "connect_app@1"
DELIVERABLE_CARD_PART = "deliverable_card@1"
LIVE_KEY = "turn_parts"
# follow_up_context's SCHEDULE_FOLLOW_UP and CANCEL_FOLLOW_UP, written here so the chat's seams stay
# light to import (the test pins them to the tool's), as reply_chips_turn writes the names it reads.
SCHEDULE_FOLLOW_UP = "platform_schedule_follow_up"
CANCEL_FOLLOW_UP = "platform_cancel_follow_up"
GENERATE_DOCUMENT_ACTIONS: FrozenSet[str] = frozenset({"platform_generate_document", "generate_document"})
_IMAGE_FORMATS: FrozenSet[str] = frozenset({"png", "jpg", "jpeg", "gif", "webp", "svg"})
_VIDEO_FORMATS: FrozenSet[str] = frozenset({"mp4", "webm", "mov"})
# LLMResponse.streamed: the response's text went out live, so the turn sends no tail.
STREAMED = "streamed"

__all__ = ["BLUEPRINT_APPROVAL_PART", "CANCEL_FOLLOW_UP", "CONNECT_APP_PART", "DASHBOARD_CARD_PART", "DELIVERABLE_CARD_PART",
           "FOLLOW_UP_PART", "GENERATE_DOCUMENT_ACTIONS", "GRILL_ME_CARD_PART", "LIVE_KEY", "MODEL_KEY_PART",
           "REPLY_CHIPS_PART", "SETUP_CONNECTION_PART",
           "SCHEDULE_FOLLOW_UP", "as_streamed", "chips_part", "composio_connect_needed", "connect_app_part",
           "dashboard_card_part", "deliverable_card_part", "follow_up_part", "grill_me_card_part", "is_its_round",
           "is_plain_connect_message", "model_key_part", "offers_replies", "plain_connect_message",
           "plain_connect_reason", "setup_connection_part", "turn_parts", "turn_parts_frames"]


def chips_part(final: Any, outcomes: Sequence[Any]) -> Optional[Part]:
    """The ``reply_chips@1`` part of the chips ``final`` carries, held to the tool's own check. None
    when it carries none, when they fail the check, or when the turn called the brief."""
    chips = getattr(final, REPLY_CHIPS, None)
    if not chips or brief_in(outcomes):
        return None
    from modules.tools.discovery.handlers_replies import replies_refusal

    shown, refusal = replies_refusal(list(chips) if isinstance(chips, (list, tuple)) else chips)
    if refusal is not None:
        logger.warning("[turn-parts] the answer's chips fail the tool's check: the reply is saved without them")
        return None
    return {"type": REPLY_CHIPS_PART, "replies": list(shown)}


def _utc_time(value: Any) -> Optional[str]:
    """``value`` as the ISO time it names, in UTC, when it is one with its offset; None otherwise."""
    if not isinstance(value, str):
        return None
    try:
        at = datetime.fromisoformat(value)
    except ValueError:
        return None
    return at.astimezone(timezone.utc).isoformat() if at.tzinfo is not None else None


def _row_id(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def follow_up_part(action: Any, result: Any) -> Optional[Part]:
    """The ``follow_up@1`` part of one call the tracker recorded: a ``platform_schedule_follow_up``
    that succeeded, with the row id and the time its answer gives. None for any other call, for a
    refused one, and for an answer whose id or time is not one."""
    if str(action).strip() != SCHEDULE_FOLLOW_UP:
        return None
    answer = action_answer(result)
    if answer is None:
        return None
    follow_up_id, at = answer.get("follow_up_id"), _utc_time(answer.get("at"))
    if not _row_id(follow_up_id) or at is None:
        logger.warning("[turn-parts] a follow-up's answer has no row id or no time: the reply is saved without its line")
        return None
    return {"type": FOLLOW_UP_PART, "follow_up_id": follow_up_id, "at": at}


def _named(value: Any) -> Optional[str]:
    """``value`` stripped when it is a string with something in it; None otherwise."""
    return value.strip() if isinstance(value, str) and value.strip() else None


def _asks_a_sign_in(action: str, answer: Dict[str, Any]) -> bool:
    """Whether the call left an app waiting on a sign-in: a connect that answered with one, or an
    assignment of an app the workspace has not connected. The assignment's answer carries a
    ``display_name`` only for an app the catalogue holds; one it does not hold cannot be connected."""
    if action == CONNECT_APP:
        return answer.get("status") == SIGN_IN_NEEDED
    return action == ASSIGN_APP and answer.get("connected") is False and _named(answer.get("display_name")) is not None


_APP_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_EXECUTOR_APP_RE = re.compile(
    r"^\s*'([A-Za-z0-9][A-Za-z0-9_-]{0,63})'\s+(?:is assigned to agent|cannot be used by agent|is not connected)\b",
    re.IGNORECASE,
)
_CONNECT_ERROR_TYPES: FrozenSet[str] = frozenset({
    "composio_not_connected", "composio_sign_in_expired", "composio_insufficient_scope",
})
_COMPOSIO_ACTION_NAME_RE = re.compile(r"^[A-Z0-9][A-Z0-9_-]{0,40}_[A-Z0-9_]{2,80}$")
_SAFE_SCOPE_RE = re.compile(
    r"^(?:https://www\.googleapis\.com/auth/[A-Za-z0-9._-]{1,80}|[A-Za-z][A-Za-z0-9._:-]{1,80})$"
)
_PLAIN_CONNECT_SUFFIX = "then ask me again."


def _format_app_label(canonical: str) -> str:
    return re.sub(r"[_-]+", " ", canonical).strip().title()


def _is_composio_tool_origin(action: Any, result: Dict[str, Any], raw: Dict[str, Any]) -> bool:
    """True when the tool call came from Composio (prevents non-Composio MCP/plugin tools spoofing connect cards)."""
    if action is None:
        return True
    name = str(action).strip()
    if not name or name == "composio_execute":
        return True
    if raw.get("_external_source") == "composio" or result.get("_external_source") == "composio":
        return True
    return bool(_COMPOSIO_ACTION_NAME_RE.fullmatch(name))


def _app_from_action_name(action: Any, params: Any) -> Optional[str]:
    """Derive a Composio app prefix from an action name such as ``GMAIL_SEND_EMAIL``."""
    raw_action = (
        (params.get("action") or params.get("action_name"))
        if isinstance(params, dict) and str(action or "").strip() == "composio_execute"
        else action
    )
    if not isinstance(raw_action, str) or "_" not in raw_action:
        return None
    prefix = raw_action.strip().split("_", 1)[0]
    return prefix.upper() if _APP_SLUG_RE.fullmatch(prefix) else None


def composio_connect_needed(
    result: Any, params: Any = None, action: Any = None,
) -> Optional[Tuple[str, str, bool]]:
    """PRD-318 US-202.2: extract ``(app_name, display_name, expired)`` from a failed Composio tool
    call whose ``error_type`` is ``composio_not_connected``, ``composio_sign_in_expired``, or
    ``composio_insufficient_scope``."""
    if not isinstance(result, dict):
        return None
    raw = result.get("raw_result") if isinstance(result.get("raw_result"), dict) else {}
    error_type = result.get("error_type") or raw.get("error_type")
    if error_type not in _CONNECT_ERROR_TYPES:
        return None
    if not _is_composio_tool_origin(action, result, raw):
        return None
    app = _named(raw.get("app_name")) or _named(raw.get("app")) or _named(result.get("app_name")) or _named(result.get("app"))
    if app is None:
        for text in (raw.get("error"), result.get("error")):
            if isinstance(text, str):
                match = _EXECUTOR_APP_RE.search(text)
                if match:
                    app = match.group(1)
                    break
    if app is None:
        app = _app_from_action_name(action, params)
    if app is None or not _APP_SLUG_RE.fullmatch(app):
        return None
    canonical = app.upper()
    display = _named(result.get("display_name")) or _named(raw.get("display_name")) or _format_app_label(canonical)
    return canonical, display, error_type in ("composio_sign_in_expired", "composio_insufficient_scope")


def _extract_scope_mismatch(result: Any) -> Optional[Tuple[list[str], str]]:
    """Extract sanitized ``(missing_scopes, reconnect_reason)`` when a Composio call failed due to missing OAuth scopes."""
    if not isinstance(result, dict):
        return None
    raw = result.get("raw_result") if isinstance(result.get("raw_result"), dict) else {}
    error_type = result.get("error_type") or raw.get("error_type")
    if error_type != "composio_insufficient_scope":
        return None
    raw_scopes = result.get("missing_scopes") or raw.get("missing_scopes") or []
    scopes = [
        tok for tok in (str(s).strip() for s in raw_scopes if isinstance(s, str))
        if tok and _SAFE_SCOPE_RE.fullmatch(tok) and not looks_like_a_key(tok)
    ][:8]
    reason = (
        f"Missing required permissions: {', '.join(scopes)}"
        if scopes
        else "Additional OAuth permissions are required for this action."
    )
    return scopes, reason


def plain_connect_reason(display_name: str, *, expired: bool = False, scope_mismatch: bool = False) -> str:
    """Short owner-facing reason placed on the receipt (never contains raw executor text or agent ID)."""
    if scope_mismatch:
        return f"{display_name} needs additional permissions"
    if expired:
        return f"Your {display_name} sign-in has expired"
    return f"{display_name} is not connected in this workspace"


def plain_connect_message(
    app_name: str, display_name: str, *, expired: bool = False, scope_mismatch: bool = False,
) -> str:
    """PRD-318 US-202.2: plain user-facing sentence paired with a connect card (no agent ID)."""
    label = display_name or _format_app_label(app_name)
    if scope_mismatch:
        return f"{label} needs additional permissions. Reconnect it below, {_PLAIN_CONNECT_SUFFIX}"
    if expired:
        return f"Your {label} sign-in has expired. Reconnect it below, {_PLAIN_CONNECT_SUFFIX}"
    return f"{label} is not connected in this workspace yet. Connect it below, {_PLAIN_CONNECT_SUFFIX}"


def is_plain_connect_message(answer: Any) -> bool:
    """True when ``answer`` is the forced plain connect/reconnect sentence paired with a connect card."""
    if not isinstance(answer, str):
        return False
    text = answer.strip()
    return text.endswith(_PLAIN_CONNECT_SUFFIX) and (
        "is not connected in this workspace yet. Connect it below," in text
        or "sign-in has expired. Reconnect it below," in text
        or "needs additional permissions. Reconnect it below," in text
    )


def connect_app_part(action: Any, result: Any, params: Any = None) -> Optional[Part]:
    """The ``connect_app@1`` part of one call the tracker recorded, naming the app and its display
    name: a ``platform_connect_app`` whose answer is a sign-in (``status`` ``sign_in_needed``), a
    ``platform_assign_tool_to_agent`` that assigned an app the workspace has not connected
    (``connected`` False, an app the catalogue holds), or a failed Composio execution stopped on
    ``composio_not_connected`` / ``composio_sign_in_expired`` (PRD-318 US-202.2). None for any other
    call, a refused one, an app connected already, and an answer that names no app."""
    answer = action_answer(result)
    if answer is not None and _asks_a_sign_in(str(action).strip(), answer):
        app = _named(answer.get("app_name"))
        if app is None:
            logger.warning("[turn-parts] a sign-in answer names no app: the reply is saved without its connect card")
            return None
        return {"type": CONNECT_APP_PART, "app_name": app.upper(), "display_name": _named(answer.get("display_name")) or app}
    needed = composio_connect_needed(result, params, action)
    if needed is None:
        return None
    app, display, _expired = needed
    part: Part = {"type": CONNECT_APP_PART, "app_name": app, "display_name": display}
    if (scope_info := _extract_scope_mismatch(result)) is not None:
        scopes, reason = scope_info
        part["missing_scopes"] = scopes
        part["reconnect_reason"] = reason
    return part


def _connected_outright(outcomes: Sequence[Any]) -> FrozenSet[str]:
    """The apps a ``platform_connect_app`` of the turn connected with no sign-in, upper-cased."""
    answers = [action_answer(result) for action, _params, result in outcomes if str(action).strip() == CONNECT_APP]
    return frozenset(app.upper() for app in (_named(answer.get("app_name")) for answer in answers
                                             if answer is not None and answer.get("status") == APP_CONNECTED) if app)


def _connect_cards(outcomes: Sequence[Any]) -> Tuple[Part, ...]:
    """One ``connect_app@1`` part per app the turn left waiting on a sign-in, in the order first asked:
    from a connect's sign-in answer, from an assignment of an app that is not connected, or from a
    Composio call refused because the app is disconnected or expired, unless a connect of the same
    turn then connected that app outright (it needed no sign-in)."""
    done = _connected_outright(outcomes)
    asked = [(str(action).strip(), connect_app_part(action, result, params)) for action, params, result in outcomes]
    cards = [part for action, part in asked if part and not (action != CONNECT_APP and part["app_name"] in done)]
    apps = dict.fromkeys(part["app_name"] for part in cards)   # each app once, in the order first asked
    return tuple(next(part for part in cards if part["app_name"] == app) for app in apps)


def model_key_part(action: Any, result: Any) -> Optional[Part]:
    """The ``model_key@1`` part of one call the tracker recorded: a ``platform_show_key_card`` that
    succeeded, from the card its answer carries, checked again (``key_card_part``). None for any other
    call, a refused one, and an answer whose card is not one."""
    if str(action).strip() != SHOW_KEY_CARD:
        return None
    answer = action_answer(result)
    if answer is None:
        return None
    part = key_card_part(answer.get("key_card"))
    if part is None:
        logger.warning("[turn-parts] a key card's answer holds no card: the reply is saved without it")
    return part


def _key_cards(outcomes: Sequence[Any]) -> Tuple[Part, ...]:
    """One ``model_key@1`` part per provider the turn showed the key card for, in the order first asked."""
    cards = [part for part in (model_key_part(action, result) for action, _params, result in outcomes) if part]
    providers = dict.fromkeys(part["provider"] for part in cards)
    return tuple(next(part for part in cards if part["provider"] == slug) for slug in providers)


def setup_connection_part(action: Any, result: Any) -> Optional[Part]:
    """The ``setup_connection@1`` part for a succeeded ``platform_show_setup_card`` call (IDEA-068)."""
    if str(action).strip() != SHOW_SETUP_CARD:
        return None
    answer = action_answer(result)
    if answer is None:
        return None
    part = setup_card_part(answer.get("setup_card"))
    if part is None:
        logger.warning("[turn-parts] a setup card's answer holds no valid manifest: saved without it")
    return part


def _setup_cards(outcomes: Sequence[Any]) -> Tuple[Part, ...]:
    """One ``setup_connection@1`` part per (credential_type, slot_name) offered, in the order first asked."""
    cards = [part for part in (setup_connection_part(action, result) for action, _params, result in outcomes) if part]
    seen: Dict[Tuple[str, str], Part] = {}
    for part in cards:
        key = (part["credential_type"], part.get("slot_name") or part["credential_type"])
        seen.setdefault(key, part)
    return tuple(seen.values())


def _deliverable_kind(fmt: Any) -> str:
    """Map a generated document format to its Deliverable shelf kind (image / video / document)."""
    lower = fmt.strip().lower() if isinstance(fmt, str) else ""
    if lower in _IMAGE_FORMATS:
        return "image"
    if lower in _VIDEO_FORMATS:
        return "video"
    return "document"


def _deliverable_payload(answer: Dict[str, Any]) -> Dict[str, Any]:
    """Extract the Deliverable dict from flat (``platform_generate_document``) or wrapped
    (``generate_document`` → ``{"success": True, "results": [{...}]}``) tool answers."""
    if answer.get("deliverable_id") is not None:
        return answer
    results = answer.get("results")
    if isinstance(results, list) and results and isinstance(results[0], dict):
        return results[0]
    return answer


_DELIVERABLE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def deliverable_card_part(
    action: Any, result: Any, params: Any = None,
) -> Optional[Part]:
    """The ``deliverable_card@1`` part for a generated Deliverable (PRD-304 Wave 1).

    Persists inside ``Message.parts`` so chat Deliverable cards survive page reload.
    """
    if str(action).strip() not in GENERATE_DOCUMENT_ACTIONS:
        return None
    answer = action_answer(result)
    if answer is None:
        return None
    payload = _deliverable_payload(answer)
    raw_id = payload.get("deliverable_id")
    if isinstance(raw_id, int) and not isinstance(raw_id, bool):
        deliverable_id = str(raw_id)
    elif isinstance(raw_id, str) and raw_id.strip():
        deliverable_id = raw_id.strip()
    else:
        return None
    if not _DELIVERABLE_ID_RE.fullmatch(deliverable_id):
        return None
    param_title = _named(params.get("title")) if isinstance(params, dict) else None
    title = _named(payload.get("title")) or param_title or _named(payload.get("filename")) or "Your Deliverable"
    return {
        "type": DELIVERABLE_CARD_PART,
        "deliverable_id": deliverable_id,
        "title": title[:160],
        "kind": _deliverable_kind(payload.get("format")),
    }


def _deliverable_cards(outcomes: Sequence[Any]) -> Tuple[Part, ...]:
    """One ``deliverable_card@1`` part per Deliverable created in the turn, in order."""
    cards = [
        part
        for part in (deliverable_card_part(action, result, params) for action, params, result in outcomes)
        if part
    ]
    ids = dict.fromkeys(part["deliverable_id"] for part in cards)
    return tuple(next(part for part in cards if part["deliverable_id"] == did) for did in ids)


def dashboard_card_part(action: Any, result: Any) -> Optional[Part]:
    """The ``dashboard_card@1`` part of one call the tracker recorded: a ``platform_show_dashboard_tile``
    that succeeded, from the card its answer hands over, checked again (``card_part``). None for any
    other call, a refused one, and an answer whose card is not one (logged)."""
    if str(action).strip() != SHOW_TILE:
        return None
    answer = action_answer(result)
    if answer is None:
        return None
    frontend = answer.get("frontend_data")
    part = card_part(frontend.get(CARD_KEY) if isinstance(frontend, dict) else None)
    if part is None:
        logger.warning("[turn-parts] a dashboard tile's answer holds no card that fits: the reply is saved without it")
    return part


def _dashboard_card(outcomes: Sequence[Any]) -> Tuple[Part, ...]:
    """The one ``dashboard_card@1`` part of the turn: the last tile it showed, or none."""
    cards = [part for part in (dashboard_card_part(action, result) for action, _params, result in outcomes) if part]
    return (cards[-1],) if cards else ()


def grill_me_card_part(action: Any, result: Any) -> Optional[Part]:
    """The ``grill_me_card@1`` part of one call the tracker recorded: a ``platform_ask_interview`` that succeeded,
    from the card its answer hands over, checked again. None for any other call, a refused one, and an answer
    whose card is not one (logged)."""
    if str(action).strip() != ASK_INTERVIEW:
        return None
    answer = action_answer(result)
    if answer is None:
        return None
    frontend = answer.get("frontend_data")
    part = interview_part(frontend.get(INTERVIEW_KEY) if isinstance(frontend, dict) else None)
    if part is None:
        logger.warning("[turn-parts] an interview's answer holds no card that fits: the reply is saved without it")
    return part


def _grill_me_card(outcomes: Sequence[Any]) -> Tuple[Part, ...]:
    """The one ``grill_me_card@1`` part of the turn: the last interview it asked, or none."""
    cards = [part for part in (grill_me_card_part(action, result) for action, _params, result in outcomes) if part]
    return (cards[-1],) if cards else ()


def _cancelled(outcomes: Sequence[Any]) -> FrozenSet[int]:
    """The follow-ups a ``platform_cancel_follow_up`` of the turn cancelled (its answer's ids)."""
    answers = [action_answer(result) for action, _params, result in outcomes if str(action).strip() == CANCEL_FOLLOW_UP]
    return frozenset(answer["follow_up_id"] for answer in answers
                     if answer is not None and _row_id(answer.get("follow_up_id")))


_ALLOWED_SITE_CONNECT_APPS = frozenset({"GITHUB", "GMAIL", "SLACK", "SHOPIFY"})


def _validate_site_card(raw: Any) -> Optional[Part]:
    if not isinstance(raw, dict):
        return None
    part_type = raw.get("type")
    if part_type == MODEL_KEY_PART:
        return key_card_part(raw)
    if part_type == SETUP_CONNECTION_PART:
        return setup_card_part(raw)
    if part_type == CONNECT_APP_PART:
        app_name = str(raw.get("app_name") or "").strip().upper()
        if app_name not in _ALLOWED_SITE_CONNECT_APPS:
            return None
        display = str(raw.get("display_name") or app_name.title()).strip()[:80]
        card: Part = {"type": CONNECT_APP_PART, "app_name": app_name, "display_name": display}
        if raw.get("scope_tier") in ("read_only", "write_approved"):
            card["scope_tier"] = str(raw["scope_tier"])
        if raw.get("forceReauth") is True:
            card["forceReauth"] = True
        hint = str(raw.get("setup_card_hint") or "").strip()
        if hint and re.fullmatch(r"[a-z0-9_]{1,64}", hint):
            card["setup_card_hint"] = hint
        return card
    return None


def _change_timeline_card(outcomes: Sequence[Any]) -> Tuple[Part, ...]:
    cards = [
        part for part in (change_timeline_part(action, action_answer(result)) for action, _params, result in outcomes)
        if part
    ]
    return (cards[-1],) if cards else ()


def _blueprint_approval_card(outcomes: Sequence[Any]) -> Tuple[Part, ...]:
    cards = [
        part for part in (blueprint_approval_part(action, action_answer(result)) for action, _params, result in outcomes)
        if part
    ]
    return (cards[-1],) if cards else ()


def _site_card_from_outcome(name: str, answer: Dict[str, Any], connected_apps: set[str]) -> Optional[Part]:
    if name == CONNECT_APP and answer.get("status") == APP_CONNECTED:
        app_slug = _named(answer.get("app_name"))
        if app_slug:
            connected_apps.add(app_slug.upper())
        return None
    if name == "platform_check_site_setup":
        return _validate_site_card(answer.get("next_card"))
    if name == "platform_pdlc_compose_blueprint":
        return _validate_site_card(answer.get("connect_app_card"))
    return None


def _site_setup_cards(outcomes: Sequence[Any]) -> Tuple[Part, ...]:
    """Emit the latest validated inline card from ``platform_check_site_setup`` or blueprint compose unless resolved."""
    latest_card: Optional[Part] = None
    connected_apps: set[str] = set()
    for action, _params, result in outcomes:
        answer = action_answer(result)
        if not isinstance(answer, dict):
            continue
        candidate = _site_card_from_outcome(str(action).strip(), answer, connected_apps)
        if candidate is not None:
            latest_card = candidate
    if latest_card is None:
        return ()
    if latest_card["type"] == CONNECT_APP_PART and latest_card["app_name"] in connected_apps:
        return ()
    return (latest_card,)


def _dedup_site_cards(
    site_cards: Tuple[Part, ...], connect_cards: Tuple[Part, ...],
    key_cards: Tuple[Part, ...], setup_cards: Tuple[Part, ...],
) -> Tuple[Part, ...]:
    seen_connect = {p["app_name"] for p in connect_cards}
    seen_key = {p["provider"] for p in key_cards}
    seen_setup = {p["credential_type"] for p in setup_cards}
    out: list[Part] = []
    for part in site_cards:
        ptype = part["type"]
        if ptype == CONNECT_APP_PART and part["app_name"] not in seen_connect:
            seen_connect.add(part["app_name"])
            out.append(part)
        elif ptype == MODEL_KEY_PART and part["provider"] not in seen_key:
            seen_key.add(part["provider"])
            out.append(part)
        elif ptype == SETUP_CONNECTION_PART and part["credential_type"] not in seen_setup:
            seen_setup.add(part["credential_type"])
            out.append(part)
    return tuple(out)


def turn_parts(final: Any, tracker: Any) -> Tuple[Part, ...]:
    """The parts the turn's saved reply carries after its text: its reply chips, then one for each
    follow-up it scheduled and did not cancel, once each, in order, then one connect card for each app
    it asked a sign-in for (PRD-286 Wave 4), once each, then one key card for each provider it showed one
    for (PRD-287 US-502), once each, then the last dashboard tile it showed (PRD-300), if any, then the last
    interview it asked (PRD-306), if any. ``final`` is the loop's answer and ``tracker`` its ToolExecutionTracker (None when no loop ran). A turn with neither gets
    ``()``, so its parts are exactly as before."""
    outcomes = list(getattr(tracker, "outcomes", None) or ())
    chips, gone = chips_part(final, outcomes), _cancelled(outcomes)
    lines = [part for part in (follow_up_part(action, result) for action, _params, result in outcomes)
             if part and part["follow_up_id"] not in gone]
    follow_ups = {part["follow_up_id"]: part for part in lines}  # once each, in the order first scheduled
    connect_cards = _connect_cards(outcomes)
    key_cards = _key_cards(outcomes)
    setup_cards = _setup_cards(outcomes)
    site_cards = _dedup_site_cards(_site_setup_cards(outcomes), connect_cards, key_cards, setup_cards)
    return (
        *((chips,) if chips else ()),
        *follow_ups.values(),
        *connect_cards,
        *key_cards,
        *setup_cards,
        *site_cards,
        *_deliverable_cards(outcomes),
        *_dashboard_card(outcomes),
        *_grill_me_card(outcomes),
        *_change_timeline_card(outcomes),
        *_blueprint_approval_card(outcomes),
        *workflow_card(outcomes, action_answer),
    )


def turn_parts_frames(handler: Any, parts: Sequence[Part]) -> Tuple[str, ...]:
    """The turn's parts on one ``tool-data`` frame under ``LIVE_KEY``. The web chat's data callback
    reads it, as it reads the receipts. A turn with no parts gets no frame."""
    return (handler.format_aisdk_tool_data({LIVE_KEY: [dict(part) for part in parts]}),) if parts else ()


# ── the text, once ──────────────────────────────────────────────────────────

def offers_replies(response: Any) -> bool:
    """Whether ``response`` calls ``platform_offer_replies``, directly or as ``platform_execute``'s
    action. The run may end on such a round's text (US-C12b), so its narration waits for the
    loop's answer."""
    for call in getattr(response, "tool_calls", None) or ():
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict):
            continue
        if called_action(str(function.get("name") or ""), json_container(function.get("arguments"))) == OFFER_REPLIES:
            return True
    return False


def is_its_round(answer: Any, round_text: str) -> bool:
    """Whether ``answer`` is a round's own text, the run having ended on it (US-C12b: the round's
    reply chips ended the turn with no model call). It is when it carries chips and its words are
    that round's (spacing aside, as FX-017's held rounds are read)."""
    text = getattr(answer, "content", None)
    if not getattr(answer, REPLY_CHIPS, None) or not isinstance(text, str) or not (round_text or "").strip():
        return False
    return text.split() == round_text.split()


def as_streamed(response: Any) -> Any:
    """A copy of ``response`` marked streamed: its text is on the screen already, as its round's, so
    the turn sends no tail. ``response`` is never changed. One that cannot be marked comes back as
    it was, and that is logged."""
    if dataclasses.is_dataclass(response) and STREAMED in {f.name for f in dataclasses.fields(response)}:
        return dataclasses.replace(response, **{STREAMED: True})
    fresh = copy.copy(response)
    try:
        setattr(fresh, STREAMED, True)
    except AttributeError:
        logger.warning("[turn-parts] a %s answer cannot be marked streamed: its round is narration, as before",
                       type(response).__name__)
        return response
    return fresh
