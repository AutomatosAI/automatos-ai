"""PRD-266 US-011a — what a push says, and how a phone knows the server sent it.

Pure: no DB, no HTTP, no config. The fan-out (``fanout.py``) loads the grant, the ticket's
number and the workspace's settings, and calls this module once per phone.

* ``PUSH_TYPE_EVENTS`` — the only events that ever push (FR-7, K8). Every decision to push
  reads it; any other event stays in the bell.
* ``build_payload`` — K9's v2 payload: ids as strings, absent keys omitted (never null), the
  build time as ``iat`` and ``sig``. A question carries its text and up to three options so
  it can be answered from the lock screen; redaction (``redact_questions_enabled``) and every
  other event carry a generic line instead. ``with_redact_questions`` is the switch's writer
  (``PUT /api/v1/mobile/push-settings``, US-014b), so the settings shape lives here only.
* A daily brief's push (``auto_message``, PRD-268 US-G03) also carries ``message_id``, the
  posted brief's id, so the phone opens the linked chat at it. An id only, never the brief's
  words, and not signed: the signed fields stay PRD-266's, so every phone's check is unchanged,
  and a phone uses it only to scroll within the chat the signed link names.
* The fourth push type, ``suggestion`` (PRD-268 §6.5.3, K9; shipped off behind
  ``config.SUGGESTION_PUSH_ENABLED``, read by the fan-out): its body is the generic line in the
  phone's language, or the suggestion's title when the workspace shows titles
  (``suggestion_titles_enabled``). The title is never signed: the signed fields are PRD-266's.
* The fifth push type, ``room_mention`` (PRD-289 Wave 4, US-402): a person mentioned in a room.
  Its link is the room (``link_type`` ``room``, ``link_id`` the room's id) and it carries the
  message's id unsigned, as a brief does. Its title and body are the lines
  ``services.push.room_rules`` reads at send time ("<author> mentioned you in <room>"), never the
  message's text; the payload holds neither. Only phones whose app registered its category get it.
* ``sign`` / ``verify_signature`` — HMAC-SHA256 with the device's ``push_key`` over
  ``canonical_message``: anyone holding an Expo token can send a push, so the phone acts on a
  notification only when the signature holds and ``iat`` is fresh. automatos-go copies
  ``tests/fixtures/prd266_push_signature_vectors.json`` byte for byte and checks the same.
* ``to_message`` — the Expo message: the PRD-264 AI badge in every title (FR-9, D17), the
  question or the generic line as the body, the iOS category and the Android channel.

A push key is read only to sign; nothing here logs.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Any, Mapping, Optional

from modules.policy.ai_disclosure import badge_for
from services.brief.strings import brief_language
from services.push.sender import PRIORITY_DEFAULT, PRIORITY_HIGH, PushMessage

# ── Which events push (FR-7, K8) ───────────────────────────────────────────
NEEDS_ANSWER = "needs_answer"
QUESTION_EVENT = "question_pending"
REVIEW_EVENT = "review_pending"
SUGGESTION = "suggestion"
SUGGESTION_EVENT = "suggestion_ready"
# PRD-289 Wave 4 (US-402): a person mentioned in a room; the push type and its one event share the name.
ROOM_MENTION = "room_mention"
# PRD-286 Wave 5 (US-505): an app's sign-in expired; the owner reconnects it (core/composio/expiry_notice.py).
SIGN_IN_EXPIRED_EVENT = "app_sign_in_expired"
# PRD-287 Wave 4 (US-406): a key in use was refused, or a model in use retired (core/llm/model_notice.py).
MODEL_STOPPED_EVENT = "model_stopped_working"

PUSH_TYPE_EVENTS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "needs_answer": ("question_pending", "approval_pending", "mission_plan_ready", SIGN_IN_EXPIRED_EVENT,
                     MODEL_STOPPED_EVENT),
    "review": ("review_pending",),
    "auto_message": ("auto_message",),
    "suggestion": ("suggestion_ready",),
    ROOM_MENTION: (ROOM_MENTION,),
})
PUSH_EVENT_TYPES: frozenset[str] = frozenset(e for events in PUSH_TYPE_EVENTS.values() for e in events)
_TYPE_BY_EVENT: Mapping[str, str] = MappingProxyType(
    {event: push_type for push_type, events in PUSH_TYPE_EVENTS.items() for event in events}
)
# An event added to a push type after people set their switches: with no switch row of its own, a
# person's (or the workspace's) switch for the named event of the same type governs it, so a person
# who switched the type off before it joined is not pushed it (fanout._switched_off).
FOLLOWS_SWITCH: Mapping[str, str] = MappingProxyType({
    SIGN_IN_EXPIRED_EVENT: "approval_pending",
    MODEL_STOPPED_EVENT: "approval_pending",
})
# The push types a phone gets only once its app registered their category (``push_categories`` on
# POST /api/v1/mobile/devices, PRD-268 K9): an app that has no actions for one never receives it.
OPTIONAL_PUSH_TYPES: tuple[str, ...] = (SUGGESTION, ROOM_MENTION)

# ── What a push says ───────────────────────────────────────────────────────
QUESTION_LINE = "A question needs your answer"
APPROVAL_LINE = "An approval is waiting for you"
MISSION_PLAN_LINE = "A Mission plan is ready for you"
REVIEW_LINE = "A ticket is ready for review"
REVIEW_NUMBERED_LINE = "A ticket is ready for review · {number}"
AUTO_MESSAGE_LINE = "Auto messaged you"
SUGGESTION_LINE = "Auto has a suggestion"
SIGN_IN_EXPIRED_LINE = "An app needs reconnecting"
MODEL_STOPPED_LINE = "A model or key stopped working"
ROOM_MENTION_LINE = "You were mentioned in a room"
GENERIC_LINES: Mapping[str, str] = MappingProxyType({
    "question_pending": QUESTION_LINE,
    "approval_pending": APPROVAL_LINE,
    "mission_plan_ready": MISSION_PLAN_LINE,
    "review_pending": REVIEW_LINE,
    "auto_message": AUTO_MESSAGE_LINE,
    "suggestion_ready": SUGGESTION_LINE,
    SIGN_IN_EXPIRED_EVENT: SIGN_IN_EXPIRED_LINE,
    MODEL_STOPPED_EVENT: MODEL_STOPPED_LINE,
    ROOM_MENTION: ROOM_MENTION_LINE,
})
# K16: a suggestion's line in each language the server writes; the phone's locale chooses (K7).
SUGGESTION_LINES: Mapping[str, str] = MappingProxyType({
    "en": SUGGESTION_LINE,
    "pt-BR": "O Auto tem uma sugestão",
})
# A suggestion's title on the lock screen (K9): one line, at most this many characters.
SUGGESTION_TITLE_MAX_CHARS = 120

PUSH_QUESTION_MAX_CHARS = 500
PUSH_OPTION_MAX_CHARS = 80
PUSH_MAX_OPTIONS = 3
ELLIPSIS = "…"
# How much of a question's markdown is read: bounds the regex work on a long question.
QUESTION_SCAN_MAX_CHARS = 8 * PUSH_QUESTION_MAX_CHARS

# Workspace settings: {"push": {"redact_questions": true}} sends questions generic (US-014b);
# {"push": {"suggestion_titles": true}} shows a suggestion's title instead of its generic line (K9).
PUSH_SETTINGS_KEY = "push"
REDACT_QUESTIONS_KEY = "redact_questions"
SUGGESTION_TITLES_KEY = "suggestion_titles"

# ── The Expo message (K9) ──────────────────────────────────────────────────
SENDER_AUTO = "Auto"
TITLE_FORMAT = "{sender} · {badge}"
QUESTION_CATEGORY_FORMAT = "automatos.question.{count}"
OPEN_CATEGORY = "automatos.open"
# A suggestion's actions on the phone: Start… and Open (automatos-go US-G02).
SUGGESTION_CATEGORY = "automatos.suggestion"
CHANNEL_BY_TYPE: Mapping[str, str] = MappingProxyType({
    "needs_answer": "questions",
    "review": "review",
    "auto_message": "auto",
    "suggestion": "suggestions",
    ROOM_MENTION: "rooms",
})

# ── The signature (K9, v2) ─────────────────────────────────────────────────
PAYLOAD_VERSION = 2
SIGNATURE_VERSION = "v2"
PUSH_SIG_MAX_AGE_SECONDS = 604800  # 7 days
PUSH_SIG_MAX_FUTURE_SECONDS = 300
# The signed string fields, in K9's order; options and iat follow them.
SIGNED_TEXT_FIELDS = (
    "type", "workspace_id", "notification_id", "grant_id", "link_type", "link_id",
    "ticket_number", "question",
)
NO_PUSH_KEY = "A device without a push key cannot be sent a signed push."
NOT_A_PUSH_EVENT = "{event_type!r} never pushes (FR-7)."

# ── Markdown to plain text: the marks a question's markdown may hold ───────
# Every pattern runs in linear time: a label stops at the next '[', a link target allows one
# level of parentheses, and emphasis never spans its own delimiter. "__" is not bold here, so
# a name like __init__ keeps its underscores; "_" between word characters is never a mark.
_LINK_TARGET = r"\((?:[^()\n]|\([^()\n]*\))*\)"
_MARKDOWN_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^[ \t]*(?:```|~~~)[^\n]*$", re.M), ""),           # a fence line; its code stays
    (re.compile(r"!\[([^\[\]\n]*)\]" + _LINK_TARGET), r"\1"),         # an image: its alt text
    (re.compile(r"\[([^\[\]\n]*)\]" + _LINK_TARGET), r"\1"),          # a link: its label
    (re.compile(r"`+([^`\n]*)`+"), r"\1"),                           # inline code: its text
    (re.compile(r"^[ \t]*(?:#{1,6}[ \t]+|>[ \t]?|[-*+][ \t]+)", re.M), ""),  # heading, quote, bullet
    (re.compile(r"(?<![\w*])([*_])(?=[^\s*_])([^*_\n]*?[^\s*_])\1(?![\w*])"), r"\2"),  # italics
    (re.compile(r"\*\*(?=\S)([^*\n]*?\S)\*\*"), r"\1"),               # bold
    (re.compile(r"~~(?=\S)([^~\n]*?\S)~~"), r"\1"),                   # strikethrough
)
_SPACES = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def push_type_for(event_type: Any) -> Optional[str]:
    """The push type an event raises (a key of PUSH_TYPE_EVENTS); None: it never pushes."""
    return _TYPE_BY_EVENT.get(event_type) if isinstance(event_type, str) else None


def _push_setting_on(workspace_settings: Any, key: str) -> bool:
    """True only when ``settings['push'][key]`` is the boolean true."""
    push = workspace_settings.get(PUSH_SETTINGS_KEY) if isinstance(workspace_settings, Mapping) else None
    return isinstance(push, Mapping) and push.get(key) is True


def redact_questions_enabled(workspace_settings: Any) -> bool:
    """True when the workspace sends its questions generic: ``settings['push']['redact_questions']``."""
    return _push_setting_on(workspace_settings, REDACT_QUESTIONS_KEY)


def suggestion_titles_enabled(workspace_settings: Any) -> bool:
    """True when the workspace shows a suggestion's title on the lock screen (K9, off by default):
    ``settings['push']['suggestion_titles']``. It is its own opt-in, apart from
    ``redact_questions`` (which covers a question's text only)."""
    return _push_setting_on(workspace_settings, SUGGESTION_TITLES_KEY)


def with_redact_questions(workspace_settings: Any, redact: bool) -> dict[str, Any]:
    """NEW workspace settings with ``push.redact_questions`` set; every other key kept as it was."""
    current = dict(workspace_settings) if isinstance(workspace_settings, Mapping) else {}
    push = current.get(PUSH_SETTINGS_KEY)
    merged = {**(push if isinstance(push, Mapping) else {}), REDACT_QUESTIONS_KEY: redact}
    return {**current, PUSH_SETTINGS_KEY: merged}


def plain_text(markdown: str) -> str:
    """A question's markdown as the text a notification shows: marks dropped, lines kept."""
    text = markdown[:QUESTION_SCAN_MAX_CHARS].replace("\r\n", "\n")
    for pattern, replacement in _MARKDOWN_RULES:
        text = pattern.sub(replacement, text)
    lines = (_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def _question_text(question_md: Any) -> Optional[str]:
    """The question as plain text, at most PUSH_QUESTION_MAX_CHARS with an ellipsis; None when empty."""
    if not isinstance(question_md, str):
        return None
    text = plain_text(question_md)
    unread = question_md[QUESTION_SCAN_MAX_CHARS:].strip()
    if len(text) > PUSH_QUESTION_MAX_CHARS or unread:
        text = text[: PUSH_QUESTION_MAX_CHARS - len(ELLIPSIS)].rstrip() + ELLIPSIS
    return text or None


def _carried_options(options: Any) -> tuple[str, ...]:
    """The grant's options when a phone can offer them all as they are: 1 to 3, each short text.

    Never truncated: ``/answer`` accepts only the exact string, so a list that does not fit
    is not carried at all and the question is answered in words (category ``.question.0``).
    """
    if not isinstance(options, (list, tuple)) or not 1 <= len(options) <= PUSH_MAX_OPTIONS:
        return ()
    fits = all(
        isinstance(option, str) and option.strip() and len(option) <= PUSH_OPTION_MAX_CHARS
        for option in options
    )
    return tuple(options) if fits else ()


def _question_parts(event_type: str, grant: Any, redact: bool) -> tuple[Optional[str], tuple[str, ...]]:
    """A question's text and options, or nothing: redacted, another event, or no grant."""
    if redact or event_type != QUESTION_EVENT or grant is None:
        return None, ()
    question = _question_text(getattr(grant, "question_md", None))
    if question is None:
        return None, ()
    return question, _carried_options(getattr(grant, "options", None))


def _text(value: Any) -> Optional[str]:
    return None if value is None else str(value)


def build_payload(
    push_key: str,
    *,
    event_type: str,
    workspace_id: Any,
    notification_id: Any = None,
    link_type: Optional[str] = None,
    link_id: Any = None,
    message_id: Any = None,
    grant: Any = None,
    ticket_number: Optional[str] = None,
    redact: bool = False,
    now: datetime,
) -> dict[str, Any]:
    """K9's signed v2 payload for one phone.

    ``message_id`` is the posted message the push opens the linked chat at (a daily brief's,
    PRD-268 US-G03): carried as given, never signed (``canonical_message`` reads PRD-266's
    fields only). ``grant`` is the question's (or approval's) ``ApprovalGrant``;
    ``ticket_number`` is ``services.ticket_numbers``' number ("#0419"); ``redact`` is
    ``redact_questions_enabled(workspace.settings)``; ``now`` sets ``iat``. Every id is a
    string; a field with no value is left out, never sent as null. Raises ValueError for an
    event outside PUSH_EVENT_TYPES or a device without a push key.
    """
    push_type = push_type_for(event_type)
    if push_type is None:
        raise ValueError(NOT_A_PUSH_EVENT.format(event_type=event_type))
    question, options = _question_parts(event_type, grant, redact)
    fields = {
        "v": PAYLOAD_VERSION,
        "type": push_type,
        "workspace_id": _text(workspace_id),
        "notification_id": _text(notification_id),
        "grant_id": _text(getattr(grant, "id", None)),
        "link_type": _text(link_type),
        "link_id": _text(link_id),
        "message_id": _text(message_id),  # not signed: a place in the signed link's chat
        "ticket_number": _text(ticket_number),
        "question": question,
        "options": list(options) or None,
        "iat": int(now.timestamp()),
    }
    unsigned = {key: value for key, value in fields.items() if value is not None and value != ""}
    return {**unsigned, "sig": sign(push_key, unsigned)}


def canonical_message(payload: Mapping[str, Any]) -> bytes:
    """The bytes K9 signs: ``['v2', type, workspace_id, notification_id, grant_id, link_type,
    link_id, ticket_number, question, options, iat]`` as compact JSON, UTF-8, not ASCII-escaped
    (byte for byte JavaScript's ``JSON.stringify`` of the same array). A missing string field
    is ``''``, missing options ``[]``."""
    texts = [payload.get(name) if payload.get(name) is not None else "" for name in SIGNED_TEXT_FIELDS]
    options = payload.get("options")
    signed = [SIGNATURE_VERSION, *texts, options if options is not None else [], payload.get("iat")]
    return json.dumps(signed, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sign(push_key: str, payload: Mapping[str, Any]) -> str:
    """Lowercase hex HMAC-SHA256 of ``canonical_message(payload)``, keyed by the push key as UTF-8."""
    if not isinstance(push_key, str) or not push_key:
        raise ValueError(NO_PUSH_KEY)
    return hmac.new(push_key.encode("utf-8"), canonical_message(payload), hashlib.sha256).hexdigest()


def _fresh(iat: Any, now: datetime) -> bool:
    if not isinstance(iat, int) or isinstance(iat, bool):
        return False
    now_s = int(now.timestamp())
    return now_s - PUSH_SIG_MAX_AGE_SECONDS <= iat <= now_s + PUSH_SIG_MAX_FUTURE_SECONDS


def verify_signature(push_key: str, payload: Mapping[str, Any], now: datetime) -> bool:
    """True only for a v2 payload whose ``iat`` is in the window and whose ``sig`` matches.

    Never raises: a payload that cannot be put into canonical form (a value JSON cannot hold,
    text that is not valid Unicode) is simply not verified.
    """
    sig = payload.get("sig")
    if payload.get("v") != PAYLOAD_VERSION or not isinstance(sig, str) or not _fresh(payload.get("iat"), now):
        return False
    if not isinstance(push_key, str) or not push_key:
        return False
    try:
        expected = sign(push_key, payload).encode("utf-8")
        given = sig.encode("utf-8")
    except (TypeError, ValueError, RecursionError):  # not JSON, or a lone surrogate: unverifiable
        return False
    return hmac.compare_digest(expected, given)


def generic_line(event_type: str, ticket_number: Optional[str] = None, locale: Optional[str] = None) -> str:
    """The line a push shows when it carries no question: one per push event. A suggestion's is in
    the language of ``locale`` (the phone's BCP 47 tag, K7), English when it has no table."""
    if event_type == REVIEW_EVENT and ticket_number:
        return REVIEW_NUMBERED_LINE.format(number=ticket_number)
    if event_type == SUGGESTION_EVENT:
        return SUGGESTION_LINES[brief_language(locale)]
    return GENERIC_LINES[event_type]


def suggestion_title_line(title: Any) -> Optional[str]:
    """A suggestion's title as one plain line for the lock screen: marks and control characters
    dropped, at most SUGGESTION_TITLE_MAX_CHARS with an ellipsis; None when nothing is left."""
    if not isinstance(title, str):
        return None
    printable = "".join(char for char in plain_text(title) if char.isprintable() or char.isspace())
    line = " ".join(printable.split())
    if len(line) > SUGGESTION_TITLE_MAX_CHARS:
        line = line[: SUGGESTION_TITLE_MAX_CHARS - len(ELLIPSIS)].rstrip() + ELLIPSIS
    return line or None


def _body(payload: Mapping[str, Any], event_type: str, suggestion_title: Optional[str], locale: Any) -> str:
    """The question, else a suggestion's title (a suggestion push only), else the generic line."""
    title = suggestion_title_line(suggestion_title) if payload.get("type") == SUGGESTION else None
    return payload.get("question") or title or generic_line(event_type, payload.get("ticket_number"), locale)


@dataclass(frozen=True)
class RoomLines:
    """A room mention's lock-screen lines (``services.push.room_rules``), never the message's text.

    ``title`` is the agent's name when an agent wrote (``ai``: the title then carries the AI badge,
    FR-9), else the rooms label, so a person is never shown as AI; ``body`` is "<author> mentioned you
    in <room>". Both are one bounded line with no control characters.
    """

    title: str
    body: str
    ai: bool = False


def _room_title(room_lines: RoomLines, locale: Any) -> str:
    if room_lines.ai:
        return TITLE_FORMAT.format(sender=room_lines.title, badge=badge_for(locale))
    return room_lines.title


def _category(payload: Mapping[str, Any]) -> str:
    """iOS: a suggestion offers Start… and Open; a question's category names how many options it
    offers (0 = Reply and Open); anything else is Open."""
    if payload.get("type") == SUGGESTION:
        return SUGGESTION_CATEGORY
    if not payload.get("question"):
        return OPEN_CATEGORY
    return QUESTION_CATEGORY_FORMAT.format(count=len(payload.get("options") or ()))


def to_message(
    device: Any, payload: Mapping[str, Any], *, event_type: str, agent_name: Optional[str] = None,
    suggestion_title: Optional[str] = None, room_lines: Optional[RoomLines] = None,
) -> PushMessage:
    """The Expo message for one phone: ``device`` holds ``expo_push_token`` and ``locale``.

    Title "<agent or Auto> · <badge>" (FR-9: the PRD-264 D17 badge for the phone's locale);
    the body is the question, a suggestion's title (``suggestion_title``, which the fan-out
    reads only when the workspace shows titles), or the generic line; ``data`` is the signed
    payload (with a brief's unsigned ``message_id``), which never holds the title. A room
    mention's title and body are ``room_lines`` (``RoomLines``) when the fan-out read them.
    """
    push_type = payload["type"]
    sender = (agent_name or "").strip() or SENDER_AUTO
    locale = getattr(device, "locale", None)
    room = room_lines if push_type == ROOM_MENTION else None
    return PushMessage(
        to=device.expo_push_token,
        title=_room_title(room, locale) if room else TITLE_FORMAT.format(sender=sender, badge=badge_for(locale)),
        body=room.body if room else _body(payload, event_type, suggestion_title, locale),
        data=payload,
        category_id=_category(payload),
        channel_id=CHANNEL_BY_TYPE[push_type],
        priority=PRIORITY_HIGH if push_type == NEEDS_ANSWER else PRIORITY_DEFAULT,
    )
