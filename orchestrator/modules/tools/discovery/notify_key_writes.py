"""PRD-299 Wave 3 (notifications:write): what a server key's ``platform_notify_owner`` does.

The owner decided a key may reach them in the app, on Telegram or on Slack. On a server key's turn the call
never runs the agents' path (``handlers_notifications.notify_owner``), which heads the message as Auto's, may
send to the workspace's webhook and files a ticket assigned to Auto with the caller's words as its brief.
Instead:

- **Where it goes.** The key may name ``in_app``, ``telegram`` or ``slack`` as the channel; left out, the
  message goes where the workspace set its owner to be reached, read as the agents' path reads it
  (``services.readiness.questions_channel.question_platform``). A key's message leaves the install only for
  Telegram or Slack: a workspace whose choice resolves to anything else (a webhook among them) is reached in
  the app. Any other channel a key names (``webhook`` among them) is refused by name and nothing is sent.
- **Headed as the key's.** The owner reads it as sent by the server key, by its name
  (``key_asks.the_asking_key``), in the wording approval cards use for a key (``SENT_BY_NAME``), never as
  Auto's: on Telegram and Slack that line comes first, then the key's subject, then its message
  (``outside_text``). Its subject and its message are bounded (``SUBJECT_MAX_CHARS``, ``MESSAGE_MAX_CHARS``),
  and the bound is said in the refusal.
- **Its words as written.** Telegram's send sets no parse mode, so Telegram shows the text as written. Slack
  reads a message's text as markup, and the send has no switch for plain text, so on Slack the text goes
  through ``slack_plain``: ``&``, ``<`` and ``>`` escaped as Slack documents (no ``<address|label>`` link,
  mention or channel call is read in it) and a zero-width space before each formatting mark
  (``SLACK_MARKS``), so no bold, italic, strike, code or quote is read in it.
- **Its record is the bell.** Every message a key sends is also posted in the app's notifications
  (``notifications``, event ``KEY_MESSAGE_EVENT``, linked to the key: ``link_type`` ``KEY_LINK``, ``link_id``
  its ``sdk:<key id>``), addressed to the workspace's owner. That row is the in-app delivery, the record the
  owner finds when they miss a Telegram or Slack message, and what the cap counts. It is committed, and the
  key's lock with it, BEFORE anything is sent, so no transaction is open across a Telegram or Slack send (the
  same rule as ``handlers_asks.stage_question``), and a message that leaves the install is always counted. A
  send that does not go out leaves the message in the app, where it still counts, and the key is told in a
  fixed sentence that it was not delivered on that channel, never the channel's own error.
- **No ticket.** No board ticket is filed: a key that wants one files it with ``platform_create_task``
  (``tasks:write``). A call asking for the ticket (``create_task``) is refused by name and nothing is sent.
- **A cap.** A key sends at most ``NOTICES_PER_KEY_PER_HOUR`` messages an hour, counted from its rows in
  ``notifications``. The tool log is not counted: its row is written after the call, by a background task
  that may not write it at all, so it cannot hold a cap. One key's messages are counted one at a time (a
  transaction lock named for the key, taken only if free, held from the count to the row's commit), so two
  calls at once cannot both pass a count only one fits under; a count that cannot be read, or a row that
  cannot be committed, sends nothing.

Every other turn's call is the agents' path, unchanged.
"""
from __future__ import annotations

import contextvars
import functools
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional, Tuple, Union
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

NOTICES_PER_KEY_PER_HOUR = 10
NOTICE_WINDOW = timedelta(hours=1)
SUBJECT_MAX_CHARS = 120
MESSAGE_MAX_CHARS = 2_000
CHANNEL_SAID_CHARS = 40
IN_APP = "in_app"
SLACK = "slack"
OUTSIDE_CHANNELS = frozenset({"telegram", SLACK})
# Slack's documented escapes for the characters it reads as links, mentions and channel calls.
SLACK_ESCAPES = (("&", "&amp;"), ("<", "&lt;"), (">", "&gt;"))
# Slack's formatting marks (bold, italic, strike, code, quote): each is sent after a zero-width space, so Slack
# reads none of them as a mark.
SLACK_MARKS = frozenset("*_~`>")
ZERO_WIDTH_SPACE = "\u200b"
KEY_CHANNELS = frozenset({IN_APP}) | OUTSIDE_CHANNELS
URGENCIES = ("low", "normal", "high", "urgent")
URGENCY_MARKS = {"high": "Decision needed: ", "urgent": "Urgent: "}
BELL_STATUS = {"high": "warning", "urgent": "warning"}
BELL_OK = "ok"
KEY_MESSAGE_EVENT = "key_message"
KEY_LINK = "server_key"
DEFAULT_SUBJECT = "A message from a server key"
CREATE_TASK = "create_task"
# One key's messages, one at a time: a transaction lock named for the key, taken only if it is free.
ONE_KEYS_NOTICES = "SELECT pg_try_advisory_xact_lock(hashtext(:key))"
NOTICES_LOCK_KEY = "key-notices:{principal}"

SENT_BY_NAME = "A server key, '{name}', sent this message."
SENT_BY_A_KEY = "A server key sent this message."
MESSAGE_REQUIRED = "message is required: the words the owner reads. Nothing was sent."
MESSAGE_TOO_LONG = f"A key's message is at most {MESSAGE_MAX_CHARS:,} characters. Nothing was sent."
SUBJECT_TOO_LONG = f"A key's subject is at most {SUBJECT_MAX_CHARS} characters. Nothing was sent."
BAD_URGENCY = "urgency must be low, normal, high or urgent. Nothing was sent."
NOT_A_KEYS_CHANNEL = ("A key reaches the owner in the app, on Telegram or on Slack only: channel '{channel}' is not "
                      "one of them, so nothing was sent. Use in_app, telegram or slack, or leave channel out for "
                      "where the workspace set its owner to be reached.")
NO_TICKET = ("A key's message files no ticket, so create_task is refused and nothing was sent. File a ticket "
             "with platform_create_task (tasks:write).")
OVER_THE_CAP = (f"This key has sent the owner {NOTICES_PER_KEY_PER_HOUR} messages in the last hour, the most a key "
                "sends in an hour, so nothing was sent. Try again later.")
NOT_COUNTED = "The owner could not be messaged just now, so nothing was sent. Try again later."
KEPT_IN_APP = "It could not be sent on {channel} just now; it is in the app's notifications."

_RECENT = text(
    "SELECT count(*) FROM notifications WHERE workspace_id = CAST(:ws AS uuid) AND event_type = :event "
    "AND link_type = :link AND link_id = :key AND created_at > :since"
)
_OWNER = text("SELECT u.id FROM workspaces w JOIN users u ON u.id = w.owner_id WHERE w.id = CAST(:ws AS uuid)")
_BELL = text(
    "INSERT INTO notifications (workspace_id, user_id, event_type, title, message, link_type, link_id, status, "
    "created_at) VALUES (CAST(:ws AS uuid), :user_id, :event_type, :title, :message, :link_type, :link_id, "
    ":status, clock_timestamp()) RETURNING id"
)


@dataclass(frozen=True)
class KeyNotice:
    """A key's message as the owner reads it, and where it goes."""

    channel: str
    subject: str
    opening: str
    message: str
    status: str

    @property
    def body(self) -> str:
        """The bell row's message: the line that says a server key sent it, then the key's message."""
        return f"{self.opening}\n\n{self.message}"


@dataclass(frozen=True)
class Posted:
    """A key's message posted in the app: the bell row's id."""

    notice_id: str


def _refused(why: str) -> Dict[str, Any]:
    return {"success": False, "error": why}


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _channel_refusal(channel: Any) -> Optional[str]:
    """Why the channel a key named is refused; None when it named none, or one of ``KEY_CHANNELS``."""
    if channel is None or (isinstance(channel, str) and not channel.strip()):
        return None
    said = str(channel).strip()
    if said.lower() in KEY_CHANNELS:
        return None
    return NOT_A_KEYS_CHANNEL.format(channel=said[:CHANNEL_SAID_CHARS])


def key_notice_refusal(params: Dict[str, Any]) -> Optional[str]:
    """Why a key's message is refused before anything is read or sent: a ticket asked for, a channel a key
    does not use, no message, a subject or message past its bound, an urgency the tool does not take."""
    if params.get(CREATE_TASK) not in (None, False):
        return NO_TICKET
    refusal = _channel_refusal(params.get("channel"))
    if refusal:
        return refusal
    message = _text(params.get("message"))
    if not message:
        return MESSAGE_REQUIRED
    if len(message) > MESSAGE_MAX_CHARS:
        return MESSAGE_TOO_LONG
    if len(_text(params.get("subject"))) > SUBJECT_MAX_CHARS:
        return SUBJECT_TOO_LONG
    urgency = params.get("urgency")
    if urgency not in (None, "") and _text(urgency).lower() not in URGENCIES:
        return BAD_URGENCY
    return None


def sent_by(name: Optional[str]) -> str:
    """The line a key's message opens with: the key, by its name when it has one."""
    return SENT_BY_NAME.format(name=name) if name else SENT_BY_A_KEY


def where_it_goes(named: Any, settings: Any) -> str:
    """The channel of a key's message: the one it named, else where the workspace set its owner to be reached
    (as the agents' path reads it); anything but Telegram or Slack is the app."""
    from services.readiness.questions_channel import question_platform

    said = _text(named).lower()
    if said:
        return said
    platform = question_platform(settings if isinstance(settings, Mapping) else {})
    return platform if platform in OUTSIDE_CHANNELS else IN_APP


def the_notice(params: Dict[str, Any], key_name: Optional[str], channel: str) -> KeyNotice:
    """The message as the owner reads it: headed as the key's, its subject marked by its urgency."""
    urgency = _text(params.get("urgency")).lower() or "normal"
    subject = URGENCY_MARKS.get(urgency, "") + (_text(params.get("subject")) or DEFAULT_SUBJECT)
    return KeyNotice(channel=channel, subject=subject, opening=sent_by(key_name),
                     message=_text(params.get("message")), status=BELL_STATUS.get(urgency, BELL_OK))


def _sent_recently(db: Session, workspace_id: Any, principal: str) -> int:
    since = datetime.now(timezone.utc) - NOTICE_WINDOW
    return int(db.execute(_RECENT, {"ws": str(workspace_id), "event": KEY_MESSAGE_EVENT, "link": KEY_LINK,
                                    "key": principal, "since": since}).scalar() or 0)


def _post(db: Session, workspace_id: Any, principal: str, notice: KeyNotice) -> str:
    """The message's bell row, addressed to the workspace's owner (the workspace's rows when it has none)."""
    from core.services.notification_columns import fit_columns

    owner = db.execute(_OWNER, {"ws": str(workspace_id)}).scalar()
    row = fit_columns({"ws": str(workspace_id), "user_id": owner, "event_type": KEY_MESSAGE_EVENT,
                       "title": notice.subject, "message": notice.body, "link_type": KEY_LINK,
                       "link_id": principal, "status": notice.status})
    return str(db.execute(_BELL, row).scalar())


def post_the_notice(db: Session, workspace_id: Any, principal: str, notice: KeyNotice) -> Union[Posted, str]:
    """Under the key's own lock, count its messages of the last hour and post this one in the app; the
    sentence that refuses it when the key is at its cap, or when the count or the row could not be made."""
    try:
        mine = db.execute(text(ONE_KEYS_NOTICES), {"key": NOTICES_LOCK_KEY.format(principal=principal)}).scalar()
        if not mine:
            return NOT_COUNTED
        if _sent_recently(db, workspace_id, principal) >= NOTICES_PER_KEY_PER_HOUR:
            return OVER_THE_CAP
        return Posted(notice_id=_post(db, workspace_id, principal, notice))
    except Exception:  # noqa: BLE001 — logged; fails closed: nothing is sent that the cap could not see
        logger.exception("[notify-key] could not count or post the message of %s", principal)
        return NOT_COUNTED


def _prepared(db: Session, workspace_id: Any, params: Dict[str, Any],
              principal: str) -> Union[Tuple[KeyNotice, Posted], str]:
    """The key's name, the channel, the notice, and its bell row, committed: ``(notice, posted)``, or the
    refusal."""
    from modules.tools.execution.key_asks import the_asking_key
    from services.readiness.questions_channel import workspace_settings

    try:
        settings = workspace_settings(db, UUID(str(workspace_id)))
    except Exception:  # noqa: BLE001 — logged; the message is not sent where nobody chose
        logger.exception("[notify-key] could not read where the owner of %s is reached", workspace_id)
        return NOT_COUNTED
    asker = the_asking_key(db, workspace_id)
    notice = the_notice(params, asker.name if asker else None, where_it_goes(params.get("channel"), settings))
    posted = post_the_notice(db, workspace_id, principal, notice)
    if isinstance(posted, str):
        return posted
    return (notice, posted) if _kept(db, principal) else NOT_COUNTED


def _kept(db: Session, principal: str) -> bool:
    """Commit the bell row, which ends the key's lock with it, before anything is sent: from here the cap
    counts the message, and no transaction stays open across a Telegram or Slack send. False, logged and
    rolled back, when it could not be committed: then nothing is sent."""
    try:
        db.commit()
    except Exception:  # noqa: BLE001 — logged; fails closed: nothing is sent that the cap could not see
        logger.exception("[notify-key] could not keep the message of %s", principal)
        db.rollback()
        return False
    return True


def slack_plain(said: str) -> str:
    """``said`` as Slack shows it as written: a zero-width space before each formatting mark, then ``&``, ``<``
    and ``>`` escaped as Slack documents."""
    unmarked = "".join(ZERO_WIDTH_SPACE + ch if ch in SLACK_MARKS else ch for ch in said)
    for raw, escaped in SLACK_ESCAPES:
        unmarked = unmarked.replace(raw, escaped)
    return unmarked


def outside_text(notice: KeyNotice) -> str:
    """What the owner reads on Telegram or Slack: first the line that says a server key sent it, then the key's
    subject, then its message; on Slack, through ``slack_plain``."""
    said = f"{notice.opening}\n{notice.subject}\n\n{notice.message}"
    return slack_plain(said) if notice.channel == SLACK else said


async def notify_as_the_key(db: Session, workspace_id: Any, params: Dict[str, Any], principal: str) -> Dict[str, Any]:
    """A server key's message to the owner (see the module): posted in the app, and sent on Telegram or Slack
    when that is where it goes."""
    from core.services.notification_service import send_workspace_notification

    refusal = key_notice_refusal(params)
    if refusal:
        return _refused(refusal)
    # The turn's ContextVars go with the call into the thread: the key's name is read there.
    prepared = await run_in_threadpool(contextvars.copy_context().run, _prepared, db, workspace_id, params, principal)
    if isinstance(prepared, str):
        return _refused(prepared)
    notice, posted = prepared
    sent = notice.channel == IN_APP  # its bell row is its delivery
    if notice.channel in OUTSIDE_CHANNELS:
        sent = await send_workspace_notification(str(workspace_id), outside_text(notice), channel=notice.channel)
    answer = {"success": True, "delivered_via": notice.channel if sent else IN_APP, "channel_delivered": sent,
              "notice_id": posted.notice_id}
    if notice.channel in OUTSIDE_CHANNELS and not sent:
        return {**answer, "note": KEPT_IN_APP.format(channel=notice.channel)}
    return answer


def notifies_as_the_key(handler: Handler) -> Handler:
    """Wrap ``notify_owner``: on a server key's turn the key's message goes as this module says; every other
    turn is the handler's, unchanged."""
    @functools.wraps(handler)
    async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from core.security.surface import server_key_principal, server_key_turn

        if not server_key_turn():
            return await handler(db, workspace_id, params)
        principal = server_key_principal()
        if not principal:  # a key's turn names its key; none named sends nothing
            return _refused(NOT_COUNTED)
        return await notify_as_the_key(db, workspace_id, dict(params or {}), principal)
    return wrapped


__all__ = ["BAD_URGENCY", "DEFAULT_SUBJECT", "KEY_LINK", "KEY_MESSAGE_EVENT", "MESSAGE_MAX_CHARS",
           "MESSAGE_REQUIRED", "MESSAGE_TOO_LONG", "NOTICES_LOCK_KEY", "NOTICES_PER_KEY_PER_HOUR",
           "NOT_A_KEYS_CHANNEL", "NOT_COUNTED",
           "NO_TICKET", "OVER_THE_CAP", "SENT_BY_A_KEY", "SENT_BY_NAME", "SUBJECT_MAX_CHARS", "SUBJECT_TOO_LONG",
           "KeyNotice", "key_notice_refusal", "notifies_as_the_key", "notify_as_the_key", "outside_text",
           "post_the_notice", "sent_by", "slack_plain", "the_notice", "where_it_goes"]
