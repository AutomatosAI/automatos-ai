"""PRD-299 US-202 (section 5.5): a server key's call that needs a person waits for one.

On a server key's turn (``core.security.surface.server_key_turn``) an action that asks for confirmation,
or one on ``WAITS_FOR_A_PERSON``, never runs on the key's call. The confirmation gate
(``confirmation_gate``) raises its ask, whatever the full-autonomy dial says, and this module holds the
rules that ask follows:

- **Its own card.** ``tool_grants.tool_call_subject_id`` keys the call by the asking key as well
  (``tool_grants.asked_by_a_key``), so a person's yes to the same call in their chat never opens the key's,
  and one key's yes never opens another key's.
- **Opened only by its resume.** On a key's turn the gate consumes a yes only on the resume of the very
  grant a person approved (``opens_on_this_call``: the server-set ``click_resume.RESUMED_GRANT``), and
  then single-use: one yes, one run. A key calling the same thing again raises the ask again.
- **Named on the card.** The grant records who asked, server-set (``asked_by``: the kind ``api_key`` and the
  key's principal), and its reason opens with the key's name (``said_by``), which is what the approvals page
  and the notice show the person who decides.
- **A cap.** A key holds at most ``MAX_PENDING_ASKS_PER_KEY`` pending asks; the next new one is refused
  and makes no grant (``refused_over_the_cap``). Asking again for a call already waiting is that same ask.
  One key's asks are counted one at a time (``ONE_KEYS_ASKS``, a lock held to the end of the call's
  transaction), so two of its calls at once cannot both pass a count that only one of them fits under:
  the call that finds another of its key's asks being counted is told to try again, and waits for nothing.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, NamedTuple, Optional
from uuid import UUID

logger = logging.getLogger(__name__)

MAX_PENDING_ASKS_PER_KEY = 20
# One key's asks, one at a time: a transaction lock named for the key, taken only if it is free.
ONE_KEYS_ASKS = "SELECT pg_try_advisory_xact_lock(hashtext(:key))"
ASKS_LOCK_KEY = "key-asks:{principal}"
ASKED_BY = "asked_by"
KEY_LANE = "api_key"  # the grant's ``details.lane`` for a key's ask
KEY_NAME_CHARS = 80
PRINCIPAL_PREFIX = "sdk:"
OVER_THE_CAP = (
    f"This key already has {MAX_PENDING_ASKS_PER_KEY} approvals waiting for a person, so nothing was asked. "
    "Ask again once a person has decided some of them in Studio."
)
CAP_UNREAD = "This action needs a person's approval, and it could not be asked for just now. Try again later."
SAID_BY_NAME = "A server key, '{name}', asked for this. "
SAID_BY_A_KEY = "A server key asked for this. "


class KeyAsker(NamedTuple):
    """The server key a call's ask is made by: its principal (``sdk:<id>``) and its name, if found."""

    principal: str
    name: Optional[str]


def asking_key() -> Optional[str]:
    """The principal of the server key whose turn this is, or None on any other turn."""
    from core.security.surface import server_key_principal

    return server_key_principal()


def a_key_must_ask(action_def: Any) -> bool:
    """On a server key's turn, whether ``action_def`` waits for a person: it asks for confirmation, or it is
    on ``WAITS_FOR_A_PERSON``, and it is not one the owner lets a key's call run (``LIVE_ON_A_KEYS_CALL``). False on
    every other turn, whose rules are unchanged."""
    from core.security.server_key_actions import WAITS_FOR_A_PERSON
    from core.security.server_key_route_actions import LIVE_ON_A_KEYS_CALL
    from core.security.surface import server_key_turn

    if action_def is None or not server_key_turn() or action_def.name in LIVE_ON_A_KEYS_CALL:
        return False
    return bool(action_def.requires_confirmation) or action_def.name in WAITS_FOR_A_PERSON


def opens_on_this_call(db: Any, workspace_id: Any, action: str, params: Any, caller_context: Any) -> bool:
    """Whether the gate may consult a yes for this call: always off a key's turn; on a key's turn only on
    the resume of the grant a person approved for exactly this call (``click_resume.on_the_click``)."""
    from core.security.surface import server_key_turn

    if not server_key_turn():
        return True
    from modules.tools.discovery.click_resume import on_the_click

    return on_the_click(db, workspace_id, action, params, caller_context)


def a_keys_call() -> bool:
    """Whether the call is a server key's: its yes is single-use."""
    from core.security.surface import server_key_turn

    return server_key_turn()


def the_asking_key(db: Any, workspace_id: Any) -> Optional[KeyAsker]:
    """The server key asking on this turn, with its name read from its row; None on any other turn. A name
    that cannot be read leaves the card saying a server key asked, unnamed."""
    principal = asking_key()
    if principal is None:
        return None
    try:
        return KeyAsker(principal, key_name(db, workspace_id, principal))
    except Exception:  # noqa: BLE001 — the card still says a key asked; the name is only missing
        logger.exception("[key-asks] could not read the name of %s", principal)
        return KeyAsker(principal, None)


def key_name(db: Any, workspace_id: Any, principal: str) -> Optional[str]:
    """The name of the workspace's key ``principal`` names, from its row, or None."""
    from core.models.sdk_api_keys import SdkApiKey

    key_id = key_id_of(principal)
    if key_id is None:
        return None
    row = (db.query(SdkApiKey.name)
           .filter(SdkApiKey.id == key_id, SdkApiKey.workspace_id == UUID(str(workspace_id))).first())
    name = str(row[0]).strip() if row and row[0] else ""
    return name[:KEY_NAME_CHARS] or None


def key_id_of(principal: Any) -> Optional[UUID]:
    """The key id a principal (``sdk:<id>``) names, or None."""
    text = str(principal or "")
    if not text.startswith(PRINCIPAL_PREFIX):
        return None
    try:
        return UUID(text[len(PRINCIPAL_PREFIX):])
    except ValueError:
        return None


def said_by(asker: Optional[KeyAsker]) -> str:
    """The words the card's reason opens with when a key asked; "" otherwise."""
    if asker is None:
        return ""
    return SAID_BY_NAME.format(name=asker.name) if asker.name else SAID_BY_A_KEY


def asked_by(asker: Optional[KeyAsker]) -> Dict[str, Any]:
    """What the grant's ``details`` record of a key's ask (server-set, never from a parameter): the kind of
    asker, the key and the words its reason opens with; {} when no key asked."""
    if asker is None:
        return {}
    from core.auth.server_key_gate import API_KEY_FILER

    return {ASKED_BY: {"kind": API_KEY_FILER, "key": asker.principal, "said": said_by(asker)}}


def asking_key_of(grant: Any) -> Optional[str]:
    """The principal of the server key that asked for ``grant``, from its server-set details; None when a
    person or an agent asked."""
    from core.auth.server_key_gate import API_KEY_FILER

    details = getattr(grant, "details", None)
    asker = details.get(ASKED_BY) if isinstance(details, dict) else None
    if not isinstance(asker, dict) or asker.get("kind") != API_KEY_FILER:
        return None
    key = asker.get("key")
    return str(key) if key else None


def refused_over_the_cap(db: Any, workspace_id: Any, action: str, params: Any) -> Optional[Dict[str, Any]]:
    """On a key's turn, the refusal of a new ask when the key already has ``MAX_PENDING_ASKS_PER_KEY``
    waiting; None when it may ask (or asks again for a call already waiting), and on any other turn. A
    count that cannot be read refuses: no grant is made that the cap could not see."""
    principal = asking_key()
    if principal is None:
        return None
    try:
        from sqlalchemy import text

        from modules.tools.execution.tool_grants import tool_call_subject_id

        mine = db.execute(text(ONE_KEYS_ASKS), {"key": ASKS_LOCK_KEY.format(principal=principal)}).scalar()
        waiting = pending_subjects(db, workspace_id, principal) if mine else frozenset()
        if mine and (len(waiting) < MAX_PENDING_ASKS_PER_KEY
                     or tool_call_subject_id(workspace_id, action, params) in waiting):
            return None
        reason = OVER_THE_CAP if mine else CAP_UNREAD
    except Exception:  # noqa: BLE001 — logged, and the call answers plainly; nothing is asked
        logger.exception("[key-asks] could not count the pending asks of %s; nothing asked", principal)
        reason = CAP_UNREAD
    logger.info("[key-asks] %s refused a new ask for %s: %s", principal, action, reason)
    return {"success": False, "error": reason, "action": action}


def pending_subjects(db: Any, workspace_id: Any, principal: str) -> frozenset:
    """The subjects of the tool-call asks ``principal`` has waiting (pending, not past their expiry)."""
    from sqlalchemy import or_

    from core.models.approval_grants import SUBJECT_TOOL_CALL, ApprovalGrant, GrantStatus

    now = datetime.now(timezone.utc)
    rows = (db.query(ApprovalGrant.subject_id)
            .filter(ApprovalGrant.workspace_id == UUID(str(workspace_id)),
                    ApprovalGrant.subject_type == SUBJECT_TOOL_CALL,
                    ApprovalGrant.status == GrantStatus.PENDING.value,
                    or_(ApprovalGrant.expires_at.is_(None), ApprovalGrant.expires_at > now),
                    ApprovalGrant.details[ASKED_BY]["key"].astext == principal)
            .all())
    return frozenset(row[0] for row in rows)


__all__ = ["ASKED_BY", "KEY_LANE", "MAX_PENDING_ASKS_PER_KEY", "OVER_THE_CAP", "KeyAsker", "a_key_must_ask",
           "a_keys_call", "asked_by", "asking_key", "asking_key_of", "key_id_of", "key_name", "opens_on_this_call",
           "pending_subjects", "refused_over_the_cap", "said_by", "the_asking_key"]
