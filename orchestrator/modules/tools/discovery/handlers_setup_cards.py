"""Track B (IDEA-068): ``platform_show_setup_card`` handler.

Mirrors ``handlers_model_keys.show_key_card``: refuses any secret-shaped parameter immediately
(never echoed or logged), checks workspace-admin permission for the driving user, validates the
requested ``credential_type`` against the server-pinned ``SETUP_MANIFESTS`` registry, and returns
a sanitized ``setup_card`` payload that ``consumers.chatbot.turn_parts`` emits as a
``setup_connection@1`` part.
"""
from __future__ import annotations

import logging
from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.admin_refusals import admin_refusal
from modules.tools.discovery.handlers_model_keys import _for_a_person_who_may_not
from modules.tools.execution.key_card import key_shaped_parameter
from modules.tools.execution.setup_card import (
    SETUP_CARD_NAME,
    SETUP_MANIFESTS,
    SETUP_SECRET_IN_CHAT,
    SHOW_SETUP_CARD,
    normalize_credential_type,
    sanitize_reason,
    sanitize_slot_name,
    setup_card_part,
)

logger = logging.getLogger(__name__)

CODE_SECRET_IN_CHAT = "secret_in_chat"
CODE_NOT_ALLOWED = "not_allowed"
CODE_UNSUPPORTED_TYPE = "unsupported_credential_type"

MAY_NOT_SETUP = admin_refusal(SHOW_SETUP_CARD)
UNSUPPORTED_TYPE_MSG = (
    "That integration does not have a guided setup card yet. Supported guided setup types are: "
    + ", ".join(sorted(SETUP_MANIFESTS))
    + ". Add other credentials in Settings → Credentials."
)
SHOWN_SETUP = (
    "The guided setup card for {label} is on the reply below. The person follows the steps and pastes "
    "their credentials directly into the encrypted card — never into the chat. Tell them the card is "
    "below; never ask them to paste a token or private key into chat."
)


def _refused(code: str, sentence: str) -> Dict[str, Any]:
    return {"success": False, "name": SETUP_CARD_NAME, "error_code": code, "error": sentence}


async def show_setup_card(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Offer a server-pinned guided setup card for one supported credential type."""
    if key_shaped_parameter(params) is not None:
        logger.warning(
            "[setup-card] refused a call with a secret-shaped parameter in workspace %s; nothing kept",
            workspace_id,
        )
        return _refused(CODE_SECRET_IN_CHAT, SETUP_SECRET_IN_CHAT)
    if await run_in_threadpool(_for_a_person_who_may_not, db, workspace_id, params):
        return _refused(CODE_NOT_ALLOWED, MAY_NOT_SETUP)
    canonical = normalize_credential_type(params.get("credential_type"))
    if canonical is None:
        return _refused(CODE_UNSUPPORTED_TYPE, UNSUPPORTED_TYPE_MSG)
    reason = sanitize_reason(params.get("reason"))
    slot_name = sanitize_slot_name(params.get("slot_name"))
    card = setup_card_part({
        "credential_type": canonical,
        "slot_name": slot_name,
        "reason": reason,
    })
    if card is None:
        return _refused(CODE_UNSUPPORTED_TYPE, UNSUPPORTED_TYPE_MSG)
    return {
        "success": True,
        "name": SETUP_CARD_NAME,
        "setup_card": card,
        "message": SHOWN_SETUP.format(label=card["display_name"]),
    }


__all__ = ["MAY_NOT_SETUP", "SHOWN_SETUP", "UNSUPPORTED_TYPE_MSG", "show_setup_card"]
