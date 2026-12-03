"""``platform_show_key_card`` (PRD-287 US-501): Auto offers the key card for one model provider.

The action carries no key and takes no key. It names a provider and, optionally, the agent the key is for;
the card's reason line is written here from that agent's own row, never from anything the model wrote. On success the reply carries
one ``model_key@1`` part (``consumers.chatbot.turn_parts``), from which the web chat draws a card that saves
through ``POST /api/keys``, the Settings form's own route. A parameter shaped like a key refuses the call;
the value is never echoed, logged or kept.

It is refused, with a plain sentence, where the save would refuse the key before reading it:

* the person may not add a key: ``POST /api/keys`` needs ``workspace:manage`` (an owner or admin). The
  executor's admin gate refuses anyone else; here a call made for a named person is checked again, since
  the full-autonomy dial passes the gate for anyone, and a key card is for a person who can save it;
* the install keeps keys to itself (D14, ``WORKSPACE_KEYS_ALLOWED`` off);
* the provider cannot take a saved key: not a chat provider of the registry, or an install lock refuses it.

Every answer names "the key card" as its subject (``name``), so a receipt never names a parameter.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional
from uuid import UUID

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.admin_refusals import admin_refusal
from modules.tools.execution.key_card import (
    KEY_CARD_NAME,
    KEY_IN_A_PARAMETER,
    REASON_MAX,
    SHOW_KEY_CARD,
    key_shaped_parameter,
    looks_like_a_key,
    one_line,
)

logger = logging.getLogger(__name__)

NOT_A_KEY_PROVIDER = ("That is not a model provider a key can be added for. platform_list_llms with "
                      "what_a_key_would_add names the providers a key would open.")
MAY_NOT_ADD = admin_refusal(SHOW_KEY_CARD)  # the admin gate's own words for this action
SHOWN = ("The key card for {label} is on the reply. The person types the key into the card, never into the "
         "chat; it saves to Settings → Models and is checked there. Tell them the card is below and why it "
         "helps; never ask for the key or repeat any of it.")
AGENT_NAME_MAX = 60   # an agent's name in the reason line, cut to one line
CODE_KEY_IN_CHAT = "key_in_chat"
CODE_NOT_ALLOWED = "not_allowed"
CODE_KEYS_KEPT = "keys_kept_to_install"
CODE_NO_SUCH_PROVIDER = "not_a_key_provider"
CODE_KEY_REFUSED_HERE = "key_not_taken"


def _refused(code: str, sentence: str) -> Dict[str, Any]:
    return {"success": False, "name": KEY_CARD_NAME, "error_code": code, "error": sentence}


def _for_a_person_who_may_not(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> bool:
    """On an install several people share, is the call made for someone who is not an owner or admin? The
    person is the one the executor injected (``_driving_user_id``), never a parameter the model wrote; a call
    made for nobody shows no card. On the single-operator install the operator owns its workspace, as the
    key route's own permission check reads it."""
    from core import editions
    from core.security.driving_user import driver_is_workspace_admin

    if not editions.current().multi_person or params.get("_driving_super_admin") is True:
        return False
    return not driver_is_workspace_admin(db, workspace_id, {"driving_user_id": params.get("_driving_user_id")})


def _provider_refusal(slug: Optional[str]) -> Optional[Dict[str, Any]]:
    """Why no key card is shown for ``slug``: no key at all here (D14), not a chat provider of the registry,
    or the key route's own refusal (an install lock); None when the save would take a key for it."""
    from api.user_api_keys import key_save_refusal
    from core.llm import providers as registry

    if not registry.workspace_keys_allowed():
        return _refused(CODE_KEYS_KEPT, registry.WORKSPACE_KEYS_REFUSED)
    if not slug or slug not in registry.chat_slugs():
        return _refused(CODE_NO_SUCH_PROVIDER, NOT_A_KEY_PROVIDER)
    refusal = key_save_refusal(slug)
    return _refused(CODE_KEY_REFUSED_HERE, refusal) if refusal else None


def _reason_for(db: Session, workspace_id: UUID, agent_id: Any) -> Optional[str]:
    """The card's reason line, written from the row of ``agent_id`` when it is an agent of this workspace:
    "So <name> can run on <model id>." (without the model part when the agent names none). None for no id,
    an id that is no agent here, or a line shaped like a key. Nothing the model wrote reaches it."""
    from core.models import Agent
    from services.workspace_default_model import agent_runs_on

    if isinstance(agent_id, bool) or not isinstance(agent_id, int):
        return None
    agent = db.query(Agent).filter(Agent.workspace_id == workspace_id, Agent.id == agent_id).first()
    name = one_line(getattr(agent, "name", None), AGENT_NAME_MAX)
    if agent is None or name is None:
        return None
    _, model_id = agent_runs_on(agent.model_config, None)
    line = one_line(f"So {name} can run on {model_id}." if model_id else f"So {name} can run.", REASON_MAX)
    return None if looks_like_a_key(line) else line


def _card(slug: str, reason: Optional[str]) -> Dict[str, Any]:
    from core.llm.byok_endpoint import endpoint_required
    from core.llm.no_key import provider_label

    return {"provider": slug, "label": provider_label(slug), "needs_address": bool(endpoint_required(slug)),
            "reason": reason}


async def show_key_card(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Offer the key card for one provider, or say plainly why not."""
    from core.llm import providers as registry

    if key_shaped_parameter(params) is not None:
        logger.warning("[key-card] refused a call with a key-shaped parameter in workspace %s; nothing of it is "
                       "kept", workspace_id)
        return _refused(CODE_KEY_IN_CHAT, KEY_IN_A_PARAMETER)
    if await run_in_threadpool(_for_a_person_who_may_not, db, workspace_id, params):
        return _refused(CODE_NOT_ALLOWED, MAY_NOT_ADD)
    typed = params.get("provider")
    slug = registry.normalize_slug(typed) if isinstance(typed, str) else None
    refused = _provider_refusal(slug)
    if refused is not None:
        return refused
    card = _card(slug, await run_in_threadpool(_reason_for, db, workspace_id, params.get("agent_id")))
    return {"success": True, "name": KEY_CARD_NAME, "key_card": card, "message": SHOWN.format(label=card["label"])}


__all__ = ["MAY_NOT_ADD", "NOT_A_KEY_PROVIDER", "SHOWN", "show_key_card"]
