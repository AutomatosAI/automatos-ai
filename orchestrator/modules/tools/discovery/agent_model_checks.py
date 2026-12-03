"""The checks Auto's agent create and update run on a model they are asked to set (F141, PRD-287 US-501).

Every chat writer of an agent's model asks what the Model tab asks:

* the catalogue has the id, and its provider still offers it (F141, PRD-223 W1, PRD-239 S5);
* the policy gate (PRD-223) allows it;
* the save's own rule for a CHANGE (``services.model_choice.change_refusal``, which the Model tab's save
  runs): inside the owner's limit, on the lane its deployment belongs to, and on a provider this workspace
  can call. The rule is called, never copied, so the tool and the save refuse with the same sentence.

A model refused because its provider needs a key the person could add here carries the key card's offer
(``key_card_offer``): Auto may call ``platform_show_key_card`` for that provider. The key itself is never
asked for in the chat.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from sqlalchemy.orm import Session

# Where to look for a model Auto can set: the listing that reads what the model popup reads.
LISTS_THE_MODELS = "platform_list_llms"
NOT_OFFERED_WAY_OUT = f"Use a model that {LISTS_THE_MODELS} lists."


def model_not_offered(route: Any, model_id: str) -> Optional[str]:
    """Why an agent cannot run on ``model_id``, given its catalogue ``route``; None when it can. An id the
    catalogue does not have, or a route its provider no longer offers, never becomes an agent's model."""
    if route is None:
        return f"Model '{model_id}' is not in the catalog"
    if (getattr(route, "status", None) or "active") == "deprecated":
        from core.llm import providers as registry

        spec = registry.get_spec(route.serving_provider)
        return f"Model '{model_id}' is no longer offered by {spec.label if spec else route.serving_provider}"
    return None


def _key_opens(access: Any) -> bool:
    """Would a key of the workspace's own open this provider? It is closed for want of one (no key, own key
    only) or for a key its provider refused, and the install lets a workspace save keys."""
    from core.llm import providers as registry
    from services.provider_access import REASON_KEY_REFUSED, REASON_NO_KEY, REASON_OWN_KEY_ONLY

    if access is None or access.is_callable:
        return False
    if access.reason not in (REASON_NO_KEY, REASON_OWN_KEY_ONLY, REASON_KEY_REFUSED):
        return False
    return registry.workspace_keys_allowed()


def key_card_offer(provider: str, access: Any) -> Optional[Dict[str, str]]:
    """The key card's offer for a provider a key would open, where ``POST /api/keys`` would take a key for
    it; else None. Names the provider and the next step, never a key."""
    from api.user_api_keys import key_save_refusal
    from core.llm.no_key import provider_label
    from modules.tools.execution.key_card import SHOW_KEY_CARD

    if not _key_opens(access) or key_save_refusal(provider) is not None:
        return None
    return {
        "key_card_provider": provider,
        "next_step": (f"You may offer the key card: call {SHOW_KEY_CARD} with provider '{provider}' so the "
                      f"person can add a key for {provider_label(provider)} here. Never ask them to type a key "
                      "into the chat."),
    }


def model_change_refusal(db: Session, workspace_id: Any, model: Any, *, current: Tuple[Any, Any],
                         requested_provider: Optional[str]) -> Optional[Dict[str, Any]]:
    """The failure a CHANGE to ``model`` is refused with, by the save's own rule (``change_refusal``), or
    None. Refused because a key would open its provider, it carries the key card's offer."""
    from services import provider_access
    from services.model_choice import change_refusal, refusal_sentence

    sentence = change_refusal(db, workspace_id, model, current=current, requested_provider=requested_provider)
    if sentence is None:
        return None
    refused: Dict[str, Any] = {"success": False, "error": sentence}
    access = provider_access.workspace_provider_access(db, workspace_id).get(model.serving_provider)
    if access is None or sentence != refusal_sentence(model, access):
        return refused  # the limit, or a deployment off its lane: a key would not open it
    offer = key_card_offer(model.serving_provider, access)
    return {**refused, **offer} if offer else refused


def _is_auto(agent: Any) -> bool:
    return agent.name == "Auto" and bool(getattr(agent, "is_system_agent", False))


def validate_update_model(db: Session, workspace_id: Any, agent: Any, params: Dict[str, Any]):
    """F141: a new model is checked before anything changes, as create_agent and the Model tab check it.
    Returns ``(route, error)``: ``error`` is a ready-to-return failure, or None when there is no
    ``model_id`` edit or it passes."""
    model_id = params.get("model_id")
    if not model_id:
        return None, None
    from api.llm_marketplace import route_for_workspace
    from core.llm.model_policy import check_model_for_agent
    from services.model_choice import current_route

    route = route_for_workspace(db, model_id, params.get("provider"), workspace_id)  # PRD-285: the serving server's row
    not_offered = model_not_offered(route, model_id)
    if not_offered:
        current = (agent.model_config or {}).get("model_id") or "the default model"
        return None, {"success": False,
                      "error": f"{not_offered}, so '{agent.name}' keeps {current}. {NOT_OFFERED_WAY_OUT}"}
    allowed, reason = check_model_for_agent(db, workspace_id, model_id, orchestrator_seat=_is_auto(agent),
                                            provider=route.serving_provider)
    if not allowed:
        return None, {"success": False, "error": f"Model rejected: {reason}"}
    refused = model_change_refusal(db, workspace_id, route, current=current_route(agent.model_config),
                                   requested_provider=params.get("provider"))
    return (None, refused) if refused else (route, None)


__all__ = ["LISTS_THE_MODELS", "NOT_OFFERED_WAY_OUT", "key_card_offer", "model_change_refusal",
           "model_not_offered", "validate_update_model"]
