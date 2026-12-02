"""Named models for Azure OpenAI: a workspace's own deployments (PRD-287 US-204, D13, D24).

On Azure OpenAI a model is called by the name of the customer's own deployment, so Automatos cannot
list Azure's models: the person names each deployment and says which model it runs. A named deployment
is an ``llm_models`` row on the ``azure`` route that carries the workspace's id, kept by the same rules
as a model on your own model server (``core/llm/own_server_models.py``: one name per workspace, another
workspace's row never seen, changed, removed or called). This module holds only what is Azure's own:

- **Which model it runs** is kept in ``model_family`` (``LLMModelOut.model_family``), so the answer the
  screens already read shows it.
- **Its facts are borrowed** from OpenRouter's cache row for that model, through the Anthropic sync's own
  lookup (``openrouter_twin``), as the keyed lists borrow (``core/services/keyed_catalog_sync.py``): the
  size, the price, tools, vision, streaming and the facts. A name with a vendor prefix (``openai/gpt-4o``)
  is looked up as written; a bare name as OpenAI's (``openai/<name>``, Azure OpenAI's own models are
  OpenAI's), then as written. Only an exact match counts.
- **With no such entry** the price, the abilities and the facts stay empty (not known, never guessed),
  and the size is what the person typed, judged by the one size rule (``own_server_models.size_refusal``),
  else empty (0, "not published"). Where the entry states a size, that size is used.
- **Only on the workspace's own key.** A deployment is named, changed or removed only while the workspace
  calls Azure on its own key (``no_own_key_sentence``), and a call to it runs only on that key
  (``own_server_models.refuse_a_model_not_added``): never on the install's Azure.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.llm import own_server_models as own
from core.llm import providers as registry
from core.models.openrouter_cache import OpenRouterModelCache
from core.services.anthropic_catalog_sync import openrouter_twin
from core.services.keyed_catalog_sync import borrowed_values
from core.services.model_facts import facts_from_cache

AZURE = "azure"
OPENAI_VENDOR = "openai"  # Azure OpenAI's own models are OpenAI's: a bare name is looked up as one
MAX_BASE_MODEL_LENGTH = 100  # ``llm_models.model_family``
EMPTY_SIZE = 0  # "not published", as a keyed list's row with no stated size
NOT_KNOWN: Dict[str, Any] = {
    "input_cost_per_1k_tokens": None,
    "output_cost_per_1k_tokens": None,
    "supports_functions": None,
    "supports_vision": None,
    "supports_streaming": True,
    "pricing_updated_at": None,
    "input_modalities": None,
    "supports_json_mode": None,
    "supports_reasoning": None,
}

NOT_NAMED_HERE = "That deployment is not one this workspace named."
NAME_REQUIRED = "Give the deployment's name as Azure shows it."
# The most deployments one workspace may name: each is a catalogue row and an install row of its own. Far
# above the deployments one Azure resource is used with in practice, and under the most models the "models
# on your server" list shows (``own_server_limits.MAX_LISTED_MODELS``, 500).
MAX_DEPLOYMENTS_PER_WORKSPACE = 200
TOO_MANY = (f"This workspace has named {MAX_DEPLOYMENTS_PER_WORKSPACE} deployments, the most it may. "
            "Remove one it no longer uses first.")
BASE_MODEL_REQUIRED = "Say which model this deployment runs, for example gpt-4o."
# A deployment is named only on the workspace's own Azure key: its name and its model are the resource owner's.
NO_OWN_KEY = "Add your own Azure OpenAI key in Settings → Model keys, with Use my key on, first."
NO_OWN_KEY_KEYS_KEPT_TO_INSTALL = ("A deployment is named on a workspace's own Azure OpenAI key, and this "
                                   "install's administrator sets the keys.")


def no_own_key_sentence() -> str:
    """Why a workspace with no Azure key of its own names, changes or removes no deployment, worded for
    whether it may add one (``providers.workspace_keys_allowed``)."""
    return NO_OWN_KEY if registry.workspace_keys_allowed() else NO_OWN_KEY_KEYS_KEPT_TO_INSTALL


def twin_ids(base_model: str) -> list:
    """The OpenRouter ids to try for the model a deployment runs, best first."""
    if "/" in base_model:
        return [base_model]
    return list(dict.fromkeys([registry.openrouter_model_id(OPENAI_VENDOR, base_model), base_model]))


def catalogue_entry(db: Session, base_model: str) -> Optional[OpenRouterModelCache]:
    """OpenRouter's cache row for the model a deployment runs, matched exactly, or None."""
    return openrouter_twin(db, base_model, twin_ids(base_model))


def _positive(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def typed_size(context_window: Optional[int], max_output_tokens: Optional[int]) -> Tuple[Dict[str, int], Optional[str]]:
    """(the size a person typed, why it is refused or None). Nothing typed is the empty size. The most it
    may write left out is the default (``own_server_models.default_max_output_tokens``)."""
    if context_window is None and max_output_tokens is None:
        return {"context_window": EMPTY_SIZE, "max_output_tokens": EMPTY_SIZE}, None
    if max_output_tokens is None:
        max_output_tokens = own.default_max_output_tokens(_positive(context_window) or EMPTY_SIZE)
    refusal = own.size_refusal(context_window, max_output_tokens)
    return {"context_window": context_window or EMPTY_SIZE, "max_output_tokens": max_output_tokens}, refusal


def deployment_size(entry: Optional[OpenRouterModelCache], context_window: Optional[int],
                    max_output_tokens: Optional[int]) -> Tuple[Dict[str, int], Optional[str]]:
    """(the size of a deployment, why a typed size is refused or None): the catalogue entry's where it has
    one, never judged; with no entry what the person typed (:func:`typed_size`)."""
    if entry is None:
        return typed_size(context_window, max_output_tokens)
    return {
        "context_window": _positive(getattr(entry, "context_length", None)) or EMPTY_SIZE,
        "max_output_tokens": _positive(getattr(entry, "max_completion_tokens", None)) or EMPTY_SIZE,
    }, None


def borrowed(entry: Optional[OpenRouterModelCache]) -> Dict[str, Any]:
    """The price, abilities and facts a deployment takes from its catalogue entry; with none, each one
    empty (``NOT_KNOWN``), so a deployment changed to a model with no entry keeps nothing of the last."""
    words = {"description": getattr(entry, "description", None), "category": getattr(entry, "category", None)}
    return {**NOT_KNOWN, **borrowed_values(entry), **facts_from_cache(entry), **words}


def deployment_values(base_model: str, entry: Optional[OpenRouterModelCache], size: Dict[str, int],
                      display_name: str) -> Dict[str, Any]:
    """The columns a deployment's add or change writes: which model it runs, its size, what it borrows."""
    return {"model_family": base_model, "display_name": display_name, **size, **borrowed(entry)}


def new_deployment_fields(model_id: str, values: Dict[str, Any], workspace_id: Optional[UUID]) -> Dict[str, Any]:
    """Every column of a new deployment row: on the ``azure`` route, the deployment's name as Azure has
    it, active, ``sourcing`` the registry kind, this workspace's; with no workspace, the install's (a
    deployment a system admin names on the install's own Azure, ``core/llm/install_azure_deployments.py``)."""
    spec = registry.get_spec(AZURE)
    return {
        "provider": AZURE,
        "serving_provider": AZURE,
        "model_id": model_id,
        "external_id": model_id,
        "status": own.ACTIVE,
        "sourcing": spec.kind if spec else registry.KIND_DIRECT,
        "capabilities": {},
        "recommended_for": [],
        "tags": [AZURE],
        "workspace_id": workspace_id,
        **values,
    }


def size_inputs_for_change(row: Any, base_model: str, given: Dict[str, Optional[int]]) -> Tuple[Optional[int], Optional[int]]:
    """(window, most it may write) a change of ``row`` judges as typed: each part ``given`` holds as given
    (None resets the most it may write to the default); a part left out is the row's own while the
    deployment keeps its model, else nothing, so a size that came with another model is never carried."""
    keeps_model = base_model == row.model_family
    parts = []
    for name in ("context_window", "max_output_tokens"):
        if name in given:
            parts.append(given[name])
        else:
            parts.append(_positive(getattr(row, name, None)) if keeps_model else None)
    return parts[0], parts[1]


def shown_name(display_name: Optional[str], model_id: str) -> str:
    """The name a deployment is shown by: the one given, else its own name."""
    return (display_name or "").strip() or model_id


__all__ = [
    "AZURE", "BASE_MODEL_REQUIRED", "EMPTY_SIZE", "MAX_BASE_MODEL_LENGTH", "MAX_DEPLOYMENTS_PER_WORKSPACE",
    "NAME_REQUIRED", "NOT_KNOWN", "TOO_MANY",
    "NOT_NAMED_HERE", "NO_OWN_KEY", "NO_OWN_KEY_KEYS_KEPT_TO_INSTALL", "borrowed", "catalogue_entry",
    "deployment_size", "deployment_values", "new_deployment_fields", "no_own_key_sentence", "shown_name",
    "size_inputs_for_change", "twin_ids", "typed_size",
]
