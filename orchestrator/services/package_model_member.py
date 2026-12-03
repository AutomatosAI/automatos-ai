"""A package's model member: what the install says about it, installing nothing (PRD-287 §4.7, US-404).

A package may list a model (``members: [{"type": "llm", "ref": "<model id>"}]``). No installer adds a
``workspace_models`` row (D10): a model is usable where the workspace can call its provider, and the
quarantine and the owner's limit are the workspace's own choices. So the member's answer only says where
the model stands here, with a stable status and a plain sentence:

- ``no_install_needed``: this workspace can choose it for an agent already;
- ``needs_key``: its provider is closed to this workspace (no key, no credits, own key only, a refused key),
  with the sentence a refused model save gives (``model_choice.refusal_sentence``, the no-key sentence
  where a key of the workspace's own would open it);
- ``not_in_catalogue``: this install's model list does not hold it;
- any other rule's own code (the install lock, the quarantine, the limit), with that rule's sentence.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

from sqlalchemy.orm import Session

from services import provider_access
from services.agent_install_model import CLOSED_PROVIDER_CODES, choice_bar, route_words
from services.model_choice import refusal_sentence

STATUS_NO_INSTALL_NEEDED = "no_install_needed"
STATUS_NEEDS_KEY = "needs_key"
STATUS_NOT_IN_CATALOGUE = "not_in_catalogue"
NOT_INSTALLED = "Nothing is installed for {route}: {why}"
WHY_CHOOSABLE = "this workspace can already give it to an agent."
WHY_NOT_IN_CATALOGUE = "it is not in this install's model list."


def model_member_answer(db: Session, workspace_id: Any, ref: str) -> Tuple[str, str, str]:
    """(name, status, sentence) for a package's model member ``ref`` (a model id) in ``workspace_id``."""
    from api.llm_marketplace import route_for_workspace

    row = route_for_workspace(db, ref, None, workspace_id)
    if row is None:
        return ref, STATUS_NOT_IN_CATALOGUE, NOT_INSTALLED.format(route=ref, why=WHY_NOT_IN_CATALOGUE)
    route = route_words(row.serving_provider, row.model_id)
    bar = choice_bar(db, workspace_id, row)
    if bar is None:
        return row.model_id, STATUS_NO_INSTALL_NEEDED, NOT_INSTALLED.format(route=route, why=WHY_CHOOSABLE)
    if bar.code in CLOSED_PROVIDER_CODES:
        access = provider_access.workspace_provider_access(db, workspace_id).get(row.serving_provider)
        return row.model_id, STATUS_NEEDS_KEY, refusal_sentence(row, access)
    return row.model_id, bar.code, _barred(route, bar.message)


def _barred(route: str, message: Optional[str]) -> str:
    return NOT_INSTALLED.format(route=route, why=message or "")


__all__ = [
    "STATUS_NEEDS_KEY", "STATUS_NOT_IN_CATALOGUE", "STATUS_NO_INSTALL_NEEDED", "model_member_answer",
]
