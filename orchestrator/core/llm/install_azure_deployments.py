"""Deployments on the install's own Azure OpenAI, named by a system admin (PRD-287 US-307, D29).

A workspace names the deployments on an Azure it calls with its own key (US-204,
``core/llm/azure_deployments.py``). An install that runs on an Azure key of its own had no Azure model to
offer; here a system admin names deployments on the install's Azure, for every workspace of the install.

- **An install's deployment is an ``llm_models`` row on the ``azure`` route with no workspace.** The unique
  rule on (``serving_provider``, ``model_id``, ``workspace_id``), NULLs not distinct, holds a name once for
  the install; a workspace's deployment of the same name is no clash. It is installed for nobody: every
  workspace lists it (``own_server_models.listed_clause``) and can choose it (``named_row``).
- **Its facts are borrowed as a workspace's are** (``azure_deployments.catalogue_entry``, ``deployment_size``,
  ``deployment_values``): it is priced and sized from the model the admin says it is.
- **Named only while the install can call Azure itself** (:func:`install_can_call`): its own endpoint
  (``AZURE_OPENAI_ENDPOINT``) and a key the resolver's install lanes find (``provider_access.install_lanes``:
  the operator workspace, the credential store, the environment). Under an install lock the lock decides.
- **Which row serves a call.** A workspace's own deployment of a name stays its own, on its own key: the
  readers take it first for a call on that key, and a call to it off that key is refused
  (``own_server_models.refuse_a_model_not_added``). The install's row serves every other call of the name,
  and prices and sizes it (``own_server_models.deployment_row``).
- **Not removed while it serves an agent** (:func:`agents_served`): any agent of any workspace saved on it (found by its model id in SQL, never by loading every agent),
  except in a workspace that named its own deployment of that name. The answer gives counts only, never
  an agent's or a workspace's name: a system admin of a hosted install is not a member of those workspaces.
- **What this process keeps** (:func:`forget_install_deployment`): the windows kept for the name, for every
  workspace (``deployment_window.forget_every_deployment_window``). "This workspace has not named this
  deployment" (``own_server_models._not_named``) is about the workspace's own rows only, so an install's
  row never changes it, and it is kept as before.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from core.llm import azure_deployments as azure
from core.llm import own_server_models as own
from core.llm import providers as registry

AZURE = azure.AZURE
# The most deployments a system admin may name on the install's Azure: each is a catalogue row every
# workspace lists. The same bound as one workspace's (``MAX_DEPLOYMENTS_PER_WORKSPACE``).
MAX_INSTALL_DEPLOYMENTS = 200
TOO_MANY = ("This install has named {limit} deployments on its own Azure OpenAI, the most it may. Remove one "
            "no agent uses first.")
INSTALL_CANNOT_CALL = ("This install has no Azure OpenAI of its own to name a deployment on. Set its key and its "
                       "endpoint (AZURE_OPENAI_ENDPOINT) first.")
ACCESS_UNKNOWN = "Whether this install can call Azure OpenAI could not be checked just now. Try again."
NOT_THE_INSTALLS = "That deployment is not one this install named."
ALREADY_NAMED = "This install has already named {model_id}."
IN_USE = "{model_id} is the model of {agents} in {workspaces}. Give them another model first."
AGENT_NOUNS = ("agent", "agents")
WORKSPACE_NOUNS = ("workspace", "workspaces")


def install_can_call(db: Session) -> bool:
    """Can the install itself call Azure: its own endpoint, and a key one of its install lanes holds?
    Raises when a key store cannot be read: the caller words an unknown answer."""
    if not registry.install_endpoint(AZURE):
        return False
    from services.provider_access import install_lanes

    return AZURE in install_lanes(db, [AZURE])


def _install_query(db: Session):
    from core.models.core import LLMModel

    return db.query(LLMModel).filter(LLMModel.serving_provider == AZURE, own.install_rows_clause())


def install_rows(db: Session) -> List[Any]:
    """The deployments named on the install's Azure, by name."""
    from core.models.core import LLMModel

    return _install_query(db).order_by(LLMModel.model_id).all()


def install_row(db: Session, row_id: int) -> Any:
    """The install's deployment with this id, or None (a workspace's row, or another provider's, is never it)."""
    from core.models.core import LLMModel

    return _install_query(db).filter(LLMModel.id == row_id).first()


def _row_of_name(db: Session, model_id: str) -> Any:
    from core.models.core import LLMModel

    return _install_query(db).filter(LLMModel.model_id == model_id).first()


def name_taken_sentence(db: Session, model_id: str) -> Optional[str]:
    """Why ``model_id`` cannot be named on the install, or None: the install already named it and it is
    active. A workspace's deployment of the name is no clash."""
    held = _row_of_name(db, model_id)
    return ALREADY_NAMED.format(model_id=model_id) if held is not None and held.status == own.ACTIVE else None


def room_refusal(db: Session) -> Optional[str]:
    """Why the install may name no more deployments, or None."""
    if _install_query(db).count() >= MAX_INSTALL_DEPLOYMENTS:
        return TOO_MANY.format(limit=MAX_INSTALL_DEPLOYMENTS)
    return None


def add_install_deployment(db: Session, model_id: str, values: Dict[str, Any]) -> Any:
    """The install's deployment ``model_id`` with ``values`` (``azure.deployment_values``): a new row with no
    workspace, or the install's row of that name a lock set inactive, active again. Flushed, not committed."""
    fields = azure.new_deployment_fields(model_id, values, None)
    held = _row_of_name(db, model_id)
    if held is None:
        return own.insert_row(db, fields)
    for column, value in fields.items():
        setattr(held, column, value)
    db.flush()
    return held


def _workspaces_with_their_own(db: Session, model_id: str) -> set:
    """The workspaces that named an active deployment ``model_id`` themselves: the install's row serves none
    of their agents (on their own key their own row does; off it the call is refused)."""
    from core.models.core import LLMModel

    rows = (db.query(LLMModel.workspace_id)
            .filter(LLMModel.serving_provider == AZURE, LLMModel.model_id == model_id,
                    LLMModel.workspace_id.isnot(None), LLMModel.status == own.ACTIVE)
            .all())
    return {row[0] for row in rows}


def agents_served(db: Session, model_id: str) -> Tuple[int, int]:
    """(agents, workspaces): how many agents of the install are saved on ``model_id`` on Azure and served by
    the install's row, and in how many workspaces. The database narrows to agents whose stored model id is
    ``model_id`` (the portable JSON key read, ``as_string``); the provider is checked here, an alias counting.
    Only each such agent's workspace and model config are read."""
    from core.models.core import Agent

    their_own = _workspaces_with_their_own(db, model_id)
    saved = (db.query(Agent.workspace_id, Agent.model_config)
             .filter(Agent.model_config["model_id"].as_string() == model_id).all())
    served = [workspace for workspace, model_config in saved
              if workspace not in their_own and own.names_this_model(model_config, model_id, AZURE)]
    return len(served), len({workspace for workspace in served if workspace is not None})


def _counted(count: int, nouns: Tuple[str, str]) -> str:
    return f"{count:,} {nouns[0] if count == 1 else nouns[1]}"


def in_use_sentence(model_id: str, agents: int, workspaces: int) -> str:
    """Why an install's deployment in use is not removed: how many agents, in how many workspaces, no names."""
    return IN_USE.format(model_id=model_id, agents=_counted(agents, AGENT_NOUNS),
                         workspaces=_counted(workspaces, WORKSPACE_NOUNS))


def forget_install_deployment(model_id: str) -> None:
    """Drop what this process keeps that an install's deployment ``model_id`` answers: its window, for every
    workspace. Another process keeps its windows until they expire (``CONTEXT_WINDOW_CACHE_TTL_SECONDS``),
    as for a workspace's deployment."""
    from core.llm.deployment_window import forget_every_deployment_window

    forget_every_deployment_window(AZURE, model_id)


__all__ = [
    "ACCESS_UNKNOWN", "ALREADY_NAMED", "INSTALL_CANNOT_CALL", "IN_USE", "MAX_INSTALL_DEPLOYMENTS",
    "NOT_THE_INSTALLS", "TOO_MANY", "add_install_deployment", "agents_served", "forget_install_deployment",
    "in_use_sentence", "install_can_call", "install_row", "install_rows", "name_taken_sentence", "room_refusal",
]
