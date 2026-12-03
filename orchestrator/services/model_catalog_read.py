"""The model catalogue read the model popup uses (PRD-287 §4.3, US-301).

``GET /api/marketplace/llm/catalog`` keeps its path, its filters and its paging. This module adds what the
popup needs, beside them:

* **the new parameters** (``CatalogChoice``): what the model is chosen for (``purpose``), only what the
  workspace can call (``callable_only``), what it accepts (``accepts``, from ``input_modalities``), what
  it can do (``can``), who pays (``who_pays``) and whether to show models without tool calling
  (``include_no_tools``, D6);
* **under the install lock**, the lock's models and nothing else (``lock_clause``), and no providers block;
* **each model judged** for the purpose asked (``services.model_choice``);
* **the providers block** (``provider_groups``): every chat provider in the registry, as this workspace
  can call it, with its key's state, how many models it has and what a key would add;
* **the order** (``catalog_order``), the same for every purpose: the providers this workspace can call
  first, then each provider's suggested model, then the name; the route ends on the row id, so paging is
  stable. The catalogue records no release date (``llm_models.release_date`` has no writer), so "newest"
  is not a key.
* **the owner's limit** (US-401, ``services.model_limit``): while the workspace is limited to chosen
  models, for ``auto`` and ``agent`` only the models on its list are listed (and counted); for ``list``
  every model is, those off the list not choosable with the reason. The answer says whether it is limited.

What one request reads, each once: the access answer (``services.provider_access``), the workspace's switch
(``model_limit.is_limited``), the workspace's rows of the models on the page (``workspace_rows``, for the
quarantine and the limit), the workspace's own key states (``key_states``), and for Auto's seat the
platform's two orchestrator lists. Nothing is read per model; the list narrows the page's own queries as a
subquery. Every read is scoped to the caller's workspace: the providers block describes that workspace only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from sqlalchemy import String, and_, case, cast, or_, true
from sqlalchemy.orm import Session

from core.llm import key_resolver
from core.llm.bedrock_catalog import SERVING_PROVIDER as BEDROCK
from core.llm import own_server_models as own_server
from core.llm import providers as registry
from core.llm.model_policy_install import InstallModelPolicy, current_install_policy
from core.models.core import LLMModel, UserApiKey, WorkspaceModel
from core.models.model_catalog_columns import KEY_NOT_CHECKED
from services import model_limit, provider_access
from services.model_choice import (
    PURPOSE_LIST,
    TOOL_PURPOSES,
    ChoiceRules,
    ModelChoice,
    Reason,
    auto_lists_for,
    judge,
    lane_bound,
    on_own_key,
)
from services.provider_access import PAYS_CREDITS, PAYS_FREE, PAYS_INSTALL_KEY, PAYS_OWN_KEY, PAYS_OWN_SERVER

# What a model accepts (``accepts``): OpenRouter's input modalities, which ``input_modalities`` keeps.
ACCEPTS: Tuple[str, ...] = ("text", "image", "file", "audio", "video")
# What a model can do (``can``), and the catalogue column that says so (NULL is not known, never "yes").
CAN_TOOLS = "tools"
CAN_VISION = "vision"
CAN_JSON = "json"
CAN_REASONING = "reasoning"
ABILITIES: Tuple[str, ...] = (CAN_TOOLS, CAN_VISION, CAN_JSON, CAN_REASONING)
_ABILITY_COLUMNS = {
    CAN_TOOLS: LLMModel.supports_functions,
    CAN_VISION: LLMModel.supports_vision,
    CAN_JSON: LLMModel.supports_json_mode,
    CAN_REASONING: LLMModel.supports_reasoning,
}
# Who pays (``who_pays``): the access answer's stable words (R5).
WHO_PAYS: Tuple[str, ...] = (PAYS_OWN_KEY, PAYS_CREDITS, PAYS_INSTALL_KEY, PAYS_FREE, PAYS_OWN_SERVER)


@dataclass(frozen=True)
class CatalogChoice:
    """The catalogue's new parameters. With none given the answer lists what it listed before."""

    purpose: str = PURPOSE_LIST
    callable_only: bool = False
    accepts: Optional[str] = None
    can: Optional[str] = None
    who_pays: Optional[str] = None
    include_no_tools: bool = False


@dataclass(frozen=True)
class CatalogRead:
    """What the request read before the models: the access answer, the lock, the rows it may list, and
    whether the workspace is limited to chosen models."""

    choice: CatalogChoice
    access: Mapping[str, provider_access.ProviderAccess]
    lock: Optional[InstallModelPolicy]
    listed: Any  # the SQL clause for the rows this workspace may list
    limited: bool = False

    @property
    def callable_slugs(self) -> FrozenSet[str]:
        """The providers this workspace can call now."""
        return frozenset(slug for slug, access in self.access.items() if access.is_callable)


@dataclass(frozen=True)
class ProviderGroup:
    """One chat provider, as this workspace can call it: a closed group in the popup is drawn from this."""

    provider: str
    label: str
    is_callable: bool
    who_pays: Optional[str]
    reason: Optional[Reason]
    key_state: Optional[str]          # the workspace's own key: works | refused | not_checked; None: no key
    model_count: int
    models_a_key_would_add: int       # its models this workspace cannot call now
    region: Optional[str] = None      # Bedrock only: the region the install's Bedrock calls go to


def lock_clause(lock: InstallModelPolicy) -> Any:
    """The lock's models and nothing else: on a provider the lock allows, an id it lists."""
    slugs = [slug for slug in registry.all_slugs() if lock.allows_provider(slug)]
    return and_(LLMModel.serving_provider.in_(slugs), LLMModel.model_id.in_(lock.allowed_models))


def prepare(db: Session, workspace_id: Any, choice: CatalogChoice) -> CatalogRead:
    """Read, once, what every model on the page is judged by: the access answer and the rows the
    workspace may list (its own Azure deployments and own server's models for it alone; under the lock,
    the lock's models only; while the workspace is limited, for Auto or an agent, its list only)."""
    lock = current_install_policy()
    listed = own_server.listed_clause(db, workspace_id)
    if lock is not None:
        listed = and_(listed, lock_clause(lock))
    limited = model_limit.is_limited(db, workspace_id)
    if limited and choice.purpose in TOOL_PURPOSES:
        listed = and_(listed, model_limit.listed_clause(workspace_id))
    access = provider_access.workspace_provider_access(db, workspace_id)
    return CatalogRead(choice=choice, access=access, lock=lock, listed=listed, limited=limited)


def on_their_lane_clause(access: Mapping[str, Any]) -> Any:
    """Leaves out a named deployment the workspace's calls to its provider do not go out on the key of
    (``model_choice.deployment_lane_reason``, in SQL): on its own key, the install's rows (no workspace);
    off it, the workspace's own. Built from the access answer already read; no query of its own."""
    clauses = [
        or_(LLMModel.serving_provider != slug,
            LLMModel.workspace_id.isnot(None) if on_own_key(provider) else LLMModel.workspace_id.is_(None))
        for slug, provider in sorted(access.items()) if lane_bound(slug)
    ]
    return and_(true(), *clauses)


def narrowed(query: Any, read: CatalogRead) -> Any:
    """``query`` narrowed by the new parameters; with none of them, unchanged."""
    choice = read.choice
    if choice.purpose in TOOL_PURPOSES and not choice.include_no_tools:
        query = query.filter(LLMModel.supports_functions.is_(True))  # D6: NULL (not known) is left out too
    if choice.callable_only or choice.who_pays:
        query = query.filter(on_their_lane_clause(read.access))
    if choice.callable_only:
        query = query.filter(LLMModel.serving_provider.in_(sorted(read.callable_slugs)))
    if choice.who_pays:
        paying = sorted(slug for slug, access in read.access.items() if access.pays == choice.who_pays)
        query = query.filter(LLMModel.serving_provider.in_(paying))
    if choice.accepts:
        # A JSON list as text holds each modality quoted; ``accepts`` is one of ACCEPTS, so the pattern is
        # exact. The same on Postgres (jsonb) and the SQLite the route tests build the tables on.
        query = query.filter(cast(LLMModel.input_modalities, String).like(f'%"{choice.accepts}"%'))
    if choice.can:
        query = query.filter(_ABILITY_COLUMNS[choice.can].is_(True))
    return query


def catalog_order(read: CatalogRead) -> Tuple[Any, ...]:
    """The catalogue's order, the same for every purpose: the providers this workspace can call first (the
    access answer already read, no query of its own), then each provider's suggested model, then the
    display name. The route adds the row id last."""
    callable_first = case((LLMModel.serving_provider.in_(sorted(read.callable_slugs)), 0), else_=1)
    return callable_first, LLMModel.is_suggested.desc(), LLMModel.display_name.asc()


def workspace_rows(db: Session, workspace_id: Any, model_ids: Sequence[int]) -> Dict[int, Any]:
    """The workspace's own rows (``workspace_models``) of the models on the page, by ``llm_models.id``, in
    one query: each row's approval state (PRD-223) and whether it is active, which is what puts a model
    on the owner's list while the workspace is limited (US-401). A model with no row is not quarantined,
    and is not on the list."""
    if not workspace_id or not model_ids:
        return {}
    rows = (
        db.query(WorkspaceModel.model_id, WorkspaceModel.approval_status, WorkspaceModel.approved_roles,
                 WorkspaceModel.is_active)
        .filter(WorkspaceModel.workspace_id == workspace_id, WorkspaceModel.model_id.in_(list(model_ids)))
        .all()
    )
    return {row.model_id: row for row in rows}


def judged(db: Session, workspace_id: Any, read: CatalogRead, models: Sequence[Any]) -> Dict[int, ModelChoice]:
    """Each model on the page judged for the purpose asked, by ``llm_models.id``."""
    rows = workspace_rows(db, workspace_id, [model.id for model in models])
    rules = ChoiceRules(purpose=read.choice.purpose, access=read.access, workspace_rows=rows,
                        auto_lists=auto_lists_for(read.choice.purpose), lock=read.lock, limited=read.limited)
    return {model.id: judge(model, rules) for model in models}


def key_states(db: Session, workspace_id: Any) -> Dict[str, str]:
    """This workspace's own key state for each chat provider it saved a key for, in one query; the key in
    use (active) first, else its latest. Never the provider's words (``check_message``), which only a person
    who manages keys reads. None at all where a workspace's own key is not read (a lock, or keys kept to the
    install)."""
    workspace = own_server.as_uuid(workspace_id)
    if workspace is None or not key_resolver.own_keys_readable():
        return {}
    rows = (
        db.query(UserApiKey.provider, UserApiKey.check_status)
        .filter(UserApiKey.workspace_id == workspace, UserApiKey.provider.in_(registry.chat_slugs()))
        .order_by(UserApiKey.is_active.desc().nullslast(), UserApiKey.id.desc())
        .all()
    )
    return {row.provider: row.check_status or KEY_NOT_CHECKED for row in reversed(rows)}


def bedrock_region() -> str:
    """The region the install's Bedrock calls and its Bedrock list read go to (one read of it, shared)."""
    from core.services.bedrock_list_sync import install_region

    return install_region()


def _group(slug: str, access: provider_access.ProviderAccess, count: int,
           key_state: Optional[str]) -> ProviderGroup:
    spec = registry.get_spec(slug)
    reason = None if access.is_callable else Reason(code=access.reason, message=access.message)
    return ProviderGroup(
        region=bedrock_region() if slug == BEDROCK else None,
        provider=slug, label=spec.label if spec else slug, is_callable=access.is_callable, who_pays=access.pays,
        reason=reason, key_state=key_state, model_count=count,
        models_a_key_would_add=0 if access.is_callable else count,
    )


def provider_groups(db: Session, workspace_id: Any, read: CatalogRead,
                    counts: Mapping[str, int]) -> Optional[List[ProviderGroup]]:
    """Every chat provider in the registry, callable ones first, each in the registry's order; None under
    the install lock, which leaves no key to add. ``counts`` are the models each serves in the catalogue
    this workspace may list."""
    if read.lock is not None:
        return None
    states = key_states(db, workspace_id)
    groups = [_group(slug, access, counts.get(slug, 0), states.get(slug)) for slug, access in read.access.items()]
    return sorted(groups, key=lambda group: not group.is_callable)


__all__ = [
    "ABILITIES", "ACCEPTS", "CAN_JSON", "CAN_REASONING", "CAN_TOOLS", "CAN_VISION", "WHO_PAYS", "CatalogChoice",
    "CatalogRead", "ProviderGroup", "catalog_order", "judged", "key_states", "lock_clause", "narrowed", "prepare",
    "provider_groups", "workspace_rows",
]
