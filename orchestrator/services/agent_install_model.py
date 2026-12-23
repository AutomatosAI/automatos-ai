"""The model an installed agent takes, and what the install says about it (PRD-287 §4.7, D10, US-404).

A Marketplace install of an agent (``POST /api/marketplace/items/{id}/install``), the agents a playbook's
install brings (the cascade), a package's agent member and a vertical's starting roster all copy a template.
The copy:

1. takes the template's model when this workspace can choose it for an agent, by every rule a model save
   obeys (``services.model_choice``: the install lock, the workspace's quarantine, the owner's limit, a named
   deployment's key, and the callable rule);
2. else, when the template's provider is closed to this workspace (no key, no credits, own key only; a
   refused key too where the edition does not bill: where it bills, a refused key is not fallen back from, D26), the same model through OpenRouter, the fallback a call takes (R6: the factory's rule,
   ``providers.stays_put`` and ``providers.openrouter_model_id``), when OpenRouter serves it and that route
   can be chosen;
3. else the workspace's default (D23, ``services.workspace_default_model``).

A template marked as a session agent keeps its session where session mode is on. Where it is off (the
switch the agents API checks a ``cli`` runtime against) it is installed as an ordinary agent on the
workspace's default. Each outcome carries a stable ``code`` and a plain sentence a screen shows, and, when
the template's model was not used, the ``reason`` (a code). Nothing here writes ``workspace_models``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

from sqlalchemy.orm import Session

from core.llm import providers as registry
from core.llm.defaults import get_default_model_config
from core.llm.model_policy_install import current_install_policy
from core.llm.no_key import provider_label
from services import model_limit, provider_access
from services.model_choice import PURPOSE_AGENT, ChoiceRules, Reason, not_choosable_reason
from services.model_fallback import fallback_serves
from services.workspace_default_model import workspace_default_route

logger = logging.getLogger(__name__)

# What happened to the copy's model (``ModelOutcome.code``). Stable: screens and Auto read them.
CODE_TEMPLATE_MODEL = "template_model"
CODE_TEMPLATE_MODEL_ELSEWHERE = "template_model_elsewhere"
CODE_WORKSPACE_DEFAULT = "workspace_default"
CODE_SESSION_MADE_ORDINARY = "session_agent_made_ordinary"
CODE_SESSION_AGENT = "session_agent"
# Why the template's model was not used (``ModelOutcome.reason``), beside the model rules' own codes
# (``services.model_choice``, ``services.provider_access``).
REASON_NO_TEMPLATE_MODEL = "no_template_model"
REASON_NOT_IN_CATALOGUE = "not_in_catalogue"
REASON_RETIRED = "retired"
REASON_SESSION_MODE_OFF = "session_mode_off"
# The provider-access codes a fallback through OpenRouter may answer (the template's provider is closed).
CLOSED_PROVIDER_CODES = frozenset({provider_access.REASON_NO_KEY, provider_access.REASON_NO_CREDITS,
                                   provider_access.REASON_OWN_KEY_ONLY, provider_access.REASON_KEY_REFUSED})
FALLBACK_PROVIDER = model_limit.FALLBACK_PROVIDER
DEPRECATED = "deprecated"

ON_TEMPLATE = "Installed on {route}, the template's model."
ON_FALLBACK = "Installed on {route}, the template's model through {via}: {why}"
ON_DEFAULT = "Installed on {route}, this workspace's default model: {why}"
SESSION_MADE_ORDINARY = ("Installed as an ordinary agent on {route}, this workspace's default model: the template "
                         "runs as a session agent, and session mode is off on this install.")
SESSION_KEPT = "Installed as a session agent: it runs as a session on your machine, and its model is set there."
WHY_NO_KEY = "this workspace has no key for {provider}."
WHY_CLOSED = "this workspace cannot call {provider}. {sentence}"
WHY_BARRED = "the template's model, {template}, cannot be chosen here. {sentence}"
WHY_NOT_IN_CATALOGUE = "the template's model, {template}, is not in this install's model list."
WHY_RETIRED = "the template's model, {template}, is no longer offered by {provider}."
WHY_NO_TEMPLATE_MODEL = "the template names no model."

# The model_config keys that name a route.
PROVIDER_KEY = "provider"
MODEL_ID_KEY = "model_id"

Route = Tuple[Optional[str], Optional[str]]  # (provider, model id)


@dataclass(frozen=True)
class ModelOutcome:
    """The model a copy was installed on, why, and the sentence the install's answer gives."""

    code: str
    provider: Optional[str]
    model_id: Optional[str]
    message: str
    reason: Optional[str] = None
    template_provider: Optional[str] = None
    template_model_id: Optional[str] = None

    def as_dependency(self, agent_id: Any) -> Dict[str, Any]:
        """The install answer's entry for this copy's model (``installed_dependencies``, type ``model``): its
        ``status`` is the code, never ``installed``, since nothing is added to the workspace."""
        return {
            "type": "model", "name": self.model_id or self.template_model_id or "", "status": self.code,
            "code": self.code, "reason": self.reason, "message": self.message, "provider": self.provider,
            "agent_id": agent_id, "template_model_id": self.template_model_id,
            "template_provider": self.template_provider,
        }


@dataclass(frozen=True)
class InstalledAgent:
    """What a copy of a template is given: its configuration, its model_config, and the outcome."""

    configuration: Dict[str, Any]
    model_config: Optional[Dict[str, Any]]
    outcome: ModelOutcome


def session_mode_on() -> bool:
    """Can a session agent run on this install? The switch the agents API checks a ``cli`` runtime against
    (``CLI_RUNTIME_ENABLED``; start-up refuses it on an edition without session mode, ``config.py``) and the
    web app reads to show session agents (``GET /health``'s ``cli_runtime_enabled``)."""
    from config import config

    return bool(getattr(config, "CLI_RUNTIME_ENABLED", False))


def route_words(provider: Optional[str], model_id: Optional[str]) -> str:
    """A route as a sentence names it: the provider's label, then the model (``Anthropic claude-x``)."""
    return f"{provider_label(provider)} {model_id}" if provider else str(model_id)


def installed_agent(db: Session, workspace_id: Any, template: Any, configuration: Mapping[str, Any]) -> InstalledAgent:
    """What a copy of ``template`` installed in ``workspace_id`` is given. ``configuration`` is the copy's
    configuration so far (its runtime named); a session template where session mode is off loses its session
    keys and becomes an ordinary agent (``agent_runtime.planned_configuration``, the create tool's rule)."""
    from core.cli_runtime import RUNTIME_API, is_cli_agent

    if is_cli_agent(configuration):
        if session_mode_on():
            outcome = ModelOutcome(code=CODE_SESSION_AGENT, provider=None, model_id=None, message=SESSION_KEPT)
            return InstalledAgent(dict(configuration), _copied(template.model_config), outcome)
        from modules.tools.discovery.agent_runtime import planned_configuration

        outcome = _session_made_ordinary(db, workspace_id)
        return InstalledAgent(planned_configuration(configuration, {}, RUNTIME_API),
                              model_config_on(template.model_config, outcome), outcome)
    outcome = model_outcome(db, workspace_id, template)
    return InstalledAgent(dict(configuration), model_config_on(template.model_config, outcome), outcome)


def model_config_on(template_config: Any, outcome: ModelOutcome) -> Dict[str, Any]:
    """A NEW model_config: the template's own settings (the defaults' when it has none), on the outcome's route,
    without a refusal stamp (a checked model write drops it)."""
    from core.llm.model_refusals import without_refusal

    base = without_refusal(template_config) if isinstance(template_config, Mapping) else get_default_model_config()
    return {**base, PROVIDER_KEY: outcome.provider, MODEL_ID_KEY: outcome.model_id}


def _copied(template_config: Any) -> Optional[Dict[str, Any]]:
    return dict(template_config) if isinstance(template_config, Mapping) else None


def _session_made_ordinary(db: Session, workspace_id: Any) -> ModelOutcome:
    provider, model_id = workspace_default_route(db, workspace_id)
    return ModelOutcome(code=CODE_SESSION_MADE_ORDINARY, provider=provider, model_id=model_id,
                        message=SESSION_MADE_ORDINARY.format(route=route_words(provider, model_id)),
                        reason=REASON_SESSION_MODE_OFF)


def model_outcome(db: Session, workspace_id: Any, template: Any) -> ModelOutcome:
    """The model a copy of an ordinary (``api``) template takes in ``workspace_id`` (this module's rules)."""
    provider, model_id = template_route(template)
    if not model_id:
        return _on_default(db, workspace_id, REASON_NO_TEMPLATE_MODEL, WHY_NO_TEMPLATE_MODEL, (provider, model_id))
    from api.llm_marketplace import route_for_workspace

    row = route_for_workspace(db, model_id, provider, workspace_id)
    template = (row.serving_provider if row is not None else provider, model_id)
    if row is None:
        return _on_default(db, workspace_id, REASON_NOT_IN_CATALOGUE, WHY_NOT_IN_CATALOGUE, template)
    if row.status == DEPRECATED:
        return _on_default(db, workspace_id, REASON_RETIRED, WHY_RETIRED, template)
    bar = choice_bar(db, workspace_id, row)
    if bar is None:
        return ModelOutcome(code=CODE_TEMPLATE_MODEL, provider=row.serving_provider, model_id=row.model_id,
                            message=ON_TEMPLATE.format(route=route_words(row.serving_provider, row.model_id)),
                            template_provider=row.serving_provider, template_model_id=row.model_id)
    if bar.code in CLOSED_PROVIDER_CODES:
        twin = _fallback_row(db, workspace_id, row)
        if twin is not None:
            return _on_fallback(twin, bar, template)
    return _on_default(db, workspace_id, bar.code, _why(bar), template, sentence=bar.message)


def template_route(template: Any) -> Route:
    """(provider, model id) the template names: its model_config, else its configuration's ``model_id``.
    (The cascade's third place, the 2026-01 ``marketplace_items`` table's metadata, is gone: no code has
    written that table since, and a template naming no model takes the workspace's default.)"""
    model_config = template.model_config if isinstance(template.model_config, Mapping) else {}
    if model_config.get(MODEL_ID_KEY):
        return model_config.get(PROVIDER_KEY), model_config[MODEL_ID_KEY]
    configuration = template.configuration if isinstance(template.configuration, Mapping) else {}
    return None, configuration.get(MODEL_ID_KEY)


def choice_bar(db: Session, workspace_id: Any, row: Any) -> Optional[Reason]:
    """The first rule a save of ``row`` for an agent would be refused by, each read once (``model_choice``)."""
    from services.model_catalog_read import workspace_rows

    rules = ChoiceRules(purpose=PURPOSE_AGENT, access=provider_access.workspace_provider_access(db, workspace_id),
                        workspace_rows=workspace_rows(db, workspace_id, [row.id]), lock=current_install_policy(),
                        limited=model_limit.is_limited(db, workspace_id))
    return not_choosable_reason(row, rules)


def _fallback_row(db: Session, workspace_id: Any, row: Any) -> Optional[Any]:
    """The same model on OpenRouter, the route a call on ``row`` falls back to (R6), when OpenRouter serves it
    and this workspace can choose it; else None. Whether the fallback serves it at all is the one rule
    ``model_fallback.fallback_serves`` (a refused key where the edition bills, a provider that stays put)."""
    provider = row.serving_provider
    access = provider_access.workspace_provider_access(db, workspace_id)
    if not fallback_serves(provider, row.model_id, access):
        return None
    routed = registry.openrouter_model_id(provider, row.model_id)
    if "/" not in routed:
        return None
    from api.llm_marketplace import route_for_workspace

    twin = route_for_workspace(db, routed, FALLBACK_PROVIDER, workspace_id)
    if twin is None or twin.status == DEPRECATED or choice_bar(db, workspace_id, twin) is not None:
        return None
    return twin


def _why(bar: Reason) -> str:
    """The part of the sentence that says why the template's model was not used, for a rule's ``bar``."""
    if bar.code in CLOSED_PROVIDER_CODES:
        return WHY_NO_KEY if bar.code == provider_access.REASON_NO_KEY else WHY_CLOSED
    return WHY_BARRED


def _on_fallback(twin: Any, bar: Reason, template: Route) -> ModelOutcome:
    why = _why(bar).format(provider=provider_label(template[0]), sentence=bar.message or "").strip()
    message = ON_FALLBACK.format(route=route_words(twin.serving_provider, twin.model_id),
                                 via=provider_label(twin.serving_provider), why=why)
    return ModelOutcome(code=CODE_TEMPLATE_MODEL_ELSEWHERE, provider=twin.serving_provider, model_id=twin.model_id,
                        message=message, reason=bar.code, template_provider=template[0],
                        template_model_id=template[1])


def _on_default(db: Session, workspace_id: Any, reason: str, why: str, template: Route,
                sentence: Optional[str] = None) -> ModelOutcome:
    provider, model_id = workspace_default_route(db, workspace_id)
    why_words = why.format(provider=provider_label(template[0]), template=route_words(*template),
                           sentence=sentence or "")
    message = ON_DEFAULT.format(route=route_words(provider, model_id), why=why_words.strip())
    return ModelOutcome(code=CODE_WORKSPACE_DEFAULT, provider=provider, model_id=model_id, message=message,
                        reason=reason, template_provider=template[0], template_model_id=template[1])


__all__ = [
    "CODE_SESSION_AGENT", "CODE_SESSION_MADE_ORDINARY", "CODE_TEMPLATE_MODEL", "CODE_TEMPLATE_MODEL_ELSEWHERE",
    "CODE_WORKSPACE_DEFAULT", "REASON_NOT_IN_CATALOGUE", "REASON_NO_TEMPLATE_MODEL", "REASON_RETIRED",
    "REASON_SESSION_MODE_OFF", "InstalledAgent", "choice_bar", "ModelOutcome", "installed_agent", "model_config_on",
    "model_outcome", "route_words", "session_mode_on", "template_route",
]
