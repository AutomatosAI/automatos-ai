"""Can this workspace choose this model, for this purpose, and when not, why (PRD-287 §4.3, US-301).

The model catalogue (``GET /api/marketplace/llm/catalog``) judges every model it returns, and the two model
saves (``PUT /api/agents/{id}/model-config``, ``PUT /api/workspaces/current/orchestrator``) judge the one
they store, by the same rules. Each rule is the one a save already enforces, called through its own
function, so its sentence is the save's:

1. the install lock (``model_policy_install.check_install_chat_model``, PRD-284);
2. the workspace's own row of the model (``model_policy.workspace_row_refusal``, PRD-223): a quarantine,
   and for Auto's seat a role list that leaves the seat out;
3. for Auto's seat, the platform's quarantine and strict allowlist (``model_policy.orchestrator_list_refusal``);
4. the owner's limit (``services.model_limit``, US-401): while the workspace is limited to chosen models,
   a model it has no active ``workspace_models`` row for; with the limit off nothing is read for it;
5. on a provider whose model names are the customer's own and that is not a model server (Azure), the
   key a named deployment belongs to (``deployment_lane_reason``): the install's deployment only while the
   workspace's calls go out on an install lane, the workspace's own only while they go out on its own key;
6. the callable rule (``services.provider_access``, R1): no key, no credits, own key only, locked.

The first rule that bars a model is its ``not_choosable_reason``. ``BARS`` holds them in that order.

Tool calling (D6) does not bar a model: for Auto and an agent, a model that does not do it, or whose
tool calling is not known (NULL), carries a ``note`` and stays choosable. The catalogue leaves such models
out unless asked (``services.model_catalog_read``).

Every rule here is judged from what the request read once (``ChoiceRules``): no query per model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from sqlalchemy.orm import Session

from core.llm import providers as registry
from core.llm.model_policy import orchestrator_list_refusal, orchestrator_lists, workspace_row_refusal
from core.llm.model_policy_install import InstallModelPolicy, check_install_chat_model
from core.llm.no_key import no_key_sentence, provider_label
from services import model_limit, provider_access
from services.model_fallback import FALLBACK_PROVIDER, fallback_serves
from services.provider_access import (
    LANE_OWN_KEY,
    REASON_LOCKED,
    REASON_NO_KEY,
    REASON_OWN_KEY_ONLY,
    ProviderAccess,
    reason_message,
)

# What a model is chosen for (``purpose``): Auto's seat, an agent, or a list to read (Settings → Models).
PURPOSE_AUTO = "auto"
PURPOSE_AGENT = "agent"
PURPOSE_LIST = "list"
PURPOSES: Tuple[str, ...] = (PURPOSE_AUTO, PURPOSE_AGENT, PURPOSE_LIST)
# The purposes a model is chosen to use tools for (D6).
TOOL_PURPOSES = frozenset({PURPOSE_AUTO, PURPOSE_AGENT})

# Why a model shown for Auto or an agent may not use its tools (D6). It does not bar choosing it.
NOTE_NO_TOOL_CALLING = "no_tool_calling"
NOTE_TOOL_CALLING_NOT_KNOWN = "tool_calling_not_known"
NOTE_MESSAGES: Dict[str, str] = {
    NOTE_NO_TOOL_CALLING: "This model does not do tool calling, so it cannot use an agent's tools.",
    NOTE_TOOL_CALLING_NOT_KNOWN: "Whether this model does tool calling is not known, so it may not use an agent's tools.",
}

# Why a deployment named on a provider whose model names are the customer's own (Azure) cannot be chosen:
# the workspace's calls to that provider go out on a key the deployment does not belong to. Each sentence
# gives the way out.
REASON_INSTALL_DEPLOYMENT_ON_OWN_KEY = "install_deployment_on_own_key"
REASON_OWN_DEPLOYMENT_OFF_OWN_KEY = "own_deployment_off_own_key"
DEPLOYMENT_LANE_MESSAGES: Dict[str, str] = {
    REASON_INSTALL_DEPLOYMENT_ON_OWN_KEY: (
        "This deployment is on this install's {name}. This workspace calls {name} with its own key: name the "
        "deployment under your own {name}, or switch off 'use my key' for {name}."
    ),
    REASON_OWN_DEPLOYMENT_OFF_OWN_KEY: "This deployment is on your own {name}. Switch 'use my key' on for {name}, "
                                       "with a key that works.",
}
# The short name those sentences give a provider; any other is named by its label.
DEPLOYMENT_PROVIDER_NAMES: Dict[str, str] = {"azure": "Azure"}

# The model_config keys that name a model's route.
CONFIG_PROVIDER = "provider"
CONFIG_MODEL_ID = "model_id"

Route = Tuple[Optional[str], Optional[str]]  # (provider, model_id)


@dataclass(frozen=True)
class Reason:
    """A stable code, and the plain sentence a screen shows."""

    code: str
    message: str


@dataclass(frozen=True)
class ChoiceRules:
    """What one request judges every model by, each read once."""

    purpose: str
    access: Mapping[str, ProviderAccess]
    workspace_rows: Mapping[int, Any] = field(default_factory=dict)   # llm_models.id → the workspace's row
    auto_lists: Optional[Tuple[List[str], List[str]]] = None          # (quarantine, allowlist), Auto's seat only
    lock: Optional[InstallModelPolicy] = None
    limited: bool = False                                              # the owner's limit is on (US-401)


@dataclass(frozen=True)
class ModelChoice:
    """One model, as this workspace may choose it for the purpose asked."""

    is_callable: bool
    who_pays: Optional[str] = None
    not_choosable_reason: Optional[Reason] = None
    note: Optional[Reason] = None
    served_by: Optional[str] = None  # its own provider cannot be called, and this fallback serves it (R6)

    @property
    def choosable(self) -> bool:
        """True unless a rule bars it; a ``note`` never does."""
        return self.not_choosable_reason is None


def auto_lists_for(purpose: str) -> Optional[Tuple[List[str], List[str]]]:
    """The platform's orchestrator lists, read once, when the purpose is Auto's seat; else None."""
    return orchestrator_lists() if purpose == PURPOSE_AUTO else None


def _as_reason(refusal: Optional[Tuple[str, str]]) -> Optional[Reason]:
    return None if refusal is None else Reason(code=refusal[0], message=refusal[1])


def _install_lock(model: Any, rules: ChoiceRules) -> Optional[Reason]:
    allowed, sentence = check_install_chat_model(model.serving_provider, model.model_id, policy=rules.lock)
    return None if allowed else Reason(code=REASON_LOCKED, message=sentence)


def _workspace_row(model: Any, rules: ChoiceRules) -> Optional[Reason]:
    row = rules.workspace_rows.get(model.id)
    if row is None:
        return None
    return _as_reason(workspace_row_refusal(row, model.model_id, orchestrator_seat=rules.purpose == PURPOSE_AUTO))


def _auto_lists(model: Any, rules: ChoiceRules) -> Optional[Reason]:
    if rules.auto_lists is None:
        return None
    quarantined, allowlist = rules.auto_lists
    return _as_reason(orchestrator_list_refusal(model.model_id, quarantined, allowlist))


def _limit(model: Any, rules: ChoiceRules) -> Optional[Reason]:
    """While the workspace is limited, a model it has no active row for (its rows on the page, read once)."""
    if not rules.limited:
        return None
    row = rules.workspace_rows.get(model.id)
    if row is not None and row.is_active:
        return None
    return Reason(code=model_limit.REASON_OUTSIDE_LIMIT,
                  message=model_limit.outside_limit_sentence(model.serving_provider, model.model_id))


def lane_bound(provider: Optional[str]) -> bool:
    """Is a row of ``provider`` a deployment that belongs to one key: a provider whose model names are the
    customer's own (``names_as_given``) and that is not a model server (your own model server keeps its
    own rules, PRD-285)? Today Azure."""
    spec = registry.get_spec(provider)
    return bool(spec and spec.names_as_given and spec.kind != registry.KIND_OWN)


def on_own_key(access: Optional[ProviderAccess]) -> bool:
    """Do this workspace's calls to the provider go out on its own key (the access answer's lane)?"""
    return access is not None and access.lane == LANE_OWN_KEY


def deployment_lane_reason(model: Any, access: Optional[ProviderAccess]) -> Optional[Reason]:
    """Why a named deployment cannot be chosen: it belongs to a key this workspace's calls to its provider
    do not go out on (the lane in ``access``, read once per request). The install's row (no workspace) is
    barred while the workspace is on its own key; the workspace's own row while it is not. None on any
    other provider, and for a row on its lane."""
    if not lane_bound(model.serving_provider):
        return None
    own_row = getattr(model, "workspace_id", None) is not None
    if own_row == on_own_key(access):
        return None
    code = REASON_OWN_DEPLOYMENT_OFF_OWN_KEY if own_row else REASON_INSTALL_DEPLOYMENT_ON_OWN_KEY
    name = DEPLOYMENT_PROVIDER_NAMES.get(model.serving_provider) or provider_label(model.serving_provider)
    return Reason(code=code, message=DEPLOYMENT_LANE_MESSAGES[code].format(name=name))


def _deployment_lane(model: Any, rules: ChoiceRules) -> Optional[Reason]:
    return deployment_lane_reason(model, rules.access.get(model.serving_provider))


def _provider(model: Any, rules: ChoiceRules) -> Optional[Reason]:
    access = rules.access.get(model.serving_provider)
    if access is not None and access.is_callable:
        return None
    return Reason(code=_closed_code(access), message=_closed_message(access))


def _closed_code(access: Optional[ProviderAccess]) -> str:
    """The access answer's reason, or ``no_key`` for a provider it does not answer for."""
    return access.reason if access is not None and access.reason else REASON_NO_KEY


def _closed_message(access: Optional[ProviderAccess]) -> Optional[str]:
    """The sentence for a provider that cannot be called: the access answer's own where it has one (a
    refused key is named by the name it was saved under, D26), else the reason's."""
    own_sentence = access.message if access is not None else None
    return own_sentence or reason_message(_closed_code(access))


# The rules that bar a model, in the order the saves apply them.
BARS: Tuple[Callable[[Any, ChoiceRules], Optional[Reason]], ...] = (
    _install_lock, _workspace_row, _auto_lists, _limit, _deployment_lane, _provider,
)


def not_choosable_reason(model: Any, rules: ChoiceRules) -> Optional[Reason]:
    """The first rule in ``BARS`` that bars ``model``, or None when it can be chosen."""
    for bar in BARS:
        reason = bar(model, rules)
        if reason is not None:
            return reason
    return None


def tool_calling_note(model: Any, purpose: str) -> Optional[Reason]:
    """For Auto and an agent, why the model may not use its tools (D6): it does not do tool calling, or
    whether it does is not known (NULL is treated as not doing it). None for a list, or a model that does."""
    if purpose not in TOOL_PURPOSES or model.supports_functions:
        return None
    code = NOTE_TOOL_CALLING_NOT_KNOWN if model.supports_functions is None else NOTE_NO_TOOL_CALLING
    return Reason(code=code, message=NOTE_MESSAGES[code])


def judge(model: Any, rules: ChoiceRules) -> ModelChoice:
    """``model`` as this workspace may choose it: callable, who pays, the reason it cannot be chosen, its note.
    A deployment off its key's lane (``deployment_lane_reason``) is not callable and no one pays for it."""
    access = rules.access.get(model.serving_provider)
    is_callable = (access is not None and access.is_callable
                   and deployment_lane_reason(model, access) is None)
    return ModelChoice(
        is_callable=is_callable,
        who_pays=access.pays if is_callable else None,
        not_choosable_reason=not_choosable_reason(model, rules),
        note=tool_calling_note(model, rules.purpose),
        served_by=served_by(model, access, rules.access),
    )


def served_by(model: Any, access: Optional[ProviderAccess], every: Mapping[str, ProviderAccess]) -> Optional[str]:
    """The provider that would serve an agent already on ``model`` while its own provider cannot be called
    (R6: OpenRouter, ``model_fallback.fallback_serves``), or None. A new choice never relies on it: the
    model stays not callable and not choosable."""
    if access is not None and access.is_callable:
        return None
    return FALLBACK_PROVIDER if fallback_serves(model.serving_provider, model.model_id, every) else None


# ---------------------------------------------------------------------------
# The two model saves: a change to a model this workspace cannot call is refused
# ---------------------------------------------------------------------------


def current_route(model_config: Optional[Mapping[str, Any]]) -> Route:
    """(provider, model_id) of a stored model_config; (None, None) when it names none."""
    config = model_config if isinstance(model_config, Mapping) else {}
    return config.get(CONFIG_PROVIDER), config.get(CONFIG_MODEL_ID)


def keeps_current(model: Any, current: Route, requested_provider: Optional[str]) -> bool:
    """Does a save of ``model`` keep the model it holds now? The same id, on the route it serves from or
    under the provider the form sent back (a stored provider the save normalises is the same model)."""
    provider, model_id = current
    if not model_id or model_id != model.model_id:
        return False
    stored = registry.normalize_slug(provider) or provider
    sent = registry.normalize_slug(requested_provider) or requested_provider
    return stored in {model.serving_provider, sent}


def refusal_sentence(model: Any, access: Optional[ProviderAccess]) -> str:
    """Why a change to ``model`` is refused: the no-key sentence (``core.llm.no_key``) where a key of the
    workspace's own would open it, else the access answer's own sentence, named for the model."""
    code = _closed_code(access)
    if code in (REASON_NO_KEY, REASON_OWN_KEY_ONLY) and registry.workspace_keys_allowed():
        return no_key_sentence(model.serving_provider, model.model_id)
    return f"{provider_label(model.serving_provider)} {model.model_id}: {_closed_message(access)}"


def limit_change_refusal(db: Session, workspace_id: Any, model: Any, *, current: Route,
                         requested_provider: Optional[str]) -> Optional[str]:
    """The sentence a CHANGE to ``model`` is refused with because the workspace is limited to chosen models
    and ``model`` is not on its list (``services.model_limit.refusal``), or None. A save that keeps the
    current model is never refused by it, so its other settings can still be saved; that reads nothing.
    Auto's tools that set an agent's model ask this, as the two saves do through ``change_refusal``."""
    if keeps_current(model, current, requested_provider):
        return None
    return model_limit.refusal(db, workspace_id, model.serving_provider, model.model_id)


def change_refusal(db: Session, workspace_id: Any, model: Any, *, current: Route,
                   requested_provider: Optional[str]) -> Optional[str]:
    """The sentence a save refuses a CHANGE to ``model`` with, or None: outside the owner's limit
    (``limit_change_refusal``); a deployment on a key the workspace's calls to its provider do not go out
    on (``deployment_lane_reason``); a provider this workspace cannot call. A save that keeps the current
    model is never refused, so its other settings can still be saved; it reads nothing."""
    if keeps_current(model, current, requested_provider):
        return None
    outside = limit_change_refusal(db, workspace_id, model, current=current, requested_provider=requested_provider)
    if outside is not None:
        return outside
    access = provider_access.workspace_provider_access(db, workspace_id).get(model.serving_provider)
    off_its_lane = deployment_lane_reason(model, access)
    if off_its_lane is not None:
        return off_its_lane.message
    if access is not None and access.is_callable:
        return None
    return refusal_sentence(model, access)


__all__ = [
    "BARS", "CONFIG_MODEL_ID", "CONFIG_PROVIDER", "DEPLOYMENT_LANE_MESSAGES", "DEPLOYMENT_PROVIDER_NAMES",
    "NOTE_MESSAGES", "NOTE_NO_TOOL_CALLING", "NOTE_TOOL_CALLING_NOT_KNOWN", "PURPOSES", "PURPOSE_AGENT",
    "PURPOSE_AUTO", "PURPOSE_LIST", "REASON_INSTALL_DEPLOYMENT_ON_OWN_KEY", "REASON_OWN_DEPLOYMENT_OFF_OWN_KEY",
    "TOOL_PURPOSES", "ChoiceRules", "ModelChoice", "Reason", "auto_lists_for", "change_refusal", "current_route",
    "deployment_lane_reason", "judge", "keeps_current", "lane_bound", "limit_change_refusal", "not_choosable_reason",
    "on_own_key",
    "refusal_sentence", "served_by", "tool_calling_note",
]
