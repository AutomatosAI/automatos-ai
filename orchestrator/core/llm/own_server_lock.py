"""An enterprise install locked to its own model server (PRD-285 §5.9, US-301).

PRD-284's lock (``core.llm.model_policy_install``) holds an ``enterprise`` install to one provider and
a list of models. With ``ENTERPRISE_LLM_PROVIDER=own_server`` that provider is the install's own model
server, and no model call leaves the install's network. This module holds what differs from a Bedrock
lock; everything else (the checks at a call, at a save and on a settings write) is the lock's own and
asks the policy's provider.

- **Start-up** (``validate_own_server_lock``, ``EditionNotReady``, each message naming the setting):
  ``OWN_MODEL_BASE_URL`` is an http:// or https:// address that names a host and has no ? or # part;
  the size settings the entries are judged by (``CONTEXT_FIT_MARGIN``, ``OWN_MODEL_MIN_INPUT_TOKENS``)
  are in range; ``ENTERPRISE_ALLOWED_MODELS`` names at least one model, and each is an
  entry of ``OWN_MODEL_MODELS`` that the seed accepts (``own_server_catalog.named_entries``, which
  judges the size rule, ``own_server_models.size_refusal``): a model the lock allows but the install's
  list does not hold could never run; PRD-284's default and system model rules; and embeddings are on
  your own server: ``ENTERPRISE_EMBEDDING_MODEL`` set, ``EMBEDDING_PROVIDER`` empty (read as
  ``own_server`` under this lock, as a Bedrock lock reads it as ``bedrock``) or ``own_server``,
  ``EMBEDDING_MODEL`` empty or the same model, and ``OWN_MODEL_EMBEDDING_DIMENSION`` declared. Whether
  that size agrees with the indexes in use is Wave 2's check, run before the server listens
  (``embedding_sizes.verify_embedding_sizes``, which under any lock refuses the start). The AWS checks
  are a Bedrock lock's alone.
- **Refusals**: a workspace saves no model key of its own (``WORKSPACE_KEY_REFUSED``): an ``own_server``
  key would move its calls off the install's server, and every other provider is the lock's refusal.
  The routes for a workspace's own server's models refuse too (``models_routes_refusal``): the
  install's list is the only list.
- **The catalogue** (``sync_locked_own_server_catalog``): after ``OWN_MODEL_MODELS`` is seeded, only
  the install's rows the lock allows stay active, installed and approved in every workspace, as
  ``bedrock_catalog.sync_locked_bedrock_catalog`` does for a Bedrock lock.
- **The policy route** (``policy_extras``): the provider's label, and the server's host for a caller
  who may read the install's settings.

Imports nothing heavy at module level: ``model_policy_install`` imports it only when the lock is this one.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

from core.llm.model_policy_install import (
    OWN_SERVER,
    InstallModelPolicy,
    canonical_provider,
    current_install_policy,
    parse_allowed_models,
    validate_default_and_system,
)

logger = logging.getLogger(__name__)

SIZE_SETTING = "OWN_MODEL_EMBEDDING_DIMENSION"
_ADDRESS_SCHEMES = ("http://", "https://")
APPROVED = "approved"
UNREVIEWED = "unreviewed"

WORKSPACE_KEY_REFUSED = (
    "This install is locked to its own model server: every model call goes to the server the install "
    "names, on the install's own key. A workspace can't save a model key of its own here."
)
MODELS_ROUTES_REFUSED = (
    "This install is locked to its own model server: its models are the install's list (OWN_MODEL_MODELS, "
    "set by the operator). A workspace can't add models of its own here."
)
NO_ADDRESS = (
    "ENTERPRISE_LLM_PROVIDER=own_server requires OWN_MODEL_BASE_URL, the address of this install's own "
    "model server: every model call goes there."
)
BAD_ADDRESS = (
    "ENTERPRISE_LLM_PROVIDER=own_server requires OWN_MODEL_BASE_URL to be the address of this install's own "
    "model server: it starts with http:// or https://, names a host, and has no ? or # part (a key goes in "
    "OWN_MODEL_API_KEY)."
)
FIT_SETTING_REFUSED = (
    "ENTERPRISE_LLM_PROVIDER=own_server judges each OWN_MODEL_MODELS entry by the size settings, and one is "
    "out of range: {reason}"
)
NO_ALLOWED_MODELS = (
    "ENTERPRISE_LLM_PROVIDER=own_server requires ENTERPRISE_ALLOWED_MODELS to name at least one model on "
    "this install's own model server, as OWN_MODEL_MODELS lists it."
)
MODELS_NOT_A_LIST = (
    "OWN_MODEL_MODELS must be a JSON list of the models on this install's own model server: "
    "ENTERPRISE_LLM_PROVIDER=own_server allows only models it lists."
)
NOT_LISTED = (
    "ENTERPRISE_ALLOWED_MODELS names '{model}', which OWN_MODEL_MODELS does not list: a model the lock allows "
    "but the install's list does not hold could never run. Add it to OWN_MODEL_MODELS, or take it out of "
    "ENTERPRISE_ALLOWED_MODELS."
)
ENTRY_REFUSED = (
    "ENTERPRISE_ALLOWED_MODELS names '{model}', whose OWN_MODEL_MODELS entry is refused ({reason}): it could "
    "never run. Fix the entry in OWN_MODEL_MODELS, or take the model out of ENTERPRISE_ALLOWED_MODELS."
)
NO_EMBEDDING_MODEL = (
    "ENTERPRISE_LLM_PROVIDER=own_server requires ENTERPRISE_EMBEDDING_MODEL, the embedding model on this "
    "install's own model server, so embeddings never leave for an outside provider."
)
EMBEDDING_PROVIDER_DISAGREES = (
    "EMBEDDING_PROVIDER ('{provider}') disagrees with ENTERPRISE_LLM_PROVIDER=own_server: leave it empty or "
    "set it to own_server."
)
EMBEDDING_MODEL_DISAGREES = "EMBEDDING_MODEL ('{model}') disagrees with ENTERPRISE_EMBEDDING_MODEL ('{locked}')."
NO_EMBEDDING_SIZE = (
    "ENTERPRISE_LLM_PROVIDER=own_server requires OWN_MODEL_EMBEDDING_DIMENSION, the size of the vectors "
    "ENTERPRISE_EMBEDDING_MODEL gives on your own model server, as a whole number: the size is never guessed. "
    "Set it, and each index in use (S3_VECTORS_DIMENSION, FIELD_EMBEDDING_DIM) to the same size."
)


# ── start-up ────────────────────────────────────────────────────────────────


def _fail(message: str) -> None:
    from core.edition_start_up import EditionNotReady

    raise EditionNotReady(message)


def _trimmed(env: Mapping[str, Any], name: str) -> str:
    value = env.get(name)
    return str("" if value is None else value).strip()


def _declared(value: Any) -> bool:
    """A size given as a positive whole number (``config.py`` reads it as one, 0 when unset)."""
    if isinstance(value, bool):
        return False
    try:
        return int(str(value).strip()) > 0
    except ValueError:
        return False


def _check_listed(model_id: str, named: Mapping[str, Optional[str]]) -> None:
    if model_id not in named:
        _fail(NOT_LISTED.format(model=model_id))
    refused = named[model_id]
    if refused:
        _fail(ENTRY_REFUSED.format(model=model_id, reason=refused))


def _check_chat_models(env: Mapping[str, Any]) -> Tuple[str, ...]:
    """The allowed models: at least one, each an accepted entry of ``OWN_MODEL_MODELS``; then PRD-284's
    default and system rules. Names are compared exactly, as the server gives them."""
    from core.llm.own_server_catalog import named_entries

    allowed = parse_allowed_models(env.get("ENTERPRISE_ALLOWED_MODELS"))
    if not allowed:
        _fail(NO_ALLOWED_MODELS)
    named = named_entries(_trimmed(env, "OWN_MODEL_MODELS"))
    if named is None:
        _fail(MODELS_NOT_A_LIST)
    for model_id in allowed:
        _check_listed(model_id, named)
    validate_default_and_system(env, allowed)
    return allowed


def _check_embeddings(env: Mapping[str, Any]) -> None:
    """Embeddings on your own server: a model named, no other provider or model chosen, a size declared."""
    locked = _trimmed(env, "ENTERPRISE_EMBEDDING_MODEL")
    if not locked:
        _fail(NO_EMBEDDING_MODEL)
    provider = _trimmed(env, "EMBEDDING_PROVIDER")
    if provider and canonical_provider(provider) != OWN_SERVER:
        _fail(EMBEDDING_PROVIDER_DISAGREES.format(provider=provider))
    model = _trimmed(env, "EMBEDDING_MODEL")
    if model and model != locked:
        _fail(EMBEDDING_MODEL_DISAGREES.format(model=model, locked=locked))
    if not _declared(env.get(SIZE_SETTING)):
        _fail(NO_EMBEDDING_SIZE)


def _address_refused(address: str) -> bool:
    """Is ``address`` not one a call can go to: no http:// or https://, no host, or a ? or # part?"""
    if not address.lower().startswith(_ADDRESS_SCHEMES) or "?" in address or "#" in address:
        return True
    try:
        return not urlsplit(address).hostname
    except ValueError:
        return True


def _check_address(env: Mapping[str, Any]) -> None:
    address = _trimmed(env, "OWN_MODEL_BASE_URL")
    if not address:
        _fail(NO_ADDRESS)
    if _address_refused(address):
        _fail(BAD_ADDRESS)


def _check_fit_settings() -> None:
    """The two size settings the entries are judged by (``fit_settings``), in range: out of range, the
    start is refused in this lock's words, naming the setting, before any entry is judged."""
    from core.llm.fit_settings import FitSettingRefused, verify_fit_settings

    try:
        verify_fit_settings()
    except FitSettingRefused as exc:
        _fail(FIT_SETTING_REFUSED.format(reason=exc))


def validate_own_server_lock(env: Mapping[str, Any]) -> None:
    """Raise ``EditionNotReady`` for the first rule an ``own_server`` lock breaks (see the module's
    docstring). ``env`` is ``config._install_model_env``: the lock's settings as ``config.py`` read them."""
    _check_address(env)
    _check_fit_settings()
    _check_chat_models(env)
    _check_embeddings(env)


def declared_embedding_dimension() -> Optional[int]:
    """The size declared for your own server's embeddings (``OWN_MODEL_EMBEDDING_DIMENSION``); None when
    it is not declared."""
    from core.llm.own_server_embeddings import declared_size

    return declared_size() or None


# ── refusals ────────────────────────────────────────────────────────────────


def locks_to_own_server(policy: Optional[InstallModelPolicy]) -> bool:
    """Is ``policy`` a lock on your own model server?"""
    return policy is not None and policy.allows_provider(OWN_SERVER)


def models_routes_refusal() -> Optional[str]:
    """The sentence the routes for a workspace's own server's models answer under this lock; None when
    the install is not locked to its own model server."""
    return MODELS_ROUTES_REFUSED if locks_to_own_server(current_install_policy()) else None


# ── GET /api/models/policy ──────────────────────────────────────────────────


def policy_extras(policy: InstallModelPolicy, may_see_host: Callable[[], bool]) -> Dict[str, Any]:
    """What ``GET /api/models/policy`` adds for a lock on your own model server: the provider's label,
    and the server's scheme, host and port (``endpoint_check.address_label``) when ``may_see_host()``
    says the caller may read the install's settings, else null. Nothing for any other lock, whose
    answer keeps PRD-284's shape."""
    if not locks_to_own_server(policy):
        return {}
    from config import config
    from core.llm.endpoint_check import address_label
    from core.llm.providers import get_spec

    address = (config.OWN_MODEL_BASE_URL or "").strip()
    host = address_label(address) if address and may_see_host() else None
    return {"provider_label": get_spec(OWN_SERVER).label, "host": host}


# ── the catalogue ───────────────────────────────────────────────────────────


def _allowed_install_rows(db: Any, policy: InstallModelPolicy) -> List[Any]:
    """The install's active rows for the models the lock allows, the default one marked. A model with
    no row (its entry was refused, which start-up does not let pass) is logged and left out."""
    from core.llm import own_server_models as own
    from core.llm.suggested_models import keep_in_step_with_lock

    rows = []
    for model_id in policy.allowed_models:
        row = own.row_for_call(db, model_id, None)
        if row is None:
            logger.warning("ENTERPRISE_ALLOWED_MODELS names %s, which has no active row from OWN_MODEL_MODELS; "
                           "it can't run until the list holds it", model_id)
            continue
        row.is_default = model_id == policy.default_model
        keep_in_step_with_lock(db, row, row.is_default)  # PRD-287 R12: the lock's default is the suggested one
        rows.append(row)
    return rows


def _deactivate_the_rest(db: Any, allowed_ids: set) -> int:
    """Set inactive every active row the lock does not allow, on any provider and any server, as a
    Bedrock lock does. Never deletes."""
    from core.llm import own_server_models as own
    from core.models.core import LLMModel

    count = 0
    for row in db.query(LLMModel).filter(LLMModel.status == own.ACTIVE).all():
        if row.id not in allowed_ids:
            row.status = own.INACTIVE
            row.is_default = False
            row.is_suggested = False  # PRD-287 R12: an inactive row is no provider's suggested model
            count += 1
    return count


def _record_approvals(db: Any, allowed_rows: List[Any]) -> int:
    """PRD-223's recorded approval, as PRD-284 records it for a Bedrock lock's models: a workspace's
    active install of an allowed model reads ``approved``. The seed of ``OWN_MODEL_MODELS`` installs
    each model first, unreviewed; those installs are approved here. A ``quarantined`` install is a
    workspace's own restriction and is kept."""
    from core.models.core import WorkspaceModel

    ids = [row.id for row in allowed_rows]
    if not ids:
        return 0
    installs = (db.query(WorkspaceModel)
                .filter(WorkspaceModel.model_id.in_(ids), WorkspaceModel.is_active.is_(True),
                        WorkspaceModel.approval_status == UNREVIEWED)
                .all())
    for install in installs:
        install.approval_status = APPROVED
    return len(installs)


def sync_locked_own_server_catalog(db: Any, policy: Optional[InstallModelPolicy], *,
                                   default_workspace_id: Optional[str] = None) -> Dict[str, int]:
    """Under a lock on your own model server, leave active only the install's rows the lock allows,
    installed and approved for every active workspace (and the default one), and every other row and
    install inactive. Run after ``own_server_catalog.sync_own_server_catalog`` has seeded the list.
    No-op for any other lock or none. Commits."""
    if not locks_to_own_server(policy):
        return {"allowed": 0, "deactivated_models": 0, "workspace_installed": 0, "workspace_deactivated": 0,
                "approved": 0}
    from core.llm.bedrock_catalog import _sync_default_workspace_models

    allowed_rows = _allowed_install_rows(db, policy)
    deactivated = _deactivate_the_rest(db, {row.id for row in allowed_rows})
    installed, ws_deactivated = _sync_default_workspace_models(db, default_workspace_id, allowed_rows)
    approved = _record_approvals(db, allowed_rows)
    db.commit()
    counts = {"allowed": len(allowed_rows), "deactivated_models": deactivated, "workspace_installed": installed,
              "workspace_deactivated": ws_deactivated, "approved": approved}
    logger.info("Own model server catalog held to the install lock: %(allowed)d allowed, %(deactivated_models)d "
                "set inactive, %(workspace_installed)d workspace installs, %(workspace_deactivated)d workspace "
                "installs set inactive, %(approved)d approved", counts)
    return counts


__all__ = [
    "MODELS_ROUTES_REFUSED", "WORKSPACE_KEY_REFUSED", "declared_embedding_dimension", "locks_to_own_server",
    "models_routes_refusal", "policy_extras", "sync_locked_own_server_catalog", "validate_own_server_lock",
]
