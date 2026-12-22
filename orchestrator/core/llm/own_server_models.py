"""The models on a model server: one home for their catalogue rows (PRD-285 §5.4, §5.5 rule 1).

A model on your own model server is an ``llm_models`` row with ``serving_provider="own_server"``.
A row with a workspace describes that workspace's own server (added through the routes in
``api/own_server_models.py``); a row with no workspace describes the install's server (seeded from
``OWN_MODEL_MODELS`` by ``core/llm/own_server_catalog.py``). A name is once per server (§5.12): the
install's list holds it once and each workspace once, so two workspaces, and the install, may each
have a model of one name with a size of its own.

**A call uses the row for the server that receives it.** A workspace whose own key carries an
address sends its calls there, so only that workspace's row counts; any other call goes to the
install's address, so only a row with no workspace counts. A row for the other server is no row:
the call is refused before a client is built (:func:`refuse_a_model_not_added`), and a name alone
never selects a row here.

Readers that need the row for a call ask :func:`row_for_call` (the server already known, as in
``LLMManager``) or :func:`own_server_row` (a provider, a model and a workspace). The size rules of
§5.5 live in :func:`size_refusal`, the one place a model's numbers are judged.

**Every provider whose model names are the customer's own** (the registry's ``names_as_given``:
your own model server and Azure OpenAI, PRD-287 US-204, D13) keeps its named rows by these rules:
a row a workspace named carries its id, and no other workspace ever lists, changes, removes or is
sized or priced by it (:func:`workspace_rows_clause`, :func:`named_row`). The add, change and remove
rules below take the provider; Azure's own fields live in ``core/llm/azure_deployments.py``. A call to
a deployment a workspace named on Azure runs only on that workspace's own key
(:func:`refuse_a_model_not_added`): its row describes the workspace's own resource, not the install's.
A deployment a system admin names on the install's own Azure (PRD-287 US-307, D29) is a row with no
workspace, every workspace's to choose (:func:`named_row`); its own insert is :func:`insert_row`, and
its rules are in ``core/llm/install_azure_deployments.py``. A call to it on a workspace's own key, from a
workspace that has not named that deployment itself, is refused the same way (PRD-287 Wave 4): it is a
deployment on the install's resource, which the workspace's own key does not reach.
"""
from __future__ import annotations

import logging
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from core.llm.providers import KIND_OWN, get_spec, model_is_deployment_name, normalize_slug

logger = logging.getLogger(__name__)

OWN_SERVER = "own_server"
ACTIVE = "active"
INACTIVE = "inactive"
SOURCING = KIND_OWN  # the registry kind, as on every row (PRD-236 W1)

# The default most a model may write: a quarter of what it reads, at most 4,096 tokens (§5.4).
DEFAULT_OUTPUT_SHARE_DIVISOR = 4
DEFAULT_OUTPUT_CAP_TOKENS = 4_096
MIN_OUTPUT_TOKENS = 1
# The largest size a model may be given: well above any model's window, well inside the column.
MAX_SIZE_TOKENS = 10_000_000

# A model found for a call is trusted for this long before it is looked up again. A model just
# added is never refused because of it: only a found model is remembered.
FOUND_TTL_SECONDS = 30.0

NO_SERVER = "Add your model server in Settings → Models first."
KEY_UNREADABLE = "Your model server's key could not be read. Save it again in Settings → Models."
CHECK_FAILED = "The models on your own model server could not be checked just now. Try again."
NOT_YOURS = "That model is not on your own model server."
NAME_FIXED = "A model's name can't be changed. Remove it and add it again under the new name."
ALREADY_ADDED = "{model_id} is already added."
NO_WORKSPACE = "A model on a workspace's own model server needs that workspace's id."
NAME_HAS_CONTROL_CHARACTERS = "A model's name can't contain control characters such as line breaks or tabs."
NOT_NAMED = ("{model_id} has not been named for {label} in this workspace. Name it, and say which model it "
             "runs, in Settings → Models.")
NOT_ON_OWN_KEY = ("{model_id} is a deployment this workspace named on its own {label} key, and that key is "
                  "not in use. Add it, with Use my key on, in Settings → Models.")
NAMED_CHECK_FAILED = ("Whether {model_id} is a deployment this workspace named could not be checked just now. "
                      "Try again.")
CONTROL_CATEGORY = "Cc"  # Unicode's control characters

_found: Dict[Tuple[str, str], float] = {}
# A deployment a workspace has NOT named, for a call off its own key (Azure), remembered for
# FOUND_TTL_SECONDS by workspace, provider and name; a named one (a refusal) is never remembered.
_not_named: Dict[Tuple[str, str, str], float] = {}
# A call on a workspace's own key that may go to a deployment of the name (the workspace named it itself,
# or the install has none of it), remembered the same way; a refusal is never remembered.
_own_lane_clear: Dict[Tuple[str, str, str], float] = {}


class ServingServerUnknown(RuntimeError):
    """The workspace's own key could not be read, so which server serves it is not known.

    Never answered with the install's server: a workspace's choice is not replaced by the install's.
    """


class ModelNotAdded(ValueError):
    """A call for a model with no row for the server that receives it. The message is for the person."""


def as_uuid(value: Any) -> Optional[UUID]:
    """``value`` as a UUID (the column type), or None."""
    if value is None or isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except (TypeError, ValueError):
        return None


# ── which server serves a workspace ─────────────────────────────────────────


def _install_locked() -> bool:
    from core.llm.model_policy_install import current_install_policy

    return current_install_policy() is not None


def serving_workspace(db: Any, workspace_id: Any) -> Optional[UUID]:
    """The workspace whose own server receives this workspace's calls, or None for the install's.

    The workspace's id when it has an active ``own_server`` key, switched on, that carries its own
    address (the row ``byok_endpoint.with_key_endpoint`` hands to the client). Raises
    ``ServingServerUnknown`` when that key cannot be read.

    Under any install model lock (PRD-284, PRD-285 §5.9) always None, with no lookup: a workspace's own
    key is never used there, so a key or an override saved before the lock picks none of its rows.
    """
    workspace = as_uuid(workspace_id)
    if workspace is None or _install_locked():
        return None
    from core.llm.key_resolver import own_key_row

    try:
        row = own_key_row(db, OWN_SERVER, workspace)
    except Exception as exc:
        logger.exception("Could not read the own model server key of workspace %s", workspace)
        raise ServingServerUnknown(KEY_UNREADABLE) from exc
    address = (getattr(row, "base_url", None) or "").strip() if row is not None else ""
    return workspace if address else None


def serving_for_call(llm_config: Any, workspace_id: Any) -> Optional[UUID]:
    """The server a built ``LLMConfig`` sends to: the workspace's own when its address came with the
    workspace's key (``endpoint_from_key``), else the install's (None). No lookup."""
    return as_uuid(workspace_id) if getattr(llm_config, "endpoint_from_key", False) else None


# ── the row for a call ──────────────────────────────────────────────────────


def rows_for_server(db: Any, serving: Optional[UUID], provider: str = OWN_SERVER):
    """Active ``provider`` rows describing ``serving`` (a workspace's, or None: the install's)."""
    from core.models.core import LLMModel

    query = db.query(LLMModel).filter(LLMModel.serving_provider == provider, LLMModel.status == ACTIVE)
    if serving is None:
        return query.filter(LLMModel.workspace_id.is_(None))
    return query.filter(LLMModel.workspace_id == serving)


def row_for_call(db: Any, model_id: str, serving: Optional[UUID], provider: str = OWN_SERVER) -> Any:
    """The active row for ``model_id`` on the server ``serving`` names, or None. A row for the other
    server is no row."""
    from core.models.core import LLMModel

    return rows_for_server(db, serving, provider).filter(LLMModel.model_id == model_id).first()


def own_server_row(db: Any, model_id: str, workspace_id: Any, provider: Optional[str] = OWN_SERVER) -> Any:
    """The row a call from ``workspace_id`` for ``model_id`` on ``provider`` uses, or None.

    None for any provider but ``own_server``, and when the workspace's key cannot be read.
    """
    if normalize_slug(provider) != OWN_SERVER:
        return None
    try:
        serving = serving_workspace(db, workspace_id)
    except ServingServerUnknown:
        return None
    return row_for_call(db, model_id, serving)


def named_row(db: Any, model_id: str, workspace_id: Any, provider: Optional[str]) -> Any:
    """The row a call from ``workspace_id`` for ``model_id`` uses on a provider whose model names are the
    customer's own (``names_as_given``), or None; always None on any other provider.

    On ``own_server`` the row for the server that serves the workspace (:func:`own_server_row`). On any
    other such provider (Azure) the deployment the workspace named itself (its own active row, PRD-287
    US-204), else the install's active row of that name (no workspace: a deployment a system admin named
    on the install's own Azure for every workspace, US-307, D29); never another workspace's. With no
    workspace, only the install's row. The workspace's own deployment of a name comes first and stays
    its own: a call to it off the workspace's own key is refused (:func:`refuse_a_model_not_added`),
    never served by the install's row of that name.
    """
    slug = normalize_slug(provider)
    if slug == OWN_SERVER:
        return own_server_row(db, model_id, workspace_id)
    if not model_is_deployment_name(slug):
        return None
    workspace = as_uuid(workspace_id)
    if workspace is not None:
        named = row_for_call(db, model_id, workspace, slug)
        if named is not None:
            return named
    return row_for_call(db, model_id, None, slug)


def on_own_key(db: Any, workspace_id: Any, provider: str, own_key: Optional[bool] = None) -> bool:
    """Is a call from ``workspace_id`` on ``provider`` made on the workspace's own key? ``own_key`` when
    the caller knows it (a built call's ``is_byok``); else the resolver's first tier as the presence read
    has it (``services.provider_access.own_key_slugs``: the switch on, an active key, keys read here)."""
    if own_key is not None:
        return bool(own_key)
    workspace = as_uuid(workspace_id)
    if workspace is None:
        return False
    from services.provider_access import own_key_slugs

    return normalize_slug(provider) in own_key_slugs(db, workspace)


def deployment_row(db: Any, model_id: str, workspace_id: Any, provider: Optional[str],
                   own_key: Optional[bool] = None) -> Any:
    """The row a call for ``model_id`` on a provider whose names are the customer's own, other than
    ``own_server`` (Azure), is sized and priced by, or None (any other provider, or no such row).

    In order: the deployment ``workspace_id`` named, only for a call on the workspace's own key
    (:func:`on_own_key`: the row describes the workspace's own resource, so a call on the install's key
    is never sized or priced by it); then the install's row of that name on the provider (no workspace:
    seeded, or kept from before named deployments); else None, and the reader reads by name as before."""
    from core.models.core import LLMModel

    slug = normalize_slug(provider)
    if slug == OWN_SERVER or not model_is_deployment_name(slug):
        return None
    if as_uuid(workspace_id) is not None and on_own_key(db, workspace_id, slug, own_key):
        named = named_row(db, model_id, workspace_id, slug)
        if named is not None:
            return named
    return (db.query(LLMModel)
            .filter(LLMModel.serving_provider == slug, LLMModel.model_id == model_id, install_rows_clause())
            .first())


def not_named_sentence(db: Any, model_id: str, workspace_id: Any, provider: Optional[str]) -> Optional[str]:
    """Why ``model_id`` cannot be saved on ``provider`` when it has no row there: on ``own_server``
    :func:`missing_row_sentence`, on another provider whose names are the customer's own that this
    workspace has not named it. None on any other provider."""
    slug = normalize_slug(provider)
    if slug == OWN_SERVER:
        return missing_row_sentence(db, model_id, workspace_id)
    if not model_is_deployment_name(slug):
        return None
    spec = get_spec(slug)
    return NOT_NAMED.format(model_id=model_id, label=spec.label if spec else slug)


def not_added_sentence(model_id: str, on_workspace_server: bool) -> str:
    """Why a call or a save for ``model_id`` is refused: it has no row for its server."""
    if on_workspace_server:
        return (f"The model {model_id} has not been added to your own model server. "
                "Add it in Settings → Models → Your own model server → Models.")
    return f"The model {model_id} is not in this install's list of models on its own server (OWN_MODEL_MODELS)."


def missing_row_sentence(db: Any, model_id: str, workspace_id: Any) -> str:
    """``not_added_sentence`` for the server that serves ``workspace_id``."""
    try:
        on_workspace_server = serving_workspace(db, workspace_id) is not None
    except ServingServerUnknown:
        return KEY_UNREADABLE
    return not_added_sentence(model_id, on_workspace_server)


def workspace_rows_clause(workspace_id: Any):
    """The rows a workspace may read by owner: the install's (no workspace) and its own, never another
    workspace's (PRD-287 US-204: an Azure deployment a workspace named is that workspace's)."""
    from sqlalchemy import or_

    from core.models.core import LLMModel

    workspace = as_uuid(workspace_id)
    if workspace is None:
        return LLMModel.workspace_id.is_(None)
    return or_(LLMModel.workspace_id.is_(None), LLMModel.workspace_id == workspace)


def not_shadowed_clause(workspace_id: Any):
    """Every row but an install's row (no workspace) of a name this workspace named itself on the same
    provider, active: the workspace's own deployment of a name is the one it chooses and calls
    (:func:`named_row`, PRD-287 US-307), so the install's of that name is not listed beside it."""
    from sqlalchemy import or_, select, true
    from sqlalchemy.orm import aliased

    from core.models.core import LLMModel

    workspace = as_uuid(workspace_id)
    if workspace is None:
        return true()
    its_own = aliased(LLMModel)
    named_here = (select(its_own.id)
                  .where(its_own.serving_provider == LLMModel.serving_provider, its_own.model_id == LLMModel.model_id,
                         its_own.workspace_id == workspace, its_own.status == ACTIVE)
                  .exists())
    return or_(LLMModel.workspace_id.isnot(None), ~named_here)


def listed_clause(db: Any, workspace_id: Any):
    """The rows a workspace may list: every row not on ``own_server`` that is the install's or its own
    (:func:`workspace_rows_clause`), less an install's row its own deployment of the name stands in for
    (:func:`not_shadowed_clause`), and the ``own_server`` rows of the server that serves it. With its
    key unreadable, no ``own_server`` row."""
    from sqlalchemy import and_, or_

    from core.models.core import LLMModel

    others = and_(LLMModel.serving_provider != OWN_SERVER, workspace_rows_clause(workspace_id),
                  not_shadowed_clause(workspace_id))
    try:
        serving = serving_workspace(db, workspace_id)
    except ServingServerUnknown:
        return others
    owner = LLMModel.workspace_id.is_(None) if serving is None else LLMModel.workspace_id == serving
    return or_(others, and_(LLMModel.serving_provider == OWN_SERVER, owner))


def install_rows_clause():
    """Every row no workspace named: what a reader with no workspace may list. A workspace's own
    ``own_server`` model and a workspace's named Azure deployment are left out."""
    from core.models.core import LLMModel

    return LLMModel.workspace_id.is_(None)


# ── no row, no run (§5.5 rule 1) ────────────────────────────────────────────


def _open_session() -> Any:
    from core.database.database import SessionLocal

    return SessionLocal()


def _row_exists(serving: Optional[UUID], model_id: str) -> bool:
    """Is there an active row for ``model_id`` on ``serving``, read in a session of its own?"""
    db = _open_session()
    try:
        return row_for_call(db, model_id, serving) is not None
    finally:
        db.close()


def _cache_key(serving: Optional[UUID], model_id: str) -> Tuple[str, str]:
    return (str(serving) if serving is not None else "", model_id)


def forget(serving: Any, model_id: str) -> None:
    """Drop what this process remembers about ``model_id`` on ``serving`` (a change or a removal):
    that it was found, its window (``core.context_guard``) and whether it thinks (``reasoning_request``),
    so a changed mark reaches the next call."""
    from core.context_guard import forget_own_server_window
    from core.llm import reasoning_request

    _found.pop(_cache_key(as_uuid(serving), model_id), None)
    forget_own_server_window(as_uuid(serving), model_id)
    reasoning_request.forget()


def _found_recently(key: Tuple[str, str]) -> bool:
    return _fresh(_found, key)


def _fresh(remembered: Dict[Any, float], key: Any) -> bool:
    expires = remembered.get(key)
    return expires is not None and expires > time.monotonic()


def _not_named_key(workspace: Any, provider: Optional[str], model_id: str) -> Tuple[str, str, str]:
    return (str(as_uuid(workspace) or ""), normalize_slug(provider) or "", model_id)


def forget_deployment(workspace_id: Any, provider: str, model_id: str) -> None:
    """Drop what this process remembers about a deployment ``workspace_id`` named, changed or removed:
    what the call checks remember of it and its window (``core.llm.deployment_window``)."""
    from core.llm.deployment_window import forget_deployment_window

    _not_named.pop(_not_named_key(workspace_id, provider, model_id), None)
    _own_lane_clear.pop(_not_named_key(workspace_id, provider, model_id), None)
    forget_deployment_window(as_uuid(workspace_id), provider, model_id)


def _workspace_named(workspace: UUID, model_id: str, provider: str) -> bool:
    """Has ``workspace`` an active row for ``model_id`` on ``provider``, read in a session of its own?"""
    db = _open_session()
    try:
        return row_for_call(db, model_id, workspace, provider) is not None
    finally:
        db.close()


def _refuse_a_deployment_off_its_key(llm_config: Any, workspace_id: Any, provider: Optional[str],
                                     is_byok: bool) -> None:
    """Raise ``ModelNotAdded`` for a call to a deployment ``workspace_id`` named (a ``names_as_given``
    provider other than ``own_server``: Azure) that is not on the workspace's own key. The row describes
    the workspace's own resource, so the install's key never serves it, nor is the call priced by it.

    ``workspace_id`` is the workspace the call is priced for (``usage_tracker.calling_workspace``), so the
    check and the price never disagree. A call that no source ties to a workspace passes, by rule: it
    is install-level work (a settings-built service model, a system task) on the install's own
    Azure, and with no workspace the price reads no workspace's row (``deployment_row``).

    "Not named" is remembered for ``FOUND_TTL_SECONDS`` per workspace, provider and name, and dropped
    when the workspace names or removes that deployment (:func:`forget_deployment`). A stale "not named"
    can let one call through on the install's key, but never changes what it costs: the price reads a
    workspace's deployment only for a call on that workspace's own key (``deployment_row``). A failed
    read is never remembered and refuses the call.

    A call on the workspace's own key goes to :func:`_refuse_an_install_deployment_on_its_key` instead."""
    workspace = as_uuid(workspace_id)
    if workspace is None or not model_is_deployment_name(provider):
        return
    if is_byok:
        _refuse_an_install_deployment_on_its_key(llm_config, workspace, provider)
        return
    model_id = getattr(llm_config, "model", None) or ""
    key = _not_named_key(workspace, provider, model_id)
    if _fresh(_not_named, key):
        return
    try:
        named = _workspace_named(workspace, model_id, provider)
    except Exception as exc:
        logger.exception("Could not look up %s on %s for workspace %s", model_id, provider, workspace)
        raise ModelNotAdded(NAMED_CHECK_FAILED.format(model_id=model_id)) from exc
    if not named:
        _not_named[key] = time.monotonic() + FOUND_TTL_SECONDS
        return
    spec = get_spec(provider)
    raise ModelNotAdded(NOT_ON_OWN_KEY.format(model_id=model_id, label=spec.label if spec else provider))


def _clear_on_own_key(workspace: UUID, model_id: str, provider: str) -> bool:
    """May a call on ``workspace``'s own key go to ``model_id`` on ``provider``: the workspace named that
    deployment itself, or the install has no deployment of the name? Read in a session of its own, from
    the workspace's own rows and the install's only."""
    db = _open_session()
    try:
        if row_for_call(db, model_id, workspace, provider) is not None:
            return True
        return row_for_call(db, model_id, None, provider) is None
    finally:
        db.close()


def install_deployment_sentence(provider: str) -> str:
    """The sentence the model choice gives for the install's deployment while a workspace is on its own key
    (``model_choice.DEPLOYMENT_LANE_MESSAGES``), so a save and a call refuse in the same words."""
    from core.llm.no_key import provider_label
    from services.model_choice import (
        DEPLOYMENT_LANE_MESSAGES,
        DEPLOYMENT_PROVIDER_NAMES,
        REASON_INSTALL_DEPLOYMENT_ON_OWN_KEY,
    )

    name = DEPLOYMENT_PROVIDER_NAMES.get(provider) or provider_label(provider)
    return DEPLOYMENT_LANE_MESSAGES[REASON_INSTALL_DEPLOYMENT_ON_OWN_KEY].format(name=name)


def _refuse_an_install_deployment_on_its_key(llm_config: Any, workspace: UUID, provider: str) -> None:
    """Raise ``ModelNotAdded`` for a call on the workspace's own key (``is_byok``) to a deployment named on
    the install's own Azure (a row with no workspace, PRD-287 US-307) that the workspace has not named
    itself: the deployment is on the install's resource, so the workspace's own key and endpoint never
    reach it. Such a call comes from an agent saved on the install's deployment before the workspace
    switched "use my key" on. The sentence is the model choice's (:func:`install_deployment_sentence`).

    A name the workspace named itself goes ahead, as does one the install has not named (the workspace's
    own resource answers for it). That answer is remembered for ``FOUND_TTL_SECONDS`` per workspace,
    provider and name, and dropped when the workspace names or removes the deployment
    (:func:`forget_deployment`); a deployment the install names afterwards is refused once that time
    has passed. A refusal is never remembered; a failed read refuses the call and is not remembered."""
    model_id = getattr(llm_config, "model", None) or ""
    key = _not_named_key(workspace, provider, model_id)
    if _fresh(_own_lane_clear, key):
        return
    try:
        clear = _clear_on_own_key(workspace, model_id, provider)
    except Exception as exc:
        logger.exception("Could not look up %s on %s for workspace %s", model_id, provider, workspace)
        raise ModelNotAdded(NAMED_CHECK_FAILED.format(model_id=model_id)) from exc
    if not clear:
        raise ModelNotAdded(install_deployment_sentence(provider))
    _own_lane_clear[key] = time.monotonic() + FOUND_TTL_SECONDS


def refuse_a_model_not_added(llm_config: Any, workspace_id: Any, is_byok: bool = False) -> None:
    """Raise ``ModelNotAdded`` for a call with no row it may run on:

    - an ``own_server`` call whose model has no active row for the server that receives it;
    - a call to a deployment the workspace named on Azure that is not on the workspace's own key
      (``is_byok``, as ``key_resolver`` resolved it): never served on the install's Azure;
    - a call on the workspace's own Azure key to a deployment named on the install's Azure that the
      workspace has not named itself: never sent to the workspace's own resource.

    Any other call passes untouched. ``LLMManager`` passes the workspace the call is priced for
    (``usage_tracker.calling_workspace``). Reads the database: run it off the event loop (``LLMManager``
    runs it on its credit gate's thread).
    """
    provider = normalize_slug(getattr(getattr(llm_config, "provider", None), "value", None))
    if provider != OWN_SERVER:
        _refuse_a_deployment_off_its_key(llm_config, workspace_id, provider, is_byok)
        return
    model_id = getattr(llm_config, "model", None) or ""
    on_workspace_server = bool(getattr(llm_config, "endpoint_from_key", False))
    serving = serving_for_call(llm_config, workspace_id)
    if on_workspace_server and serving is None:
        raise ModelNotAdded(not_added_sentence(model_id, True))
    key = _cache_key(serving, model_id)
    if _found_recently(key):
        return
    try:
        found = _row_exists(serving, model_id)
    except Exception as exc:
        logger.exception("Could not look up %s on own_server", model_id)
        raise ModelNotAdded(CHECK_FAILED) from exc
    if not found:
        raise ModelNotAdded(not_added_sentence(model_id, on_workspace_server))
    _found[key] = time.monotonic() + FOUND_TTL_SECONDS


# ── a model's size (§5.5) ───────────────────────────────────────────────────


def _positive(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def default_max_output_tokens(context_window: int) -> int:
    """The most a model may write when nobody says: a quarter of its window, at most 4,096."""
    share = int(context_window or 0) // DEFAULT_OUTPUT_SHARE_DIVISOR
    return max(MIN_OUTPUT_TOKENS, min(share, DEFAULT_OUTPUT_CAP_TOKENS))


def _room_sentence(room: int, needed: int) -> str:
    return (f"This model leaves {max(0, room):,} tokens to read after its answer and the margin, and a "
            f"turn needs at least {needed:,} (OWN_MODEL_MIN_INPUT_TOKENS). Give it a larger context window "
            "or a smaller most it may write.")


def size_refusal(context_window: Any, max_output_tokens: Any) -> Optional[str]:
    """Why a model of this size is refused, as a plain sentence, or None when it may be used.

    The one place a model's numbers are judged: adding, changing and seeding all ask it. §5.5 rule 4:
    the room it leaves to read (its window, less the most it may write, less ``CONTEXT_FIT_MARGIN``
    of the window) must be at least ``OWN_MODEL_MIN_INPUT_TOKENS``; the sentence gives both numbers.
    """
    from core.llm.fit_settings import min_input_tokens, room_to_read

    if not _positive(context_window):
        return "The context window must be a positive number of tokens."
    if not _positive(max_output_tokens):
        return "The most the model may write must be a positive number of tokens."
    if max(context_window, max_output_tokens) > MAX_SIZE_TOKENS:
        return (f"The context window and the most the model may write can each be at most "
                f"{MAX_SIZE_TOKENS:,} tokens.")
    room, needed = room_to_read(context_window, max_output_tokens), min_input_tokens()
    if max_output_tokens >= context_window:
        return (f"The most the model may write ({max_output_tokens:,} tokens) must be less than its "
                f"context window ({context_window:,} tokens), so it has room to read. "
                + _room_sentence(room, needed))
    if room < needed:
        return _room_sentence(room, needed)
    return None


def name_refusal(model_id: str) -> Optional[str]:
    """Why a model name is refused, or None: a control character (a line break, a tab) would be sent
    to the server and written to the logs as it is. Adding and seeding both ask it."""
    if any(unicodedata.category(character) == CONTROL_CATEGORY for character in model_id or ""):
        return NAME_HAS_CONTROL_CHARACTERS
    return None


def reported_context_window(listed: Any) -> Optional[int]:
    """The window a server's model list reports for one model (vLLM's ``max_model_len``), or None."""
    value = getattr(listed, "max_model_len", None)
    if value is None:
        value = (getattr(listed, "model_extra", None) or {}).get("max_model_len")
    return value if _positive(value) else None


# ── the rows a workspace adds, changes and removes ──────────────────────────


def added_names(db: Any, workspace_id: Any) -> set:
    """The model names this workspace has added to its own server and can use: its ACTIVE rows. A row a
    lock set inactive is not added: adding its name again brings it back (:func:`add_row`)."""
    from core.models.core import LLMModel

    rows = (db.query(LLMModel.model_id)
            .filter(LLMModel.serving_provider == OWN_SERVER, LLMModel.workspace_id == as_uuid(workspace_id),
                    LLMModel.status == ACTIVE)
            .all())
    return {row[0] for row in rows}


def _named_row(db: Any, model_id: str, workspace: UUID, provider: str = OWN_SERVER) -> Any:
    """This workspace's own ``provider`` row of ``model_id``, active or not, or None (one at most:
    the unique rule holds a name once per workspace)."""
    from core.models.core import LLMModel

    return (db.query(LLMModel)
            .filter(LLMModel.serving_provider == provider, LLMModel.model_id == model_id,
                    LLMModel.workspace_id == workspace)
            .first())


def name_taken_sentence(db: Any, model_id: str, workspace_id: Any, provider: str = OWN_SERVER) -> Optional[str]:
    """Why ``model_id`` cannot be added to this workspace on ``provider``, or None: the workspace has
    already added a model of that name there and it is active. A model of the same name in another
    workspace, or in the install's list, is no clash (PRD-285 §5.12, PRD-287 US-204); this workspace's
    row a lock set inactive is no clash either, adding the name brings it back."""
    workspace = as_uuid(workspace_id)
    if workspace is None:
        return None
    held = _named_row(db, model_id, workspace, provider)
    return ALREADY_ADDED.format(model_id=model_id) if held is not None and held.status == ACTIVE else None


def row_fields(model_id: str, context_window: int, max_output_tokens: int, *, supports_functions: bool,
               supports_vision: bool, display_name: Optional[str], supports_reasoning: bool = False,
               workspace_id: Optional[UUID]) -> Dict[str, Any]:
    """The columns of an ``own_server`` row: free (both prices an explicit 0), active, ``sourcing`` the
    registry kind, its name the server's own. ``supports_reasoning`` is the person's word that the model
    thinks before it answers: the catalogue's mark a thinking level needs to reach it
    (``core.llm.reasoning_request.takes_level``); no source fills it for a server of your own."""
    return {
        "provider": OWN_SERVER,
        "serving_provider": OWN_SERVER,
        "model_id": model_id,
        "display_name": (display_name or "").strip() or model_id,
        "model_family": OWN_SERVER,
        "context_window": context_window,
        "max_output_tokens": max_output_tokens,
        "supports_functions": supports_functions,
        "supports_vision": supports_vision,
        "supports_reasoning": supports_reasoning,
        "supports_streaming": True,
        "input_cost_per_1k_tokens": 0.0,
        "output_cost_per_1k_tokens": 0.0,
        "status": ACTIVE,
        "sourcing": SOURCING,
        "capabilities": {},
        "recommended_for": [],
        "tags": [],
        "external_id": model_id,
        "workspace_id": workspace_id,
    }


def add_row(db: Any, workspace_id: Any, fields: Dict[str, Any]) -> Any:
    """The workspace's row of ``fields``' name on ``fields``' serving provider (``own_server``, or Azure
    for a named deployment). Flushed, not committed.

    The row is the model being added: the workspace's own active catalogue row is what lists it, lets it
    be chosen and lets it be called (:func:`listed_clause`, :func:`refuse_a_model_not_added`). No row is
    written to ``workspace_models`` (PRD-287 US-306); a row an earlier release wrote there is kept, as the
    workspace's own approval state of the model, and goes when the model is removed.

    Always the workspace's row: ``fields``' ``workspace_id`` is replaced by the workspace's, and an id that
    is not a workspace's raises ``ValueError`` (``NO_WORKSPACE``), so no add makes an install's row.
    When the workspace's row of the name was set inactive (a lock on the install's own model server
    retires it), that row comes back with ``fields`` instead of a second row the unique rule would
    refuse. An active row of the name is never changed here: the insert meets the unique rule."""
    workspace = as_uuid(workspace_id)
    if workspace is None:
        raise ValueError(NO_WORKSPACE)
    owned = {**fields, "workspace_id": workspace}
    retired = _named_row(db, owned["model_id"], workspace, owned.get("serving_provider") or OWN_SERVER)
    if retired is not None and retired.status != ACTIVE:
        return _revive(db, retired, owned)
    return insert_row(db, owned)


def insert_row(db: Any, fields: Dict[str, Any]) -> Any:
    """A new ``llm_models`` row of ``fields`` exactly as given, installed for nobody. Flushed, not committed.

    The one insert of a named row: a workspace's add (:func:`add_row`) and a deployment named on the
    install's own Azure (``core/llm/install_azure_deployments.py``, ``fields``' ``workspace_id`` None) both
    make it."""
    from sqlalchemy import null

    from core.models.core import LLMModel

    # A fact given as None is stored empty. Handed a plain None, the ORM writes the column's default
    # instead (False for an ability), and "not known" would be stored as "no".
    row = LLMModel(**{column: null() if value is None else value for column, value in fields.items()})
    db.add(row)
    db.flush()
    return row


def _revive(db: Any, row: Any, fields: Dict[str, Any]) -> Any:
    """``row`` with ``fields``: active again, with the sizes and abilities just given. A
    ``workspace_models`` row an earlier release wrote for it is left as it is: a quarantine there is the
    workspace's own restriction and is kept."""
    for column, value in fields.items():
        setattr(row, column, value)
    db.flush()
    return row


def workspace_row(db: Any, row_id: int, workspace_id: Any, provider: str = OWN_SERVER) -> Any:
    """The workspace's own ``provider`` row with this id, or None (another workspace's or the
    install's row, or a row on another provider, is never returned)."""
    from core.models.core import LLMModel

    workspace = as_uuid(workspace_id)
    if workspace is None:
        return None
    return (db.query(LLMModel)
            .filter(LLMModel.id == row_id, LLMModel.serving_provider == provider, LLMModel.workspace_id == workspace)
            .first())


def agents_using(db: Any, workspace_id: Any, model_id: str, provider: str = OWN_SERVER) -> List[str]:
    """The names of this workspace's agents whose stored model is ``model_id`` on ``provider`` (an
    alias of it counts). Auto is one of them: Settings → Orchestrator stores its model on Auto's own row
    (``sync_auto_llm``). Only each agent's name and model config are read."""
    from core.models.core import Agent

    agents = (db.query(Agent.name, Agent.model_config).filter(Agent.workspace_id == as_uuid(workspace_id))
              .order_by(Agent.name).all())
    return [name for name, model_config in agents if names_this_model(model_config, model_id, provider)]


def names_this_model(model_config: Any, model_id: str, provider: str) -> bool:
    """Is an agent's stored ``model_config`` the model ``model_id`` on ``provider`` (an alias of it counts)?"""
    if not isinstance(model_config, dict):
        return False
    return (model_config.get("model_id") == model_id
            and normalize_slug(model_config.get("provider")) == normalize_slug(provider))


def in_use_sentence(model_id: str, agent_names: List[str]) -> str:
    """Why a model an agent uses cannot be removed, naming the agents."""
    who = "that agent" if len(agent_names) == 1 else "those agents"
    return f"{model_id} is used by {', '.join(agent_names)}. Give {who} another model first."


__all__ = [
    "ACTIVE", "ALREADY_ADDED", "CHECK_FAILED", "DEFAULT_OUTPUT_CAP_TOKENS", "DEFAULT_OUTPUT_SHARE_DIVISOR", "FOUND_TTL_SECONDS",
    "INACTIVE", "KEY_UNREADABLE", "MAX_SIZE_TOKENS", "ModelNotAdded", "NAME_FIXED", "NAME_HAS_CONTROL_CHARACTERS",
    "NAMED_CHECK_FAILED", "NOT_NAMED", "NOT_ON_OWN_KEY", "NOT_YOURS", "NO_SERVER", "NO_WORKSPACE", "OWN_SERVER",
    "SOURCING", "ServingServerUnknown", "add_row", "added_names", "agents_using", "as_uuid",
    "default_max_output_tokens", "deployment_row", "forget", "forget_deployment", "in_use_sentence",
    "insert_row", "install_rows_clause", "listed_clause",
    "missing_row_sentence", "name_refusal", "name_taken_sentence", "named_row", "names_this_model",
    "not_added_sentence", "not_shadowed_clause",
    "not_named_sentence", "on_own_key", "own_server_row",
    "refuse_a_model_not_added", "reported_context_window", "row_fields", "row_for_call", "rows_for_server",
    "serving_for_call",
    "serving_workspace", "size_refusal", "workspace_row", "workspace_rows_clause",
]
