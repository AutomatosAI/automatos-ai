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
"""
from __future__ import annotations

import logging
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from core.llm.providers import KIND_OWN, normalize_slug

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

NO_SERVER = "Add your model server in Settings → Model keys first."
KEY_UNREADABLE = "Your model server's key could not be read. Save it again in Settings → Model keys."
CHECK_FAILED = "The models on your own model server could not be checked just now. Try again."
NOT_YOURS = "That model is not on your own model server."
NAME_FIXED = "A model's name can't be changed. Remove it and add it again under the new name."
ALREADY_ADDED = "{model_id} is already added."
NO_WORKSPACE = "A model on a workspace's own model server needs that workspace's id."
NAME_HAS_CONTROL_CHARACTERS = "A model's name can't contain control characters such as line breaks or tabs."
CONTROL_CATEGORY = "Cc"  # Unicode's control characters

_found: Dict[Tuple[str, str], float] = {}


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


def rows_for_server(db: Any, serving: Optional[UUID]):
    """Active ``own_server`` rows describing ``serving`` (a workspace's server, or None: the install's)."""
    from core.models.core import LLMModel

    query = db.query(LLMModel).filter(LLMModel.serving_provider == OWN_SERVER, LLMModel.status == ACTIVE)
    if serving is None:
        return query.filter(LLMModel.workspace_id.is_(None))
    return query.filter(LLMModel.workspace_id == serving)


def row_for_call(db: Any, model_id: str, serving: Optional[UUID]) -> Any:
    """The active row for ``model_id`` on the server ``serving`` names, or None. A row for the other
    server is no row."""
    from core.models.core import LLMModel

    return rows_for_server(db, serving).filter(LLMModel.model_id == model_id).first()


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


def not_added_sentence(model_id: str, on_workspace_server: bool) -> str:
    """Why a call or a save for ``model_id`` is refused: it has no row for its server."""
    if on_workspace_server:
        return (f"The model {model_id} has not been added to your own model server. "
                "Add it in Settings → Model keys → Models.")
    return f"The model {model_id} is not in this install's list of models on its own server (OWN_MODEL_MODELS)."


def missing_row_sentence(db: Any, model_id: str, workspace_id: Any) -> str:
    """``not_added_sentence`` for the server that serves ``workspace_id``."""
    try:
        on_workspace_server = serving_workspace(db, workspace_id) is not None
    except ServingServerUnknown:
        return KEY_UNREADABLE
    return not_added_sentence(model_id, on_workspace_server)


def listed_clause(db: Any, workspace_id: Any):
    """The rows a workspace may list: every row not on ``own_server``, and the ``own_server`` rows of
    the server that serves it. With its key unreadable, no ``own_server`` row."""
    from sqlalchemy import or_

    from core.models.core import LLMModel

    others = LLMModel.serving_provider != OWN_SERVER
    try:
        serving = serving_workspace(db, workspace_id)
    except ServingServerUnknown:
        return others
    owner = LLMModel.workspace_id.is_(None) if serving is None else LLMModel.workspace_id == serving
    return or_(others, owner)


def install_rows_clause():
    """Every row but a workspace's own ``own_server`` row: what a reader with no workspace may list."""
    from sqlalchemy import or_

    from core.models.core import LLMModel

    return or_(LLMModel.serving_provider != OWN_SERVER, LLMModel.workspace_id.is_(None))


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
    that it was found, and its window (``core.context_guard``)."""
    from core.context_guard import forget_own_server_window

    _found.pop(_cache_key(as_uuid(serving), model_id), None)
    forget_own_server_window(as_uuid(serving), model_id)


def _found_recently(key: Tuple[str, str]) -> bool:
    expires = _found.get(key)
    return expires is not None and expires > time.monotonic()


def refuse_a_model_not_added(llm_config: Any, workspace_id: Any) -> None:
    """Raise ``ModelNotAdded`` for an ``own_server`` call whose model has no active row for the server
    that receives it. Any other provider passes untouched.

    Reads the database: run it off the event loop (``LLMManager`` runs it on its credit gate's thread).
    """
    provider = getattr(getattr(llm_config, "provider", None), "value", None)
    if normalize_slug(provider) != OWN_SERVER:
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


def _named_row(db: Any, model_id: str, workspace: UUID) -> Any:
    """This workspace's own ``own_server`` row of ``model_id``, active or not, or None (one at most:
    the unique rule holds a name once per workspace)."""
    from core.models.core import LLMModel

    return (db.query(LLMModel)
            .filter(LLMModel.serving_provider == OWN_SERVER, LLMModel.model_id == model_id,
                    LLMModel.workspace_id == workspace)
            .first())


def name_taken_sentence(db: Any, model_id: str, workspace_id: Any) -> Optional[str]:
    """Why ``model_id`` cannot be added to this workspace's own server, or None: the workspace has
    already added a model of that name and it is active. A model of the same name in another workspace,
    or in the install's list, describes another server and is no clash (PRD-285 §5.12); this workspace's
    row a lock set inactive is no clash either, adding the name brings it back."""
    workspace = as_uuid(workspace_id)
    if workspace is None:
        return None
    held = _named_row(db, model_id, workspace)
    return ALREADY_ADDED.format(model_id=model_id) if held is not None and held.status == ACTIVE else None


def row_fields(model_id: str, context_window: int, max_output_tokens: int, *, supports_functions: bool,
               supports_vision: bool, display_name: Optional[str], workspace_id: Optional[UUID]) -> Dict[str, Any]:
    """The columns of an ``own_server`` row: free (both prices an explicit 0), active, ``sourcing`` the
    registry kind, its name the server's own."""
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
    """The workspace's ``own_server`` row of ``fields``' name, installed for it so the pickers list it.
    Flushed, not committed.

    Always the workspace's row: ``fields``' ``workspace_id`` is replaced by the workspace's, and an id that
    is not a workspace's raises ``ValueError`` (``NO_WORKSPACE``), so no add makes an install's row.
    When the workspace's row of the name was set inactive (a lock on the install's own model server
    retires it), that row comes back with ``fields`` instead of a second row the unique rule would
    refuse. An active row of the name is never changed here: the insert meets the unique rule."""
    workspace = as_uuid(workspace_id)
    if workspace is None:
        raise ValueError(NO_WORKSPACE)
    owned = {**fields, "workspace_id": workspace}
    retired = _named_row(db, owned["model_id"], workspace)
    if retired is not None and retired.status != ACTIVE:
        return _revive(db, retired, owned)
    return _insert(db, owned)


def _insert(db: Any, fields: Dict[str, Any]) -> Any:
    from core.models.core import LLMModel, WorkspaceModel

    row = LLMModel(**fields)
    db.add(row)
    db.flush()
    db.add(WorkspaceModel(workspace_id=fields["workspace_id"], model_id=row.id, is_active=True, source="marketplace"))
    row.install_count = 1
    db.flush()
    return row


def _revive(db: Any, row: Any, fields: Dict[str, Any]) -> Any:
    """``row`` with ``fields`` (active, the sizes and abilities just given) and its install for the
    workspace active again; a new install when it has none. A quarantine on the install is the
    workspace's own restriction and is kept."""
    from core.models.core import WorkspaceModel

    for column, value in fields.items():
        setattr(row, column, value)
    install = (db.query(WorkspaceModel)
               .filter(WorkspaceModel.workspace_id == fields["workspace_id"], WorkspaceModel.model_id == row.id)
               .first())
    if install is None:
        db.add(WorkspaceModel(workspace_id=fields["workspace_id"], model_id=row.id, is_active=True,
                              source="marketplace"))
    else:
        install.is_active = True
    row.install_count = max(int(row.install_count or 0), 1)
    db.flush()
    return row


def workspace_row(db: Any, row_id: int, workspace_id: Any) -> Any:
    """The workspace's own ``own_server`` row with this id, or None (another workspace's or the
    install's row is never returned)."""
    from core.models.core import LLMModel

    workspace = as_uuid(workspace_id)
    if workspace is None:
        return None
    return (db.query(LLMModel)
            .filter(LLMModel.id == row_id, LLMModel.serving_provider == OWN_SERVER, LLMModel.workspace_id == workspace)
            .first())


def agents_using(db: Any, workspace_id: Any, model_id: str) -> List[str]:
    """The names of this workspace's agents whose stored model is ``model_id`` on ``own_server``. Auto is
    one of them: Settings → Orchestrator stores its model on Auto's own row (``sync_auto_llm``). Only
    each agent's name and model config are read."""
    from core.models.core import Agent

    agents = (db.query(Agent.name, Agent.model_config).filter(Agent.workspace_id == as_uuid(workspace_id))
              .order_by(Agent.name).all())
    return [name for name, model_config in agents if _names_this_model(model_config, model_id)]


def _names_this_model(model_config: Any, model_id: str) -> bool:
    if not isinstance(model_config, dict):
        return False
    return model_config.get("model_id") == model_id and normalize_slug(model_config.get("provider")) == OWN_SERVER


def in_use_sentence(model_id: str, agent_names: List[str]) -> str:
    """Why a model an agent uses cannot be removed, naming the agents."""
    who = "that agent" if len(agent_names) == 1 else "those agents"
    return f"{model_id} is used by {', '.join(agent_names)}. Give {who} another model first."


__all__ = [
    "ACTIVE", "ALREADY_ADDED", "CHECK_FAILED", "DEFAULT_OUTPUT_CAP_TOKENS", "DEFAULT_OUTPUT_SHARE_DIVISOR", "FOUND_TTL_SECONDS",
    "INACTIVE", "KEY_UNREADABLE", "MAX_SIZE_TOKENS", "ModelNotAdded", "NAME_FIXED", "NAME_HAS_CONTROL_CHARACTERS",
    "NOT_YOURS", "NO_SERVER", "NO_WORKSPACE", "OWN_SERVER",
    "SOURCING", "ServingServerUnknown", "add_row", "added_names", "agents_using", "as_uuid",
    "default_max_output_tokens", "forget", "in_use_sentence", "install_rows_clause", "listed_clause",
    "missing_row_sentence", "name_refusal", "name_taken_sentence", "not_added_sentence", "own_server_row",
    "refuse_a_model_not_added", "reported_context_window", "row_fields", "row_for_call", "rows_for_server",
    "serving_for_call",
    "serving_workspace", "size_refusal", "workspace_row",
]
