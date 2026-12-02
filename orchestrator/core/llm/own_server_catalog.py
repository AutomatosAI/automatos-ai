"""The install's own model server's models, seeded from ``OWN_MODEL_MODELS`` (PRD-285 §5.4).

The twin of ``core/llm/bedrock_catalog.py``'s ``sync_locked_bedrock_catalog``, run at the leader seed
stage (``core/seeds/leader_stage.py``) and by ``core/seeds/seed_models.py``. It differs where a lock
and a list differ:

- it touches ``own_server`` rows with no workspace only: every other row, and a workspace's own
  ``own_server`` row, is left as it is (Bedrock's lock retires every other row), but for a name the
  list gives under a lock on the install's own server (below);
- a row the setting no longer names is set inactive, never deleted;
- each seeded row is installed for every active workspace (and the configured default workspace),
  reusing Bedrock's ``_active_workspace_ids``; an install a workspace removed is not put back,
  where Bedrock's lock re-activates installs and removes every other.

A malformed setting, or an entry that fails the size check (``own_server_models.size_refusal``), is
logged with the reason and skipped: it never stops start-up. An entry whose name a workspace's own
row already holds is logged and skipped (one row per name until Wave 4), except under a lock on the
install's own model server (PRD-285 §5.9), where the install takes that row, logged: a model the lock
allows must be able to run.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from core.llm import own_server_models as own

logger = logging.getLogger(__name__)

MAX_MODEL_ID_LENGTH = 255
_ZERO_COUNTS = {"upserted": 0, "deactivated_models": 0, "workspace_installed": 0, "skipped": 0}


def _parsed(raw: Optional[str]) -> Optional[List[Any]]:
    """The setting as a list, ``[]`` when empty, or None (logged) when it is not a JSON list."""
    text = (raw or "").strip()
    if not text:
        return []
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        logger.warning("OWN_MODEL_MODELS is not valid JSON (%s); the install's models are left as they are", exc.msg)
        return None
    if not isinstance(value, list):
        logger.warning("OWN_MODEL_MODELS must be a JSON list; the install's models are left as they are")
        return None
    return value


def _flag(entry: Dict[str, Any], name: str, default: bool) -> Optional[bool]:
    value = entry.get(name, default)
    return value if isinstance(value, bool) else None


def _entry_fields(entry: Any) -> Dict[str, Any]:
    """The row columns for one entry, or ``{"refused": reason}``."""
    if not isinstance(entry, dict):
        return {"refused": "an entry is not an object"}
    model_id = entry.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip() or len(model_id.strip()) > MAX_MODEL_ID_LENGTH:
        return {"refused": "model_id must be a name of 1 to 255 characters"}
    model_id = model_id.strip()
    name_refusal = own.name_refusal(model_id)
    if name_refusal:
        return {"refused": name_refusal}
    context_window = entry.get("context_window")
    max_output = entry.get("max_output_tokens")
    if max_output is None and isinstance(context_window, int) and not isinstance(context_window, bool):
        max_output = own.default_max_output_tokens(context_window)
    refusal = own.size_refusal(context_window, max_output)
    functions, vision = _flag(entry, "supports_functions", True), _flag(entry, "supports_vision", False)
    if refusal is None and (functions is None or vision is None):
        refusal = "supports_functions and supports_vision must be true or false"
    if refusal:
        return {"refused": f"{model_id}: {refusal}"}
    return own.row_fields(model_id, context_window, max_output, supports_functions=functions,
                          supports_vision=vision, display_name=None, workspace_id=None)


def _install_takes_the_name() -> bool:
    """Is the install locked to its own model server (PRD-285 §5.9)? Then the install's list is the only
    list, and a workspace's row holding a name the list gives becomes the install's."""
    from core.llm.model_policy_install import current_install_policy
    from core.llm.own_server_lock import locks_to_own_server

    return locks_to_own_server(current_install_policy())


def _upsert(db: Any, fields: Dict[str, Any]) -> Any:
    """The install's row for ``fields`` created or brought up to date. When a workspace's own row already
    holds the name: under a lock on the install's own model server the install takes the row (no
    workspace, the list's fields, active; logged), else None (logged)."""
    from core.models.core import LLMModel

    model_id = fields["model_id"]
    row = (db.query(LLMModel)
           .filter(LLMModel.serving_provider == own.OWN_SERVER, LLMModel.model_id == model_id).first())
    if row is not None and row.workspace_id is not None:
        if not _install_takes_the_name():
            logger.warning("OWN_MODEL_MODELS names %s, which a workspace already added to its own model server; "
                           "skipped (one row per name for now)", model_id)
            return None
        logger.warning("OWN_MODEL_MODELS names %s, which a workspace had added to its own model server: the "
                       "install is locked to its own model server, so the install takes the name and the row "
                       "is now the install's", model_id)
    if row is None:
        row = LLMModel(**fields)
        db.add(row)
    else:
        for column, value in fields.items():
            setattr(row, column, value)
    db.flush()
    return row


def _seeded_rows(db: Any, entries: List[Any]) -> List[Any]:
    """The rows the setting names, each entry checked; a refused or held entry is logged and skipped."""
    rows, seen = [], set()
    for entry in entries:
        fields = _entry_fields(entry)
        if "refused" in fields:
            logger.warning("OWN_MODEL_MODELS entry skipped: %s", fields["refused"])
            continue
        if fields["model_id"] in seen:
            logger.warning("OWN_MODEL_MODELS names %s twice; the first entry is used", fields["model_id"])
            continue
        seen.add(fields["model_id"])
        row = _upsert(db, fields)
        if row is not None:
            rows.append(row)
    return rows


def _deactivate_unnamed(db: Any, named_ids: set) -> int:
    """Set inactive every install row on your own server the setting no longer names. Never deletes."""
    count = 0
    for row in own.rows_for_server(db, None).all():
        if row.id not in named_ids:
            row.status = own.INACTIVE
            count += 1
    return count


def _install_for_workspaces(db: Any, rows: List[Any], default_workspace_id: Optional[str]) -> int:
    """Install each row for every active workspace that has never had it, so the pickers list it. With
    no rows, nothing is asked of the database: most installs name no models of their own."""
    if not rows:
        return 0
    from core.llm.bedrock_catalog import _active_workspace_ids
    from core.models.core import WorkspaceModel

    installed = 0
    for workspace_id in _active_workspace_ids(db, default_workspace_id):
        held = {r[0] for r in db.query(WorkspaceModel.model_id).filter(WorkspaceModel.workspace_id == workspace_id).all()}
        for row in rows:
            if row.id not in held:
                db.add(WorkspaceModel(workspace_id=workspace_id, model_id=row.id, is_active=True, source="admin"))
                installed += 1
    return installed


def named_entries(raw: Optional[str]) -> Optional[Dict[str, Optional[str]]]:
    """Each model the setting names, with why its entry is refused (None: the seed accepts it), judged as
    the seed judges it (``_entry_fields``: the name, the size rule, the two abilities). A name given twice
    is judged as the seed judges it: the seed skips a refused entry and keeps the first entry it accepts,
    so a name is accepted when any of its entries is, and otherwise carries its first entry's refusal.
    None when the setting is not a JSON list. PRD-285 §5.9: the start-up of an install locked to its own
    model server asks it, so no model the lock allows is one the seed would skip."""
    entries = _parsed(raw)
    if entries is None:
        return None
    named: Dict[str, Optional[str]] = {}
    for entry in entries:
        model_id = entry.get("model_id") if isinstance(entry, dict) else None
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        name = model_id.strip()
        if name in named and named[name] is None:
            continue  # an accepted entry holds the name, as the seed's first accepted entry does
        refused = _entry_fields(entry).get("refused")
        if refused is None or name not in named:
            named[name] = refused
    return named


def sync_own_server_catalog(db: Any, raw: Optional[str], *, default_workspace_id: Optional[str] = None) -> Dict[str, int]:
    """Seed the install's own model server's models from ``raw`` (the ``OWN_MODEL_MODELS`` setting).

    Rows carry no workspace and zero prices. A malformed setting changes nothing. Commits.
    """
    entries = _parsed(raw)
    if entries is None:
        return dict(_ZERO_COUNTS)
    rows = _seeded_rows(db, entries)
    deactivated = _deactivate_unnamed(db, {row.id for row in rows})
    installed = _install_for_workspaces(db, rows, default_workspace_id)
    db.commit()
    counts = {"upserted": len(rows), "deactivated_models": deactivated, "workspace_installed": installed,
              "skipped": len(entries) - len(rows)}
    logger.info("Own model server catalog seeded: %(upserted)d upserted, %(deactivated_models)d set inactive, "
                "%(workspace_installed)d workspace installs, %(skipped)d skipped", counts)
    return counts


__all__ = ["MAX_MODEL_ID_LENGTH", "named_entries", "sync_own_server_catalog"]
