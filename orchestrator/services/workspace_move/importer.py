"""PRD-273 Wave 2 (§5.4) — top-level workspace import orchestrator.

Shared by both the HTTP import job (``import_jobs.py``) and the server-side CLI
(``scripts/workspace_move.py``). Every category runs in its own transaction (or savepoint in
transactional tests); on failure, all DB writes AND in-memory state (ID maps, Auto IDs, dropped
references) for that category roll back cleanly, and any spooled temp files are always cleaned up.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from config import config
from core.models.workspaces import Workspace
from services.workspace_move.files import FILES_INDEX
from services.workspace_move.import_auto import apply_heartbeat_after_commit, apply_workspace_and_auto
from services.workspace_move.import_files import (
    ProgressCallback, RestoredDocument, cleanup_restored_docs, reindex_documents, restore_files,
)
from services.workspace_move.import_memory import import_memories
from services.workspace_move.import_rows import (
    ImportState, TargetSchema, apply_deferred_cross_refs, build_ref_maps, import_table_rows,
    load_existing_id_maps, read_target_schema, save_id_mapping, topo_sort_tables,
)
from services.workspace_move.manifest import AUTO_PART, WORKSPACE_PART, sql_part
from services.workspace_move.memory import DURABLE_PART, FIELD_PART
from services.workspace_move.preview import extract_reconnect_and_unresolved
from services.workspace_move.reader import (
    MAX_REF_PART_BYTES, MAX_REF_ROWS, MEGABYTE, ValidatedArchive, iter_jsonl_rows, open_zip,
    read_json_entry, validate_archive,
)
from services.workspace_move.refs import REFS_PREFIX
from services.workspace_move.rules import ALWAYS_ON, AUTO, CATEGORIES, DELIVERABLES, KNOWLEDGE, MEMORY
from services.workspace_move.table_map import TABLE_RULES
from services.workspace_prompts.gate import ungated

logger = logging.getLogger(__name__)

CategoryCallback = Callable[[str, Dict[str, Any]], None]


@dataclass
class ImportOutcome:
    """Complete result of importing a ``.automatos-workspace`` archive."""

    source: Dict[str, Any]
    categories: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    files: Dict[str, int] = field(default_factory=lambda: {"documents": 0, "deliverables": 0, "skipped": 0})
    memory: Dict[str, Any] = field(default_factory=dict)
    reindex: Dict[str, Any] = field(default_factory=lambda: {"total": 0, "completed": 0, "failed": 0, "status": "done"})
    unresolved: List[Dict[str, Any]] = field(default_factory=list)
    dropped_references: List[Dict[str, Any]] = field(default_factory=list)
    reconnect: Dict[str, List[str]] = field(default_factory=lambda: {"apps": [], "channels": []})

    @property
    def all_succeeded(self) -> bool:
        return all(item.get("status") != "failed" for item in self.categories.values())

    def to_summary(self) -> Dict[str, Any]:
        return {
            "source": dict(self.source),
            "categories": {k: dict(v) for k, v in self.categories.items()},
            "files": dict(self.files),
            "memory": dict(self.memory),
            "reindex": dict(self.reindex),
            "unresolved": list(self.unresolved),
            "dropped_references": list(self.dropped_references),
            "reconnect": {"apps": list(self.reconnect["apps"]), "channels": list(self.reconnect["channels"])},
        }


def _resolve_import_categories(archive_cats: Tuple[str, ...], requested: Optional[Tuple[str, ...]]) -> Tuple[str, ...]:
    available = set(archive_cats)
    if requested is None:
        chosen = available | set(ALWAYS_ON)
    else:
        unknown = sorted(set(requested) - set(CATEGORIES))
        if unknown:
            raise ValueError(f"unknown categories: {', '.join(unknown)}")
        chosen = (set(requested) | set(ALWAYS_ON)) & (available | set(ALWAYS_ON))
    return tuple(c for c in CATEGORIES if c in chosen)


def _tables_in_category(manifest: Mapping[str, Any], category: str) -> List[str]:
    found: List[str] = []
    for table_name, meta in (manifest.get("tables") or {}).items():
        rule = TABLE_RULES.get(table_name)
        if rule is None or not rule.moved:
            continue
        cat = meta.get("category") if isinstance(meta, Mapping) else rule.category
        if cat == category:
            found.append(table_name)
    return found


@contextmanager
def _category_transaction(db: Session, *, use_savepoints: bool) -> Iterator[None]:
    """Atomic unit per category: SAVEPOINT inside a test transaction, real commit/rollback in prod."""
    if use_savepoints:
        nested = db.begin_nested()
        try:
            yield
            nested.commit()
        except Exception:
            nested.rollback()
            raise
    else:
        try:
            yield
            db.commit()
        except Exception:
            db.rollback()
            raise


def _load_refs(zf: Any, validated: ValidatedArchive) -> Dict[str, List[Dict[str, Any]]]:
    refs: Dict[str, List[Dict[str, Any]]] = {}
    for name in validated.manifest["parts"]:
        if name.startswith(REFS_PREFIX) and name.endswith(".jsonl"):
            tbl = name[len(REFS_PREFIX):-len(".jsonl")]
            refs[tbl] = list(iter_jsonl_rows(
                zf, name, validated.key, max_bytes=MAX_REF_PART_BYTES, max_rows=MAX_REF_ROWS,
            ))
    return refs


def _run_auto_part(db: Session, zf: Any, validated: ValidatedArchive, state: ImportState,
                   part_cap: int) -> Optional[Mapping[str, Any]]:
    parts = validated.manifest["parts"]
    ws_doc = read_json_entry(zf, WORKSPACE_PART, validated.key, max_bytes=part_cap) if WORKSPACE_PART in parts else None
    auto_doc = read_json_entry(zf, AUTO_PART, validated.key, max_bytes=part_cap) if AUTO_PART in parts else None
    applied = apply_workspace_and_auto(db, state.target_workspace_id, ws_doc, auto_doc)
    state.target_auto_agent_id = applied["auto_agent_id"]
    if applied["source_auto_agent_id"] is not None:
        state.source_auto_agent_id = str(applied["source_auto_agent_id"])
        state.record_id("agents", state.source_auto_agent_id, applied["auto_agent_id"])
        save_id_mapping(
            db, state.target_workspace_id, state.source_workspace_id,
            "agents", state.source_auto_agent_id, str(applied["auto_agent_id"]),
        )
    ws_row = db.query(Workspace).filter(Workspace.id == state.target_workspace_id).first()
    return dict(ws_row.settings or {}) if ws_row else None


def _run_one_category(
    db: Session, zf: Any, validated: ValidatedArchive, schema: TargetSchema, state: ImportState,
    category: str, *, part_cap: int, use_savepoints: bool, before_category: Optional[Callable[[str], None]],
) -> Dict[str, Any]:
    snap = state.snapshot()
    parts = validated.manifest["parts"]
    cat_tables = topo_sort_tables(_tables_in_category(validated.manifest, category), schema)
    counts = {"inserted": 0, "updated": 0, "skipped": 0}
    auto_settings: Optional[Mapping[str, Any]] = None
    try:
        # The words a workspace brings are its own: recorded, never held back for a test (PRD-307 §4.3).
        with _category_transaction(db, use_savepoints=use_savepoints), ungated(db):
            if before_category is not None:
                before_category(category)
            if category == AUTO:
                auto_settings = _run_auto_part(db, zf, validated, state, part_cap)
            for tbl in cat_tables:
                entry = sql_part(tbl)
                if entry not in parts:
                    continue
                rows_iter = iter_jsonl_rows(zf, entry, validated.key, max_bytes=part_cap)
                tbl_counts = import_table_rows(db, tbl, rows_iter, schema=schema, state=state)
                for k in counts:
                    counts[k] += tbl_counts[k]
        if category == AUTO and not use_savepoints:
            apply_heartbeat_after_commit(state.target_workspace_id, auto_settings)
        db.expire_all()
        return {"status": "succeeded", **counts}
    except Exception as exc:  # noqa: BLE001 — per-category isolation (§5.4 step 6)
        state.restore(snap)
        logger.exception("[workspace-move] import category %s failed for ws=%s", category, state.target_workspace_id)
        return {
            "status": "failed", "error": f"Category {category} failed and was rolled back.",
            "reason": type(exc).__name__, "inserted": 0, "updated": 0, "skipped": 0,
        }


def _restore_files_and_memories(
    db: Session, zf: Any, validated: ValidatedArchive, state: ImportState, outcome: ImportOutcome,
    chosen: Tuple[str, ...], *, part_cap: int, use_savepoints: bool,
) -> List[RestoredDocument]:
    parts = validated.manifest["parts"]
    restored_docs: List[RestoredDocument] = []
    want_files = (
        (KNOWLEDGE in chosen and outcome.categories.get(KNOWLEDGE, {}).get("status") == "succeeded")
        or (DELIVERABLES in chosen and outcome.categories.get(DELIVERABLES, {}).get("status") == "succeeded")
    )
    if want_files and FILES_INDEX in parts:
        index_iter = iter_jsonl_rows(zf, FILES_INDEX, validated.key, max_bytes=part_cap)
        with _category_transaction(db, use_savepoints=use_savepoints):
            restored_docs, outcome.files = restore_files(
                db, zf, validated.key, index_iter,
                target_workspace_id=state.target_workspace_id, id_maps=state.id_maps,
            )
    if MEMORY in chosen and outcome.categories.get(MEMORY, {}).get("status") == "succeeded":
        durable_iter = iter_jsonl_rows(zf, DURABLE_PART, validated.key, max_bytes=part_cap) if DURABLE_PART in parts else ()
        field_iter = iter_jsonl_rows(zf, FIELD_PART, validated.key, max_bytes=part_cap) if FIELD_PART in parts else ()
        outcome.memory = import_memories(
            durable_iter, field_iter,
            source_workspace_id=state.source_workspace_id,
            target_workspace_id=state.target_workspace_id,
            importer_user_id=state.importer_user_id,
            agent_id_map=state.id_maps.get("agents", {}),
            chat_id_map=state.id_maps.get("chats", {}),
            recipe_id_map=state.id_maps.get("workflow_recipes", {}),
            workflow_id_map=state.id_maps.get("workflows", {}),
        )
    return restored_docs


def _finalize_reindex(
    target_ws: UUID, restored_docs: List[RestoredDocument], *,
    run_reindex: bool, on_reindex_progress: Optional[ProgressCallback],
) -> Dict[str, Any]:
    if not restored_docs:
        return {"total": 0, "completed": 0, "failed": 0, "status": "done"}
    if run_reindex:
        return reindex_documents(target_ws, restored_docs, on_progress=on_reindex_progress)
    return {"total": len(restored_docs), "completed": 0, "failed": 0, "status": "queued"}


def _execute_categories(
    db: Session, zf: Any, validated: ValidatedArchive, schema: TargetSchema, state: ImportState,
    outcome: ImportOutcome, chosen: Tuple[str, ...], *, part_cap: int, use_savepoints: bool,
    on_category: Optional[CategoryCallback], before_category: Optional[Callable[[str], None]],
) -> None:
    for category in chosen:
        outcome.categories[category] = _run_one_category(
            db, zf, validated, schema, state, category,
            part_cap=part_cap, use_savepoints=use_savepoints, before_category=before_category,
        )
        if on_category is not None:
            on_category(category, dict(outcome.categories[category]))
    if state.deferred_cross_refs:
        try:
            with _category_transaction(db, use_savepoints=use_savepoints), ungated(db):
                apply_deferred_cross_refs(db, schema, state)
        except Exception:  # noqa: BLE001 — cross-category patch must never fail already-committed categories
            logger.exception("[workspace-move] deferred cross-category patch failed for ws=%s", state.target_workspace_id)
            for table_name, _pk, col_name, ref_tbl, old_val in state.deferred_cross_refs:
                state.drop_ref(table_name, col_name, ref_tbl, old_val)
            state.deferred_cross_refs.clear()


def import_workspace_file(
    db: Session,
    target_workspace_id: UUID | str,
    source: Any,
    *,
    importer_user_id: Optional[int],
    categories: Optional[Tuple[str, ...]] = None,
    passphrase: Optional[str] = None,
    target_head: Optional[str] = None,
    use_savepoints: bool = False,
    run_reindex: bool = True,
    on_category: Optional[CategoryCallback] = None,
    on_reindex_progress: Optional[ProgressCallback] = None,
    before_category: Optional[Callable[[str], None]] = None,
) -> ImportOutcome:
    """Validate and import a ``.automatos-workspace`` archive into ``target_workspace_id``."""
    target_ws = UUID(str(target_workspace_id))
    part_cap = int(config.WORKSPACE_IMPORT_MAX_PART_MB) * MEGABYTE
    restored_docs: List[RestoredDocument] = []
    try:
        with open_zip(source) as zf:
            validated = validate_archive(
                zf, db, passphrase=passphrase, require_passphrase=True,
                target_head=target_head, max_part_bytes=part_cap,
            )
            source_ws = UUID(str(validated.manifest["source"]["workspace_id"]))
            chosen = _resolve_import_categories(validated.categories, categories)
            unresolved, reconnect = extract_reconnect_and_unresolved(db, zf, validated, max_bytes=part_cap)
            state = ImportState(
                target_workspace_id=target_ws, source_workspace_id=source_ws,
                importer_user_id=importer_user_id,
                id_maps=load_existing_id_maps(db, target_ws, source_ws),
                ref_maps=build_ref_maps(db, _load_refs(zf, validated)),
            )
            outcome = ImportOutcome(source=dict(validated.manifest["source"]), unresolved=unresolved, reconnect=reconnect)
            _execute_categories(
                db, zf, validated, read_target_schema(db), state, outcome, chosen,
                part_cap=part_cap, use_savepoints=use_savepoints,
                on_category=on_category, before_category=before_category,
            )
            restored_docs = _restore_files_and_memories(
                db, zf, validated, state, outcome, chosen, part_cap=part_cap, use_savepoints=use_savepoints,
            )
        outcome.dropped_references = list(state.dropped_references)
        outcome.reindex = _finalize_reindex(
            target_ws, restored_docs, run_reindex=run_reindex, on_reindex_progress=on_reindex_progress,
        )
        return outcome
    finally:
        cleanup_restored_docs(restored_docs)


__all__ = ["ImportOutcome", "import_workspace_file"]
