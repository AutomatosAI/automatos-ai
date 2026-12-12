"""PRD-273 US-273-06 (§5.4 steps 3–6) — idempotent SQL row import with ID re-issuing,
foreign-key and JSON-reference rewriting, person remapping, and slug collision merge.

Security invariants:
* Untrusted storage-path columns (``documents.file_path``, ``deliverables.file_path``,
  ``blog_posts.file_path``, ``skills.filesystem_path``) are unconditionally stripped on row import
  so only ``restore_files`` can write target-workspace-owned paths.
* Install-level ``ref_maps`` lookup is allowed ONLY for the explicit ``(table, column)`` pairs
  declared in ``services.workspace_move.refs.REFERENCES``.
* ``_exec_update`` and ``_pk_exists_in_db`` always filter by ``workspace_id = target_ws`` on
  workspace-scoped tables, and never target the workspace's Auto agent row.
"""
from __future__ import annotations

import copy
import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy import String, bindparam, column, select, table as sa_table, text
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID, insert as pg_insert
from sqlalchemy.orm import Session

from core.models.workspace_move import WorkspaceImportSource
from services.workspace_move.import_schema import (
    ColMeta, TableMeta, TargetSchema, build_ref_maps, coerce_value, read_target_schema, topo_sort_tables,
)
from services.workspace_move.refs import REFERENCES
from services.workspace_move.rules import TableRule, looks_secret, scrubbed
from services.workspace_move.table_map import TABLE_RULES

logger = logging.getLogger(__name__)

PERSON_COLUMNS = frozenset({
    "user_id", "owner_id", "created_by", "created_by_user_id", "updated_by",
    "assigned_by", "added_by", "added_by_user_id", "reviewed_by_user_id",
    "approved_by", "uploaded_by", "author_id", "requester_id", "original_creator_id",
})
_STRIPPED_STORAGE_COLUMNS: Mapping[str, frozenset[str]] = {
    "documents": frozenset({"file_path"}),
    "deliverables": frozenset({"file_path"}),
    "blog_posts": frozenset({"file_path"}),
    "skills": frozenset({"filesystem_path"}),
}
_REF_ALLOWED_COLUMNS: frozenset[Tuple[str, str]] = frozenset((r.source, r.column) for r in REFERENCES)
_LOGICAL_FKS: Mapping[str, Mapping[str, str]] = {
    "routing_rules": {"target_agent_id": "agents", "target_workflow_id": "workflows"},
    "proactive_calibrations": {"chat_id": "chats", "message_id": "messages"},
    "watches": {"origin_chat_id": "chats"},
}
_INT_TYPES = frozenset({"integer", "bigint", "smallint"})


@dataclass(frozen=True)
class StateSnapshot:
    id_maps: Dict[str, Dict[str, str]]
    source_auto_agent_id: Optional[str]
    target_auto_agent_id: Optional[int]
    dropped_len: int


@dataclass
class ImportState:
    """In-memory view of old→new ID maps, install-level refs, and dropped references."""

    target_workspace_id: UUID
    source_workspace_id: UUID
    importer_user_id: Optional[int]
    id_maps: Dict[str, Dict[str, str]] = field(default_factory=dict)
    ref_maps: Dict[str, Dict[str, str]] = field(default_factory=dict)
    dropped_references: List[Dict[str, Any]] = field(default_factory=list)
    source_auto_agent_id: Optional[str] = None
    target_auto_agent_id: Optional[int] = None

    def snapshot(self) -> StateSnapshot:
        return StateSnapshot(
            id_maps={tbl: dict(m) for tbl, m in self.id_maps.items()},
            source_auto_agent_id=self.source_auto_agent_id,
            target_auto_agent_id=self.target_auto_agent_id,
            dropped_len=len(self.dropped_references),
        )

    def restore(self, snap: StateSnapshot) -> None:
        self.id_maps = {tbl: dict(m) for tbl, m in snap.id_maps.items()}
        self.source_auto_agent_id = snap.source_auto_agent_id
        self.target_auto_agent_id = snap.target_auto_agent_id
        del self.dropped_references[snap.dropped_len:]

    def lookup(self, table: str, old_id: Any, *, allow_ref: bool = False) -> Optional[str]:
        if old_id is None:
            return None
        key = str(old_id)
        mapped = self.id_maps.get(table, {}).get(key)
        if mapped is not None:
            return mapped
        return self.ref_maps.get(table, {}).get(key) if allow_ref else None

    def record_id(self, table: str, old_id: Any, new_id: Any) -> None:
        self.id_maps.setdefault(table, {})[str(old_id)] = str(new_id)

    def drop_ref(self, table: str, column_name: str, target_table: str, old_value: Any) -> None:
        if len(self.dropped_references) < 200:
            self.dropped_references.append({
                "table": table, "column": column_name,
                "target": target_table, "source_id": str(old_value),
            })


def load_existing_id_maps(db: Session, target_ws: UUID, source_ws: UUID) -> Dict[str, Dict[str, str]]:
    """Load previously imported ``(table, source_row_id) -> target_row_id`` mappings."""
    rows = (
        db.query(
            WorkspaceImportSource.table_name,
            WorkspaceImportSource.source_row_id,
            WorkspaceImportSource.target_row_id,
        )
        .filter(
            WorkspaceImportSource.workspace_id == target_ws,
            WorkspaceImportSource.source_workspace_id == source_ws,
        )
        .all()
    )
    out: Dict[str, Dict[str, str]] = {}
    for tbl, src, tgt in rows:
        out.setdefault(tbl, {})[src] = tgt
    return out


def save_id_mapping(
    db: Session, target_ws: UUID, source_ws: UUID, table_name: str, source_row_id: str, target_row_id: str,
) -> None:
    """Upsert one row into ``workspace_import_sources`` inside the current category transaction."""
    stmt = pg_insert(WorkspaceImportSource.__table__).values(
        workspace_id=target_ws, source_workspace_id=source_ws,
        table_name=table_name, source_row_id=str(source_row_id), target_row_id=str(target_row_id),
    ).on_conflict_do_update(
        index_elements=["workspace_id", "source_workspace_id", "table_name", "source_row_id"],
        set_={"target_row_id": str(target_row_id)},
    )
    db.execute(stmt)


def _rewrite_person_value(col: ColMeta, importer_user_id: Optional[int]) -> Any:
    if col.data_type.lower() in _INT_TYPES:
        return importer_user_id
    if importer_user_id is not None:
        return f"user:{importer_user_id}"
    return "import" if not col.nullable else None


def _rewrite_playbook_steps(steps: Any, state: ImportState) -> Any:
    if not isinstance(steps, list):
        return steps
    out = []
    for step in steps:
        if not isinstance(step, Mapping):
            out.append(step)
            continue
        s = copy.deepcopy(dict(step))
        if s.get("agent_id") is not None:
            mapped = state.lookup("agents", s["agent_id"])
            if mapped is not None:
                s["agent_id"] = int(mapped) if mapped.isdigit() else mapped
            else:
                state.drop_ref("workflow_recipes", "steps.agent_id", "agents", s["agent_id"])
                s["agent_id"] = None
        out.append(s)
    return out


def _rewrite_recommended_agents(rec: Any, state: ImportState) -> Any:
    if not isinstance(rec, list):
        return rec
    out = []
    for item in rec:
        if isinstance(item, int) or (isinstance(item, str) and item.isdigit()):
            mapped = state.lookup("agents", item)
            if mapped is not None:
                out.append(int(mapped) if mapped.isdigit() else mapped)
        else:
            out.append(item)
    return out


def _rewrite_one_mention(entry: Dict[str, Any], state: ImportState) -> Optional[Dict[str, Any]]:
    if entry.get("type") == "agent" and entry.get("id") is not None:
        mapped = state.lookup("agents", entry["id"])
        if mapped is None or not mapped.isdigit():
            return None
        entry["id"] = int(mapped)
        return entry
    if entry.get("type") == "user" and entry.get("id") is not None:
        if state.importer_user_id is None:
            return None
        entry["id"] = state.importer_user_id
        return entry
    if entry.get("agent_id") is not None:
        mapped = state.lookup("agents", entry["agent_id"])
        entry["agent_id"] = int(mapped) if mapped and mapped.isdigit() else None
    if entry.get("user_id") is not None and state.importer_user_id is not None:
        entry["user_id"] = state.importer_user_id
    return entry


def _rewrite_message_mentions(mentions: Any, state: ImportState) -> Any:
    if not isinstance(mentions, list):
        return mentions
    out = []
    for item in mentions:
        if not isinstance(item, Mapping):
            out.append(item)
            continue
        rewritten = _rewrite_one_mention(copy.deepcopy(dict(item)), state)
        if rewritten is not None:
            out.append(rewritten)
    return out


def _rewrite_json_refs(table_name: str, row: Dict[str, Any], state: ImportState) -> None:
    """Rewrite embedded agent/user IDs inside JSON columns (§5.4 step 4)."""
    if table_name == "workflow_recipes":
        if "steps" in row:
            row["steps"] = _rewrite_playbook_steps(row["steps"], state)
        if "recommended_agents" in row:
            row["recommended_agents"] = _rewrite_recommended_agents(row["recommended_agents"], state)
        if isinstance(row.get("schedule_config"), Mapping):
            row["schedule_config"] = {
                k: v for k, v in row["schedule_config"].items() if k not in ("webhook_id", "webhook_secret")
            }
    elif table_name == "messages" and "mentions" in row:
        row["mentions"] = _rewrite_message_mentions(row["mentions"], state)


def _typed_bind(name: str, value: Any, col: ColMeta) -> Any:
    dt = col.data_type.lower()
    if dt == "uuid":
        return bindparam(name, value=value, type_=PGUUID(as_uuid=True))
    if dt == "jsonb":
        return bindparam(name, value=value, type_=JSONB())
    if dt == "json" and value is not None:
        return bindparam(name, value=json.dumps(value), type_=String())
    return bindparam(name, value=value)


def _find_by_unique_set(db: Session, meta: TableMeta, pk_col: str, cols: Tuple[str, ...],
                        values: Mapping[str, Any], state: ImportState) -> Optional[str]:
    if cols == ("public_id",) or not all(c in values and values[c] is not None for c in cols):
        return None
    tbl = sa_table(meta.name, column(pk_col), *(column(c) for c in cols))
    stmt = select(tbl.c[pk_col])
    for c in cols:
        stmt = stmt.where(tbl.c[c] == _typed_bind(f"u_{c}", values[c], meta.columns[c]))
    if "workspace_id" in meta.columns and "workspace_id" not in cols:
        stmt = stmt.where(column("workspace_id") == _typed_bind("u_ws", state.target_workspace_id, meta.columns["workspace_id"]))
    found = db.execute(stmt.limit(1)).first()
    return str(found[0]) if found is not None else None


def _find_partial_unique_match(db: Session, meta: TableMeta, values: Mapping[str, Any],
                               state: ImportState) -> Optional[str]:
    """Explicitly match value-predicated partial unique indexes without collapsing ordinary rows."""
    if meta.name == "chats" and values.get("kind") == "auto" and state.importer_user_id is not None:
        row = db.execute(
            text("SELECT id FROM chats WHERE workspace_id = :ws AND user_id = :uid AND kind = 'auto' LIMIT 1"),
            {"ws": state.target_workspace_id, "uid": state.importer_user_id},
        ).first()
        return str(row[0]) if row is not None else None
    if meta.name == "chat_members" and values.get("left_at") is None and values.get("chat_id") is not None:
        return _find_active_chat_member(db, values)
    if meta.name == "board_tasks" and values.get("source_type") == "api" and values.get("source_id") is not None:
        row = db.execute(
            text("SELECT id FROM board_tasks WHERE workspace_id = :ws AND source_type = 'api' "
                 "AND source_id = :sid LIMIT 1"),
            {"ws": state.target_workspace_id, "sid": values["source_id"]},
        ).first()
        return str(row[0]) if row is not None else None
    return None


def _find_active_chat_member(db: Session, values: Mapping[str, Any]) -> Optional[str]:
    if values.get("user_id") is not None:
        row = db.execute(
            text("SELECT id FROM chat_members WHERE chat_id = :cid AND user_id = :uid AND left_at IS NULL LIMIT 1"),
            {"cid": values["chat_id"], "uid": values["user_id"]},
        ).first()
        return str(row[0]) if row is not None else None
    if values.get("agent_id") is not None:
        row = db.execute(
            text("SELECT id FROM chat_members WHERE chat_id = :cid AND agent_id = :aid AND left_at IS NULL LIMIT 1"),
            {"cid": values["chat_id"], "aid": values["agent_id"]},
        ).first()
        return str(row[0]) if row is not None else None
    return None


def _find_existing_by_natural_key(
    db: Session, meta: TableMeta, values: Mapping[str, Any], state: ImportState,
) -> Optional[str]:
    """Check if an existing row in the target workspace matches a PK, partial unique, or natural key."""
    if len(meta.pk_cols) != 1:
        return None
    pk_col = meta.pk_cols[0]
    if pk_col == "workspace_id":
        return str(state.target_workspace_id) if _pk_exists_in_db(db, meta, state.target_workspace_id, state) else None
    partial_hit = _find_partial_unique_match(db, meta, values, state)
    if partial_hit is not None:
        return partial_hit
    for cols in meta.unique_sets:
        hit = _find_by_unique_set(db, meta, pk_col, cols, values, state)
        if hit is not None:
            return hit
    return None


def _pk_exists_in_db(db: Session, meta: TableMeta, pk_val: Any, state: ImportState, *, scoped: bool = True) -> bool:
    pk_col = meta.pk_cols[0]
    tbl = sa_table(meta.name, column(pk_col))
    stmt = select(tbl.c[pk_col]).where(tbl.c[pk_col] == _typed_bind("pk_chk", pk_val, meta.columns[pk_col]))
    if scoped and "workspace_id" in meta.columns and pk_col != "workspace_id":
        stmt = stmt.where(column("workspace_id") == _typed_bind("pk_ws", state.target_workspace_id, meta.columns["workspace_id"]))
    return db.execute(stmt.limit(1)).first() is not None


def _disambiguate_global_uniques(db: Session, meta: TableMeta, values: Dict[str, Any], state: ImportState) -> None:
    """Avoid colliding with another workspace's or global row on global-unique columns."""
    suffix = state.target_workspace_id.hex[:8]
    if "public_id" in values and values["public_id"] is not None and "public_id" in meta.columns:
        col = meta.columns["public_id"]
        if col.data_type.lower() == "uuid":
            tbl = sa_table(meta.name, column("public_id"))
            hit = db.execute(
                select(tbl.c["public_id"]).where(tbl.c["public_id"] == _typed_bind("pub_chk", values["public_id"], col)).limit(1)
            ).first()
            if hit is not None:
                values["public_id"] = uuid.uuid4()
    if meta.name == "personas" and values.get("slug"):
        hit = db.execute(text("SELECT workspace_id FROM personas WHERE slug = :s LIMIT 1"), {"s": values["slug"]}).first()
        if hit is not None and str(hit[0]) != str(state.target_workspace_id):
            values["slug"] = f"{values['slug'][:80]}-{suffix}"
    if meta.name == "workflow_recipes" and values.get("template_id"):
        hit = db.execute(text("SELECT workspace_id FROM workflow_recipes WHERE template_id = :t LIMIT 1"), {"t": values["template_id"]}).first()
        if hit is not None and str(hit[0]) != str(state.target_workspace_id):
            values["template_id"] = f"{values['template_id'][:80]}-{suffix}"


def _resolve_fk_value(
    meta: TableMeta, col_name: str, col: ColMeta, raw_val: Any,
    ref_tbl: str, state: ImportState, deferred: Dict[str, Any],
) -> Tuple[bool, Any]:
    if ref_tbl == "workspaces":
        return True, coerce_value(state.target_workspace_id, col)
    if ref_tbl == "users":
        if raw_val is None and col.nullable:
            return True, None
        val = _rewrite_person_value(col, state.importer_user_id)
        return (val is not None or col.nullable), val
    if raw_val is None:
        return True, None
    if ref_tbl == meta.name:
        deferred[col_name] = raw_val
        return True, None
    mapped = state.lookup(ref_tbl, raw_val, allow_ref=(meta.name, col_name) in _REF_ALLOWED_COLUMNS)
    if mapped is None:
        state.drop_ref(meta.name, col_name, ref_tbl, raw_val)
        return (True, None) if col.nullable else (False, None)
    return True, coerce_value(mapped, col)


def _strip_untrusted_storage(meta: TableMeta, prepared: Dict[str, Any]) -> None:
    for col_name in _STRIPPED_STORAGE_COLUMNS.get(meta.name, ()):
        if col_name in meta.columns:
            col = meta.columns[col_name]
            prepared[col_name] = None if col.nullable else ""
    if meta.name == "documents":
        if "status" in meta.columns:
            prepared["status"] = "pending"
        if "chunk_count" in meta.columns:
            prepared["chunk_count"] = 0


def _prepare_column(
    meta: TableMeta, rule: TableRule, col_name: str, raw_val: Any,
    state: ImportState, deferred: Dict[str, Any],
) -> Tuple[bool, bool, Any]:
    if col_name not in meta.columns:
        return False, True, None
    if col_name in rule.secret_columns or col_name in rule.derived_columns or looks_secret(col_name):
        return False, True, None
    col = meta.columns[col_name]
    if col.udt_name in ("vector", "tsvector"):
        return False, True, None
    if col_name == "workspace_id":
        return True, True, coerce_value(state.target_workspace_id, col)
    ref_tbl = meta.fks[col_name][0] if col_name in meta.fks else _LOGICAL_FKS.get(meta.name, {}).get(col_name)
    if ref_tbl is not None:
        ok, val = _resolve_fk_value(meta, col_name, col, raw_val, ref_tbl, state, deferred)
        return True, ok, val
    if col_name in PERSON_COLUMNS:
        if raw_val is None and col.nullable:
            return True, True, None
        return True, True, _rewrite_person_value(col, state.importer_user_id)
    val = scrubbed(raw_val) if isinstance(raw_val, (Mapping, list)) else raw_val
    return True, True, coerce_value(val, col)


def _prepare_row(
    raw_row: Mapping[str, Any], meta: TableMeta, rule: TableRule, state: ImportState,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    prepared: Dict[str, Any] = {}
    deferred: Dict[str, Any] = {}
    for col_name, raw_val in raw_row.items():
        include, keep_row, val = _prepare_column(meta, rule, col_name, raw_val, state, deferred)
        if not keep_row:
            return None, {}
        if include:
            prepared[col_name] = val
    if "workspace_id" in meta.columns and "workspace_id" not in prepared:
        prepared["workspace_id"] = coerce_value(state.target_workspace_id, meta.columns["workspace_id"])
    _strip_untrusted_storage(meta, prepared)
    _rewrite_json_refs(meta.name, prepared, state)
    return prepared, deferred


def _exec_update(db: Session, meta: TableMeta, pk_col: str, pk_val: Any,
                 values: Mapping[str, Any], state: ImportState) -> None:
    update_cols = [c for c in values if c != pk_col]
    if not update_cols:
        return
    tbl = sa_table(meta.name, column(pk_col), *(column(c) for c in update_cols))
    stmt = tbl.update().where(tbl.c[pk_col] == _typed_bind("u_pk", pk_val, meta.columns[pk_col]))
    if "workspace_id" in meta.columns and pk_col != "workspace_id":
        stmt = stmt.where(column("workspace_id") == _typed_bind("u_ws", state.target_workspace_id, meta.columns["workspace_id"]))
    stmt = stmt.values({c: _typed_bind(f"v_{c}", values[c], meta.columns[c]) for c in update_cols})
    db.execute(stmt)


def _exec_insert_returning_pk(db: Session, meta: TableMeta, pk_col: str, values: Mapping[str, Any]) -> Any:
    cols = list(values.keys())
    tbl = sa_table(meta.name, column(pk_col), *(column(c) for c in cols if c != pk_col))
    stmt = tbl.insert().values({c: _typed_bind(f"i_{c}", values[c], meta.columns[c]) for c in cols}).returning(tbl.c[pk_col])
    return db.execute(stmt).scalar_one()


def _exec_join_upsert(db: Session, meta: TableMeta, values: Mapping[str, Any]) -> None:
    """Idempotent upsert for composite-PK or PK-less join tables (e.g. ``agent_skills``)."""
    conflict_cols = meta.pk_cols or (meta.unique_sets[0] if meta.unique_sets else ())
    cols = list(values.keys())
    tbl = sa_table(meta.name, *(column(c) for c in cols))
    stmt = pg_insert(tbl).values({c: _typed_bind(f"j_{c}", values[c], meta.columns[c]) for c in cols})
    if conflict_cols and all(c in values for c in conflict_cols):
        non_key = [c for c in cols if c not in conflict_cols]
        if non_key:
            stmt = stmt.on_conflict_do_update(
                index_elements=list(conflict_cols),
                set_={c: _typed_bind(f"ju_{c}", values[c], meta.columns[c]) for c in non_key},
            )
        else:
            stmt = stmt.on_conflict_do_nothing(index_elements=list(conflict_cols))
    db.execute(stmt)


def _is_auto_agent_row(table_name: str, raw_row: Mapping[str, Any], state: ImportState) -> bool:
    if table_name != "agents":
        return False
    if state.source_auto_agent_id is not None and str(raw_row.get("id")) == str(state.source_auto_agent_id):
        return True
    slug = str(raw_row.get("slug") or "")
    return bool(raw_row.get("is_system_agent")) and slug.startswith("auto-")


def _assign_new_pk(db: Session, meta: TableMeta, pk_col: str, pk_meta: ColMeta,
                   prepared: Dict[str, Any], state: ImportState) -> None:
    if pk_col == "workspace_id":
        prepared[pk_col] = coerce_value(state.target_workspace_id, pk_meta)
        return
    dt = pk_meta.data_type.lower()
    if dt in _INT_TYPES:
        prepared.pop(pk_col, None)
    elif dt == "uuid":
        cand = prepared.get(pk_col)
        if cand is None or _pk_exists_in_db(db, meta, cand, state, scoped=False):
            prepared[pk_col] = uuid.uuid4()
    elif pk_meta.has_default and pk_col in prepared and _pk_exists_in_db(db, meta, prepared[pk_col], state, scoped=False):
        prepared.pop(pk_col, None)


def _record_mapping_and_self_fks(
    db: Session, meta: TableMeta, src_pk_str: Optional[str], target_pk: Any,
    self_fks: Dict[str, Any], state: ImportState, deferred_updates: List[Tuple[Any, Dict[str, Any]]],
) -> None:
    if src_pk_str is not None:
        state.record_id(meta.name, src_pk_str, target_pk)
        save_id_mapping(db, state.target_workspace_id, state.source_workspace_id, meta.name, src_pk_str, str(target_pk))
    if self_fks:
        deferred_updates.append((target_pk, self_fks))


def _find_existing_target_id(
    db: Session, meta: TableMeta, pk_meta: ColMeta, src_pk_str: Optional[str],
    prepared: Mapping[str, Any], state: ImportState,
) -> Optional[str]:
    if src_pk_str is not None:
        mapped = state.id_maps.get(meta.name, {}).get(src_pk_str)
        if mapped is not None and _pk_exists_in_db(db, meta, coerce_value(mapped, pk_meta), state):
            return mapped
    return _find_existing_by_natural_key(db, meta, prepared, state)


def _upsert_single_pk_row(
    db: Session, meta: TableMeta, raw_row: Mapping[str, Any], prepared: Dict[str, Any],
    self_fks: Dict[str, Any], state: ImportState, deferred_updates: List[Tuple[Any, Dict[str, Any]]],
) -> str:
    pk_col = meta.pk_cols[0]
    pk_meta = meta.columns[pk_col]
    src_pk = raw_row.get(pk_col)
    src_pk_str = str(src_pk) if src_pk is not None else None
    existing_id = _find_existing_target_id(db, meta, pk_meta, src_pk_str, prepared, state)

    if existing_id is not None:
        if meta.name == "agents" and state.target_auto_agent_id is not None and str(existing_id) == str(state.target_auto_agent_id):
            return "skipped"
        target_pk = coerce_value(existing_id, pk_meta)
        prepared.pop("public_id", None)
        _disambiguate_global_uniques(db, meta, prepared, state)
        _exec_update(db, meta, pk_col, target_pk, prepared, state)
        _record_mapping_and_self_fks(db, meta, src_pk_str, target_pk, self_fks, state, deferred_updates)
        return "updated"

    _disambiguate_global_uniques(db, meta, prepared, state)
    _assign_new_pk(db, meta, pk_col, pk_meta, prepared, state)
    new_pk = _exec_insert_returning_pk(db, meta, pk_col, prepared)
    _record_mapping_and_self_fks(db, meta, src_pk_str, new_pk, self_fks, state, deferred_updates)
    return "inserted"


def _apply_self_fks(db: Session, meta: TableMeta, deferred_updates: Sequence[Tuple[Any, Dict[str, Any]]],
                    state: ImportState) -> None:
    pk_col = meta.pk_cols[0]
    for target_pk, self_fks in deferred_updates:
        patch: Dict[str, Any] = {}
        for col_name, old_ref in self_fks.items():
            mapped = state.lookup(meta.name, old_ref)
            if mapped is not None:
                patch[col_name] = coerce_value(mapped, meta.columns[col_name])
            else:
                state.drop_ref(meta.name, col_name, meta.name, old_ref)
        if patch:
            _exec_update(db, meta, pk_col, target_pk, patch, state)


def import_table_rows(
    db: Session, table_name: str, rows: Iterable[Mapping[str, Any]], *, schema: TargetSchema, state: ImportState,
) -> Dict[str, int]:
    """Import all rows for one moved table inside the caller's open transaction."""
    meta = schema.get(table_name)
    rule = TABLE_RULES.get(table_name)
    if meta is None or rule is None or not rule.moved:
        return {"inserted": 0, "updated": 0, "skipped": 0}

    counts = {"inserted": 0, "updated": 0, "skipped": 0}
    single_pk = len(meta.pk_cols) == 1
    deferred_updates: List[Tuple[Any, Dict[str, Any]]] = []

    for raw_row in rows:
        if _is_auto_agent_row(table_name, raw_row, state):
            counts["updated"] += 1
            continue
        prepared, self_fks = _prepare_row(raw_row, meta, rule, state)
        if prepared is None:
            counts["skipped"] += 1
            continue
        if not single_pk:
            _exec_join_upsert(db, meta, prepared)
            counts["inserted"] += 1
            continue
        bucket = _upsert_single_pk_row(db, meta, raw_row, prepared, self_fks, state, deferred_updates)
        counts[bucket] += 1

    if single_pk and deferred_updates:
        _apply_self_fks(db, meta, deferred_updates, state)
    return counts


__all__ = [
    "ColMeta", "ImportState", "StateSnapshot", "TableMeta", "TargetSchema", "build_ref_maps",
    "coerce_value", "import_table_rows", "load_existing_id_maps", "read_target_schema",
    "save_id_mapping", "topo_sort_tables",
]
