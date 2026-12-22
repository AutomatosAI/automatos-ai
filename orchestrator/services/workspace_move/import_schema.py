"""PRD-273 US-273-06 — target schema introspection, topological ordering, value coercion,
and install-level reference resolution (split from ``import_rows.py`` by concern).

Partial unique index discipline (BLOCKING-R1):
``_read_pks_and_uniques`` inspects ``pg_get_expr(i.indpred, i.indrelid)`` and ONLY promotes a
unique index into ``TableMeta.unique_sets`` when it is unconditional (``pred IS NULL``) or when
its predicate is purely ``<col> IS NOT NULL`` checks over columns in the index. Value-predicated
partial unique indexes (like ``uq_chats_auto_thread WHERE kind = 'auto'`` or
``uq_chat_members_active_person WHERE left_at IS NULL``) are handled explicitly by
``import_rows._find_existing_by_natural_key`` so ordinary rows are never collapsed.
"""
from __future__ import annotations

import base64
import copy
import re
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from services.marketplace_bundles import resolve as bundle_resolve
from services.workspace_move.table_map import TABLE_RULES

_LOGICAL_DEPS: Mapping[str, Tuple[str, ...]] = {
    "workflow_recipes": ("agents",),
    "routing_rules": ("agents", "workflows"),
    "agent_asks": ("agents", "chats", "messages"),
    "chat_members": ("agents", "chats"),
    "proactive_calibrations": ("chats", "messages"),
    "watches": ("chats",),
}
# Matches PostgreSQL pg_get_expr output for pure NOT NULL predicates:
# e.g. "(slug IS NOT NULL)" or "((workspace_id IS NOT NULL) AND (name IS NOT NULL))".
_NOT_NULL_ATOM = re.compile(r"^\(?([a-zA-Z_][a-zA-Z0-9_]*)\s+IS\s+NOT\s+NULL\)?$", re.IGNORECASE)


@dataclass(frozen=True)
class ColMeta:
    name: str
    data_type: str
    udt_name: str
    nullable: bool
    has_default: bool


@dataclass(frozen=True)
class TableMeta:
    name: str
    columns: Mapping[str, ColMeta]
    pk_cols: Tuple[str, ...]
    fks: Mapping[str, Tuple[str, str]]
    unique_sets: Tuple[Tuple[str, ...], ...]


@dataclass
class TargetSchema:
    tables: Mapping[str, TableMeta]

    def get(self, name: str) -> Optional[TableMeta]:
        return self.tables.get(name)


def _strip_outer_parens(expr: str) -> str:
    s = expr.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        balanced = True
        for i, ch in enumerate(s):
            depth += 1 if ch == "(" else (-1 if ch == ")" else 0)
            if depth == 0 and i < len(s) - 1:
                balanced = False
                break
        if not balanced:
            break
        s = s[1:-1].strip()
    return s


def _is_not_null_only_predicate(pred: Optional[str], col_tuple: Tuple[str, ...]) -> bool:
    """True when ``pred`` is None or consists solely of ``<col> IS NOT NULL`` for cols in ``col_tuple``."""
    if pred is None:
        return True
    cleaned = _strip_outer_parens(pred)
    allowed = set(col_tuple)
    for part in re.split(r"\s+AND\s+", cleaned, flags=re.IGNORECASE):
        m = _NOT_NULL_ATOM.match(_strip_outer_parens(part))
        if m is None or m.group(1) not in allowed:
            return False
    return True


def _read_columns(db: Session) -> Dict[str, Dict[str, ColMeta]]:
    cols_by_tbl: Dict[str, Dict[str, ColMeta]] = {}
    rows = db.execute(text(
        """
        SELECT c.table_name, c.column_name, c.data_type, c.udt_name,
               c.is_nullable = 'YES', c.column_default IS NOT NULL, c.is_identity = 'YES'
          FROM information_schema.columns c
          JOIN information_schema.tables t
            ON t.table_name = c.table_name AND t.table_schema = c.table_schema
         WHERE c.table_schema = 'public' AND t.table_type = 'BASE TABLE'
         ORDER BY c.table_name, c.ordinal_position
        """
    ))
    for tbl, col, dt, udt, nullable, default, is_id in rows:
        cols_by_tbl.setdefault(tbl, {})[col] = ColMeta(
            name=col, data_type=dt or "", udt_name=udt or "",
            nullable=bool(nullable), has_default=bool(default or is_id),
        )
    return cols_by_tbl


def _read_pks_and_uniques(db: Session) -> Tuple[Dict[str, List[str]], Dict[str, List[Tuple[str, ...]]]]:
    pks: Dict[str, List[str]] = {}
    uniques_by_tbl: Dict[str, List[Tuple[str, ...]]] = {}
    rows = db.execute(text(
        """
        SELECT c.relname AS table_name, i.indisprimary, ic.relname AS index_name,
               pg_get_expr(i.indpred, i.indrelid) AS pred,
               ARRAY_AGG(a.attname ORDER BY ord.n) AS cols
          FROM pg_index i
          JOIN pg_class c ON c.oid = i.indrelid
          JOIN pg_namespace n ON n.oid = c.relnamespace
          JOIN pg_class ic ON ic.oid = i.indexrelid
          JOIN LATERAL unnest(i.indkey) WITH ORDINALITY AS ord(attnum, n) ON ord.attnum > 0
          JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum = ord.attnum
         WHERE n.nspname = 'public' AND c.relkind = 'r' AND i.indisunique
           AND i.indexprs IS NULL
         GROUP BY c.relname, i.indisprimary, ic.relname, i.indpred, i.indrelid
         ORDER BY c.relname, i.indisprimary DESC, ic.relname
        """
    ))
    for tbl, is_pk, _idx_name, pred, cols in rows:
        col_tuple = tuple(cols)
        if is_pk:
            pks[tbl] = list(col_tuple)
        elif _is_not_null_only_predicate(pred, col_tuple):
            existing = uniques_by_tbl.setdefault(tbl, [])
            if col_tuple not in existing:
                existing.append(col_tuple)
    return pks, uniques_by_tbl


def _read_fks(db: Session) -> Dict[str, Dict[str, Tuple[str, str]]]:
    fks: Dict[str, Dict[str, Tuple[str, str]]] = {}
    rows = db.execute(text(
        """
        SELECT tc.table_name, kcu.column_name, ccu.table_name, ccu.column_name
          FROM information_schema.table_constraints tc
          JOIN information_schema.key_column_usage kcu
            ON tc.constraint_name = kcu.constraint_name
           AND tc.table_schema = kcu.table_schema
           AND tc.table_name = kcu.table_name
          JOIN information_schema.constraint_column_usage ccu
            ON tc.constraint_name = ccu.constraint_name
           AND tc.table_schema = ccu.table_schema
         WHERE tc.table_schema = 'public' AND tc.constraint_type = 'FOREIGN KEY'
        """
    ))
    for tbl, col, ref_tbl, ref_col in rows:
        fks.setdefault(tbl, {})[col] = (ref_tbl, ref_col)
    return fks


def read_target_schema(db: Session) -> TargetSchema:
    """Introspect public base tables, PKs, FKs, and unconditional/NOT-NULL unique indexes."""
    cols_by_tbl = _read_columns(db)
    pks, uniques = _read_pks_and_uniques(db)
    fks = _read_fks(db)
    tables = {
        tbl: TableMeta(
            name=tbl, columns=cols, pk_cols=tuple(pks.get(tbl, ())),
            fks=fks.get(tbl, {}), unique_sets=tuple(uniques.get(tbl, ())),
        )
        for tbl, cols in cols_by_tbl.items()
    }
    return TargetSchema(tables=tables)


def _table_deps(tables: Sequence[str], schema: TargetSchema) -> Dict[str, Set[str]]:
    pool = set(tables)
    deps: Dict[str, Set[str]] = {t: set() for t in tables}
    for t in tables:
        meta = schema.get(t)
        if meta is not None:
            deps[t].update(ref for ref, _c in meta.fks.values() if ref in pool and ref != t)
        rule = TABLE_RULES.get(t)
        if rule and rule.parent and rule.parent[0] in pool and rule.parent[0] != t:
            deps[t].add(rule.parent[0])
        deps[t].update(p for p in _LOGICAL_DEPS.get(t, ()) if p in pool and p != t)
    return deps


def topo_sort_tables(tables: Sequence[str], schema: TargetSchema) -> List[str]:
    """Order ``tables`` so parents precede children based on FKs and JSON references within ``tables``."""
    ordered: List[str] = []
    remaining = _table_deps(tables, schema)
    while remaining:
        ready = sorted(t for t, d in remaining.items() if not d) or [sorted(remaining)[0]]
        for t in ready:
            ordered.append(t)
            del remaining[t]
        for d in remaining.values():
            d.difference_update(ready)
    return ordered


def _resolve_plugin_refs(db: Session, rows: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    slugs = [r["slug"] for r in rows if isinstance(r.get("slug"), str)]
    found = bundle_resolve.plugins_by_slug(db, slugs)
    return {str(r["id"]): str(found[r["slug"]]) for r in rows if r.get("slug") in found and r.get("id") is not None}


def _resolve_skill_refs(db: Session, rows: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    keys = [
        (r["name"], r.get("package_slug") if isinstance(r.get("package_slug"), str) else None)
        for r in rows if isinstance(r.get("name"), str)
    ]
    found = bundle_resolve.global_skills(db, keys)
    out: Dict[str, str] = {}
    for r in rows:
        key = (r.get("name"), r.get("package_slug") if isinstance(r.get("package_slug"), str) else None)
        if key in found and r.get("id") is not None:
            out[str(r["id"])] = str(found[key])
    return out


def _resolve_persona_refs(db: Session, rows: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for r in rows:
        slug = r.get("slug")
        if isinstance(slug, str) and r.get("id") is not None:
            pid = bundle_resolve.shared_persona_by_slug(db, slug)
            if pid is not None:
                out[str(r["id"])] = str(pid)
    return out


def _resolve_kb_type_refs(db: Session, rows: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    names = sorted({r["type_name"] for r in rows if isinstance(r.get("type_name"), str)})
    if not names:
        return {}
    found_rows = db.execute(
        text("SELECT id, type_name FROM kb_types WHERE type_name = ANY(:names)"),
        {"names": names},
    ).fetchall()
    by_name = {str(tn): str(tid) for tid, tn in found_rows}
    return {
        str(r["id"]): by_name[r["type_name"]]
        for r in rows if r.get("type_name") in by_name and r.get("id") is not None
    }


def build_ref_maps(db: Session, ref_rows_by_table: Mapping[str, Iterable[Mapping[str, Any]]]) -> Dict[str, Dict[str, str]]:
    """Resolve install-level ``refs/<table>.jsonl`` IDs to target DB IDs by natural key."""
    resolved: Dict[str, Dict[str, str]] = {}
    resolvers = {
        "marketplace_plugins": _resolve_plugin_refs,
        "skills": _resolve_skill_refs,
        "personas": _resolve_persona_refs,
        "kb_types": _resolve_kb_type_refs,
    }
    for tbl, fn in resolvers.items():
        if tbl in ref_rows_by_table:
            mapped = fn(db, list(ref_rows_by_table[tbl]))
            if mapped:
                resolved[tbl] = mapped
    return resolved


def _coerce_bool(value: Any) -> bool:
    return value if isinstance(value, bool) else str(value).lower() in ("true", "1", "t", "yes")


def _coerce_bytes(value: Any) -> bytes:
    return bytes(value) if isinstance(value, (bytes, bytearray)) else base64.b64decode(str(value))


def _coerce_uuid(value: Any) -> UUID:
    return value if isinstance(value, UUID) else UUID(str(value))


_SCALAR_COERCERS = {
    "uuid": _coerce_uuid,
    "integer": int, "bigint": int, "smallint": int,
    "boolean": _coerce_bool,
    "double precision": float, "real": float,
    "numeric": lambda v: Decimal(str(v)), "decimal": lambda v: Decimal(str(v)),
    "bytea": _coerce_bytes,
}


def _coerce_temporal_or_composite(value: Any, dt: str) -> Any:
    if dt.startswith("timestamp"):
        return value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if dt == "date":
        return value if isinstance(value, date) else date.fromisoformat(str(value))
    if dt.startswith("time"):
        return value if isinstance(value, time) else time.fromisoformat(str(value))
    if dt == "array":
        return list(value) if isinstance(value, (list, tuple)) else [value]
    return value


def coerce_value(value: Any, col: ColMeta) -> Any:
    """Convert a JSON value to the Python type expected by SQLAlchemy/psycopg2 for ``col``."""
    if value is None:
        return None
    dt = col.data_type.lower()
    fn = _SCALAR_COERCERS.get(dt)
    if fn is not None:
        return fn(value)
    return _coerce_temporal_or_composite(value, dt)


def _rewrite_playbook_steps(steps: Any, state: Any) -> Any:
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


def _rewrite_recommended_agents(rec: Any, state: Any) -> Any:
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


def _rewrite_one_mention(entry: Dict[str, Any], state: Any) -> Optional[Dict[str, Any]]:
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


def _rewrite_message_mentions(mentions: Any, state: Any) -> Any:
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


def rewrite_json_refs(table_name: str, row: Dict[str, Any], state: Any) -> None:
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


__all__ = [
    "ColMeta", "TableMeta", "TargetSchema", "build_ref_maps", "coerce_value",
    "read_target_schema", "rewrite_json_refs", "topo_sort_tables",
]
