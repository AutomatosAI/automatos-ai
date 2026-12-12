"""PRD-273 US-273-05 — validate and preview a ``.automatos-workspace`` file without writing anything.

Returns archive metadata, per-category row/file/memory counts, unresolved target references
(models, plugins, global skills, shared personas), the Reconnect list (Composio app names &
channel names, normalized and deduplicated), and manifest warnings.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

from sqlalchemy.orm import Session

from config import config
from services.marketplace_bundles import resolve as bundle_resolve
from services.workspace_move.bundles import AGENTS_PART
from services.workspace_move.files import FILES_INDEX
from services.workspace_move.manifest import WORKSPACE_PART, sql_part
from services.workspace_move.memory import DURABLE_PART, FIELD_PART
from services.workspace_move.reader import (
    MAX_REF_PART_BYTES, MEGABYTE, ValidatedArchive, iter_jsonl_rows, open_zip, read_json_entry, validate_archive,
)
from services.workspace_move.refs import REFS_PREFIX
from services.workspace_move.rules import CATEGORIES
from services.workspace_move.table_map import TABLE_RULES

_BUILTIN_CHANNELS = frozenset({"", "web", "app", "chat", "none", "default"})


@dataclass(frozen=True)
class PreviewResult:
    """Preview payload returned to the UI and CLI before the owner confirms an import."""

    format: str
    source: Dict[str, Any]
    exported_at: Optional[str]
    exported_by: Optional[str]
    encrypted: bool
    passphrase_required: bool
    categories: Tuple[str, ...]
    counts: Dict[str, Any]
    unresolved: List[Dict[str, Any]]
    reconnect: Dict[str, List[str]]
    warnings: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": self.format,
            "source": dict(self.source),
            "exported_at": self.exported_at,
            "exported_by": self.exported_by,
            "encrypted": self.encrypted,
            "passphrase_required": self.passphrase_required,
            "categories": list(self.categories),
            "counts": dict(self.counts),
            "unresolved": [dict(item) for item in self.unresolved],
            "reconnect": {"apps": list(self.reconnect["apps"]), "channels": list(self.reconnect["channels"])},
            "warnings": dict(self.warnings),
        }


def _category_counts(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    parts = manifest.get("parts") or {}
    tables = manifest.get("tables") or {}
    rows_by_cat: Dict[str, int] = {c: 0 for c in manifest.get("categories") or ()}
    for table, meta in tables.items():
        cat = meta.get("category") if isinstance(meta, Mapping) else None
        if cat is None:
            rule = TABLE_RULES.get(table)
            cat = rule.category if rule else None
        if cat:
            part_rec = parts.get(sql_part(table)) or {}
            rows_by_cat[cat] = rows_by_cat.get(cat, 0) + int(part_rec.get("rows", 0))
    return {
        "rows": rows_by_cat,
        "files": int((parts.get(FILES_INDEX) or {}).get("rows", 0)),
        "durable_memory": int((parts.get(DURABLE_PART) or {}).get("rows", 0)),
        "field_memory": int((parts.get(FIELD_PART) or {}).get("rows", 0)),
    }


def _collect_own_ids(zf: Any, validated: ValidatedArchive, table: str, max_bytes: int) -> Set[str]:
    name = sql_part(table)
    if name not in validated.manifest["parts"]:
        return set()
    return {str(row["id"]) for row in iter_jsonl_rows(zf, name, validated.key, max_bytes=max_bytes) if "id" in row}


def _add_unresolved(items: List[Dict[str, Any]], seen: Set[Tuple[str, str]],
                    kind: str, name: str, detail: str) -> None:
    key = (kind, name)
    if not name or key in seen:
        return
    seen.add(key)
    items.append({"kind": kind, "name": name, "detail": detail})


def _extract_model_id(agent_body: Mapping[str, Any]) -> Optional[str]:
    field = agent_body.get("model")
    if isinstance(field, Mapping):
        val = field.get("modelId")
        return val if isinstance(val, str) and val else None
    return field if isinstance(field, str) and field else None


def _collect_bundle_apps(agent_body: Mapping[str, Any], apps: Set[str]) -> None:
    for app in (agent_body.get("apps") or agent_body.get("composioApps") or ()):
        raw = app.get("app") or app.get("name") if isinstance(app, Mapping) else app
        if isinstance(raw, str) and raw.strip():
            apps.add(raw.strip().lower())


def _inspect_agent_bundles(
    db: Session, zf: Any, validated: ValidatedArchive, max_bytes: int,
    unresolved: List[Dict[str, Any]], seen: Set[Tuple[str, str]], apps: Set[str],
) -> Set[str]:
    plugin_slugs: Set[str] = set()
    if AGENTS_PART not in validated.manifest["parts"]:
        return plugin_slugs
    checked: Dict[str, bool] = {}
    for line in iter_jsonl_rows(zf, AGENTS_PART, validated.key, max_bytes=max_bytes):
        bundle = line.get("bundle")
        body = bundle.get("agent") if isinstance(bundle, Mapping) else None
        if not isinstance(body, Mapping):
            continue
        model_id = _extract_model_id(body)
        if model_id is not None and not checked.setdefault(model_id, bundle_resolve.model_held(db, model_id)):
            _add_unresolved(unresolved, seen, "model", model_id, "Model is not offered on this install.")
        plugin_slugs.update(s for s in (body.get("plugins") or ()) if isinstance(s, str) and s)
        _collect_bundle_apps(body, apps)
    return plugin_slugs


def _inspect_plugin_refs(
    db: Session, zf: Any, validated: ValidatedArchive, bundle_slugs: Set[str],
    unresolved: List[Dict[str, Any]], seen: Set[Tuple[str, str]],
) -> None:
    slugs = set(bundle_slugs)
    part = f"{REFS_PREFIX}marketplace_plugins.jsonl"
    if part in validated.manifest["parts"]:
        for row in iter_jsonl_rows(zf, part, validated.key, max_bytes=MAX_REF_PART_BYTES):
            if isinstance(row.get("slug"), str) and row["slug"]:
                slugs.add(row["slug"])
    if not slugs:
        return
    present = set(bundle_resolve.plugins_by_slug(db, slugs))
    for slug in sorted(slugs - present):
        _add_unresolved(unresolved, seen, "plugin", slug, "Plugin is not installed on this install.")


def _inspect_skill_refs(
    db: Session, zf: Any, validated: ValidatedArchive, max_bytes: int,
    unresolved: List[Dict[str, Any]], seen: Set[Tuple[str, str]],
) -> None:
    part = f"{REFS_PREFIX}skills.jsonl"
    if part not in validated.manifest["parts"]:
        return
    own = _collect_own_ids(zf, validated, "skills", max_bytes)
    wanted: List[Tuple[str, Optional[str]]] = []
    for row in iter_jsonl_rows(zf, part, validated.key, max_bytes=MAX_REF_PART_BYTES):
        if str(row.get("id")) in own or not isinstance(row.get("name"), str) or not row["name"]:
            continue
        pkg = row.get("package_slug") if isinstance(row.get("package_slug"), str) else None
        wanted.append((row["name"], pkg))
    if not wanted:
        return
    present = bundle_resolve.global_skills(db, wanted)
    for name, pkg in sorted(set(wanted)):
        if (name, pkg) not in present:
            label = f"{pkg}/{name}" if pkg else name
            _add_unresolved(unresolved, seen, "skill", label, "Global skill is not installed on this install.")


def _inspect_persona_refs(
    db: Session, zf: Any, validated: ValidatedArchive, max_bytes: int,
    unresolved: List[Dict[str, Any]], seen: Set[Tuple[str, str]],
) -> None:
    part = f"{REFS_PREFIX}personas.jsonl"
    if part not in validated.manifest["parts"]:
        return
    own = _collect_own_ids(zf, validated, "personas", max_bytes)
    for row in iter_jsonl_rows(zf, part, validated.key, max_bytes=MAX_REF_PART_BYTES):
        slug = row.get("slug")
        if str(row.get("id")) in own or not isinstance(slug, str) or not slug:
            continue
        if bundle_resolve.shared_persona_by_slug(db, slug) is None:
            _add_unresolved(unresolved, seen, "persona", slug, "Shared persona is not installed on this install.")


def _collect_reconnect_apps(zf: Any, validated: ValidatedArchive, max_bytes: int, apps: Set[str]) -> None:
    apps_sql = sql_part("agent_app_assignments")
    if apps_sql not in validated.manifest["parts"]:
        return
    for row in iter_jsonl_rows(zf, apps_sql, validated.key, max_bytes=max_bytes):
        if isinstance(row.get("app_name"), str) and row["app_name"].strip():
            apps.add(row["app_name"].strip().lower())


def _collect_reconnect_channels(zf: Any, validated: ValidatedArchive, max_bytes: int) -> List[str]:
    parts = validated.manifest["parts"]
    channels: Set[str] = set()
    if WORKSPACE_PART in parts:
        ws_doc = read_json_entry(zf, WORKSPACE_PART, validated.key, max_bytes=max_bytes)
        orch = (ws_doc.get("settings") or {}).get("orchestrator") or {}
        pref = orch.get("preferred_channel") if isinstance(orch, Mapping) else None
        if isinstance(pref, str) and pref.strip().lower() not in _BUILTIN_CHANNELS:
            channels.add(pref.strip().lower())
    routing_sql = sql_part("routing_rules")
    if routing_sql in parts:
        for row in iter_jsonl_rows(zf, routing_sql, validated.key, max_bytes=max_bytes):
            for field in ("channel_type", "channel", "source_channel"):
                val = row.get(field)
                if isinstance(val, str) and val.strip().lower() not in _BUILTIN_CHANNELS:
                    channels.add(val.strip().lower())
    return sorted(channels)


def extract_reconnect_and_unresolved(
    db: Session, zf: Any, validated: ValidatedArchive, *, max_bytes: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    """Read refs, agent bundles, workspace settings, and routing rules to list unresolved items
    and normalized app/channel names the owner should reconnect on the target install."""
    unresolved: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str]] = set()
    apps: Set[str] = set()
    bundle_slugs = _inspect_agent_bundles(db, zf, validated, max_bytes, unresolved, seen, apps)
    _inspect_plugin_refs(db, zf, validated, bundle_slugs, unresolved, seen)
    _inspect_skill_refs(db, zf, validated, max_bytes, unresolved, seen)
    _inspect_persona_refs(db, zf, validated, max_bytes, unresolved, seen)
    _collect_reconnect_apps(zf, validated, max_bytes, apps)
    channels = _collect_reconnect_channels(zf, validated, max_bytes)
    return unresolved, {"apps": sorted(apps), "channels": channels}


def preview_workspace_file(
    db: Session,
    source: Any,
    *,
    passphrase: Optional[str] = None,
    target_head: Optional[str] = None,
    max_part_bytes: Optional[int] = None,
    max_total_bytes: Optional[int] = None,
    max_rows: Optional[int] = None,
) -> PreviewResult:
    """Validate and preview a ``.automatos-workspace`` archive without modifying the database."""
    part_cap = max_part_bytes if max_part_bytes is not None else int(config.WORKSPACE_IMPORT_MAX_PART_MB) * MEGABYTE
    with open_zip(source) as zf:
        validated = validate_archive(
            zf, db, passphrase=passphrase, require_passphrase=False, target_head=target_head,
            max_part_bytes=part_cap, max_total_bytes=max_total_bytes, max_rows=max_rows,
        )
        manifest = validated.manifest
        counts = _category_counts(manifest)
        if validated.parts_verified:
            unresolved, reconnect = extract_reconnect_and_unresolved(db, zf, validated, max_bytes=part_cap)
        else:
            unresolved, reconnect = [], {"apps": [], "channels": []}

    ordered_cats = tuple(c for c in CATEGORIES if c in set(validated.categories))
    warnings = {
        "skipped_tables": list(manifest.get("skipped_tables") or []),
        "skipped_files": list(manifest.get("skipped_files") or []),
        "unbundled": list(manifest.get("unbundled") or []),
    }
    return PreviewResult(
        format=str(manifest["format"]),
        source=dict(manifest["source"]),
        exported_at=manifest.get("exported_at"),
        exported_by=manifest.get("exported_by"),
        encrypted=validated.encrypted,
        passphrase_required=validated.encrypted and not validated.parts_verified,
        categories=ordered_cats,
        counts=counts,
        unresolved=unresolved,
        reconnect=reconnect,
        warnings=warnings,
    )


__all__ = ["PreviewResult", "extract_reconnect_and_unresolved", "preview_workspace_file"]
