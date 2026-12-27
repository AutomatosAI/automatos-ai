"""What an import never takes from the file: where a document, Deliverable, post, template or skill is
stored, and, on a row that is already in the workspace, what stays as it is there.

A stored path in the file is another install's (or a forged one), so it is stripped from every row:
only ``import_files.restore_files`` writes one, for a file it has itself put in place. A row that is
already here keeps the path it has, and what goes with it: the file may not carry its bytes (a
template's, a post's and a skill's never are), and without its path the row's file cannot be found.
"""
from __future__ import annotations

import uuid
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Tuple

from sqlalchemy import bindparam, column, select, table as sa_table
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import Session

from core import editions
from services.pdlc.app_yaml import (
    AppYamlError,
    validate_build_command,
    validate_command_string,
    validate_relative_repo_path,
)
from services.workspace_move.import_schema import TableMeta

DOCUMENTS = "documents"
STORAGE_COLUMNS: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    DOCUMENTS: ("file_path",),
    "deliverables": ("file_path",),
    "blog_posts": ("file_path",),
    "document_templates": ("template_file_path",),
    "skills": ("filesystem_path",),
})
# A row already in the workspace keeps these: its number, slug or name there, and the state of its stored
# file (what kind of storage its path is in, whether it is indexed and in how many chunks).
_KEPT_COLUMNS: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    "board_tasks": ("workspace_seq",),
    "blog_posts": ("slug",),
    "document_templates": ("name",),
    "workflow_definitions": ("name",),
    "pdlc_apps": ("repository", "folder"),
    "workflow_recipes": ("template_id",),
    DOCUMENTS: ("status", "chunk_count"),
    "deliverables": ("storage_type",),
})


_PDLC_IMPORT_RESET_NONE = (
    "image_repository",
    "cosign_public_key_pem",
    "trusted_workflow_ref",
    "release_executor_name",
    "release_template_name",
    "release_digest_field",
    "release_resource",
    "release_pass_if",
    "release_window_seconds",
    "alert_test_command",
)


def _sanitize_imported_pdlc_obs_paths(prepared: Dict[str, Any]) -> None:
    for path_col in ("runbook_path", "alert_rules_path"):
        if prepared.get(path_col) is None:
            continue
        try:
            prepared[path_col] = validate_relative_repo_path(
                prepared[path_col], field=path_col, allow_dot=False,
            )
        except AppYamlError:
            prepared[path_col] = None


def _sanitize_imported_pdlc_release_and_obs(meta: TableMeta, prepared: Dict[str, Any]) -> None:
    """Clear Wave 3 admin-only trust/release/exec fields so imports cannot smuggle release trust."""
    for col in _PDLC_IMPORT_RESET_NONE:
        if col in meta.columns:
            prepared[col] = None
    for list_col in ("release_paths", "service_labels"):
        if list_col in meta.columns:
            prepared[list_col] = []
    if "provenance_mode" in meta.columns:
        prepared["provenance_mode"] = "github_attestations"
    if "level" in meta.columns and prepared.get("level") in ("traceable", "releasable"):
        has_check = bool(str(prepared.get("check_command") or "").strip())
        prepared["level"] = "checkable" if has_check else "connected"
    _sanitize_imported_pdlc_obs_paths(prepared)


def _sanitize_imported_pdlc_commands(prepared: Dict[str, Any]) -> None:
    """Validate optional setup/check commands on imported ``pdlc_apps`` rows."""
    for cmd_field in ("setup_command", "check_command"):
        if prepared.get(cmd_field) is not None:
            try:
                prepared[cmd_field] = validate_command_string(prepared[cmd_field], field=cmd_field)
            except AppYamlError:
                prepared[cmd_field] = None


def _sanitize_imported_pdlc_app(meta: TableMeta, prepared: Dict[str, Any]) -> None:
    """Enforce edition merge/registry gates and sanitize container build/release config on imported ``pdlc_apps``."""
    caps = editions.current()
    if "allow_public_registries" in meta.columns and not caps.allows_public_package_registries:
        prepared["allow_public_registries"] = False
    if "merge_enabled" in meta.columns and not caps.core_pr_merge:
        prepared["merge_enabled"] = False
    invalid_build = False
    if prepared.get("dockerfile_path") is not None:
        try:
            prepared["dockerfile_path"] = validate_relative_repo_path(
                prepared["dockerfile_path"], field="dockerfile_path", allow_dot=False,
            )
        except AppYamlError:
            prepared["dockerfile_path"] = None
            invalid_build = True
    if prepared.get("container_build_context") is not None:
        try:
            prepared["container_build_context"] = validate_relative_repo_path(
                prepared["container_build_context"], field="container_build_context", allow_dot=True,
            )
        except AppYamlError:
            prepared["container_build_context"] = None
            invalid_build = True
    if prepared.get("container_build_command") is not None:
        try:
            prepared["container_build_command"] = validate_build_command(
                prepared["container_build_command"], field="container_build_command",
            )
        except AppYamlError:
            prepared["container_build_command"] = None
            invalid_build = True
    if invalid_build and "container_build_enabled" in meta.columns:
        prepared["container_build_enabled"] = False
    _sanitize_imported_pdlc_commands(prepared)
    _sanitize_imported_pdlc_release_and_obs(meta, prepared)


def strip_untrusted_storage(meta: TableMeta, prepared: Dict[str, Any]) -> None:
    """Take every stored path of the file out of ``prepared``; enforce edition rules on imported apps."""
    for col_name in STORAGE_COLUMNS.get(meta.name, ()):
        if col_name in meta.columns:
            prepared[col_name] = None if meta.columns[col_name].nullable else f"import-pending/{uuid.uuid4()}"
    if meta.name == "pdlc_apps":
        _sanitize_imported_pdlc_app(meta, prepared)
        return
    if meta.name != DOCUMENTS:
        return
    if "status" in meta.columns:
        prepared["status"] = "pending"
    if "chunk_count" in meta.columns:
        prepared["chunk_count"] = 0
    doc_meta = prepared.get("doc_metadata")
    if isinstance(doc_meta, dict) and isinstance(doc_meta.get("versions"), list):
        without_paths = [
            {k: v for k, v in entry.items() if k != "file_path"} if isinstance(entry, dict) else entry
            for entry in doc_meta["versions"]
        ]
        prepared["doc_metadata"] = {**doc_meta, "versions": without_paths}


def _versions(doc_metadata: Any) -> List[Dict[str, Any]]:
    """A document's earlier sources, as ``services.document_versions`` records them."""
    found = doc_metadata.get("versions") if isinstance(doc_metadata, dict) else None
    return [entry for entry in found if isinstance(entry, dict)] if isinstance(found, list) else []


def _merged_versions(here: List[Dict[str, Any]], incoming: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The versions the document has here, paths included, and the file's others, oldest first."""
    known = {(entry.get("content_hash"), entry.get("replaced_at")) for entry in here}
    others = [entry for entry in incoming if (entry.get("content_hash"), entry.get("replaced_at")) not in known]
    return sorted([*here, *others], key=lambda entry: str(entry.get("replaced_at") or ""))


def _document_metadata(db: Session, target_pk: Any, workspace_id: uuid.UUID, incoming: Any) -> Any:
    """The file's metadata for a document already here, with the versions it has here."""
    documents = sa_table(DOCUMENTS, column("id"), column("workspace_id"), column("doc_metadata"))
    here = _versions(db.execute(select(documents.c.doc_metadata).where(
        documents.c.id == target_pk,
        documents.c.workspace_id == bindparam("ws", workspace_id, type_=PGUUID(as_uuid=True)))).scalar())
    if not here:
        return incoming
    return {**(incoming if isinstance(incoming, dict) else {}), "versions": _merged_versions(here, _versions(incoming))}


def update_values(db: Session, meta: TableMeta, target_pk: Any, prepared: Mapping[str, Any],
                  workspace_id: uuid.UUID) -> Dict[str, Any]:
    """The values an import writes over the workspace's own row ``target_pk``: ``prepared`` without what the
    row keeps (its public id, its stored path and ``_KEPT_COLUMNS``)."""
    kept = {"public_id", *STORAGE_COLUMNS.get(meta.name, ()), *_KEPT_COLUMNS.get(meta.name, ())}
    values = {name: value for name, value in prepared.items() if name not in kept}
    if meta.name == DOCUMENTS and "doc_metadata" in values:
        values["doc_metadata"] = _document_metadata(db, target_pk, workspace_id, values["doc_metadata"])
    return values


__all__ = ["STORAGE_COLUMNS", "strip_untrusted_storage", "update_values"]
