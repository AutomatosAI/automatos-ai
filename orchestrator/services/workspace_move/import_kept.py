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


def strip_untrusted_storage(meta: TableMeta, prepared: Dict[str, Any]) -> None:
    """Take every stored path of the file out of ``prepared``; enforce edition rules on imported apps."""
    for col_name in STORAGE_COLUMNS.get(meta.name, ()):
        if col_name in meta.columns:
            prepared[col_name] = None if meta.columns[col_name].nullable else f"import-pending/{uuid.uuid4()}"
    if meta.name == "pdlc_apps" and "allow_public_registries" in meta.columns:
        if not editions.current().allows_public_package_registries:
            prepared["allow_public_registries"] = False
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
