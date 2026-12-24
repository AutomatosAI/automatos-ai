"""Removing one Document — the Documents page's delete, shared.

F235 removes an earlier filed round of an approved ticket the same way the page
does, so a removed report leaves no file, chunk or vector behind either. The
platform's own delete (``handlers_documents.delete_document``) shares the steps
the ingestion manager does not own: the stored source and the graph's facts.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)

OBJECT_SCHEME = "s3://"


def remove_document(document: Any, workspace_id: str) -> None:
    """Remove ``document``: its chunks, row and vectors through the ingestion manager,
    which owns the §H contract "delete removes the vector" (a bare row delete left the
    vectors in the index, and the document kept surfacing in search); then its stored
    source, and its facts in the Knowledge Graph. The source goes last, so a delete that
    fails leaves the document whole. The caller has checked that the document is in
    ``workspace_id``: the manager deletes by bare id and must never be reachable without
    that check."""
    from api.documents import get_document_manager

    document_id, file_path = document.id, document.file_path
    get_document_manager(str(workspace_id)).delete_document(document_id)
    if _kept_for(file_path, workspace_id):
        remove_source(file_path)
    forget_facts(workspace_id, document_id)


def _kept_for(file_path: Optional[str], workspace_id: str) -> bool:
    """False for an object stored outside the workspace's own prefix, which ingestion never writes."""
    if not file_path or not file_path.startswith(OBJECT_SCHEME):
        return True
    key = file_path[len(OBJECT_SCHEME):].partition("/")[2]
    return key.startswith(f"workspaces/{workspace_id}/")


def remove_source(file_path: Optional[str]) -> Optional[bool]:
    """Delete a document's stored source: its object in storage, or its local file. True when it is
    gone, False when that failed (logged), None when there was nothing to delete."""
    path = file_path or ""
    if not path.startswith(OBJECT_SCHEME) and not os.path.exists(path):
        return None
    try:
        if path.startswith(OBJECT_SCHEME):
            from core.storage import get_s3_client

            bucket, _, key = path[len(OBJECT_SCHEME):].partition("/")
            get_s3_client().delete_object(Bucket=bucket, Key=key)
        else:
            os.remove(path)
        return True
    except Exception:  # noqa: BLE001 -- logged and answered: the document itself is removed all the same
        logger.warning("Could not delete the source of a removed document: %s", path, exc_info=True)
        return False


def forget_facts(workspace_id: Any, document_id: int) -> None:
    """Have the Knowledge Graph drop what it learned from the document, in the background. Logged,
    never raised: the document is gone by now, and a full rebuild drops its facts too."""
    try:
        from modules.knowledge.graph_service import get_graph_service

        get_graph_service().forget_document(str(workspace_id), document_id)
    except Exception:  # noqa: BLE001 -- see above
        logger.exception("The Knowledge Graph still holds what it learned from document %s", document_id)


__all__ = ["forget_facts", "remove_document", "remove_source"]
