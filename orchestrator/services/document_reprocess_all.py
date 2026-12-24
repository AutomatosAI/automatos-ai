"""Rebuild many knowledge documents from their stored sources (``POST /api/documents/reprocess-all``, PRD-299 w4).

Moved out of ``api/documents.py`` (``_reprocess_workspace``) so the route and ``platform_reprocess_all_documents``
run one loop. The caller says which documents: the route passes every document of the workspace, the action
those in its caller's reach. Each is rebuilt in turn, on its own row, through ``api.documents._reprocess_from_source``
(the single reprocess's path: the ingestion pipeline run again, which puts the new chunks in the old ones' place and
writes its status and chunk count). Each is first claimed as the single reprocess claims it (``document_key_writes.claimed``): a document
another rebuild or an upload is processing now is skipped, since two rebuilds of one document's chunks at once clear
each other's. A document with no stored source is skipped, its status put back, and counted as failed; one that fails
is marked failed and logged, and the loop goes on. The batch's outcome goes to the log.

``start_reprocessing`` runs the loop in the background on the running event loop, keeping a reference to the task
until it ends, and is what an action calls (the route keeps its own ``BackgroundTasks``).
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, List, Sequence, Set, Tuple
from uuid import UUID

logger = logging.getLogger(__name__)

_RUNNING: Set["asyncio.Task[None]"] = set()
_SOURCES = ("SELECT id, file_path, filename FROM documents WHERE workspace_id = CAST(:ws AS uuid) "
            "AND id = ANY(CAST(:ids AS int[])) ORDER BY id")
_STATUS = "SELECT status FROM documents WHERE workspace_id = CAST(:ws AS uuid) AND id = :id"
_SET_STATUS = "UPDATE documents SET status = :status WHERE workspace_id = CAST(:ws AS uuid) AND id = :id"
FAILED = "failed"


def _sources(workspace_id: str, document_ids: Sequence[int]) -> List[Tuple[int, Any, Any]]:
    """``(id, file_path, filename)`` of each of ``document_ids`` in the workspace, by id, read on a session of the
    app's own engine (``core.database.database.SessionLocal``, built by ``create_app_engine``)."""
    from sqlalchemy import text

    from core.database.database import SessionLocal

    with SessionLocal() as db:
        rows = db.execute(text(_SOURCES), {"ws": str(workspace_id), "ids": [int(ident) for ident in document_ids]})
        return [tuple(row) for row in rows]


def _claim(workspace_id: str, doc_id: int) -> Tuple[bool, Any]:
    """Claim one document for its rebuild (``document_key_writes.claimed``): whether this loop holds it now, and the
    status it had, to put back when there is nothing to rebuild from. One a stopped worker left ``processing`` long
    ago is released first (``document_status.release_stuck_ingest``), as the single reprocess does."""
    from sqlalchemy import text

    from core.database.database import SessionLocal
    from modules.rag.ingestion.document_status import release_stuck_ingest
    from modules.tools.discovery.document_key_writes import PROCESSING, claimed

    row = {"ws": str(workspace_id), "id": int(doc_id)}
    with SessionLocal() as db:
        previous = db.execute(text(_STATUS), row).scalar()
        if previous == PROCESSING:
            release_stuck_ingest(db, workspace_id, int(doc_id))
            previous = db.execute(text(_STATUS), row).scalar()
        return claimed(db, UUID(str(workspace_id)), int(doc_id)), previous


def _set_status(workspace_id: str, doc_id: int, status: Any) -> None:
    """Write one claimed document's status (put back, or failed); a failure is logged and the loop goes on."""
    from sqlalchemy import text

    from core.database.database import SessionLocal

    try:
        with SessionLocal() as db:
            db.execute(text(_SET_STATUS), {"status": status, "ws": str(workspace_id), "id": int(doc_id)})
            db.commit()
    except Exception:  # noqa: BLE001 — logged; the document keeps the status the claim gave it
        logger.exception("Could not set the status of document %s after its rebuild", doc_id)


async def _rebuilt(workspace_id: str, doc_manager: Any, doc_id: int, file_path: Any, filename: Any) -> bool:
    """Whether one document was claimed and rebuilt from its source; a failure is logged, never raised."""
    from api.documents import _reprocess_from_source

    try:
        held, previous = await asyncio.to_thread(_claim, workspace_id, doc_id)
    except Exception:
        logger.exception("Could not claim document %s to reprocess it, skipping", doc_id)
        return False
    if not held:
        logger.warning("Document %s is being processed now, skipping", doc_id)
        return False
    try:
        if await _reprocess_from_source(doc_manager, doc_id, file_path, filename):
            logger.info("Reprocessed document %s: %s", doc_id, filename)
            return True
        logger.warning("Document %s has no source file to reprocess (%s), skipping", doc_id, file_path)
        await asyncio.to_thread(_set_status, workspace_id, doc_id, previous)
    except Exception:
        logger.exception("Failed to reprocess document %s", doc_id)
        await asyncio.to_thread(_set_status, workspace_id, doc_id, FAILED)
    return False


async def reprocess_documents(workspace_id: str, document_ids: Sequence[int]) -> None:
    """Rebuild each of ``document_ids`` of ``workspace_id`` from its stored source, one at a time (see the module)."""
    from api.documents import get_document_manager

    if not document_ids:
        return
    try:
        doc_manager = get_document_manager(str(workspace_id))
        docs = await asyncio.to_thread(_sources, str(workspace_id), document_ids)
        outcomes = [await _rebuilt(str(workspace_id), doc_manager, doc_id, file_path, filename)
                    for doc_id, file_path, filename in docs]
        logger.info("Batch reprocessing complete: %d succeeded, %d failed out of %d total",
                    sum(outcomes), len(outcomes) - sum(outcomes), len(docs))
    except Exception:
        logger.exception("Batch reprocessing error in workspace %s", workspace_id)


def start_reprocessing(workspace_id: str, document_ids: Sequence[int]) -> bool:
    """Start ``reprocess_documents`` in the background on the running event loop; False when no loop runs (the
    caller then says nothing started)."""
    try:
        task = asyncio.get_running_loop().create_task(reprocess_documents(str(workspace_id), list(document_ids)))
    except RuntimeError:
        logger.exception("No running event loop to reprocess documents of workspace %s on", workspace_id)
        return False
    _RUNNING.add(task)
    task.add_done_callback(_RUNNING.discard)
    return True


__all__ = ["reprocess_documents", "start_reprocessing"]
