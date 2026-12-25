"""What waits for the Knowledge Graph's next update, sorted by what the update does with it.

``GraphifyService.schedule_incremental_update`` collects small dicts, each with a ``type``. An update reads the
documents and reports among them, and drops what the graph learned from the deleted documents among them. Anything
else holds nothing the model reads and falls through: the agent roster is mapped by a full build only.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# PRD-164 S3 (Q58): the agent-output types. mission_synthesis / generated_document name the document the flywheel
# already ingested (extracted via the document path, no second LLM pass); a report carries its text for the
# agent-attributed report extractor.
_AGENT_OUTPUT_DOC_TYPES = ("mission_synthesis", "generated_document")
_AGENT_OUTPUT_TEXT_TYPES = ("report",)

DELETED_DOCUMENT = "deleted_document"


def _document_to_read(source: Dict[str, Any]) -> Any:
    """The id of the document ``source`` names: its own, or the one an agent's output was ingested as. None if it names none."""
    if source.get("type") == "document":
        return source.get("id") or None
    if source.get("type") in _AGENT_OUTPUT_DOC_TYPES:
        return source.get("document_id") or source.get("id") or None
    return None


def _report_to_read(source: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A report as :func:`graph_extraction.extract_from_report` takes it. None for anything else, and with no text."""
    if source.get("type") not in _AGENT_OUTPUT_TEXT_TYPES:
        return None
    text = (source.get("text") or "").strip()
    if not text:
        logger.debug("partition_pending_sources: %s pending without text, skipping", source.get("type"))
        return None
    return {
        "type": "report",
        "id": source.get("id"),
        "path": source.get("path") or f"report_{source.get('id')}",
        "text": text,
        "agent_name": source.get("agent_name") or "unknown",
    }


def partition_pending_sources(pending: List[Dict[str, Any]]) -> Tuple[Set[Any], List[Dict[str, Any]]]:
    """Split the pending sources to read into (changed_doc_ids, text_sources)."""
    sources = pending or []
    changed_doc_ids = {doc_id for doc_id in map(_document_to_read, sources) if doc_id}
    return changed_doc_ids, [report for report in map(_report_to_read, sources) if report]


def deleted_document_ids(pending: List[Dict[str, Any]]) -> Set[Any]:
    """The ids of the deleted documents among the pending sources."""
    return {source["id"] for source in pending or [] if source.get("type") == DELETED_DOCUMENT}


__all__ = ["DELETED_DOCUMENT", "deleted_document_ids", "partition_pending_sources"]
