"""``platform_generate_document`` (PRD-299 wave 4): make a document from a template and file it as a Deliverable.

The call is read as the ``generate_document`` agent tool reads its arguments (``generate_document_tool.document_request``:
``data`` written out as JSON is parsed, a social format needs its template, a document with no template needs
content), then made and registered by the one function ``POST /api/documents/generate`` and the agent tool call
(``modules.documents.generate_registered.generate_and_register``). The Deliverable is recorded as the route records
it (``source_type`` ``document``), with the calling agent where the turn has one (server-minted, never from the
call). No person's ``{{user.*}}`` values are filled: the call has no signed-in user, so they are the workspace
owner's, as the agent tool's are (F344).

What a server key sends, reads and makes is ``document_generate_key_view``'s.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional
from uuid import UUID

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

NOT_MADE = "The document was not made because of a problem on our side (it has been logged). Try again."
MAKER_NOT_RECORDED = ("The document was made and filed as a Deliverable, but the key could not be recorded as its "
                      "maker (it has been logged). Do not make it again.")


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _made_by(params: Dict[str, Any]) -> Any:
    """The Deliverable's attribution: the route's, with the calling agent when the turn has one."""
    from core.security.surface import server_key_turn
    from modules.documents.generate_registered import MadeBy

    agent_id = None if server_key_turn() else params.get("_agent_id")
    named = agent_id if isinstance(agent_id, int) and not isinstance(agent_id, bool) else None
    return MadeBy(agent_id=named, agent_name=params.get("_agent_name") if named else None)


def _answer(made: Any) -> Dict[str, Any]:
    """The route's answer (``GenerateDocumentResponse``'s fields), with its links."""
    from core.security.surface import server_key_turn
    from modules.documents.generation_service import deliverables_app_url

    result = made.result
    links = {} if server_key_turn() else {
        "download_url": result.download_url, "app_url": deliverables_app_url(),
        "share_url": made.service.share_link(result)}
    return {"success": True, "status": "success", "deliverable_id": made.deliverable_id, "filename": result.filename,
            "format": result.format, "size_kb": result.size // 1024, "template_id": result.template_id,
            "template_name": result.template_name, **links}


def _worded_failures() -> tuple:
    """The failures whose message the platform words itself, safe to pass on to any caller."""
    from core.media_render_quota import RenderQuotaExceeded
    from modules.documents.models import UnresolvedDeliverableError
    from modules.documents.template_formats import UnsupportedTemplateFormat
    from modules.documents.template_lookup import TemplateNotFound
    from modules.tools.execution.generate_document_tool import DocumentArgsRefused

    return (DocumentArgsRefused, UnresolvedDeliverableError, TemplateNotFound, UnsupportedTemplateFormat,
            RenderQuotaExceeded)


def _maker_note(db: Session, workspace_id: UUID, deliverable_id: Optional[str]) -> Optional[str]:
    """Record the key as the filed Deliverable's maker; None when that is done (or not a key's turn), else the
    sentence saying the file was made but its maker was not recorded. The file is filed either way, so a failure
    here is never read as nothing made: the session is rolled back and the failure logged."""
    from modules.tools.discovery.document_generate_key_view import recorded_as_the_keys

    try:
        recorded_as_the_keys(db, workspace_id, deliverable_id)
    except Exception:  # noqa: BLE001 — logged; the answer says the file was made and its maker not recorded
        logger.exception("[generate] Deliverable %s was filed but its maker could not be recorded", deliverable_id)
        db.rollback()
        return MAKER_NOT_RECORDED
    return None


async def _made(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    from modules.documents.generate_registered import generate_and_register
    from modules.tools.execution.generate_document_tool import document_request

    request = document_request(params)
    made = await generate_and_register(
        db, workspace_id, title=request.title, format=request.fmt, data=request.data,
        template_name=request.template_name, template_id=request.template_id, tags=request.tags,
        made_by=_made_by(params))
    note = _maker_note(db, workspace_id, made.deliverable_id)
    answer = _answer(made)
    return {**answer, "note": note} if note else answer


async def generate_document(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Make the document the call asks for and file it as a Deliverable, or say in plain words why not."""
    from modules.tools.discovery.document_generate_key_view import call_refusal, failure_as_told, on_a_keys_turn
    from modules.tools.execution.generate_document_tool import AUTHORED_FAILURES

    refused: Optional[str] = call_refusal(db, workspace_id, params or {}) if on_a_keys_turn() else None
    if refused:
        return _failed(refused)
    try:
        return await _made(db, workspace_id, params or {})
    except _worded_failures() as worded:
        logger.warning("[generate] the document was not made: %s", worded)
        return _failed(failure_as_told(str(worded), worded=True))
    except Exception as failure:  # noqa: BLE001 — logged; the caller is told in plain words
        logger.exception("[generate] the document could not be made")
        said = str(failure) if isinstance(failure, AUTHORED_FAILURES) else NOT_MADE
        return _failed(failure_as_told(said, worded=False))


__all__ = ["MAKER_NOT_RECORDED", "NOT_MADE", "generate_document"]
