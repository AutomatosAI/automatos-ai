"""Document handlers for PlatformActionExecutor."""

import asyncio
import logging
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy.orm import Session
from config import config
from core.security.surface import as_the_workspaces_own
from modules.tools.discovery.document_key_writes import (  # PRD-299 Wave 2: a server key's document writes
    PROCESSING,
    REPROCESS_NO_SOURCE,
    REPROCESS_SOURCE_UNREACHABLE,
    UPLOAD_FAILED,
    key_upload_refusal,
    rebuilt_in_place,
    uploader,
)
from modules.tools.discovery.brand_kit_references import STYLE_REFERENCES, style_references
from modules.tools.discovery.document_upload_cleanup import removes_an_unkept_upload
from modules.tools.discovery.read_document_lookup import reads_exactly_the_named_document
from modules.tools.discovery.search_passages_log import passages_logged
from modules.tools.execution.shown_reads import document_link, shows_the_owner
from services.contested_facts import dates_and_ranks
from services.document_removal import OBJECT_SCHEME, forget_facts, remove_source

logger = logging.getLogger(__name__)


# platform_search_documents bounds — a passage is read in a prompt, not a viewer.
SEARCH_DOCUMENTS_DEFAULT_LIMIT = 8
SEARCH_DOCUMENTS_MAX_LIMIT = 25
SEARCH_DOCUMENTS_MAX_PASSAGE_CHARS = 1200


async def list_templates(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """PRD-167 S6 / F346: every document template of the workspace, one line each (social with ``format``)."""
    from modules.tools.discovery.template_tools import list_templates_answer

    return list_templates_answer(db, workspace_id, params)


async def get_template_schema(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """PRD-167 S6 / F346: the data a template (by id or name) needs, its tables' columns and what fills itself."""
    from modules.tools.discovery.template_tools import template_schema_answer

    return template_schema_answer(db, workspace_id, params)


# ---------------------------------------------------------------------------
# PRD-251 US-115: the brand kit. Thin wrappers over modules/documents/brand_kit.py,
# the functions GET and PUT /api/documents/brand-kit call.
# ---------------------------------------------------------------------------


def _workspace(db: Session, workspace_id: UUID):
    from core.models.workspaces import Workspace

    return db.query(Workspace).filter(Workspace.id == workspace_id).first()


async def get_brand_kit_tool(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The kit as GET /api/documents/brand-kit returns it (PRD-255: every effective colour
    role, and whether each is set or derived), with the suggestions the Brand Kit form
    prefills from (an agent is not a user, so none come from one)."""
    from modules.documents import brand_kit
    from modules.documents.brand_system import brand_kit_view

    workspace = _workspace(db, workspace_id)
    if workspace is None:
        return {"success": False, "error": "Workspace not found"}
    from modules.documents.brand_style import style_prompt

    return {
        "success": True,
        "brand_kit": brand_kit_view(brand_kit.get_brand_kit(workspace.settings)),
        "suggestions": brand_kit.brand_kit_suggestions(db, workspace),
        # PRD-251B (US-B303): the style profile read from the kit's references; every image
        # and footage prompt an agent writes follows it. Empty while there is none.
        "style_profile": style_prompt(workspace.settings),
        # PRD-299 W4: the references, the profile read from them and send_liked, as GET .../references answers.
        STYLE_REFERENCES: style_references(workspace.settings),
    }


async def update_brand_kit_tool(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Change some kit fields through the PUT's validation and writer.

    Fails closed: a field the kit's patch does not take (a stored file, a misspelt
    name) is refused rather than dropped, and an invalid value saves nothing.
    """
    from pydantic import ValidationError

    from modules.documents import brand_kit
    from modules.documents.brand_system import brand_kit_view

    fields = {k: v for k, v in params.items() if not k.startswith("_")}  # "_" keys: server-injected
    refused = sorted(set(fields) - set(brand_kit.PATCH_FIELDS))
    if refused:
        return {
            "success": False,
            "error": (
                f"platform_update_brand_kit cannot set {', '.join(refused)}; nothing saved. "
                f"It sets {', '.join(brand_kit.PATCH_FIELDS)}. The logo, its dark-background and "
                "one-colour versions, the logo mark and the font files are uploaded by a person "
                "in the brand kit settings."
            ),
        }
    patch = {k: v for k, v in fields.items() if v is not None}
    if not patch:
        return {"success": False, "error": "Nothing to change: send at least one brand kit field."}
    workspace = _workspace(db, workspace_id)
    if workspace is None:
        return {"success": False, "error": "Workspace not found"}
    try:
        kit = brand_kit.update_brand_kit(db, workspace, patch)
    except ValidationError as exc:
        errors = brand_kit.brand_kit_errors(exc)
        reasons = "; ".join(f"{'.'.join(str(part) for part in e['loc'])}: {e['msg']}" for e in errors)
        return {"success": False, "error": f"Invalid brand kit, nothing saved. {reasons}", "errors": errors}
    return {"success": True, "brand_kit": brand_kit_view(kit), "changed": sorted(patch)}


def _whole_number(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _like_text(text: str) -> str:
    """``text`` as literal characters inside a LIKE pattern: `_` and `%` in a
    filename are not wildcards (roast_log_…, 100%-arabica.md)."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _reachable_documents(db: Session, workspace_id: UUID):
    """The workspace's documents this turn reaches: in a room's turn, and on a server key's, only
    what no team limits and no person keeps (PRD-289 §5.6, PRD-299 §5.4); on a widget turn only its
    key's team's documents and those shared with every team (F155, the PRD-124 rule of
    TEAM_FILTER_CLAUSE)."""
    from sqlalchemy import text

    from core.models import Document
    from core.security.surface import widget_team
    from services.document_key_access import reachable_by

    query = reachable_by(db.query(Document).filter(Document.workspace_id == workspace_id), None)
    lock = widget_team()
    if lock:
        query = query.filter(text("(documents.team_access = '{}' OR :team = ANY(documents.team_access))")
                             .bindparams(team=lock))
    return query


def _reachable_document(db: Session, workspace_id: UUID, document_id: Any) -> Optional[Any]:
    """The document ``document_id`` names among those this turn reaches; None when it names none
    (not an id, not here, or one this turn's ``list_documents`` does not hold)."""
    from core.models import Document

    try:
        ident = int(document_id)
    except (TypeError, ValueError):
        return None
    return _reachable_documents(db, workspace_id).filter(Document.id == ident).first()


def _listed_query(db: Session, workspace_id: UUID, params: Dict[str, Any], one: Optional[int]) -> Any:
    """The documents ``platform_list_documents`` lists: the caller's reach, then ``search``, then ``one``."""
    from sqlalchemy import or_

    from core.models import Document

    query = _reachable_documents(db, workspace_id)
    search = str(params.get("search") or "").strip()
    if search:
        pattern = f"%{_like_text(search)}%"
        query = query.filter(or_(
            Document.filename.ilike(pattern, escape="\\"),
            Document.original_filename.ilike(pattern, escape="\\"),
            Document.description.ilike(pattern, escape="\\"),
        ))
    # PRD-299 W4: one document by id, found only after the caller's reach (another answers as none).
    return query.filter(Document.id == one) if one is not None else query


async def list_documents(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """F138 (night 4): ``search`` was ignored and only the newest page came back,
    so Auto said a document "might have been deleted" after reading the newest
    20 (B6, B71). ``search`` now filters by name or description, ``offset``
    pages, and ``total`` says how many match. PRD-299 W4: ``document_id`` lists that
    one document, with what deleting it would remove (``document_one``)."""
    from core.models import Document
    from modules.tools.discovery.document_one import document_number, with_delete_impact

    one = document_number(params.get("document_id"))
    if one is False:
        return {"success": False, "error": "document_id must be a whole number"}
    limit = min(max(_whole_number(params.get("limit"), 50), 1), 200)
    offset = max(_whole_number(params.get("offset"), 0), 0)
    query = _listed_query(db, workspace_id, params, one)
    total = query.count()
    docs = query.order_by(Document.upload_date.desc(), Document.id.desc()).offset(offset).limit(limit).all()

    listed = {
        "success": True,
        "documents": [
            {
                "id": d.id,
                "filename": d.original_filename or d.filename,
                "file_type": d.file_type,
                "file_size": d.file_size,
                "status": d.status,
                "chunk_count": d.chunk_count or 0,
                "uploaded_at": d.upload_date.isoformat() if d.upload_date else None,
            }
            for d in docs
        ],
        "count": len(docs),
        "total": total,
        "offset": offset,
    }
    return with_delete_impact(db, docs, one, listed)


# What a delete's clean-up notes say; the error of a step that fails is logged.
S3_FILE_DELETED = "S3 file deleted"
S3_CLEANUP_FAILED = "S3 cleanup failed"
FILE_DELETED = "Stored file deleted"
FILE_CLEANUP_FAILED = "Stored file cleanup failed"
VECTOR_CLEANUP_FAILED = "Vector cleanup failed"


def _vectors_note(workspace_id: str, document_id: int) -> str:
    """Delete a document's vectors from its workspace's store, and say how that went."""
    try:
        from modules.search.vector_store.backends.s3_vectors_backend import S3VectorsBackend
        deleted = S3VectorsBackend(workspace_id=workspace_id).delete_documents(str(document_id))
        return f"Vector embeddings deleted ({deleted} removed)"
    except Exception:  # noqa: BLE001 -- logged and answered: the document is removed all the same
        logger.warning("[PlatformExecutor] Vector cleanup failed for doc %d", document_id, exc_info=True)
        return VECTOR_CLEANUP_FAILED


async def delete_document(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Delete a document -- stored file + vector embeddings + DB record + its Knowledge Graph facts.

    Reaches only the documents this turn's ``list_documents`` reaches (on a server key's turn,
    those the key may read); another answers as not found."""
    document_id = params.get("document_id")
    if not document_id:
        return {"success": False, "error": "Missing required parameter: document_id"}

    doc = _reachable_document(db, workspace_id, document_id)
    if not doc:
        return {"success": False, "error": "Document not found"}

    doc_info = {
        "id": doc.id,
        "filename": doc.original_filename or doc.filename,
    }
    file_path = doc.file_path or ""
    cleanup_notes = []

    # Phase 1: DB record (cascades to document_chunks via FK). First, so a delete that fails here
    # leaves the document whole
    db.delete(doc)
    db.flush()

    # Phase 2: the stored source (non-fatal)
    removed = await asyncio.to_thread(remove_source, file_path)
    if removed is not None:
        done, failed = ((S3_FILE_DELETED, S3_CLEANUP_FAILED) if file_path.startswith(OBJECT_SCHEME)
                        else (FILE_DELETED, FILE_CLEANUP_FAILED))
        cleanup_notes.append(done if removed else failed)

    # Phase 3: Vector embedding cleanup (non-fatal); without S3 Vectors they go with the chunks
    if config.S3_VECTORS_ENABLED:
        cleanup_notes.append(await asyncio.to_thread(_vectors_note, str(workspace_id), doc_info["id"]))
    cleanup_notes.append("Database record deleted")
    with as_the_workspaces_own():  # PRD-299: the graph's clean-up is the workspace's own
        forget_facts(workspace_id, doc_info["id"])

    logger.info("[PlatformExecutor] Deleted document %s -- %s", doc_info, ", ".join(cleanup_notes))

    return {
        "success": True,
        "deleted_document": doc_info,
        "cleanup": cleanup_notes,
        "message": f"Document '{doc_info['filename']}' (ID {doc_info['id']}) deleted.",
    }


def _unreadable_source(document_id: int, file_path: Optional[str]) -> Optional[str]:
    """Why the document cannot be rebuilt from its stored source, in one sentence; None when the source
    is there. Checked before the document is claimed, so a refusal changes nothing."""
    if not file_path:
        return "Document has no file_path"
    if file_path.startswith("s3://"):
        try:
            from core.storage import get_s3_client

            parts = file_path.replace("s3://", "").split("/", 1)
            bucket, key = parts[0], parts[1] if len(parts) > 1 else ""
            get_s3_client().head_object(Bucket=bucket, Key=key)
        except Exception:
            logger.warning("[PlatformExecutor] S3 file of doc %d not accessible", document_id, exc_info=True)
            return REPROCESS_SOURCE_UNREACHABLE
        return None
    import os

    if not os.path.exists(file_path):
        logger.warning("[PlatformExecutor] Source of doc %d not found at %s", document_id, file_path)
        return REPROCESS_NO_SOURCE
    return None


async def reprocess_document(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Re-process a document -- regenerate chunks and vector embeddings on the same document
    (``document_key_writes.rebuilt_in_place``: it keeps its id, and one being processed now is not
    started again).

    Reaches only the documents this turn's ``list_documents`` reaches; another answers as
    not found."""
    document_id = params.get("document_id")
    if not document_id:
        return {"success": False, "error": "Missing required parameter: document_id"}
    doc = _reachable_document(db, workspace_id, document_id)
    if not doc:
        return {"success": False, "error": "Document not found"}
    refused = await asyncio.to_thread(_unreadable_source, doc.id, doc.file_path)
    if refused:
        return {"success": False, "error": refused}
    if doc.status == PROCESSING:
        from modules.rag.ingestion.document_status import release_stuck_ingest

        release_stuck_ingest(db, workspace_id, doc.id)
    return await rebuilt_in_place(db, workspace_id, doc)


_TEXT_UPLOAD_EXTENSIONS = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "text",
    ".json": "json",
}


async def upload_document(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Create a knowledge document from text content and process it into RAG (PRD-143 S10).

    Mirrors POST /api/documents/upload for the text formats Auto can supply
    (markdown/text/json): same dedupe-by-hash, same UPLOAD_DIR/MAX_UPLOAD_BYTES,
    same DocumentManager processing. Binary formats stay dashboard-only.
    """
    from pathlib import Path

    filename = (params.get("filename") or "").strip()
    content = params.get("content")
    if not filename:
        return {"success": False, "error": "Missing required parameter: filename"}
    if not content:
        return {"success": False, "error": "Missing required parameter: content"}

    ext = Path(filename).suffix.lower()
    file_type = _TEXT_UPLOAD_EXTENSIONS.get(ext)
    if file_type is None:
        return {
            "success": False,
            "error": (
                f"filename extension must be one of {sorted(_TEXT_UPLOAD_EXTENSIONS)} — "
                "this tool uploads text content; use the dashboard for binary files"
            ),
        }
    refused = key_upload_refusal(db, workspace_id, filename, file_type)  # PRD-299: a key's, as on REST
    if refused:
        return refused

    file_path = None  # set once the text is written; removed again if no row keeps it
    try:
        import hashlib
        import uuid as _uuid

        from api.documents import MAX_UPLOAD_BYTES, UPLOAD_DIR, get_document_manager
        from core.models import Document

        data = content.encode("utf-8")
        if len(data) > MAX_UPLOAD_BYTES:
            return {"success": False, "error": "Content too large (max 50MB)"}

        content_hash = hashlib.sha256(data).hexdigest()
        # Only a copy this turn can list is named; otherwise the upload goes on as a new document.
        existing = _reachable_documents(db, workspace_id).filter(Document.content_hash == content_hash).first()
        if existing:
            return {
                "success": True,
                "status": "duplicate",
                "document_id": existing.id,
                "filename": existing.filename,
                "message": "Document already exists",
            }

        UPLOAD_DIR.mkdir(exist_ok=True)
        file_path = UPLOAD_DIR / f"{_uuid.uuid4().hex}{ext}"
        file_path.write_bytes(data)

        # F087: the same name again replaces that document (same id, new text,
        # the old source kept in its history) — never a second copy beside it.
        from services.document_versions import replace_document, replaceable_document, replaced_message

        # A widget turn replaces only a document of its own team (and, there, none a person keeps).
        replaced = replaceable_document(db, workspace_id, filename, _widget_team_access())
        if replaced is not None:
            replaced_by = uploader()  # named on the caller's own turn, before its mark is lifted below
            with as_the_workspaces_own():  # PRD-299: the ingestion it starts is the workspace's own
                version = await replace_document(
                    db, replaced, workspace_id=workspace_id, file_path=str(file_path), file_size=len(data),
                    content_hash=content_hash, file_type=file_type, replaced_by=replaced_by,
                    description=params.get("description"),
                )
            return {
                "success": replaced.status != "failed",
                "document_id": replaced.id,
                "filename": replaced.filename,
                "status": replaced.status,
                "replaced": True,
                "version": version,
                "message": replaced_message(replaced.filename, version, replaced.status),
            }

        document = Document(
            workspace_id=workspace_id,
            filename=filename,
            original_filename=filename,
            file_type=file_type,
            file_size=len(data),
            file_path=str(file_path),
            content_hash=content_hash,
            status="uploaded",
            description=params.get("description"),
            team_access=_widget_team_access(),
            created_by=uploader(),  # PRD-299: a server key as sdk:<key id>; no user id is set
        )
        db.add(document)
        db.commit()
        db.refresh(document)
        document_id = document.id  # not read again until it is processed: a read would hold a connection

        try:
            from modules.rag import DocumentType

            type_enum = {
                "markdown": DocumentType.MARKDOWN,
                "text": DocumentType.TEXT,
                "json": DocumentType.JSON,
            }[file_type]

            document.status = "processing"
            db.commit()

            doc_manager = get_document_manager(str(workspace_id))
            with as_the_workspaces_own():  # PRD-299: the ingestion it starts is the workspace's own
                await doc_manager._process_document(document_id, str(file_path), type_enum)
            db.refresh(document)
        except Exception as exc:
            logger.error("[PlatformExecutor] upload_document processing failed for doc %s: %s",
                         document_id, exc, exc_info=True)
            document.status = "failed"
            db.commit()

        return {
            "success": document.status != "failed",
            "document_id": document.id,
            "filename": document.filename,
            "status": document.status,
            "chunk_count": document.chunk_count or 0,
        }
    except Exception as exc:
        db.rollback()
        logger.error("[PlatformExecutor] upload_document failed: %s", exc, exc_info=True)
        removes_an_unkept_upload(db, file_path)
        return {"success": False, "error": UPLOAD_FAILED}


# PRD-157 S2: document-reading tools (read_document, grep_documents) ---------

_READ_PAGE_TOKEN_BUDGET = 2000   # D11: token-budgeted page per read_document call
_GREP_MAX_SCAN_CHUNKS = 5000     # bound the literal scan


def _widget_team_access() -> list:
    """F155: a widget key's upload belongs to its team, if it has one."""
    from core.security.surface import widget_team

    lock = widget_team()
    return [lock] if lock else []


TEAM_UNREAD = ("The documents this conversation may read could not be checked just now, so nothing was read. "
               "Try again later.")


class TeamUnread(RuntimeError):
    """The calling agent's team could not be looked up, so a read refuses rather than read every team's documents."""


def _resolve_agent_team(db: Session, agent_id: Any) -> Optional[str]:
    """The team that scopes this call's retrieval: a widget key's team lock on
    a widget turn, else the agent's team (core.team_access.retrieval_team).
    None when neither is known. Raises ``TeamUnread`` (logged) when the agent's
    team cannot be looked up: a read then fails closed."""
    from core.team_access import retrieval_team

    if not agent_id:
        return retrieval_team(None)
    try:
        from core.models import Agent

        row = db.query(Agent).filter(Agent.id == int(agent_id)).first()
        return retrieval_team(getattr(row, "team", None) if row else None)
    except Exception as exc:
        logger.exception("[documents] the team of agent %s could not be looked up", agent_id)
        raise TeamUnread(TEAM_UNREAD) from exc


@reads_exactly_the_named_document  # F327 (night 9b): exactly the document asked for, never another
@shows_the_owner(document_link)  # F420 (night 14): in the owner's chat, the text is theirs to see
async def read_document(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Paged full-content reading of a document, workspace+team scoped (S1),
    token-budgeted per page (D11). Lets an agent read past the short search snippet.
    """
    from sqlalchemy import text as sa_text
    from core.models import Document
    from modules.rag.retrieval_filters import build_retrieval_filters, allowed_document_ids
    from modules.rag.budget import count_tokens

    document_id = params.get("document_id")
    try:
        document_id = int(document_id)
    except (TypeError, ValueError):
        return {"success": False, "error": "document_id must be an integer"}

    try:
        page = max(0, int(params.get("page") or 0))
    except (TypeError, ValueError):
        page = 0

    # S1 scope: workspace always enforced; team enforced when the agent has one.
    try:
        team = _resolve_agent_team(db, params.get("_agent_id"))
    except TeamUnread as exc:
        return {"success": False, "error": str(exc)}
    filters = build_retrieval_filters(workspace_id=str(workspace_id), team=team)
    if str(document_id) not in allowed_document_ids(db, [document_id], filters):
        return {"success": False, "error": "Document not found or not accessible"}

    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        return {"success": False, "error": "Document not found"}

    # F181 (night 6): a spreadsheet is counted with code on its copy in the
    # workspace (made here from the stored upload if missing), never from pages.
    from services.spreadsheet_workspace import COUNT_WITH_CODE, workspace_copies

    copies = await workspace_copies(workspace_id, doc)
    counted: Dict[str, Any] = {}
    if copies:
        counted = {"workspace_path": copies[0]["workspace_path"], "row_count": copies[0]["row_count"],
                   "count_with_code": COUNT_WITH_CODE, **({"sheets": copies} if len(copies) > 1 else {})}

    rows = db.execute(
        sa_text(
            "SELECT chunk_index, content FROM document_chunks "
            "WHERE document_id = :doc_id ORDER BY chunk_index"
        ),
        {"doc_id": document_id},
    ).fetchall()
    if not rows:
        if counted:  # its copy is readable even before the knowledge base has it
            return {"success": True, "document_id": document_id, "source_id": document_id,
                    "filename": doc.original_filename or doc.filename, "file_type": doc.file_type,
                    **counted, "content": "", "total_pages": 0, "has_more": False}
        return {"success": False, "error": "Document has no readable content yet"}

    # Pack chunks into deterministic, token-budgeted pages (never split a chunk).
    pages: List[Dict[str, Any]] = []
    buf: List[str] = []
    buf_tokens = 0
    start_idx = rows[0].chunk_index
    prev_idx = rows[0].chunk_index
    for row in rows:
        tok = count_tokens(row.content or "")
        if buf and buf_tokens + tok > _READ_PAGE_TOKEN_BUDGET:
            pages.append({"start": start_idx, "end": prev_idx, "content": "\n\n".join(buf)})
            buf, buf_tokens, start_idx = [], 0, row.chunk_index
        buf.append(row.content or "")
        buf_tokens += tok
        prev_idx = row.chunk_index
    if buf:
        pages.append({"start": start_idx, "end": prev_idx, "content": "\n\n".join(buf)})

    total_pages = len(pages)
    # An explicit offset wins: jump to the page containing that chunk index.
    offset = params.get("offset")
    if offset is not None:
        try:
            off = int(offset)
            for idx, pg in enumerate(pages):
                if pg["start"] <= off <= pg["end"]:
                    page = idx
                    break
        except (TypeError, ValueError):
            pass
    if page >= total_pages:
        page = total_pages - 1
    current = pages[page]

    return {
        "success": True,
        "document_id": document_id,
        "source_id": document_id,
        "filename": doc.original_filename or doc.filename,
        "file_type": doc.file_type,
        "page": page,
        "total_pages": total_pages,
        "has_more": page < total_pages - 1,
        "next_page": page + 1 if page < total_pages - 1 else None,
        "chunk_range": {"start": current["start"], "end": current["end"]},
        **counted,
        "content": current["content"],
        "staleness": {
            "uploaded_at": doc.upload_date.isoformat() if doc.upload_date else None,
            "last_accessed": doc.last_accessed.isoformat()
            if getattr(doc, "last_accessed", None)
            else None,
        },
    }


@passages_logged  # P256-FIX-N17-11 (F443): each search's passages, in the order listed, in the log
@dates_and_ranks("results")  # P256-FIX-N13-3 (F410): dated, newest document first
async def search_documents(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Semantic search over knowledge-base documents.

    Night 1 (2026-09-18): agents had ``platform_search_memory`` (memories),
    ``platform_grep_documents`` (literal regex) and ``platform_read_document``
    (needs an id) — but no way to ask a *question* of the uploaded documents.
    Auto could answer from documents because it lists and reads; every agent
    that searched came back empty, in eleven tickets.

    Runs the same retrieval funnel the chat path uses, so it picks up the
    edition's vector backend (S3 Vectors on SaaS, pgvector locally), hybrid
    search and reranking, rather than a second retrieval implementation.
    """
    from core.team_access import effective_team
    from modules.rag.service import RAGService

    query = (params.get("query") or "").strip()
    if not query:
        return {"success": False, "error": "query is required"}

    limit = params.get("limit")
    try:
        limit = max(1, min(int(limit), SEARCH_DOCUMENTS_MAX_LIMIT))
    except (TypeError, ValueError):
        limit = SEARCH_DOCUMENTS_DEFAULT_LIMIT

    # Same security boundary as grep_documents: the agent's own team wins,
    # an explicit team can only narrow within it.
    try:
        team = effective_team(_resolve_agent_team(db, params.get("_agent_id")), params.get("team"))
    except TeamUnread as exc:
        return {"success": False, "error": str(exc)}

    try:
        rag = RAGService()
        result = await rag.retrieve(
            query=query,
            max_chunks=limit,
            context_type="agent",
            workspace_id=str(workspace_id),
            team=team,
        )
    except Exception as e:  # noqa: BLE001
        logger.error("[documents] semantic search failed: %s", e, exc_info=True)
        return {"success": False, "error": "document search failed"}

    passages = []
    for chunk in (result.chunks or [])[:limit]:
        metadata = chunk.get("metadata") or {}
        passages.append({
            "document_id": chunk.get("document_id") or metadata.get("document_id"),
            "file_name": chunk.get("source_file") or metadata.get("file_name") or "",
            "chunk_index": chunk.get("chunk_index") or metadata.get("chunk_index"),
            "score": round(float(chunk.get("similarity") or 0.0), 4),  # the passage's own search score
            "content": (chunk.get("content") or "")[:SEARCH_DOCUMENTS_MAX_PASSAGE_CHARS],
        })

    if not passages:
        return {
            "success": True,
            "results": [],
            "count": 0,
            "message": (
                "No document passages matched. The documents may not be embedded yet — "
                "platform_list_documents shows what is uploaded and its chunk count."
            ),
        }

    return {
        "success": True,
        "results": passages,
        "count": len(passages),
        "sources": result.sources or [],
    }


async def grep_documents(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Regex search over document chunk text, workspace+team scoped (S1).

    The agent's own team is the security boundary; an explicit ``team`` param can
    only narrow within it (``effective_team`` prefers the agent team when set). The
    matching (document_grep) is bounded in time and runs off the event loop.
    """
    from sqlalchemy import text as sa_text
    from core.team_access import effective_team
    from modules.rag.retrieval_filters import build_retrieval_filters, scope_where_clause
    from modules.tools.discovery import document_grep

    pattern = params.get("pattern")
    if not pattern or not str(pattern).strip():
        return {"success": False, "error": "Missing required parameter: pattern"}
    try:
        rx = await document_grep.compiled(pattern)
    except document_grep.GrepRefused as exc:
        return {"success": False, "error": str(exc)}

    try:
        limit = max(1, min(int(params.get("limit") or 20), 200))
    except (TypeError, ValueError):
        limit = 20

    try:
        team = effective_team(_resolve_agent_team(db, params.get("_agent_id")), params.get("team"))
    except TeamUnread as exc:
        return {"success": False, "error": str(exc)}
    filters = build_retrieval_filters(workspace_id=str(workspace_id), team=team)

    # 1. resolve accessible documents (workspace + team) — no join ambiguity.
    docs_sql = f"SELECT id, filename FROM documents WHERE {scope_where_clause(filters)}"
    doc_params: Dict[str, Any] = dict(filters.sql_params())
    only_doc = params.get("document_id")
    if only_doc:
        try:
            doc_params["only_doc"] = int(only_doc)
            docs_sql += " AND id = :only_doc"
        except (TypeError, ValueError):
            return {"success": False, "error": "document_id must be an integer"}
    doc_rows = db.execute(sa_text(docs_sql), doc_params).fetchall()
    doc_names = {r.id: r.filename for r in doc_rows}
    if not doc_names:
        return {"success": True, "pattern": pattern, "matches": [], "count": 0, "scanned_chunks": 0}

    # 2. scan their chunk text (bounded) and regex-match.
    chunk_rows = db.execute(
        sa_text(
            "SELECT document_id, chunk_index, content FROM document_chunks "
            "WHERE document_id = ANY(CAST(:ids AS int[])) ORDER BY document_id, chunk_index LIMIT :scan"
        ),
        {"ids": list(doc_names.keys()), "scan": _GREP_MAX_SCAN_CHUNKS},
    ).fetchall()

    try:
        matches = await document_grep.matching_chunks(rx, chunk_rows, doc_names, limit)
    except document_grep.GrepRefused as exc:
        return {"success": False, "error": str(exc)}

    return {
        "success": True,
        "pattern": pattern,
        "matches": matches,
        "count": len(matches),
        "scanned_chunks": len(chunk_rows),
        "truncated": len(chunk_rows) >= _GREP_MAX_SCAN_CHUNKS,
    }
