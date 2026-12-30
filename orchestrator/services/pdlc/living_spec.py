"""PRD-325 Wave 1: Living Spec facade and workspace Deliverable persistence seam.

Stores canonical ``living_spec@1`` YAML+Markdown artifacts strictly inside the existing
``deliverables`` table (``artifact_type="living_spec"``, ``file_type="md"``) — zero new
interview database tables. Versions are immutable: existing version paths and non-latest
amendments are refused with :class:`SpecVersionConflictError` (HTTP 409).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from core.models.core import Chat, Message
from core.workspace_client import WorkspaceClient
from services.deliverable_service import DeliverableService
from services.pdlc.spec_compiler import (
    amend_spec,
    compile_l0_bypass,
    compile_living_spec,
    derive_ceremony_tier,
    parse_living_spec,
    render_living_spec,
    validate_traceability,
)
from services.pdlc.spec_models import (
    ARTIFACT_TYPE_LIVING_SPEC,
    CEREMONY_TIERS,
    GRILL_ME_CARD_PART,
    L0_MAX_CHANGED_FILES,
    L0_MAX_LINES_CHANGED,
    RISK_RANK,
    RISK_TIERS,
    SCHEMA_VERSION,
    AcceptanceCriterion,
    AmendmentRecord,
    LivingSpec,
    OpenQuestion,
    Requirement,
    SpecCompileError,
    SpecParseError,
    TicketContext,
    TraceabilityReport,
)
from services.pdlc.spec_projections import (
    project_change_proof_block,
    project_coding_agent_brief,
    project_pr_review_rubric,
    project_verifier_checklist,
)

logger = logging.getLogger(__name__)

SPECS_FOLDER = "specs"
LIVING_SPEC_SUMMARY = "Canonical PRD-325 living_spec@1 artifact."
MAX_INLINE_LIVING_SPEC_BYTES = 256 * 1024


class WorkspaceWorkerUnavailableError(RuntimeError):
    """Raised when workspace-worker is unreachable so callers may opt into DB-inline fallback."""


class SpecVersionConflictError(ValueError):
    """Raised when a Living Spec version already exists or a non-latest version is amended."""


def living_spec_file_path(spec_id: str, version: int) -> str:
    """Deterministic workspace-relative path for a versioned Living Spec."""
    safe_id = "".join(ch for ch in str(spec_id) if ch.isalnum() or ch in ("_", "-"))[:80]
    return f"{SPECS_FOLDER}/{safe_id}_v{int(version)}.md"


def living_spec_extra(
    spec: LivingSpec,
    *,
    target_task_id: Optional[int] = None,
    inline_markdown: Optional[str] = None,
) -> Dict[str, Any]:
    """Lightweight immutable metadata stored in ``deliverables.extra`` (no raw ``other_text``)."""
    out: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "spec_id": spec.spec_id,
        "version": spec.version,
        "ticket_id": spec.ticket_id,
        "ticket_label": spec.ticket_label,
        "repo": spec.repo,
        "base_branch": spec.base_branch,
        "ceremony_tier": spec.ceremony_tier,
        "risk_tier": spec.risk_tier,
        "digest_sha256": spec.digest_sha256,
        "source_interview_id": spec.source_interview_id,
        "source_message_id": spec.source_message_id,
        "l0_bypass": spec.l0_bypass,
        "target_task_id": target_task_id if target_task_id is not None else spec.ticket_id,
    }
    if inline_markdown is not None:
        out["inline_markdown"] = inline_markdown
        out["storage_mode"] = "database_inline"
    return out


def workflow_spec_pointer(spec: LivingSpec, deliverable_id: str) -> Dict[str, Any]:
    """Compact immutable reference pointer for ``WorkflowRun.facts`` / ``record``."""
    return {
        "spec_deliverable_id": str(deliverable_id),
        "spec_id": spec.spec_id,
        "spec_version": spec.version,
        "ceremony_tier": spec.ceremony_tier,
        "risk_tier": spec.risk_tier,
        "spec_digest_sha256": spec.digest_sha256,
    }


def _existing_spec_version_check(
    db: Session, workspace_id: UUID | str, spec_id: str, version: int,
) -> Optional[str]:
    """Return a conflict message if ``spec_id`` already has version ``>= version`` or the same file path."""
    path = living_spec_file_path(spec_id, version)
    row = db.execute(
        text("""
            SELECT file_path, COALESCE((extra->>'version')::int, 0) AS ver
            FROM deliverables
            WHERE workspace_id = :workspace_id
              AND artifact_type = :artifact_type
              AND deleted_at IS NULL
              AND (file_path = :file_path OR extra->>'spec_id' = :spec_id)
            ORDER BY COALESCE((extra->>'version')::int, 0) DESC
            LIMIT 1
        """),
        {
            "workspace_id": str(workspace_id),
            "artifact_type": ARTIFACT_TYPE_LIVING_SPEC,
            "file_path": path,
            "spec_id": spec_id,
        },
    ).fetchone()
    if row is None:
        return None
    if row[0] == path:
        return f"Living spec '{spec_id}' version {version} already exists and is immutable."
    if int(row[1] or 0) >= int(version):
        return f"Living spec '{spec_id}' already has version {row[1]}; cannot write version {version}."
    return None


def assert_spec_version_available(
    db: Session, workspace_id: UUID | str, spec_id: str, version: int,
) -> None:
    """Refuse overwriting an existing version or amending a superseded version."""
    conflict = _existing_spec_version_check(db, workspace_id, spec_id, version)
    if conflict is not None:
        raise SpecVersionConflictError(conflict)


def _is_worker_unavailable(written: Mapping[str, Any]) -> bool:
    if written.get("status_code") == 503:
        return True
    err = str(written.get("error") or "").lower()
    return "not running or unreachable" in err or "all connection attempts failed" in err


async def write_living_spec_file(
    workspace_id: UUID | str,
    spec: LivingSpec,
    *,
    raise_on_unavailable: bool = False,
) -> Optional[str]:
    """Write the rendered GDPR-safe Living Spec file to workspace storage (no DB lock held)."""
    path = living_spec_file_path(spec.spec_id, spec.version)
    written = await WorkspaceClient(str(workspace_id)).write_file(path, render_living_spec(spec))
    if written.get("success"):
        return path
    logger.warning("[living_spec] failed to write %s for %s: %s", path, spec.spec_id, written.get("error"))
    if raise_on_unavailable and isinstance(written, Mapping) and _is_worker_unavailable(written):
        raise WorkspaceWorkerUnavailableError(str(written.get("error") or "Workspace worker unavailable"))
    return None


def register_living_spec_deliverable(
    db: Session,
    workspace_id: UUID | str,
    spec: LivingSpec,
    path: str,
    *,
    user_id: Optional[int] = None,
    source_type: str = "pdlc",
    target_task_id: Optional[int] = None,
    storage_type: str = "workspace",
    inline_markdown: Optional[str] = None,
) -> Optional[str]:
    """Register a Living Spec Markdown artifact via ``DeliverableService``; return deliverable ID."""
    rendered = inline_markdown if inline_markdown is not None else render_living_spec(spec)
    content_bytes = len(rendered.encode("utf-8"))
    made = DeliverableService(db, workspace_id).register(
        file_path=path,
        title=f"Living Spec: {spec.title} (v{spec.version})",
        source_type=source_type,
        source_id=spec.source_interview_id or spec.spec_id,
        artifact_type=ARTIFACT_TYPE_LIVING_SPEC,
        file_type="md",
        storage_type=storage_type,
        file_size_bytes=content_bytes,
        summary=LIVING_SPEC_SUMMARY,
        created_by_user_id=user_id,
        extra=living_spec_extra(
            spec,
            target_task_id=target_task_id,
            inline_markdown=rendered if storage_type == "inline" else None,
        ),
    )
    if made.get("success") is not True:
        logger.warning("[living_spec] deliverable registration failed for %s: %s", spec.spec_id, made.get("error"))
        return None
    return str(made.get("deliverable_id") or made.get("id") or "")


def _fetch_spec_row_sync(
    db: Session, workspace_id: UUID | str, deliverable_id: str,
) -> Optional[Dict[str, Any]]:
    row = db.execute(
        text("""
            SELECT id, file_path, artifact_type, title, extra, storage_type
            FROM deliverables
            WHERE id = :id
              AND workspace_id = :workspace_id
              AND artifact_type = :artifact_type
              AND deleted_at IS NULL
        """),
        {"id": str(deliverable_id), "workspace_id": str(workspace_id), "artifact_type": ARTIFACT_TYPE_LIVING_SPEC},
    ).fetchone()
    if row is None:
        return None
    return {
        "id": str(row[0]), "file_path": str(row[1] or ""), "artifact_type": str(row[2]),
        "title": str(row[3] or ""), "extra": row[4] or {}, "storage_type": str(row[5] or "workspace"),
    }


def _find_latest_spec_row_by_spec_id(
    db: Session, workspace_id: UUID | str, spec_id: str,
) -> Optional[Dict[str, Any]]:
    row = db.execute(
        text("""
            SELECT id, file_path, artifact_type, title, extra, storage_type
            FROM deliverables
            WHERE workspace_id = :workspace_id
              AND artifact_type = :artifact_type
              AND extra->>'spec_id' = :spec_id
              AND deleted_at IS NULL
            ORDER BY COALESCE((extra->>'version')::int, 0) DESC
            LIMIT 1
        """),
        {"workspace_id": str(workspace_id), "artifact_type": ARTIFACT_TYPE_LIVING_SPEC, "spec_id": str(spec_id)},
    ).fetchone()
    if row is None:
        return None
    return {
        "id": str(row[0]), "file_path": str(row[1] or ""), "artifact_type": str(row[2]),
        "title": str(row[3] or ""), "extra": row[4] or {}, "storage_type": str(row[5] or "workspace"),
    }


async def _read_spec_content(workspace_id: UUID | str, row: Mapping[str, Any]) -> str:
    """Read Living Spec markdown strictly according to ``row['storage_type']``."""
    extra = row.get("extra") if isinstance(row.get("extra"), Mapping) else {}
    if row.get("storage_type") == "inline":
        inline_md = extra.get("inline_markdown")
        return inline_md if isinstance(inline_md, str) else ""
    file_path = str(row.get("file_path") or "")
    if not file_path:
        return ""
    file_res = await WorkspaceClient(str(workspace_id)).read_file(file_path)
    if not file_res.get("success"):
        return ""
    return str(file_res.get("content") or "")


def _parse_and_pin_spec(content: str, row: Mapping[str, Any], *, verify_digest: bool) -> LivingSpec:
    parsed = parse_living_spec(content, verify_digest=verify_digest)
    if verify_digest:
        extra = row.get("extra") if isinstance(row.get("extra"), Mapping) else {}
        expected_digest = str(extra.get("digest_sha256") or "").strip()
        if expected_digest and parsed.digest_sha256 != expected_digest:
            raise SpecParseError("Living spec digest does not match Deliverable metadata digest.")
    return parsed


async def load_living_spec_deliverable(
    db: Session,
    workspace_id: UUID | str,
    deliverable_id: str,
    *,
    verify_digest: bool = True,
) -> Optional[tuple[LivingSpec, Dict[str, Any]]]:
    """Read and parse a workspace-scoped ``living_spec`` Deliverable without holding a DB txn across I/O."""
    row = _fetch_spec_row_sync(db, workspace_id, str(deliverable_id))
    db.rollback()  # release DB transaction BEFORE async workspace file I/O
    if row is None:
        return None
    content = await _read_spec_content(workspace_id, row)
    if not content.strip():
        return None
    return _parse_and_pin_spec(content, row, verify_digest=verify_digest), row


async def find_living_spec_deliverable(
    db: Session,
    workspace_id: UUID | str,
    identifier: str,
    *,
    verify_digest: bool = True,
) -> Optional[tuple[LivingSpec, Dict[str, Any]]]:
    """Lookup a Living Spec by Deliverable UUID first, else latest version matching ``extra.spec_id``."""
    raw = str(identifier or "").strip()
    if not raw:
        return None
    try:
        UUID(raw)
    except ValueError:
        row = _find_latest_spec_row_by_spec_id(db, workspace_id, raw)
        db.rollback()
        if row is None:
            return None
        content = await _read_spec_content(workspace_id, row)
        return (_parse_and_pin_spec(content, row, verify_digest=verify_digest), row) if content.strip() else None
    return await load_living_spec_deliverable(db, workspace_id, raw, verify_digest=verify_digest)


def caller_can_read_message(db: Session, ctx: Any, message: Message, actor_id: int) -> bool:
    """Enforce PRD-289 chat/room access rules (``personal_chat`` / ``room_open_to``) for ``message``."""
    from services.rooms.access import is_room, personal_chat, room_open_to

    chat = db.get(Chat, message.chat_id)
    if chat is None or getattr(chat, "workspace_id", None) != getattr(ctx, "workspace_id", None):
        return False
    if is_room(chat):
        return room_open_to(db, ctx, chat.id) is not None
    try:
        personal_chat(chat, actor_id)
    except HTTPException:
        return False
    return True


def load_ephemeral_own_words(
    db: Session,
    workspace_id: UUID,
    spec: LivingSpec,
    *,
    ctx: Any = None,
    actor_id: Optional[int] = None,
) -> Dict[str, str]:
    """Ephemerally read unerased ``other_text`` from ``Message.parts`` ONLY when caller may view that chat/room."""
    if not spec.source_message_id or not spec.source_interview_id or ctx is None or actor_id is None:
        return {}
    try:
        msg_uuid = UUID(spec.source_message_id)
    except ValueError:
        return {}
    message = (
        db.query(Message)
        .filter(Message.id == msg_uuid, Message.workspace_id == workspace_id)
        .first()
    )
    if message is None or not isinstance(message.parts, list):
        return {}
    if not caller_can_read_message(db, ctx, message, actor_id):
        return {}
    card = next(
        (
            p for p in message.parts
            if isinstance(p, Mapping)
            and p.get("type") == GRILL_ME_CARD_PART
            and p.get("card_id") == spec.source_interview_id
        ),
        None,
    )
    if not isinstance(card, Mapping):
        return {}
    own: Dict[str, str] = {}
    for ans in card.get("answers") or ():
        if isinstance(ans, Mapping) and isinstance(ans.get("other_text"), str) and ans["other_text"].strip():
            own[str(ans.get("question_id") or "")] = ans["other_text"].strip()
    return own


__all__ = [
    "ARTIFACT_TYPE_LIVING_SPEC",
    "CEREMONY_TIERS",
    "L0_MAX_CHANGED_FILES",
    "L0_MAX_LINES_CHANGED",
    "MAX_INLINE_LIVING_SPEC_BYTES",
    "RISK_RANK",
    "RISK_TIERS",
    "SCHEMA_VERSION",
    "SPECS_FOLDER",
    "AcceptanceCriterion",
    "AmendmentRecord",
    "LivingSpec",
    "OpenQuestion",
    "Requirement",
    "SpecCompileError",
    "SpecParseError",
    "SpecVersionConflictError",
    "TicketContext",
    "TraceabilityReport",
    "WorkspaceWorkerUnavailableError",
    "amend_spec",
    "assert_spec_version_available",
    "caller_can_read_message",
    "compile_l0_bypass",
    "compile_living_spec",
    "derive_ceremony_tier",
    "find_living_spec_deliverable",
    "living_spec_extra",
    "living_spec_file_path",
    "load_ephemeral_own_words",
    "load_living_spec_deliverable",
    "parse_living_spec",
    "project_change_proof_block",
    "project_coding_agent_brief",
    "project_pr_review_rubric",
    "project_verifier_checklist",
    "register_living_spec_deliverable",
    "render_living_spec",
    "validate_traceability",
    "workflow_spec_pointer",
    "write_living_spec_file",
]
