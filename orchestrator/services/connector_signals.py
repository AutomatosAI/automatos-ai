"""Declarative ``automatos-signal/v1`` mapper and durable webhook processor (PRD-295 S2.4).

Enterprise governance boundary (§5.3 / §5.4):
- Where ``editions.current().allows_autonomous_webhook_triggers`` is False (``enterprise``),
  external signals ONLY create/update a human-triaged Board Ticket (fenced untrusted summary).
  External webhook payloads NEVER auto-start agents or Playbooks in enterprise edition.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional
from uuid import UUID

from core import editions
from core.jobs.registry import job_handler
from core.models.connector_webhooks import (
    STATUS_FAILED,
    STATUS_PROCESSED,
    ConnectorWebhookEvent,
)
from modules.tools.untrusted_output import fence_external_tool_output

logger = logging.getLogger(__name__)

SIGNAL_SCHEMA = "automatos-signal/v1"
PROCESS_WEBHOOK_JOB_KIND = "connectors.process_webhook"
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_BOT_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])@(?:automatos|auto)(?![A-Za-z0-9_-]|\.[A-Za-z0-9])",
    re.IGNORECASE,
)

# Actionable GitHub signal kinds that warrant filing a human-triaged Board Ticket.
ACTIONABLE_GITHUB_KINDS = frozenset({
    "github.issues.opened",
    "github.issues.reopened",
    "github.issue_comment.created",
    "github.pull_request.opened",
    "github.pull_request.reopened",
    "github.pull_request.synchronize",
    "github.pull_request.ready_for_review",
    "github.pull_request.review_requested",
    "github.check_suite.completed",
    "github.workflow_run.completed",
})


def _clean_title(raw: str) -> str:
    return _CTRL_RE.sub(" ", str(raw or "")).strip()


def map_to_signal(
    provider: str,
    event_type: str,
    payload: Mapping[str, Any],
    *,
    delivery_id: str,
) -> Dict[str, Any]:
    """Map an external provider webhook payload into canonical ``automatos-signal/v1``."""
    prov = (provider or "external").strip().lower()
    ev = (event_type or "event").strip().lower()
    repo = (payload.get("repository") or {}).get("full_name") if isinstance(payload.get("repository"), Mapping) else None
    action = str(payload.get("action") or "").strip()

    subject, severity, summary = _extract_subject_and_severity(prov, ev, action, repo, payload)
    signal_payload: Dict[str, Any] = {
        "repository": repo,
        "action": action or None,
        "summary": summary,
        "delivery_id": delivery_id,
    }
    if prov == "github" and ev == "issue_comment":
        issue = payload.get("issue") if isinstance(payload.get("issue"), Mapping) else {}
        comment = payload.get("comment") if isinstance(payload.get("comment"), Mapping) else {}
        user = comment.get("user") if isinstance(comment.get("user"), Mapping) else {}
        raw_comment_body = str(comment.get("body") or "")
        signal_payload["pull_number"] = issue.get("number")
        signal_payload["is_pull_request"] = isinstance(issue.get("pull_request"), Mapping)
        signal_payload["comment_author_type"] = str(user.get("type") or "").strip()
        signal_payload["author_association"] = str(comment.get("author_association") or "").strip().upper()
        signal_payload["mentions_bot"] = bool(_BOT_MENTION_RE.search(raw_comment_body))
    if prov == "github" and ev == "pull_request":
        pr = payload.get("pull_request") if isinstance(payload.get("pull_request"), Mapping) else {}
        rr = payload.get("requested_reviewer") if isinstance(payload.get("requested_reviewer"), Mapping) else {}
        signal_payload["pull_number"] = pr.get("number")
        signal_payload["requested_reviewer_login"] = str(rr.get("login") or "").strip()
        signal_payload["requested_reviewer_type"] = str(rr.get("type") or "").strip()
    return {
        "schema": SIGNAL_SCHEMA,
        "source": prov,
        "kind": f"{prov}.{ev}" + (f".{action}" if action else ""),
        "subject": _clean_title(subject),
        "severity": severity,
        "dedup_key": f"{prov}:{delivery_id}",
        "payload": signal_payload,
    }


def _extract_subject_and_severity(
    prov: str,
    ev: str,
    action: str,
    repo: Optional[str],
    payload: Mapping[str, Any],
) -> tuple[str, str, str]:
    if prov == "github" and ev == "issues" and isinstance(payload.get("issue"), Mapping):
        issue = payload["issue"]
        num = issue.get("number")
        title = _clean_title(str(issue.get("title") or ""))[:180]
        return f"{repo or 'github'}#{num}: {title}", "info", str(issue.get("body") or "")[:1500]
    if prov == "github" and ev == "issue_comment" and isinstance(payload.get("comment"), Mapping):
        issue = payload.get("issue") if isinstance(payload.get("issue"), Mapping) else {}
        comment = payload["comment"]
        num = issue.get("number")
        author = str((comment.get("user") or {}).get("login") or "unknown") if isinstance(comment.get("user"), Mapping) else "unknown"
        return f"{repo or 'github'}#{num} comment by {author}", "info", str(comment.get("body") or "")[:1500]
    if prov == "github" and ev == "pull_request" and isinstance(payload.get("pull_request"), Mapping):
        pr = payload["pull_request"]
        num = pr.get("number")
        title = _clean_title(str(pr.get("title") or ""))[:180]
        suffix = ""
        if action == "review_requested" and isinstance(payload.get("requested_reviewer"), Mapping):
            reviewer = _clean_title(str(payload["requested_reviewer"].get("login") or ""))
            suffix = f" (review requested: {reviewer})" if reviewer else ""
        return f"{repo or 'github'} PR #{num}: {title}{suffix}", "info", str(pr.get("body") or "")[:1500]
    if prov == "github" and ev in ("check_suite", "workflow_run"):
        obj = payload.get(ev) if isinstance(payload.get(ev), Mapping) else {}
        concl = str(obj.get("conclusion") or "unknown").lower()
        sev = "high" if concl in ("failure", "timed_out") else "info"
        return f"{repo or 'github'} {ev}: {concl}", sev, f"conclusion={concl}"
    text_summary = str(payload.get("text") or payload.get("message") or "")[:1000]
    return f"{prov}:{ev}" + (f" ({action})" if action else ""), "info", text_summary


def is_actionable_signal(signal: Mapping[str, Any]) -> bool:
    """Filter out noisy non-actionable webhook events (e.g. GitHub ping or green check runs)."""
    source = str(signal.get("source") or "").lower()
    kind = str(signal.get("kind") or "").lower()
    if source == "github":
        if kind not in ACTIONABLE_GITHUB_KINDS:
            return False
        if kind in ("github.check_suite.completed", "github.workflow_run.completed"):
            return str(signal.get("severity") or "") == "high"
        if kind == "github.issue_comment.created":
            meta = signal.get("payload") if isinstance(signal.get("payload"), Mapping) else {}
            if str(meta.get("comment_author_type") or "").lower() == "bot":
                return False
            if meta.get("is_pull_request") is not True:
                return False
            return bool(meta.get("mentions_bot"))
    return True


def allows_autonomous_webhook_triggers() -> bool:
    """PRD-295 §5.3: external webhooks NEVER auto-trigger Playbooks/agents in enterprise edition."""
    return bool(editions.current().allows_autonomous_webhook_triggers)


def create_triage_ticket_for_signal(db: Any, workspace_id: Any, signal: Mapping[str, Any]) -> Optional[int]:
    """Create a human-triaged Board Ticket in ``inbox`` with fenced untrusted content."""
    from core.models.core import BoardTask

    fenced_body = fence_external_tool_output(
        str((signal.get("payload") or {}).get("summary") or ""),
        source=f"webhook:{signal.get('source', 'external')}",
        tool_name=str(signal.get("kind") or "signal"),
    )
    title = _clean_title(f"[Signal] {str(signal.get('subject') or 'External event')}")[:240]
    task = BoardTask(
        workspace_id=workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id)),
        title=title,
        description=fenced_body,
        status="inbox",
        priority="high" if signal.get("severity") == "high" else "medium",
        source_type="signal",
        created_by_type="system",
        review_mode="human",
    )
    db.add(task)
    db.flush()
    return getattr(task, "id", None)


def process_webhook_event_sync(db: Any, event_id: str) -> Dict[str, Any]:
    """Map one accepted ``ConnectorWebhookEvent`` to ``automatos-signal/v1`` and commit triage ticket."""
    ev_uuid = event_id if isinstance(event_id, UUID) else UUID(str(event_id))
    row = db.query(ConnectorWebhookEvent).filter(ConnectorWebhookEvent.id == ev_uuid).first()
    if row is None:
        return {"processed": False, "reason": "not_found"}
    if row.status == STATUS_PROCESSED:
        return {"processed": True, "already_processed": True}

    try:
        signal = map_to_signal(
            row.provider,
            row.event_type,
            row.payload_json if isinstance(row.payload_json, Mapping) else {},
            delivery_id=row.delivery_id,
        )
        actionable = is_actionable_signal(signal)
        ticket_id = create_triage_ticket_for_signal(db, row.workspace_id, signal) if actionable else None
        triggers_allowed = allows_autonomous_webhook_triggers()
        if triggers_allowed:
            _maybe_enqueue_workflow_event(
                db,
                row.workspace_id,
                provider=row.provider,
                signal=signal,
                delivery_id=row.delivery_id,
                raw_payload=row.payload_json if isinstance(row.payload_json, Mapping) else {},
            )
        row.signal_json = signal
        row.status = STATUS_PROCESSED
        row.error_message = None
        row.processed_at = datetime.now(timezone.utc)
        ws_id_str = str(row.workspace_id)
        db.commit()
        return {
            "processed": True,
            "ignored": not actionable,
            "ticket_id": ticket_id,
            "workspace_id": ws_id_str,
            "signal": signal if (actionable and triggers_allowed) else None,
            "routing_mode": "ticket_only" if not triggers_allowed else "ticket_default",
            "signal_kind": signal["kind"],
        }
    except Exception as exc:  # noqa: BLE001 — record failure and let PRD-276 retry
        db.rollback()
        row = db.query(ConnectorWebhookEvent).filter(ConnectorWebhookEvent.id == ev_uuid).first()
        if row is not None:
            row.status = STATUS_FAILED
            row.error_message = str(exc)[:500]
            db.commit()
        raise


def _maybe_enqueue_workflow_event(
    db: Any,
    workspace_id: Any,
    *,
    provider: str,
    signal: Mapping[str, Any],
    delivery_id: str,
    raw_payload: Mapping[str, Any],
) -> None:
    """PRD-324 W3: additive outbox enqueue for connector events (gated on ``allows_autonomous_webhook_triggers``)."""
    if not allows_autonomous_webhook_triggers():
        return
    try:
        from services.workflow_engine.event_bridge import SOURCE_CONNECTOR, WorkflowEvent, enqueue_event

        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        sig_payload = signal.get("payload") if isinstance(signal.get("payload"), Mapping) else {}
        ck_raw = sig_payload.get("pull_number") or raw_payload.get("correlation_key") or raw_payload.get("id")
        corr = str(ck_raw).strip()[:200] if ck_raw is not None and str(ck_raw).strip() else None
        merged = {**raw_payload, "signal": dict(signal)}
        with db.begin_nested():
            enqueue_event(db, WorkflowEvent(
                workspace_id=ws_uuid,
                source=SOURCE_CONNECTOR,
                connection_key=(provider or "").strip().lower() or None,
                event_type=str(signal.get("kind") or "event"),
                delivery_id=f"{provider}:{delivery_id}"[:255],
                correlation_key=corr,
                severity=str(signal.get("severity") or "") or None,
                payload=merged,
            ))
    except Exception:  # noqa: BLE001 — additive emitter must never break Board ticket triage
        logger.debug("[event-bridge] failed to enqueue connector event %s", signal.get("kind"), exc_info=True)


def _run_job_sync(job: Any) -> Dict[str, Any]:
    from core.database.database import SessionLocal

    event_id = str((job.payload or {}).get("event_id") or "")
    db = SessionLocal()
    try:
        return process_webhook_event_sync(db, event_id)
    finally:
        db.close()


async def _route_pr_review_async(workspace_id_str: str, signal: Mapping[str, Any]) -> Optional[str]:
    """Run opt-in PR review routing AFTER the webhook DB transaction has committed."""
    if not allows_autonomous_webhook_triggers():
        return None
    from services.pdlc.pr_review_triggers import PR_REVIEW_TRIGGER_KINDS, maybe_route_pr_review_signal

    if str(signal.get("kind") or "").lower() not in PR_REVIEW_TRIGGER_KINDS:
        return None
    try:
        run_id = await maybe_route_pr_review_signal(None, UUID(workspace_id_str), signal)
        return str(run_id) if run_id is not None else None
    except Exception as exc:  # noqa: BLE001 — transient GitHub errors must never fail webhook triage
        logger.warning("PR review webhook trigger skipped due to error: %s", type(exc).__name__)
        return None


@job_handler(PROCESS_WEBHOOK_JOB_KIND, concurrency=4, max_attempts=5)
async def handle_process_webhook_job(job: Any) -> Dict[str, Any]:
    """Durable PRD-276 worker handler for accepted connector webhooks."""
    result = await asyncio.to_thread(_run_job_sync, job)
    signal = result.get("signal") if isinstance(result, Mapping) else None
    ws_id_str = result.get("workspace_id") if isinstance(result, Mapping) else None
    if signal and ws_id_str and allows_autonomous_webhook_triggers():
        result["review_run_id"] = await _route_pr_review_async(str(ws_id_str), signal)
    return result
