"""Declarative ``automatos-signal/v1`` mapper and durable webhook processor (PRD-295 S2.4).

Enterprise governance boundary (§5.3 / §5.4):
- In ``AUTH_EDITION=enterprise`` (and by default everywhere), external signals ONLY create/update
  a human-triaged Board Ticket (fenced untrusted summary). External webhook payloads NEVER
  auto-start agents or Playbooks in enterprise edition.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional
from uuid import UUID

from config import config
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
    return {
        "schema": SIGNAL_SCHEMA,
        "source": prov,
        "kind": f"{prov}.{ev}" + (f".{action}" if action else ""),
        "subject": subject,
        "severity": severity,
        "dedup_key": f"{prov}:{delivery_id}",
        "payload": {
            "repository": repo,
            "action": action or None,
            "summary": summary,
            "delivery_id": delivery_id,
        },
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
        title = str(issue.get("title") or "").strip()[:180]
        return f"{repo or 'github'}#{num}: {title}", "info", str(issue.get("body") or "")[:1500]
    if prov == "github" and ev == "pull_request" and isinstance(payload.get("pull_request"), Mapping):
        pr = payload["pull_request"]
        num = pr.get("number")
        title = str(pr.get("title") or "").strip()[:180]
        return f"{repo or 'github'} PR #{num}: {title}", "info", str(pr.get("body") or "")[:1500]
    if prov == "github" and ev in ("check_suite", "workflow_run"):
        obj = payload.get(ev) if isinstance(payload.get(ev), Mapping) else {}
        concl = str(obj.get("conclusion") or "unknown").lower()
        sev = "high" if concl in ("failure", "timed_out") else "info"
        return f"{repo or 'github'} {ev}: {concl}", sev, f"conclusion={concl}"
    text_summary = str(payload.get("text") or payload.get("message") or "")[:1000]
    return f"{prov}:{ev}" + (f" ({action})" if action else ""), "info", text_summary


def allows_autonomous_webhook_triggers() -> bool:
    """PRD-295 §5.3: external webhooks NEVER auto-trigger Playbooks/agents in enterprise edition."""
    edition = (getattr(config, "AUTH_EDITION", "saas") or "saas").strip().lower()
    return edition != "enterprise"


def create_triage_ticket_for_signal(db: Any, workspace_id: Any, signal: Mapping[str, Any]) -> Optional[int]:
    """Create a human-triaged Board Ticket for an external signal with fenced untrusted content."""
    from core.models.core import BoardTask

    fenced_body = fence_external_tool_output(
        str((signal.get("payload") or {}).get("summary") or ""),
        source=f"webhook:{signal.get('source', 'external')}",
        tool_name=str(signal.get("kind") or "signal"),
    )
    task = BoardTask(
        workspace_id=workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id)),
        title=f"[Signal] {str(signal.get('subject') or 'External event')}"[:240],
        description=fenced_body,
        status="backlog",
        priority="high" if signal.get("severity") == "high" else "medium",
    )
    db.add(task)
    db.flush()
    return getattr(task, "id", None)


def process_webhook_event_sync(db: Any, event_id: str) -> Dict[str, Any]:
    """Map one accepted ``ConnectorWebhookEvent`` to ``automatos-signal/v1`` and route it."""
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
        ticket_id = create_triage_ticket_for_signal(db, row.workspace_id, signal)
        row.signal_json = signal
        row.status = STATUS_PROCESSED
        row.error_message = None
        row.processed_at = datetime.now(timezone.utc)
        db.commit()
        return {
            "processed": True,
            "ticket_id": ticket_id,
            "routing_mode": "ticket_only" if not allows_autonomous_webhook_triggers() else "ticket_default",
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


def _run_job_sync(job: Any) -> Dict[str, Any]:
    from core.database.database import SessionLocal

    event_id = str((job.payload or {}).get("event_id") or "")
    db = SessionLocal()
    try:
        return process_webhook_event_sync(db, event_id)
    finally:
        db.close()


@job_handler(PROCESS_WEBHOOK_JOB_KIND, concurrency=4, max_attempts=5)
async def handle_process_webhook_job(job: Any) -> Dict[str, Any]:
    """Durable PRD-276 worker handler for accepted connector webhooks."""
    return await asyncio.to_thread(_run_job_sync, job)
