"""Zero-ingress outbound poller & GitHub failed-delivery reconciler (PRD-295 Wave 2 · S2.4).

Recovers missed or failed GitHub webhook deliveries via ``GET /app/hook/deliveries`` (using
Plane 1 ``build_app_jwt`` over DNS-pinned HTTPS ``purpose="partner"``) and supports cursor-based
outbound polling for networks that block inbound webhooks altogether. Every recovered event enters
the exact same ``connector_webhook_events`` table + ``connectors.process_webhook`` durable job.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Mapping, Optional
from uuid import uuid4

import httpx
from sqlalchemy.exc import IntegrityError

from core.credentials.drivers.github_app import build_app_jwt, normalize_api_base_url
from core.jobs import enqueue
from core.jobs.registry import job_handler
from core.models.connector_webhooks import STATUS_ACCEPTED, ConnectorWebhookEvent
from core.security import web_access
from services.connector_signals import PROCESS_WEBHOOK_JOB_KIND

logger = logging.getLogger(__name__)

POLL_RECONCILE_JOB_KIND = "connectors.poll_reconcile"
REQUEST_TIMEOUT_SECONDS = 15.0


async def _pinned_get(
    url: str,
    headers: Mapping[str, str],
    transport: Optional[httpx.AsyncBaseTransport],
) -> httpx.Response:
    if transport is not None:
        async with httpx.AsyncClient(
            transport=transport,
            timeout=REQUEST_TIMEOUT_SECONDS,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            return await client.get(url, headers=dict(headers))

    target = await web_access.resolve_outbound_async(url, purpose="partner", enforce_switch=False)
    if not target.ok:
        raise RuntimeError(f"Poller host refused by outbound policy: {target.reason}")
    async with httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT_SECONDS,
        follow_redirects=False,
        trust_env=False,
    ) as client:
        req = web_access.build_pinned_request(client, "GET", url, target, headers=dict(headers))
        return await client.send(req)


def persist_and_enqueue_event(
    db: Any,
    *,
    workspace_id: Any,
    connection_id: int,
    delivery_id: str,
    provider: str,
    event_type: str,
    payload: Mapping[str, Any],
) -> tuple[bool, Optional[str]]:
    """Atomically insert ``ConnectorWebhookEvent`` + enqueue PRD-276 job in one transaction.

    Returns ``(inserted_new, event_id_str)``. Duplicate ``(connection_id, delivery_id)``
    returns ``(False, None)`` cleanly without raising.
    """
    event_id = uuid4()
    row = ConnectorWebhookEvent(
        id=event_id,
        workspace_id=workspace_id,
        connection_id=int(connection_id),
        delivery_id=str(delivery_id)[:255],
        provider=str(provider)[:64],
        event_type=str(event_type)[:128],
        status=STATUS_ACCEPTED,
        payload_json=dict(payload),
    )
    try:
        db.add(row)
        db.flush()
        enqueue(
            db,
            PROCESS_WEBHOOK_JOB_KIND,
            {"event_id": str(event_id)},
            workspace_id=workspace_id,
            key=f"webhook:{connection_id}:{delivery_id}",
        )
        db.commit()
        return True, str(event_id)
    except IntegrityError:
        db.rollback()
        return False, None


async def _ingest_delivery_item(
    db: Any,
    item: Mapping[str, Any],
    *,
    base: str,
    headers: Mapping[str, str],
    credential: Any,
    expected_inst_id: Optional[str],
    existing: set[str],
    only_failed: bool,
    transport: Optional[httpx.AsyncBaseTransport],
) -> str:
    """Return ``'ingested'``, ``'skipped'``, or ``'failed'`` for one GitHub hook delivery item."""
    if expected_inst_id is not None and item.get("installation_id") is not None:
        if str(item.get("installation_id")) != expected_inst_id:
            return "skipped"
    guid = str(item.get("guid") or item.get("id") or "").strip()
    if not guid or guid in existing:
        return "skipped"
    status_code = int(item.get("status_code") or 0)
    if only_failed and 200 <= status_code < 300:
        return "skipped"
    detail_resp = await _pinned_get(f"{base}/app/hook/deliveries/{item['id']}", headers, transport)
    if not 200 <= detail_resp.status_code < 300:
        return "failed"
    detail = detail_resp.json()
    req_payload = (detail.get("request") or {}).get("payload") if isinstance(detail, Mapping) else {}
    inserted, _ = persist_and_enqueue_event(
        db,
        workspace_id=credential.workspace_id,
        connection_id=credential.id,
        delivery_id=guid,
        provider="github",
        event_type=str(item.get("event") or "unknown"),
        payload=req_payload if isinstance(req_payload, Mapping) else {},
    )
    if inserted:
        existing.add(guid)
        return "ingested"
    return "skipped"


async def reconcile_github_app_deliveries(
    db: Any,
    *,
    credential: Any,
    cred_fields: Mapping[str, Any],
    only_failed: bool = False,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> Dict[str, Any]:
    """Poll ``GET /app/hook/deliveries`` and ingest any missed or failed deliveries for this installation."""
    base = normalize_api_base_url(cred_fields.get("api_base_url"))
    app_jwt = build_app_jwt(str(cred_fields["app_id"]), str(cred_fields["private_key_pem"]))
    headers = {
        "Authorization": f"Bearer {app_jwt}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "Automatos-Reconciler/1.0",
    }
    resp = await _pinned_get(f"{base}/app/hook/deliveries?per_page=50", headers, transport)
    if not 200 <= resp.status_code < 300:
        raise RuntimeError(f"GitHub hook deliveries list failed (HTTP {resp.status_code}).")
    raw_list = resp.json()
    deliveries = [d for d in (raw_list if isinstance(raw_list, list) else []) if isinstance(d, Mapping)]
    batch_guids = [str(d.get("guid") or d.get("id") or "").strip() for d in deliveries]
    batch_guids = [g for g in batch_guids if g]
    existing = (
        {
            row[0]
            for row in db.query(ConnectorWebhookEvent.delivery_id)
            .filter(
                ConnectorWebhookEvent.connection_id == credential.id,
                ConnectorWebhookEvent.delivery_id.in_(batch_guids),
            )
            .all()
        }
        if batch_guids
        else set()
    )
    expected_inst = str(cred_fields.get("installation_id") or "").strip() or None
    ingested = skipped = 0
    for item in deliveries:
        outcome = await _ingest_delivery_item(
            db, item, base=base, headers=headers, credential=credential,
            expected_inst_id=expected_inst, existing=existing, only_failed=only_failed, transport=transport,
        )
        if outcome == "ingested":
            ingested += 1
        elif outcome == "skipped":
            skipped += 1
    return {"checked": len(deliveries), "ingested": ingested, "skipped": skipped}


async def poll_read_endpoint(
    db: Any,
    *,
    credential: Any,
    url: str,
    headers: Mapping[str, str],
    provider: str,
    event_type: str = "polled_item",
    id_field: str = "id",
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> Dict[str, Any]:
    """Zero-ingress poller for arbitrary HTTPS JSON list endpoints."""
    resp = await _pinned_get(url, headers, transport)
    if not 200 <= resp.status_code < 300:
        raise RuntimeError(f"Outbound poll failed (HTTP {resp.status_code}).")
    data = resp.json()
    items: List[Any] = data if isinstance(data, list) else (data.get("items") or []) if isinstance(data, Mapping) else []
    ingested = 0
    for item in items:
        if not isinstance(item, Mapping) or item.get(id_field) is None:
            continue
        delivery_id = f"poll:{provider}:{item[id_field]}"
        inserted, _ = persist_and_enqueue_event(
            db,
            workspace_id=credential.workspace_id,
            connection_id=credential.id,
            delivery_id=delivery_id,
            provider=provider,
            event_type=event_type,
            payload=item,
        )
        if inserted:
            ingested += 1
    return {"fetched": len(items), "ingested": ingested}


@job_handler(POLL_RECONCILE_JOB_KIND, concurrency=1, max_attempts=3)
async def handle_poll_reconcile_job(job: Any) -> Dict[str, Any]:
    """Scheduled PRD-276 handler reconciling GitHub App deliveries for one connection."""
    from core.credentials.resolver import get_credential_resolver
    from core.database.database import SessionLocal
    from core.models.credentials import Credential

    connection_id = int((job.payload or {}).get("connection_id") or 0)
    db = SessionLocal()
    try:
        cred = db.query(Credential).filter(Credential.id == connection_id, Credential.is_active.is_(True)).first()
        if cred is None:
            return {"skipped": True, "reason": "credential_not_found"}
        fields = await get_credential_resolver().resolve_credential_by_id_async(
            db, cred.workspace_id, cred.id, service_name="connector_poller"
        )
        return await reconcile_github_app_deliveries(db, credential=cred, cred_fields=fields)
    finally:
        db.close()
