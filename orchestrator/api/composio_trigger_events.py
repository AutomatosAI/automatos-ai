"""One Composio trigger event, read from its delivery and matched to who asked for it.

``POST /api/composio/webhook`` reads the delivery here (Composio's V3 form or the earlier
one) and asks what to run for it. A Jira event goes through the Jira ingestor and the
router's own rules. An event of any other app goes to the agent or Playbook that the
event's workspace subscribed to that very trigger, and to nothing else: no rule, no
default agent and no other trigger's subscription takes it.

An event nothing takes is kept in ``unrouted_events`` with the reason, under its own
workspace when that is known.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Union
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from core import editions
from core.composio.app_triggers import subscription_row
from core.models.composio import ComposioConnection, ComposioEntity, TriggerSubscription
from core.models.core import WorkflowTemplate
from core.models.routing import ChannelSource, RequestEnvelope, RequestUser, UnroutedEvent
from core.routing.ingestors.jira_trigger import JiraTriggerIngestor
from core.security.workspace_scope import routing_target_error
from modules.tools.untrusted_output import DEFAULT_MAX_CHARS, fence_external_tool_output

logger = logging.getLogger(__name__)

JIRA_PREFIX = "JIRA_"
NO_WORKSPACE = UUID(int=0)
UNKNOWN_WORKSPACE = "The event names no workspace's connection"
NOT_SUBSCRIBED = "No active subscription for this trigger"
NO_LONGER_STARTS = "The subscribed Playbook no longer starts on this trigger"
RUNS_NOTHING = "The subscription names no agent or Playbook"
NEVER_STARTS_WORK = "Events from outside do not start agents or Playbooks on this install"
# The widths of unrouted_events' columns, and how much of an event it shows.
SOURCE_CHARS = 50
REASON_CHARS = 255
STORED_CONTENT_CHARS = 2000


@dataclass(frozen=True)
class TriggerEvent:
    """What a delivery says happened: the trigger, whose connection it came from, and the event itself."""

    trigger_name: str
    entity_id: str
    data: Dict[str, Any]
    payload: Dict[str, Any]
    event_id: Optional[str] = None


@dataclass(frozen=True)
class Unrouted:
    """An event nothing runs for, and why."""

    workspace_id: UUID
    reason: str


# ---------------------------------------------------------------------------
# Reading a delivery
# ---------------------------------------------------------------------------


def read_trigger_event(payload: Dict[str, Any], db: Session, event_id: Optional[str] = None) -> TriggerEvent:
    """The event a delivery carries. ``trigger_name`` is empty when it names none."""
    if "type" in payload and "data" in payload:
        return _read_v3(payload, db, event_id)
    return TriggerEvent(
        trigger_name=payload.get("trigger_name") or payload.get("triggerSlug", ""),
        entity_id=payload.get("entity_id") or payload.get("entityId", ""),
        data=_as_dict(payload.get("event_data") or payload.get("payload")),
        payload=payload,
        event_id=event_id,
    )


def _read_v3(payload: Dict[str, Any], db: Session, event_id: Optional[str]) -> TriggerEvent:
    """The V3 form: ``{id, timestamp, type, metadata: {trigger_slug, connected_account_id, ...}, data}``."""
    data, meta = _as_dict(payload.get("data")), _as_dict(payload.get("metadata"))
    logger.info("V3 webhook: event_type=%s metadata_keys=%s data_keys=%s trigger_slug=%s",
                payload.get("type"), list(meta), list(data), meta.get("trigger_slug", "N/A"))
    names = (meta.get("trigger_slug"), meta.get("triggerName"),
             data.get("trigger_name"), data.get("triggerName"), data.get("triggerSlug"), payload.get("type"))
    # The connected account says whose event it is; else what Composio wrote around the event.
    # ``data`` is never asked: it is the app's own content, where an ``entity_id`` means something else.
    account_id = meta.get("connected_account_id") or meta.get("connectionId")
    entity_id = (_entity_of_account(db, account_id)
                 or meta.get("entityId") or meta.get("entity_id") or payload.get("entity_id") or "")
    return TriggerEvent(
        trigger_name=next((name for name in names if name), ""),
        entity_id=entity_id,
        data=data,
        payload=payload,
        event_id=event_id,
    )


def _entity_of_account(db: Session, account_id: Optional[str]) -> str:
    """The Composio entity id of the workspace that holds a connected account; ``""`` when none does."""
    if not account_id:
        return ""
    found = (
        db.query(ComposioEntity.composio_entity_id)
        .join(ComposioConnection, ComposioConnection.entity_id == ComposioEntity.id)
        .filter(ComposioConnection.connection_id == account_id)
        .first()
    )
    if found is None:
        logger.warning("V3: no workspace holds connected_account_id=%s", account_id)
        return ""
    return found[0]


def _as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


# ---------------------------------------------------------------------------
# What runs for it
# ---------------------------------------------------------------------------


def request_for(event: TriggerEvent, db: Session) -> Union[RequestEnvelope, Unrouted]:
    """The request to hand the router for this event, or why there is none."""
    if event.trigger_name.startswith(JIRA_PREFIX):
        if event.entity_id:
            entity = db.query(ComposioEntity).filter(ComposioEntity.composio_entity_id == event.entity_id).first()
            if entity is not None:
                _maybe_enqueue_workflow_event(db, entity.workspace_id, event)
        return JiraTriggerIngestor().ingest(
            trigger_name=event.trigger_name, entity_id=event.entity_id, event_data=event.data, db=db,
        )
    return _subscribed_request(event, db)


def _maybe_enqueue_workflow_event(db: Session, workspace_id: UUID, event: TriggerEvent) -> None:
    """PRD-324 W3: additive outbox enqueue for subscribed ``by: event`` or ``wait_for_signal`` workflows."""
    if not editions.current().allows_autonomous_webhook_triggers:
        return
    try:
        from services.workflow_engine.event_bridge import SOURCE_COMPOSIO, WorkflowEvent, enqueue_event

        app_key = event.trigger_name.split("_", 1)[0].lower() if "_" in event.trigger_name else None
        raw_ck = event.data.get("correlation_key") or event.data.get("order_id") or event.data.get("id")
        corr = str(raw_ck).strip()[:200] if raw_ck is not None and str(raw_ck).strip() else None
        canonical = json.dumps({"trigger": event.trigger_name, "data": event.data}, sort_keys=True, default=str)
        fallback_did = f"{event.trigger_name}:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"
        did = event.event_id or str(event.payload.get("id") or fallback_did)
        with db.begin_nested():
            enqueue_event(db, WorkflowEvent(
                workspace_id=workspace_id,
                source=SOURCE_COMPOSIO,
                connection_key=app_key,
                event_type=event.trigger_name,
                delivery_id=str(did)[:255],
                correlation_key=corr,
                payload=event.data,
            ))
    except Exception:  # noqa: BLE001 — additive emitter must never break legacy Composio routing
        logger.debug("[event-bridge] failed to enqueue Composio event %s", event.trigger_name, exc_info=True)


def _subscribed_request(event: TriggerEvent, db: Session) -> Union[RequestEnvelope, Unrouted]:
    """The request for the agent or Playbook the event's workspace subscribed to this trigger."""
    entity = db.query(ComposioEntity).filter(ComposioEntity.composio_entity_id == event.entity_id).first()
    if not event.entity_id or entity is None:
        return Unrouted(NO_WORKSPACE, UNKNOWN_WORKSPACE)
    _maybe_enqueue_workflow_event(db, entity.workspace_id, event)
    subscription = subscription_row(db, entity.id, event.trigger_name)
    if subscription is None or not subscription.is_active:
        return Unrouted(entity.workspace_id, NOT_SUBSCRIBED)
    if _playbook_dropped_it(db, entity.workspace_id, subscription):
        return Unrouted(entity.workspace_id, NO_LONGER_STARTS)
    if subscription.agent_id is None and subscription.workflow_id is None:
        return Unrouted(entity.workspace_id, RUNS_NOTHING)
    refused = routing_target_error(db, entity.workspace_id, subscription.agent_id, subscription.workflow_id)
    if refused:
        return Unrouted(entity.workspace_id, refused)
    if not editions.current().allows_autonomous_webhook_triggers:
        return Unrouted(entity.workspace_id, NEVER_STARTS_WORK)
    return RequestEnvelope(
        source=ChannelSource.WEBHOOK,
        content=_event_text(subscription.trigger_name, event.data),
        raw_payload=event.data,
        user=RequestUser(auth_type="system"),
        workspace_id=entity.workspace_id,
        metadata={"trigger_name": subscription.trigger_name, "event_id": event.event_id},
        override_agent_id=subscription.agent_id,
        override_workflow_id=subscription.workflow_id,
    )


def _playbook_dropped_it(db: Session, workspace_id: UUID, subscription: TriggerSubscription) -> bool:
    """Whether the subscribed Playbook used to name this trigger in its schedule and now starts another way.

    The Playbook editor changes the schedule's ``type`` and leaves the old trigger's settings beside
    it, and the subscription can still be active. A Playbook subscribed through the trigger routes
    never named the trigger in its schedule, so it goes on starting whatever its schedule says."""
    if subscription.agent_id is not None or subscription.workflow_id is None:
        return False
    schedule = _as_dict(
        db.query(WorkflowTemplate.schedule_config)
        .filter(WorkflowTemplate.id == subscription.workflow_id, WorkflowTemplate.workspace_id == workspace_id)
        .scalar()
    )
    named = _as_dict(schedule.get("trigger_config"))
    if schedule.get("type") == "trigger" or named.get("source") != "composio":
        return False
    name = named.get("trigger_name") or named.get("trigger") or ""
    return str(name).upper() == subscription.trigger_name.upper()


def _event_text(trigger_name: str, data: Dict[str, Any]) -> str:
    """The event as the agent or Playbook reads it. Someone outside wrote what is in it (a mail,
    a comment), so it is fenced as an app action's answer is."""
    told = fence_external_tool_output(
        json.dumps(data, ensure_ascii=False, indent=2, default=str),
        source="composio", tool_name=trigger_name, max_chars=DEFAULT_MAX_CHARS,
    )
    return f"The trigger {trigger_name} fired. The event it sent:\n\n{told}"


# ---------------------------------------------------------------------------
# What nothing ran for
# ---------------------------------------------------------------------------


def keep_unrouted(db: Session, event: TriggerEvent, unrouted: Unrouted) -> bool:
    """Store an event nothing ran for; False, logged, when it could not be stored."""
    try:
        db.add(UnroutedEvent(
            workspace_id=unrouted.workspace_id,
            source=event.trigger_name[:SOURCE_CHARS],
            content=str(event.data)[:STORED_CONTENT_CHARS],
            raw_payload=event.payload,
            reason=unrouted.reason[:REASON_CHARS],
        ))
        db.commit()
    except SQLAlchemyError:
        logger.exception("Failed to store an unrouted %s event", event.trigger_name)
        db.rollback()
        return False
    return True
