"""What switches off when a Playbook's schedule leaves its Composio trigger.

A Playbook on a Composio trigger holds an active subscription (``TriggerSubscription``),
and the event routing starts whatever Playbook an active subscription names, without
reading its schedule. So a Playbook moved to manual, to a timer or to its own webhook
address went on running at every event of the trigger it had left.

Only the trigger the replaced schedule named is switched off, and only when the new
schedule is not a Composio trigger at all: a subscription made for the Playbook by the
trigger routes was never the schedule's and stays, and an old trigger stays while a new
one could not be registered.

Two steps, so a save that fails leaves the trigger working: the row changes in the
caller's transaction, and Composio is asked to remove its instance after the commit.
"""
from __future__ import annotations

import logging
from typing import Any, List, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from core.models.composio import TriggerSubscription

logger = logging.getLogger(__name__)

TRIGGER_TYPE = "trigger"
COMPOSIO_SOURCE = "composio"


def _composio_trigger(schedule_config: Any) -> Optional[dict]:
    """The trigger part of a schedule that runs on a Composio trigger, else None."""
    if not isinstance(schedule_config, dict) or schedule_config.get("type") != TRIGGER_TYPE:
        return None
    trigger = schedule_config.get("trigger_config")
    return trigger if isinstance(trigger, dict) and trigger.get("source") == COMPOSIO_SOURCE else None


def switch_off_left_trigger(db: Session, playbook_id: int, before: Any, after: Any) -> List[str]:
    """Switch off the Playbook's subscription for the Composio trigger ``before`` ran on, when
    ``after`` runs on none. Returns the instance ids to remove at Composio once the caller has
    committed (``remove_at_composio``); empty when the schedule left no trigger."""
    left = _composio_trigger(before)
    if left is None or _composio_trigger(after) is not None:
        return []
    name = left.get("trigger_name") or left.get("trigger")
    if not name:
        return []
    active = db.query(TriggerSubscription).filter(
        TriggerSubscription.workflow_id == playbook_id,
        func.upper(TriggerSubscription.trigger_name) == str(name).upper(),
        TriggerSubscription.is_active.is_(True),
    ).all()
    for subscription in active:
        subscription.is_active = False
        logger.info("[trigger_auto] Playbook %s left trigger %s: subscription %s is off",
                    playbook_id, name, subscription.id)
    return [s.composio_subscription_id for s in active if s.composio_subscription_id]


def remove_at_composio(instance_ids: List[str]) -> None:
    """Best effort: ask Composio to stop sending the events of these trigger instances. A failure
    is logged and never raised: the subscription is off here, so it starts nothing."""
    if not instance_ids:
        return
    from core.composio.client import get_composio_client

    try:
        client = get_composio_client()
        kept = [instance_id for instance_id in instance_ids if not client.unsubscribe_trigger(instance_id)]
    except Exception:
        logger.exception("[trigger_auto] Composio could not be asked to remove trigger instances %s", instance_ids)
        return
    if kept:
        logger.warning("[trigger_auto] Composio did not remove trigger instances %s", kept)


__all__ = ["remove_at_composio", "switch_off_left_trigger"]
