"""Whether a Playbook's timer runs, in one answer (PRD-319 US-105).

The list, the details and the Calendar all read it, so they agree with each other and with the scheduler. A timer is
asked about in this order, and only the first answer is shown:

- ``off``: switched off (``playbook_scheduler.is_live_cron``);
- ``held``: the last runs all failed, so the scheduler no longer starts it (``playbook_breaker``);
- ``unpaid``: nothing can pay for background work (``services.credits.routing.background_allowed``);
- ``on``.

Nothing is stored: the state is worked out from the runs and the balance each time it is read.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from config import config
from services.playbook_breaker import open_breakers
from services.playbook_scheduler import is_live_cron
from services.unpaid_work_notice import OWN_KEY_WAY_OUT

logger = logging.getLogger(__name__)

ON, OFF, HELD, UNPAID = "on", "off", "held", "unpaid"
UNPAID_NOTE = "Unpaid: scheduled work is not running."


def schedule_state(schedule_config: Any, *, held: bool, paid: bool) -> str:
    """The one state of a timer, given whether its breaker is open and whether background work is paid for."""
    if not is_live_cron(schedule_config):
        return OFF
    if held:
        return HELD
    return ON if paid else UNPAID


def held_note(threshold: int) -> str:
    """Why a held timer does not run, and what starts it again."""
    failed = "the last run failed" if threshold == 1 else f"the last {threshold} runs failed"
    return f"Held: {failed}. Run it now; if it works, the timer starts again."


def unpaid_note() -> str:
    """Why an unpaid timer does not run, with the way out where this install reads a workspace's own key."""
    from core.llm.key_resolver import own_keys_readable

    return f"{UNPAID_NOTE} {OWN_KEY_WAY_OUT}" if own_keys_readable() else UNPAID_NOTE


def schedule_states(db: Any, workspace_id: Any, playbooks: Sequence[Any]) -> Dict[int, str]:
    """The state of each of the workspace's ``playbooks`` that has a timer, by id. Their runs are read once."""
    timers = {p.id: p.schedule_config for p in playbooks if _has_timer(p.schedule_config)}
    live = [playbook_id for playbook_id, sc in timers.items() if is_live_cron(sc)]
    held = open_breakers(db, live)
    paid = len(held) == len(live) or _paid_for(db, workspace_id)
    return {playbook_id: schedule_state(sc, held=playbook_id in held, paid=paid) for playbook_id, sc in timers.items()}


def with_schedule_state(db: Any, workspace_id: Any, playbooks: Sequence[Any]) -> List[Dict[str, Any]]:
    """Each Playbook as the API returns it, with ``schedule_state`` and ``schedule_note`` (None without a timer)."""
    states = schedule_states(db, workspace_id, playbooks)
    return [{**p.to_dict(), **_shown(states.get(p.id))} for p in playbooks]


def timers_to_show(db: Any, workspace_id: Any, playbooks: Sequence[Any]) -> List[Tuple[Any, Dict, Dict[str, Any]]]:
    """``(playbook, schedule_config, state fields)`` for each timer the Calendar lists: every one that is not off."""
    states = schedule_states(db, workspace_id, playbooks)
    return [(p, p.schedule_config, _shown(states[p.id])) for p in playbooks if states.get(p.id) not in (None, OFF)]


def _has_timer(schedule_config: Any) -> bool:
    sc = schedule_config if isinstance(schedule_config, dict) else {}
    return sc.get("type") == "cron" and bool(sc.get("cron_expression"))


def _paid_for(db: Any, workspace_id: Any) -> bool:
    from services.credits.routing import background_allowed

    try:
        with db.begin_nested():  # a refused statement is taken back alone, and the page goes on reading
            return background_allowed(db, workspace_id)
    except Exception:  # noqa: BLE001 — as the timers do: a check that fails does not stop the work
        logger.warning("[schedule-state] credit check failed for workspace %s", workspace_id, exc_info=True)
        return True


def _shown(state: Optional[str]) -> Dict[str, Any]:
    note = None
    if state == HELD:
        note = held_note(config.PLAYBOOK_BREAKER_THRESHOLD)
    elif state == UNPAID:
        note = unpaid_note()
    return {"schedule_state": state, "schedule_note": note}
