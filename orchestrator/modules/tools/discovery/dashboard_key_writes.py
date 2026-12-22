"""PRD-300 (15 Dec 2026): what is asked about a dashboard's delete, and what is never asked about.

Deleting a dashboard takes its versions and its feeds' stored values with it, so a server key's call and an agent's
each wait for a person. Before anybody is asked about a key's call it is put to ``key_rule``
(``modules.tools.execution.key_pre_ask``): a dashboard that is not one of the key's workspace is answered in the
service's own sentence, and nobody is asked.

``card_targets`` names the dashboard by its title on the card of any call that asks (``route_action_cards``). A call
that names no dashboard of the workspace is missing its target, so no card is raised for it.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Tuple

from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.dashboard_standing import ASKS_A_PERSON

logger = logging.getLogger(__name__)

Targets = Tuple[List[Any], List[Any]]
DASHBOARD_ID, DASHBOARD = "dashboard_id", "dashboard"
COULD_NOT_CHECK = "This call could not be checked, so nothing was asked or changed. Try again."


def named(db: Any, workspace_id: Any, dashboard_id: Any) -> Tuple[Any, Optional[str]]:
    """``(the dashboard, None)``, or ``(None, why)`` when the id names no dashboard of the workspace."""
    from services.dashboards.access import find_dashboard
    from services.module_host.module_pages import PageCaller, PageProblem

    try:
        return find_dashboard(db, PageCaller(workspace_id=workspace_id, user_id=None, role=None), dashboard_id), None
    except PageProblem as problem:
        return None, problem.message


async def key_rule(db: Any, workspace_id: Any, _action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule a key's delete is put to before anybody is asked: None when it may be asked about, else the refusal
    that is the call's answer. Fails closed."""
    try:
        _, why = await run_in_threadpool(named, db, workspace_id, (params or {}).get(DASHBOARD_ID))
    except Exception:  # noqa: BLE001 — logged; a call that cannot be checked asks nobody
        logger.exception("[dashboards] could not check a key's delete")
        why = COULD_NOT_CHECK
    return {"success": False, "error": why} if why is not None else None


def card_targets(db: Any, workspace_id: Any, params: Any, action: Optional[str]) -> Targets:
    """``(found, missing)`` for the card of a dashboard's delete, save, change of title or audience, or older version
    brought back: the dashboard by its title. Nothing for any other action, or for a save that makes a new one."""
    from modules.tools.execution.subject_targets import Target

    wanted = params.get(DASHBOARD_ID) if isinstance(params, Mapping) else None
    if action not in ASKS_A_PERSON or (wanted is None and action == "platform_save_dashboard"):
        return [], []
    dashboard, why = named(db, workspace_id, wanted)
    if dashboard is None:
        return [], [Target(DASHBOARD_ID, wanted, DASHBOARD, why=why)]
    return [Target(DASHBOARD_ID, str(dashboard.id), DASHBOARD, str(dashboard.title))], []


__all__ = ["COULD_NOT_CHECK", "card_targets", "key_rule", "named"]
