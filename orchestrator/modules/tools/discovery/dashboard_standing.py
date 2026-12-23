"""PRD-300 §5.9 (the owner's decision of 15 Dec 2026): who a dashboard tool's call is made by.

Until then a dashboard was a person's: every tool was judged on the person driving the turn, and a call made for
nobody was refused. Now three callers may build one, and the server alone says which a call is:

* **A person**, as before: their own role, read fresh (``handlers_dashboards.driving_caller``). A run that carries a
  person (a ticket someone confirmed in a room) is judged on that person, never as its agent.
* **A server key**, on its own turn (``core.security.surface.server_key_turn``). Its scope has already decided what it
  may call: ``dashboards:read`` what reads, ``dashboards:write`` what makes and changes.
* **An agent on work of the workspace's own**: a board ticket (by the API runtime or a Claude Code session), a
  schedule, a Mission or a Playbook. ``unattended_run`` reads that from marks only the server writes. It is a list of
  what is allowed, never "nobody drives this": a widget visitor's turn, a channel's message, a webhook, a check-in and
  a room's turn carry none of them, so none of them can make a dashboard.

A key and an agent have a manager's standing with the dashboards services (``services.dashboards.makers``), are named
on what they make, see the outline of a feed's answer and never a value, and decide no approval. Since 23 Dec 2026
an agent uses that standing only on work someone who could use it asked for: on anyone else's, its reads, trials,
drafts, listings and refreshes are refused (``refused_to_the_agent``), and what saves asks a person, as below.

**What goes live on the call** (``LIVE_ON_THE_CALL``). In a chat, a save is an owner's or admin's own instruction to
Auto, which runs it with no card (``platform_executor._human_directed_admin``); anyone else's is refused. From a key
it is stored at once. Since 23 Dec 2026 an agent's save, change of title or audience, restore and small change
(``CHANGE``) on any work (a ticket, a Playbook, a Mission, a schedule, a session's task) always waits for a person's
yes on a card, whoever filed or started the work and whatever the autonomy setting (``an_agents_save_asks``), so
filing or wording work never gives anyone a save their own role or scope does not. Where the edition asks for
approval the version still waits for a manager, as every version there does. Deleting waits for a person whoever
asks.

``maker_for_the_call`` is the executor's strip-then-inject: ``MAKER_PARAM`` is taken from every call's parameters and
put back by the server for the dashboard tools alone. Since 23 Dec 2026 so is ``MAKER_WORK``, what an agent's save is
made on, from which ``caller_of_maker`` names the people answerable for it (``dashboard_answerable``); a key's are the
person who made it.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from core.security.driving_user import driver_is_workspace_admin
from core.security.room_turn import in_a_room_turn
from core.security.surface import keyed_turn, server_key_principal, server_key_turn
from modules.tools.discovery.admin_refusals import admin_refusal
from modules.tools.discovery.dashboard_run_asker import SCHEDULED_TASK, asked_by_a_manager
from modules.tools.discovery.record_tool_agent import context_agent

SAVE, UPDATE = "platform_save_dashboard", "platform_update_dashboard"
RESTORE, DELETE = "platform_restore_dashboard_version", "platform_delete_dashboard"
CHANGE = "platform_change_dashboard"
MAKER_ACTIONS = frozenset({
    "platform_list_dashboard_sources", "platform_try_dashboard_feed", "platform_read_dashboard",
    "platform_read_dashboard_history", "platform_draft_dashboard", "platform_compose_dashboard", CHANGE,
    "platform_refresh_dashboard", SAVE, UPDATE, RESTORE, DELETE,
})
# In a person's chat these ask for a yes; from a key they are stored on the call, and an agent's wait for a card
# (``an_agents_save_asks``). A key's are also on ``core.security.server_key_route_actions.LIVE_ON_A_KEYS_CALL`` (a test holds the two equal).
LIVE_ON_THE_CALL = frozenset({SAVE, UPDATE, RESTORE})
ASKS_A_PERSON = LIVE_ON_THE_CALL | {DELETE}

NOT_ASKED_BY_A_MANAGER = ("This agent is on work that no workspace owner or admin asked for, so it can't read, try, "
                          "draft or refresh dashboards on it. An owner or admin can file the ticket or start the "
                          "work, or do this themselves on the Dashboards page.")

MAKER_PARAM = "_dashboard_maker"
KIND, IDENT = "kind", "id"
AGENT, KEY = "agent", "api_key"  # services.dashboards.makers.MAKER_AGENT and MAKER_KEY

TICKET, SCHEDULE, MISSION, PLAYBOOK = "ticket", "schedule", "mission", "playbook"
RUNS = frozenset({TICKET, SCHEDULE, MISSION, PLAYBOOK})
# The server's marks: a board ticket's run, a Claude Code session's ticket, a Playbook's run.
RUN_MARKS = (("board_task_id", TICKET), ("session_task_id", TICKET), ("playbook_execution_id", PLAYBOOK))
# The mark itself: a schedule's run is held under it (``for_its_schedule``), and a card keeps it so that the call a
# person approves runs as the agent that asked (``tool_grants``).
RUN_KEY = "unattended_run"
SCHEDULED_RUN: Mapping[str, str] = {RUN_KEY: SCHEDULE}
PERSON_KEYS = ("driving_user_id", "user_id", "conversation_id", "system_role")


def _run_named(context: Mapping[str, Any]) -> Optional[str]:
    """The kind of run ``context`` is marked with, or None."""
    if context.get(RUN_KEY) in RUNS:
        return context[RUN_KEY]
    marked = next((run for key, run in RUN_MARKS if context.get(key)), None)
    field = context.get("field_context")
    return marked or (MISSION if isinstance(field, Mapping) and field.get("run_id") else None)


def for_its_schedule(run: Callable[..., Any], task_id: Optional[int] = None) -> Callable[..., Any]:
    """``run`` (an agent's scheduled work) with its schedule's mark and its row's id held for its length, as a
    Playbook's step holds its run's. They reach the dashboard tools alone (``record_tool_agent``): no other gate reads
    them."""
    from modules.tools.execution.held_context import marks_its_schedule

    return marks_its_schedule({**SCHEDULED_RUN, SCHEDULED_TASK: task_id})(run)


def unattended_run(caller_context: Any) -> Optional[str]:
    """The kind of the workspace's own work an agent does on this call with no person driving it (module
    docstring); None on a key's turn, in a room, for a person, and for anything not marked."""
    if keyed_turn() or in_a_room_turn():
        return None
    if not isinstance(caller_context, Mapping) or any(caller_context.get(key) for key in PERSON_KEYS):
        return None
    return _run_named(caller_context)


def maker_behind(caller_context: Any) -> Optional[Dict[str, str]]:
    """``{"kind", "id"}`` of the key or the agent this call is made by; None when it is a person's, or nobody's. The
    agent is the one the server's context names (``record_tool_agent``), never a parameter."""
    if server_key_turn():
        principal = server_key_principal()
        return {KIND: KEY, IDENT: principal} if principal else None
    agent = context_agent(caller_context) if unattended_run(caller_context) is not None else None
    return {KIND: AGENT, IDENT: str(agent)} if agent is not None else None


def maker_for_the_call(action: str, params: Any, caller_context: Any) -> Any:
    """``params`` with the server's dashboard values alone: the change waiting on the person's screen
    (``dashboard_held_read``), and the key or agent the call is made by; a caller's own are taken away."""
    from modules.tools.discovery.dashboard_held_read import held_for_the_call

    from modules.tools.discovery.dashboard_answerable import MAKER_WORK, work_of_the_call

    params = held_for_the_call(action, params, caller_context)
    if not isinstance(params, dict):
        return params
    kept = {key: value for key, value in params.items() if key not in (MAKER_PARAM, MAKER_WORK)}
    maker = maker_behind(caller_context) if action in MAKER_ACTIONS else None
    if maker is None:
        return kept
    saves = maker[KIND] == AGENT and (action in LIVE_ON_THE_CALL or action == CHANGE)
    work = {MAKER_WORK: work_of_the_call(action, caller_context)} if saves else {}
    return {**kept, MAKER_PARAM: maker, **work}


def live_on_the_call(db: Session, workspace_id: UUID, action: Optional[str], caller_context: Any) -> bool:
    """Whether this call is stored with no card: a save, a small change, a change of title or audience, or an older
    version brought back, by a server key. An agent's never is (``an_agents_save_asks``)."""
    maker = maker_behind(caller_context) if action in LIVE_ON_THE_CALL or action == CHANGE else None
    return maker is not None and maker[KIND] == KEY


def an_agents_save_asks(action: Optional[str], caller_context: Any) -> bool:
    """Whether the call is an agent's save, change of title or audience, restore or small change: it waits for a
    person's yes on a card whatever the work and the autonomy setting. A person's small change hands a draft to their
    own screen and asks nobody."""
    saves = action in LIVE_ON_THE_CALL or action == CHANGE
    maker = maker_behind(caller_context) if saves else None
    return maker is not None and maker[KIND] == AGENT


def runs_on_the_click(action: Any) -> bool:
    """Whether a person's yes on this action's card runs the stored call at once, its ticket sent back to work only
    after (``api.approval_grants._resume_tool_call``): a dashboard save, change of title or audience, restore or
    small change, whose yes is single-use, so its agent need not make the same call again."""
    return action in LIVE_ON_THE_CALL or action == CHANGE


def refused_to_the_agent(db: Session, workspace_id: UUID, action: str, caller_context: Any) -> Optional[Dict[str, Any]]:
    """The refusal of an agent's read, trial, draft, listing or refresh on work nobody who may save a dashboard asked
    for (``dashboard_run_asker``): the agent has a manager's standing with the dashboards services, so the work's
    asker must have it too. A save, a change or a delete asks a person instead. None when the call goes on."""
    if action not in MAKER_ACTIONS or action in ASKS_A_PERSON or action == CHANGE:
        return None
    maker = maker_behind(caller_context)
    if maker is None or maker[KIND] != AGENT or asked_by_a_manager(db, workspace_id, caller_context):
        return None
    return {"success": False, "permission_denied": True, "required_role": "owner_or_admin",
            "error": NOT_ASKED_BY_A_MANAGER}


def out_of_the_agents_reach(db: Session, workspace_id: UUID, action: str, params: Any,
                            maker: Mapping[str, str]) -> Optional[Dict[str, Any]]:
    """The refusal of an agent's save, change or delete of a dashboard out of its reach (``agent_reach``: neither
    shown to the whole workspace nor made by it), the same sentence as for one not there; None otherwise. A call that
    names no dashboard of the workspace is left to the card's own check (``dashboard_key_writes.card_targets``)."""
    dashboard_id = params.get("dashboard_id") if isinstance(params, Mapping) else None
    if maker[KIND] != AGENT or action not in ASKS_A_PERSON | {CHANGE} or dashboard_id is None:
        return None
    from services.dashboards.access import NO_DASHBOARD, dashboard_row
    from services.dashboards.agent_reach import within_reach
    from services.dashboards.makers import MAKER_AGENT, Maker, maker_caller

    dashboard = dashboard_row(db, workspace_id, dashboard_id)
    if dashboard is None or within_reach(db, maker_caller(workspace_id, Maker(MAKER_AGENT, maker[IDENT])), dashboard):
        return None
    return {"success": False, "error": NO_DASHBOARD}


def refused_before_a_card(db: Session, workspace_id: UUID, action: str, caller_context: Any,
                          params: Any = None) -> Optional[Dict[str, Any]]:
    """The refusal of a save or a delete asked for by a person who is not an owner or admin, or by nobody: they could
    not make it, so nobody is asked about it; and an agent's call that ``refused_to_the_agent`` refuses, or that
    names a dashboard out of its reach (``out_of_the_agents_reach``, with the call's ``params``). None when the call
    goes on."""
    if action not in MAKER_ACTIONS:
        return None
    maker = maker_behind(caller_context)
    if maker is not None:
        refused = refused_to_the_agent(db, workspace_id, action, caller_context)
        return refused if refused is not None else out_of_the_agents_reach(db, workspace_id, action, params, maker)
    if action not in ASKS_A_PERSON:
        return None
    if driver_is_workspace_admin(db, workspace_id, caller_context):
        return None
    return {"success": False, "permission_denied": True, "required_role": "owner_or_admin",
            "error": admin_refusal(action)}


def is_dashboard_card(db: Session, workspace_id: Any, grant_id: int) -> bool:
    """Whether the grant is the card of a dashboard's save, change or delete. Its yes runs the call with a manager's
    standing, so an owner or admin gives it (``core.auth.workspace_admin.require_grant_answerer``)."""
    from core.models.approval_grants import ApprovalGrant

    if workspace_id is None:
        return False
    row = (db.query(ApprovalGrant.tool_name)
           .filter(ApprovalGrant.id == grant_id, ApprovalGrant.workspace_id == workspace_id).first())
    return row is not None and row[0] in ASKS_A_PERSON | {CHANGE}


def caller_of_maker(db: Session, workspace_id: UUID, maker: Mapping[str, Any], work: Any = None) -> Any:
    """The dashboards services' caller for the server's ``MAKER_PARAM``, its name read from its row, and the people
    answerable for what it saves: a key's maker, or, for an agent's save, everyone behind ``work`` (the server's
    ``MAKER_WORK``; nobody when it has none, so nothing it saves is approved)."""
    from core.models.core import Agent
    from modules.tools.discovery.dashboard_answerable import accountable_for_the_work
    from modules.tools.execution.key_asks import the_asking_key
    from services.dashboards.answerable import minter_of
    from services.dashboards.makers import MAKER_AGENT, MAKER_KEY, Maker, maker_caller

    if maker[KIND] == KEY:
        asker = the_asking_key(db, workspace_id)
        return maker_caller(workspace_id, Maker(MAKER_KEY, maker[IDENT], asker.name if asker is not None else None,
                                                accountable=(minter_of(db, workspace_id, maker[IDENT]),)))
    row = db.query(Agent.name).filter(Agent.id == int(maker[IDENT]), Agent.workspace_id == workspace_id).first()
    accountable = accountable_for_the_work(db, workspace_id, work) if work is not None else ()
    return maker_caller(workspace_id, Maker(MAKER_AGENT, maker[IDENT], row[0] if row is not None else None,
                                            accountable=accountable))


__all__ = [
    "ASKS_A_PERSON", "CHANGE", "DELETE", "LIVE_ON_THE_CALL", "MAKER_ACTIONS", "MAKER_PARAM", "NOT_ASKED_BY_A_MANAGER",
    "RESTORE", "RUN_KEY", "SAVE", "SCHEDULED_RUN", "UPDATE", "an_agents_save_asks", "caller_of_maker",
    "for_its_schedule", "is_dashboard_card", "live_on_the_call", "maker_behind", "maker_for_the_call",
    "out_of_the_agents_reach", "refused_before_a_card", "refused_to_the_agent", "runs_on_the_click", "unattended_run",
]
