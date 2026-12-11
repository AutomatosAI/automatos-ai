"""platform_create_task on a server key's turn files the ticket ``POST /api/v1/tasks`` files (PRD-299 wave 2).

A key holding tasks:write already files tickets through the board's REST route (PRD-274). A ticket it
files over MCP comes out the same: the call's fields become the route's body, the route's own
``new_ticket_columns`` checks them, and its ``file_ticket`` files the ticket. So, as on REST:

- it is filed by the key: ``created_by_type`` is ``API_KEY_FILER`` and ``created_by_id`` the key's
  principal (``sdk:<key id>``), and a module's key tags it ``module:<id>``; the key's per-minute
  requests are counted at the route, and the tokens its ticket's run spends count against the key
  (``services.key_limits``);
- it gets no operator's consent: a key is not the operator, so its assigned ticket meets the
  workspace's approval policy like any ticket nobody instructed (``file_ticket``);
- its agent is one of the workspace's that its module has not paused, its due time follows its
  priority, and it starts in the Inbox, in Assigned with its agent, or in Review when it carries an
  action for a person to approve; a finished column and a kind of ticket only the platform files are
  refused (``new_ticket_columns``);
- the dispatch it starts runs as the workspace's own (``as_the_workspaces_own``);
- the answer is the route's: the ticket as the board lists it, with its number, and what the agent's
  sessions cannot call. One column is left out, ``result``: the wire reads a top-level ``result`` as the
  whole answer (``services.session_tools_rpc.render_result``), and a ticket just filed has none.

The tool's own fields map onto the body: an agent by id is the route's ``assigned_agent_id``, and an
agent by name the one active agent of that name; ``parent_task_id`` is a ticket of the key's own
workspace, by its number; ``approval_action`` is the planning data the route reads. What the route
does not take, and what stands for a person's consent (W2), is refused in a plain sentence and
nothing is filed: ``auto_approve`` (a key's call approves nothing), ``sla_deadline`` (the route
sets the due time from the priority), and a tag only the module host gives (``module:<id>``,
``module-install``, ``key_ticket_fields.host_tag_in``). A ticket a module's key files still carries its
module's own tag: the route adds it.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

KEY_PREFIX = "sdk:"
SERVICE_ROLE = "service"
AUTO_APPROVE, SLA_DEADLINE = "auto_approve", "sla_deadline"
AGENT_ID, AGENT_NAME = "agent_id", "assigned_agent_name"
PARENT = "parent_task_id"
# The call's fields the route takes as they are.
AS_GIVEN = ("title", "description", "priority", "tags", "status")

NO_APPROVAL = ("A key's call is no approval, so auto_approve is not taken: a card that asks for an approval waits "
               "for a person. Nothing was filed.")
DUE_BY_PRIORITY = ("A key's ticket is due by its priority, as on POST /api/v1/tasks, so sla_deadline is not taken. "
                   "Nothing was filed.")
NOT_THIS_KEY = "This key could not be read in its workspace, so nothing was filed."
# The ticket's column the answer leaves out (see the module): the wire would read it as the whole answer.
RESULT_COLUMN = "result"


async def file_as_the_key(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_create_task on a server key's turn: the ticket ``POST /api/v1/tasks`` files (see the module)."""
    from fastapi import HTTPException

    from api.board_task_create import created_ticket_answer, file_ticket, new_ticket_columns
    from core.security.surface import as_the_workspaces_own
    from services.session_capability_gaps import card_assignment_warning

    params = params or {}
    body, refusal = _the_routes_body(db, workspace_id, params)
    ctx, unread = _the_keys_context(db, workspace_id) if body is not None else (None, None)
    if refusal or unread:
        return {"success": False, "error": refusal or unread}
    try:
        columns = new_ticket_columns(db, workspace_id, body)
    except HTTPException as refused:
        return {"success": False, "error": str(refused.detail)}
    with as_the_workspaces_own():  # the dispatch it starts is the workspace's own (PRD-299 section 5.4)
        task = file_ticket(db, ctx, columns)
    ticket = {name: value for name, value in created_ticket_answer(db, task).items() if name != RESULT_COLUMN}
    return {"success": True, "task_id": task.id, **ticket, **card_assignment_warning(db, task)}


def _the_routes_body(db: Session, workspace_id: Any,
                     params: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """The body ``POST /api/v1/tasks`` would be sent for this call, or why the call files nothing."""
    from api.board_tasks import board_review_mode
    from modules.tools.discovery.key_ticket_fields import NOTHING_FILED, host_tag_refusal

    if params.get(AUTO_APPROVE):
        return None, NO_APPROVAL
    if params.get(SLA_DEADLINE) not in (None, ""):
        return None, DUE_BY_PRIORITY
    reserved = host_tag_refusal(params.get("tags"), NOTHING_FILED)
    if reserved:
        return None, reserved
    agent_id, refusal = _agent_of(db, workspace_id, params)
    parent_id, unknown = _parent_of(db, workspace_id, params.get(PARENT))
    if refusal or unknown:
        return None, refusal or unknown
    mode = params.get("review_mode")
    body = {name: params[name] for name in AS_GIVEN if params.get(name) is not None}
    body.update({key: value for key, value in (
        ("review_mode", board_review_mode(mode) or mode), ("assigned_agent_id", agent_id), (PARENT, parent_id),
        ("planning_data", {"approval_action": params["approval_action"]} if params.get("approval_action") else None),
    ) if value is not None})
    return body, None


def _agent_of(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Tuple[Optional[int], Optional[str]]:
    """The agent's id the route is given: an ``agent_id`` as said (the route checks it is the workspace's and not
    paused), or the one active agent a name names; (None, None) for no agent; (None, why) when it names none."""
    from modules.tools.discovery.agent_refs import NOT_AN_ID, NOT_FOUND, agent_id_said, resolve_active_agent

    said = params.get(AGENT_ID)
    if said not in (None, ""):
        number = agent_id_said(said)
        return (number, None) if number is not None else (None, NOT_AN_ID.format(said=said))
    name = params.get(AGENT_NAME)
    if name in (None, ""):
        return None, None
    agent, refusal = resolve_active_agent(db, workspace_id, str(name))
    if refusal:
        return None, str(refusal)
    return (agent.id, None) if agent is not None else (None, NOT_FOUND.format(said=name))


def _parent_of(db: Session, workspace_id: Any, ref: Any) -> Tuple[Optional[int], Optional[str]]:
    """The parent ticket's id in this workspace, by its number, read as the key's other ticket calls read a
    card (``key_ticket_refs.card_named``); (None, None) for none; (None, why) when the reference names no
    ticket here (another workspace's answers as one that does not exist)."""
    from modules.tools.discovery.key_ticket_refs import card_named

    card, why = card_named(db, workspace_id, ref)
    return (card.id, None) if card is not None else (None, why)


def _the_keys_context(db: Session, workspace_id: Any) -> Tuple[Any, Optional[str]]:
    """The request context the route builds for this key (``core.auth.hybrid._resolve_sdk_key_context``): its
    principal, its id and its module; or why the key cannot be read in this workspace."""
    from core.auth.dependencies import RequestContext, UserContext
    from core.auth.server_key_gate import SDK_KEY_AUTH_TYPE
    from core.models.sdk_api_keys import SdkApiKey
    from core.security.surface import server_key_principal

    principal = server_key_principal() or ""
    try:
        key_id = UUID(principal[len(KEY_PREFIX):]) if principal.startswith(KEY_PREFIX) else None
    except ValueError:
        key_id = None
    row = (db.query(SdkApiKey.module_id).filter(SdkApiKey.id == key_id, SdkApiKey.workspace_id == workspace_id)
           .first() if key_id is not None else None)
    if row is None:
        return None, NOT_THIS_KEY
    user = UserContext(id=principal, system_role=SERVICE_ROLE)
    return RequestContext(workspace_id=workspace_id, user=user, auth_type=SDK_KEY_AUTH_TYPE, api_key_id=str(key_id),
                          module_id=row[0]), None


__all__ = ["DUE_BY_PRIORITY", "NOT_THIS_KEY", "NO_APPROVAL", "file_as_the_key"]
