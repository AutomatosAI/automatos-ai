"""PRD-297 Wave 4 (§5.7, US-401): handing a board ticket to an agent from a room.

Allows ``platform_create_task`` in a live room turn to propose a ticket assigned to an agent on five conditions:

1. **Active room member.** The target agent must be an active member of this room (``is_active_agent`` and
   ``eligibility.check_agent``); otherwise refused in one sentence saying to add it to the room first.
2. **Confirmed on a card in the room.** ``room_ticket_asks`` (hooked in ``confirmation_gate``) raises a single-use
   approval card naming the ticket, the agent and what it is asked to do. Neither full autonomy nor any words in
   the chat skip the card, and only the room's asker may answer it (``services.rooms.approvals``).
3. **Runs with the confirming person's permissions.** ``task_caller_context`` builds the server-side
   ``caller_context`` carried through ``services.board_dispatcher`` -> ``api.board_tasks._launch_task_execution`` ->
   ``AgentFactory.execute_with_prompt`` so every tool call runs as that person (read fresh) and never inherits
   full autonomy or another member's role.
4. **Records its source and confirmer.** ``source_type='room'``, ``source_id=<room_id>``, and
   ``planning_data['room_handoff']`` storing ``room_id``, ``confirmed_by_user_id``, ``confirmed_by_system_role``,
   and ``confirmed_via_grant_id``.
5. **The room hears back.** ``notify_room_of_ticket_state`` posts one short line to the room as the assigned agent
   through ``services.rooms.background.post_into_room`` when the run ends or pauses for an approval; if the agent
   was removed from the room meanwhile, nothing is posted and the ticket still records how it ended.

Bounded by ``config.ROOM_MAX_TICKETS_PER_TURN`` (5) and ``config.ROOM_MAX_OPEN_TICKETS`` (20), and never allowed
in a room's later run.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional, Tuple

from sqlalchemy.orm import Session

from config import config
from core.security.room_turn import RoomTurn, current_room_turn, room_turn
from modules.tools.discovery.module_record_turns import CountKey, TurnWrites

logger = logging.getLogger(__name__)

CREATE_ACTION = "platform_create_task"
ROOM_HANDOFF_KEY = "room_handoff"
ROOM_HANDOFF_CONTEXT_KEY = "room_handoff_room_id"
GRANT_PARAM = "_room_handoff_grant_id"
SUPER_ADMIN_PARAM = "_room_handoff_super_admin"
OPEN_TICKET_STATUSES = ("inbox", "assigned", "in_progress", "blocked", "review")

NOT_IN_ROOM = (
    "Agent '{agent}' is not a member of this room. Add it to the room first before handing it a ticket."
)
AGENT_UNAVAILABLE = (
    "Agent '{agent}' cannot take a ticket right now ({reason})."
)
AGENT_NOT_FOUND = "No active agent named {ref!r} was found in this workspace."
CANNOT_RUN_AGENTS = (
    "You do not have permission to assign a ticket to an agent in this workspace (requires 'agents:execute')."
)
OPEN_CAP_REACHED = (
    "This room already has {limit} open tickets handed to agents, the most allowed at once. "
    "Close or finish some before handing on another."
)
TURN_CAP_REACHED = (
    "This turn has already handed {limit} tickets to agents, the most allowed in one turn."
)
CONFIRM_PROMPT = (
    "**Confirm ticket for {agent}**\n\n"
    "- **Ticket:** {title}\n"
    "- **Agent:** {agent}\n"
    "- **Task:** {description}\n\n"
    "Approve to assign this ticket to {agent} using your permissions."
)
CARD_REQUIRED = (
    "Waiting for confirmation in the room to hand '{title}' to {agent}. Nothing was assigned yet."
)
MISSING_CONFIRMATION = (
    "A ticket for an agent from a room must be confirmed on its approval card first; nothing was assigned."
)

_HANDED_PER_TURN = TurnWrites()


def is_room_handoff_context(caller_context: Any) -> bool:
    """Whether ``caller_context`` belongs to a background run of a room-confirmed ticket."""
    return isinstance(caller_context, Mapping) and bool(caller_context.get(ROOM_HANDOFF_CONTEXT_KEY))


def has_assignee_param(params: Any) -> bool:
    """Whether ``params`` asks to hand the ticket to an agent (``agent_id`` or ``assigned_agent_name``)."""
    if not isinstance(params, Mapping):
        return False
    return params.get("agent_id") is not None or params.get("assigned_agent_name") is not None


def valid_assignee_shape(params: Any) -> bool:
    """Whether given assignee parameter(s) are non-empty / positive (rejects '', '  ', 0, False)."""
    if not isinstance(params, Mapping):
        return False
    raw_id = params.get("agent_id")
    if raw_id is not None:
        if isinstance(raw_id, bool):
            return False
        try:
            if int(raw_id) <= 0:
                return False
        except (TypeError, ValueError):
            return False
    raw_name = params.get("assigned_agent_name")
    if raw_name is not None:
        if not isinstance(raw_name, str) or not raw_name.strip():
            return False
    return has_assignee_param(params)


def _resolve_target_agent(db: Session, workspace_id: Any, params: Mapping[str, Any]) -> Tuple[Any, Optional[str]]:
    """Find the active agent named by ``agent_id`` or ``assigned_agent_name`` in ``workspace_id``."""
    from core.models.core import Agent
    from modules.tools.discovery.agent_refs import resolve_active_agent

    raw_id = params.get("agent_id")
    if raw_id is not None and not isinstance(raw_id, bool):
        try:
            aid = int(raw_id)
        except (TypeError, ValueError):
            return None, AGENT_NOT_FOUND.format(ref=raw_id)
        agent = (
            db.query(Agent)
            .filter(Agent.id == aid, Agent.workspace_id == workspace_id, Agent.status == "active")
            .first()
        )
        return (agent, None) if agent is not None else (None, AGENT_NOT_FOUND.format(ref=aid))

    name = str(params.get("assigned_agent_name") or "").strip()
    agent, err = resolve_active_agent(db, workspace_id, name)
    if err:
        return None, err
    if agent is None:
        return None, AGENT_NOT_FOUND.format(ref=name)
    return agent, None


def resolve_room_assignee(
    db: Session, workspace_id: Any, room_id: str, params: Mapping[str, Any],
) -> Tuple[Any, Optional[str]]:
    """Verify the target agent is an active member of ``room_id`` and eligible to run."""
    from services.rooms.eligibility import JoinRefused, check_agent
    from services.rooms.members import is_active_agent

    agent, err = _resolve_target_agent(db, workspace_id, params)
    if err is not None or agent is None:
        return None, err or AGENT_NOT_FOUND.format(ref=params.get("agent_id") or params.get("assigned_agent_name"))
    if not is_active_agent(db, room_id, int(agent.id)):
        return None, NOT_IN_ROOM.format(agent=agent.name)
    try:
        check_agent(db, workspace_id, int(agent.id))
    except JoinRefused as refused:
        return None, AGENT_UNAVAILABLE.format(agent=agent.name, reason=str(refused))
    return agent, None


def open_room_handed_tickets(db: Session, workspace_id: Any, room_id: str) -> int:
    """Count open tickets in ``workspace_id`` handed on to an agent from ``room_id``."""
    from core.models.core import BoardTask
    from modules.tools.discovery.room_ticket_rule import ROOM_TICKET_SOURCE

    return int(
        db.query(BoardTask.id)
        .filter(
            BoardTask.workspace_id == workspace_id,
            BoardTask.source_type == ROOM_TICKET_SOURCE,
            BoardTask.source_id == str(room_id),
            BoardTask.assigned_agent_id.isnot(None),
            BoardTask.status.in_(OPEN_TICKET_STATUSES),
        )
        .count()
    )


def _turn_count_key(params: Mapping[str, Any], turn: RoomTurn) -> CountKey:
    turn_id = params.get("_turn_id")
    if turn_id:
        return CountKey(name=f"room_handoff:turn:{turn_id}", windowed=False)
    return CountKey(name=f"room_handoff:room:{turn.room_id}:asker:{turn.asker_id}", windowed=True)


def take_handoff_turn_slot(params: Mapping[str, Any], turn: RoomTurn) -> Optional[str]:
    """Consume one per-turn room handoff slot; return refusal sentence if over ``ROOM_MAX_TICKETS_PER_TURN``."""
    limit = max(int(getattr(config, "ROOM_MAX_TICKETS_PER_TURN", 5)), 0)
    if not _HANDED_PER_TURN.take_a_write(_turn_count_key(params, turn), limit):
        return TURN_CAP_REACHED.format(limit=limit)
    return None


CONFIRMER_INELIGIBLE = (
    "The person who confirmed this ticket can no longer run agents in this workspace, so it did not run."
)
ROOM_BRIEF_MAX_CHARS = 2000
BRIEF_TOO_LONG = (
    "A ticket handed from a room can carry at most {limit} characters in its description so the confirming "
    "person can read the whole brief before approving."
)


def strip_room_handoff(planning_data: Any) -> Any:
    """Return ``planning_data`` without the server-only ``room_handoff`` key, nor (PRD-300, since 23 Dec 2026) the
    record of who wrote a run's lessons, which only the server writes (``services.lesson_record``)."""
    from services.lesson_record import without_the_record

    planning_data = without_the_record(planning_data)
    if not isinstance(planning_data, Mapping) or ROOM_HANDOFF_KEY not in planning_data:
        return planning_data
    return {k: v for k, v in planning_data.items() if k != ROOM_HANDOFF_KEY}


def _brief_hash(title: Any, description: Any) -> str:
    import hashlib

    raw = f"{str(title or '').strip()}\n---\n{str(description or '').strip()}"
    return hashlib.sha256(raw.encode("utf-8", "ignore")).hexdigest()


def _bound_room_ticket_params(params: Mapping[str, Any], agent: Any) -> Dict[str, Any]:
    """Canonical bound params stored on the approval card (binds exact integer ``agent_id``)."""
    bound = {k: v for k, v in params.items() if k != "assigned_agent_name" and not str(k).startswith("_")}
    if "planning_data" in bound:
        bound["planning_data"] = strip_room_handoff(bound["planning_data"])
    bound["agent_id"] = int(agent.id)
    return bound


def _safe_quote(text: str) -> str:
    """Indent text as a plain Markdown blockquote with backticks neutralized so briefs cannot spoof card UI."""
    cleaned = text.replace("```", "'''")
    return "\n".join(f"> {line}" for line in cleaned.splitlines()) if cleaned else "> (empty)"


def _card_markdown(agent_name: str, params: Mapping[str, Any]) -> str:
    title = str(params.get("title") or "(untitled ticket)").strip().replace("\n", " ")
    description = str(params.get("description") or "").strip()
    return (
        f"Hand a board ticket to **{agent_name}**?\n\n"
        f"**Title:** `{title.replace('`', '')}`\n\n"
        f"**Brief:**\n{_safe_quote(description)}"
    )


def _refusal(message: str, **extra: Any) -> Dict[str, Any]:
    return {"success": False, "error": message, **extra}


def _asker_can_execute_agents(db: Session, workspace_id: Any, turn: RoomTurn, caller_context: Any) -> bool:
    from core.security.driving_user import SUPER_ADMIN
    from services.rooms.later_runs import may_run_agents

    if not turn.asker_id:
        return False
    if isinstance(caller_context, Mapping) and caller_context.get("system_role") == SUPER_ADMIN:
        return True
    return may_run_agents(db, workspace_id, int(turn.asker_id))


def room_ticket_asks(call: Any, cleared: Any) -> Any:
    """Hook inside ``confirmation_gate``: a ticket handed to an agent from a live room turn requires a
    room-member check, caps check, and a single-use approval card answered by the asker."""
    if isinstance(cleared, dict) or call.action != CREATE_ACTION:
        return cleared
    turn = current_room_turn()
    if turn is None or turn.later or not has_assignee_param(call.params):
        return cleared
    if not _asker_can_execute_agents(call.db, call.workspace_id, turn, call.caller_context):
        return _refusal(CANNOT_RUN_AGENTS, permission_denied=True, required_permission="agents:execute")

    agent, err = resolve_room_assignee(call.db, call.workspace_id, str(turn.room_id), call.params)
    if err is not None or agent is None:
        return _refusal(err or AGENT_NOT_FOUND.format(ref=""))

    open_limit = max(int(getattr(config, "ROOM_MAX_OPEN_TICKETS", 20)), 0)
    if open_room_handed_tickets(call.db, call.workspace_id, str(turn.room_id)) >= open_limit:
        return _refusal(OPEN_CAP_REACHED.format(limit=open_limit))
    if len(str(call.params.get("description") or "").strip()) > ROOM_BRIEF_MAX_CHARS:
        return _refusal(BRIEF_TOO_LONG.format(limit=ROOM_BRIEF_MAX_CHARS))

    return _consume_or_raise_card(call, cleared, agent)


def _consume_or_raise_card(call: Any, cleared: Any, agent: Any) -> Any:
    from modules.tools.execution import tool_grants

    bound = _bound_room_ticket_params(call.params, agent)
    level = cleared.action_def.permission_level
    question = _card_markdown(agent.name, bound)
    if tool_grants.canonical_params({k: v for k, v in call.params.items() if not str(k).startswith("_")}) == (
        tool_grants.canonical_params(bound)
    ):
        grant = tool_grants.consume_tool_grant(
            call.db, call.workspace_id, action=call.action, params=bound, permission_level=level, single_use=True,
        )
        if grant is not None:
            return cleared._replace(approved_via_grant_id=getattr(grant, "id", None))

    title = str(bound.get("title") or "ticket")
    message = CARD_REQUIRED.format(title=title, agent=agent.name)
    ask = {
        "success": False, "requires_confirmation": True, "action": call.action,
        "permission_level": level, "message": message, "params": bound, "question_md": question,
    }
    return tool_grants.attach_ask_grant(
        call.db, call.workspace_id, action=call.action, params=bound, ask=ask, permission_level=level,
        description=message, caller_context=call.caller_context,
        subject=f" '{title}' for {agent.name}", question_md=question,
    )


def prepare_room_handoff_filing(
    db: Session, workspace_id: Any, params: Mapping[str, Any], assigned_agent_id: Optional[int],
    planning_data: Any,
) -> Tuple[Any, Optional[str]]:
    """Validate and enrich ``planning_data`` when creating an agent-assigned ticket inside a live room turn."""
    clean_planning = strip_room_handoff(planning_data)
    turn = current_room_turn()
    if turn is None or assigned_agent_id is None:
        return clean_planning, None
    if turn.later or not turn.asker_id:  # PRD-303: a turn an end user asked for confirms nothing for anyone
        return clean_planning, MISSING_CONFIRMATION
    grant_id = params.get(GRANT_PARAM)
    if not grant_id:
        return clean_planning, MISSING_CONFIRMATION
    _, err = resolve_room_assignee(db, workspace_id, str(turn.room_id), {"agent_id": assigned_agent_id})
    if err is not None:
        return clean_planning, err
    open_limit = max(int(getattr(config, "ROOM_MAX_OPEN_TICKETS", 20)), 0)
    if open_room_handed_tickets(db, workspace_id, str(turn.room_id)) >= open_limit:
        return clean_planning, OPEN_CAP_REACHED.format(limit=open_limit)
    turn_err = take_handoff_turn_slot(params, turn)
    if turn_err is not None:
        return clean_planning, turn_err
    meta = {
        "room_id": str(turn.room_id),
        "confirmed_by_user_id": int(turn.asker_id),
        "confirmed_by_system_role": "super_admin" if params.get(SUPER_ADMIN_PARAM) else None,
        "confirmed_via_grant_id": int(grant_id) if isinstance(grant_id, int) else grant_id,
        "confirmed_agent_id": int(assigned_agent_id),
        "brief_sha256": _brief_hash(params.get("title"), params.get("description")),
    }
    merged = {**(clean_planning if isinstance(clean_planning, dict) else {}), ROOM_HANDOFF_KEY: meta}
    return merged, None


def _whole_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, str) and value.strip().isdigit() and int(value.strip()) > 0:
        return int(value.strip())
    return None


def _grant_matches_task(grant: Any, task: Any, handoff: Mapping[str, Any]) -> bool:
    """Verify the consumed ApprovalGrant row matches the task's workspace, room, confirmer, agent, and brief."""
    from core.models.approval_grants import SUBJECT_TOOL_CALL, GrantStatus
    from modules.tools.execution.tool_grants import GRANT_CONSUMED_BY

    if grant is None or str(getattr(grant, "workspace_id", "")) != str(getattr(task, "workspace_id", "")):
        return False
    if getattr(grant, "subject_type", None) != SUBJECT_TOOL_CALL or getattr(grant, "tool_name", None) != CREATE_ACTION:
        return False
    if getattr(grant, "status", None) != GrantStatus.REVOKED.value or getattr(grant, "revoked_by", None) != GRANT_CONSUMED_BY:
        return False
    details = grant.details if isinstance(getattr(grant, "details", None), Mapping) else {}
    caller_ctx = details.get("caller_context") if isinstance(details.get("caller_context"), Mapping) else {}
    grant_params = details.get("params") if isinstance(details.get("params"), Mapping) else {}
    room_id = str(handoff.get("room_id") or "").strip()
    confirmer = _whole_int(handoff.get("confirmed_by_user_id"))
    if not room_id or confirmer is None:
        return False
    if _whole_int(caller_ctx.get("driving_user_id")) != confirmer:
        return False
    if str(caller_ctx.get("conversation_id") or "").strip() != room_id:
        return False
    if _whole_int(grant_params.get("agent_id")) != _whole_int(getattr(task, "assigned_agent_id", None)):
        return False
    return _brief_hash(getattr(task, "title", None), getattr(task, "description", None)) == _brief_hash(
        grant_params.get("title"), grant_params.get("description")
    )


def verified_room_handoff(db: Session, task: Any) -> Optional[Mapping[str, Any]]:
    """Return ``planning_data.room_handoff`` ONLY when backed by a matching consumed ApprovalGrant and
    the ticket's agent and brief have not been altered since confirmation (PRD-297 §5.7)."""
    if task is None:
        return None
    planning = getattr(task, "planning_data", None)
    if not isinstance(planning, Mapping):
        return None
    handoff = planning.get(ROOM_HANDOFF_KEY)
    if not isinstance(handoff, Mapping):
        return None
    if planning.get("owner_corrections") or planning.get("previous_briefs") or getattr(task, "review_feedback", None):
        return None
    grant_id = _whole_int(handoff.get("confirmed_via_grant_id"))
    if grant_id is None:
        return None
    from core.models.approval_grants import ApprovalGrant

    grant = db.get(ApprovalGrant, grant_id)
    if not _grant_matches_task(grant, task, handoff):
        return None
    return handoff


def stage_room_handoff_consent(db: Session, workspace_id: Any, task: Any) -> None:
    """Stage an active board-task consent grant for a verified room-confirmed ticket so dispatch runs it directly."""
    handoff = verified_room_handoff(db, task)
    if handoff is None or not getattr(task, "assigned_agent_id", None):
        return
    confirmer = _whole_int(handoff.get("confirmed_by_user_id"))
    if confirmer is None:
        return
    from services.board_consent import actor_from_user_id, record_operator_consent

    record_operator_consent(
        db,
        workspace_id=workspace_id,
        task_id=task.id,
        agent_id=int(task.assigned_agent_id),
        actor=actor_from_user_id(confirmer),
        why="confirmed in room",
        commit=False,
    )


def _load_eligible_confirmer(db: Session, task: Any, handoff: Mapping[str, Any]) -> Tuple[Optional[Any], bool]:
    """Return ``(user, is_super_admin)`` if the confirmer is still active and allowed to run agents, else (None, False)."""
    from core.models.core import User
    from core.security.driving_user import SUPER_ADMIN
    from services.rooms.later_runs import may_run_agents

    confirmer_id = _whole_int(handoff.get("confirmed_by_user_id"))
    if confirmer_id is None:
        return None, False
    user = db.query(User).filter(User.id == confirmer_id).first()
    if user is None or getattr(user, "is_active", True) is False:
        return None, False
    is_sa = (
        handoff.get("confirmed_by_system_role") == SUPER_ADMIN
        and getattr(user, "system_role", None) == SUPER_ADMIN
    )
    if not is_sa and not may_run_agents(db, task.workspace_id, int(user.id)):
        return None, False
    return user, is_sa


def confirmer_ineligible_reason(db: Session, task: Any) -> Optional[str]:
    """If ``task`` is a verified room handoff whose confirmer can no longer run agents, return the refusal reason."""
    handoff = verified_room_handoff(db, task)
    if handoff is None:
        return None
    user, _ = _load_eligible_confirmer(db, task, handoff)
    return CONFIRMER_INELIGIBLE if user is None else None


def task_caller_context(db: Session, task: Any) -> Optional[Dict[str, Any]]:
    """Build the server-side ``caller_context`` for a verified room-confirmed ticket run (PRD-297 §5.7 condition 3).

    Verifies the backing consumed ApprovalGrant, unchanged agent/brief, active user, and ``agents:execute``
    permission fresh from Postgres. Never sets ``conversation_id``."""
    handoff = verified_room_handoff(db, task)
    if handoff is None:
        return None
    user, is_sa = _load_eligible_confirmer(db, task, handoff)
    if user is None:
        return None
    from core.security.driving_user import SUPER_ADMIN

    ctx: Dict[str, Any] = {
        "driving_user_id": int(user.id),
        ROOM_HANDOFF_CONTEXT_KEY: str(handoff.get("room_id") or getattr(task, "source_id", "") or ""),
    }
    clerk_id = getattr(user, "clerk_user_id", None)
    if clerk_id:
        ctx["user_id"] = str(clerk_id)
    if is_sa:
        ctx["system_role"] = SUPER_ADMIN
    return ctx


def _status_line(task: Any, state: str, detail: Optional[str]) -> str:
    from services.ticket_numbers import ticket_label

    label = ticket_label(task)
    title = str(getattr(task, "title", "") or "").strip()
    suffix = f" ({title})" if title else ""
    if state == "done":
        return f"Finished {label}{suffix}."
    if state == "review":
        return f"Finished {label}{suffix} — ready for review."
    if state == "cancelled":
        return f"Cancelled {label}{suffix}."
    if state in ("blocked", "approval_pending"):
        reason = f": {detail}" if detail else ""
        return f"Paused on {label}{suffix} — waiting for approval{reason}."
    reason = f": {detail}" if detail else ""
    return f"Could not finish {label}{suffix}{reason}."


def notify_room_of_ticket_state(
    db: Session, task: Any, *, state: str, detail: Optional[str] = None,
) -> Optional[Any]:
    """Post one short line back to the originating room as the assigned agent (PRD-297 §5.7 condition 5).

    Verifies the backing consumed ApprovalGrant first so forged or reassigned tickets never post into a room."""
    handoff = verified_room_handoff(db, task)
    if handoff is None:
        return None
    room_id = str(handoff.get("room_id") or getattr(task, "source_id", "") or "").strip()
    agent_id = getattr(task, "assigned_agent_id", None)
    confirmer = _whole_int(handoff.get("confirmed_by_user_id"))
    if not room_id or not agent_id or confirmer is None:
        return None
    try:
        from services.rooms.background import post_into_room
        from services.rooms.later_runs import LaterRun, checked_before_its_post, the_room

        room = the_room(db, task.workspace_id, room_id)
        if room is None:
            return None
        line = _status_line(task, state, detail)
        run = LaterRun(
            workspace_id=str(task.workspace_id),
            room_id=str(room.id),
            asker_id=int(confirmer),
            agent_id=int(agent_id),
        )
        with room_turn(run.mark()), checked_before_its_post(run):
            return post_into_room(
                db,
                room,
                parts=[{"type": "text", "text": line}],
                source={"origin": "room_ticket", "task_id": int(task.id), "state": state},
                author_agent_id=int(agent_id),
                person_id=int(confirmer),
            )
    except Exception:  # noqa: BLE001 — fail-soft; ticket state is already committed
        logger.warning("[rooms] could not post ticket %s (%s) update to room %s",
                       getattr(task, "id", "?"), state, room_id, exc_info=True)
        return None


def notify_room_of_tool_approval(
    db: Session, caller_context: Optional[Mapping[str, Any]], action: str,
) -> Optional[Any]:
    """Post a pause line to the room when a room-confirmed ticket's run stops for a tool approval card."""
    if not is_room_handoff_context(caller_context):
        return None
    raw_task_id = caller_context.get("board_task_id") if isinstance(caller_context, Mapping) else None
    if not isinstance(raw_task_id, int) or isinstance(raw_task_id, bool):
        return None
    try:
        from core.models.core import BoardTask

        task = db.get(BoardTask, raw_task_id)
        if task is None:
            return None
        return notify_room_of_ticket_state(db, task, state="approval_pending", detail=f"action '{action}'")
    except Exception:  # noqa: BLE001 — fail-soft
        logger.debug("[rooms] tool-approval room notice skipped for task %s", raw_task_id, exc_info=True)
        return None


__all__ = [
    "AGENT_NOT_FOUND",
    "AGENT_UNAVAILABLE",
    "BRIEF_TOO_LONG",
    "CANNOT_RUN_AGENTS",
    "CARD_REQUIRED",
    "CONFIRM_PROMPT",
    "CONFIRMER_INELIGIBLE",
    "CREATE_ACTION",
    "GRANT_PARAM",
    "MISSING_CONFIRMATION",
    "NOT_IN_ROOM",
    "OPEN_CAP_REACHED",
    "OPEN_TICKET_STATUSES",
    "ROOM_BRIEF_MAX_CHARS",
    "ROOM_HANDOFF_CONTEXT_KEY",
    "ROOM_HANDOFF_KEY",
    "SUPER_ADMIN_PARAM",
    "TURN_CAP_REACHED",
    "confirmer_ineligible_reason",
    "has_assignee_param",
    "is_room_handoff_context",
    "notify_room_of_ticket_state",
    "notify_room_of_tool_approval",
    "open_room_handed_tickets",
    "prepare_room_handoff_filing",
    "resolve_room_assignee",
    "room_ticket_asks",
    "stage_room_handoff_consent",
    "strip_room_handoff",
    "take_handoff_turn_slot",
    "task_caller_context",
    "valid_assignee_shape",
    "verified_room_handoff",
]
