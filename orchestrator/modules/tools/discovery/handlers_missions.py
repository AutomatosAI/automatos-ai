"""Mission handlers for PlatformActionExecutor (PRD-82A)."""

import logging
from typing import Any, Dict, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.mission_asks import asks_as_the_owner_says
from modules.tools.discovery.card_numbers import reads_the_mission_cards, says_the_mission_cards
from modules.tools.discovery.mission_key_view import listed_seen, mission_seen
from modules.tools.discovery.mission_key_writes import (
    CANCEL, CREATE, PAUSE, REPLAN, RESUME, UPDATE, a_keys_mission_write, a_person_approves,
)
from modules.tools.discovery.mission_approval_rule import names_the_approval_policy
from modules.tools.discovery.mission_cost_view import with_its_cost
from modules.tools.discovery.mission_refs import DECIDES, READS, RUNS, takes_card_numbers
from modules.tools.discovery.mission_step_verdicts import APPROVES, REJECTS, decided_on_the_step, with_the_check_said
from modules.tools.discovery.plan_edits import reads_the_plan_edits
from services.budgets.errors import SpendingStop
from services.chat_messenger import ORIGIN_AGENT_KEY, strip_caller_narration_origin

logger = logging.getLogger(__name__)

# Mirrors the UI suggestion-card's recentMessages.slice(-5) (mission-suggestion-card.tsx).
_CONTEXT_MESSAGE_LIMIT = 5


def _actor(params: Dict[str, Any]) -> str:
    """PRD-163 Q56: the human behind this action — the chatting user's clerk id,
    or on the local edition their email (``_created_by``, injected by the
    executor, F166) when available, else the agent. PRD-299 Wave 2: on a server
    key's turn, the key (its ``sdk:<id>``), never a person or an agent."""
    from services.mission_key_record import key_principal

    return key_principal() or str(params.get("_created_by") or params.get("_agent_id") or "agent")


def _narration_origin(params: Dict[str, Any]) -> Dict[str, Any]:
    """Where a mission launched in a chat turn narrates (PRD-227): ``origin_chat_id``, the server-injected
    ``_origin_chat_id``; and PRD-289, the agent it narrates as, the server-minted ``_agent_id`` of the turn
    (``ORIGIN_AGENT_KEY``), so a room it was launched in hears it from a member. {} with no origin."""
    from modules.tools.discovery.handlers_watches import _origin_chat_id

    origin = _origin_chat_id(params)
    if not origin:
        return {}
    agent = params.get("_agent_id")
    named = {ORIGIN_AGENT_KEY: int(agent)} if str(agent or "").isdigit() else {}
    return {"origin_chat_id": str(origin), **named}


def _recent_chat_context(db: Session, workspace_id: UUID, chat_id: Any = None,
                         limit: int = _CONTEXT_MESSAGE_LIMIT) -> list:
    """Recent workspace chat turns, oldest-first, as ``[{role, content}]``.

    The executor (Auto-tool) path has no chat_id, so we best-effort read the
    workspace's most recent messages, never a room's (PRD-289: a room's messages
    are its members'); an explicit chat_id narrows to one thread.
    Parts→text extraction mirrors handlers_search. Best-effort: any failure
    yields no context rather than blocking mission creation.
    """
    from sqlalchemy import exists

    from core.models.core import Chat, Message
    from core.models.rooms import CHAT_KIND_ROOM

    try:
        q = db.query(Message).filter(Message.workspace_id == workspace_id)
        if chat_id:
            q = q.filter(Message.chat_id == chat_id)
        else:
            q = q.filter(~exists().where(Chat.id == Message.chat_id, Chat.kind == CHAT_KIND_ROOM))
        rows = q.order_by(Message.created_at.desc()).limit(limit).all()
    except Exception as exc:
        logger.warning("[Missions] could not load chat context: %s", exc)
        return []

    context = []
    for m in reversed(rows):
        parts = m.parts if isinstance(m.parts, list) else []
        text_content = " ".join(
            p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")
        ).strip()
        if text_content:
            context.append({"role": m.role, "content": text_content})
    return context


def _plan_task_summary(plan_tasks: list) -> list:
    """The tasks array of the create-mission tool result — the PRD-163 S4
    approval card is built from it verbatim. PRD-164 S2: carries the agent
    match preview (``match_agent``/``match_reason``, mirrored into the plan by
    the coordinator) so the card can show WHO would run each task and WHY.
    """
    summary = []
    for t in plan_tasks[:10]:
        entry = {
            "title": t.get("title", ""),
            "agent_role": t.get("agent_role", ""),
            "sequence": t.get("sequence_number", 0),
        }
        # F162 (c): the card edits a task by its temp_id; side-by-side tasks
        # share a sequence number, and an edit by step number is refused then.
        if t.get("temp_id") is not None:
            entry["temp_id"] = str(t["temp_id"])
        if t.get("match_agent"):
            entry["match_agent"] = t["match_agent"]
        if t.get("match_agent_id") is not None:  # F142 (c): which of several same-named agents
            entry["match_agent_id"] = t["match_agent_id"]
        if t.get("match_reason"):
            entry["match_reason"] = t["match_reason"]
        if t.get("match_is_override"):
            entry["match_is_override"] = True
        summary.append(entry)
    return summary


def _owner_approves_every_mission(db: Session, workspace_id: UUID) -> bool:
    """The workspace's mission policy is always-ask (the default). Unreadable
    counts as always-ask: a gate that cannot be read stays shut."""
    from core.services.approval_policy import ALWAYS_ASK, load_approval_policy

    try:
        return load_approval_policy(db, workspace_id)["policy"] == ALWAYS_ASK
    except Exception:  # noqa: BLE001
        logger.warning("[Missions] approval policy unreadable for %s — treated as always-ask", workspace_id)
        return True


AUTO_APPROVE_HELD_NOTE = (
    " auto_approve was not applied: this workspace asks its owner to approve every mission."
)
WIDGET_AUTO_APPROVE_HELD_NOTE = (
    " auto_approve was not applied: a call from the public widget is no approval, so the "
    "workspace's mission policy decides."
)


def _auto_approve_held(db: Session, workspace_id: UUID, config: Dict[str, Any]) -> str:
    """Why the call's auto_approve does not count (the reply's note), or ""."""
    if not config.get("auto_approve"):
        return ""
    from core.security.surface import keyed_turn

    if keyed_turn():
        return WIDGET_AUTO_APPROVE_HELD_NOTE
    if _owner_approves_every_mission(db, workspace_id):
        return AUTO_APPROVE_HELD_NOTE
    return ""


def _create_reply_message(run: Any, task_count: int) -> str:
    """Honest status line — a mission defaults to awaiting_approval, not running."""
    from core.models.orchestration_enums import RunState

    if run.state == RunState.AWAITING_APPROVAL.value:
        return (
            f"Mission {run.id} created with {task_count} task(s) and is awaiting your "
            f"approval. Review the plan and approve it to begin execution."
        )
    if run.state == RunState.RUNNING.value:
        return (
            f"Mission {run.id} created with {task_count} task(s) and is now running "
            f"(auto-approved); the coordinator will execute them automatically."
        )
    return f"Mission {run.id} created with {task_count} task(s) (state: {run.state})."


@a_keys_mission_write(CREATE)  # PRD-299 Wave 2: a server key's Mission (mission_key_writes)
@names_the_approval_policy  # PRD-268 US-C20a: the card says which policy held the plan
@asks_as_the_owner_says  # F262 (7b): wait_for_me, steps and tags are the mission's settings
@says_the_mission_cards  # F241: each mission's card, by number
async def create_mission(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Create a mission via CoordinatorService.

    Missions default to ``awaiting_approval``; the reply states that honestly and
    tells the caller how to approve. Recent chat is attached as context so the
    planner sees the conversation that motivated the mission.
    """
    goal = params.get("goal")
    if not goal:
        return {"success": False, "error": "goal is required"}
    from services.coordinator_service import StaffingError

    created_by = _actor(params)

    # PRD-227 US-002 + P227-RVW-2: persist the originating chat on the run config
    # so the coordinator narrates the mission's lifecycle back into that thread.
    # The origin MUST be server-injected only. The executor strips any caller-
    # supplied _origin_chat_id and re-injects it from caller_context for the
    # _WATCH_ORIGIN_ACTIONS (platform_executor.py:1126) — the same source watches
    # use — but that hardening guards only the TOP-LEVEL param, not the nested
    # config. run.config['origin_chat_id'] is the narration DELIVERY target, so a
    # caller/LLM-supplied config['origin_chat_id'] (or config['chat_id']) could
    # redirect 'Auto · mission' lines into another workspace-member's private
    # chat. Apply the executor's strip-then-inject discipline to config.*: rebuild
    # config WITHOUT either caller key (fresh dict — no in-place JSONB mutation),
    # then set origin_chat_id from the server value ONLY. Absent (wizard/scheduled/
    # REST) → the creator's Auto thread. Defense-in-depth: post_background_message
    # re-checks that the target chat is owned by the run's creator at delivery.
    from modules.tools.discovery.handlers_watches import _origin_chat_id
    _origin = _origin_chat_id(params)
    config = {**strip_caller_narration_origin(params.get("config")), **_narration_origin(params)}
    # F155: the coordinator server-sets where a mission starts from, and drops a
    # widget turn's cost ceiling (services.coordinator_service._creator_config).

    # Recent conversation context for the planner. The UI suggestion-card already
    # attaches context_messages on its API call; the executor path did not. Narrow
    # to the SERVER-injected origin chat only — never a caller-supplied chat_id
    # (same cross-user concern as the narration target above). With no origin chat
    # (an agent's, a key's or a scheduled call) no chat is read: the workspace's
    # latest messages are other people's conversations.
    # F036 (night 1): a mission's approval gate is the OWNER's policy. An agent's
    # own tool call cannot skip it: auto_approve counts only where the policy
    # already lets missions start without asking (auto_below_budget, full_auto).
    # F155: a public widget visitor's call is never an approval.
    held_note = _auto_approve_held(db, workspace_id, config)
    if held_note:
        config = {k: v for k, v in config.items() if k != "auto_approve"}

    if _origin and "context_messages" not in config and not _a_server_keys_turn():  # PRD-299: a key's call has no chat
        recent = _recent_chat_context(db, workspace_id, chat_id=str(_origin))
        if recent:
            config["context_messages"] = recent
            config.setdefault("source", "chat")

    try:
        from core.models.orchestration_enums import RunState
        from services.coordinator_service import CoordinatorService

        coordinator = CoordinatorService()
        run = await coordinator.create_mission(
            db=db,
            workspace_id=workspace_id,
            goal=goal,
            created_by=created_by,
            config=config,
            staffing=params.get("staffing"),
        )

        # PRD-204 S9 (Q1): Auto-launched missions get a run_and_report watch
        # by default (workspace setting watch_auto_create, default ON);
        # success_criteria is the user's request text. Fail-soft -- a broken
        # watcher never breaks a launch.
        from modules.tools.discovery.handlers_watches import (
            _origin_chat_id,
            auto_create_watch,
        )

        auto_create_watch(
            db,
            workspace_id,
            target_type="mission",
            target_id=str(run.id),
            title=f"Watch: {goal[:80]}",
            success_criteria=goal,
            origin_chat_id=_origin_chat_id(params),
            created_by=params.get("_created_by"),
            owner_agent_id=(
                int(params["_agent_id"])
                if str(params.get("_agent_id") or "").isdigit()
                else None
            ),
        )

        # Summarize the plan for the caller (PRD-164 S2: includes the agent
        # match preview so the approval card can show reasons).
        plan = run.plan or {}
        tasks = plan.get("tasks", [])
        task_summary = _plan_task_summary(tasks)

        return {
            "success": True,
            "mission_id": run.id,
            "state": run.state,
            "awaiting_approval": run.state == RunState.AWAITING_APPROVAL.value,
            "goal": run.goal[:200] if run.goal else "",
            "task_count": len(tasks),
            "tasks": task_summary,
            "message": _create_reply_message(run, len(tasks)) + held_note,
        }

    except StaffingError as e:
        # F142 (a): a name no agent has, or several share, is the owner's to settle.
        return {"success": False, "error": str(e)}
    except Exception as e:
        logger.error("[Missions] create_mission failed: %s", e, exc_info=True)
        return {"success": False, "error": "Failed to create mission."}


_DONE_TASK_STATES = ("completed", "verified")


def _seen_as_a_visitor() -> bool:
    """A key's turn reads a Mission as a visitor, unless its server key holds missions:read (PRD-299 US-103)."""
    from core.auth.scopes import MISSIONS_READ
    from core.security.surface import visitor_view

    return visitor_view(MISSIONS_READ)


def _a_keys_read() -> bool:
    """A server key's turn whose key holds missions:read: it reads a Mission less what a person keeps."""
    from core.auth.scopes import MISSIONS_READ
    from core.security.surface import key_reads

    return key_reads(MISSIONS_READ)


def _mission_visitor_view(run: Any, task_count: int, tasks_done: Optional[int] = None) -> Dict[str, Any]:
    """F155: what a public widget turn sees of a mission (missions:read): what it
    is for and how far it has got. Never its config (the owner's staffing,
    budget, origin), plan, task texts and outputs, errors, or who started it."""
    view = {
        "id": run.id,
        "goal": (run.goal or "")[:150],
        "state": run.state,
        "task_count": task_count,
        "created_at": str(run.created_at) if run.created_at else None,
        "completed_at": str(run.completed_at) if run.completed_at else None,
    }
    if tasks_done is not None:
        view["tasks_done"] = tasks_done
    return view


@reads_the_mission_cards  # F241: each mission's card, by number
async def list_missions(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """List missions in the workspace."""
    from core.models.orchestration import OrchestrationRun

    query = db.query(OrchestrationRun).filter(
        OrchestrationRun.workspace_id == workspace_id,
    )

    state = params.get("state")
    if state:
        query = query.filter(OrchestrationRun.state == state)

    limit = min(int(params.get("limit", 10)), 50)
    runs = query.order_by(OrchestrationRun.created_at.desc()).limit(limit).all()

    if _seen_as_a_visitor():
        missions = [_mission_visitor_view(r, len((r.plan or {}).get("tasks", []))) for r in runs]
        return {"success": True, "missions": missions, "total": len(missions)}

    result = []
    for r in runs:
        plan = r.plan or {}
        result.append({
            "id": r.id,
            "goal": (r.goal or "")[:150],
            "state": r.state,
            "task_count": len(plan.get("tasks", [])),
            "created_at": str(r.created_at) if r.created_at else None,
            "completed_at": str(r.completed_at) if r.completed_at else None,
            "created_by": r.created_by,
        })

    if _a_keys_read():  # PRD-299 US-103: never who started a Mission (mission_key_view)
        result = [listed_seen(row) for row in result]
    return {"success": True, "missions": result, "total": len(result)}


@takes_card_numbers(READS)  # F241 (7b): a card's number is its mission
@with_its_cost  # PRD-299 wave 4: include_cost adds the cost route's numbers (mission_cost_view)
@reads_the_mission_cards  # F241: each mission's card, by number
async def get_mission(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Get full details of a specific mission."""
    from core.models.orchestration import OrchestrationRun, OrchestrationTask

    mission_id = params.get("mission_id")
    if not mission_id:
        return {"success": False, "error": "mission_id is required"}

    # Run ids are UUIDs, not ints — coerce and fail cleanly on a malformed id.
    try:
        run_id = mission_id if isinstance(mission_id, UUID) else UUID(str(mission_id))
    except (ValueError, TypeError):
        return {"success": False, "error": f"Invalid mission_id: {mission_id!r}"}

    run = db.query(OrchestrationRun).filter(
        OrchestrationRun.id == run_id,
        OrchestrationRun.workspace_id == workspace_id,
    ).first()

    if not run:
        return {"success": False, "error": f"Mission {mission_id} not found"}

    # Get tasks
    tasks = db.query(OrchestrationTask).filter(
        OrchestrationTask.run_id == run.id,
    ).order_by(OrchestrationTask.sequence_number).all()

    if _seen_as_a_visitor():
        done = sum(1 for t in tasks if t.state in _DONE_TASK_STATES)
        return {"success": True, "mission": _mission_visitor_view(run, len(tasks), done)}

    task_details = []
    for t in tasks:
        # PRD-164 S2: surface the persisted match reason (plan preview, then
        # superseded by the dispatch decision) alongside each task. getattr —
        # input_context may be absent (legacy rows / lighter task shapes) or NULL.
        _ic = getattr(t, "input_context", None)
        agent_match = (_ic.get("agent_match") if isinstance(_ic, dict) else None) or {}
        task_details.append({
            "id": t.id,
            "title": t.title,
            "state": t.state,
            "agent_role": t.agent_role,
            "sequence": t.sequence_number,
            "match_agent": agent_match.get("agent_name"),
            "match_reason": agent_match.get("reason"),
            "result_summary": str(t.output)[:500] if t.output else None,
            "error": t.failure_detail,
        })

    # PRD-299 US-103: a key holding missions:read reads its plan, steps and results; nothing a person keeps
    mission = mission_seen(run, task_details) if _a_keys_read() else {
        "id": run.id,
        "goal": run.goal,
        "state": run.state,
        "config": run.config,
        "plan": run.plan,
        "created_by": run.created_by,
        "created_at": str(run.created_at) if run.created_at else None,
        "completed_at": str(run.completed_at) if run.completed_at else None,
        "tasks": task_details,
    }
    return {"success": True, "mission": mission}


# ---------------------------------------------------------------------------
# PRD-163 S1: lifecycle tools — approve / reject / pause / resume / cancel / replan
# Thin wrappers over the existing CoordinatorService lifecycle methods so Auto
# can drive a mission from chat. The transaction is committed by the executor
# (same as create_mission). Notifications resolve to the creating user inside
# the coordinator (run.created_by), satisfying Q56.
# ---------------------------------------------------------------------------

def _resolve_run(db: Session, workspace_id: UUID, params: Dict[str, Any]):
    """Resolve + workspace-scope a run from ``params['mission_id']``.

    Returns ``(run, None)`` or ``(None, error_dict)``.
    """
    from core.models.orchestration import OrchestrationRun

    mission_id = params.get("mission_id")
    if not mission_id:
        return None, {"success": False, "error": "mission_id is required"}
    try:
        run_id = mission_id if isinstance(mission_id, UUID) else UUID(str(mission_id))
    except (ValueError, TypeError):
        return None, {"success": False, "error": f"Invalid mission_id: {mission_id!r}"}

    run = (
        db.query(OrchestrationRun)
        .filter(
            OrchestrationRun.id == run_id,
            OrchestrationRun.workspace_id == workspace_id,
        )
        .first()
    )
    if not run:
        return None, {"success": False, "error": f"Mission {mission_id} not found"}
    return run, None


WIDGET_CANNOT_CHANGE = (
    "The public widget can't change a mission: the workspace owner does that from the dashboard."
)


def _a_server_keys_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _widget_cannot_change(decides: bool = False) -> Optional[Dict[str, Any]]:
    """F155: approving, resuming, rejecting, pausing, cancelling, replanning or
    editing a mission is the owner's decision, never a public widget visitor's.
    PRD-299 Wave 2: a server key holding missions:write changes a Mission
    (mission_key_writes), and never decides its plan (``decides``: approve, reject).
    Refused before the run is looked up."""
    from core.security.surface import keyed_turn, widget_turn

    if widget_turn() or (decides and keyed_turn()):
        return {"success": False, "error": WIDGET_CANNOT_CHANGE}
    return None


def _ok(run: Any, verb: str) -> Dict[str, Any]:
    return {
        "success": True,
        "mission_id": str(run.id),
        "state": run.state,
        "message": f"Mission {run.id} {verb} (state: {run.state}).",
    }


@takes_card_numbers(DECIDES)  # F241 (7b): a card's number is its mission
@says_the_mission_cards  # F241: each mission's card, by number
async def approve_mission(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Approve a mission plan and start execution (awaiting_approval → running)."""
    refused = _widget_cannot_change(decides=True)
    if refused:
        return refused
    run, err = _resolve_run(db, workspace_id, params)
    if err:
        return err
    held = a_person_approves(run, params)  # PRD-299 Wave 2: a plan a server key made waits for a person
    if held:
        return held
    # F036: under always-ask the approval is the owner's. A person driving the
    # chat approves through Auto (the executor attributes it to them); an agent
    # in a lane no person drives — a board ticket, a workflow — cannot give it.
    if not params.get("_created_by") and _owner_approves_every_mission(db, workspace_id):
        return {
            "success": False,
            "error": (
                "This workspace asks its owner to approve every mission, and no person is behind this "
                "request. The owner approves it from the mission card, or by saying so in chat."
            ),
        }
    decided = await decided_on_the_step(db, workspace_id, run, params, APPROVES)  # F308: a started one's step
    if decided is not None:
        return decided
    from services.coordinator_service import CoordinatorService

    actor_id = _actor(params)
    try:
        updated = CoordinatorService().approve_plan(db, run.id, actor_id)
        result = with_the_check_said(run, _ok(updated, "approved → running"))  # F308: whether steps wait
        # F170: the reply says what it waits for, when another mission's step holds it.
        from services.mission_wait import wait_note_of

        waiting = wait_note_of(db, updated.id)
        return {**result, "message": f"{result['message']} {waiting}", "waiting": waiting} if waiting else result
    except ValueError as e:
        return {"success": False, "error": str(e)}
    except Exception as e:  # pragma: no cover - defensive
        logger.error("[Missions] approve failed: %s", e, exc_info=True)
        return {"success": False, "error": "Failed to approve mission."}


@takes_card_numbers(DECIDES)  # F241 (7b): a card's number is its mission
@says_the_mission_cards  # F241: each mission's card, by number
async def reject_mission(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Reject a mission plan (awaiting_approval → cancelled, F143: it never ran)."""
    refused = _widget_cannot_change(decides=True)
    if refused:
        return refused
    run, err = _resolve_run(db, workspace_id, params)
    if err:
        return err
    decided = await decided_on_the_step(db, workspace_id, run, params, REJECTS)  # F308: never cancels a started one
    if decided is not None:
        return decided
    reason = params.get("reason") or "Rejected by user"
    from services.coordinator_service import CoordinatorService

    actor_id = _actor(params)
    try:
        updated = CoordinatorService().reject_plan(db, run.id, actor_id, reason=reason)
        return {
            **_ok(updated, "rejected by the owner"),
            "message": (f"Mission {updated.id} rejected by the owner: {reason}. "
                        "It never ran, so it is closed as cancelled."),
        }
    except ValueError as e:
        return {"success": False, "error": str(e)}
    except Exception as e:  # pragma: no cover - defensive
        logger.error("[Missions] reject failed: %s", e, exc_info=True)
        return {"success": False, "error": "Failed to reject mission."}


@a_keys_mission_write(PAUSE)  # PRD-299 Wave 2: a server key's change (mission_key_writes)
@takes_card_numbers(RUNS)  # F241 (7b): a card's number is its mission
@says_the_mission_cards  # F241: each mission's card, by number
async def pause_mission(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Pause a running mission (running → paused)."""
    refused = _widget_cannot_change()
    if refused:
        return refused
    run, err = _resolve_run(db, workspace_id, params)
    if err:
        return err
    from services.coordinator_service import CoordinatorService

    actor_id = _actor(params)
    try:
        updated = CoordinatorService().pause_mission(db, run.id, actor_id)
        return _ok(updated, "paused")
    except ValueError as e:
        return {"success": False, "error": str(e)}
    except Exception as e:  # pragma: no cover - defensive
        logger.error("[Missions] pause failed: %s", e, exc_info=True)
        return {"success": False, "error": "Failed to pause mission."}


@a_keys_mission_write(RESUME)  # PRD-299 Wave 2: a server key's change (mission_key_writes)
@takes_card_numbers(RUNS)  # F241 (7b): a card's number is its mission
@says_the_mission_cards  # F241: each mission's card, by number
async def resume_mission(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Resume a paused mission (paused → running)."""
    refused = _widget_cannot_change()
    if refused:
        return refused
    run, err = _resolve_run(db, workspace_id, params)
    if err:
        return err
    from services.coordinator_service import CoordinatorService

    from modules.coordination.dispatcher import MissionDispatcher

    actor_id = _actor(params)
    ceiling_before = MissionDispatcher._budget_ceiling_usd(run)
    try:
        updated = CoordinatorService().resume_mission(db, run.id, actor_id)
        reply = _ok(updated, "resumed → running")
        # F153: say what the budget was extended to, when resuming raised it.
        ceiling_after = MissionDispatcher._budget_ceiling_usd(updated)
        if ceiling_after > ceiling_before:
            reply["message"] += (f" Its budget was raised from ${ceiling_before:,.2f} to ${ceiling_after:,.2f} "
                                 f"(${MissionDispatcher._cost_used_usd(updated, db):,.2f} spent so far).")
        return reply
    except ValueError as e:
        return {"success": False, "error": str(e)}
    except Exception as e:  # pragma: no cover - defensive
        logger.error("[Missions] resume failed: %s", e, exc_info=True)
        return {"success": False, "error": "Failed to resume mission."}


@a_keys_mission_write(CANCEL)  # PRD-299 Wave 2: a server key's change (mission_key_writes)
@takes_card_numbers(DECIDES)  # F241 (7b): a card's number is its mission
@says_the_mission_cards  # F241: each mission's card, by number
async def cancel_mission(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Cancel a mission (any non-terminal → cancelled)."""
    refused = _widget_cannot_change()
    if refused:
        return refused
    run, err = _resolve_run(db, workspace_id, params)
    if err:
        return err
    from services.coordinator_service import CoordinatorService

    actor_id = _actor(params)
    try:
        updated = CoordinatorService().cancel_mission(db, run.id, actor_id)
        return _ok(updated, "cancelled")
    except ValueError as e:
        return {"success": False, "error": str(e)}
    except Exception as e:  # pragma: no cover - defensive
        logger.error("[Missions] cancel failed: %s", e, exc_info=True)
        return {"success": False, "error": "Failed to cancel mission."}


@a_keys_mission_write(REPLAN)  # PRD-299 Wave 2: a server key's change (mission_key_writes)
@takes_card_numbers(RUNS)  # F241 (7b): a card's number is its mission
@says_the_mission_cards  # F241: each mission's card, by number
async def replan_mission(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Replan a failed mission (failed → replanning → running)."""
    refused = _widget_cannot_change()
    if refused:
        return refused
    run, err = _resolve_run(db, workspace_id, params)
    if err:
        return err
    from services.coordinator_service import CoordinatorService

    actor_id = _actor(params)
    try:
        updated = await CoordinatorService().replan_mission(
            db, run.id, actor_id, notes=params.get("notes"), staffing=params.get("staffing"),
        )
        return _ok(updated, "replanned → running")
    except (ValueError, SpendingStop) as e:
        return {"success": False, "error": str(e)}
    except Exception as e:  # pragma: no cover - defensive
        logger.error("[Missions] replan failed: %s", e, exc_info=True)
        return {"success": False, "error": "Failed to replan mission."}


@a_keys_mission_write(UPDATE)  # PRD-299 Wave 2: a server key's change (mission_key_writes)
@takes_card_numbers(RUNS)  # F241 (7b): a card's number is its mission
@says_the_mission_cards  # F241: each mission's card, by number
@reads_the_plan_edits  # F261/F282 (8): edits land on real steps; "each step waits" is check_each_step
async def update_mission_plan(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """PRD-163 S4/Q57: apply approval-time task/agent edits to an awaiting-approval
    mission (e.g. reassign a task's agent) so they persist into execution."""
    refused = _widget_cannot_change()
    if refused:
        return refused
    run, err = _resolve_run(db, workspace_id, params)
    if err:
        return err
    task_edits = params.get("task_edits")
    if not isinstance(task_edits, list) or not task_edits:
        return {"success": False, "error": "task_edits must be a non-empty list"}
    from services.coordinator_service import CoordinatorService

    actor_id = _actor(params)
    try:
        updated = CoordinatorService().update_mission_plan(db, run.id, actor_id, task_edits)
        return _ok(updated, "plan updated")
    except ValueError as e:
        return {"success": False, "error": str(e)}
    except Exception as e:  # pragma: no cover - defensive
        logger.error("[Missions] update_mission_plan failed: %s", e, exc_info=True)
        return {"success": False, "error": "Failed to update mission plan."}
