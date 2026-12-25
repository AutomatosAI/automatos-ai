"""The pieces of ``handlers_board_tasks.create_board_task`` (platform_create_task).

Moved out of it unchanged in what they do, so the handler fits the 50-line rule
(``handlers_board_tasks`` is over 800 lines and does not grow): the review gate it keeps,
its planning data, the new row, a card's auto-approval, the note that a card waits in
Review, and the ASSIGN lane's supervision. The handler itself stages an assigned ticket's
consent before the commit that files it, so the dispatcher never claims the ticket first.

The board notices, the dispatcher wake and the consent stay in the handler's module,
where the tests that quiet them reach them; the auto-approval is handed the board notice.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

POST_NOT_FOUND = "not applied: this workspace has no blog post {post_id}, so nothing was published; the ticket waits in Review"
NOT_APPROVED = "not applied: the approval did not go through; the ticket waits in Review"

__all__ = [
    "assign_lane_supervision", "auto_approve_on_create", "files_under_its_own_ticket", "new_chat_ticket",
    "planning_data_of", "review_mode_or_refusal", "tell_the_owner_if_it_waits",
]


def files_under_its_own_ticket(handler: Handler) -> Handler:
    """``handler`` (platform_create_task) with its ``parent_task_id`` checked first, as the board's
    create checks it (``api.board_task_create.parent_ticket_id``): a whole number naming a ticket of
    this workspace, or none. Anything else is refused in plain words before anything is filed; a
    ticket of another workspace is refused as one that does not exist. Runs after a ticket's number
    is read as its id (``services.ticket_refs.by_ticket_number``)."""
    @functools.wraps(handler)
    async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        raw = (params or {}).get("parent_task_id")
        if raw is None or raw == "":  # none given ('' is none, as the ticket refs read it)
            return await handler(db, workspace_id, params if raw is None else {**params, "parent_task_id": None})
        from fastapi import HTTPException

        from api.board_task_create import parent_ticket_id

        try:
            parent_id = parent_ticket_id(db, workspace_id, raw)
        except HTTPException as refused:
            return {"success": False, "error": refused.detail}
        return await handler(db, workspace_id, {**params, "parent_task_id": parent_id})
    return wrapped


def review_mode_or_refusal(params: Dict[str, Any]) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """The review gate the new card keeps, or the refusal of a gate the board does not have."""
    # F180 (#1110): the review gate is kept as asked, never quietly made 'auto'.
    # 'human' was dropped because this tool took only 'auto' and 'manual'.
    from api.board_tasks import VALID_REVIEW_MODES, board_review_mode

    review_mode = "auto"
    if params.get("review_mode") is not None:
        review_mode = board_review_mode(params["review_mode"])
        if review_mode is None:
            return None, {"success": False, "error": (
                f"Invalid review_mode: {params['review_mode']!r}. Must be one of {sorted(VALID_REVIEW_MODES)}: "
                "'human' waits in Review for a person, 'llm' for a model, 'auto' closes it Done.")}
    return review_mode, None


def planning_data_of(params: Dict[str, Any]) -> Any:
    """The new card's planning data: the one given (minus server-only keys), or its approval action alone."""
    from services.rooms.ticket_handoff import strip_room_handoff

    planning_data = strip_room_handoff(params.get("planning_data"))
    if not planning_data and params.get("approval_action"):
        planning_data = {"approval_action": params["approval_action"]}
    return planning_data


def new_chat_ticket(
    workspace_id: Any, params: Dict[str, Any], *, title: str, description: str, assigned_agent_id: Optional[int],
    initial_status: str, planning_data: Any, review_mode: str, sla_deadline: Any,
) -> Any:
    """The card Auto files, built and not added. Filed in a room's turn, its source is the room (``room_source``).
    A tag only the module host gives (``module:<id>``, ``module-install``) that the call sent is dropped."""
    from core.models.core import BoardTask
    from modules.tools.discovery.room_ticket_rule import room_source
    from services.module_host.module_keys import without_host_tags

    return BoardTask(
        workspace_id=workspace_id,
        title=title,
        description=description,
        priority=params.get("priority", "medium"),
        assigned_agent_id=assigned_agent_id,
        status=initial_status,
        created_by_type="agent",
        created_by_id=str(params.get("_agent_id", "")),
        parent_task_id=params.get("parent_task_id"),
        tags=without_host_tags(params.get("tags", [])),   # a tag only the module host gives is never Auto's
        planning_data=planning_data,
        # PRD-234 S3: Auto can set the review gate and a due date when filing.
        review_mode=review_mode,
        sla_deadline=sla_deadline,
        **room_source(),
    )


def _published(db: Session, workspace_id: Any, post_id: Any) -> bool:
    """Whether the workspace's post ``post_id`` is published now; False when it has no such post."""
    from uuid import UUID

    from core.services.blog_service import BlogService

    return BlogService(db, workspace_id).publish_post(UUID(post_id)) is not None


def auto_approve_on_create(
    db: Session, workspace_id: Any, task: Any, planning_data: Any, params: Dict[str, Any],
    notify_board: Callable[..., None],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """The answer when the card's approval action ran at once, and the reason auto_approve was held (if any)."""
    # Auto-approve: execute the approval action immediately, skip human review.
    # F155: a public widget visitor's call is never an approval; PRD-289: neither is a call in a room.
    from core.security.room_turn import in_a_room_turn
    from core.security.surface import keyed_turn

    held_reason: Optional[str] = None
    if params.get("auto_approve"):
        if keyed_turn():
            held_reason = "not applied: a call from the public widget is no approval"
        elif in_a_room_turn():
            held_reason = "not applied: a call in a room is no approval"
    auto_approve = bool(params.get("auto_approve", False)) and held_reason is None
    if auto_approve and planning_data and planning_data.get("approval_action"):
        approval_action = planning_data["approval_action"]
        action_type = approval_action.get("type")
        try:
            if action_type == "publish_blog":
                if not _published(db, workspace_id, approval_action["post_id"]):
                    logger.warning("[BoardTasks] Task %s: the post to publish was not found", task.id)
                    return None, POST_NOT_FOUND.format(post_id=approval_action["post_id"])
                logger.info("[BoardTasks] Auto-approved publish_blog for task %s", task.id)
            task.status = "done"
            db.commit()
            # PRD-227 US-001: push the create (+immediate done) to Command Centres.
            notify_board(db, workspace_id, task.id, task.status, "task_created")
            db.commit()  # F119: the notice rides this commit
            return {
                "success": True,
                "task_id": task.id,
                "status": "done",
                "title": task.title,
                "auto_approved": True,
                "action_executed": action_type,
            }, held_reason
        except Exception as exc:  # noqa: BLE001 — logged; the card, saved already, waits in Review, and the answer says why
            if isinstance(exc, SQLAlchemyError):
                db.rollback()  # a session whose statement failed answers nothing more until it is rolled back
            logger.exception("[BoardTasks] Auto-approve failed for task %s", task.id)
            held_reason = NOT_APPROVED
    return None, held_reason


async def tell_the_owner_if_it_waits(
    workspace_id: Any, initial_status: str, title: str, description: str, planning_data: Any,
) -> None:
    """The workspace notice that a new card waits in Review for its approval."""
    # Send notification if task lands in review (approval gate)
    if initial_status == "review":
        try:
            from core.services.notification_service import send_workspace_notification
            action_type = (planning_data or {}).get("approval_action", {}).get("type", "")
            action_label = "publish blog post" if action_type == "publish_blog" else "review task"
            msg = f"[Approval Required] {title}\n{description}\nAction: {action_label}\nOpen the Board to approve or reject."
            await send_workspace_notification(str(workspace_id), msg)
        except Exception as notify_err:  # noqa: BLE001 — the notice is a courtesy; the card is filed
            logger.debug("[BoardTasks] Notification skipped: %s", notify_err)


def assign_lane_supervision(
    db: Session, workspace_id: Any, params: Dict[str, Any], task: Any, title: str, description: str,
    assigned_agent_id: Optional[int],
) -> Dict[str, Any]:
    """The answer's supervision fields for an ASSIGN-lane card; none for any other."""
    supervision: Dict[str, Any] = {}
    # PRD-224 US-005: an ASSIGN-lane assigned ticket is auto-supervised — attach a
    # run_and_report board_task watch here (in the create transaction path) so the
    # LLM cannot forget it. Gated on the server-injected, unspoofable _assign_lane
    # flag + an assigned agent; the AUTO_TICKET_WATCH dial is the actual switch.
    # A non-ASSIGN creation (heartbeat, recipe mirror, plain agent task) carries no
    # _assign_lane, so it attaches nothing.
    if params.get("_assign_lane") and assigned_agent_id:
        from config import config as _config

        if not _config.AUTO_TICKET_WATCH:
            supervision["supervised"] = False
            supervision["supervision"] = "not supervised (AUTO_TICKET_WATCH is off)"
        else:
            from modules.tools.discovery.handlers_watches import (
                _origin_chat_id,
                auto_create_ticket_watch,
            )

            watch = auto_create_ticket_watch(
                db,
                workspace_id,
                task_id=task.id,
                title=f"Ticket: {title}",
                success_criteria=description,
                created_by=(str(params["_created_by"]) if params.get("_created_by") else None),
                owner_agent_id=assigned_agent_id,
                origin_chat_id=_origin_chat_id(params),
            )
            if watch is not None:
                supervision["supervised"] = True
                supervision["watch_id"] = str(watch.id)
                supervision["supervision"] = "supervised — I'll report back here when it's done"
            else:
                # P224-RVW-6: the dial is ON but the watch did NOT attach —
                # auto_create_ticket_watch is fail-soft and returns None on any
                # internal error (a broken watcher must never break the ticket).
                # Confirm honestly instead of silently omitting the signal: the
                # ticket runs, but unwatched. The RVW-3 directive echoes this
                # 'supervision' field verbatim, so the user is never told a false
                # "I'll report back here". (A just-created task id can have no
                # pre-existing live watch, so None here is an attach failure — not
                # the idempotent already-watched case.)
                supervision["supervised"] = False
                supervision["supervision"] = "supervision unavailable — the ticket will run unwatched"
    return supervision
