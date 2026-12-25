"""PRD-193 (P2-12) — tool-call approval grants: the ask finally has a "yes".

One shared seam between the confirmation gate and the PRD-181 grant substrate:

* ``tool_call_subject_id`` / ``params_hash`` — the deterministic call key. The
  hash covers the canonical **model-provided** params only (server-injected
  ``_``-prefixed plumbing like ``_agent_id`` is stripped), so the ask, the
  human's approval, and the retried call all land on the SAME subject.
* ``issue_tool_grant``   — at the ask, create (or reuse) a PENDING
  ``ApprovalGrant`` scoped ``tool_call`` and announce it to the workspace's
  humans on non-chat lanes (chat sees the S3 card live — no double-notify).
* ``attach_ask_grant``   — enrich the executor's ask return with ``grant_id``,
  ``risk_class`` and the AI-Act oversight fields the S3 card renders.
* ``consume_tool_grant`` — immediately before the confirmation return, resolve
  an authorising grant for the same subject: GRANTED + unexpired + params-hash
  equality ⇒ the gate opens. Destructive grants are single-use — retired on use
  via ``revoke_grant(..., revoked_by="system:consumed")`` (locked decision:
  destructive ⇒ single-use exact-params; write-class ⇒ TTL window per call-key
  on the existing 24h ``APPROVAL_GRANT_TTL_SECONDS``).

Fail-safe posture (the whole point of this gate): every error on the issue or
consult side lands on the ask — never an exception, never an execution. This
module therefore never raises into the executor.

Subject-first by design: PRD-192's policy-plane ``ask`` verdicts route through
this same seam later (workspace + action + canonical params — no per-surface
fork). Reuses PRD-181's model/service wholesale: no new table, no migration,
no new config key.
"""
from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import logging
from typing import Any, Dict, Optional, Set
from uuid import UUID

logger = logging.getLogger(__name__)

# Actor ref recorded when a single-use (destructive) grant is retired on use.
GRANT_CONSUMED_BY = "system:consumed"
# F179 (the TESTER's call): a write whose effect cannot be taken back is
# single-use too — one yes, one public link. Other write grants keep the TTL.
SINGLE_USE_ACTIONS = frozenset({"workspace_get_public_url"})

# Strong refs to fire-and-forget notification tasks (the board_approval /
# api/webhooks.py background-task idiom) so the loop cannot GC them mid-flight.
_NOTIFY_TASKS: Set["asyncio.Task"] = set()

# caller_context keys snapshotted into ``details`` so the S4 resume re-dispatch
# reproduces the original call's identity/telemetry posture — nothing more.
_CALLER_SNAPSHOT_KEYS = (
    "user_id",
    "driving_user_id",  # F133: a resumed playbook edit is still made for its person
    "system_role",
    "conversation_id",
    "turn_id",
)


# ---------------------------------------------------------------------------
# The deterministic call key (pure)
# ---------------------------------------------------------------------------

def canonical_params(params: Any) -> Dict[str, Any]:
    """The model-provided view of a call's params.

    Server-injected plumbing (``_agent_id``, ``_agent_name``, ``_created_by``,
    …) is stripped so the ask and the retry produce the same key regardless of
    which lane injected what.
    """
    if not isinstance(params, dict):
        return {}
    return {k: v for k, v in params.items() if not str(k).startswith("_")}


def params_hash(params: Any) -> str:
    """Stable hash of the canonical params (sorted-key JSON, sha256)."""
    canon = canonical_params(params)
    try:
        raw = json.dumps(canon, sort_keys=True, default=str)
    except Exception:  # pragma: no cover - json.default=str makes this rare
        raw = str(sorted(canon.items(), key=lambda kv: str(kv[0])))
    return hashlib.sha256(raw.encode("utf-8", "ignore")).hexdigest()


def tool_call_subject_id(workspace_id: UUID | str, action: str, params: Any) -> str:
    """Deterministic ``subject_id`` for a tool call: workspace + action + params.

    Human-readable prefix (the action) + digest — fits the 255-char column and
    keeps the P2-15 approvals queue debuggable. PRD-289 §5.6: a call made in a
    room's turn is keyed by the room and its asker too (``asked_in_a_room``).
    PRD-299 US-202: a call made on a server key's turn is keyed by its key too
    (``asked_by_a_key``).
    """
    digest = hashlib.sha256(
        "|".join([str(workspace_id), str(action or ""), params_hash(params), *asked_in_a_room(),
                  *asked_by_a_key()]).encode("utf-8", "ignore")
    ).hexdigest()
    return f"{action}:{digest[:32]}"


def asked_in_a_room() -> list:
    """PRD-289 §5.6: in a room's turn, the room and the asker, so the same call another member's mention
    makes there raises its own card and is never answered by, or run on, theirs; [] in any other turn,
    whose key is unchanged. The resume of a room's card runs under the same mark
    (``services.rooms.approvals.runs_in_its_room``), so its retry lands on its own card. A room's later run is
    keyed apart again (``later``): a yes given in the live turn is never consumed by work that runs later, which
    raises no card of its own (``no_one_to_ask``)."""
    from core.security.room_turn import current_room_turn

    turn = current_room_turn()
    if turn is None:
        return []
    asker = f"asker:eu:{turn.end_user_record_id}" if turn.end_user_record_id is not None else f"asker:{turn.asker_id}"
    return [f"room:{turn.room_id}", asker, *(["later"] if turn.later else [])]


def asked_by_a_key() -> list:
    """PRD-299 US-202: on a server key's turn, the key (its principal, server-set), so its ask is its own card:
    a person's yes to the same call in their chat never opens it, nor does another key's; [] in any other turn,
    whose key is unchanged. The resume of a key's card runs on the same key's turn
    (``services.mcp_server.runner.resume_for_key``), so it lands on that card."""
    from modules.tools.execution.key_asks import asking_key

    principal = asking_key()
    return [f"key:{principal}"] if principal else []


def no_one_to_ask() -> bool:
    """PRD-289 §5.11: whether this is a room's later run (``core.security.room_turn``'s ``later``), or (PRD-303) a
    room turn a product's end user asked for. Nobody of the workspace is there to answer a card or a question, so
    no call is parked on one: every card for a tool call is raised through ``attach_ask_grant`` or
    ``issue_tool_grant``, and both refuse here."""
    from core.security.room_turn import nobodys_authority

    return nobodys_authority()


def refused_with_no_one_to_ask(action: str) -> Dict[str, Any]:
    """The answer of a call that would wait for a person's yes in a room's later run: refused, nothing parked."""
    from core.security.room_turn import NO_ONE_TO_ASK, NO_ONE_TO_ASK_REASON
    from modules.tools.execution.owner_reasons import refused

    logger.info("[tool_grants] %s refused in a room's later run: no one is there to say yes", action)
    return {**refused(NO_ONE_TO_ASK, NO_ONE_TO_ASK_REASON), "action": action}


def _risk_class_for(action: str, permission_level: Optional[str]) -> str:
    """Pure risk classification (policy_document.classify_action), fail-safe."""
    try:
        from modules.policy.policy_document import classify_action

        return classify_action(action, permission_level=permission_level)
    except Exception:  # pragma: no cover - classifier is pure; import guard only
        logger.warning("[tool_grants] risk classification failed for %s", action, exc_info=True)
        return "destructive" if permission_level == "destructive" else "internal_write"


def _lane_for(caller_context: Optional[Dict[str, Any]]) -> str:
    """Coarse lane marker for the details snapshot + notification routing.

    Chat threads ``conversation_id`` (consumers/chatbot build_tool_caller_context);
    board runs thread ``board_task_id``; everything else is the agent lane
    (heartbeat / scheduled / mission).
    """
    from modules.tools.execution.key_asks import KEY_LANE, asking_key

    if asking_key() is not None:  # PRD-299 US-202: a server key's ask, announced to the workspace's people
        return KEY_LANE
    ctx = caller_context or {}
    if ctx.get("conversation_id"):
        return "chat"
    if ctx.get("board_task_id") is not None:
        return "board"
    return "agent"


# ---------------------------------------------------------------------------
# Issue at the ask (S1)
# ---------------------------------------------------------------------------

def issue_tool_grant(
    db: Any,
    workspace_id: UUID | str,
    *,
    action: str,
    params: Any,
    permission_level: Optional[str] = None,
    description: Optional[str] = None,
    caller_context: Optional[Dict[str, Any]] = None,
    subject: str = "",
    question_md: Optional[str] = None,
) -> Optional[Any]:
    """Create (or reuse) the PENDING ``tool_call`` grant for this exact call.
    ``subject`` names what the call acts on (" on 'x.csv' (document #716)", F091);
    ``question_md`` is what its card shows the owner, the subject and the change
    (PRD-256 FX-008), and the approvals queue shows the same text.

    Returns the grant, or ``None`` on any failure — the caller returns the ask
    either way (the ask is the floor). Never raises. Caller owns the txn
    (mirrors the PRD-181 service: stage + flush, never commit). PRD-289: never in a
    room's later run, which nobody is there to answer (``no_one_to_ask``).
    """
    if no_one_to_ask():
        return None
    try:
        from core.models.approval_grants import SUBJECT_TOOL_CALL
        from core.services.approval_grants import create_grant
        from modules.tools.execution.stale_cards import the_pending_card

        subject_id = tool_call_subject_id(workspace_id, action, params)
        # Idempotent ask: the pending row (already announced on creation) is the
        # actionable thing, unless it lapsed or another chat raised it (N17-3, F439).
        existing = the_pending_card(db, workspace_id, subject_id, caller_context)
        if existing is not None:
            return existing

        risk_class = _risk_class_for(action, permission_level)
        lane = _lane_for(caller_context)
        said, asked = _the_keys_words(db, workspace_id)  # PRD-299 US-202: a server key's ask names the key

        grant = create_grant(
            db,
            workspace_id,
            subject_type=SUBJECT_TOOL_CALL,
            subject_id=subject_id,
            tool_name=action,
            risk_tier=risk_class,
            agent_id=_agent_id_of(params),
            reason=(
                f"{said}Confirmation required before running {action}{subject}: "
                f"{(description or 'gated platform action')[:200]}"
            ),
            question_md=question_md,
            # Flushed with the row (N17-3): a card read before the turn commits keeps its chat and lane.
            details={**_grant_details(action, params, description, caller_context or {}, lane),
                     **asked},
        )

        # PRD-193 S5: an ask that fires with nobody watching must not be
        # silent — announce the fresh pending grant on non-chat lanes (chat
        # renders the S3 card live in the conversation; don't double-notify).
        if lane != "chat":
            _notify_approval_pending(grant, workspace_id)

        return grant
    except Exception:
        logger.warning(
            "[tool_grants] grant issuance failed for %s (ask still returned)",
            action, exc_info=True,
        )
        return None


def _the_keys_words(db: Any, workspace_id: Any) -> tuple:
    """PRD-299 US-202: on a server key's turn, the words its card's reason opens with (the key's name) and what
    the grant's details record of the asking key; ("", {}) on any other turn."""
    from modules.tools.execution import key_asks

    asker = key_asks.the_asking_key(db, workspace_id)
    return key_asks.said_by(asker), key_asks.asked_by(asker)


def _agent_id_of(params: Any) -> Optional[int]:
    """The asking agent, from the server-injected ``_agent_id`` (or active room turn); None when there is none."""
    raw_agent = params.get("_agent_id") if isinstance(params, dict) else None
    if raw_agent is None:
        from core.security.room_turn import current_room_turn

        turn = current_room_turn()
        raw_agent = turn.agent_id if turn is not None else None
    try:
        return int(raw_agent) if raw_agent is not None else None
    except (TypeError, ValueError):
        return None


def _run_of_a_dashboard_call(action: str, ctx: Dict[str, Any]) -> Dict[str, str]:
    """PRD-300: the kind of the workspace's own work an agent asked to delete a dashboard on, so the call a person
    approves runs as that agent, and what it is made on, so its save names the people answerable for it; empty for
    a person's call, a key's and every other action's."""
    from modules.tools.discovery.dashboard_answerable import MAKER_WORK, work_of_the_call
    from modules.tools.discovery.dashboard_standing import MAKER_ACTIONS, RUN_KEY, unattended_run

    run = unattended_run(ctx) if action in MAKER_ACTIONS else None
    return {RUN_KEY: run, MAKER_WORK: work_of_the_call(action, ctx)} if run is not None else {}


def _grant_details(action: str, params: Any, description: Optional[str], ctx: Dict[str, Any],
                   lane: str) -> Dict[str, Any]:
    """The grant's ``details``: the exact call, its hash, the lane and the caller
    snapshot the S4 resume re-dispatches with."""
    from core.security.room_turn import current_room_turn

    caller_snapshot = {
        k: ctx.get(k) for k in _CALLER_SNAPSHOT_KEYS if ctx.get(k) is not None
    }
    caller_snapshot = {**caller_snapshot, **_run_of_a_dashboard_call(action, ctx)}
    details: Dict[str, Any] = {
        "action": action,
        "params": canonical_params(params),
        "params_hash": params_hash(params),
        "lane": lane,
        "action_description": (description or "")[:300],
    }
    if caller_snapshot:
        details["caller_context"] = caller_snapshot
    for key in ("conversation_id", "turn_id"):
        if ctx.get(key):
            details[key] = ctx.get(key)
    if ctx.get("board_task_id") is not None:
        details["board_task_id"] = ctx.get("board_task_id")
    turn = current_room_turn()
    if turn is not None:
        details["room_id"] = str(turn.room_id)
        if turn.message_id:
            from services.rooms.approvals import ROOM_MESSAGE_KEY

            details[ROOM_MESSAGE_KEY] = str(turn.message_id)
        if turn.followup_depth:
            details["approval_followup_depth"] = int(turn.followup_depth)
    return details


def enrich_ask_with_grant(ask: Dict[str, Any], grant: Any, *, risk_class: str) -> Dict[str, Any]:
    """Return the ask WITH the grant + AI-Act oversight fields attached (pure).

    Field names mirror the PRD-163/181 mission card payload (``risk_class`` /
    ``risk_tier`` / ``oversight_rationale`` / ``requires_approval``) so the S3
    ``tool_approval`` card renders through the same presentation.
    """
    oversight: Dict[str, Any]
    try:
        from modules.policy.ai_act import OversightTier, oversight_for_risk

        mapping = oversight_for_risk(risk_class)
        oversight = mapping.to_dict()
        if mapping.tier != OversightTier.HUMAN_IN_THE_LOOP:
            # A gated ask awaiting approval is human-in-the-loop by definition
            # (the write-class gated actions classify on-the-loop) — floor the
            # tier so the card never implies "no human oversight", the same
            # posture as the mission card's ``_mission_oversight``. The true
            # risk_class is kept; the rationale states the gated-ask reality.
            oversight["tier"] = OversightTier.HUMAN_IN_THE_LOOP.value
            oversight["rationale"] = (
                "This action is confirmation-gated: a human must approve it "
                "before it runs."
            )
            oversight["requires_approval"] = True
    except Exception:  # pragma: no cover - pure import; guard only
        oversight = {
            "risk_class": risk_class or "unknown",
            "tier": "human_in_the_loop",
            "rationale": "This action requires human approval before it runs.",
            "requires_approval": True,
        }
    return {
        **ask,
        "grant_id": getattr(grant, "id", None),
        "risk_class": oversight.get("risk_class", risk_class),
        "risk_tier": oversight.get("tier"),
        "oversight_rationale": oversight.get("rationale"),
        "requires_approval": True,
    }


def attach_ask_grant(
    db: Any,
    workspace_id: UUID | str,
    *,
    action: str,
    params: Any,
    ask: Dict[str, Any],
    permission_level: Optional[str] = None,
    description: Optional[str] = None,
    caller_context: Optional[Dict[str, Any]] = None,
    subject: str = "",
    question_md: Optional[str] = None,
) -> Dict[str, Any]:
    """Issue the grant and return the enriched ask; on ANY failure return the
    ask unchanged. The single fail-safe entry the confirmation gate calls. PRD-289:
    in a room's later run the call is refused instead, and no grant is made
    (``no_one_to_ask``)."""
    if no_one_to_ask():
        return refused_with_no_one_to_ask(action)
    from modules.tools.execution.key_asks import refused_over_the_cap

    over = refused_over_the_cap(db, workspace_id, action, params)  # PRD-299 US-202: a key's pending asks are capped
    if over is not None:
        return over
    try:
        grant = issue_tool_grant(
            db,
            workspace_id,
            action=action,
            params=params,
            permission_level=permission_level,
            description=description,
            caller_context=caller_context,
            subject=subject,
            question_md=question_md,
        )
        # A grant without a usable integer id cannot power the card — the
        # grant/deny endpoints key on it. Degraded stores (or fakes) that
        # yield id-less rows get the plain prose ask, never a dead card.
        if grant is None or not isinstance(getattr(grant, "id", None), int):
            return ask
        from modules.tools.execution.stale_cards import with_already_waiting
        from services.rooms.ticket_handoff import notify_room_of_tool_approval

        enriched = enrich_ask_with_grant(ask, grant, risk_class=_risk_class_for(action, permission_level))
        result = with_already_waiting(enriched, grant, caller_context)  # N17-3: a card an earlier turn raised
        if not result.get("already_waiting"):
            notify_room_of_tool_approval(db, caller_context, action)
        return result
    except Exception:  # pragma: no cover - issue/enrich already guard; belt & braces
        logger.warning("[tool_grants] ask enrichment failed for %s", action, exc_info=True)
        return ask


# ---------------------------------------------------------------------------
# Consume at the yes (S2)
# ---------------------------------------------------------------------------

def consume_tool_grant(
    db: Any,
    workspace_id: UUID | str,
    *,
    action: str,
    params: Any,
    permission_level: Optional[str] = None,
    single_use: bool = False,
) -> Optional[Any]:
    """Return the authorising grant for this exact call, or ``None``.

    Authorising = GRANTED + unexpired (``is_authorising``) + ``params_hash``
    equality (the grant authorises *the* call, not the tool). Destructive
    grants are single-use: retired here, on use, via ``revoke_grant`` with
    ``revoked_by="system:consumed"`` — reuse of the existing lifecycle, no new
    status, no schema change (locked decision 1). Write-class grants stay
    GRANTED for their TTL window per call-key.

    Never raises; any error ⇒ ``None`` ⇒ the ask stands. Fail-closed is the
    whole point — this gate fronts deletes / member removal / system settings.
    """
    try:
        from core.models.approval_grants import SUBJECT_TOOL_CALL
        from core.services.approval_grants import (
            find_active_grant,
            is_authorising,
            revoke_grant,
        )
        from modules.policy.policy_document import RISK_DESTRUCTIVE

        subject_id = tool_call_subject_id(workspace_id, action, params)
        grant = find_active_grant(
            db, workspace_id, subject_type=SUBJECT_TOOL_CALL, subject_id=subject_id
        )
        if grant is None or not is_authorising(grant):
            return None

        details = grant.details if isinstance(grant.details, dict) else {}
        if details.get("params_hash") != params_hash(params):
            # Params drifted from what the human approved — that is a new ask.
            return None

        stored_risk = grant.risk_tier or _risk_class_for(action, permission_level)
        # PRD-256 US-004: an owner-only call is single-use too (``single_use``): one click, one run.
        if single_use or stored_risk == RISK_DESTRUCTIVE or action in SINGLE_USE_ACTIONS:
            # Single-use: the yes covered exactly one execution. Review HIGH: two
            # calls both read it GRANTED and both ran. The row is now claimed:
            # locked for this transaction, and a concurrent call skips it and
            # gets the ask. A rolled-back transaction leaves the yes in place.
            from core.models.approval_grants import ApprovalGrant, GrantStatus

            claimed = (
                db.query(ApprovalGrant)
                .filter(ApprovalGrant.id == grant.id, ApprovalGrant.status == GrantStatus.GRANTED.value)
                .with_for_update(skip_locked=True)
                .first()
            )
            if claimed is None:
                return None
            revoke_grant(claimed, revoked_by=GRANT_CONSUMED_BY)
            db.flush()
            return claimed
        return grant
    except Exception:
        logger.warning(
            "[tool_grants] grant consult failed for %s — failing closed to the ask",
            action, exc_info=True,
        )
        return None


def give_back_unused(db: Any, grant_id: Any, result: Any) -> bool:
    """F179/F193: a single-use yes whose call did nothing — its result says
    ``success: False`` (the file was gone, a refusal after the gates, a handler
    that failed) — is given back, so the next call runs on it instead of asking
    again for what was never done."""
    if grant_id is None or not (isinstance(result, dict) and result.get("success") is False):
        return False
    return give_back_grant(db, grant_id)


def give_back_grant(db: Any, grant_id: Any) -> bool:
    """Undo this module's own consumption of a grant (``revoked_by`` is
    ``system:consumed``); a human's revoke or deny is never undone. Never raises."""
    if db is None or grant_id is None:
        return False
    try:
        from core.models.approval_grants import ApprovalGrant, GrantStatus

        grant = db.get(ApprovalGrant, grant_id)
        if grant is None or grant.status != GrantStatus.REVOKED.value or grant.revoked_by != GRANT_CONSUMED_BY:
            return False
        grant.status = GrantStatus.GRANTED.value
        grant.revoked_at = None
        grant.revoked_by = None
        db.flush()
        return True
    except Exception:
        logger.warning("[tool_grants] could not give back grant %s", grant_id, exc_info=True)
        return False


# ---------------------------------------------------------------------------
# Non-chat-lane notification (S5) — fire-and-forget, never blocks the ask
# ---------------------------------------------------------------------------

def _notify_approval_pending(grant: Any, workspace_id: UUID | str) -> None:
    """Schedule the ``approval_pending`` notification without blocking the gate.

    Mirrors ``services/board_approval``: dispatched off-transaction on the
    running loop with its own session; no loop (pure unit tests, sync callers)
    ⇒ skip silently. A dispatch fault never reaches the executor. F105 (4 Nov):
    the platform executor's gates now run on a threadpool thread, so the notice
    is scheduled on the loop's own thread (``on_the_event_loop``), never skipped.
    """
    from core.utils.background_tasks import on_the_event_loop

    on_the_event_loop(functools.partial(_start_approval_notice, grant, workspace_id))


def _start_approval_notice(grant: Any, workspace_id: UUID | str) -> None:
    """On the loop's thread: start the notice's dispatch; with no loop, nothing."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    try:
        task = loop.create_task(
            _dispatch_approval_pending(
                str(workspace_id),
                grant_id=getattr(grant, "id", None),
                tool_name=getattr(grant, "tool_name", None),
                risk_tier=getattr(grant, "risk_tier", None),
                reason=getattr(grant, "reason", None),
            )
        )
        _NOTIFY_TASKS.add(task)
        task.add_done_callback(_NOTIFY_TASKS.discard)
    except Exception:  # pragma: no cover - create_task on a live loop
        logger.warning("[tool_grants] approval_pending scheduling failed", exc_info=True)


async def _dispatch_approval_pending(
    workspace_id: str,
    *,
    grant_id: Any,
    tool_name: Optional[str],
    risk_tier: Optional[str],
    reason: Optional[str],
) -> None:
    """Dispatch ``approval_pending`` through the canonical notification seam.

    Owns its session: by the time the loop runs this, the creating caller's
    transaction is finished (and its session may be closed). The grant id rides
    ``link_id`` so the P2-15 approvals queue has a deep-link target. The
    dispatcher never commits, so this commits its bell row (closing the session
    alone would roll it back).
    """
    from core.database.database import SessionLocal
    from core.services.notification_dispatcher import NotificationDispatcher

    db = SessionLocal()
    try:
        message = reason or f"A gated action ({tool_name or 'platform action'}) is awaiting approval."
        if risk_tier:
            message = f"{message} [risk: {risk_tier}]"
        await NotificationDispatcher(db, workspace_id).dispatch(
            event_type="approval_pending",
            title=f"Approval needed: {tool_name or 'platform action'}",
            message=message,
            link_type="approval_grant",
            link_id=str(grant_id) if grant_id is not None else None,
            status="action_required",
        )
        db.commit()
    except Exception:
        logger.warning(
            "[tool_grants] approval_pending dispatch failed for grant %s",
            grant_id, exc_info=True,
        )
        db.rollback()
    finally:
        try:
            db.close()
        except Exception:  # pragma: no cover
            pass


__all__ = [
    "GRANT_CONSUMED_BY",
    "asked_by_a_key",
    "asked_in_a_room",
    "attach_ask_grant",
    "canonical_params",
    "consume_tool_grant",
    "enrich_ask_with_grant",
    "issue_tool_grant",
    "no_one_to_ask",
    "params_hash",
    "refused_with_no_one_to_ask",
    "tool_call_subject_id",
]
