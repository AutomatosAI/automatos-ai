"""Policy plane — the one typed chokepoint (PRD-174 Step 2, F085/F060).

`PolicyGate.check()` is the single enforcement point every tool call on every
surface passes through when the plane is on. It folds together, for *all* tools
(not just `platform_*`), the guardrails that today are scattered across router
deps, action-registry flags and the mission approval engine — and that
Composio / workspace / registry tools bypass entirely (`unified_executor`
routes them around the gate stack).

What the gate evaluates, in order (deny > ask > allow — first blocking wins):

1. **Super-admin gate** (fail-closed) — `super_admin_only` actions: only a
   literal ``system_role == 'super_admin'`` caller passes. (F043 helper.)
2. **Admin gate** — `admin_only` actions require the *caller's own* admin role
   (F014); the "agents inherit admin from the workspace owner" fallback is an
   explicit, default-OFF workspace policy, not an implicit workspace-has-an-
   admin flip.
3. **Budget admission** (F086 + F059) — model-aware pre-call spend check against
   the workspace budget; over budget ⇒ ask/deny with errors-as-data.
4. **Act-vs-ask routing** (Balanced, §5) — destructive / external side-effect /
   publish ⇒ ask (PRD-163 card/row); read / low-risk-internal ⇒ auto. Skipped
   when the workspace is dialled to full autonomy (the auto dial) — that path
   still can't satisfy the super-admin gate or the destructive backstop, both
   of which live in `platform_executor` downstream.

The gate does NOT re-implement the PRD-140 hierarchy check or the per-(workspace,
agent) rate limiter — those stay in `platform_executor` for platform actions and
remain authoritative. The gate is the *universal* layer on top, so external
tools stop being ungoverned.

Returns a :class:`~modules.policy.types.Verdict`. Callers execute only on
allow; deny/ask stop the call and surface `verdict.error` (errors-as-data) as
tool content the model reads.

SQLAlchemy / registry imports are lazy so this loads stdlib-only for unit tests;
`check()` needs a live `db` only to price budgets and read the workspace policy.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

from core.security.room_turn import NO_ONE_TO_ASK, current_room_turn, in_a_room_turn, nobodys_authority
from modules.policy import budget as _budget
from modules.policy import policy_document as _policy_doc
from modules.policy import pricing as _pricing
from modules.policy import roles as _roles
from modules.policy.types import Decision, PolicyError, Verdict

logger = logging.getLogger(__name__)


# PRD-289 §5.11: what a room's later run answers where the gate would ask: nobody is there to approve.
NO_ONE_TO_ASK_CODE = "no_one_to_ask"


def _as_the_asker(caller_context: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The context the admin gate judges: in a room's live turn, the person the turn is for (the mark's asker), as
    the platform executor judges them (``room_reads.asker_is_an_admin``). A room's later run never reaches here: no
    one is an admin there (``_no_admin_in_a_later_run``). Unchanged on any other turn."""
    turn = current_room_turn()
    if turn is None:
        return caller_context
    return {**(caller_context or {}), "driving_user_id": turn.asker_id}


def _system_role(caller_context: Optional[Dict[str, Any]]) -> Optional[str]:
    """The caller's server-side system role, as the super-admin gate reads it: none in a room's later run, which
    runs with nobody's authority (PRD-289: a later run reads and reports), nor in a turn a product's end user asked
    for (PRD-303 D4)."""
    if nobodys_authority():
        return None
    return (caller_context or {}).get("system_role")


def _no_admin_in_a_later_run(tool_name: str) -> Verdict:
    """In a room's later run no one is an admin: refused before any judgement or fallback (``agents_inherit_admin``,
    the full-autonomy dial)."""
    return Verdict.deny(PolicyError(
        code="admin_required",
        message_for_model=f"Action '{tool_name}' requires admin. A room's scheduled run has no one's admin authority.",
        remediation="Ask in the room, where a person can do this.", retryable=False))


def _no_one_to_ask_later(verdict: Verdict) -> Verdict:
    """In a room's later run, and in a turn an end user asked for (PRD-303), an ask is a refusal: no card is waited
    on, nobody of the workspace is there to answer it."""
    if verdict.decision is not Decision.ASK or not nobodys_authority():
        return verdict
    return Verdict.deny(PolicyError(code=NO_ONE_TO_ASK_CODE, message_for_model=NO_ONE_TO_ASK,
                                    remediation="Ask in the room, where a person can say yes.", retryable=False))


@dataclass(frozen=True)
class ToolCall:
    """The subject of a policy decision — one tool call, tenant-scoped.

    Deliberately small and typed so the gate has no dependency on the caller's
    request shape.
    """

    tool_name: str
    parameters: Dict[str, Any]
    workspace_id: Any
    agent_id: Optional[int] = None
    caller_context: Optional[Dict[str, Any]] = None
    # Optional model-aware budget inputs for the pending call (F086/F059). When
    # a caller knows the model + token estimate it passes them; otherwise the
    # budget check uses spend-to-date only (still catches an already-over budget).
    model_id: Optional[str] = None
    # PRD-285 §5.8: the serving provider of that model, when the caller knows it. A provider
    # that bills nothing prices the call at 0 whatever another route of the same name costs.
    model_provider: Optional[str] = None
    est_input_tokens: int = 0
    est_output_tokens: int = 0
    # PRD-192 S1: the EXECUTOR's knowledge of whether this call is a Composio
    # action (it routes per-action SDK names like GMAIL_SEND_EMAIL via its
    # `composio_actions` dict / registry metadata — names the gate's prefix
    # check cannot recognise). ``None`` ⇒ the gate falls back to the prefix.
    is_composio: Optional[bool] = None
    # What the executor knows the action does when the registry defines no such action: ``"read"``
    # for a connected app's action that only reads (``composio_reads.read_level``).
    permission_level: Optional[str] = None


class PolicyGate:
    """Stateless evaluator. Construct per-request with the live `db` session."""

    def __init__(self, db: Any) -> None:
        self.db = db

    # -- public API --------------------------------------------------------

    def check(self, call: ToolCall) -> Verdict:
        """Evaluate one tool call. Returns the merged verdict (deny > ask > allow)."""
        doc = _policy_doc.load_policy_document(self.db, call.workspace_id)
        action_def = self._lookup_action(call.tool_name)
        # PRD-192 S1: the caller's hint wins (the executor knows its per-action
        # Composio routing); the prefix check is only the fallback — otherwise
        # SDK per-action sends classify internal_write and auto-run under
        # Balanced even with the plane ON.
        is_composio = (
            call.is_composio
            if call.is_composio is not None
            else self._is_composio(call.tool_name)
        )

        # 1) super-admin gate (fail-closed) — highest precedence.
        if action_def is not None and getattr(action_def, "super_admin_only", False):
            role = _system_role(call.caller_context)
            if not _roles.is_super_admin(role):
                return Verdict.deny(
                    PolicyError(
                        code="super_admin_required",
                        message_for_model=(
                            f"Action '{call.tool_name}' is restricted to the platform "
                            "super admin (observability tier)."
                        ),
                        remediation="This action cannot be taken by an agent or workspace user.",
                        retryable=False,
                    )
                )

        # 2) admin gate — caller's own role (F014). The workspace-owner fallback
        #    is gated behind the explicit, default-OFF `agents_inherit_admin`.
        if action_def is not None and getattr(action_def, "admin_only", False):
            admin_verdict = self._admin_gate(call, doc)
            if admin_verdict.decision is Decision.DENY:
                return admin_verdict

        # 3) budget admission (model-aware). May deny (hard ceiling breach).
        budget_verdict = self._budget_gate(call)
        if budget_verdict.decision is not Decision.ALLOW:
            return budget_verdict

        # 4) act-vs-ask routing under the workspace posture (Balanced by default).
        route_verdict = self._route_gate(call, doc, action_def, is_composio)
        return _no_one_to_ask_later(route_verdict)

    # -- gate stages -------------------------------------------------------

    def _admin_gate(self, call: ToolCall, doc: _policy_doc.PolicyDocument) -> Verdict:
        if nobodys_authority():  # a later run, or a turn an end user asked for (PRD-303): no one is an admin
            return _no_admin_in_a_later_run(call.tool_name)
        ctx = _as_the_asker(call.caller_context)
        # Full autonomy: Auto runs as admin (the existing dial). Kept here so the
        # gate matches platform_executor's admin path when the flag is on.
        # PRD-289 §5.6: in a room's turn the dial makes no one an admin.
        if self._dial_applies(call.workspace_id):
            return Verdict.allow("full-autonomy: agent runs as admin")

        if ctx is not None:
            # F145: an admin is the person the call is made for (an active
            # owner/admin of this workspace, read fresh, or the server-side
            # super_admin role), the executor's predicate too. The chat's context
            # never carries a workspace_role, so reading one made owners non-admin.
            from core.security.driving_user import driver_is_workspace_admin

            if driver_is_workspace_admin(self.db, call.workspace_id, ctx):
                return Verdict.allow("the call is made for a workspace owner/admin")
            # Explicit non-admin caller — deny (F014: no workspace-has-an-admin flip).
            return Verdict.deny(
                PolicyError(
                    code="admin_required",
                    message_for_model=(
                        f"Action '{call.tool_name}' requires workspace admin or owner role."
                    ),
                    remediation="Ask a workspace admin to perform this, or escalate.",
                    retryable=False,
                )
            )

        # No caller identity (heartbeat / agent factory). Only the explicit,
        # default-OFF workspace policy lets an agent inherit admin here (F014).
        if doc.agents_inherit_admin and self._workspace_has_admin_owner(call.workspace_id):
            return Verdict.allow("agents_inherit_admin policy on + workspace has admin owner")
        return Verdict.deny(
            PolicyError(
                code="admin_required",
                message_for_model=(
                    f"Action '{call.tool_name}' requires admin. No admin caller identity "
                    "and this workspace does not grant agents inherited admin."
                ),
                remediation="Enable the 'agents inherit admin' workspace policy, or run as an admin.",
                retryable=False,
            )
        )

    def _budget_gate(self, call: ToolCall) -> Verdict:
        projected_cost = 0.0
        if call.model_id and (call.est_input_tokens or call.est_output_tokens):
            priced = _pricing.estimate_route_cost_usd(
                self.db, call.model_id, call.model_provider, call.est_input_tokens, call.est_output_tokens
            )
            projected_cost = priced or 0.0
        decision = _budget.check_budget(
            self.db,
            call.workspace_id,
            projected_cost_usd=projected_cost,
            projected_tokens=call.est_input_tokens + call.est_output_tokens,
        )
        if decision.allowed:
            return Verdict.allow(decision.reason)
        return Verdict.deny(
            PolicyError(
                code="budget_exceeded",
                message_for_model=(
                    f"This call would exceed the workspace budget: {decision.reason}."
                ),
                remediation=(
                    "Raise the workspace budget ceiling, wait for the window to roll "
                    "over, or ask a human to approve the overage."
                ),
                retryable=False,
            ),
            reason=decision.reason,
        )

    def _route_gate(
        self,
        call: ToolCall,
        doc: _policy_doc.PolicyDocument,
        action_def: Any,
        is_composio: bool,
    ) -> Verdict:
        # PRD-192 S5 (locked #6) — the HUMAN-DIRECT actor rule: a request a
        # human makes directly through an API surface (widget email send is
        # the concrete case) satisfies the ask gate BY ITSELF — the click is
        # the approval. Only the act-vs-ask routing is bypassed: the budget
        # gate (stage 3) already ran, the audit row still records the call,
        # and agent-initiated calls on the same lane carry no marker and
        # still ask.
        if (call.caller_context or {}).get("actor_type") == "user_direct":
            return Verdict.allow("human-direct request — ask satisfied by the caller")

        # Full autonomy short-circuits the ask routing (auto dial). The
        # destructive backstop + super-admin gate are unaffected (they ran
        # above / run downstream in platform_executor). PRD-289 §5.6: in a
        # room's turn the dial skips no card: it is raised, for the asker.
        if self._dial_applies(call.workspace_id):
            return Verdict.allow("full-autonomy: act without asking")

        permission_level = getattr(action_def, "permission_level", None) or call.permission_level
        category = str(getattr(action_def, "category", "") or "")
        connector_confirmation = (
            bool(getattr(action_def, "requires_confirmation", False))
            and category.startswith(("partner:", "mcp:"))
        )
        risk = _policy_doc.classify_action(
            call.tool_name,
            permission_level=permission_level,
            is_composio=is_composio,
            action_def=action_def,
        )
        route = doc.route_for(risk)
        if route == "auto" and not connector_confirmation:
            return Verdict.allow(f"posture={doc.posture} routes {risk} to auto")
        return Verdict.ask(
            PolicyError(
                code="approval_required",
                message_for_model=(
                    f"Action '{call.tool_name}' ({risk}) requires human approval under "
                    f"the workspace's {doc.posture} policy. It has NOT been executed."
                ),
                remediation=(
                    "A human must approve this in the approval card/queue before it runs."
                ),
                retryable=True,
            ),
            reason=f"posture={doc.posture} routes {risk} to ask",
        )

    # -- lazy lookups (DB / registry) --------------------------------------

    def _lookup_action(self, tool_name: str) -> Any:
        """Resolve the ActionDefinition for a platform action, or None.

        Handles both the ``platform_execute`` meta-tool (action nested in
        params) — not seen here, callers pass the resolved action name — and
        direct ``platform_*`` names. Non-platform tools return None.
        """
        try:
            from modules.tools.discovery import get_action_registry

            return get_action_registry().get(tool_name)
        except Exception:
            return None

    @staticmethod
    def _is_composio(tool_name: str) -> bool:
        """Prefix-based FALLBACK only (PRD-192 S1): callers that know better
        (the executor's `composio_actions` / registry metadata) pass the
        ``ToolCall.is_composio`` hint, which takes precedence in ``check()``."""
        name = (tool_name or "")
        return name.startswith("composio_") or name == "composio_execute"

    def _dial_applies(self, workspace_id: Any) -> bool:
        """Whether the full-autonomy dial is on for this call: never in a room's turn (PRD-289 §5.6)."""
        return not in_a_room_turn() and self._full_autonomy(workspace_id)

    def _full_autonomy(self, workspace_id: Any) -> bool:
        try:
            from core.services.auto_autonomy import is_full_autonomy

            return bool(is_full_autonomy(self.db, workspace_id))
        except Exception:
            logger.warning(
                "[policy.gate] autonomy read failed for workspace=%s — supervised",
                workspace_id, exc_info=True,
            )
            return False

    def _workspace_has_admin_owner(self, workspace_id: Any) -> bool:
        try:
            from core.workspaces.models import WorkspaceMember

            with self.db.begin_nested():  # a failed probe never poisons the caller's transaction
                member = (
                    self.db.query(WorkspaceMember)
                    .filter(
                        WorkspaceMember.workspace_id == workspace_id,
                        WorkspaceMember.role.in_(("owner", "admin")),
                        WorkspaceMember.is_active.is_(True),
                    )
                    .first()
                )
            return member is not None
        except Exception:
            logger.warning(
                "[policy.gate] workspace-admin-owner read failed for %s",
                workspace_id, exc_info=True,
            )
            return False
