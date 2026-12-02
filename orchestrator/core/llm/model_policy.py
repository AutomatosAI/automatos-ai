"""
Model policy — which models may occupy the orchestrator (Auto) seat.

PRD-223 Wave 0: the 2026-07-31 incident put an unvetted model in Auto's chair
through a route with zero validation. This module is the interim policy gate:
a quarantine denylist plus an optional strict allowlist, both runtime-tunable
via ``system_settings(category='model_policy')``. Wave 1 replaces these lists
with per-model approval rows on ``WorkspaceModel``; the call sites stay.

Semantics (decided PRD-223 §2 / D2):
- Quarantined model for the orchestrator role → BLOCKED (fail-closed).
- Allowlist empty → any non-quarantined model passes (quarantine-only mode).
- Allowlist non-empty → strict mode: only listed models pass.
- Policy storage unreadable → ALLOW and log an error (fail-open on infra
  failure only — Auto degrades to a trusted brain elsewhere, never to a dead
  chat because the settings table hiccuped).
"""

import json
import logging
from typing import List, Optional, Tuple

from core.llm.model_policy_install import check_install_chat_model

logger = logging.getLogger(__name__)

MODEL_POLICY_CATEGORY = "model_policy"
ORCHESTRATOR_QUARANTINE_KEY = "orchestrator_quarantine"
ORCHESTRATOR_ALLOWLIST_KEY = "orchestrator_allowlist"

# PRD-223 D4: the fixed role taxonomy (v1). A model is granted roles by the
# promotion gate; 'orchestrator' is the highest-trust seat (Auto).
MODEL_ROLES = (
    "orchestrator",   # primary Auto — highest trust requirement
    "research",       # can explore, must cite
    "drafting",       # can write, no tools
    "coding",         # task-scoped, repo-aware
    "background",     # low-risk summaries / classification
    "experimental",   # quarantined sandbox
)


def _load_model_list(key: str) -> List[str]:
    """Read a JSON-list setting from model_policy; [] on missing or malformed."""
    from core.llm.manager import get_system_setting

    raw = get_system_setting(MODEL_POLICY_CATEGORY, key, "[]")
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, TypeError):
        logger.error(
            "model_policy.%s is not a valid JSON list (%r) — treating as empty",
            key, raw,
        )
        return []
    if not isinstance(value, list):
        logger.error(
            "model_policy.%s must be a JSON list, got %s — treating as empty",
            key, type(value).__name__,
        )
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def check_orchestrator_model(model_id: str, *, provider: Optional[str] = None) -> Tuple[bool, str]:
    """Return (allowed, reason) for a model occupying the orchestrator seat.

    PRD-284: the install-wide model lock runs FIRST and fails closed — it reads
    environment config, never storage, and never inherits storage-unreadable ALLOW.
    """
    candidate = (model_id or "").strip()
    if not candidate:
        return False, "no model id supplied"

    install_allowed, install_reason = check_install_chat_model(provider, candidate)
    if not install_allowed:
        return False, install_reason

    quarantined = _load_model_list(ORCHESTRATOR_QUARANTINE_KEY)
    if candidate in quarantined:
        return False, (
            f"model '{candidate}' is quarantined for the orchestrator role "
            "(model_policy.orchestrator_quarantine)"
        )

    allowlist = _load_model_list(ORCHESTRATOR_ALLOWLIST_KEY)
    if allowlist and candidate not in allowlist:
        return False, (
            f"model '{candidate}' is not on the orchestrator allowlist "
            "(model_policy.orchestrator_allowlist is in strict mode)"
        )

    return True, "allowed"


def _check_workspace_approval_row(
    db,
    workspace_id,
    candidate: str,
    *,
    orchestrator_seat: bool,
    provider: Optional[str],
) -> Optional[Tuple[bool, str]]:
    """Evaluate a workspace's ``WorkspaceModel`` row; returns ``None`` to defer to platform policy."""
    from core.llm.model_size import not_own_server_clause, provider_slug, route_clause
    from core.models.core import LLMModel, WorkspaceModel

    # PRD-236 W1: the same vendor id may be installed once per serving
    # provider; when the caller knows the route, judge THAT row. PRD-285 §5.4:
    # on own_server only the row for the server that serves this workspace, and
    # with no route never an own_server row.
    route = provider_slug(provider) if provider else None
    by_name_only = () if route else (not_own_server_clause(),)
    q = (
        db.query(WorkspaceModel)
        .join(LLMModel, WorkspaceModel.model_id == LLMModel.id)
        .filter(
            WorkspaceModel.workspace_id == workspace_id,
            LLMModel.model_id == candidate,
            *by_name_only,
        )
    )
    if route:
        q = q.filter(route_clause(db, route, workspace_id))
    row = q.first()
    if row is None:
        return None
    if getattr(row, "approval_status", None) == "quarantined":
        return False, (
            f"model '{candidate}' is quarantined in this workspace "
            "(workspace_models.approval_status)"
        )
    if orchestrator_seat:
        roles = list(getattr(row, "approved_roles", None) or [])
        if roles and "orchestrator" not in roles:
            return False, (
                f"model '{candidate}' is not approved for the "
                f"orchestrator role in this workspace (approved roles: {roles})"
            )
    return None


def check_model_for_agent(
    db,
    workspace_id,
    model_id: str,
    *,
    orchestrator_seat: bool,
    provider: str = None,
) -> Tuple[bool, str]:
    """Full W1 predicate: install lock + workspace approval row + platform policy.

    Layering (PRD-223 Q5 / PRD-284 US-103 — a workspace may further RESTRICT,
    never loosen):
    - The install-wide lock runs first and ALWAYS fails closed.
    - A workspace row with ``approval_status='quarantined'`` blocks the model
      for every agent in that workspace.
    - For the orchestrator seat, a workspace row with a non-empty
      ``approved_roles`` that omits 'orchestrator' blocks; an absent row or
      empty list defers to platform policy.
    - The platform quarantine/allowlist (``check_orchestrator_model``) always
      runs for the orchestrator seat — workspace grants cannot override it.
    - Approval-row lookup errors fail OPEN to platform policy (infra failure
      must not dead-chat Auto); policy matches themselves fail CLOSED.
    """
    candidate = (model_id or "").strip()
    if not candidate:
        return False, "no model id supplied"

    # PRD-284 US-103: outermost install lock is ALWAYS fail-closed (runs before
    # any DB lookup so storage errors can never weaken it).
    install_allowed, install_reason = check_install_chat_model(provider, candidate)
    if not install_allowed:
        return False, install_reason

    try:
        ws_verdict = _check_workspace_approval_row(
            db, workspace_id, candidate, orchestrator_seat=orchestrator_seat, provider=provider,
        )
        if ws_verdict is not None:
            return ws_verdict
    except Exception as exc:  # noqa: BLE001 — fail open to platform policy on storage error
        logger.error(
            "model approval lookup failed for '%s' in workspace %s: %s",
            candidate, workspace_id, exc,
        )

    if orchestrator_seat:
        return check_orchestrator_model(candidate, provider=provider)
    return True, "allowed"
