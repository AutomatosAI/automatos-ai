"""Three-layer configurable approval independence for workflow & PDLC approvals (Track A / IDEA-050).

Layer 1 (Non-overridable org lock): ``ENTERPRISE_LOCK_INDEPENDENT_APPROVAL`` (``off``,
``production_and_sensitive``, or ``all``) on Enterprise; always ``off`` on Local and SaaS.
Layer 2 (Workspace default policy): ``pdlc_approval_settings`` (``flexible``,
``separate_when_sensitive``, or ``separate``), snapshotted per run and inherited when a
workflow approval step omits ``requester_may_approve``.
Layer 3 (Per-step toggle): explicit ``requester_may_approve`` boolean (checkbox in visual
editor) plus optional ``sensitivity`` tier (monotonic upgrade-only) and solo-workspace warnings.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Collection, Dict, List, Mapping, NamedTuple, Optional, Set

from core import editions
from core.models.pdlc_approvals import (
    APPROVAL_POLICY_FLEXIBLE,
    APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE,
)
from modules.policy.roles import workspace_has_permission
from services.workflow_engine.format.asks import asks
from services.workflow_engine.format.graph import Graph, changes
from services.workflow_engine.format.spec import Body, Catalogue, Step
from services.workflow_engine.people import Members, People

SENSITIVITY_STANDARD = "standard"
SENSITIVITY_SENSITIVE = "sensitive"
SENSITIVITY_PRODUCTION = "production"
SENSITIVITY_DESTRUCTIVE = "destructive"
SENSITIVITY_LEVELS = (
    SENSITIVITY_STANDARD,
    SENSITIVITY_SENSITIVE,
    SENSITIVITY_PRODUCTION,
    SENSITIVITY_DESTRUCTIVE,
)
SENSITIVE_TIERS = frozenset({
    SENSITIVITY_SENSITIVE,
    SENSITIVITY_PRODUCTION,
    SENSITIVITY_DESTRUCTIVE,
})
_SENSITIVITY_RANK: Mapping[str, int] = {
    SENSITIVITY_STANDARD: 0,
    SENSITIVITY_SENSITIVE: 1,
    SENSITIVITY_PRODUCTION: 2,
    SENSITIVITY_DESTRUCTIVE: 3,
}
_LOCK_RANK: Mapping[str, int] = {
    editions.LOCK_OFF: 0,
    editions.LOCK_PRODUCTION_AND_SENSITIVE: 1,
    editions.LOCK_ALL: 2,
}

APPROVAL_MODE_INDEPENDENT = "independent"
APPROVAL_MODE_HITL = "hitl"

_DESTRUCTIVE_RE = re.compile(r"(?<![a-z0-9])(destroy|delete|drop|purge|terminate|wipe|revoke)(?![a-z0-9])", re.I)
_PROD_RE = re.compile(r"(?<![a-z0-9])(prod|production|live|release|promote|deploy|rollout)(?![a-z0-9])", re.I)
_SENSITIVE_RE = re.compile(
    r"(?<![a-z0-9])(sensitive|secret|secrets|credential|credentials|rotate|security|iam|rbac)(?![a-z0-9])", re.I,
)
_PROD_ENV_VALUES = frozenset({"prod", "production", "live"})
_ENV_INPUT_KEYS = frozenset({"env", "environment", "stage", "target_env", "target_environment"})

InputResolver = Callable[[Mapping[str, Any]], Mapping[str, Any]]


class EffectiveApprovalDecision(NamedTuple):
    """Resolved approval posture for one approval slot."""

    asker_may: bool
    approval_mode: str
    org_lock_enforced: bool
    step_sensitivity: str
    policy_at_time: str


def sensitivity_rank(level: str) -> int:
    return _SENSITIVITY_RANK.get(level, 0)


def stricter_sensitivity(first: str, second: str) -> str:
    return first if sensitivity_rank(first) >= sensitivity_rank(second) else second


def stricter_org_lock(first: Optional[str], second: Optional[str]) -> str:
    """Return the stricter of two Layer 1 org lock modes (``off < production_and_sensitive < all``)."""
    left = first if first in _LOCK_RANK else editions.LOCK_OFF
    right = second if second in _LOCK_RANK else editions.LOCK_OFF
    return left if _LOCK_RANK[left] >= _LOCK_RANK[right] else right


def is_sensitive_tier(sensitivity: str) -> bool:
    return sensitivity in SENSITIVE_TIERS


def pdlc_risk_sensitivity(run_record: Optional[Mapping[str, Any]]) -> str:
    """Return the sensitivity floor implied by a recorded PDLC ``risk`` step in ``run.record``."""
    if not isinstance(run_record, Mapping):
        return SENSITIVITY_STANDARD
    steps = run_record.get("steps") if isinstance(run_record.get("steps"), Mapping) else run_record
    risk_entry = steps.get("risk") if isinstance(steps, Mapping) else None
    gave = risk_entry.get("gave") if isinstance(risk_entry, Mapping) else None
    if not isinstance(gave, Mapping):
        return SENSITIVITY_STANDARD
    tier = str(gave.get("tier") or "").strip().lower()
    if tier in SENSITIVITY_LEVELS and is_sensitive_tier(tier):
        return tier
    return SENSITIVITY_SENSITIVE if gave.get("is_sensitive") is True else SENSITIVITY_STANDARD


def _text_tier(text: str) -> Optional[str]:
    if not text:
        return None
    if _DESTRUCTIVE_RE.search(text):
        return SENSITIVITY_DESTRUCTIVE
    if _PROD_RE.search(text):
        return SENSITIVITY_PRODUCTION
    if _SENSITIVE_RE.search(text):
        return SENSITIVITY_SENSITIVE
    return None


def _highest_tier(candidates: Collection[str]) -> str:
    best = SENSITIVITY_STANDARD
    for tier in candidates:
        if sensitivity_rank(tier) > sensitivity_rank(best):
            best = tier
    return best


def _step_own_tier(
    step: Mapping[str, Any],
    *,
    filled_with: Optional[Mapping[str, Any]] = None,
    filled_inputs: Optional[InputResolver] = None,
) -> str:
    """Infer a step's tier monotonically from explicit tag, check/inputs, id, title, does, and sandbox."""
    candidates: List[str] = []
    explicit = step.get("sensitivity")
    if isinstance(explicit, str) and explicit in SENSITIVITY_LEVELS:
        candidates.append(explicit)
    given = filled_with if isinstance(filled_with, Mapping) else (
        step.get("with") if isinstance(step.get("with"), Mapping) else {}
    )
    for key, val in given.items():
        if str(key).lower() in _ENV_INPUT_KEYS and str(val).strip().lower() in _PROD_ENV_VALUES:
            candidates.append(SENSITIVITY_PRODUCTION)
    texts = [str(step.get("check") or ""), str(step.get("id") or ""), str(step.get("title") or ""), str(step.get("does") or "")]
    sandbox = step.get("sandbox")
    if isinstance(sandbox, Mapping):
        texts.extend([str(sandbox.get("app") or ""), str(sandbox.get("branch") or "")])
    for text in texts:
        if (tier := _text_tier(text)) is not None:
            candidates.append(tier)
    rep = step.get("repeat")
    if isinstance(rep, Mapping):
        for inner in rep.get("body", ()):
            if isinstance(inner, Mapping):
                inner_with = filled_inputs(inner) if filled_inputs is not None else None
                candidates.append(_step_own_tier(inner, filled_with=inner_with, filled_inputs=filled_inputs))
    return _highest_tier(candidates)


def _covered_steps(body: Body, step_id: str, checks: Optional[Catalogue]) -> List[Step]:
    """Return downstream steps gated by ``step_id`` (superseded only by a later approval that surely runs)."""
    graph = Graph(body)
    if step_id not in graph.steps:
        return []
    approval_ids = {sid for sid, st in graph.steps.items() if "approval" in st and sid != step_id}
    result: List[Step] = []
    for other_id in graph.order:
        if step_id not in graph.before(other_id):
            continue
        other = graph.steps[other_id]
        if "undoes" in other or "approval" in other:
            continue
        if any(
            step_id in graph.before(mid)
            and mid in graph.before(other_id)
            and graph.surely_ran(other_id, mid)
            for mid in approval_ids
        ):
            continue
        if checks is None or changes(other, checks):
            result.append(other)
    return result


def classify_step_sensitivity(
    body: Optional[Body],
    step: Mapping[str, Any],
    checks: Optional[Catalogue] = None,
    *,
    filled_inputs: Optional[InputResolver] = None,
) -> str:
    """Monotonically classify an approval step: explicit tags may elevate a tier, never downgrade an inferred tier."""
    own_with = filled_inputs(step) if filled_inputs is not None else None
    candidates: List[str] = [_step_own_tier(step, filled_with=own_with, filled_inputs=filled_inputs)]
    if body is not None and isinstance(step.get("id"), str):
        for downstream in _covered_steps(body, step["id"], checks):
            down_with = filled_inputs(downstream) if filled_inputs is not None else None
            candidates.append(_step_own_tier(downstream, filled_with=down_with, filled_inputs=filled_inputs))
    return _highest_tier(candidates)


def active_org_lock(org_lock: Optional[str] = None) -> str:
    return org_lock if org_lock is not None else editions.current().independent_approval_lock


def is_org_locked(sensitivity: str, org_lock: Optional[str] = None) -> bool:
    """True when Layer 1 locks this step to non-overridable independent (4-eyes) approval."""
    lock = active_org_lock(org_lock)
    if lock == editions.LOCK_ALL:
        return True
    if lock == editions.LOCK_PRODUCTION_AND_SENSITIVE:
        return is_sensitive_tier(sensitivity)
    return False


def org_lock_reason(sensitivity: str, org_lock: Optional[str] = None) -> Optional[str]:
    """Human-readable explanation when Layer 1 locks a step to independent approval."""
    lock = active_org_lock(org_lock)
    if lock == editions.LOCK_ALL:
        return "Locked by organisation policy (ENTERPRISE_LOCK_INDEPENDENT_APPROVAL=all)."
    if lock == editions.LOCK_PRODUCTION_AND_SENSITIVE and is_sensitive_tier(sensitivity):
        return (
            f"Locked by organisation policy (ENTERPRISE_LOCK_INDEPENDENT_APPROVAL=production_and_sensitive) "
            f"because this step is classified as {sensitivity}."
        )
    return None


def resolve_slot_independence(
    body: Optional[Body],
    step: Mapping[str, Any],
    *,
    explicit_asker_may: Optional[bool],
    workspace_policy: str,
    has_explicit_policy: bool,
    checks: Optional[Catalogue] = None,
    org_lock: Optional[str] = None,
    filled_inputs: Optional[InputResolver] = None,
    extra_sensitivity: str = SENSITIVITY_STANDARD,
) -> EffectiveApprovalDecision:
    """Resolve effective independence across Layer 1 (org lock), Layer 2 (workspace policy), and Layer 3 (step YAML)."""
    sensitivity = stricter_sensitivity(
        classify_step_sensitivity(body, step, checks, filled_inputs=filled_inputs),
        extra_sensitivity,
    )
    if is_org_locked(sensitivity, org_lock):
        return EffectiveApprovalDecision(
            asker_may=False,
            approval_mode=APPROVAL_MODE_INDEPENDENT,
            org_lock_enforced=True,
            step_sensitivity=sensitivity,
            policy_at_time=workspace_policy,
        )
    if explicit_asker_may is not None:
        asker_may = bool(explicit_asker_may)
    elif has_explicit_policy:
        if workspace_policy == APPROVAL_POLICY_FLEXIBLE:
            asker_may = True
        elif workspace_policy == APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE:
            asker_may = not is_sensitive_tier(sensitivity)
        else:
            asker_may = False
    else:
        asker_may = False
    mode = APPROVAL_MODE_HITL if asker_may else APPROVAL_MODE_INDEPENDENT
    return EffectiveApprovalDecision(
        asker_may=asker_may,
        approval_mode=mode,
        org_lock_enforced=False,
        step_sensitivity=sensitivity,
        policy_at_time=workspace_policy,
    )


def _eligible_people(
    members: Members, sources: Collection[str], addresses: Mapping[str, Optional[int]],
) -> Set[int]:
    people_view = People(members, addresses)
    return {uid for uid in members.roles if people_view.fits_any(uid, sources)}


def _can_assign_distinct(slots: List[List[int]]) -> bool:
    """True when every slot can be assigned a distinct eligible person."""
    given: Dict[int, int] = {}

    def give(slot_idx: int, seen: Set[int]) -> bool:
        for person in slots[slot_idx]:
            if person not in seen:
                seen.add(person)
                if person not in given or give(given[person], seen):
                    given[person] = slot_idx
                    return True
        return False

    return all(give(idx, set()) for idx in range(len(slots)))


def _collect_step_slots(
    body: Body,
    step: Step,
    members: Members,
    addresses: Mapping[str, Optional[int]],
    *,
    workspace_policy: str,
    has_explicit_policy: bool,
    checks: Optional[Catalogue],
    org_lock: Optional[str],
) -> Optional[tuple[List[tuple[List[int], bool]], bool]]:
    """Return ``(slot_candidates, any_locked)`` or None when group-based/HITL-only."""
    slot_candidates: List[tuple[List[int], bool]] = []
    any_independent = False
    any_locked = False
    for ask in asks(step["approval"]):
        if any(src.startswith("group:") for src in ask.who):
            return None
        decision = resolve_slot_independence(
            body,
            step,
            explicit_asker_may=ask.asker_may if ask.explicit else None,
            workspace_policy=workspace_policy,
            has_explicit_policy=has_explicit_policy,
            checks=checks,
            org_lock=org_lock,
        )
        eligible = sorted(_eligible_people(members, ask.who, addresses))
        any_independent = any_independent or not decision.asker_may
        any_locked = any_locked or decision.org_lock_enforced
        for _ in range(ask.count):
            slot_candidates.append((eligible, decision.asker_may))
    if not slot_candidates or not any_independent:
        return None
    return slot_candidates, any_locked


def _has_viable_starter(members: Members, slot_candidates: List[tuple[List[int], bool]]) -> bool:
    """True when at least one member who can start runs leaves distinct valid approvers for all slots."""
    starters: List[Optional[int]] = [
        uid for uid, roles in sorted(members.roles.items())
        if any(workspace_has_permission(role, "playbooks:execute") for role in roles)
    ] or [None]
    for starter in starters:
        filtered = [
            pool if asker_may else [u for u in pool if u != starter]
            for pool, asker_may in slot_candidates
        ]
        if _can_assign_distinct(filtered):
            return True
    return False


def _step_deadlock_warning(
    body: Body,
    step: Step,
    members: Members,
    addresses: Mapping[str, Optional[int]],
    *,
    workspace_policy: str,
    has_explicit_policy: bool,
    checks: Optional[Catalogue],
    org_lock: Optional[str],
) -> Optional[str]:
    collected = _collect_step_slots(
        body,
        step,
        members,
        addresses,
        workspace_policy=workspace_policy,
        has_explicit_policy=has_explicit_policy,
        checks=checks,
        org_lock=org_lock,
    )
    if collected is None:
        return None
    slot_candidates, any_locked = collected
    if _has_viable_starter(members, slot_candidates):
        return None
    title = str(step.get("title") or step.get("id") or "Approval")
    distinct_pool = len({u for pool, _ in slot_candidates for u in pool})
    hint = (
        "Invite another member to approve runs."
        if any_locked
        else "Invite another member or uncheck 'Require independent approver' on this step."
    )
    return (
        f"Solo workspace warning: “{title}” requires an independent approver, but only "
        f"{distinct_pool} eligible member(s) can approve it. {hint}"
    )


def solo_workspace_warnings(
    body: Body,
    members: Members,
    *,
    workspace_policy: str,
    has_explicit_policy: bool,
    checks: Optional[Catalogue] = None,
    org_lock: Optional[str] = None,
    addresses: Optional[Mapping[str, Optional[int]]] = None,
) -> List[str]:
    """Warn before save/run when an independent approval step cannot be satisfied by this workspace's members."""
    addr_map = addresses or {}
    found: List[str] = []
    for step in body.get("steps", ()):
        if "approval" not in step:
            continue
        warning = _step_deadlock_warning(
            body,
            step,
            members,
            addr_map,
            workspace_policy=workspace_policy,
            has_explicit_policy=has_explicit_policy,
            checks=checks,
            org_lock=org_lock,
        )
        if warning:
            found.append(warning)
    return list(dict.fromkeys(found))
