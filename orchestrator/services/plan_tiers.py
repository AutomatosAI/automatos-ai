"""PRD-222 W2·S1 (US-023) — plan-tier resolution + assignment.

The single service seam for the config-driven tier contract (``config.PLAN_TIERS``):
read which tiers are assignable, resolve a tier, derive the ``plan_limits`` a tier
implies, and assign a plan to a workspace. Reused by US-025's proposal-acceptance
tool path so that plan changes flow through ONE writer (FR-4 auditability).

Assignment writes the tier's limits into ``workspaces.plan_limits`` as a NEW dict
(PRD-220 rebuild-don't-mutate), MERGED onto whatever the workspace already carries
so unmanaged keys survive, under the keys the LIVE consumers already read:

  * ``max_members`` — the seat key. ``core/workspaces/invitations.py`` enforces it
    and the onboarding checklist gates the invite item on it, so the tier's
    ``seats`` lands HERE, not in a parallel ``seats`` key.
  * ``max_agents``  — documented concurrency cap (0 = unlimited).
  * ``budget``      — ``{window, max_cost_usd, source}``, read by
    ``modules/policy/budget.py`` (which ignores ``source``). A tier with a
    positive ``budget_usd`` writes a tier-OWNED ceiling (``source="tier"``);
    a tier with ``budget_usd = 0`` (business = custom / no ceiling) sets no
    budget key and :func:`assign_plan` CLEARS a tier-owned ceiling a prior tier
    wrote, so no stale ceiling survives an upgrade (RVW-4). An admin custom
    budget (written by ``policy.budget.set_budget``, which strips ``source``) is
    admin-owned and is NEVER cleared by a tier change.

``mission_concurrency`` / ``watcher_limit`` / ``marketplace_depth`` are stored too
(the tier's declared limits) but have no enforcement consumer yet — this wave adds
NO quota hardening. ``enterprise`` is coming-soon and is rejected by :func:`assign_plan`.

PRD-265 (billing): ``display_price_usd`` is still a display field. The commerce
facts a tier carries — ``platform_ai``, ``monthly_credits``, ``self_serve`` and
``metered`` — are read through the helpers below by the credit gate
(``services/credits``) and by Auto's plan proposal, which never assigns a paid plan.

  * ``render_minutes_month`` — PRD-251 S1.1c: the monthly media render quota,
    hosting, not a capability gate (``0`` or no key = no quota). It is written
    on every assignment, so a move between tiers never leaves the previous
    tier's quota behind.
"""
from __future__ import annotations

import copy
import logging
from typing import Any, Optional, Tuple

from core import editions
from core.settings_links import SECTION_BILLING, settings_section_href

logger = logging.getLogger(__name__)


def _tiers(tiers: Optional[dict] = None) -> dict:
    """The tier map to resolve against — an injected override (tests / callers
    that already loaded an env override) or the module ``config.PLAN_TIERS``."""
    if tiers is not None:
        return tiers
    from config import PLAN_TIERS

    return PLAN_TIERS


def get_tier(plan: str, tiers: Optional[dict] = None) -> Optional[dict]:
    """The tier config for ``plan`` (any tier, incl. non-assignable), or None."""
    return _tiers(tiers).get(plan)


def is_assignable(plan: str, tiers: Optional[dict] = None) -> bool:
    """True only for a tier a workspace can actually be put on — present,
    ``assignable``, and not a coming-soon placeholder (``enterprise``)."""
    tier = _tiers(tiers).get(plan)
    return bool(tier) and bool(tier.get("assignable")) and not tier.get("coming_soon")


def assignable_tiers(tiers: Optional[dict] = None) -> dict:
    """The subset of tiers a workspace can be assigned to (excludes enterprise)."""
    resolved = _tiers(tiers)
    return {name: t for name, t in resolved.items() if is_assignable(name, resolved)}


# The DB key of the entry tier (Own keys): ``workspaces.plan`` defaults to it.
ENTRY_PLAN = "basic"
# Beside every plan price until paid plans open (facts sheet §4: beta pricing).
BETA_PRICE_LABEL = "beta"
# The query parameter that preselects a plan on Settings → Billing, where an owner buys one
# (PRD-265 US-011; the section's address, PRD-293 §4.3).
PLAN_PARAM = "plan"


def _tier_or_entry(plan: Optional[str], tiers: Optional[dict] = None) -> dict:
    resolved = _tiers(tiers)
    return resolved.get(plan or "") or resolved.get(ENTRY_PLAN) or {}


def tier_key(raw: Any, tiers: Optional[dict] = None) -> Optional[str]:
    """The tier key a plan name means — its key or its display name, any case
    ("Own keys" → ``basic``); an unknown name comes back lower-cased as given."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    wanted = raw.strip().lower()
    for key, tier in _tiers(tiers).items():
        if wanted in (key, str((tier or {}).get("display_name") or "").lower()):
            return key
    return wanted


def price_label() -> Optional[str]:
    """The label beside every plan price: ``"beta"`` until paid plans open
    (``config.BILLING_OPEN``, PRD-265 US-001), then none."""
    from config import config

    return None if config.BILLING_OPEN else BETA_PRICE_LABEL


def platform_ai_allowed(plan: Optional[str], tiers: Optional[dict] = None) -> bool:
    """Whether the plan's own credits (monthly, top-up) may pay for calls on the
    platform's AI keys. Own keys (and an unknown plan, which resolves to it) may
    not: its calls run on the customer's keys only (PRD-265 FR-3)."""
    return bool(_tier_or_entry(plan, tiers).get("platform_ai"))


def is_metered(plan: Optional[str], tiers: Optional[dict] = None) -> bool:
    """False only for a tier on an explicit platform allowance (enterprise): its
    platform calls are recorded but never gated by credits."""
    return _tier_or_entry(plan, tiers).get("metered", True) is not False


def unmetered_plans(tiers: Optional[dict] = None) -> list:
    """The plans on an explicit platform allowance (never gated by credits)."""
    resolved = _tiers(tiers)
    return [name for name in resolved if not is_metered(name, resolved)]


def monthly_credits(plan: Optional[str], tiers: Optional[dict] = None) -> int:
    """Credits one paid period of ``plan`` grants (0 for Own keys)."""
    return int(_tier_or_entry(plan, tiers).get("monthly_credits") or 0)


def is_self_serve(plan: str, tiers: Optional[dict] = None) -> bool:
    """True for a plan the owner buys through checkout; Business is by invite."""
    tier = _tiers(tiers).get(plan)
    return is_assignable(plan, tiers) and bool(tier.get("self_serve"))


def purchase_path(plan: str, tiers: Optional[dict] = None) -> Optional[str]:
    """Where the owner buys ``plan`` in the app (Settings → Billing, plan preselected),
    or None for a plan that isn't sold self-serve."""
    if not is_self_serve(plan, tiers):
        return None
    return settings_section_href(SECTION_BILLING, {PLAN_PARAM: plan})


def plan_limits_for_tier(
    plan: str, tiers: Optional[dict] = None, with_budget: bool = True
) -> dict:
    """The ``plan_limits`` fragment a tier implies, keyed for the LIVE consumers.

    Raises :class:`ValueError` for a non-assignable / unknown plan — the caller
    must never write limits for a tier that cannot be assigned.

    ``with_budget=False`` omits the tier-owned ``budget`` key entirely, so the
    tier's seats/agents apply WITHOUT minting a spend ceiling. The operator
    console passes this (owner decision 2026-09-11): an admin moving a live
    tenant between tiers must never hand it a ``check_budget`` throttle it did
    not have a moment ago. Combined with :func:`assign_plan`'s existing
    tier-owned-budget cleanup, the admin path also STRIPS a stale tier ceiling a
    previous assignment wrote, and still never touches an admin custom budget
    (``source != "tier"``).
    """
    resolved = _tiers(tiers)
    if not is_assignable(plan, resolved):
        raise ValueError(f"plan {plan!r} is not assignable")
    tier = resolved[plan]
    limits: dict[str, Any] = {
        "max_members": tier["seats"],
        "max_agents": tier["max_agents"],
        "mission_concurrency": tier["mission_concurrency"],
        "watcher_limit": tier["watcher_limit"],
        "marketplace_depth": tier["marketplace_depth"],
        # PRD-251 S1.1c: None (a tier without the key) is written too, so the
        # previous tier's quota never survives the move.
        "render_minutes_month": tier.get("render_minutes_month"),
    }
    budget_usd = tier.get("budget_usd") or 0
    if with_budget and budget_usd and budget_usd > 0:
        # A tier-OWNED ceiling (``source="tier"``): re-derived on every assignment
        # and cleared when the workspace moves to a no-ceiling tier (see
        # :func:`assign_plan`). An admin budget carries no such marker and is never
        # tier-cleared (RVW-4). ``budget_usd = 0`` ⇒ no key ⇒ custom / no ceiling.
        limits["budget"] = {
            "window": "month", "max_cost_usd": float(budget_usd), "source": "tier",
        }
    return limits


def assign_plan(
    db: Any,
    workspace: Any,
    plan: str,
    tiers: Optional[dict] = None,
    commit: bool = True,
    with_budget: bool = True,
) -> dict:
    """Set ``workspace.plan`` and merge the tier's limits into ``plan_limits``.

    Rebuild-don't-mutate (PRD-220): a NEW ``plan_limits`` dict is built from the
    existing one (so keys this tier does not manage survive) with the tier's
    limits overlaid, then reassigned so SQLAlchemy marks the JSONB column dirty.
    ``db is None`` performs the in-memory assignment only — the escape hatch for
    pure-logic tests (mirrors ``services/onboarding_state._persist``).
    ``commit=False`` flushes the write but leaves the transaction OPEN so a caller
    that also stamps the ``plan_accepted`` funnel event lands BOTH in one commit
    (FR-4 atomicity — see ``handlers_onboarding.update_onboarding``). Returns the
    new ``plan_limits``. Raises :class:`ValueError` for a non-assignable plan.

    Budget provenance (RVW-4): moving to a no-ceiling tier (``business``) CLEARS a
    tier-owned ``budget`` a prior tier wrote, so no stale ceiling lingers on
    ``plan_limits`` (GET /budget would otherwise still show it, and an enforce
    stage would throttle at it). An admin custom budget — ``source != "tier"`` —
    is the customer's own explicit ceiling and is left untouched on any tier.

    ``with_budget=False`` (the admin console's plan dropdown) applies the tier's
    seats/agents but mints NO ceiling: no ``budget`` key is produced, so the
    cleanup below also clears a tier-owned ceiling a prior assignment left. An
    admin custom budget still survives, exactly as on the budget-carrying path.
    """
    # validates assignability first
    limits = plan_limits_for_tier(plan, tiers, with_budget=with_budget)
    new_limits = dict(workspace.plan_limits or {})
    new_limits.update(limits)
    # RVW-4: a 0-budget tier implies NO 'budget' key, so the merge above cannot
    # clear a ceiling a prior tier wrote. Drop a tier-OWNED budget so no stale
    # ceiling survives the upgrade; an admin custom budget (source != "tier") is
    # a deliberate ceiling — valid on any tier, incl. business — and is preserved.
    if "budget" not in limits:
        existing = new_limits.get("budget")
        if isinstance(existing, dict) and existing.get("source") == "tier":
            new_limits.pop("budget", None)
    workspace.plan = plan
    workspace.plan_limits = new_limits
    if db is not None:
        db.add(workspace)
        if commit:
            db.commit()
        else:
            db.flush()
    logger.info("[plan_tiers] assigned plan=%s to workspace=%s", plan, getattr(workspace, "id", "?"))
    return new_limits


# --------------------------------------------------------------------------- #
# US-024 — exposure profile (nav + families + marketplace depth) from the tier
# --------------------------------------------------------------------------- #


def _tier_or_entry(plan: Optional[str], tiers: Optional[dict] = None) -> dict:
    """The tier config for ``plan``; an unknown or empty plan is the entry tier (``basic``)."""
    resolved = _tiers(tiers)
    return resolved.get(plan) or resolved.get("basic") or {}


def enabled_families(plan: str, tiers: Optional[dict] = None) -> dict:
    """The capability families enabled for ``plan`` (unknown plan ⇒ entry tier)."""
    return dict(_tier_or_entry(plan, tiers).get("families") or {})


def family_enabled(plan: Optional[str], family: str, tiers: Optional[dict] = None) -> bool:
    """Whether a workspace on ``plan`` has capability ``family``, by :func:`exposure_for_plan`'s
    rules: a KNOWN tier that declares no ``families`` policy (``enterprise`` today) is
    unrestricted, as the nav and tool layers treat it (RVW-5); an unknown or empty plan is the
    entry tier; a declaring tier has only the families it sets true. PRD-266 D34 gates the
    voice mint on ``voice``.
    """
    families = _tier_or_entry(plan, tiers).get("families")
    if not isinstance(families, dict):
        return True
    return bool(families.get(family))


def plan_modules(plan: Optional[str], tiers: Optional[dict] = None) -> Optional[Tuple[str, ...]]:
    """The module ids a workspace on ``plan`` may use (PRD-288 D18), or None when the tier has no list.

    A tier may carry ``modules``, a list of module ids (``<namespace>.<slug>``). A list, even an empty
    one, allows exactly the ids in it: an empty list allows no module. None, for a tier without the key
    or with anything that is not a list, means the plan says nothing about modules and the module host
    gives core's default answer (``services/module_host/entitlement.py``). An unknown or empty plan is
    the entry tier, as :func:`exposure_for_plan` reads it. No tier in ``config.PLAN_TIERS`` lists any yet.
    """
    listed = _tier_or_entry(plan, tiers).get("modules")
    if not isinstance(listed, (list, tuple)):
        return None
    return tuple(module_id for module_id in listed if isinstance(module_id, str) and module_id)


def _nav_exposure(families: dict, declares_families: bool = True) -> dict:
    """Nav visibility derived from the tier's families. Only the surfaces that
    are ACTUAL top-level nav items are keyed here: ``analytics`` (the /analytics
    item, gated by the nl2sql family) and ``team`` (the /team item). CodeGraph is
    folded into Knowledge Base and Voice lives in chat — neither is a rail item,
    so they are gated by the tool surface (Auto) not by nav. A hidden item is
    simply absent from the rail; its route still resolves (D5 — hidden ≠ deleted).

    ``declares_families=False`` — a KNOWN tier that declares NO families policy
    (``enterprise`` today) — is UNRESTRICTED: every gated item is shown, matching
    the tool surface's fail-open for the same tier so the two enforcement layers
    never disagree (RVW-5). A tier restricts ONLY by declaring families.
    """
    if not declares_families:
        return {"analytics": True, "team": True}
    return {
        "analytics": bool(families.get("nl2sql")),
        "team": bool(families.get("team")),
    }


def exposure_for_plan(plan: str, tiers: Optional[dict] = None) -> dict:
    """The exposure profile for a workspace on ``plan``, derived entirely from
    PLAN_TIERS: nav visibility, capability families, marketplace depth, and the
    tier's display info for the UI. Unknown plans fall back to the entry tier so
    the client is never left without a profile.

    A KNOWN tier that declares NO ``families`` policy (``enterprise`` today) is
    UNRESTRICTED — every nav item visible — matching the tool surface's fail-open
    for the same tier (RVW-5): a tier restricts ONLY by declaring families, so a
    half-promoted enterprise shows everything (the top tier's least-surprising
    default) rather than the nav and tool layers disagreeing. Note this is
    distinct from the UNKNOWN-plan fallback, which resolves to ``basic`` (a tier
    that DOES declare families) and is therefore restricted.
    """
    tier = _tier_or_entry(plan, tiers)
    families = dict(tier.get("families") or {})
    declares_families = isinstance(tier.get("families"), dict)
    price = tier.get("display_price_usd")
    return {
        "plan": plan,
        "display_name": tier.get("display_name"),
        "display_price_usd": price,
        "price_label": price_label() if price is not None else None,
        "families": families,
        "marketplace_depth": tier.get("marketplace_depth", 1),
        "nav": _nav_exposure(families, declares_families=declares_families),
    }


LOCAL_EDITION_PLAN = "local"
ENTERPRISE_EDITION_PLAN = "enterprise"
ENTERPRISE_EDITION_DISPLAY_NAME = "Enterprise edition"


def _max_marketplace_depth(resolved: dict) -> int:
    depths = [int(t.get("marketplace_depth", 1) or 1) for t in resolved.values() if isinstance(t, dict)]
    return max(depths) if depths else 1


def exposure_for_local_edition(tiers: Optional[dict] = None) -> dict:
    """PRD-233 S7 — the local edition's exposure profile: UNRESTRICTED.

    Owner rule for Basic: paid tiers gate organisational features and hosting,
    never product capability. The single local workspace has no plan (the
    entrypoint seeds ``plan = NULL``), and falling back to the entry tier hid
    Analytics and put plan chips on marketplace items. So: every nav item,
    no family restrictions, the deepest marketplace tier. SaaS-only surfaces
    are hidden by the frontend's explicit route allowlist (lib/auth-edition.ts),
    never by a plan. Never called in saas (api/workspaces.py branches on
    ``editions.current().exposure_profile``).
    """
    resolved = _tiers(tiers)
    return {
        "plan": LOCAL_EDITION_PLAN,
        "display_name": "Local edition",
        "display_price_usd": None,
        "price_label": None,
        "families": {},
        "marketplace_depth": _max_marketplace_depth(resolved),
        "nav": _nav_exposure({}, declares_families=False),
    }


def exposure_for_enterprise_edition(tiers: Optional[dict] = None) -> dict:
    """PRD-284 US-301 — the enterprise edition's exposure profile: UNRESTRICTED.

    Reuses ``exposure_for_plan("enterprise", tiers)`` with null pricing, the
    edition display label (``"Enterprise edition"``), unrestricted nav, and the
    deepest marketplace tier so a hosted enterprise install is never labelled
    ``"Local edition"`` and never plan-gated.
    """
    resolved = _tiers(tiers)
    base = exposure_for_plan(ENTERPRISE_EDITION_PLAN, resolved)
    return {
        **base,
        "plan": ENTERPRISE_EDITION_PLAN,
        "display_name": ENTERPRISE_EDITION_DISPLAY_NAME,
        "display_price_usd": None,
        "price_label": None,
        "marketplace_depth": max(int(base.get("marketplace_depth") or 1), _max_marketplace_depth(resolved)),
        "nav": _nav_exposure({}, declares_families=False),
    }


def exposure_for_workspace(workspace: Any) -> dict:
    """PRD-284 US-301: the exposure ``workspace`` gets, by the edition's ``exposure_profile``.

    ``plan`` (saas) derives it from the workspace's plan, no plan being the entry tier; ``enterprise``
    and ``local`` give their unrestricted profiles. ``GET /api/workspaces/current`` serves it, and
    the menu (PRD-288, ``services/core_menu``) hides an entry its ``nav`` says false.
    """
    profile = editions.current().exposure_profile
    if profile == editions.EXPOSURE_PLAN:
        return exposure_for_plan(workspace.plan or "basic")
    if profile == editions.EXPOSURE_ENTERPRISE:
        return exposure_for_enterprise_edition()
    return exposure_for_local_edition()


# --------------------------------------------------------------------------- #
# US-024 — Auto's per-turn tool surface, trimmed to the tier's families
# --------------------------------------------------------------------------- #


def _tool_family(tool_name: str, family_map: dict) -> Optional[str]:
    """The family a platform tool name belongs to, or None (⇒ CORE, always on).
    Match is exact, or a prefix when the map entry ends in ``_``."""
    for family, patterns in (family_map or {}).items():
        for pat in patterns or []:
            if tool_name == pat or (pat.endswith("_") and tool_name.startswith(pat)):
                return family
    return None


def _prune_dispatcher(schema: dict, disabled: set, family_map: dict) -> dict:
    """A copy of the ``platform_execute`` dispatcher with disabled-family actions
    removed from its ``action.enum`` (rebuild, don't mutate). Returns the schema
    unchanged if it carries no prunable enum."""
    try:
        enum = schema["function"]["parameters"]["properties"]["action"].get("enum")
    except (KeyError, TypeError, AttributeError):
        return schema
    if not enum:
        return schema
    kept = [a for a in enum if _tool_family(a, family_map) not in disabled]
    if len(kept) == len(enum):
        return schema
    new_schema = copy.deepcopy(schema)
    new_schema["function"]["parameters"]["properties"]["action"]["enum"] = kept
    return new_schema


def filter_tools_by_plan(
    tools: list, plan: str, tiers: Optional[dict] = None, family_map: Optional[dict] = None
) -> list:
    """Trim Auto's per-turn tool surface to the workspace tier's families.

    Drops platform tool schemas whose family is disabled for ``plan`` (e.g. the
    9 first-class CodeGraph schemas for a basic workspace) and prunes the
    ``platform_execute`` dispatcher's ``action.enum`` of disabled-family actions.
    CORE tools (no family) and the dispatcher itself are always kept. Returns a
    NEW list and never mutates an input schema (the dispatcher is rebuilt with a
    pruned enum). When every family is enabled, returns the list unchanged (fast
    path). Pure — no I/O; the caller resolves ``plan`` from the workspace.

    FAIL-OPEN on an UNRESOLVABLE plan: a plan that is not a known tier — falsy,
    or a stale/renamed/stray string such as a legacy ``'starter'`` row — returns
    the surface UNCHANGED. Unlike the UI's :func:`exposure_for_plan`, which
    deliberately falls back to ``basic`` so the client always has a profile, a
    lookup fault on the tool path must never HIDE a tool: better to over-expose
    than to strip a paying tier's tools because its plan string drifted.

    A KNOWN tier that declares NO ``families`` policy (``enterprise`` today) is
    likewise UNRESTRICTED — the full surface — because a tier restricts ONLY by
    declaring families; this matches :func:`exposure_for_plan`'s nav for the same
    tier (RVW-5), so the two enforcement layers never disagree once enterprise is
    promoted. A known tier that DOES declare families (``basic``/``pro``/
    ``business``) trims the disabled ones. This is the guarantee that
    ``tool_router._apply_tier_exposure`` documents.
    """
    from config import TOOL_FAMILIES

    tier = get_tier(plan, tiers)
    if tier is None:
        return list(tools)  # unresolvable plan ⇒ true fail-open (never hide tools)
    if not isinstance(tier.get("families"), dict):
        # KNOWN tier that declares NO families policy (enterprise): unrestricted —
        # a tier restricts only by declaring families, so the full surface stands,
        # consistent with exposure_for_plan's nav for the same tier (RVW-5).
        return list(tools)

    fam_map = family_map if family_map is not None else TOOL_FAMILIES
    fams = enabled_families(plan, tiers)
    disabled = {f for f, on in fams.items() if not on}
    if not disabled:
        return list(tools)

    out: list = []
    for schema in tools or []:
        name = (schema.get("function") or {}).get("name", "")
        if name == "platform_execute":
            out.append(_prune_dispatcher(schema, disabled, fam_map))
            continue
        if _tool_family(name, fam_map) in disabled:
            continue  # drop a promoted/registry tool in a disabled family
        out.append(schema)
    return out


# --------------------------------------------------------------------------- #
# US-025 — plan recommendation (proposal stage). Pure, explainable rules; NO
# pricing math (display prices come straight from PLAN_TIERS).
# --------------------------------------------------------------------------- #

# Signals in the free-text segment that point at a tier. Kept small and
# explainable — the recommendation is a starting point the user can override.
_BUSINESS_SIGNALS = (
    "agency", "multiple teams", "several teams", "multiple pods", "departments",
    "organisation", "organization", "franchise", "enterprise",
)
# PRD-265: Own keys and Pro are the same service; only who pays for the AI
# differs. Someone technical can bring their own keys; everyone else is better
# served by Pro, where the credits are included.
_OWN_KEYS_SIGNALS = (
    "technical", "developer", "engineering", "software", "code", "api key",
    "own keys", "openrouter", "anthropic", "openai",
)


def recommend_plan(segment: Optional[dict], team_size=None, tiers: Optional[dict] = None):
    """Recommend an assignable tier from the stored segment + expressed team size.

    Simple, explainable rules (NO pricing math): an org-scale operation (≥6 seats
    or multi-team language) → business; someone technical, who can bring their
    own AI keys → basic (Own keys); everyone else → pro, where AI credits are
    included. Returns ``(plan, reason)`` where reason is a short plain-language
    phrase for the proposal copy.

    ``team_size`` is read from the STORED segment (``segment['team_size']``, the
    key Auto captures through the tool) when not passed explicitly — so the two
    real callers, the proposal display and the ``plan_recommended`` funnel stamp,
    which both pass only the segment, always agree (an explicit arg still wins,
    for direct/unit use).
    """
    seg = segment if isinstance(segment, dict) else {}  # LLM may pass a bare string
    text = " ".join(str(seg.get(k) or "") for k in ("business", "goal", "comfort")).lower()
    raw_size = team_size if team_size is not None else seg.get("team_size")
    size = raw_size if isinstance(raw_size, int) and not isinstance(raw_size, bool) and raw_size > 0 else None

    if (size is not None and size >= 6) or any(s in text for s in _BUSINESS_SIGNALS):
        return "business", "you're running multiple teams or pods"
    if any(s in text for s in _OWN_KEYS_SIGNALS):
        return ENTRY_PLAN, "they can run it on their own AI keys"
    return "pro", "AI credits are included, no keys needed"


def _price_phrase(name: str, tier: dict) -> str:
    """``"Pro $29/mo"`` — and ``"by invite"`` for a plan not sold self-serve."""
    phrase = f"{tier.get('display_name') or name.title()} ${tier.get('display_price_usd')}/mo"
    return phrase if tier.get("self_serve") else f"{phrase} (by invite)"


def plan_proposal_copy(segment: Optional[dict], team_size=None, tiers: Optional[dict] = None) -> str:
    """The plan-recommendation line injected into the proposal stage guidance.

    Names the recommended tier with its DISPLAY price, lists every assignable
    tier's price, states Enterprise is coming soon, and tells Auto to RECORD the
    choice via ``platform_update_onboarding`` — Auto never puts a workspace on a
    paid plan (PRD-265 US-006); the tool answers with where the owner buys it.
    While billing is closed the copy carries the facts sheet's beta terms.
    """
    resolved = _tiers(tiers)
    plan, reason = recommend_plan(segment, team_size, resolved)
    tier = resolved.get(plan) or {}
    name = tier.get("display_name") or plan.title()
    options = " · ".join(_price_phrase(p, t) for p, t in assignable_tiers(resolved).items())
    beta = " Beta pricing: nothing is charged yet." if price_label() else ""
    # Kept short: this line rides the proposal stage's prompt, capped at 800 tokens.
    return (
        f"Recommend the **{name} plan — ${tier.get('display_price_usd')}/mo** because {reason}. "
        f"Options: {options}; Enterprise is coming soon.{beta} On a yes, record it via "
        f"`platform_update_onboarding` (plan: \"{plan}\"); never assign a plan yourself."
    )
