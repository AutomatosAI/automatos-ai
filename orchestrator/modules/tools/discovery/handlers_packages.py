"""
PRD-230 US-006 — Package platform tools (handlers).
===================================================

Three tools, the 3-file pattern (schemas in ``actions_packages.py``, dispatch in
``platform_executor.py``):

  - ``platform_search_packages``            — rank packages against business signals.
  - ``platform_install_package``            — install a package's full closure (US-005).
  - ``platform_install_marketplace_agent``  — install one agent + its closure (US-005).

Every install goes through the US-005 installer, so D1/D2/D3 are inherited. Two
tool-layer policies live here:

  D6/FR-3 one-package-during-onboarding: while onboarding is non-terminal, a
    SECOND ``platform_install_package`` returns honest copy; unrestricted once
    onboarding is terminal.
  D9 over-quota: when a package would exceed the tier's agent cap, the tool
    returns the honest plan conversation + recommendation — NEVER a silent block
    and NEVER a partial install (the closure is atomic; the quota is checked
    BEFORE any registration).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List
from uuid import UUID

from core.read_only_call import only_reading
from modules.tools.discovery.marketplace_key_writes import INSTALL_AGENT, a_keys_install

logger = logging.getLogger(__name__)

ONE_PACKAGE_DURING_ONBOARDING = (
    "You can install one package during onboarding — let's get this one set up "
    "together, then add more any time from the marketplace after setup."
)


# --------------------------------------------------------------------------- #
# Small DB reads (kept as named helpers so tests can stub them without a DB)
# --------------------------------------------------------------------------- #


def _load_workspace(db: Any, workspace_id: UUID) -> Any:
    from core.models.workspaces import Workspace

    return db.query(Workspace).filter(Workspace.id == workspace_id).first()


# F200: the one count every create path's limit uses (services.agent_quota).
from services.agent_quota import AgentLimitReached, workspace_agent_count as _workspace_agent_count  # noqa: E402


def _package_agent_refs(package: Any) -> set:
    """Distinct agent members a package installs (the headline quota count)."""
    return {
        str(m.get("ref") or m.get("id"))
        for m in (getattr(package, "members", None) or [])
        if isinstance(m, dict) and m.get("type") == "agent"
    }


# --------------------------------------------------------------------------- #
# platform_search_packages
# --------------------------------------------------------------------------- #


def _member_counts(package: Any) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for m in (getattr(package, "members", None) or []):
        if isinstance(m, dict):
            t = m.get("type", "?")
            counts[t] = counts.get(t, 0) + 1
    return counts


def _match_summary(match: Any) -> Dict[str, Any]:
    pkg = match.package
    manifest = getattr(pkg, "setup_manifest", None) or {}
    return {
        "slug": pkg.slug,
        "name": pkg.name,
        "description": pkg.description,
        "score": match.score,
        "reasons": match.reasons,
        "contents": _member_counts(pkg),  # {"agent": 4, "playbook": 1, ...}
        "required_connects": manifest.get("required_connects", []),
        # The guided setup (PRD-251 US-120): what to ask, and the steps to walk through.
        "questions": manifest.get("questions", []),
        "guide_steps": manifest.get("guide_steps", []),
        "showcase": bool(getattr(pkg, "showcase", False)),
    }


def _record_offer_if_onboarding(db: Any, workspace_id: UUID, slug: str) -> None:
    """US-009 funnel: a package search DURING onboarding is the offer — stamp
    ``package_offered`` with the top match's slug. No-op once onboarding is
    terminal (post-onboarding search is just browsing, not a funnel moment).

    Best-effort: the funnel is a side channel, so a read/record failure is logged
    and swallowed — it must never break the search the user is actually running.
    PRD-268 P268W1-RVW-1: a check-in's search is no offer to anyone, and stamps nothing."""
    if only_reading():
        return
    try:
        from services import onboarding_state

        workspace = _load_workspace(db, workspace_id)
        if workspace is None:
            return
        if onboarding_state.current_stage(workspace) in onboarding_state.TERMINAL_STAGES:
            return
        onboarding_state.record_package_event(db, workspace, "package_offered", slug, commit=True)
    except Exception as exc:  # noqa: BLE001 — funnel is best-effort, never fatal
        logger.debug("package_offered funnel record skipped: %s", exc)


# F184 (night 6): after one package search with its own label, Auto said nothing
# ready-made existed and never saw the Shopify Business Analyst agent.
NO_PACKAGE_NEXT = (
    "No package matches. Before you tell the owner nothing ready-made exists, search the "
    "marketplace agents too (platform_browse_marketplace_agents) with their own words."
)


def _without_hidden_socials(db: Any, workspace_id: UUID, matches: List[Any]) -> List[Any]:
    """``matches`` less the Socials package while Socials is off for the workspace: the Packages tab's rule
    (``visible_packages``). The workspace is read only when the Socials package matched."""
    from modules.socials.settings import SOCIALS_PACKAGE_SLUG
    from services.marketplace_packages import socials_package_hidden

    if not any(m.package.slug == SOCIALS_PACKAGE_SLUG for m in matches):
        return matches
    if not socials_package_hidden(db, workspace_id):
        return matches
    return [m for m in matches if m.package.slug != SOCIALS_PACKAGE_SLUG]


async def search_packages(db: Any, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_search_packages — rank marketplace packages against business signals; the Socials package
    is left out while Socials is off for the workspace, as on the Packages tab."""
    from services.marketplace_packages import list_packages, match_by_signals

    signals = {
        "platforms": params.get("platforms") or [],
        "urls": params.get("urls") or [],
        "text": params.get("text") or params.get("query") or "",
        "vertical_tags": params.get("vertical_tags") or [],
    }
    matches = _without_hidden_socials(db, workspace_id, match_by_signals(signals, list_packages(db)))
    if matches:
        _record_offer_if_onboarding(db, workspace_id, matches[0].package.slug)
    result = {
        "success": True,
        "searched": "packages",  # F184: what a "nothing ready-made" rests on, checkable
        "matches": [_match_summary(m) for m in matches],
        "count": len(matches),
    }
    if not matches:
        result["next"] = NO_PACKAGE_NEXT
    return result


# --------------------------------------------------------------------------- #
# platform_install_package
# --------------------------------------------------------------------------- #


def _over_quota_response(db: Any, workspace: Any, package: Any, package_agents: int,
                         current: int, max_agents: int) -> Dict[str, Any]:
    from services.plan_tiers import recommend_plan

    segment = (getattr(workspace, "onboarding", None) or {}).get("segment") if workspace else None
    plan, reason = recommend_plan(segment, team_size=current + package_agents)
    plan_name = getattr(workspace, "plan", None) or "basic"
    return {
        "success": False,
        "over_quota": True,
        "message": (
            f"'{package.name}' installs {package_agents} agents; your {plan_name} plan "
            f"includes {max_agents}. Nothing's been installed yet — let's pick a plan "
            f"that fits ({plan}, because {reason}), then I'll set the whole team up."
        ),
        "plan_recommendation": plan,
        "package_agents": package_agents,
        "current_agents": current,
        "max_agents": max_agents,
    }


def _check_quota(db: Any, workspace: Any, workspace_id: UUID, package: Any) -> Dict[str, Any]:
    """D9: does installing this package exceed the tier's agent cap? Read-only —
    NEVER installs. Returns {ok: True} or the honest over-quota response."""
    from services.agent_quota import plan_agent_limit

    _, max_agents = plan_agent_limit(workspace)
    package_agents = len(_package_agent_refs(package))
    if max_agents <= 0:  # 0 = unlimited
        return {"ok": True}
    current = _workspace_agent_count(db, workspace_id)
    if current + package_agents > max_agents:
        return {"ok": False, "response": _over_quota_response(
            db, workspace, package, package_agents, current, max_agents)}
    return {"ok": True}


async def install_package_tool(db: Any, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_install_package — install a package's full closure (US-005),
    honoring the one-package-during-onboarding restriction (D6) and the over-quota
    honest conversation (D9). Provide slug."""
    slug = params.get("slug")
    if not slug:
        return {"success": False, "error": "Missing required parameter: slug"}

    from services import onboarding_state
    from services.marketplace_packages import get_by_slug
    from services.package_installer import PackageInstallError, install_package

    workspace = _load_workspace(db, workspace_id)
    onboarding_active = (
        workspace is not None
        and onboarding_state.current_stage(workspace) not in onboarding_state.TERMINAL_STAGES
    )

    # D6/FR-3 — one package during onboarding.
    if onboarding_active and onboarding_state.onboarding_package_installed(workspace):
        return {"success": False, "onboarding_restricted": True,
                "message": ONE_PACKAGE_DURING_ONBOARDING}

    package = get_by_slug(db, slug)
    if package is None:
        # The catalogue is small: name what exists (live-test 2026-09-02 — Auto
        # guessed 'shopify-store-manager' and retried other guesses).
        from modules.tools.discovery.not_found_candidates import candidate_terms, not_found_error
        from services.marketplace_packages import list_packages

        catalogue = [{"slug": p.slug, "name": p.name} for p in list_packages(db)]
        terms = candidate_terms(slug)
        close = [c for c in catalogue if any(t in f"{c['slug']} {c['name']}".lower() for t in terms)]
        return not_found_error("Package", slug, (close or catalogue)[:3], search_tool="platform_search_packages")

    # D9 — over-quota is an honest conversation, checked BEFORE any registration.
    quota = _check_quota(db, workspace, workspace_id, package)
    if not quota["ok"]:
        return quota["response"]

    # US-009 funnel: reaching install DURING onboarding means the user accepted.
    # Stamp package_accepted before the install so an accept→install drop-off (a
    # failed install) stays visible; package_installed follows on success.
    if onboarding_active:
        onboarding_state.record_package_event(db, workspace, "package_accepted", slug, commit=True)

    # F200 review HIGH: the plan can fill up between the check above and a member's
    # clone (another create at the same moment). The refusal says nothing was
    # created, so the members cloned before it are rolled back with the savepoint.
    installing = db.begin_nested()
    try:
        manifest = await install_package(db, workspace_id, slug, user_id=None)
    except AgentLimitReached as full:
        installing.rollback()
        return full.refusal
    except PackageInstallError as exc:
        installing.commit()  # as before: a failed member leaves what installed
        return {"success": False, "error": str(exc)}
    except Exception:
        installing.rollback()  # never a savepoint left open for the caller to find
        raise
    installing.commit()

    if onboarding_active:
        onboarding_state.record_package_event(db, workspace, "package_installed", slug, commit=False)
    db.commit()

    return {
        "success": True,
        "slug": slug,
        "message": f"Installed '{package.name}' — {len(manifest.added)} added, "
                   f"{len(manifest.required_connects)} to connect.",
        **manifest.to_dict(),
    }


# --------------------------------------------------------------------------- #
# platform_install_marketplace_agent
# --------------------------------------------------------------------------- #


def _package_named(db: Any, ref: str) -> Any:
    """The package whose slug or name is ``ref`` (any case), or None."""
    from services.marketplace_packages import get_by_slug, list_packages

    wanted = str(ref).strip().lower()
    by_slug = get_by_slug(db, wanted)
    if by_slug is not None and str(getattr(by_slug, "slug", "")).lower() == wanted:
        return by_slug
    return next((p for p in list_packages(db) if str(getattr(p, "name", "")).strip().lower() == wanted), None)


def _install_the_package_instead(package: Any, ref: str) -> Dict[str, Any]:
    """F200 (night 6): asked for 'Shopify Management' as one agent, the refusal
    offered its three agents, and Auto installed them one by one: no skills, no
    tools, no store-URL question, no connect card, no plan check. A package name
    is answered with the package's own install."""
    count = len(_package_agent_refs(package))
    return {
        "success": False,
        "use_package": package.slug,
        "error": (f"'{ref}' is a package, not an agent. Install it with platform_install_package "
                  f"(slug '{package.slug}'): that sets up its {count} agents with their skills, tools and "
                  "connections together, and checks the plan first. Don't install its agents one at a time."),
    }


@a_keys_install(INSTALL_AGENT)  # PRD-299 Wave 3: a key's install, after a person's yes, recorded as the key's
async def install_marketplace_agent_tool(db: Any, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_install_marketplace_agent — install one marketplace agent with its
    full closure (US-005). Provide agent_id or agent_name."""
    agent_id = params.get("agent_id")
    agent_name = params.get("agent_name")
    if agent_id is None and not agent_name:
        return {"success": False, "error": "Provide agent_id or agent_name"}

    from services.package_installer import PackageInstallError, install_marketplace_agent

    ref = str(agent_id) if agent_id is not None else str(agent_name)
    try:
        manifest = await install_marketplace_agent(db, workspace_id, ref, user_id=None)
    except AgentLimitReached as full:  # refused before anything was cloned
        return full.refusal
    except PackageInstallError as exc:
        package = _package_named(db, ref) if "not found" in str(exc).lower() else None
        if package is not None:
            return _install_the_package_instead(package, ref)
        if "not found" in str(exc).lower():
            from modules.tools.discovery.handlers_marketplace import browse_marketplace_agents
            from modules.tools.discovery.not_found_candidates import find_candidates, not_found_error

            candidates = await find_candidates(browse_marketplace_agents, db, workspace_id, ref, list_key="agents")
            return not_found_error("Marketplace agent", ref, candidates, search_tool="platform_browse_marketplace_agents")
        return {"success": False, "error": str(exc)}
    db.commit()

    return {
        "success": True,
        "message": f"Installed agent + {len(manifest.added) - 1} dependencies, "
                   f"{len(manifest.required_connects)} to connect.",
        **manifest.to_dict(),
    }
