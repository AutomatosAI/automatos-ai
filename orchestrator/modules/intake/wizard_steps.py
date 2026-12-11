"""PRD-299 Wave 4: the intake wizard's profile steps, one function each, for the wizard's routes
(``api/wizard.py``) and the platform actions (``modules/tools/discovery/handlers_intake_profile.py``) alike.

- ``parse_profile_id`` / ``find_profile``: the workspace's business profile an id names (another workspace's
  id finds none);
- ``profile_view``: the profile as ``GET /api/wizard/profile/{profile_id}`` answers it;
- ``apply_profile_edits``: the edits ``PATCH /api/wizard/profile/{profile_id}`` makes, of the editable fields
  only;
- ``launch_onboarding_build``: the Mission ``POST /api/wizard/plan/{profile_id}`` starts from the profile, and
  the plan recorded on it;
- ``start_selected_scrape``: the background read of chosen pages ``POST /api/wizard/scrape/{profile_id}``
  starts, and ``scrape_refusal``: why that route reads nothing, as its status code and sentence.

Each caller decides what it may pass in (the route its body, the action its checked parameters); these
functions do the same work for both.
"""
from __future__ import annotations

import logging
from http import HTTPStatus
from typing import Any, Dict, List, Mapping, NamedTuple, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.business_profiles import BusinessProfile
from modules.intake.archetypes import ARCHETYPES
from modules.intake.plan_generator import build_mission_goal
from modules.intake.progress import STAGE_SCRAPE, clear as progress_clear, emit as progress_emit

logger = logging.getLogger(__name__)

# The fields a person corrects on the wizard's review step (``ProfilePatch``).
EDITABLE_FIELDS = ("company_name", "sectors", "brands", "standards", "voice_notes", "goals")
PLANNED = "planned"
SCRAPING = "scraping"
MISSION_RUN_ID = "mission_run_id"
GOAL = "goal"
PLAN = "plan"
# The profile's fields ``profile_fields`` gives beside its plan.
PROFILE_FIELDS = ("sectors", "brands", "standards", "voice_notes", "goals")
# What a failed map, page or pipeline stores on the profile and says on the progress feed. ``quality_findings`` is
# read by every member and by Auto (``platform_get_intake_status``), so the crawler's own text goes to the log only.
SITE_NOT_MAPPED = "The site could not be mapped. The details are in the server's log."
PAGE_NOT_READ = "The page could not be read. The details are in the server's log."
PIPELINE_FAILED = "The intake pipeline failed. The details are in the server's log."
# The scrape route's own words where the action's refusal names one of Auto's actions (``scrape_refusal``).
SCRAPE_NOT_MAPPED = ("This profile's site has not been mapped yet, so there are no pages to choose from: scan it "
                     "first. Nothing was read.")
SCRAPE_STILL_READING = ("This profile's pages are still being read, so no second read was started. Follow it on "
                        "the progress feed. Nothing was read.")


class ScrapeRefusal(NamedTuple):
    """Why ``POST /api/wizard/scrape/{profile_id}`` reads nothing: its status code and the sentence it answers."""

    status: int
    detail: str


def parse_profile_id(raw: Any) -> Optional[UUID]:
    """The profile id ``raw`` names, or None when it is not an id."""
    if isinstance(raw, UUID):
        return raw
    try:
        return UUID(str(raw))
    except (TypeError, ValueError, AttributeError):
        return None


def find_profile(db: Session, profile_id: Any, workspace_id: Any) -> Optional[BusinessProfile]:
    """The business profile of ``workspace_id`` that ``profile_id`` names, or None (no id, no such profile,
    or another workspace's)."""
    pid = parse_profile_id(profile_id)
    if pid is None:
        return None
    return (db.query(BusinessProfile)
            .filter(BusinessProfile.id == pid, BusinessProfile.workspace_id == workspace_id)
            .first())


def profile_view(profile: Any) -> Dict[str, Any]:
    """The profile as the wizard's profile route answers it (a new dict)."""
    return {
        "profile_id": str(profile.id),
        "domain": profile.domain,
        "archetype": profile.archetype,
        "company_name": profile.company_name,
        "sectors": profile.sectors,
        "brands": profile.brands,
        "standards": profile.standards,
        "voice_notes": profile.voice_notes,
        "goals": profile.goals,
        "quality_findings": profile.quality_findings,
        "status": profile.status,
        "draft_plan": profile.draft_plan,
    }


def profile_fields(profile: Any) -> Dict[str, Any]:
    """What ``platform_get_intake_status`` adds on ``include_profile``, read through ``profile_view``: the
    profile's lists and notes, and the onboarding build's plan (``{mission_id, goal}``, or None before one)."""
    view = profile_view(profile)
    plan = view["draft_plan"] if isinstance(view["draft_plan"], dict) else {}
    built = {"mission_id": plan.get(MISSION_RUN_ID), GOAL: plan.get(GOAL)} if plan else None
    return {**{field: view[field] for field in PROFILE_FIELDS}, PLAN: built}


def apply_profile_edits(db: Session, profile: Any, updates: Mapping[str, Any]) -> Dict[str, Any]:
    """Set each editable field ``updates`` holds on ``profile`` and commit; what changed, as the route answers.
    A name that is not an editable field is not set."""
    changed = {field: value for field, value in updates.items() if field in EDITABLE_FIELDS}
    for field, value in changed.items():
        setattr(profile, field, value)
    db.commit()
    db.refresh(profile)
    return {"profile_id": str(profile.id), "updated_fields": list(changed), "status": profile.status}


def _goal_and_config(profile: Any) -> tuple:
    """The onboarding build's goal, drawn from the profile, and its Mission config (the archetype's team)."""
    archetype = ARCHETYPES.get(profile.archetype or "")
    default_team = list(archetype.default_team) if archetype else []
    profile_dict = {
        "domain": profile.domain,
        "archetype": profile.archetype,
        "company_name": profile.company_name,
        "sectors": profile.sectors,
        "brands": profile.brands,
        "standards": profile.standards,
        "voice_notes": profile.voice_notes,
        "goals": profile.goals or [],
    }
    goal = build_mission_goal(profile_dict, archetype_default_team=default_team)
    # PRD-222 W2·S5 (D1/D7): a NORMAL, verified Mission that defaults to awaiting_approval (the coordinator
    # reads ``mission_config.get("auto_approve", False)``), so onboarding builds are approved like any other.
    config = {
        "profile_id": str(profile.id),
        "domain": profile.domain,
        "archetype": profile.archetype,
        "default_team": default_team,
    }
    return goal, config


async def launch_onboarding_build(db: Session, workspace_id: Any, profile: Any, created_by: str) -> Dict[str, Any]:
    """Start the onboarding build as a Mission in the Coordinator, record its plan on the profile and mark the
    profile planned: ``{profile_id, mission_id, goal}``. What the coordinator raises is raised, after the
    session is rolled back."""
    from services.coordinator_service import get_coordinator_service

    goal, config = _goal_and_config(profile)
    try:
        run = await get_coordinator_service().create_mission(
            db=db, workspace_id=workspace_id, goal=goal, created_by=created_by, config=config,
        )
        profile.draft_plan = {MISSION_RUN_ID: str(run.id), GOAL: goal}
        profile.status = PLANNED
        db.commit()
    except Exception:
        db.rollback()
        raise
    return {"profile_id": str(profile.id), "mission_id": str(run.id), GOAL: goal}


def scrape_refusal(profile: Any, pages: Any) -> Optional[ScrapeRefusal]:
    """Why the scrape route refuses reading ``pages`` of ``profile``, or None: the action's rule
    (``intake_scrape_key_writes.pages_refusal``), answered 422 as the caller's to change, except an install with
    no crawler set up, answered 503 as the scan route does. A sentence that names one of Auto's actions is said in
    the route's own words."""
    from modules.tools.discovery.intake_scrape_key_writes import NO_CRAWLER, NO_MAP, STILL_SCRAPING, pages_refusal

    refused = pages_refusal(profile, pages)
    if refused is None:
        return None
    if refused == NO_CRAWLER:
        return ScrapeRefusal(HTTPStatus.SERVICE_UNAVAILABLE, refused)
    in_the_routes_words = {NO_MAP: SCRAPE_NOT_MAPPED, STILL_SCRAPING: SCRAPE_STILL_READING}
    return ScrapeRefusal(HTTPStatus.UNPROCESSABLE_ENTITY, in_the_routes_words.get(refused, refused))


async def start_selected_scrape(db: Session, workspace_id: Any, profile: Any, selected: List[str]) -> Dict[str, Any]:
    """Record ``selected`` as the profile's pages, mark it scraping and start the scrape, ingest, Knowledge
    Graph and profile pipeline in the background (``api.wizard._run_scrape_pipeline``). Work a server key's
    turn starts this way runs as the workspace's own (``as_the_workspaces_own``); any other turn's as before."""
    import api.wizard as wizard
    from core.security.surface import as_the_workspaces_own

    pages = list(selected)
    profile.selected_urls = pages
    profile.status = SCRAPING
    db.commit()
    profile_id, workspace, domain = str(profile.id), str(workspace_id), profile.domain
    archetype, user_goals = profile.archetype, list(profile.goals or [])

    await progress_clear(profile_id)
    await progress_emit(profile_id, STAGE_SCRAPE, f"Starting intake — {len(pages)} pages selected",
                        meta={"total": len(pages)})
    # Guarded so a GC'd loop can't silently cancel it and an uncaught crash is recorded; the boot reaper
    # (W1-S6) fails any profile stranded by a restart.
    with as_the_workspaces_own():
        wizard.launch_guarded(
            wizard._run_scrape_pipeline(profile_id=profile_id, workspace_id=workspace, domain=domain,
                                        archetype_slug=archetype, selected_urls=pages, user_goals=user_goals),
            subsystem="wizard", operation="scrape_pipeline", workspace_id=workspace,
            extra={"profile_id": profile_id, "domain": domain},
        )
    logger.info("wizard.scrape.accepted profile=%s workspace=%s urls=%d", profile_id, workspace, len(pages))
    return {"profile_id": profile_id, "status": SCRAPING, "pages_started": len(pages)}


__all__ = ["EDITABLE_FIELDS", "PAGE_NOT_READ", "PIPELINE_FAILED", "SCRAPE_NOT_MAPPED", "SCRAPE_STILL_READING",
           "SITE_NOT_MAPPED", "ScrapeRefusal", "apply_profile_edits", "find_profile", "launch_onboarding_build",
           "parse_profile_id", "profile_fields", "profile_view", "scrape_refusal", "start_selected_scrape"]
