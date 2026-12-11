"""PRD-299 Wave 4: the business profile's actions for PlatformActionExecutor: correct it, launch the onboarding
build from it, and read chosen pages of its site.

Each calls the wizard's own step (``modules.intake.wizard_steps``), the same function its route calls. What a call
may carry, on every turn and on a server key's, is decided in ``intake_profile_key_writes`` (the edit and the
build) and ``intake_scrape_key_writes`` (the pages). A profile of another workspace answers as one that does not
exist.
"""
from __future__ import annotations

import logging
from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.intake_profile_key_writes import (
    PROFILE_NOT_FOUND, a_keys_build, edit_refusal, edits_given, key_edit_refusal, launch_failure,
)
from modules.tools.discovery.intake_scrape_key_writes import held_to_the_keys_rule, pages_refusal

logger = logging.getLogger(__name__)

PROFILE_ID = "profile_id"
SCRAPE_NOT_STARTED = "The pages could not be read just now. Try again later."
LAUNCHING = "Launching the onboarding build…"
LAUNCHED = "Onboarding build launched"
NOT_LAUNCHED = "The onboarding build could not be launched"


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


async def update_intake_profile(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Correct the fields of a business profile the call sends (``wizard_steps.apply_profile_edits``):
    ``{profile_id, updated_fields, status}``, as the wizard's route answers."""
    from modules.intake.wizard_steps import apply_profile_edits, find_profile

    edits = edits_given(params)
    refused = key_edit_refusal(edits) or edit_refusal(edits)
    if refused:
        return _failed(refused)
    profile = find_profile(db, params.get(PROFILE_ID), workspace_id)
    if profile is None:
        return _failed(PROFILE_NOT_FOUND)
    return {"success": True, "data": apply_profile_edits(db, profile, edits)}


@a_keys_build  # PRD-299 W4: a key's build meets its rule first (intake_profile_key_writes)
async def plan_intake_build(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Launch the onboarding build from a business profile (``wizard_steps.launch_onboarding_build``):
    ``{profile_id, mission_id, goal}``. The Mission is created by whoever ``create_mission`` records
    (``handlers_missions._actor``: on a server key's turn, the key)."""
    from modules.intake.progress import STAGE_FAILED, STAGE_PLAN, emit as progress_emit
    from modules.intake.wizard_steps import find_profile, launch_onboarding_build
    from modules.tools.discovery.handlers_missions import _actor

    profile = find_profile(db, params.get(PROFILE_ID), workspace_id)
    if profile is None:
        return _failed(PROFILE_NOT_FOUND)
    profile_id = str(profile.id)
    await progress_emit(profile_id, STAGE_PLAN, LAUNCHING)
    try:
        launched = await launch_onboarding_build(db, workspace_id, profile, _actor(params))
    except Exception as exc:  # noqa: BLE001 — logged; the caller reads a plain sentence
        logger.exception("[intake-build] the onboarding build of profile %s was not launched", profile_id)
        await progress_emit(profile_id, STAGE_FAILED, NOT_LAUNCHED, level="error")
        return _failed(launch_failure(exc))
    await progress_emit(profile_id, STAGE_PLAN, LAUNCHED, meta={"mission_id": launched["mission_id"]})
    return {"success": True, "data": launched}


@held_to_the_keys_rule  # PRD-299 W4: a key's read meets its rule again (intake_scrape_key_writes)
async def scrape_intake_pages(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Start reading chosen pages of a mapped site in the background (``wizard_steps.start_selected_scrape``):
    ``{profile_id, status, pages_started}``. The pages are held to the scan's map on every turn."""
    from modules.intake.wizard_steps import find_profile, start_selected_scrape

    profile = find_profile(db, params.get(PROFILE_ID), workspace_id)
    pages = params.get("pages")
    refused = pages_refusal(profile, pages)
    if refused:
        return _failed(refused)
    try:
        started = await start_selected_scrape(db, workspace_id, profile, list(pages))
    except Exception:  # noqa: BLE001 — logged; the caller reads a plain sentence
        logger.exception("[intake-scrape] the pages of profile %s were not started", params.get(PROFILE_ID))
        db.rollback()
        return _failed(SCRAPE_NOT_STARTED)
    return {"success": True, "data": started}


__all__ = ["plan_intake_build", "scrape_intake_pages", "update_intake_profile"]
