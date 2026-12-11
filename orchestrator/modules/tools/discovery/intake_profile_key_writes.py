"""PRD-299 Wave 4 (onboarding): what a business profile edit and an onboarding build may carry, on every turn and
on a server key's.

``platform_update_intake_profile`` corrects the business profile an intake scan built, and
``platform_plan_intake_build`` launches the onboarding build (a Mission) from it.

On every turn an edit is held to the profile's bounds (``edit_refusal``): at least one field; ``company_name`` at
most 255 characters; ``sectors`` and ``standards`` at most 50 texts of at most 200 characters; ``brands`` at most
50 objects holding only the brands schema's fields (``modules/intake/schemas.BRANDS_SCHEMA``: ``brand_name``,
required, and ``category`` and ``logo_url``), each a text within its bound; ``voice_notes`` at most 10,000
characters; ``goals`` at most 20 texts of at most 500 characters.

On a server key's turn:

- an edit sets ``company_name``, ``sectors``, ``brands`` and ``standards`` only. ``goals`` and ``voice_notes`` are
  refused by name (``KEY_HELD_FIELDS``): a build launched later reads them into its Mission's goal as the owner's
  own words, and the profile has no column to record that a key wrote them;
- a build (``key_rule``) needs ``missions:write`` as well (it starts a Mission), a profile of the workspace the scan
  has finished (``profiled`` or ``planned``), and no Mission launched from that profile still waiting for its
  approval. The Mission's id is named in that refusal only to a key that also holds ``missions:read``. The
  Mission's plan waits for a person, as every plan a key makes does (``services.mission_key_record``), and its
  settings are built by the server from the profile. A build that fails reads ``KEY_LAUNCH_FAILED``; the detail is
  in the log.

Every other turn runs each handler as it is, held to the bounds above.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional, Tuple

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

Handler = Callable[..., Awaitable[Dict[str, Any]]]

UPDATE = "platform_update_intake_profile"
PLAN = "platform_plan_intake_build"
PROFILE_ID = "profile_id"
EDITABLE = ("company_name", "sectors", "brands", "standards", "voice_notes", "goals")
KEY_HELD_FIELDS = ("goals", "voice_notes")
TEXT_BOUNDS: Mapping[str, int] = {"company_name": 255, "voice_notes": 10_000}
# A list field: (most items, most characters an item holds).
LIST_BOUNDS: Mapping[str, Tuple[int, int]] = {"sectors": (50, 200), "standards": (50, 200), "goals": (20, 500)}
BRANDS = "brands"
BRANDS_MAX = 50
BRAND_NAME = "brand_name"
# The brands schema's fields (modules/intake/schemas.BRANDS_SCHEMA) and the most characters each holds.
BRAND_FIELDS: Mapping[str, int] = {BRAND_NAME: 200, "category": 200, "logo_url": 2048}
FINISHED_STAGES = frozenset({"profiled", "planned"})
MISSIONS_WRITE, MISSIONS_READ = "missions:write", "missions:read"

PROFILE_NOT_FOUND = "intake profile not found"  # handlers_intake's own words
PROFILE_ID_REQUIRED = "profile_id is required"
NO_FIELDS = ("Name at least one field to change: company_name, sectors, brands, standards, voice_notes or goals. "
             "Nothing was changed.")
NOT_TEXT = "{field} must be a text of at most {most:,} characters. Nothing was changed."
NOT_A_LIST = "{field} must be a list of at most {items} texts of at most {most} characters each. Nothing was changed."
NOT_BRANDS = (f"brands must be a list of at most {BRANDS_MAX} objects, each with brand_name and only "
              "brand_name, category and logo_url, each a text (brand_name and category at most 200 characters, "
              "logo_url at most 2,048). Nothing was changed.")
HELD_FOR_A_KEY = ("{field} is not set by a server key: a build launched later reads it into its Mission's goal as "
                  "the owner's own words. Correct company_name, sectors, brands or standards. Nothing was changed.")
NEEDS_MISSIONS_WRITE = ("The onboarding build starts a Mission, so a key launches one only when it also holds "
                        "missions:write. Nothing was launched.")
NOT_PROFILED = ("This profile's scan has not finished, so there is nothing to build from yet. Follow it with "
                "platform_get_intake_status. Nothing was launched.")
STILL_WAITS = ("A Mission launched from this profile still waits for its approval, so no second one was "
               "launched.")
WAITING_MISSION = " Its id: {mission_id}."
KEY_LAUNCH_FAILED = "The onboarding build could not be launched. Its reason is not given to a server key."
LAUNCH_FAILED = "The onboarding build could not be launched. Try again later."
RULE_UNREAD = "The profile could not be read just now, so nothing was launched. Try again later."


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _on_a_keys_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def edits_given(params: Mapping[str, Any]) -> Dict[str, Any]:
    """The editable fields ``params`` sends a value for (a field sent as null is not sent)."""
    return {field: params[field] for field in EDITABLE if params.get(field) is not None}


def _text_within(value: Any, most: int) -> bool:
    return isinstance(value, str) and len(value) <= most


def _list_refused(field: str, value: Any) -> Optional[str]:
    items, most = LIST_BOUNDS[field]
    fits = isinstance(value, list) and len(value) <= items and all(_text_within(item, most) for item in value)
    return None if fits else NOT_A_LIST.format(field=field, items=items, most=most)


def _a_brand(value: Any) -> bool:
    """One brand as the brands schema documents it: brand_name, and only its documented fields, each a text."""
    if not isinstance(value, dict) or not isinstance(value.get(BRAND_NAME), str) or not value[BRAND_NAME].strip():
        return False
    return all(key in BRAND_FIELDS and _text_within(item, BRAND_FIELDS[key]) for key, item in value.items())


def _brands_refused(value: Any) -> Optional[str]:
    fits = isinstance(value, list) and len(value) <= BRANDS_MAX and all(_a_brand(brand) for brand in value)
    return None if fits else NOT_BRANDS


def edit_refusal(edits: Mapping[str, Any]) -> Optional[str]:
    """Why ``edits`` (``edits_given``'s) are refused on any turn, or None (see the module)."""
    if not edits:
        return NO_FIELDS
    for field, value in edits.items():
        if field in TEXT_BOUNDS and not _text_within(value, TEXT_BOUNDS[field]):
            return NOT_TEXT.format(field=field, most=TEXT_BOUNDS[field])
        refused = _list_refused(field, value) if field in LIST_BOUNDS else None
        refused = refused or (_brands_refused(value) if field == BRANDS else None)
        if refused:
            return refused
    return None


def key_edit_refusal(edits: Mapping[str, Any]) -> Optional[str]:
    """On a server key's turn, the first field of ``edits`` a key does not set, refused by name; None otherwise."""
    if not _on_a_keys_turn():
        return None
    held = next((field for field in KEY_HELD_FIELDS if field in edits), None)
    return HELD_FOR_A_KEY.format(field=held) if held else None


def _waiting_mission(db: Any, workspace_id: Any, draft_plan: Any) -> Optional[str]:
    """The id of the Mission the profile's recorded plan names when it still waits for its approval, or None."""
    from core.models.orchestration import OrchestrationRun
    from core.models.orchestration_enums import RunState
    from modules.intake.wizard_steps import MISSION_RUN_ID, parse_profile_id

    run_id = parse_profile_id(draft_plan.get(MISSION_RUN_ID)) if isinstance(draft_plan, dict) else None
    if run_id is None:
        return None
    found = (db.query(OrchestrationRun.id)
             .filter(OrchestrationRun.id == run_id, OrchestrationRun.workspace_id == workspace_id,
                     OrchestrationRun.state == RunState.AWAITING_APPROVAL.value)
             .first())
    return str(found[0]) if found else None


def _plan_refused(db: Any, workspace_id: Any, params: Mapping[str, Any], reads_missions: bool) -> Optional[str]:
    """Why a key's build is refused once its scope is held (see the module), or None."""
    from modules.intake.wizard_steps import find_profile

    if params.get(PROFILE_ID) in (None, ""):
        return PROFILE_ID_REQUIRED
    profile = find_profile(db, params.get(PROFILE_ID), workspace_id)
    if profile is None:
        return PROFILE_NOT_FOUND
    if profile.status not in FINISHED_STAGES:
        return NOT_PROFILED
    waiting = _waiting_mission(db, workspace_id, profile.draft_plan)
    if waiting is None:
        return None
    return STILL_WAITS + (WAITING_MISSION.format(mission_id=waiting) if reads_missions else "")


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule a key's build meets before it runs: None when it may go on, otherwise its refusal in a plain
    sentence. Fails closed."""
    from core.security.surface import key_reads

    if action != PLAN:
        return _failed(RULE_UNREAD)
    if not key_reads(MISSIONS_WRITE):
        return _failed(NEEDS_MISSIONS_WRITE)
    try:
        said = await run_in_threadpool(_plan_refused, db, workspace_id, dict(params or {}), key_reads(MISSIONS_READ))
    except Exception:  # noqa: BLE001 — logged; fails closed with a plain sentence
        logger.exception("[intake-profile] the build rule could not read workspace %s", workspace_id)
        said = RULE_UNREAD
    return _failed(said) if said else None


def launch_failure(exc: BaseException) -> str:
    """What a failed build reads: on a server key's turn one fixed sentence; on any other turn the planner's own
    reason when it refused the plan, else a plain sentence. The detail is logged by the caller."""
    if _on_a_keys_turn():
        return KEY_LAUNCH_FAILED
    from modules.coordination.planner import PlanValidationError

    return f"Mission planning failed: {exc}" if isinstance(exc, PlanValidationError) else LAUNCH_FAILED


def a_keys_build(handler: Handler) -> Handler:
    """Wrap the build's handler: on a server key's turn the call meets ``key_rule`` first. Any other turn runs the
    handler as it is."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        if _on_a_keys_turn():
            refusal = await key_rule(db, workspace_id, PLAN, dict(params or {}))
            if refusal is not None:
                return refusal
        return await handler(db, workspace_id, params)
    return wrapped


__all__ = ["BRAND_FIELDS", "KEY_HELD_FIELDS", "KEY_LAUNCH_FAILED", "LAUNCH_FAILED", "NEEDS_MISSIONS_WRITE", "NOT_BRANDS",
           "NOT_PROFILED", "NO_FIELDS", "PROFILE_NOT_FOUND", "STILL_WAITS", "a_keys_build", "edit_refusal",
           "edits_given", "key_edit_refusal", "key_rule", "launch_failure"]
