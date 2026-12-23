"""PRD-299 Wave 4: the business profile's ActionDefinitions (onboarding): correct the profile an intake scan
built, launch the onboarding build from it, and read chosen pages of its site.

Handlers: ``handlers_intake_profile``. What each call may carry: ``intake_profile_key_writes`` and
``intake_scrape_key_writes``. Each schema's ``required`` names exactly what its handler cannot run without.
"""
from __future__ import annotations

from typing import Any, Dict

from .action_registry import ActionDefinition, ActionRegistry

PROFILE_ID: Dict[str, Any] = {
    "type": "string",
    "description": "The intake profile_id platform_scan_business_site returned.",
}
TEXTS = {"type": "string", "maxLength": 200}
BRAND: Dict[str, Any] = {
    "type": "object",
    "properties": {"brand_name": {"type": "string", "maxLength": 200},
                   "category": {"type": "string", "maxLength": 200},
                   "logo_url": {"type": "string", "maxLength": 2048}},
    "required": ["brand_name"],
}
UPDATE_PARAMS: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "profile_id": PROFILE_ID,
        "company_name": {"type": "string", "maxLength": 255},
        "sectors": {"type": "array", "items": TEXTS, "maxItems": 50},
        "brands": {"type": "array", "items": BRAND, "maxItems": 50},
        "standards": {"type": "array", "items": TEXTS, "maxItems": 50},
        "voice_notes": {"type": "string", "maxLength": 10000},
        "goals": {"type": "array", "items": {"type": "string", "maxLength": 500}, "maxItems": 20},
    },
    "required": ["profile_id"],
}
UPDATE_SAYS = (
    "Correct the business profile an intake scan built: the company name, the sectors it serves, its brands, the "
    "standards it meets, its voice notes and its goals. Only the fields sent change; send at least one. Read the "
    "profile first with platform_get_intake_status and include_profile=true. Returns {profile_id, "
    "updated_fields, status}."
)
PLAN_PARAMS: Dict[str, Any] = {"type": "object", "properties": {"profile_id": PROFILE_ID}, "required": ["profile_id"]}
PLAN_SAYS = (
    "Launch the onboarding build for a finished business profile: a Mission whose goal is drawn from the profile "
    "(company, sectors, brands, standards, voice and goals) and whose team is the archetype's default. The plan "
    "waits for approval like any new Mission. Returns {profile_id, mission_id, goal}."
)
SCRAPE_PARAMS: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "profile_id": PROFILE_ID,
        "pages": {"type": "array", "items": {"type": "string", "maxLength": 2048}, "minItems": 1,
                  "description": ("Page addresses from the scan's map, each once; at most the install's "
                                  "pages-per-scan limit.")},
    },
    "required": ["profile_id", "pages"],
}
SCRAPE_SAYS = (
    "Read chosen pages of a business site an intake scan has already mapped: they are crawled, read into the "
    "workspace's documents and Knowledge Graph, and turned into the business profile, in the background. Name "
    "pages the scan's map found. Follow it with platform_get_intake_status. Returns {profile_id, status, "
    "pages_started}."
)
TAGS = ["onboarding", "intake", "write", "auto"]


def register_intake_profile_actions(registry: ActionRegistry) -> None:
    """Register the business profile's edit, onboarding build and page read (PRD-299 Wave 4)."""
    registry.register(ActionDefinition(
        name="platform_update_intake_profile", description=UPDATE_SAYS, category="onboarding",
        parameters=UPDATE_PARAMS, permission_level="write", requires_confirmation=False, tags=TAGS,
        examples=["correct the company name on intake profile <id>", "add the sectors the business serves"],
    ))
    registry.register(ActionDefinition(
        name="platform_plan_intake_build", description=PLAN_SAYS, category="onboarding",
        parameters=PLAN_PARAMS, permission_level="write", requires_confirmation=False, tags=TAGS,
        examples=["launch the onboarding build for profile <id>", "build from the business profile"],
    ))
    registry.register(ActionDefinition(
        name="platform_scrape_intake_pages", description=SCRAPE_SAYS, category="onboarding",
        parameters=SCRAPE_PARAMS, permission_level="write", requires_confirmation=False, tags=TAGS,
        examples=["read the about and services pages the scan found", "scrape these pages of the mapped site"],
    ))


__all__ = ["register_intake_profile_actions"]
