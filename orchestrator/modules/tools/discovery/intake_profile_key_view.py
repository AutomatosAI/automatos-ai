"""PRD-299 Wave 4 (onboarding): what a server key holding ``onboarding:read`` reads of a business profile through
``platform_get_intake_status`` with ``include_profile`` (``handlers_intake``; ``modules.intake.wizard_steps
.profile_fields``).

On a server key's turn ``intake_key_view.scan_as_a_key_reads_it`` gives the profile by its documented names only
(R5), each as the profile stores it when it has the documented shape:

- ``sectors``, ``standards`` and ``goals``: their texts (anything else a list holds is left out);
- ``brands``: each brand's documented fields (``brand_name``, ``category``, ``logo_url``) that are texts, for each
  brand that has a name;
- ``voice_notes``: the opening text of pages the crawler fetched, so it is given inside the platform's fence for
  outside text (``modules.tools.untrusted_output``, as ``web_key_view`` fences a fetched page) and the answer is
  marked ``external_untrusted_source: web`` (``outside_text_mark``);
- ``plan`` (the onboarding build's Mission id and goal): only to a key that also holds ``missions:read``, as a
  Mission's id and goal are the Missions category's.

Pure but for reading the turn's scopes: a new dict, built from the one given.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping

PROFILE = "profile"
TEXT_LISTS = ("sectors", "standards", "goals")
BRANDS = "brands"
BRAND_FIELDS = ("brand_name", "category", "logo_url")
VOICE_NOTES = "voice_notes"
PLAN = "plan"
PLAN_FIELDS = ("mission_id", "goal")
MISSIONS_READ = "missions:read"
TOOL = "platform_get_intake_status"
VOICE_BUDGET = 12_000  # characters of the fenced voice notes, written as JSON text


def _texts(value: Any) -> List[str]:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _brands(value: Any) -> List[Dict[str, str]]:
    kept = []
    for brand in value if isinstance(value, list) else []:
        if isinstance(brand, Mapping) and isinstance(brand.get("brand_name"), str):
            kept.append({field: brand[field] for field in BRAND_FIELDS if isinstance(brand.get(field), str)})
    return kept


def _plan(value: Any) -> Any:
    from core.security.surface import key_reads

    if not isinstance(value, Mapping) or not key_reads(MISSIONS_READ):
        return None
    return {field: value[field] for field in PLAN_FIELDS if isinstance(value.get(field), str)}


def profile_as_a_key_reads_it(profile: Mapping[str, Any]) -> Dict[str, Any]:
    """``profile`` (``wizard_steps.profile_fields``'s) as a server key reads it (see the module)."""
    from modules.tools.discovery.web_key_view import fenced

    read: Dict[str, Any] = {field: _texts(profile.get(field)) for field in TEXT_LISTS}
    read[BRANDS] = _brands(profile.get(BRANDS))
    notes = profile.get(VOICE_NOTES)
    read[VOICE_NOTES] = fenced(notes, TOOL, VOICE_BUDGET) if isinstance(notes, str) and notes else None
    plan = _plan(profile.get(PLAN))
    if plan:
        read[PLAN] = plan
    return read


def outside_text_mark(data: Mapping[str, Any]) -> Dict[str, str]:
    """``{external_untrusted_source: web}`` when ``data`` (a key's narrowed answer) holds fenced voice notes;
    empty otherwise."""
    from modules.tools.discovery.web_key_view import WEB_SOURCE
    from modules.tools.untrusted_output import EXTERNAL_SOURCE_KEY

    profile = data.get(PROFILE)
    return {EXTERNAL_SOURCE_KEY: WEB_SOURCE} if isinstance(profile, Mapping) and profile.get(VOICE_NOTES) else {}


__all__ = ["outside_text_mark", "profile_as_a_key_reads_it"]
