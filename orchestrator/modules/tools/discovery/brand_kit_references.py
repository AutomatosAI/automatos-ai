"""``platform_get_brand_kit``'s ``style_references``: what ``GET /api/documents/brand-kit/references`` answers (PRD-299 W4).

The kit's style references (each its id, note, stance, content type, size and when it was added), the style profile
Auto read from them, and whether liked images go to AI tools as references (``send_liked``), read through the
functions the route reads (``modules.documents.brand_references.style_of`` and ``listed``). A reference's storage
path is never listed, on any turn (``listed`` leaves it out).

On a server key's turn each reference is given without its ``url``, an app route behind a member's sign-in (as a
Deliverable's link is left out); the image itself stays on that route. The profile is read by its documented
names alone (``PROFILE_FIELDS``, ``modules.documents.brand_style``): anything else a later change stores beside
them is not given. Every other turn reads them as the route answers them.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

STYLE_REFERENCES = "style_references"
LEFT_OUT_FOR_A_KEY = ("url",)
PROFILE_FIELDS = ("palette", "mood", "composition", "avoid", "read_at", "reference_ids")


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _profile_as_a_key_reads(profile: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(profile, Mapping):
        return None
    return {name: profile.get(name) for name in PROFILE_FIELDS if name in profile}


def style_references(settings: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The workspace's style references, profile and ``send_liked`` (see the module), in a new dict."""
    from modules.documents import brand_references as refs

    style = refs.style_of(settings)
    listed = [refs.listed(ref) for ref in style["references"]]
    if not _server_key_turn():
        return {"references": listed, "profile": style["profile"], "send_liked": style["send_liked"]}
    seen = [{key: value for key, value in ref.items() if key not in LEFT_OUT_FOR_A_KEY} for ref in listed]
    return {"references": seen, "profile": _profile_as_a_key_reads(style["profile"]), "send_liked": style["send_liked"]}


__all__ = ["LEFT_OUT_FOR_A_KEY", "PROFILE_FIELDS", "STYLE_REFERENCES", "style_references"]
