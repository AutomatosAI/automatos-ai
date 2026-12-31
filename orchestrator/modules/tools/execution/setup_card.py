"""Track B (IDEA-068): Server-pinned guided setup manifests & ``setup_connection@1`` turn part.

No secret ever passes through chat, tool arguments, or ``Message.parts``. Every external deep-link
URL, setup checklist, required scope list, and form field list is rebuilt exclusively from the
server-pinned ``SETUP_MANIFESTS`` registry (never from model or user tool arguments) so prompt
injection cannot inject phishing URLs or arbitrary form destinations.

Stdlib only: chat seams (``consumers.chatbot.turn_parts``) import this directly.
"""
from __future__ import annotations

import re
from typing import Any, Dict, FrozenSet, Mapping, Optional
from urllib.parse import urlparse

from core.credentials.connection_specs import (
    SetupFieldSpec,
    SetupManifest,
    setup_aliases_map,
    setup_manifests_map,
)
from modules.tools.execution.key_card import LABEL_MAX, REASON_MAX, looks_like_a_key, one_line

SHOW_SETUP_CARD = "platform_show_setup_card"
SETUP_CONNECTION_PART = "setup_connection@1"
SETUP_CARD_NAME = "the setup card"
SLOT_NAME_MAX = 64
_SLOT_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")

SETUP_SECRET_IN_CHAT = (
    "I can't take credentials or tokens in the chat. Use the guided setup card below to paste them "
    "directly into your encrypted workspace vault — call this again with only credential_type (and "
    "optional slot_name)."
)

_URL_IN_TEXT_RE = re.compile(r"(?:https?://|://|\bwww\.)", re.I)

ALLOWED_DEEP_LINK_HOSTS: FrozenSet[str] = frozenset({
    "app.docker.com",
    "console.aws.amazon.com",
    "console.firebase.google.com",
    "dash.cloudflare.com",
    "github.com",
    "id.atlassian.com",
})


SETUP_MANIFESTS: Mapping[str, SetupManifest] = setup_manifests_map()

_ALIASES: Mapping[str, str] = setup_aliases_map()


def normalize_credential_type(raw: Any) -> Optional[str]:
    """Normalize a requested credential type slug to one of the server-pinned manifest keys."""
    if not isinstance(raw, str):
        return None
    slug = raw.strip().lower().replace("-", "_").replace(" ", "_")
    canonical = _ALIASES.get(slug, slug)
    return canonical if canonical in SETUP_MANIFESTS else None


ALLOWED_DEEP_LINK_URLS: FrozenSet[str] = frozenset(m.deep_link_url for m in SETUP_MANIFESTS.values())


def is_allowed_deep_link(url: Any) -> bool:
    """True only for exact server-pinned HTTPS setup URLs with no userinfo, port, query, or fragment."""
    if not isinstance(url, str) or not url.strip():
        return False
    cleaned = url.strip()
    if cleaned not in ALLOWED_DEEP_LINK_URLS:
        return False
    parsed = urlparse(cleaned)
    return (
        parsed.scheme == "https"
        and parsed.hostname in ALLOWED_DEEP_LINK_HOSTS
        and "@" not in parsed.netloc
        and parsed.port is None
        and not parsed.query
        and not parsed.fragment
    )


def sanitize_reason(raw: Any) -> Optional[str]:
    """Return a clean one-line reason with no secret shapes and no embedded URLs."""
    text = one_line(raw, REASON_MAX)
    if text is None or looks_like_a_key(text) or _URL_IN_TEXT_RE.search(text):
        return None
    return text


def sanitize_slot_name(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > SLOT_NAME_MAX or not _SLOT_RE.fullmatch(cleaned):
        return None
    return None if looks_like_a_key(cleaned) else cleaned


def setup_card_part(card: Any) -> Optional[Dict[str, Any]]:
    """Build a verified ``setup_connection@1`` turn part solely from the server-pinned manifest.

    Any URL, field list, or scope list carried in ``card`` is discarded and rebuilt from
    ``SETUP_MANIFESTS`` to prevent prompt-injected phishing links or secret exfiltration.
    """
    if not isinstance(card, Mapping):
        return None
    canonical = normalize_credential_type(card.get("credential_type"))
    if canonical is None:
        return None
    manifest = SETUP_MANIFESTS[canonical]
    if not is_allowed_deep_link(manifest.deep_link_url):
        return None
    raw_reason = one_line(card.get("reason"), REASON_MAX)
    if raw_reason is not None and looks_like_a_key(raw_reason):
        return None
    reason = sanitize_reason(raw_reason)
    slot_name = sanitize_slot_name(card.get("slot_name"))
    display = one_line(manifest.display_name, LABEL_MAX) or canonical
    return {
        "type": SETUP_CONNECTION_PART,
        **manifest.as_dict(),
        "display_name": display,
        "slot_name": slot_name,
        "reason": reason,
    }


__all__ = [
    "ALLOWED_DEEP_LINK_HOSTS",
    "ALLOWED_DEEP_LINK_URLS",
    "SETUP_CARD_NAME",
    "SETUP_CONNECTION_PART",
    "SETUP_MANIFESTS",
    "SETUP_SECRET_IN_CHAT",
    "SHOW_SETUP_CARD",
    "SLOT_NAME_MAX",
    "SetupFieldSpec",
    "SetupManifest",
    "is_allowed_deep_link",
    "normalize_credential_type",
    "sanitize_reason",
    "sanitize_slot_name",
    "setup_card_part",
]
