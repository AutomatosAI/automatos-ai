"""The key card (PRD-287 US-501, US-502): what Auto's ``platform_show_key_card`` leaves on its reply.

A successful ``platform_show_key_card`` makes the reply carry one ``model_key@1`` part for its provider:
the provider's slug, its label, whether its key needs an address, and a reason line. The web chat draws
the card from it, and the card saves through ``POST /api/keys``, the Settings form's own route.

No key passes through the chat. The action takes none and the part carries none: not a key, not a key's
last characters. A string that looks like a key (``looks_like_a_key``) refuses the call, and is never
echoed, logged or kept in a part. The part is checked again where it is built (``key_card_part``), so a
key the answer might somehow carry never reaches a saved message.

Stdlib only: the chat's seams import it.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Mapping, Optional

from modules.tools.execution.server_params import SERVER_PARAMS

SHOW_KEY_CARD = "platform_show_key_card"
MODEL_KEY_PART = "model_key@1"
KEY_CARD_NAME = "the key card"   # the answer's ``name``: what a receipt names, never a parameter
REASON_MAX = 160
LABEL_MAX = 80
# A provider's slug as the registry writes them (openai, aws_bedrock, own_server…).
_SLUG = re.compile(r"^[a-z][a-z0-9_]{1,39}$")
# A key's usual openings, then the body of a key. Any long run of letters and digits mixing both reads
# as one too: no word, sentence or model id holds twenty of them without a break.
_KEY_PREFIXES = re.compile(
    r"(?<![A-Za-z0-9])(?:sk-|sk_|AIza|xai-|nvapi-|hf_|gsk_|gh[posru]_|github_pat_|dckr_pat_|"
    r"xox[abprs]-|xapp-|ATATT3x|cfut_|AKIA|ASIA|r8_|ya29\.)[A-Za-z0-9_.\-]{8,}"
    r"|-----BEGIN\s+[A-Z0-9 ]*PRIVATE\s+KEY-----"
    r"|(?<![A-Za-z0-9])(?i:Bearer)\s+[A-Za-z0-9._\-]{16,}",
)
_LONG_RUN = re.compile(r"[A-Za-z0-9]{20,}")
_SEGMENTED_TOKEN = re.compile(r"(?<![A-Za-z0-9_/-])[A-Za-z0-9_-]{32,}(?![A-Za-z0-9_/-])")
_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}$")
_MIN_LETTERS = 2
_MIN_DIGITS = 2
KEY_IN_A_PARAMETER = ("I can't take a key in the chat. The key card asks for it and saves it straight to "
                      "Settings; call this again with only the provider and, if it is for one agent, "
                      "that agent's id.")


def _mixed(run: str) -> bool:
    letters = sum(1 for char in run if char.isalpha())
    return letters >= _MIN_LETTERS and len(run) - letters >= _MIN_DIGITS


_WORD_OR_SHORT_NUM_SEG = re.compile(r"^(?:[A-Z][a-z]{1,19}|[A-Z]{2,8}|[a-z]{2,19}|\d{1,4})$")


def _is_segmented_secret(token: str) -> bool:
    """True for high-entropy segmented tokens (mixed upper+lower+digits), never UUIDs, lowercase slugs, or descriptive names."""
    if _UUID_RE.fullmatch(token):
        return False
    segments = [seg for seg in re.split(r"[-_]+", token) if seg]
    if len(segments) >= 3 and all(_WORD_OR_SHORT_NUM_SEG.fullmatch(seg) for seg in segments):
        return False
    stripped = token.replace("-", "").replace("_", "")
    if not _mixed(stripped):
        return False
    has_upper = any(c.isupper() for c in stripped)
    has_lower = any(c.islower() for c in stripped)
    return has_upper and has_lower


def _as_read(text: str) -> str:
    """``text`` as a person reads it: NFKC-normalised (full-width letters become plain ones) with the
    format characters (category Cf: zero-width spaces and joiners among them) removed."""
    return "".join(char for char in unicodedata.normalize("NFKC", text) if unicodedata.category(char) != "Cf")


def looks_like_a_key(text: Any) -> bool:
    """Whether ``text`` holds something shaped like a secret key: a known key opening followed by a key's
    body, a 20+ char mixed alphanumeric run, or a 32+ char mixed alphanumeric token with dashes/underscores."""
    if not isinstance(text, str) or not text:
        return False
    read = _as_read(text)
    if _KEY_PREFIXES.search(read):
        return True
    if any(_mixed(run) for run in _LONG_RUN.findall(read)):
        return True
    return any(_is_segmented_secret(run) for run in _SEGMENTED_TOKEN.findall(read))


def _contains_key(value: Any) -> bool:
    if isinstance(value, str):
        return looks_like_a_key(value)
    if isinstance(value, Mapping):
        return any(looks_like_a_key(str(k)) or _contains_key(v) for k, v in value.items())
    if isinstance(value, (list, tuple, set)):
        return any(_contains_key(item) for item in value)
    return False


def key_shaped_parameter(params: Mapping[str, Any]) -> Optional[str]:
    """The name of the first caller-given parameter whose name or nested value looks like a key, or None. Only the
    parameters the executor sets itself (``SERVER_PARAMS``) are skipped; every other name is the caller's."""
    for name, value in params.items():
        if name in SERVER_PARAMS:
            continue
        if looks_like_a_key(str(name)) or _contains_key(value):
            return str(name)
    return None


def one_line(text: Any, limit: int) -> Optional[str]:
    """``text`` on one line, its spacing collapsed, cut to ``limit`` characters; None when empty."""
    if not isinstance(text, str):
        return None
    flat = " ".join(text.split())
    if not flat:
        return None
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def key_card_part(card: Any) -> Optional[Dict[str, Any]]:
    """The ``model_key@1`` part of a key card an answer carries, or None when it is not one: a slug the
    registry's shape allows, a label, whether an address is needed, and a reason line, each checked;
    nothing in it shaped like a key."""
    if not isinstance(card, Mapping):
        return None
    provider, label = card.get("provider"), one_line(card.get("label"), LABEL_MAX)
    needs_address, reason = card.get("needs_address"), one_line(card.get("reason"), REASON_MAX)
    if not isinstance(provider, str) or not _SLUG.match(provider) or label is None:
        return None
    if not isinstance(needs_address, bool) or looks_like_a_key(label) or looks_like_a_key(reason):
        return None
    return {"type": MODEL_KEY_PART, "provider": provider, "label": label, "needs_address": needs_address,
            "reason": reason}


__all__ = ["KEY_CARD_NAME", "KEY_IN_A_PARAMETER", "LABEL_MAX", "MODEL_KEY_PART", "REASON_MAX", "SHOW_KEY_CARD",
           "key_card_part", "key_shaped_parameter", "looks_like_a_key", "one_line"]
