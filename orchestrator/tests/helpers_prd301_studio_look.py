"""PRD-301 — test helpers: a Studio look built from its ten colours, with tokens that pass the server's check.

The browser derives a look's tokens with ``lookToStudioTokens``; these tests need tokens of the right names and
forms whose pairs pass, not the browser's exact values, so each token here is one of the five colours (or Studio's
own status values), as ``hexToTriplet`` (``frontend/lib/look-kit/hsl.ts``) writes a triplet.
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

from services.themes.mobile_contrast import contrast_ratio  # noqa: E402
from services.themes.studio_look_data import STUDIO_LOOK_SCHEMA  # noqa: E402

# The Plain preset's colours (data/studio_presets.json): every pair passes with a wide margin.
PLAIN_COLOURS: Dict[str, Dict[str, str]] = {
    "light": {"accent": "#1d4ed8", "background": "#ffffff", "surface": "#f7f8fa", "text": "#111418", "border": "#878e99"},
    "dark": {"accent": "#7cb0ff", "background": "#0f1115", "surface": "#181b21", "text": "#f2f4f7", "border": "#646c7a"},
}
PLAIN_FONTS = {"body": "geist", "heading": "geist", "code": "geist-mono", "headingWeight": 600, "headingCase": "as-written"}
PLAIN_SHAPE = {"radius": 6, "borderWidth": 1, "shadow": "none"}
# studio-tokens.ts STUDIO_STATUS_LIGHT and STUDIO_STATUS_DARK.
STATUS = {
    "light": {"--success": "82 30% 33%", "--warning": "47 73% 56%", "--warn-ink": "38 78% 27%", "--info": "213 51% 23%",
              "--running": "40 20% 36%"},
    "dark": {"--success": "82 35% 52%", "--warning": "47 70% 60%", "--warn-ink": "47 70% 60%", "--info": "213 55% 68%",
             "--running": "40 20% 65%"},
}
WHITE, BLACK = "#ffffff", "#000000"
TINT_ALPHA = {"light": "0.10", "dark": "0.14"}


def _number(value: float) -> str:
    """hsl.ts formatNumber: at most two decimals (Math.round), no trailing zeros."""
    rounded = math.floor(value * 100 + 0.5) / 100
    return f"{rounded:.2f}".rstrip("0").rstrip(".")


def hex_to_triplet(hex_colour: str) -> str:
    """hsl.ts hexToTriplet, step for step."""
    red, green, blue = (int(hex_colour[start:start + 2], 16) / 255 for start in (1, 3, 5))
    high, low = max(red, green, blue), min(red, green, blue)
    delta, lightness = high - low, (high + low) / 2
    saturation = 0 if delta == 0 else delta / (1 - abs(2 * lightness - 1))
    if delta == 0:
        hue = 0.0
    elif high == red:
        hue = 60 * (((green - blue) / delta + 6) % 6)
    elif high == green:
        hue = 60 * ((blue - red) / delta + 2)
    else:
        hue = 60 * ((red - green) / delta + 4)
    wrapped_hue = float(_number(hue)) % 360
    return f"{_number(wrapped_hue)} {_number(saturation * 100)}% {_number(lightness * 100)}%"


def wrapped(hex_colour: str, alpha: Optional[str] = None) -> str:
    triplet = hex_to_triplet(hex_colour)
    return f"hsl({triplet})" if alpha is None else f"hsl({triplet} / {alpha})"


def _ink(accent: str) -> str:
    return WHITE if contrast_ratio(WHITE, accent) >= contrast_ratio(BLACK, accent) else BLACK


def tone_tokens(colours: Mapping[str, str], tone: str) -> Dict[str, str]:
    """Every token lookToStudioTokens writes, each one of the tone's five colours (or Studio's status values)."""
    bg, card, text, border, accent = (colours[k] for k in ("background", "surface", "text", "border", "accent"))
    triplets = {
        "--background": bg, "--background-gradient-from": bg, "--background-gradient-to": bg, "--card": card,
        "--popover": card, "--secondary": bg, "--muted": card, "--cc-hover": card, "--border": border,
        "--input": border, "--glass-border-hover": border, "--cc-hover-border": border, "--foreground": text,
        "--card-foreground": text, "--popover-foreground": text, "--secondary-foreground": text,
        "--muted-foreground": text, "--accent": text, "--accent-foreground": bg, "--destructive": text,
        "--destructive-foreground": bg, "--primary": accent, "--primary-foreground": _ink(accent), "--ring": accent,
    }
    aliases = {
        "--paper": wrapped(card), "--bg-1": wrapped(bg), "--bg-2": wrapped(bg), "--fg": wrapped(text),
        "--fg-2": wrapped(text), "--fg-3": wrapped(text), "--border-2": wrapped(border),
        "--accent-2": wrapped(text, TINT_ALPHA[tone]),
    }
    return {**{name: hex_to_triplet(value) for name, value in triplets.items()}, **STATUS[tone], **aliases}


def colours_with_tokens(colours: Mapping[str, Mapping[str, str]] = PLAIN_COLOURS) -> Dict[str, Any]:
    """A colours group (contract ``StudioColours``): both tones and their tokens."""
    return {
        "light": dict(colours["light"]), "dark": dict(colours["dark"]),
        "tokens": {tone: tone_tokens(colours[tone], tone) for tone in ("light", "dark")},
    }


def with_tone(colours: Mapping[str, Mapping[str, str]], tone: str, **changes: str) -> Dict[str, Dict[str, str]]:
    """``colours`` with some of one tone's fields changed (a new object)."""
    return {**copy.deepcopy(dict(colours)), tone: {**colours[tone], **changes}}


def plain_look(**overrides: Any) -> Dict[str, Any]:
    """A full, valid look (contract ``StudioLook``) from the Plain preset's values, with top-level overrides."""
    look = {
        "schema": STUDIO_LOOK_SCHEMA, "preset": "plain", "colours": colours_with_tokens(),
        "fonts": dict(PLAIN_FONTS), "shape": dict(PLAIN_SHAPE), "density": "standard", "motion": "full",
    }
    return {**look, **overrides}


def codes_at(errors) -> set:
    """``{(code, path)}`` of a list of errors."""
    return {(error["code"], error["path"]) for error in errors}
