"""PRD-301 §4.5 (D7) — the server's check of the Studio tokens a look carries: it never paints a token it didn't check.

The browser derives a look's tokens with ``frontend/lib/look-kit/studio-tokens.ts`` ``lookToStudioTokens``
(one copy of the derivation) and sends them beside the ten colours, per tone (``colours.tokens``). Here,
per tone:

* **names**: only the names ``lookToStudioTokens`` writes (:data:`STUDIO_TOKEN_NAMES`), and every one of
  them, so a look never leaves one of Studio's own values painted under it;
* **values**: a triplet token is an ``H S% L%`` triplet the web paints (``mobile_tokens.is_studio_triplet``);
  an alias globals.css writes pre-wrapped (:data:`STUDIO_ALIAS_TOKENS`) is ``hsl(<triplet>)`` or
  ``hsl(<triplet> / <alpha>)``;
* **binding**: ``--background`` is the background, ``--foreground`` the text, ``--card`` the surface and
  ``--border`` the border, compared as colours (``parse_colour``) with one step per channel allowed for the
  triplet's rounding;
* **contrast**: every ``MOBILE_CONTRAST_PAIRS`` pair at its AA level, text on the surface and the faded text
  (``--fg-3``) on the background and the surface at ``MOBILE_AA_TEXT``, and the border on the background at
  ``MOBILE_AA_UI`` when the look's border width is above 0. A failing pair is ``STUDIO_LOOK_CONTRAST`` naming the
  colour field to change (``colours.light.text``) and ``pair: {foreground, background, ratio, needed}``.

The ratios are ``mobile_contrast.contrast_ratio`` over ``mobile_tokens.relative_luminance`` (contrast.ts's maths).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

from services.themes.contract import MOBILE_AA_TEXT, MOBILE_AA_UI, MOBILE_CONTRAST_PAIRS, ThemeError, echo, theme_error
from services.themes.mobile_contrast import contrast_ratio
from services.themes.mobile_tokens import is_studio_triplet, parse_colour
from services.themes.studio_look_data import TONES

# frontend/lib/look-kit/studio-tokens.ts lookToStudioTokens: fillTokens, textTokens, consequenceTokens (less
# --accent-2), STUDIO_STATUS_TOKEN_NAMES and studioAccentTokens, each an 'H S% L%' triplet.
STUDIO_TRIPLET_TOKENS: Tuple[str, ...] = (
    "--background", "--background-gradient-from", "--background-gradient-to", "--card", "--popover", "--secondary",
    "--muted", "--cc-hover", "--border", "--input", "--glass-border-hover", "--cc-hover-border",
    "--foreground", "--card-foreground", "--popover-foreground", "--secondary-foreground", "--muted-foreground",
    "--accent", "--accent-foreground", "--destructive", "--destructive-foreground",
    "--success", "--warning", "--warn-ink", "--info", "--running",
    "--primary", "--primary-foreground", "--ring",
)
# studio-tokens.ts aliasTokens and consequenceTokens' --accent-2: written pre-wrapped, as globals.css writes them.
STUDIO_ALIAS_TOKENS: Tuple[str, ...] = ("--paper", "--bg-1", "--bg-2", "--fg", "--fg-2", "--fg-3", "--border-2", "--accent-2")
STUDIO_TOKEN_NAMES: Tuple[str, ...] = STUDIO_TRIPLET_TOKENS + STUDIO_ALIAS_TOKENS

# (token, colour field): the base tokens are the colours they claim to come from.
BASE_BINDINGS: Tuple[Tuple[str, str], ...] = (
    ("--background", "background"), ("--foreground", "text"), ("--card", "surface"), ("--border", "border"),
)
# §4.5's text pairs beyond MOBILE_CONTRAST_PAIRS: text on the surface, the faded text on the background and surface.
EXTRA_TEXT_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("--foreground", "--card", "text"), ("--fg-3", "--background", "text"), ("--fg-3", "--card", "text"),
)
CHECKED_PAIRS: Tuple[Tuple[str, str, str], ...] = tuple(MOBILE_CONTRAST_PAIRS) + EXTRA_TEXT_PAIRS
TEXT_KIND = "text"
BORDER_PAIR = ("--border", "--background")

# The colour field a person changes to fix a failing pair, by the pair's first token. The consequence and
# status colours are Studio's own made readable on the ground (PRD-268 K13), so the ground is the lever.
TOKEN_FIELDS: Mapping[str, str] = {
    "--foreground": "text", "--card-foreground": "text", "--popover-foreground": "text",
    "--secondary-foreground": "text", "--muted-foreground": "text", "--fg-3": "text",
    "--primary": "accent", "--primary-foreground": "accent", "--ring": "accent",
    "--border": "border",
}
DEFAULT_FIELD = "background"
# A colour field's base token, and the (field, ground, needed) pairs a preset's raw colours are held to.
FIELD_TOKENS: Mapping[str, str] = {
    "text": "--foreground", "background": "--background", "surface": "--card", "accent": "--primary", "border": "--border",
}
RAW_PAIRS: Tuple[Tuple[str, str, float], ...] = (
    ("text", "background", MOBILE_AA_TEXT), ("text", "surface", MOBILE_AA_TEXT), ("accent", "background", MOBILE_AA_UI),
)

# One step per channel: hexToTriplet rounds to two decimals, so the triplet can paint a channel one off.
CHANNEL_TOLERANCE = 1
HEX_BASE = 16
HEX_CHANNEL_STARTS: Tuple[int, ...] = (1, 3, 5)
RATIO_DECIMALS = 2
ALPHA_MAX = 1.0
ALIAS_PATTERN = re.compile(r"hsl\(([0-9. %]+?)(?: / ([0-9]{1,3}(?:\.[0-9]{1,3})?))?\)")

TOKEN_ERROR_CODES: Tuple[str, ...] = (
    "STUDIO_LOOK_UNKNOWN_TOKEN", "STUDIO_LOOK_MISSING_TOKEN", "STUDIO_LOOK_BAD_TOKEN", "STUDIO_LOOK_TOKEN_UNBOUND",
    "STUDIO_LOOK_CONTRAST",
)


def _at(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def alias_colour(value: Any) -> Optional[str]:
    """An alias's colour as ``#RRGGBB`` when it is ``hsl(<triplet>)`` or ``hsl(<triplet> / <alpha>)``, else None."""
    match = ALIAS_PATTERN.fullmatch(value) if isinstance(value, str) else None
    if match is None or not is_studio_triplet(match.group(1)):
        return None
    if match.group(2) is not None and float(match.group(2)) > ALPHA_MAX:
        return None
    return parse_colour(match.group(1))


def token_colour(name: str, value: Any) -> Optional[str]:
    """A token's colour as ``#RRGGBB`` when its value has its kind's form, else None."""
    if name in STUDIO_ALIAS_TOKENS:
        return alias_colour(value)
    return parse_colour(value) if is_studio_triplet(value) else None


def _tone_form_errors(tokens: Mapping[str, Any], path: str) -> List[ThemeError]:
    errors: List[ThemeError] = []
    for name, value in tokens.items():
        where = _at(path, echo(str(name)))
        if name not in STUDIO_TOKEN_NAMES:
            errors.append(theme_error("STUDIO_LOOK_UNKNOWN_TOKEN", where, f'"{echo(str(name))}" isn\'t a Studio token.'))
        elif token_colour(name, value) is None:
            form = "hsl(H S% L%)" if name in STUDIO_ALIAS_TOKENS else "an 'H S% L%' triplet"
            errors.append(theme_error("STUDIO_LOOK_BAD_TOKEN", where, f"{name} must be {form}."))
    errors += [
        theme_error("STUDIO_LOOK_MISSING_TOKEN", _at(path, name), f"The {name} token is missing.")
        for name in STUDIO_TOKEN_NAMES if name not in tokens
    ]
    return errors


def token_form_errors(tokens: Mapping[str, Any], path: str) -> List[ThemeError]:
    """Names and values of ``{light: {...}, dark: {...}}``; the caller checked it is that shape."""
    return [error for tone in TONES for error in _tone_form_errors(tokens[tone], _at(path, tone))]


def _channels(hex_colour: str) -> Tuple[int, ...]:
    return tuple(int(hex_colour[start:start + 2], HEX_BASE) for start in HEX_CHANNEL_STARTS)


def same_colour(first: str, second: str) -> bool:
    """Two ``#rrggbb`` colours (either case) at most one step apart on every channel."""
    return all(abs(a - b) <= CHANNEL_TOLERANCE for a, b in zip(_channels(first), _channels(second)))


def _binding_errors(colours: Mapping[str, str], tokens: Mapping[str, Any], path: str) -> List[ThemeError]:
    errors: List[ThemeError] = []
    for name, field in BASE_BINDINGS:
        painted = token_colour(name, tokens[name])
        if painted is not None and not same_colour(painted, colours[field]):
            errors.append(theme_error(
                "STUDIO_LOOK_TOKEN_UNBOUND", _at(path, name), f"{name} must be the look's {field} colour.",
            ))
    return errors


def _pair_error(tone: str, pair: Tuple[str, str], measured: Tuple[float, float], path: str, field: str) -> ThemeError:
    """A failing pair at ``colours.<tone>.<field>``; ``measured`` is (ratio, needed)."""
    foreground, background = pair
    ratio, needed = measured
    shown = round(ratio, RATIO_DECIMALS)
    message = (
        f"In {tone}, {foreground} on {background} is {shown:.2f}:1; it needs at least {needed:g}:1. "
        f"Change the {field} colour."
    )
    return {
        **theme_error("STUDIO_LOOK_CONTRAST", _at(_at(path, tone), field), message),
        "pair": {"foreground": foreground, "background": background, "ratio": shown, "needed": needed},
    }


def _pair_errors(tone: str, tokens: Mapping[str, Any], path: str) -> List[ThemeError]:
    errors: List[ThemeError] = []
    for foreground, background, kind in CHECKED_PAIRS:
        first, second = token_colour(foreground, tokens[foreground]), token_colour(background, tokens[background])
        needed = MOBILE_AA_TEXT if kind == TEXT_KIND else MOBILE_AA_UI
        ratio = contrast_ratio(first, second)
        if ratio < needed:
            field = TOKEN_FIELDS.get(foreground, DEFAULT_FIELD)
            errors.append(_pair_error(tone, (foreground, background), (ratio, needed), path, field))
    return errors


def _border_errors(tone: str, colours: Mapping[str, str], border_width: Any, path: str) -> List[ThemeError]:
    if not border_width:
        return []
    ratio = contrast_ratio(colours["border"], colours["background"])
    return [] if ratio >= MOBILE_AA_UI else [_pair_error(tone, BORDER_PAIR, (ratio, MOBILE_AA_UI), path, "border")]


def colour_check_errors(colours: Mapping[str, Any], border_width: Any, path: str) -> List[ThemeError]:
    """The §4.5 check of a colours group whose shape the caller already checked (five hex per tone, a tokens map).

    The binding and contrast checks run only when every token has its form, so nothing here raises.
    """
    tokens = colours["tokens"]
    errors = token_form_errors(tokens, _at(path, "tokens"))
    if errors:
        return errors
    for tone in TONES:
        errors += _binding_errors(colours[tone], tokens[tone], _at(_at(path, "tokens"), tone))
        errors += _pair_errors(tone, tokens[tone], path)
        errors += _border_errors(tone, colours[tone], border_width, path)
    return errors


def raw_colour_errors(colours: Mapping[str, Any], border_width: Any, path: str) -> List[ThemeError]:
    """The pairs a preset's ten colours alone can be held to (no tokens): text on the background and the surface,
    the accent on the background, and the border on the background when the border width is above 0."""
    errors: List[ThemeError] = []
    for tone in TONES:
        tone_colours = colours[tone]
        for field, ground, needed in RAW_PAIRS:
            ratio = contrast_ratio(tone_colours[field], tone_colours[ground])
            if ratio < needed:
                pair = (FIELD_TOKENS[field], FIELD_TOKENS[ground])
                errors.append(_pair_error(tone, pair, (ratio, needed), path, field))
        errors += _border_errors(tone, tone_colours, border_width, path)
    return errors


def dedupe(errors: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``errors`` with each (code, path, message) once, in first-seen order."""
    seen: set = set()
    kept: List[Dict[str, Any]] = []
    for error in errors:
        key = (error["code"], error["path"], error["message"])
        if key not in seen:
            seen.add(key)
            kept.append(error)
    return kept


__all__ = [
    "BASE_BINDINGS", "CHECKED_PAIRS", "STUDIO_ALIAS_TOKENS", "STUDIO_TOKEN_NAMES", "STUDIO_TRIPLET_TOKENS",
    "TOKEN_ERROR_CODES", "alias_colour", "colour_check_errors", "dedupe", "raw_colour_errors", "same_colour",
    "token_colour", "token_form_errors",
]
