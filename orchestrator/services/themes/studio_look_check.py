"""PRD-301 US-101 — ``automatos-studio-look/v1``: a look, a person's fields and a saved look, held to the contract.

``frontend/lib/studio-look/contract.ts`` is the contract; the limits are ``studio_look_data``'s (read from
``data/studio_look_limits.json``). Strict: an unknown key is refused, a colour is a lower-case ``#rrggbb``, a font
is an id of the bundled list (body and heading a ``text`` font, code a ``mono`` one), a heading weight is one the
heading font ships, a number is whole and in range, a word is one of its list. Every refusal is
``{code, path, message}`` (``contract.theme_error``), its path the field (``colours.light.text``, ``fonts.code``,
``saved[2].name``); every refusal is returned at once.

* :func:`look_errors`: a full look (a preset, the workspace look, a saved look, the resolved look). Its colours
  are null (Studio's own) or both tones with their tokens; a preset's carry no tokens (``with_tokens=False``).
* :func:`fields_errors`: a person's fields (D14): any of the five groups; ``fonts`` and ``shape`` field by field.
* :func:`saved_errors`: the saved looks, at most ``MAX_SAVED_STUDIO_LOOKS``, ids unique.
* :func:`checked_look_errors`: a full look's shape, then its heading weight and its tokens (§4.5,
  ``studio_look_tokens``), the way the server holds every look it stores or paints.
"""

from __future__ import annotations

import re
from typing import Any, Collection, List, Mapping, Optional, Sequence, Tuple

from services.themes.contract import ThemeError, echo, is_whole_number, plain_text_problem, theme_error
from services.themes.studio_look_data import (
    BORDER_WIDTHS, COLOUR_FIELDS, DENSITIES, HEADING_CASES, HEADING_WEIGHTS, MAX_SAVED_STUDIO_LOOKS, MONO_ROLE,
    MOTIONS, PRESET_IDS, RADIUS_MAX, RADIUS_MIN, SAVED_ID_PATTERN, SAVED_NAME_MAX, SHADOWS, STUDIO_LOOK_SCHEMA,
    TEXT_ROLE, TONES, font_ids, font_weights,
)
from services.themes.studio_look_tokens import TOKEN_ERROR_CODES, colour_check_errors, raw_colour_errors

LOOK_FIELDS: Tuple[str, ...] = ("schema", "preset", "colours", "fonts", "shape", "density", "motion")
GROUP_FIELDS: Tuple[str, ...] = ("colours", "fonts", "shape", "density", "motion")
FONT_FIELDS: Tuple[str, ...] = ("body", "heading", "code", "headingWeight", "headingCase")
SHAPE_FIELDS: Tuple[str, ...] = ("radius", "borderWidth", "shadow")
TOKENS_FIELD = "tokens"
SAVED_FIELDS: Tuple[str, ...] = ("id", "name", "look")
PRESET_FIELDS: Tuple[str, ...] = ("id", "name", "sub", "look")
# contract.ts: a colour is '#rrggbb', lower case.
HEX_PATTERN = re.compile(r"#[0-9a-f]{6}")
PRESET_SUB_MAX = 200

STUDIO_LOOK_ERROR_CODES: Tuple[str, ...] = (
    "STUDIO_LOOK_NOT_AN_OBJECT", "STUDIO_LOOK_UNKNOWN_FIELD", "STUDIO_LOOK_MISSING_FIELD", "STUDIO_LOOK_BAD_SCHEMA",
    "STUDIO_LOOK_BAD_PRESET", "STUDIO_LOOK_BAD_COLOUR", "STUDIO_LOOK_BAD_FONT", "STUDIO_LOOK_BAD_VALUE",
    "STUDIO_LOOK_WEIGHT_NOT_SHIPPED", "STUDIO_LOOK_BAD_ID", "STUDIO_LOOK_BAD_TEXT", "STUDIO_LOOK_DUPLICATE_ID",
    "STUDIO_LOOK_TOO_MANY", "STUDIO_LOOK_NOT_A_LIST",
) + TOKEN_ERROR_CODES


def _at(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _object_errors(value: Any, path: str, allowed: Collection[str], required: Collection[str]) -> List[ThemeError]:
    """``value`` is an object with only ``allowed`` keys and every ``required`` one."""
    if not isinstance(value, dict):
        return [theme_error("STUDIO_LOOK_NOT_AN_OBJECT", path, f'"{path or "look"}" must be an object.')]
    errors = [
        theme_error("STUDIO_LOOK_UNKNOWN_FIELD", _at(path, echo(str(key))), f'"{echo(str(key))}" isn\'t part of a Studio look. Remove it.')
        for key in value if key not in allowed
    ]
    errors += [
        theme_error("STUDIO_LOOK_MISSING_FIELD", _at(path, key), f'"{_at(path, key)}" is missing.')
        for key in required if key not in value
    ]
    return errors


def _choice_errors(value: Any, choices: Collection[Any], path: str) -> List[ThemeError]:
    """``value`` is one of ``choices``; a bool is never a number (True == 1 in Python)."""
    if isinstance(value, bool) or value not in choices:
        listed = ", ".join(str(choice) for choice in choices)
        return [theme_error("STUDIO_LOOK_BAD_VALUE", path, f'"{path}" must be one of {listed}.')]
    return []


def _colour_errors(value: Any, path: str) -> List[ThemeError]:
    if isinstance(value, str) and HEX_PATTERN.fullmatch(value):
        return []
    return [theme_error("STUDIO_LOOK_BAD_COLOUR", path, f'"{path}" must be a colour like #1a2b3c, in lower case.')]


def _tone_errors(value: Any, path: str) -> List[ThemeError]:
    errors = _object_errors(value, path, COLOUR_FIELDS, COLOUR_FIELDS)
    if not isinstance(value, dict):
        return errors
    return errors + [error for field in COLOUR_FIELDS if field in value for error in _colour_errors(value[field], _at(path, field))]


def _tokens_shape_errors(value: Any, path: str) -> List[ThemeError]:
    errors = _object_errors(value, path, TONES, TONES)
    if not isinstance(value, dict):
        return errors
    return errors + [
        theme_error("STUDIO_LOOK_NOT_AN_OBJECT", _at(path, tone), f'"{_at(path, tone)}" must be an object of tokens.')
        for tone in TONES if tone in value and not isinstance(value[tone], dict)
    ]


def colours_errors(value: Any, path: str, with_tokens: bool = True) -> List[ThemeError]:
    """A colours group's shape: null, or both tones of five colours (and, ``with_tokens``, their tokens)."""
    if value is None:
        return []
    fields = TONES + ((TOKENS_FIELD,) if with_tokens else ())
    errors = _object_errors(value, path, fields, fields)
    if not isinstance(value, dict):
        return errors
    errors += [error for tone in TONES if tone in value for error in _tone_errors(value[tone], _at(path, tone))]
    if with_tokens and TOKENS_FIELD in value:
        errors += _tokens_shape_errors(value[TOKENS_FIELD], _at(path, TOKENS_FIELD))
    return errors


def _font_errors(value: Any, path: str, role: str) -> List[ThemeError]:
    if isinstance(value, str) and value in font_ids(role):
        return []
    kind = "a monospaced font" if role == MONO_ROLE else "a text font"
    return [theme_error("STUDIO_LOOK_BAD_FONT", path, f'"{path}" must be {kind} from the list.')]


def _font_field_errors(fonts: Mapping[str, Any], path: str) -> List[ThemeError]:
    checks = {
        "body": lambda value, where: _font_errors(value, where, TEXT_ROLE),
        "heading": lambda value, where: _font_errors(value, where, TEXT_ROLE),
        "code": lambda value, where: _font_errors(value, where, MONO_ROLE),
        "headingWeight": lambda value, where: _choice_errors(value, HEADING_WEIGHTS, where),
        "headingCase": lambda value, where: _choice_errors(value, HEADING_CASES, where),
    }
    return [error for field, check in checks.items() if field in fonts for error in check(fonts[field], _at(path, field))]


def fonts_errors(value: Any, path: str, partial: bool = False) -> List[ThemeError]:
    """A fonts group: every field (``partial``: any of them), each a listed font or one of its words."""
    errors = _object_errors(value, path, FONT_FIELDS, () if partial else FONT_FIELDS)
    return errors + (_font_field_errors(value, path) if isinstance(value, dict) else [])


def _radius_errors(value: Any, path: str) -> List[ThemeError]:
    if is_whole_number(value) and RADIUS_MIN <= value <= RADIUS_MAX:
        return []
    return [theme_error("STUDIO_LOOK_BAD_VALUE", path, f'"{path}" must be a whole number from {RADIUS_MIN} to {RADIUS_MAX}.')]


def shape_errors(value: Any, path: str, partial: bool = False) -> List[ThemeError]:
    """A shape group: every field (``partial``: any of them)."""
    errors = _object_errors(value, path, SHAPE_FIELDS, () if partial else SHAPE_FIELDS)
    if not isinstance(value, dict):
        return errors
    checks = {
        "radius": _radius_errors,
        "borderWidth": lambda item, where: _choice_errors(item, BORDER_WIDTHS, where),
        "shadow": lambda item, where: _choice_errors(item, SHADOWS, where),
    }
    return errors + [error for field, check in checks.items() if field in value for error in check(value[field], _at(path, field))]


def _header_errors(look: Mapping[str, Any], path: str) -> List[ThemeError]:
    errors: List[ThemeError] = []
    if "schema" in look and look["schema"] != STUDIO_LOOK_SCHEMA:
        errors.append(theme_error("STUDIO_LOOK_BAD_SCHEMA", _at(path, "schema"), f'"schema" must be "{STUDIO_LOOK_SCHEMA}".'))
    if "preset" in look and (not isinstance(look["preset"], str) or look["preset"] not in PRESET_IDS):
        errors.append(theme_error("STUDIO_LOOK_BAD_PRESET", _at(path, "preset"), '"preset" must name one of the presets.'))
    return errors


def _group_errors(look: Mapping[str, Any], path: str, partial: bool, with_tokens: bool) -> List[ThemeError]:
    """The five groups of a look or of a person's fields (``partial``), each where it is present."""
    checks = {
        "colours": lambda value, where: colours_errors(value, where, with_tokens),
        "fonts": lambda value, where: fonts_errors(value, where, partial),
        "shape": lambda value, where: shape_errors(value, where, partial),
        "density": lambda value, where: _choice_errors(value, DENSITIES, where),
        "motion": lambda value, where: _choice_errors(value, MOTIONS, where),
    }
    return [error for field, check in checks.items() if field in look for error in check(look[field], _at(path, field))]


def look_errors(look: Any, path: str = "", with_tokens: bool = True) -> List[ThemeError]:
    """A full look's shape (contract ``StudioLook``); a preset's colours carry no tokens (``with_tokens=False``)."""
    errors = _object_errors(look, path, LOOK_FIELDS, LOOK_FIELDS)
    if not isinstance(look, dict):
        return errors
    return errors + _header_errors(look, path) + _group_errors(look, path, False, with_tokens)


def fields_errors(fields: Any, path: str = "") -> List[ThemeError]:
    """A person's fields (contract ``StudioLookFields``): any of the five groups, fonts and shape field by field."""
    errors = _object_errors(fields, path, GROUP_FIELDS, ())
    if not isinstance(fields, dict):
        return errors
    return errors + _group_errors(fields, path, True, True)


def heading_weight_errors(fonts: Mapping[str, Any], path: str) -> List[ThemeError]:
    """The heading weight is one the heading font ships (§4.6); fonts already hold their shape."""
    shipped = font_weights(fonts["heading"])
    if fonts["headingWeight"] in shipped:
        return []
    listed = ", ".join(str(weight) for weight in shipped)
    message = f'"{_at(path, "headingWeight")}" must be a weight the heading font ships: {listed}.'
    return [theme_error("STUDIO_LOOK_WEIGHT_NOT_SHIPPED", _at(path, "headingWeight"), message)]


def checked_look_errors(look: Any, path: str = "") -> List[ThemeError]:
    """A full look as the server holds every look it stores or paints: shape, heading weight, then tokens (§4.5)."""
    errors = look_errors(look, path)
    if errors:
        return errors
    errors = heading_weight_errors(look["fonts"], _at(path, "fonts"))
    if look["colours"] is not None:
        errors += colour_check_errors(look["colours"], _at(path, "colours"))
    return errors


def preset_errors(preset: Any, path: str) -> List[ThemeError]:
    """A preset as data (contract ``StudioPreset``): its look's shape without tokens, its weight and raw pairs."""
    errors = _object_errors(preset, path, PRESET_FIELDS, PRESET_FIELDS)
    if not isinstance(preset, dict):
        return errors
    for field, limit in (("name", SAVED_NAME_MAX), ("sub", PRESET_SUB_MAX)):
        problem = plain_text_problem(preset.get(field), field, limit) if field in preset else None
        errors += [theme_error("STUDIO_LOOK_BAD_TEXT", _at(path, field), problem)] if problem else []
    look, where = preset.get("look"), _at(path, "look")
    look_shape = look_errors(look, where, with_tokens=False)
    if look_shape or errors:
        return errors + look_shape
    errors = heading_weight_errors(look["fonts"], _at(where, "fonts"))
    if look["colours"] is not None:
        errors += raw_colour_errors(look["colours"], _at(where, "colours"))
    return errors


def _saved_look_errors(saved: Any, path: str, known: bool = False) -> List[ThemeError]:
    """One saved look's refusals; ``known`` (exactly as already stored) skips the look check, so a rename or a
    delete never fails on an older look that later limits refuse."""
    errors = _object_errors(saved, path, SAVED_FIELDS, SAVED_FIELDS)
    if not isinstance(saved, dict):
        return errors
    look_id = saved.get("id")
    if "id" in saved and (not isinstance(look_id, str) or SAVED_ID_PATTERN.fullmatch(look_id) is None):
        errors.append(theme_error("STUDIO_LOOK_BAD_ID", _at(path, "id"), '"id" must be 1 to 64 letters, digits, _ or -.'))
    problem = plain_text_problem(saved.get("name"), "name", SAVED_NAME_MAX) if "name" in saved else None
    errors += [theme_error("STUDIO_LOOK_BAD_TEXT", _at(path, "name"), problem)] if problem else []
    return errors + (checked_look_errors(saved["look"], _at(path, "look")) if "look" in saved and not known else [])


def _saved_id(saved: Any) -> Optional[str]:
    look_id = saved.get("id") if isinstance(saved, dict) else None
    return look_id if isinstance(look_id, str) else None


def saved_errors(saved: Any, path: str = "saved", stored: Sequence[Any] = ()) -> List[ThemeError]:
    """A person's saved looks (contract ``SavedStudioLook[]``): each checked as stored, ids unique, at most the cap.

    An entry equal to one in ``stored`` (what the server already keeps) has its look checked no more.
    """
    if not isinstance(saved, list):
        return [theme_error("STUDIO_LOOK_NOT_A_LIST", path, f'"{path}" must be a list of looks.')]
    if len(saved) > MAX_SAVED_STUDIO_LOOKS:
        return [theme_error("STUDIO_LOOK_TOO_MANY", path, f"You can keep at most {MAX_SAVED_STUDIO_LOOKS} saved looks.")]
    errors: List[ThemeError] = []
    seen: set = set()
    for index, look in enumerate(saved):
        where = f"{path}[{index}]"
        errors += _saved_look_errors(look, where, look in stored)
        look_id = _saved_id(look)
        if look_id is not None and look_id in seen:
            errors.append(theme_error("STUDIO_LOOK_DUPLICATE_ID", _at(where, "id"), f'Two saved looks share the id "{echo(look_id)}".'))
        if look_id is not None:
            seen.add(look_id)
    return errors


__all__ = [
    "FONT_FIELDS", "GROUP_FIELDS", "LOOK_FIELDS", "SHAPE_FIELDS", "STUDIO_LOOK_ERROR_CODES", "checked_look_errors",
    "colours_errors", "fields_errors", "fonts_errors", "heading_weight_errors", "look_errors", "preset_errors",
    "saved_errors", "shape_errors",
]
