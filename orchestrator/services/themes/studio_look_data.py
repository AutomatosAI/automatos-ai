"""PRD-301 §4.1, §4.2, §4.6 — Studio's own look: the contract data core ships beside ``core-pages.json``.

Three files under ``data/``, read once at import (contract data, as ``contract.core_page_hashes`` reads
``core-pages.json``; never seed content, which lives in the database):

* ``studio_look_limits.json``: the format's limits, the same values ``frontend/lib/studio-look/contract.ts``
  holds (the schema id, the reserved theme id, the tones, the colour fields, the heading weights and cases, the
  radius range, the border widths, the shadows, the densities, the motions, the lockable groups, a saved look's
  id and name rules and the saved-look cap);
* ``studio_fonts.json``: the bundled font list (§4.6). ``weights`` are only the weights Automatos Go bundles as
  static faces for that family (``automatos-go/assets/fonts/``), so a heading weight is one both apps can draw;
* ``studio_presets.json``: the six presets (§4.2). A preset's colours carry no tokens (the browser derives them
  when it is used) and are null for *Studio* and *Compact*, which paint Studio's own colours.

Every answer is a fresh copy, so a caller can't change the data another request reads. Standard library only.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

DATA_DIR = Path(__file__).resolve().parent / "data"
LIMITS_FILE = DATA_DIR / "studio_look_limits.json"
FONTS_FILE = DATA_DIR / "studio_fonts.json"
PRESETS_FILE = DATA_DIR / "studio_presets.json"


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


LIMITS: Mapping[str, Any] = _read(LIMITS_FILE)

STUDIO_LOOK_SCHEMA: str = LIMITS["schema"]
STUDIO_LOOK_THEME_ID: str = LIMITS["reservedThemeId"]
TONES: Tuple[str, ...] = tuple(LIMITS["tones"])
COLOUR_FIELDS: Tuple[str, ...] = tuple(LIMITS["colourFields"])
HEADING_WEIGHTS: Tuple[int, ...] = tuple(LIMITS["headingWeights"])
HEADING_CASES: Tuple[str, ...] = tuple(LIMITS["headingCases"])
RADIUS_MIN: int = LIMITS["radius"]["min"]
RADIUS_MAX: int = LIMITS["radius"]["max"]
BORDER_WIDTHS: Tuple[int, ...] = tuple(LIMITS["borderWidths"])
SHADOWS: Tuple[str, ...] = tuple(LIMITS["shadows"])
DENSITIES: Tuple[str, ...] = tuple(LIMITS["densities"])
MOTIONS: Tuple[str, ...] = tuple(LIMITS["motions"])
LOCKABLE_GROUPS: Tuple[str, ...] = tuple(LIMITS["lockableGroups"])
FONT_ROLES: Tuple[str, ...] = tuple(LIMITS["fontRoles"])
FONT_LICENCE: str = LIMITS["fontLicence"]
SAVED_ID_PATTERN = re.compile(LIMITS["savedLook"]["idPattern"])
SAVED_NAME_MAX: int = LIMITS["savedLook"]["nameMaxLength"]
MAX_SAVED_STUDIO_LOOKS: int = LIMITS["maxSavedLooks"]

# The roles a font may play: body and headings take a text font, code a mono one (§4.6).
TEXT_ROLE, MONO_ROLE = FONT_ROLES

_FONTS: Tuple[Mapping[str, Any], ...] = tuple(_read(FONTS_FILE)["fonts"])
_PRESETS: Tuple[Mapping[str, Any], ...] = tuple(_read(PRESETS_FILE)["presets"])

FONTS_BY_ID: Mapping[str, Mapping[str, Any]] = {font["id"]: font for font in _FONTS}
PRESET_IDS: Tuple[str, ...] = tuple(preset["id"] for preset in _PRESETS)
# §4.3: the bottom layer of every resolution, today's Studio exactly (its colours are null).
STUDIO_PRESET_ID = "studio"


def font_ids(role: str) -> Tuple[str, ...]:
    """The ids of the fonts that play ``role`` (``text`` or ``mono``), in list order."""
    return tuple(font["id"] for font in _FONTS if font["role"] == role)


def font_weights(font_id: Any) -> Tuple[int, ...]:
    """The heading weights ``font_id`` ships (none for an id that isn't on the list)."""
    font = FONTS_BY_ID.get(font_id) if isinstance(font_id, str) else None
    return tuple(font["weights"]) if font is not None else ()


def fonts_answer() -> List[Dict[str, Any]]:
    """The font list as the routes answer it (``StudioFont[]``)."""
    return copy.deepcopy([dict(font) for font in _FONTS])


def presets_answer() -> List[Dict[str, Any]]:
    """The presets as the routes answer them (``StudioPreset[]``)."""
    return copy.deepcopy([dict(preset) for preset in _PRESETS])


def studio_default_look() -> Dict[str, Any]:
    """The *Studio* preset's look: today's Studio, colours null (§4.3 layer 1)."""
    preset = next(preset for preset in _PRESETS if preset["id"] == STUDIO_PRESET_ID)
    return copy.deepcopy(dict(preset["look"]))


__all__ = [
    "BORDER_WIDTHS", "COLOUR_FIELDS", "DENSITIES", "FONTS_BY_ID", "FONT_LICENCE", "FONT_ROLES", "HEADING_CASES",
    "HEADING_WEIGHTS", "LIMITS", "LOCKABLE_GROUPS", "MAX_SAVED_STUDIO_LOOKS", "MONO_ROLE", "MOTIONS", "PRESET_IDS",
    "RADIUS_MAX", "RADIUS_MIN", "SAVED_ID_PATTERN", "SAVED_NAME_MAX", "SHADOWS", "STUDIO_LOOK_SCHEMA",
    "STUDIO_LOOK_THEME_ID", "STUDIO_PRESET_ID", "TEXT_ROLE", "TONES", "font_ids", "font_weights", "fonts_answer",
    "presets_answer", "studio_default_look",
]
