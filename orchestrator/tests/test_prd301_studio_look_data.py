"""PRD-301 US-103 — Studio's look as contract data: the limits, the font list and the presets.

* ``studio_look_limits.json`` holds exactly the limits ``frontend/lib/studio-look/contract.ts`` declares (read
  here as text, so neither side changes one alone), and its saved-look cap is the looks table's.
* ``studio_fonts.json``: the eleven fonts of PRD §4.6 by id, body-or-heading fonts ``text`` and code fonts
  ``mono``, each with the weights Automatos Go bundles as static faces (``automatos-go/assets/fonts/``, read
  12 Dec 2026; JetBrains Mono is new to Go, which adds 400 and 700), OFL 1.1, and a CSS family the web paints:
  core's own variable for the three fonts core already loads, ``--look-font-file-<id>`` for the others.
* ``studio_presets.json``: the six presets of §4.2, in order; *Studio* is today's Studio (colours null, Geist,
  Newsreader at 500 as ``globals.css`` .studio h1/h2 sets it, Geist Mono, 8 px, 1 px, soft shadow); *Compact*
  keeps Studio's colours with compact density and reduced motion; every preset validates as data (its tokens
  are the browser's to derive), and its own colours clear AA with a margin.
* Each answer is a fresh copy.

Pure file reads: no database, no network.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

from services.themes import studio_look_data as data  # noqa: E402
from services.themes.looks import MAX_SAVED_LOOKS  # noqa: E402
from services.themes.mobile_contrast import contrast_ratio  # noqa: E402
from services.themes.studio_look_check import preset_errors  # noqa: E402

CONTRACT_TS = _ORCH.parent / "frontend" / "lib" / "studio-look" / "contract.ts"
# contract.ts constant -> the limits file's key.
CONTRACT_LIMITS = {
    "STUDIO_LOOK_SCHEMA": "schema", "STUDIO_LOOK_THEME_ID": "reservedThemeId", "STUDIO_COLOUR_FIELDS": "colourFields",
    "STUDIO_TONES": "tones", "HEADING_WEIGHTS": "headingWeights", "HEADING_CASES": "headingCases",
    "BORDER_WIDTHS": "borderWidths", "SHADOWS": "shadows", "DENSITIES": "densities", "MOTIONS": "motions",
    "LOCKABLE_GROUPS": "lockableGroups",
}
TEXT_FONTS = ("geist", "newsreader", "instrument-serif", "bricolage-grotesque", "outfit", "nunito", "fredoka",
              "rajdhani", "chakra-petch")
MONO_FONTS = ("geist-mono", "jetbrains-mono")
# The static faces Go bundles per family, among 400/500/600/700 (automatos-go/assets/fonts, each face's OS/2 weight).
GO_WEIGHTS = {
    "geist": [400, 500, 600], "newsreader": [400, 500, 600], "instrument-serif": [400], "bricolage-grotesque": [700],
    "outfit": [600, 700], "nunito": [400, 700], "fredoka": [600], "rajdhani": [500, 600, 700],
    "chakra-petch": [500, 600], "geist-mono": [400, 500, 600], "jetbrains-mono": [400, 700],
}
# The three fonts core already loads (frontend/app/core-fonts.ts) keep their variables.
CORE_FONT_VARIABLES = {"geist": "--font-geist-sans", "newsreader": "--font-newsreader", "geist-mono": "--font-geist-mono"}
FONT_KEYS = {"id", "name", "role", "family", "weights", "licence"}
PRESET_IDS = ("studio", "plain", "soft", "sharp", "report", "compact")
STUDIO_FONTS = {"body": "geist", "heading": "newsreader", "code": "geist-mono", "headingWeight": 500,
                "headingCase": "as-written"}
STUDIO_SHAPE = {"radius": 8, "borderWidth": 1, "shadow": "soft"}
# The margins the presets were picked to (PRD-301 §4.5 holds AA; these leave room for the browser's derivation).
# No border margin: the border is held to no ratio (Studio's own hairlines are 1.30:1 and 1.54:1).
TEXT_MARGIN, ACCENT_MARGIN = 7.0, 3.5
# The web's font list (frontend/lib/studio-look), field for field and in its order: the server's must equal it.
WEB_FONTS = [
    ("geist", "Geist", "text", "var(--font-geist-sans), ui-sans-serif, system-ui, sans-serif", [400, 500, 600]),
    ("newsreader", "Newsreader", "text", "var(--font-newsreader), Georgia, ui-serif, serif", [400, 500, 600]),
    ("instrument-serif", "Instrument Serif", "text",
     "var(--look-font-file-instrument-serif), Georgia, ui-serif, serif", [400]),
    ("bricolage-grotesque", "Bricolage Grotesque", "text",
     "var(--look-font-file-bricolage-grotesque), ui-sans-serif, system-ui, sans-serif", [700]),
    ("outfit", "Outfit", "text", "var(--look-font-file-outfit), ui-sans-serif, system-ui, sans-serif", [600, 700]),
    ("nunito", "Nunito", "text", "var(--look-font-file-nunito), ui-sans-serif, system-ui, sans-serif", [400, 700]),
    ("fredoka", "Fredoka", "text", "var(--look-font-file-fredoka), ui-sans-serif, system-ui, sans-serif", [600]),
    ("rajdhani", "Rajdhani", "text", "var(--look-font-file-rajdhani), ui-sans-serif, system-ui, sans-serif",
     [500, 600, 700]),
    ("chakra-petch", "Chakra Petch", "text",
     "var(--look-font-file-chakra-petch), ui-sans-serif, system-ui, sans-serif", [500, 600]),
    ("geist-mono", "Geist Mono", "mono", "var(--font-geist-mono), ui-monospace, monospace", [400, 500, 600]),
    ("jetbrains-mono", "JetBrains Mono", "mono", "var(--look-font-file-jetbrains-mono), ui-monospace, monospace",
     [400, 700]),
]


def _contract_value(name: str):
    source = CONTRACT_TS.read_text(encoding="utf-8")
    match = re.search(rf"export const {name} = (\[[^\]]*\]|'[^']*'|[0-9]+)", source)
    assert match is not None, name
    raw = match.group(1)
    if raw.startswith("["):
        return [json.loads(item.strip().replace("'", '"')) for item in raw[1:-1].split(",") if item.strip()]
    return raw.strip("'") if raw.startswith("'") else int(raw)


@pytest.mark.parametrize("name", sorted(CONTRACT_LIMITS))
def test_the_limits_file_equals_the_typescript_contract(name):
    assert data.LIMITS[CONTRACT_LIMITS[name]] == _contract_value(name)


def test_the_radius_range_and_the_saved_look_cap():
    assert (data.RADIUS_MIN, data.RADIUS_MAX) == (_contract_value("RADIUS_MIN"), _contract_value("RADIUS_MAX"))
    assert data.MAX_SAVED_STUDIO_LOOKS == MAX_SAVED_LOOKS
    assert data.SAVED_ID_PATTERN.fullmatch("my-look_1") and not data.SAVED_ID_PATTERN.fullmatch("a" * 65)
    assert data.SAVED_NAME_MAX == 40


def test_the_font_list_is_the_prds_with_the_weights_go_bundles():
    fonts = data.fonts_answer()
    assert [font["id"] for font in fonts] == [*TEXT_FONTS, *MONO_FONTS]
    assert data.font_ids("text") == TEXT_FONTS and data.font_ids("mono") == MONO_FONTS
    for font in fonts:
        assert set(font) == FONT_KEYS, font["id"]
        assert font["weights"] == GO_WEIGHTS[font["id"]], font["id"]
        assert set(font["weights"]) <= set(data.HEADING_WEIGHTS)
        assert font["licence"] == "OFL-1.1" and font["name"]


def test_the_font_list_equals_the_webs_field_for_field():
    fonts = data.fonts_answer()
    assert [(f["id"], f["name"], f["role"], f["family"], f["weights"]) for f in fonts] == WEB_FONTS
    assert {font["licence"] for font in fonts} == {"OFL-1.1"}


def test_every_presets_heading_weight_is_one_its_heading_font_ships():
    for preset in data.presets_answer():
        fonts = preset["look"]["fonts"]
        assert fonts["headingWeight"] in data.font_weights(fonts["heading"]), preset["id"]


def test_each_font_paints_through_its_own_variable():
    for font in data.fonts_answer():
        variable = CORE_FONT_VARIABLES.get(font["id"], f"--look-font-file-{font['id']}")
        assert font["family"].startswith(f"var({variable}), "), font["id"]
        assert font["family"].endswith("monospace" if font["role"] == "mono" else ("serif", "sans-serif"))


def test_the_six_presets_in_order_each_valid_as_data():
    presets = data.presets_answer()
    assert [preset["id"] for preset in presets] == list(PRESET_IDS) == list(data.PRESET_IDS)
    for index, preset in enumerate(presets):
        assert preset_errors(preset, f"presets[{index}]") == [], preset["id"]
        assert preset["look"]["preset"] == preset["id"]


def test_studio_is_todays_studio_and_compact_keeps_its_colours():
    studio = data.studio_default_look()
    assert studio["colours"] is None
    assert (studio["fonts"], studio["shape"], studio["density"], studio["motion"]) == (
        STUDIO_FONTS, STUDIO_SHAPE, "standard", "full")
    compact = next(preset["look"] for preset in data.presets_answer() if preset["id"] == "compact")
    assert compact["colours"] is None and (compact["density"], compact["motion"]) == ("compact", "reduced")


def test_every_presets_colours_clear_aa_with_a_margin():
    for preset in data.presets_answer():
        colours = preset["look"]["colours"]
        for tone in () if colours is None else data.TONES:
            c = colours[tone]
            assert contrast_ratio(c["text"], c["background"]) >= TEXT_MARGIN, (preset["id"], tone)
            assert contrast_ratio(c["text"], c["surface"]) >= TEXT_MARGIN, (preset["id"], tone)
            assert contrast_ratio(c["accent"], c["background"]) >= ACCENT_MARGIN, (preset["id"], tone)


def test_a_preset_that_fails_is_refused_naming_the_field():
    plain = next(preset for preset in data.presets_answer() if preset["id"] == "plain")
    faint = {**plain, "look": {**plain["look"], "colours": {
        **plain["look"]["colours"], "light": {**plain["look"]["colours"]["light"], "text": "#eeeeee"}}}}
    errors = preset_errors(faint, "presets[1]")
    assert ("STUDIO_LOOK_CONTRAST", "presets[1].look.colours.light.text") in {(e["code"], e["path"]) for e in errors}
    failing = next(e for e in errors if e["path"] == "presets[1].look.colours.light.text")
    assert failing["pair"]["foreground"] == "#eeeeee"
    assert failing["pair"]["background"] == plain["look"]["colours"]["light"]["background"].lower()


def test_every_answer_is_a_fresh_copy():
    fonts, presets, studio = data.fonts_answer(), data.presets_answer(), data.studio_default_look()
    fonts[0]["weights"].append(900)
    presets[0]["look"]["fonts"]["body"] = "nunito"
    studio["shape"]["radius"] = 0
    assert 900 not in data.fonts_answer()[0]["weights"]
    assert data.presets_answer()[0]["look"]["fonts"]["body"] == "geist"
    assert data.studio_default_look()["shape"]["radius"] == 8
