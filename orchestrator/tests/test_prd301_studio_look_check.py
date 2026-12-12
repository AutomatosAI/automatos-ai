"""PRD-301 US-101 and US-102 (server side) — ``automatos-studio-look/v1`` held to the contract, and its tokens checked.

The format (``services/themes/studio_look_check.py``): a full look and a person's fields are strict (an unknown
key, an upper-case or short hex, a font that isn't on the list, a text font for code, a heading weight the font
doesn't ship, a bool for a number are each refused, naming the field); saved looks have unique ids and a cap.

The token check (``services/themes/studio_look_tokens.py``, PRD §4.5, D7): only Studio's token names, every one
of them, each in its form (a triplet, or ``hsl(...)`` for an alias); the base tokens bound to the colours they
come from; exactly ``MOBILE_CONTRAST_PAIRS`` plus the faded text on the background and the surface at AA, a
failing pair naming the colour field and carrying ``pair``; the border held to no ratio (Studio's own hairlines
are 1.30:1 and 1.54:1).

Pure: no database, no network.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

from services.themes.contract import MOBILE_CONTRAST_PAIRS  # noqa: E402
from services.themes.studio_look_check import (  # noqa: E402
    STUDIO_LOOK_ERROR_CODES, checked_look_errors, fields_errors, look_errors, saved_errors,
)
from services.themes.studio_look_data import MAX_SAVED_STUDIO_LOOKS  # noqa: E402
from services.themes.studio_look_tokens import CHECKED_PAIRS, STUDIO_TOKEN_NAMES, same_colour  # noqa: E402
from tests.helpers_prd301_studio_look import (  # noqa: E402
    PLAIN_COLOURS, codes_at, colours_with_tokens, hex_to_triplet, plain_look, with_tone,
)


def _with_token(look, tone, name, value):
    colours = look["colours"]
    tokens = {**colours["tokens"], tone: {**colours["tokens"][tone], name: value}}
    return {**look, "colours": {**colours, "tokens": tokens}}


def _without_token(look, tone, name):
    colours = look["colours"]
    kept = {key: value for key, value in colours["tokens"][tone].items() if key != name}
    return {**look, "colours": {**colours, "tokens": {**colours["tokens"], tone: kept}}}


# --------------------------------------------------------------------------- the format


def test_a_good_look_passes_and_so_does_studios_own():
    assert checked_look_errors(plain_look()) == []
    assert checked_look_errors(plain_look(colours=None)) == []


def test_every_code_is_known():
    errors = (
        look_errors({**plain_look(), "edited": True}) + checked_look_errors(_with_token(plain_look(), "light", "--x", "1 1% 1%"))
    )
    assert {error["code"] for error in errors} <= set(STUDIO_LOOK_ERROR_CODES)


def test_an_unknown_key_is_refused_anywhere():
    assert ("STUDIO_LOOK_UNKNOWN_FIELD", "edited") in codes_at(look_errors({**plain_look(), "edited": True}))
    shape = plain_look(shape={**plain_look()["shape"], "glow": 4})
    assert ("STUDIO_LOOK_UNKNOWN_FIELD", "shape.glow") in codes_at(look_errors(shape))
    colours = plain_look(colours={**colours_with_tokens(), "hover": "#ffffff"})
    assert ("STUDIO_LOOK_UNKNOWN_FIELD", "colours.hover") in codes_at(look_errors(colours))


def test_a_missing_field_is_refused():
    look = {key: value for key, value in plain_look().items() if key != "motion"}
    assert ("STUDIO_LOOK_MISSING_FIELD", "motion") in codes_at(look_errors(look))
    no_tokens = plain_look(colours={key: value for key, value in colours_with_tokens().items() if key != "tokens"})
    assert ("STUDIO_LOOK_MISSING_FIELD", "colours.tokens") in codes_at(look_errors(no_tokens))


def test_a_colour_is_a_lower_case_six_digit_hex():
    good = colours_with_tokens()
    for bad in ("#FFFFFF", "#fff", "white", "rgb(0,0,0)", 16777215):
        look = plain_look(colours={**good, "light": {**good["light"], "background": bad}})
        assert ("STUDIO_LOOK_BAD_COLOUR", "colours.light.background") in codes_at(look_errors(look)), bad


def test_the_schema_and_preset_are_checked():
    assert ("STUDIO_LOOK_BAD_SCHEMA", "schema") in codes_at(look_errors(plain_look(schema="automatos-look-schema/v1")))
    assert ("STUDIO_LOOK_BAD_PRESET", "preset") in codes_at(look_errors(plain_look(preset="neon")))


def test_code_takes_a_mono_font_and_body_and_heading_a_text_font():
    fonts = plain_look()["fonts"]
    assert ("STUDIO_LOOK_BAD_FONT", "fonts.code") in codes_at(look_errors(plain_look(fonts={**fonts, "code": "geist"})))
    body = plain_look(fonts={**fonts, "body": "geist-mono"})
    assert ("STUDIO_LOOK_BAD_FONT", "fonts.body") in codes_at(look_errors(body))
    unknown = plain_look(fonts={**fonts, "heading": "comic-sans"})
    assert ("STUDIO_LOOK_BAD_FONT", "fonts.heading") in codes_at(look_errors(unknown))
    assert checked_look_errors(plain_look(fonts={**fonts, "code": "jetbrains-mono"})) == []


def test_the_heading_weight_is_one_the_heading_font_ships():
    fonts = plain_look()["fonts"]
    serif = plain_look(fonts={**fonts, "heading": "instrument-serif", "headingWeight": 600})
    assert look_errors(serif) == []
    assert codes_at(checked_look_errors(serif)) == {("STUDIO_LOOK_WEIGHT_NOT_SHIPPED", "fonts.headingWeight")}
    assert checked_look_errors(plain_look(fonts={**fonts, "heading": "instrument-serif", "headingWeight": 400})) == []
    assert ("STUDIO_LOOK_BAD_VALUE", "fonts.headingWeight") in codes_at(
        look_errors(plain_look(fonts={**fonts, "headingWeight": 800})))


def test_numbers_are_whole_in_range_and_never_a_bool():
    shape = plain_look()["shape"]
    for field, bad in (("radius", 25), ("radius", -1), ("radius", 8.5), ("radius", True), ("borderWidth", 4),
                       ("borderWidth", True), ("shadow", "glow")):
        look = plain_look(shape={**shape, field: bad})
        assert ("STUDIO_LOOK_BAD_VALUE", f"shape.{field}") in codes_at(look_errors(look)), (field, bad)
    assert look_errors(plain_look(shape={**shape, "radius": 24, "borderWidth": 0})) == []


def test_density_motion_and_case_are_words_of_their_lists():
    assert ("STUDIO_LOOK_BAD_VALUE", "density") in codes_at(look_errors(plain_look(density="tight")))
    assert ("STUDIO_LOOK_BAD_VALUE", "motion") in codes_at(look_errors(plain_look(motion="none")))
    fonts = {**plain_look()["fonts"], "headingCase": "lowercase"}
    assert ("STUDIO_LOOK_BAD_VALUE", "fonts.headingCase") in codes_at(look_errors(plain_look(fonts=fonts)))


def test_a_persons_fields_are_any_groups_and_fonts_and_shape_field_by_field():
    assert fields_errors({}) == []
    assert fields_errors({"fonts": {"heading": "newsreader"}, "shape": {"radius": 12}, "density": "roomy"}) == []
    assert fields_errors({"colours": None}) == []
    assert fields_errors({"colours": colours_with_tokens(), "motion": "off"}) == []
    assert ("STUDIO_LOOK_UNKNOWN_FIELD", "schema") in codes_at(fields_errors({"schema": "automatos-studio-look/v1"}))
    assert ("STUDIO_LOOK_UNKNOWN_FIELD", "fonts.size") in codes_at(fields_errors({"fonts": {"size": 14}}))
    assert ("STUDIO_LOOK_BAD_FONT", "fonts.code") in codes_at(fields_errors({"fonts": {"code": "nunito"}}))
    assert ("STUDIO_LOOK_NOT_AN_OBJECT", "") in codes_at(fields_errors(["colours"]))


def test_saved_looks_have_good_ids_unique_ids_and_a_cap():
    saved = {"id": "mine", "name": "Mine", "look": plain_look()}
    assert saved_errors([saved]) == []
    assert ("STUDIO_LOOK_DUPLICATE_ID", "saved[1].id") in codes_at(saved_errors([saved, saved]))
    assert ("STUDIO_LOOK_BAD_ID", "saved[0].id") in codes_at(saved_errors([{**saved, "id": "no spaces"}]))
    assert ("STUDIO_LOOK_BAD_TEXT", "saved[0].name") in codes_at(saved_errors([{**saved, "name": ""}]))
    failing = {**saved, "look": plain_look(fonts={**plain_look()["fonts"], "code": "geist"})}
    assert ("STUDIO_LOOK_BAD_FONT", "saved[0].look.fonts.code") in codes_at(saved_errors([failing]))
    many = [{**saved, "id": f"look-{n}"} for n in range(MAX_SAVED_STUDIO_LOOKS + 1)]
    assert codes_at(saved_errors(many)) == {("STUDIO_LOOK_TOO_MANY", "saved")}
    assert codes_at(saved_errors({"mine": saved})) == {("STUDIO_LOOK_NOT_A_LIST", "saved")}


# --------------------------------------------------------------------------- the token check (§4.5, D7)


def test_the_helper_writes_every_studio_token():
    assert set(colours_with_tokens()["tokens"]["light"]) == set(STUDIO_TOKEN_NAMES)


def test_an_unknown_token_name_is_refused():
    look = _with_token(plain_look(), "light", "--sidebar", "0 0% 100%")
    assert ("STUDIO_LOOK_UNKNOWN_TOKEN", "colours.tokens.light.--sidebar") in codes_at(checked_look_errors(look))


def test_a_missing_token_is_refused():
    look = _without_token(plain_look(), "dark", "--ring")
    assert ("STUDIO_LOOK_MISSING_TOKEN", "colours.tokens.dark.--ring") in codes_at(checked_look_errors(look))


def test_a_token_in_the_wrong_form_is_refused():
    triplet = hex_to_triplet("#111418")
    for name, value in (("--fg-3", triplet), ("--foreground", f"hsl({triplet})"), ("--primary", "#1d4ed8"),
                        ("--accent-2", f"hsl({triplet} / 1.5)"), ("--card", "360 0% 100%")):
        look = _with_token(plain_look(), "light", name, value)
        assert ("STUDIO_LOOK_BAD_TOKEN", f"colours.tokens.light.{name}") in codes_at(checked_look_errors(look)), name


def test_a_base_token_must_be_the_colour_it_comes_from():
    look = _with_token(plain_look(), "light", "--background", hex_to_triplet("#000000"))
    assert ("STUDIO_LOOK_TOKEN_UNBOUND", "colours.tokens.light.--background") in codes_at(checked_look_errors(look))
    card = _with_token(plain_look(), "dark", "--card", hex_to_triplet("#ffffff"))
    assert ("STUDIO_LOOK_TOKEN_UNBOUND", "colours.tokens.dark.--card") in codes_at(checked_look_errors(card))


def test_one_step_of_rounding_is_tolerated_in_the_binding():
    assert same_colour("#878e99", "#888E99") and same_colour("#878e99", "#868d98")
    assert not same_colour("#878e99", "#898e99")


def test_a_failing_pair_names_the_field_and_the_pair():
    faint = with_tone(PLAIN_COLOURS, "light", text="#bbbbbb")
    errors = checked_look_errors(plain_look(colours=colours_with_tokens(faint)))
    pairs = [error for error in errors if error["code"] == "STUDIO_LOOK_CONTRAST"]
    on_ground = next(e for e in pairs if e["pair"]["tokens"] == ["--foreground", "--background"])
    assert on_ground["path"] == "colours.light.text"
    assert on_ground["pair"]["needed"] == 4.5 and on_ground["pair"]["ratio"] < 4.5
    assert "--foreground on --background" in on_ground["message"]
    assert same_colour(on_ground["pair"]["foreground"], "#bbbbbb")
    assert same_colour(on_ground["pair"]["background"], PLAIN_COLOURS["light"]["background"])
    assert all(re.fullmatch(r"#[0-9a-f]{6}", on_ground["pair"][side]) for side in ("foreground", "background"))
    assert all(error["path"].startswith("colours.light.") for error in pairs)


def test_an_accent_that_vanishes_on_the_ground_names_the_accent():
    pale = with_tone(PLAIN_COLOURS, "dark", accent="#1a1d22")
    errors = checked_look_errors(plain_look(colours=colours_with_tokens(pale)))
    ring = next(e for e in errors if e["code"] == "STUDIO_LOOK_CONTRAST" and e["pair"]["tokens"] == ["--primary", "--background"])
    assert (ring["path"], ring["pair"]["needed"]) == ("colours.dark.accent", 3.0)


def test_the_checked_pairs_are_the_mobile_pairs_and_the_faded_text_on_background_and_surface():
    assert CHECKED_PAIRS == tuple(MOBILE_CONTRAST_PAIRS) + (
        ("--muted-foreground", "--background", "text"), ("--muted-foreground", "--card", "text"))


def test_faded_text_is_held_to_aa_on_the_background_and_the_surface():
    look = _with_token(plain_look(), "light", "--muted-foreground", hex_to_triplet("#c8c8c8"))
    pairs = {tuple(e["pair"]["tokens"]): e for e in checked_look_errors(look)
             if e["code"] == "STUDIO_LOOK_CONTRAST"}
    for ground in ("--background", "--card", "--muted"):
        assert pairs[("--muted-foreground", ground)]["path"] == "colours.light.text"
        assert pairs[("--muted-foreground", ground)]["pair"]["needed"] == 4.5


def test_a_hairline_border_is_never_refused_drawn_or_not():
    # Studio's own hairlines are 1.30:1 (light) and 1.54:1 (dark) on their ground: a border ratio would refuse Studio.
    hairline = with_tone(PLAIN_COLOURS, "light", border="#f0f0f0")
    for width in (0, 1, 2):
        look = plain_look(colours=colours_with_tokens(hairline), shape={**plain_look()["shape"], "borderWidth": width})
        assert checked_look_errors(look) == [], width
