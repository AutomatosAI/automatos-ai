"""PRD-287 US-502: ``looks_like_a_key`` tests a string as a person reads it.

NFKC-normalised, with the format characters (category Cf: zero-width spaces and joiners) removed, so a key
written with a zero-width character inside it, or in full-width letters, is still caught.
"""
from __future__ import annotations

import unicodedata

from modules.tools.execution.key_card import looks_like_a_key

BODY = "ab12" * 4
PLAIN = "sk-" + BODY          # made up at run time: the shape of a key, never one
ZERO_WIDTH = "​"


def _full_width(text: str) -> str:
    """Each ASCII character of ``text`` as its full-width form (U+FF01 to U+FF5E)."""
    return "".join(chr(ord(char) + 0xFEE0) if "!" <= char <= "~" else char for char in text)


def test_the_plain_key_is_caught():
    assert looks_like_a_key(PLAIN)


def test_a_zero_width_character_inside_a_key_does_not_hide_it():
    hidden = PLAIN[:5] + ZERO_WIDTH + PLAIN[5:]
    assert unicodedata.category(ZERO_WIDTH) == "Cf" and looks_like_a_key(hidden)
    run = "Ab1" * 8
    assert looks_like_a_key(run[:10] + "‍" + run[10:])


def test_a_key_in_full_width_characters_is_caught():
    wide = _full_width(PLAIN)
    assert wide != PLAIN and looks_like_a_key(wide)


def test_ordinary_words_are_not_keys():
    assert not looks_like_a_key("So Analyst can run on gpt-5.")
