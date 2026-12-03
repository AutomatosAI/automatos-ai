"""PRD-288 §10.4 and §11.4 — the one rule for a label a person reads: a page's label in a manifest, a tile's label
and a Button's label in a page document.

A label shows something: at least one letter, digit, punctuation mark or symbol (Unicode categories L, N, P and S),
so a label of spaces or of zero-width characters is refused. It holds no control character (category Cc). A format
character (category Cf, such as a zero-width joiner) is kept: some languages need one inside a word.

``label_problem`` answers which rule a label breaks, so each caller says it in its own sentence. Pure: no import of
the module host or of the page checks, so ``module_host.manifest_pages`` and ``described_pages.shape`` both call it
without a cycle.
"""
from __future__ import annotations

import unicodedata
from typing import Optional

# The Unicode categories a label must show at least one character of: letters, numbers, punctuation, symbols.
VISIBLE_CATEGORY_STARTS = ("L", "N", "P", "S")
CONTROL_CATEGORY = "Cc"

# What ``label_problem`` answers: the label holds a control character, or it shows nothing.
HOLDS_CONTROL = "control"
SHOWS_NOTHING = "blank"


def label_problem(label: str) -> Optional[str]:
    """``HOLDS_CONTROL`` when ``label`` holds a control character, else ``SHOWS_NOTHING`` when it shows no letter,
    digit, punctuation mark or symbol, else None (the label is fine)."""
    if any(unicodedata.category(char) == CONTROL_CATEGORY for char in label):
        return HOLDS_CONTROL
    if not any(unicodedata.category(char).startswith(VISIBLE_CATEGORY_STARTS) for char in label):
        return SHOWS_NOTHING
    return None


__all__ = ["CONTROL_CATEGORY", "HOLDS_CONTROL", "SHOWS_NOTHING", "VISIBLE_CATEGORY_STARTS", "label_problem"]
