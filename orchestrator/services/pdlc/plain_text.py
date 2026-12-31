"""Text from outside (titles, test names, notes), made safe to print and to post.

A pull request's title, a test's name and a member's note are written by people we do not check. ``plain`` keeps the words and
drops what a reader cannot see. ``code_span`` and ``quoted`` write them into a GitHub comment so that they stay words there: no
mention, no link, no picture, no markdown."""
from __future__ import annotations

import re
import unicodedata
from typing import Any, List, Sequence

MAX_TITLE, MAX_NAME, MAX_TEST_NAME, MAX_CODE = 200, 80, 90, 160
MAX_ITEMS = 10
NO_NAME = "A test we can't name"

_SPACE = re.compile(r"\s+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_NOT_WORDS = re.compile(r"[^\w ,'\-]|_")
_FIRST_WORDS = re.compile(r"^(?:tests?|it|should)(?:\s+|$)", re.IGNORECASE)
_FILE_END = re.compile(r"\.(?:py|tsx?|jsx?|mjs|cjs|rb|go|java|php|cs)$", re.IGNORECASE)
_FILE_KINDS = ("test", "tests", "spec")
_MARKS = re.compile(r"([\\`*_\[\]()<>#!|~&:/.])")
_AT = "@\u200b"


def plain(value: Any, limit: int = MAX_TITLE) -> str:
    """One line of visible text. Control characters and the ones that turn the direction of text go."""
    seen = "".join(one if unicodedata.category(one)[0] != "C" else " " for one in str(value or ""))
    line = _SPACE.sub(" ", seen).strip()
    return line if len(line) <= limit else f"{line[:limit - 1].rstrip()}…"


def readable_test_name(raw: Any) -> str:
    """``tests.auth.test_login::test_sign_in_with_saved_password[chrome]`` becomes ``Sign in with saved password``."""
    name = plain(raw, 1000).split("::")[-1].split("[")[0].split("(")[0].strip()
    if " " not in name:
        name = _words_of_a_name(name)
    words = _SPACE.sub(" ", _NOT_WORDS.sub(" ", name)).strip(" ,'-")
    bare = _FIRST_WORDS.sub("", words).strip()
    shown = bare if any(one.isalpha() for one in bare) else words
    if not any(one.isalpha() for one in shown):
        return NO_NAME
    return plain(shown[0].upper() + shown[1:], MAX_TEST_NAME)


def _words_of_a_name(name: str) -> str:
    """A name in code, or a file's, as words: ``testSignIn`` is ``test sign in``. What is all capitals stays so."""
    parts = [one for one in _FILE_END.sub("", name.split("/")[-1]).split(".") if one]
    last = next((one for one in reversed(parts) if one.lower() not in _FILE_KINDS), "".join(parts[-1:]))
    words = _CAMEL.sub(" ", last.replace("_", " ").replace("-", " ")).split()
    return " ".join(one if len(one) > 1 and one.isupper() else one.lower() for one in words)


def in_a_sentence(name: str) -> str:
    """The same words after a colon: no capital letter, unless the first word is all capitals."""
    return name if len(name) > 1 and name[1].isupper() else name[:1].lower() + name[1:]


def few(items: Sequence[str], limit: int = MAX_ITEMS) -> List[str]:
    """The first ones, each once, and how many more there are."""
    once = list(dict.fromkeys(items))
    return once if len(once) <= limit else [*once[:limit], f"and {len(once) - limit} more"]


def listed(items: Sequence[str]) -> str:
    if len(items) < 2:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


# --- for a comment on GitHub ----------------------------------------------------------------------------------------------

def code_span(value: Any) -> str:
    """Inside a code span GitHub reads nothing: no mention, no link, no issue number. A backtick would end it."""
    return f"`{plain(value, MAX_CODE).replace('`', chr(39)) or NO_NAME}`"


def quoted(note: str) -> str:
    """A member's own words as a quote, with every mark that GitHub would read taken out of force."""
    lines = [plain(line, 1000) for line in str(note or "").splitlines()]
    return "\n".join(f"> {_quiet(line)}".rstrip() for line in _no_double_gaps(lines))


def _quiet(line: str) -> str:
    said = _MARKS.sub(r"\\\1", line).replace("@", _AT)
    said = re.sub(r"(?i)\b(https?|www)(?=\\)", "\\1\u200b", said)
    said = re.sub(r"\b(GH)-(?=\d)", "\\1\u200b-", said)
    return re.sub(r"^([-+=]|\d+(?=\\\.))", "\u200b\\1", said)


def _no_double_gaps(lines: Sequence[str]) -> List[str]:
    kept: List[str] = []
    for line in lines:
        if line or (kept and kept[-1]):
            kept.append(line)
    return kept[:-1] if kept and not kept[-1] else kept


__all__ = ["MAX_ITEMS", "MAX_NAME", "MAX_TITLE", "NO_NAME", "code_span", "few", "in_a_sentence", "listed", "plain", "quoted", "readable_test_name"]
