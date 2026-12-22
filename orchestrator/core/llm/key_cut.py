"""A key never reaches a message the key check returns or keeps (PRD-287 R4).

A provider's error can repeat the key it refused, in full or in part, and the check passes the
provider's words on: in the Save and Test answers (``ApiKeyValidation.message``) and in the key's stored
``check_message``. Both go through ``cut_key``, which cuts the key and shortens the text in one step, so
no caller can shorten first and cut second.

``cut_key(text, raw_key, keep)`` answers at most ``keep`` characters: the text's first ``keep``
characters with ``KEY_CUT`` in place of

* every whole copy of the key, in any letter case;
* every run of ``MIN_KEY_RUN`` or more characters that is a prefix of the key (a provider, or a
  truncation, that repeats only its start) or a suffix of it (one that repeats only its end).

A copy or run that starts in the first ``keep`` characters is cut whole, even where it runs past them,
so a key that straddles where the text is shortened is never left as a prefix the cut then misses.

Only the first ``keep + len(key)`` characters are searched: no copy or run is longer than the key, so
nothing past them can touch the text kept. However long the provider's text, the cost is bounded by
that window times the key's length. Each run is found from the key's first or last ``MIN_KEY_RUN``
characters with ``str.find``, then grown one character at a time, never longer than the key. No pattern
is built from the key. Over-cutting is the safe side: a run of the key's opening characters that another
key shares (a provider's fixed prefix) is cut too.
"""
from __future__ import annotations

import string
from typing import List, Optional, Tuple

KEY_CUT = "[key]"
MIN_KEY_RUN = 8

_Span = Tuple[int, int]
# Lower case for ASCII letters only: one character for one, so a position in the folded text is the
# same position in the text (``str.lower`` can turn one character into two).
_ASCII_FOLD = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


def cut_key(text: Optional[str], raw_key: Optional[str], keep: int) -> Optional[str]:
    """At most ``keep`` characters of ``text``, with the key, a copy of it in another letter case, and any
    run of its first or last ``MIN_KEY_RUN`` or more characters cut out."""
    if not text:
        return text
    if not raw_key:
        return text[:keep]
    window = text[:keep + len(raw_key)]
    spans = _copies(window, raw_key)
    if len(raw_key) >= MIN_KEY_RUN:
        spans = spans + _prefix_runs(window, raw_key) + _suffix_runs(window, raw_key)
    return _cut(window, _merged(spans), keep)


def _copies(text: str, key: str) -> List[_Span]:
    """Where ``text`` holds the whole key, in any letter case."""
    folded, needle, runs = text.translate(_ASCII_FOLD), key.translate(_ASCII_FOLD), []
    at = folded.find(needle)
    while at != -1:
        runs.append((at, at + len(key)))
        at = folded.find(needle, at + 1)
    return runs


def _prefix_runs(text: str, key: str) -> List[_Span]:
    """Where ``text`` holds a prefix of ``key`` of ``MIN_KEY_RUN`` characters or more."""
    anchor, runs = key[:MIN_KEY_RUN], []
    start = text.find(anchor)
    while start != -1:
        end = start + MIN_KEY_RUN
        while end < len(text) and end - start < len(key) and text[end] == key[end - start]:
            end += 1
        runs.append((start, end))
        start = text.find(anchor, start + 1)
    return runs


def _suffix_runs(text: str, key: str) -> List[_Span]:
    """Where ``text`` holds a suffix of ``key`` of ``MIN_KEY_RUN`` characters or more."""
    anchor, runs = key[-MIN_KEY_RUN:], []
    at = text.find(anchor)
    while at != -1:
        start, end = at, at + MIN_KEY_RUN
        while start > 0 and end - start < len(key) and text[start - 1] == key[len(key) - (end - start) - 1]:
            start -= 1
        runs.append((start, end))
        at = text.find(anchor, at + 1)
    return runs


def _merged(spans: List[_Span]) -> List[_Span]:
    """``spans`` sorted, with overlapping or touching ones joined, so each run is cut once. Linear after
    the sort: one local list, its last span grown in place."""
    merged: List[_Span] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _cut(text: str, spans: List[_Span], keep: int) -> str:
    """``text``'s first ``keep`` characters with each span that starts in them replaced whole, at most
    ``keep`` characters long."""
    pieces, last = [], 0
    for start, end in spans:
        if start >= keep:
            break
        pieces.extend((text[last:start], KEY_CUT))
        last = end
    pieces.append(text[last:keep])
    return "".join(pieces)[:keep]


__all__ = ["KEY_CUT", "MIN_KEY_RUN", "cut_key"]
