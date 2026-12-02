"""A key never reaches a message the key check returns or keeps (PRD-287 R4).

A provider's error can repeat the key it refused, in full or in part, and the check passes the
provider's words on: in the Save and Test answers (``ApiKeyValidation.message``) and in the key's stored
``check_message``. Both go through ``cut_key`` on the provider's full text, before anything shortens
it, so a key that straddles where the text is cut is still found whole.

``cut_key`` replaces with ``KEY_CUT``:

* every whole copy of the key;
* every run of ``MIN_KEY_RUN`` or more characters that is a prefix of the key (a provider, or a
  truncation, that repeats only its start) or a suffix of it (one that repeats only its end).

It is linear in the text for a given key: each run is found from the key's first or last
``MIN_KEY_RUN`` characters with ``str.find``, then grown one character at a time, never longer than the
key. No pattern is built from the key. Over-cutting is the safe side: a run of the key's opening
characters that another key shares (a provider's fixed prefix) is cut too.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

KEY_CUT = "[key]"
MIN_KEY_RUN = 8

_Span = Tuple[int, int]


def cut_key(text: Optional[str], raw_key: Optional[str]) -> Optional[str]:
    """``text`` with the key, and any run of its first or last ``MIN_KEY_RUN`` or more characters, cut out."""
    if not text or not raw_key:
        return text
    text = text.replace(raw_key, KEY_CUT)
    if len(raw_key) < MIN_KEY_RUN:
        return text
    return _cut(text, _merged(_prefix_runs(text, raw_key) + _suffix_runs(text, raw_key)))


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
    """``spans`` sorted, with overlapping or touching ones joined, so each run is cut once."""
    merged: List[_Span] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged = [*merged[:-1], (merged[-1][0], max(merged[-1][1], end))]
        else:
            merged = [*merged, (start, end)]
    return merged


def _cut(text: str, spans: List[_Span]) -> str:
    pieces, last = [], 0
    for start, end in spans:
        pieces.extend((text[last:start], KEY_CUT))
        last = end
    pieces.append(text[last:])
    return "".join(pieces)


__all__ = ["KEY_CUT", "MIN_KEY_RUN", "cut_key"]
