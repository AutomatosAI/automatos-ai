"""PRD-287 Wave 2 (US-201): an id or a name read from a provider's list (``core.services.keyed_model_lists``).

An id is stored and sent back to the provider as it is, so an id holding any whitespace or a control character
(Unicode ``Cc``/``Cf``) is skipped, never cleaned into another id. A display name has its control characters
taken out and its whitespace runs made one space. Real ids of the four lists pass unchanged.
"""
from __future__ import annotations

import pytest

from core.services.keyed_model_lists import google_entry, openai_shaped_entry, xai_entry


@pytest.mark.parametrize("model_id", [
    "gpt-4o-2024-08-06", "ft:gpt-4o-mini:org:custom:abc123", "deepseek-chat", "grok-4-0709",
    "o3-mini", "chatgpt-4o-latest", "gpt-4.1",
])
def test_a_real_id_passes_unchanged(model_id):
    assert openai_shaped_entry({"id": model_id}).model_id == model_id


@pytest.mark.parametrize("model_id", [
    "gpt 287", " gpt-287", "gpt-287\n", "gpt-287\tx", "gpt-287 x", "gpt-287 x",
    "gpt-287\x00", "gpt-287\x1b[31m", "gpt-287‮x", "gpt-287​x", "", "x" * 256,
])
def test_an_id_with_whitespace_or_a_control_character_is_skipped(model_id):
    assert openai_shaped_entry({"id": model_id}) is None


def test_an_alias_with_a_control_character_is_dropped_and_the_model_kept():
    listed = xai_entry({"id": "grok-287", "aliases": ["grok-287-latest", "grok-287\nx", 7]})

    assert (listed.model_id, listed.aliases) == ("grok-287", ("grok-287-latest",))


def test_a_google_id_is_read_by_the_same_test():
    entry = {"name": "models/gemini-287 x", "supportedGenerationMethods": ["generateContent"]}

    assert google_entry(entry) is None


@pytest.mark.parametrize("raw, shown", [
    ("Gemini 287 Pro", "Gemini 287 Pro"),
    ("  Gemini\n287\t Pro  ", "Gemini 287 Pro"),
    ("Gemini\x1b[31m 287\x00", "Gemini[31m 287"),
    ("Gemini ‮287", "Gemini 287"),
    ("\x00\x07", None),
    ("   ", None),
])
def test_a_name_has_its_control_characters_taken_out(raw, shown):
    entry = {"name": "models/gemini-287", "displayName": raw, "supportedGenerationMethods": ["generateContent"]}

    assert google_entry(entry).display_name == shown


def test_a_long_name_is_cut_to_the_column():
    entry = {"name": "models/gemini-287", "displayName": "G" * 300, "supportedGenerationMethods": ["generateContent"]}

    assert len(google_entry(entry).display_name) == 255
