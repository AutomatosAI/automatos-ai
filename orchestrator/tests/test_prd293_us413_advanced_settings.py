"""PRD-293 US-413 (D30): every live install-wide setting with no screen of its own has a row in its section's
folded Advanced card, and the API answers that row with what the screen shows.

* Each Advanced entry of the register names its section, a label, one sentence of help, its type (with its
  allowed values or range where it has them), its default, every file that reads it, and whether an
  environment variable sets it.
* The settings their readers read with no row are registered and seeded with the value that reader used
  with none, and name no environment twin, so no install changes what it does.
* Every route answers a row with its section, label, help, where its value comes from and whether it is
  locked; a secret never with its value.
* A value outside a setting's type or range is refused (422) with one sentence; a value inside it passes.
* A setting only the environment sets is answered with the value the process runs with, not the stored row.
* The committed dump carries the label, help, section and key of every Advanced entry, sorted.

PURE: no database.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from api import system_settings as settings_api
from config import config
from core.settings_register import REGISTER, entry_for, resolver
from core.settings_register import shape
from core.settings_register.sections import SECTION_IDS
from scripts.dump_settings_register import DUMP_PATH

ADVANCED = tuple(entry for entry in REGISTER if entry.advanced)
VALUE_TYPES = {"number", "boolean", "string", "json"}
STAMP = datetime(2026, 12, 5, tzinfo=timezone.utc)
SECRET = "stored-secret-value-for-tests"
ADMIN = SimpleNamespace(auth_type="clerk", user=SimpleNamespace(system_role="admin"))

# Read with no row before US-413; each seeded with the value its reader used with none (empty: the
# environment variable, then the reader's own default, as with no row).
READ_WITHOUT_A_ROW = {
    ("memory", "relevance_floor"): "",
    ("memory", "distill_provider"): "",
    ("memory", "distill_model"): "",
    ("content_creation", "blog_cover_provider"): "",
    ("content_creation", "blog_cover_model"): "",
    ("coordination", "verifier_model_mapping"): "",
    ("coordination", "verifier_fallback_model"): "",
    ("rag", "hybrid_enabled"): "true",
    ("rag", "query_enhancement_enabled"): "false",
    ("rag", "contextual_annotations_enabled"): "false",
    ("rag", "contextual_annotation_model"): "claude-haiku-4-5",
}


def _ids(entry) -> str:
    return f"{entry.category}.{entry.key}"


def _row(category: str, key: str, value, **over) -> SimpleNamespace:
    base = dict(id=1, category=category, key=key, value=value, value_type="string", description=None,
                is_sensitive=False, is_required=False, default_value=None, validation_rules=None,
                created_at=STAMP, updated_at=STAMP, created_by="system", set_at=None, set_by=None)
    return SimpleNamespace(**{**base, **over})


# --------------------------------------------------------------------------- the register


@pytest.mark.parametrize("entry", ADVANCED, ids=_ids)
def test_each_advanced_setting_carries_what_its_row_shows(entry):
    assert entry.section in SECTION_IDS and entry.label.strip()
    assert entry.help.strip().endswith(".") and ". " not in entry.help and "\n" not in entry.help
    assert shape.value_type_of(entry) in VALUE_TYPES
    assert entry.readers and all(reader.startswith("orchestrator/") for reader in entry.readers)
    assert entry.env is None or entry.env.isupper()
    assert entry.seed is None or entry.default is not None


@pytest.mark.parametrize("place", sorted(READ_WITHOUT_A_ROW), ids=".".join)
def test_a_setting_read_without_a_row_is_registered_and_seeded_with_its_readers_default(place):
    entry = entry_for(*place)
    assert entry is not None and entry.advanced and entry.seed is not None
    assert entry.default == READ_WITHOUT_A_ROW[place]
    assert entry.env is None and not entry.secret


def test_a_number_with_a_range_and_a_setting_with_choices_name_them():
    assert shape.rules_of(entry_for("general", "memory_store_max_chars"))["min"] == 500
    assert shape.rules_of(entry_for("decision_engine", "classifier_mode"))["options"] == ["off", "shadow", "live"]
    assert shape.value_type_of(entry_for("socials", "post_actions")) == "json"


# --------------------------------------------------------------------------- what every route answers


@pytest.mark.parametrize("entry", ADVANCED, ids=_ids)
def test_each_advanced_row_is_answered_with_its_section_label_help_source_and_lock(entry):
    view = settings_api._view(_row(entry.category, entry.key, entry.default or ""), {})
    assert (view.section, view.label, view.help) == (entry.section, entry.label, entry.help)
    assert view.source == resolver.source_of_row(entry.category, entry.key, None)
    assert view.locked is resolver.is_locked(entry.category, entry.key)


def test_a_row_set_here_says_so_and_one_never_set_says_default():
    place = ("decision_engine", "min_confidence")
    assert settings_api._view(_row(*place, "0.8", set_at=STAMP), {}).source == resolver.SOURCE_HERE
    assert settings_api._view(_row(*place, "0.7"), {}).source == resolver.SOURCE_DEFAULT


def test_a_secret_is_answered_with_its_words_and_never_its_value():
    view = settings_api._view(_row("voice", "retell_api_key", SECRET, is_sensitive=True, default_value=SECRET), {})
    assert (view.value, view.default_value, view.is_set) == (None, None, True)
    assert (view.section, view.label) == ("voice", entry_for("voice", "retell_api_key").label)
    assert SECRET not in json.dumps(view.model_dump(mode="json"))


def test_a_row_the_register_lacks_is_answered_without_words():
    view = settings_api._view(_row("prd293-us413-elsewhere", "anything", "a"), {})
    assert (view.section, view.label, view.help) == (None, None, None)


def test_a_setting_only_the_environment_sets_shows_the_value_the_process_runs_with(monkeypatch):
    monkeypatch.setattr(config, "LOG_FORMAT", "")
    assert settings_api._view(_row("system_logging", "log_format", "json"), {}).value == "text"
    monkeypatch.setattr(config, "LOG_FORMAT", "json")
    assert settings_api._view(_row("system_logging", "log_format", "text"), {}).value == "json"


def test_every_setting_only_the_environment_sets_is_answered_from_the_process():
    environment_only = [entry for entry in REGISTER if entry.changed_by == "environment"]
    assert environment_only
    for entry in environment_only:
        assert resolver.process_value(entry.category, entry.key) is not None, _ids(entry)
    assert resolver.process_value("system_logging", "log_level") is None


# --------------------------------------------------------------------------- the check on a write


@pytest.mark.parametrize(("category", "key", "value", "words"), [
    ("general", "memory_store_max_chars", "100", "Give a number from 500 to 20000."),
    ("general", "memory_store_max_chars", "abc", shape.NOT_A_NUMBER),
    ("embeddings", "dimensions", "nan", shape.NOT_A_NUMBER),
    ("chatbot", "max_tool_iterations", "7.5", shape.NOT_A_WHOLE_NUMBER),
    ("chatbot", "max_tool_iterations", " ", shape.NEEDS_A_VALUE),
    ("general", "coordinator_consistency_check_enabled", "yes", shape.NOT_TRUE_OR_FALSE),
    ("decision_engine", "classifier_mode", "maybe", "Give one of: off, shadow, live."),
    ("socials", "post_actions", "{not json", shape.NOT_JSON),
    ("memory", "relevance_floor", "2", "Give a number from 0 to 1."),
], ids=lambda value: str(value))
def test_a_value_outside_the_settings_type_or_range_is_refused_with_one_sentence(category, key, value, words):
    refusal = resolver.write_refusal(category, key, value)
    assert refusal is not None
    assert (refusal.status_code, refusal.message) == (resolver.INVALID_VALUE_STATUS, words) == (422, words)


@pytest.mark.parametrize(("category", "key", "value"), [
    ("general", "memory_store_max_chars", "6000"),
    ("decision_engine", "min_confidence", "0.85"),
    ("chatbot", "max_tool_iterations", "12"),
    ("rag", "hybrid_enabled", "FALSE"),
    ("decision_engine", "classifier_mode", "shadow"),
    ("socials", "post_actions", '["SOME_POST_ACTION"]'),
    ("memory", "relevance_floor", ""),
    ("memory", "distill_model", ""),
    ("orchestrator_llm", "provider", "nvidia"),
    ("orchestrator_llm", "temperature", "0.2"),
], ids=lambda value: str(value))
def test_a_value_inside_the_settings_type_and_range_passes(category, key, value):
    assert resolver.write_refusal(category, key, value) is None


class _OneRowDb:
    """A session holding one row, for the bulk update's lookup."""

    def __init__(self, row):
        self.row = row

    def query(self, *_entities):
        return self

    def filter(self, *_criteria):
        return self

    def first(self):
        return self.row


def test_the_bulk_update_refuses_a_value_out_of_range_with_422_and_the_sentence():
    row = _row("general", "memory_store_max_chars", "6000", default_value="6000")
    with pytest.raises(HTTPException) as refused:
        settings_api.bulk_update_settings(
            request=None, updates=[settings_api.BulkUpdateItem(id=row.id, value="100")], db=_OneRowDb(row),
            ctx=ADMIN)
    assert (refused.value.status_code, refused.value.detail) == (422, "Give a number from 500 to 20000.")
    assert row.value == "6000"


# --------------------------------------------------------------------------- the dump


def test_the_dump_carries_label_help_section_and_key_of_each_advanced_setting_sorted():
    settings = json.loads(DUMP_PATH.read_text(encoding="utf-8"))["settings"]
    places = [(s["category"], s["key"]) for s in settings]
    assert places == sorted(set(places))
    by_place = dict(zip(places, settings))
    for entry in ADVANCED:
        dumped = by_place[(entry.category, entry.key)]
        assert (dumped["label"], dumped["help"], dumped["section"]) == (entry.label, entry.help, entry.section)
