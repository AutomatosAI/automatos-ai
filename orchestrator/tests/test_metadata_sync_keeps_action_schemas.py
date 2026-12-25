"""A catalogue sync keeps the schemas an earlier read stored.

Composio's bulk list carries no ``parameters``, and the sync wrote that emptiness over
every stored schema on each run; only the 30 largest apps were filled again after it.
Pure: one stored row, no database.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

import services.metadata_sync_service as sync_module
from core.models.composio_cache import ComposioActionCache

STORED = {"type": "object", "properties": {"to": {"type": "string", "description": "Who gets it"}}}
LISTED = {"type": "object", "properties": {"to": {"type": "string"}}}
CHANGED = {"type": "object", "properties": {"recipient": {"type": "string"}}}


def _sync(monkeypatch, row, action):
    """The row after one upsert of ``action``: the stored one, or the one the sync added."""
    monkeypatch.setattr(sync_module, "get_composio_client", MagicMock())
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = row
    sync_module.MetadataSyncService(db)._upsert_action("GMAIL", "GMAIL_SEND_EMAIL", action)
    return row or db.add.call_args.args[0]


def _row(**columns):
    return ComposioActionCache(app_name="GMAIL", action_name="GMAIL_SEND_EMAIL", **columns)


def _listed(**metadata):
    """A bulk-list item: no schema of its own, only what the list puts in its extra fields."""
    return {"name": "GMAIL_SEND_EMAIL", "description": "Send", "parameters": {}, "response_schema": {}, "metadata": metadata}


@pytest.mark.parametrize(("column", "listed_field"),
                         [("parameters", "input_parameters"), ("response_schema", "output_parameters")])
class TestBothSchemas:
    def test_a_listing_without_a_schema_keeps_the_stored_one(self, monkeypatch, column, listed_field):
        row = _row(**{column: STORED}, action_metadata={listed_field: LISTED})

        assert getattr(_sync(monkeypatch, row, _listed(**{listed_field: LISTED})), column) == STORED
        assert getattr(_sync(monkeypatch, row, _listed()), column) == STORED

    def test_an_action_that_changed_takes_the_schema_the_list_now_has(self, monkeypatch, column, listed_field):
        row = _row(**{column: STORED}, action_metadata={listed_field: LISTED})

        assert getattr(_sync(monkeypatch, row, _listed(**{listed_field: CHANGED})), column) == CHANGED

    def test_a_schema_that_comes_with_the_action_is_stored(self, monkeypatch, column, listed_field):
        row = _row(**{column: STORED})

        assert getattr(_sync(monkeypatch, row, {**_listed(), column: CHANGED}), column) == CHANGED

    def test_an_action_with_no_schema_yet_stays_empty_for_the_backfill(self, monkeypatch, column, listed_field):
        assert getattr(_sync(monkeypatch, None, _listed(**{listed_field: LISTED})), column) == {}


def test_the_other_fields_still_follow_the_list(monkeypatch):
    row = _row(description="Old", tags=["old"], action_metadata={"version": "1"})

    _sync(monkeypatch, row, {**_listed(version="2"), "tags": ["mail"]})

    assert (row.description, row.tags, row.action_metadata) == ("Send", ["mail"], {"version": "2"})


def test_an_extra_field_that_contains_itself_is_left_out(monkeypatch):
    loop: dict = {}
    loop["self"] = loop

    added = _sync(monkeypatch, None, _listed(version="2", loop=loop))

    assert added.action_metadata == {"version": "2"}
