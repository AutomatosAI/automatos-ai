"""The usage figures read what the searches write: the words from the ``query`` column, and every
event under its workspace. Feedback names the person who gave it."""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from api import documents, rag_feedback

WS = UUID("00000000-0000-0000-0000-0000000000a1")


class _Db:
    def __init__(self):
        self.params = None

    def execute(self, _statement, params):
        self.params = params
        return NS(fetchone=lambda: (1,))

    def commit(self):
        pass


@pytest.mark.parametrize("sent", [None, {"page": "search"}, {"workspace_id": "another"}])
def test_a_tracked_event_is_stored_under_the_callers_workspace(sent):
    db = _Db()
    event = documents.UsageEventRequest(event_type="document_viewed", document_id=3, metadata=sent)
    assert documents.track_usage_event(event, ctx=NS(workspace_id=WS), db=db)["success"] is True
    assert json.loads(db.params["metadata"]) == {**(sent or {}), "workspace_id": str(WS)}


@pytest.mark.integration
def test_the_top_search_terms_are_the_words_searched(db_session):
    db_session.execute(text(
        "CREATE TEMPORARY TABLE document_usage (event_type text, query text, metadata jsonb, "
        "timestamp timestamp) ON COMMIT DROP"))
    now = datetime.now()
    for words, workspace in (("refund policy", WS), ("refund policy", WS), ("prices", WS), (None, WS), ("theirs", UUID(int=9))):
        db_session.execute(
            text("INSERT INTO document_usage VALUES ('document_searched', :q, CAST(:m AS jsonb), :at)"),
            {"q": words, "m": json.dumps({"min_similarity": 0.5, "workspace_id": str(workspace)}), "at": now})
    terms, counts, total = documents._get_usage_analytics_events(
        db_session, NS(workspace_id=WS), now - timedelta(days=1))
    assert terms == [{"query": "refund policy", "count": 2}, {"query": "prices", "count": 1}]
    assert counts["document_searched"] == total == 4


def test_feedback_is_stored_with_the_person_who_gave_it(monkeypatch):
    written = {}
    monkeypatch.setattr(rag_feedback, "write_rag_feedback", lambda _db, **values: written.update(values) or 8)
    ctx = NS(workspace_id=WS, user=NS(id=31))
    answer = rag_feedback.submit_feedback(rag_feedback.RAGFeedbackRequest(query="prices"), ctx=ctx, db=NS())
    assert answer == {"success": True, "feedback_id": 8} and written["user_id"] == 31


@pytest.mark.parametrize("address, user, password", [
    ("postgresql://app:p%40ss%2Fword@db:5433/platform", "app", "p@ss/word"),
    ("postgresql://us%23er:plain@db/platform", "us#er", "plain"),
    ("postgresql://db/platform", None, None),
])
def test_the_ingestion_connection_takes_the_decoded_user_and_password(address, user, password):
    parsed = documents.parse_database_url(address)
    assert (parsed["host"], parsed["database"], parsed["user"], parsed["password"]) == ("db", "platform", user, password)
