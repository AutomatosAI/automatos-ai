"""The stored prompts of one build are read together: one session and one query, not one per prompt.

* Each slug gets its own live version, never an archived one; a slug with none gets the contract's default.
* What is read is kept for the cache's life, so a second read asks only for the slugs not in it.
* A read in flight when a change clears the cache writes nothing to it.

Real Postgres for the query, in a transaction rolled back at the end; the rest replaces the store read.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlalchemy import event, text

from core.models.system_prompts import SystemPrompt, SystemPromptVersion
from core.services import prompt_registry as registry_module
from core.services.prompt_contracts import get_contract
from core.services.prompt_registry import LivePrompt, PromptRegistry, take_prompt_versions
from tests.helpers_prd294_store import replace_store_read

SLUGS = ("auto-tools", "auto-plan-mode", "auto-base")


class _Borrowed:
    """The registry opens and closes its own session; here it borrows the test's."""

    def __init__(self, session) -> None:
        self.query = session.query

    def close(self) -> None:
        return None


def _stored(db, slug: str, *versions: tuple) -> None:
    prompt = SystemPrompt(slug=slug, display_name=slug, category="orchestrator", description="", variables={},
                          is_active=True)
    db.add(prompt)
    db.flush()
    for number, content, status in versions:
        db.add(SystemPromptVersion(prompt_id=prompt.id, version_number=number, content=content, change_note="",
                                   status=status, created_by="test"))
    db.flush()


def test_each_slug_gets_its_live_version_in_one_query(db_session, monkeypatch):
    db_session.execute(text("DELETE FROM system_prompt_versions"))
    db_session.execute(text("DELETE FROM system_prompts"))
    _stored(db_session, "auto-tools", (1, "old tools", "archived"), (2, "live tools", registry_module.LIVE_STATUS))
    _stored(db_session, "auto-plan-mode", (1, "live plan", registry_module.LIVE_STATUS), (2, "a draft", "archived"))
    monkeypatch.setattr(registry_module, "SessionLocal", lambda: _Borrowed(db_session))
    statements: list = []
    connection = db_session.connection()

    def _count(_conn, _cursor, statement, *_rest):
        statements.append(statement)

    event.listen(connection, "before_cursor_execute", _count)
    try:
        read = PromptRegistry().live_many(SLUGS)
    finally:
        event.remove(connection, "before_cursor_execute", _count)

    assert len(statements) == 1
    assert dict(read) == {
        "auto-tools": LivePrompt(slug="auto-tools", text="live tools", version=2),
        "auto-plan-mode": LivePrompt(slug="auto-plan-mode", text="live plan", version=1),
        "auto-base": LivePrompt(slug="auto-base", text=get_contract("auto-base").default, version=None),
    }


@pytest.fixture
def store(monkeypatch):
    state = SimpleNamespace(reads=[], during=lambda: None)

    def _load(slug):
        state.reads.append(slug)
        state.during()
        return f"{slug} live", 3

    replace_store_read(monkeypatch, _load)
    return state


def test_only_the_slugs_the_cache_cannot_answer_are_read_and_all_are_noted(store):
    registry = PromptRegistry(clock=lambda: 1000.0)
    registry.live("auto-tools")
    take_prompt_versions()  # what this context read before

    read = registry.live_many(SLUGS)
    noted = take_prompt_versions()

    assert store.reads == ["auto-tools", "auto-plan-mode", "auto-base"]
    assert tuple(read) == SLUGS and dict(noted) == {slug: 3 for slug in SLUGS}
    registry.live("auto-base")
    assert len(store.reads) == 3, "what was read together is kept"


def test_a_read_in_flight_across_a_change_is_not_kept(store):
    registry = PromptRegistry(clock=lambda: 1000.0)
    store.during = registry.clear_cache
    registry.live_many(SLUGS)
    store.during = lambda: None

    registry.live_many(SLUGS)
    assert store.reads == [*SLUGS, *SLUGS]


def test_a_slug_with_no_contract_is_refused(store):
    with pytest.raises(KeyError):
        PromptRegistry().live_many(("auto-tools", "agent-selector"))
    assert store.reads == []
