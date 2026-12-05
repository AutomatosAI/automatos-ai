"""PRD-294 Wave 1 (US-109, row 19): Auto answers a worker agent mid-run with the stored prompt's live text.

* A saved live version of "clarification-answer" is the system prompt of the composition call, with
  ``{no_answer}`` filled with the token the reply is read for, and a JSON example's braces as written.
* After a saved version, a reply that leads with that token is still read as "cannot answer", and a
  grounded reply is still returned with its sources.
* With no live version, or with the store down, the system prompt is the text sent before: the
  filled default.
* The store is read in a worker thread, never on the event loop.

PURE: the store read, the model and the run trail are replaced; no database.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy.exc import OperationalError

import services.orchestrator_answers as oa
from core.models.orchestration import OrchestrationEvent, OrchestrationTask, OrchestrationTaskDependency
from core.services import prompt_registry as registry_module
from core.services.prompt_contracts import fill_prompt, get_contract
from core.services.prompt_registry import PromptRegistry
from tests.test_prd229_orchestrator_answers import (  # its fakes; none of its tests
    _dep,
    _FakeSession,
    _subject,
    _upstream_task,
)

SLUG = "clarification-answer"
SAVED = 'Use only the numbered context. If it does not answer, reply {no_answer}. Cite as {"refs": [1]}.'
SENT = 'Use only the numbered context. If it does not answer, reply NO_ANSWER. Cite as {"refs": [1]}.'


class _Model:
    """Replies ``content``; keeps each call's messages."""

    def __init__(self, content: str = "Use s3://club-staging (see [1]).") -> None:
        self.content = content
        self.calls = []

    async def generate_response(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=self.content)


@pytest.fixture
def store(monkeypatch):
    """The store: a slug in the returned dict has that text live as version 5; any other has none.
    Each read records the thread it ran on."""
    texts, threads = {}, []

    def _load(slug):
        threads.append(threading.get_ident())
        return (texts[slug], 5) if slug in texts else None

    monkeypatch.setattr(registry_module, "prompt_registry", PromptRegistry())
    monkeypatch.setattr(registry_module, "_load_live_version", _load)
    return SimpleNamespace(texts=texts, threads=threads)


@pytest.fixture
def store_down(monkeypatch):
    def _down(slug):
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    monkeypatch.setattr(registry_module, "prompt_registry", PromptRegistry())
    monkeypatch.setattr(registry_module, "_load_live_version", _down)


@pytest.fixture(autouse=True)
def quiet_trail(monkeypatch):
    """No run trail and no external sources: the upstream Task's output is the one block."""
    async def _no_blocks(db, subject, question):
        return []

    monkeypatch.setattr(oa, "emit_event", lambda *args, **kwargs: SimpleNamespace(id=uuid4()))
    monkeypatch.setattr(oa, "_external_blocks", _no_blocks)


def _ask(model: _Model) -> dict:
    db = _FakeSession({
        OrchestrationTaskDependency: [_dep()],
        OrchestrationTask: [_upstream_task()],
        OrchestrationEvent: [],
    })
    return asyncio.run(oa.answer_clarification(db, _subject(), "Which bucket do I write to?",
                                               llm_factory=lambda **kwargs: model))


def test_a_saved_version_is_the_system_prompt_with_the_token_filled_in(store):
    store.texts[SLUG] = SAVED
    model = _Model()

    _ask(model)

    assert model.calls[0][0] == {"role": "system", "content": SENT}
    assert model.calls[0][1]["content"].startswith("Question: Which bucket do I write to?")


def test_after_a_saved_version_the_token_still_reads_as_cannot_answer(store):
    store.texts[SLUG] = SAVED

    assert _ask(_Model(content="**NO_ANSWER**")) == {"cannot_answer": True, "reason": oa.REASON_UNRETRIEVABLE}
    answered = _ask(_Model())
    assert answered["answer"] == "Use s3://club-staging (see [1])." and answered["sources"]


def test_with_no_live_version_the_filled_default_is_sent(store):
    model = _Model()

    _ask(model)

    assert model.calls[0][0]["content"] == fill_prompt(SLUG, get_contract(SLUG).default, no_answer=oa._NO_ANSWER)


def test_with_the_store_down_the_filled_default_is_sent(store_down):
    model = _Model()

    _ask(model)

    assert model.calls[0][0]["content"] == fill_prompt(SLUG, get_contract(SLUG).default, no_answer=oa._NO_ANSWER)


def test_the_store_is_read_in_a_worker_thread(store):
    _ask(_Model())

    assert len(store.threads) == 1 and store.threads[0] != threading.get_ident()
