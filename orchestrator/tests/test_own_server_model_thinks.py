"""A model on a workspace's own model server can be marked as one that thinks before it answers.

The thinking level (Auto's, and each agent's own) reaches a call only when the catalogue marks the
model as reasoning (``reasoning_request.takes_level``). Before this, the own-server add and change
routes left that mark empty, so no level ever reached a model of your own server. Pinned here:

- ``POST /models`` takes ``supports_reasoning`` and writes it; left out, the model is not marked;
- ``PATCH /models/{id}`` sets and clears it;
- a call to that model on that server takes a level once marked, and stops at once when cleared:
  the change clears what the process remembered, so the next call reads the new mark;
- the install's catalogue file takes the same mark, refused when it is not true or false.
"""
from __future__ import annotations

import pytest

from core.database import database
from core.llm import own_server_catalog, reasoning_request
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.providers import NO_KEY_PLACEHOLDER
from tests.helpers_prd285_w1_own_server import SAVED, WINDOW, add_workspace
from tests.test_prd285_w1_own_server_models_routes import MODELS, _client, _rows, db, sessions  # noqa: F401

THINKER = "qwen-thinker"


@pytest.fixture(autouse=True)
def _nothing_remembered():
    reasoning_request.forget()
    yield
    reasoning_request.forget()


def _call(workspace) -> LLMConfig:
    return LLMConfig(provider=LLMProvider.OWN_SERVER, model=THINKER, api_key=NO_KEY_PLACEHOLDER, max_tokens=1_024,
                     base_url=SAVED, endpoint_from_key=True, endpoint_owner=str(workspace))


def test_an_added_model_is_not_marked_unless_asked(sessions, db):  # noqa: F811
    workspace = add_workspace(db, own_server=True)
    answer = _client(sessions, workspace).post(MODELS, json={"model_id": THINKER, "context_window": WINDOW})
    assert answer.status_code == 201, answer.text
    (row,) = _rows(db, THINKER)
    assert not row.supports_reasoning


def test_the_mark_is_added_set_and_cleared_and_the_next_call_reads_it(sessions, db, monkeypatch):  # noqa: F811
    monkeypatch.setattr(database, "SessionLocal", sessions)  # the catalogue read opens its own session
    workspace = add_workspace(db, own_server=True)
    client = _client(sessions, workspace)

    added = client.post(MODELS, json={"model_id": THINKER, "context_window": WINDOW, "supports_reasoning": True})
    assert added.status_code == 201, added.text
    (row,) = _rows(db, THINKER)
    assert row.supports_reasoning is True
    assert reasoning_request.takes_level(_call(workspace)) is True

    cleared = client.patch(f"{MODELS}/{row.id}", json={"supports_reasoning": False})
    assert cleared.status_code == 200, cleared.text
    db.expire_all()
    assert _rows(db, THINKER)[0].supports_reasoning is False
    assert reasoning_request.takes_level(_call(workspace)) is False  # not the answer remembered a moment ago

    marked = client.patch(f"{MODELS}/{row.id}", json={"supports_reasoning": True})
    assert marked.status_code == 200, marked.text
    assert reasoning_request.takes_level(_call(workspace)) is True


def test_a_change_without_the_mark_leaves_it_as_it_was(sessions, db):  # noqa: F811
    workspace = add_workspace(db, own_server=True)
    client = _client(sessions, workspace)
    client.post(MODELS, json={"model_id": THINKER, "context_window": WINDOW, "supports_reasoning": True})
    (row,) = _rows(db, THINKER)

    assert client.patch(f"{MODELS}/{row.id}", json={"supports_vision": True}).status_code == 200
    db.expire_all()
    assert _rows(db, THINKER)[0].supports_reasoning is True


def test_the_install_catalogue_takes_the_mark_and_refuses_one_not_true_or_false():
    assert _catalogue_entry({"supports_reasoning": True})["supports_reasoning"] is True
    assert _catalogue_entry({})["supports_reasoning"] is False
    refused = _catalogue_entry({"supports_reasoning": "yes"})
    assert refused == {"refused": f"{THINKER}: supports_functions, supports_vision and supports_reasoning "
                                  "must be true or false"}


def _catalogue_entry(extra: dict) -> dict:
    """The row fields the install's catalogue file gives for one entry with ``extra``."""
    return own_server_catalog._entry_fields({"model_id": THINKER, "context_window": WINDOW, **extra})
