"""PRD-285 US-402 (§5.12): two workspaces, one model name, two sizes: each workspace's turns use its own size.

The acceptance check of the story. Two workspaces each run their own model server and each have added
a model called ``llama3``, with a different context window and a different most-it-may-write; the
install's list (``OWN_MODEL_MODELS``) holds ``llama3`` too, with a third size. A third workspace has no
server of its own. Since Wave 4 the table holds a name once per server, so all three rows stand together
(in-memory SQLite over the real table and its unique rule), and:

- each workspace's call is sized by its own row: the context guard's window and threshold, the output
  ceiling the agent factory caps a budget with, the sizing row the board's estimate reads;
- the workspace with no server of its own is sized by the install's row;
- the no-row-no-run check (``refuse_a_model_not_added``) finds each server's own row, and a workspace on
  its own server never falls back to the install's row, nor to another workspace's;
- usage and cost book 0 for every one of them, with the tokens recorded.
"""
from __future__ import annotations

import logging
import sys
import types
from types import SimpleNamespace

import pytest

from config import config
from core import context_guard as cg
from core.llm import own_server_models as own
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.manager import LLMManager
from core.llm.model_size import sizing_row
from core.llm.providers import NO_KEY_PLACEHOLDER
from core.models.core import LLMModel
from tests.helpers_prd285_w1_own_server import (
    SAVED,
    add_workspace,
    forget_every_check,
    keys_read_as_stored,
    sqlite_sessions,
)

OWN = "own_server"
NAME = "llama3"
SECOND_ADDRESS = "http://10.0.0.6:8000/v1"
SIZES = {
    "first": {"window": 49_152, "max_output": 2_048},
    "second": {"window": 65_536, "max_output": 3_072},
    "install": {"window": 131_072, "max_output": 8_192},
}


def _row(db, model_id, workspace_id, sizes) -> LLMModel:
    row = LLMModel(**own.row_fields(model_id, sizes["window"], sizes["max_output"], supports_functions=True,
                                    supports_vision=False, display_name=None, workspace_id=workspace_id))
    db.add(row)
    db.commit()
    return row


@pytest.fixture
def world(monkeypatch):
    """Two workspaces on their own servers and one on the install's; ``llama3`` on all three servers."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", 0.05)
    keys_read_as_stored(monkeypatch)
    forget_every_check(monkeypatch)
    monkeypatch.setattr(cg, "_context_windows", type(cg._context_windows)())
    sessions = sqlite_sessions()
    monkeypatch.setattr(own, "_open_session", sessions)  # the no-row-no-run check reads this database
    db = sessions()
    first = add_workspace(db, own_server=True, name="First")
    second = add_workspace(db, own_server=True, name="Second", address=SECOND_ADDRESS)
    on_install = add_workspace(db, name="On the install's server")
    _row(db, NAME, first, SIZES["first"])
    _row(db, NAME, second, SIZES["second"])
    _row(db, NAME, None, SIZES["install"])
    yield SimpleNamespace(db=db, first=first, second=second, on_install=on_install)
    db.close()


def _config(on_workspace_server: bool, address: str = SAVED, model: str = NAME) -> LLMConfig:
    return LLMConfig(provider=LLMProvider.OWN_SERVER, model=model, api_key=NO_KEY_PLACEHOLDER, max_tokens=1_024,
                     base_url=address if on_workspace_server else None, endpoint_from_key=on_workspace_server)


def _calls(world):
    """(workspace, its call's config, the sizes its turns must use) for each of the three."""
    return (
        (world.first, _config(True), SIZES["first"]),
        (world.second, _config(True, SECOND_ADDRESS), SIZES["second"]),
        (world.on_install, _config(False), SIZES["install"]),
    )


def _factory(db):
    from modules.agents.factory.agent_factory import AgentFactory

    factory = AgentFactory.__new__(AgentFactory)
    factory.db_session, factory.logger = db, logging.getLogger("test_prd285_w4_one_name_two_sizes")
    return factory


def test_the_three_rows_of_one_name_stand_together(world):
    rows = world.db.query(LLMModel).filter(LLMModel.serving_provider == OWN, LLMModel.model_id == NAME).all()
    assert {row.workspace_id: row.context_window for row in rows} == {
        world.first: SIZES["first"]["window"], world.second: SIZES["second"]["window"],
        None: SIZES["install"]["window"]}


def test_each_workspaces_turns_use_its_own_window(world):
    for workspace, llm_config, sizes in _calls(world):
        manager = LLMManager(config=llm_config, workspace_id=workspace)
        window, threshold, _turns = cg._guard_sizes(NAME, world.db, manager)
        assert window == sizes["window"]
        assert threshold + 1_024 <= sizes["window"]  # what goes in and what comes out fit together (§5.5 rule 2)
        assert cg.get_context_window(NAME, world.db, provider=OWN, workspace_id=workspace) == sizes["window"]


def test_each_workspaces_output_ceiling_and_sizing_row_are_its_own(world):
    factory = _factory(world.db)
    for workspace, _llm_config, sizes in _calls(world):
        assert factory._model_ceiling(NAME, OWN, workspace) == sizes["max_output"]
        row = sizing_row(world.db, NAME, OWN, workspace)
        assert (row.context_window, row.max_output_tokens) == (sizes["window"], sizes["max_output"])
        assert row.workspace_id == (None if workspace == world.on_install else workspace)


def test_each_call_finds_its_own_servers_row_and_runs(world):
    for workspace, llm_config, _sizes in _calls(world):
        own.refuse_a_model_not_added(llm_config, workspace)  # no raise: each server has its row


def test_a_workspace_on_its_own_server_never_falls_back_to_the_installs_row_or_anothers(world):
    _row(world.db, "install-only", None, SIZES["install"])
    _row(world.db, "second-only", world.second, SIZES["second"])

    for model in ("install-only", "second-only"):
        with pytest.raises(own.ModelNotAdded) as refused:
            own.refuse_a_model_not_added(_config(True, model=model), world.first)
        assert str(refused.value) == own.not_added_sentence(model, True)
        assert sizing_row(world.db, model, OWN, world.first) is None
        assert cg.get_context_window(model, world.db, provider=OWN, workspace_id=world.first) == cg._DEFAULT_CONTEXT_WINDOW
    own.refuse_a_model_not_added(_config(False, model="install-only"), world.on_install)
    with pytest.raises(own.ModelNotAdded):
        own.refuse_a_model_not_added(_config(False, model="second-only"), world.on_install)


class _Booking:
    """The test database for reading prices; the usage row it would write is kept here instead."""

    def __init__(self, db):
        self.db, self.added = db, []

    def query(self, *args):
        return self.db.query(*args)

    def add(self, row):
        self.added.append(row)

    def commit(self):
        return None

    def rollback(self):
        return None

    def close(self):
        return None


def test_usage_and_cost_book_zero_for_each_with_the_tokens(world, monkeypatch):
    from core.llm.usage_tracker import UsageTracker
    from services.credits.meter import PendingCall, billable_cost

    managers = [(workspace, LLMManager(config=llm_config, workspace_id=workspace))
                for workspace, llm_config, _sizes in _calls(world)]
    booking = _Booking(world.db)
    monkeypatch.setitem(sys.modules, "core.database.database", types.SimpleNamespace(SessionLocal=lambda: booking))
    for workspace, manager in managers:
        UsageTracker.track(workspace_id=workspace, model_id=NAME, provider=OWN, input_tokens=1_000, output_tokens=500)
        assert manager.call_cost(1_000, 500) == (0.0, "estimate")  # the audit estimate
        call = PendingCall(usage_id=1, workspace_id=str(workspace), model_id=NAME, provider=OWN, tier=None,
                           request_type="chat", input_tokens=1_000, output_tokens=500, total_cost=0.0, is_byok=False)
        assert billable_cost(call) == 0.0

    assert [(u.workspace_id, u.total_tokens, u.total_cost) for u in booking.added] == [
        (world.first, 1_500, 0.0), (world.second, 1_500, 0.0), (world.on_install, 1_500, 0.0)]
