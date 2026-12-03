"""PRD-287 Wave 4, US-406 (D11): a model in use that is retired tells each workspace with an agent on it once.

* A refused model (``model_refusals.record_model_refusal``) retires the install's row only while it is not
  retired yet, so the first refusal tells and a second one tells nobody.
* A refresh retires through ``ProviderCatalogSync._deprecate_unlisted``, which locks the routes it is about to
  retire and retires only those; ``sync`` tells about exactly those once the refresh is done. A second
  refresh finds nothing to retire and tells nobody.
* Each workspace with an agent saved on the model gets its own notice, with how many of its agents are on
  it; a workspace with none gets nothing; a session agent does not count; nor does an agent on the same
  model id from another provider.
* Only the workspace's owners and admins are sent it. The provider's words are never in it.

Real Postgres (CI): a temporary copy of ``llm_models`` this test controls, ``agents`` and the workspaces'
people, rolled back with the test. The dispatcher is faked.
"""
from __future__ import annotations

from uuid import UUID

import pytest
from sqlalchemy import text

from core.llm import model_notice
from core.models import Agent
from tests.helpers_prd287_w4_notice import Borrowed, dispatched, member, no_local_operator, owner

PROVIDER = "openrouter"
MODEL = "vendor-w4/gone-7c1"
KEPT = "vendor-w4/kept-7c1"
SAID = f"No endpoints found for {MODEL}."


@pytest.fixture
def db(db_session, monkeypatch):
    """A temporary ``llm_models``; the writers' own sessions borrow the test's."""
    from core.database import database

    db_session.execute(text("CREATE TEMP TABLE llm_models (LIKE public.llm_models INCLUDING DEFAULTS)"))
    monkeypatch.setattr(database, "SessionLocal", lambda: Borrowed(db_session))
    no_local_operator(monkeypatch)
    return db_session


@pytest.fixture
def told(monkeypatch):
    return dispatched(monkeypatch)


def _route(db, model_id: str = MODEL, name: str = "Gone Model") -> None:
    db.execute(text("INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
                    "max_output_tokens, status, workspace_id) VALUES ('vendor-w4', :p, :m, :n, 200000, 8000, "
                    "'active', NULL)"), {"p": PROVIDER, "m": model_id, "n": name})


def _status(db, model_id: str = MODEL) -> str:
    return db.execute(text("SELECT status FROM llm_models WHERE model_id = :m AND workspace_id IS NULL"),
                      {"m": model_id}).scalar_one()


def _agent(db, ws: str, model_id: str = MODEL, provider: str = PROVIDER, configuration=None) -> None:
    db.add(Agent(name="ANALYST", agent_type="chatbot", description="", status="active",
                 configuration=configuration or {}, model_config={"provider": provider, "model_id": model_id},
                 workspace_id=UUID(ws), created_by="test", owner_type="workspace", owner_id=str(ws)))
    db.flush()


def _workspace(db, seed_workspace, agents: int) -> tuple:
    ws = seed_workspace()
    boss = owner(db, ws)
    for _ in range(agents):
        _agent(db, ws)
    return ws, boss


def _by_workspace(calls) -> dict:
    return {ws: said for ws, said in calls}


def _refuse() -> None:
    from core.llm.model_refusals import record_model_refusal

    record_model_refusal(agent_id=None, provider=PROVIDER, model=MODEL, said=SAID)


# ── a refused model ─────────────────────────────────────────────────────────


def test_a_refused_model_tells_each_workspace_with_an_agent_on_it_once(db, seed_workspace, told):
    _route(db)
    one, one_owner = _workspace(db, seed_workspace, agents=1)
    two, two_owner = _workspace(db, seed_workspace, agents=2)
    none, _none_owner = _workspace(db, seed_workspace, agents=0)

    _refuse()
    _refuse()

    assert _status(db) == "deprecated"
    assert sorted((ws, said["user_id"]) for ws, said in told.calls) == sorted([(one, one_owner), (two, two_owner)])
    said = _by_workspace(told.calls)
    assert none not in said
    assert said[one]["message"].startswith("1 agent in this workspace is on Gone Model,")
    assert said[two]["message"].startswith("2 agents in this workspace are on Gone Model,")


def test_a_refusal_on_a_workspaces_own_key_retires_nothing_and_tells_nobody(db, seed_workspace, told):
    from core.llm.model_refusals import record_model_refusal

    _route(db)
    _workspace(db, seed_workspace, agents=1)

    record_model_refusal(agent_id=None, provider=PROVIDER, model=MODEL, said=SAID, own_key=True)

    assert _status(db) == "active" and told.calls == []


def test_a_workspace_whose_agents_are_on_other_models_is_not_told(db, seed_workspace, told):
    _route(db)
    ws = seed_workspace()
    owner(db, ws)
    _agent(db, ws, model_id=KEPT)
    _agent(db, ws, model_id=MODEL, provider="openai")
    _agent(db, ws, configuration={"runtime": "cli"})  # a session agent runs on its machine's model

    _refuse()

    assert _status(db) == "deprecated" and told.calls == []


def test_an_agent_saved_on_the_bare_id_counts(db, seed_workspace):
    ws = seed_workspace()
    _agent(db, ws, model_id="gone-7c1")
    _agent(db, ws)

    assert model_notice.agents_on(db, ((PROVIDER, MODEL),)) == {(ws, PROVIDER, MODEL): 2}


def test_only_the_workspaces_owners_and_admins_are_told(db, seed_workspace, told):
    _route(db)
    ws, boss = _workspace(db, seed_workspace, agents=1)
    admin = member(db, ws, "admin")
    for role in ("editor", "viewer"):
        member(db, ws, role)
    member(db, ws, "admin", active=False)

    _refuse()

    assert sorted(said["user_id"] for _ws, said in told.calls) == sorted([boss, admin])


def test_a_workspace_with_no_owner_or_admin_is_told_nothing(db, seed_workspace, told):
    _route(db)
    ws = seed_workspace()
    member(db, ws, "editor")
    _agent(db, ws)

    _refuse()

    assert told.calls == []


def test_a_notice_that_fails_is_logged_and_the_model_stays_retired(db, seed_workspace, told, caplog):
    _route(db)
    _workspace(db, seed_workspace, agents=1)
    told.fails = RuntimeError("the bell is down")

    with caplog.at_level("ERROR", logger="core.llm.model_notice"):
        _refuse()

    assert _status(db) == "deprecated"
    assert "model notice to workspace" in caplog.text and "was not sent" in caplog.text


# ── a refresh ───────────────────────────────────────────────────────────────


def _refresh_once(db_session, monkeypatch) -> dict:
    """``sync`` over a refresh that keeps ``KEPT`` and retires what else the install has."""
    from core.services import provider_catalog_sync as pcs

    catalog = pcs.ProviderCatalogSync(Borrowed(db_session))
    monkeypatch.setattr(pcs, "suggest_after_refresh", lambda *_args: None)

    def _refresh(slug, provider, api_key=None, workspace_id=None):
        return {"status": "completed", "deprecated": catalog._deprecate_unlisted(PROVIDER, [KEPT])}

    monkeypatch.setattr(catalog, "_refresh", _refresh)
    return catalog.sync(PROVIDER)


def test_a_refresh_that_retires_a_model_tells_once_and_a_second_refresh_tells_nobody(
        db, seed_workspace, told, monkeypatch):
    _route(db)
    _route(db, KEPT, "Kept Model")
    ws, boss = _workspace(db, seed_workspace, agents=1)

    first = _refresh_once(db, monkeypatch)
    second = _refresh_once(db, monkeypatch)

    assert (first["deprecated"], second["deprecated"]) == (1, 0)
    assert [(sent_to, said["user_id"]) for sent_to, said in told.calls] == [(ws, boss)]
    assert (_status(db), _status(db, KEPT)) == ("deprecated", "active")


def test_the_refresh_notes_exactly_the_routes_it_retired(db, seed_workspace):
    from core.services.provider_catalog_sync import ProviderCatalogSync

    _route(db)
    _route(db, KEPT, "Kept Model")
    first, second = ProviderCatalogSync(db), ProviderCatalogSync(db)

    assert first._deprecate_unlisted(PROVIDER, [KEPT]) == 1
    assert second._deprecate_unlisted(PROVIDER, [KEPT]) == 0
    assert (first._retired, second._retired) == (((PROVIDER, MODEL),), ())


def test_an_anthropic_alias_is_spared_and_not_noted(db):
    from core.services.anthropic_catalog_sync import is_alias_of_listed
    from core.services.provider_catalog_sync import ProviderCatalogSync

    db.execute(text("INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
                    "max_output_tokens, status) VALUES ('anthropic', 'anthropic', :m, :m, 1000, 100, 'active')"),
               {"m": "claude-w4-opus-9"})
    catalog = ProviderCatalogSync(db)

    assert catalog._deprecate_unlisted("anthropic", ["claude-w4-opus-9-20991231"], spare=is_alias_of_listed) == 0
    assert catalog._retired == ()
    assert _status(db, "claude-w4-opus-9") == "active"


# ── what is said ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("count, words", [
    (1, "1 agent in this workspace is on Gone Model, which OpenRouter no longer offers. "
        "Choose another model for it in Settings → Models."),
    (3, "3 agents in this workspace are on Gone Model, which OpenRouter no longer offers. "
        "Choose another model for them in Settings → Models."),
])
def test_the_notice_names_the_model_the_provider_and_how_many_agents(count, words):
    notice = model_notice.model_notice(PROVIDER, "Gone Model", count)

    assert notice.title == "Gone Model is no longer offered by OpenRouter"
    assert notice.message == words
    assert (notice.link_type, notice.link_id) == ("model", PROVIDER)


def test_the_refusals_words_never_reach_the_notice(db, seed_workspace, told):
    _route(db)
    _workspace(db, seed_workspace, agents=1)

    _refuse()

    (_ws, said), = told.calls
    assert SAID not in said["title"] + said["message"] and "No endpoints" not in said["message"]
    assert said["event_type"] == "model_stopped_working" and said["status"] == "action_required"
