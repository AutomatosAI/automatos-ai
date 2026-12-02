"""PRD-287 US-301, US-307: a named Azure deployment can be chosen only by a workspace whose Azure calls go
out on the key that deployment belongs to (``services.model_choice.deployment_lane_reason``).

The install calls Azure on its own key and has named ``team-gpt`` on it (no workspace); one workspace
(``keyed``) calls Azure on its own key, switch on, and has named ``our-gpt`` on it; one (``plain``) has no
Azure key, so its Azure calls go out on the install's. Both call OpenRouter on the install's key. Pinned,
in the catalogue read (``GET /api/marketplace/llm/catalog``) and in both saves
(``PUT /api/agents/{id}/model-config``, ``PUT /api/workspaces/current/orchestrator``):

- the install's deployment is choosable on the install's lane, and not on the workspace's own key: that
  row is not callable, no one pays for it, and it carries the code and the sentence that gives the way out;
  a CHANGE to it is refused with the same sentence;
- the workspace's own deployment is choosable on its own key, and not with the switch off;
- a save that keeps the current model passes in each case;
- another provider's rows are untouched, and ``provider_groups`` is unchanged;
- ``callable_only`` and ``who_pays`` leave out a deployment off its lane;
- no query is added per model.

In-memory SQLite over the real tables, the real callable rule (``helpers_prd287_w3_read``), the workspace's
Azure key as Settings → Model keys saves it (``helpers_prd287_w2_azure``), the install's Azure key and
endpoint (``helpers_prd287_w3_install_azure``).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.models.core import Agent
from core.models.openrouter_cache import OpenRouterSyncJob
from services.model_choice import (
    DEPLOYMENT_LANE_MESSAGES,
    REASON_INSTALL_DEPLOYMENT_ON_OWN_KEY,
    REASON_OWN_DEPLOYMENT_OFF_OWN_KEY,
    deployment_lane_reason,
    lane_bound,
)
from services.provider_access import PAYS_INSTALL_KEY, PAYS_OWN_KEY, ProviderAccess
from tests.helpers_prd287_w2_azure import AZURE, add_azure_workspace, set_switch
from tests.helpers_prd287_w3_install_azure import install_has_azure, install_sessions
from tests.helpers_prd287_w3_read import add_model, by_id, catalog, install_key, open_world, statements

OPENROUTER = "openrouter"
INSTALLS = "team-gpt"   # named on the install's own Azure
OURS = "our-gpt"        # named by ``keyed`` on its own Azure
OPEN = "vendor/open"
UNPROCESSABLE = 422

INSTALLS_ON_OWN_KEY = (
    "This deployment is on this install's Azure. This workspace calls Azure with its own key: name the "
    "deployment under your own Azure, or switch off 'use my key' for Azure."
)
OURS_OFF_OWN_KEY = "This deployment is on your own Azure. Switch 'use my key' on for Azure, with a key that works."


@pytest.fixture
def world(monkeypatch):
    open_world(monkeypatch)
    install_has_azure(monkeypatch)
    install_key(monkeypatch, OPENROUTER)
    sessions = install_sessions()
    OpenRouterSyncJob.__table__.create(bind=sessions.kw["bind"], checkfirst=True)  # the catalogue's last_synced
    db = sessions()
    keyed = add_azure_workspace(db, name="Keyed")
    plain = add_azure_workspace(db, name="Plain", own_key=False)
    add_model(db, AZURE, INSTALLS)
    add_model(db, AZURE, OURS, workspace_id=keyed)
    add_model(db, OPENROUTER, OPEN)
    yield SimpleNamespace(db=db, sessions=sessions, keyed=keyed, plain=plain)
    db.close()


def _agent(provider, model_id):
    return SimpleNamespace(name="Analyst", is_system_agent=False,
                           model_config={"provider": provider, "model_id": model_id})


def _save_agent(world, workspace, model_id, *, holds=(OPENROUTER, OPEN), provider=AZURE):
    from api.agent_model_config import checked_model_config

    return checked_model_config(world.db, workspace, _agent(*holds), {"provider": provider, "model_id": model_id})


def _save_auto(world, workspace, model_id, *, holds=(OPENROUTER, OPEN), provider=AZURE):
    from api.orchestrator_model_check import validate_orchestrator_model

    world.db.add(Agent(name="Auto", slug=f"auto-{workspace}", agent_type="custom", workspace_id=workspace,
                       is_system_agent=True, model_config={"provider": holds[0], "model_id": holds[1]}))
    world.db.commit()
    validate_orchestrator_model(world.db, workspace, {"provider": provider, "model_id": model_id})


def _refused(save, *args, **kwargs) -> str:
    with pytest.raises(HTTPException) as refused:
        save(*args, **kwargs)
    assert refused.value.status_code == UNPROCESSABLE
    return refused.value.detail


def _read(world, workspace, model_id, **params) -> dict:
    return by_id(catalog(world.sessions, workspace, **params))[model_id]


def _judged(model: dict) -> tuple:
    return model["callable"], model["who_pays"], model["choosable"], model["not_choosable_reason"]


# ── the install's deployment ───────────────────────────────────────────────


def test_on_the_installs_lane_the_installs_deployment_is_choosable_and_saved(world):
    assert _judged(_read(world, world.plain, INSTALLS)) == (True, PAYS_INSTALL_KEY, True, None)

    assert _save_agent(world, world.plain, INSTALLS)["model_id"] == INSTALLS
    _save_auto(world, world.plain, INSTALLS)


def test_on_its_own_key_the_installs_deployment_is_not_choosable_with_the_way_out(world):
    reason = {"code": REASON_INSTALL_DEPLOYMENT_ON_OWN_KEY, "message": INSTALLS_ON_OWN_KEY}
    assert _judged(_read(world, world.keyed, INSTALLS)) == (False, None, False, reason)

    assert _refused(_save_agent, world, world.keyed, INSTALLS) == INSTALLS_ON_OWN_KEY
    assert _refused(_save_auto, world, world.keyed, INSTALLS) == INSTALLS_ON_OWN_KEY


def test_on_its_own_key_a_save_that_keeps_the_installs_deployment_passes(world):
    kept = (AZURE, INSTALLS)

    assert _save_agent(world, world.keyed, INSTALLS, holds=kept)["model_id"] == INSTALLS
    _save_auto(world, world.keyed, INSTALLS, holds=kept)


# ── the workspace's own deployment ─────────────────────────────────────────


def test_on_its_own_key_the_workspaces_own_deployment_is_choosable_and_saved(world):
    assert _judged(_read(world, world.keyed, OURS)) == (True, PAYS_OWN_KEY, True, None)

    assert _save_agent(world, world.keyed, OURS)["model_id"] == OURS
    _save_auto(world, world.keyed, OURS)


def test_off_its_own_key_the_workspaces_own_deployment_is_not_choosable_with_the_way_out(world):
    set_switch(world.db, world.keyed, AZURE, False)  # its Azure calls now go out on the install's key

    reason = {"code": REASON_OWN_DEPLOYMENT_OFF_OWN_KEY, "message": OURS_OFF_OWN_KEY}
    assert _judged(_read(world, world.keyed, OURS)) == (False, None, False, reason)
    assert _judged(_read(world, world.keyed, INSTALLS)) == (True, PAYS_INSTALL_KEY, True, None)

    assert _refused(_save_agent, world, world.keyed, OURS) == OURS_OFF_OWN_KEY
    assert _refused(_save_auto, world, world.keyed, OURS) == OURS_OFF_OWN_KEY


def test_off_its_own_key_a_save_that_keeps_the_workspaces_own_deployment_passes(world):
    set_switch(world.db, world.keyed, AZURE, False)
    kept = (AZURE, OURS)

    assert _save_agent(world, world.keyed, OURS, holds=kept)["model_id"] == OURS
    _save_auto(world, world.keyed, OURS, holds=kept)


# ── what else is left as it was ────────────────────────────────────────────


def test_another_providers_rows_are_untouched(world):
    for workspace in (world.keyed, world.plain):
        assert _judged(_read(world, workspace, OPEN)) == (True, PAYS_INSTALL_KEY, True, None)
        assert _save_agent(world, workspace, OPEN, holds=(AZURE, INSTALLS), provider=OPENROUTER)["model_id"] == OPEN

    assert not lane_bound(OPENROUTER) and not lane_bound("own_server") and lane_bound(AZURE)
    on_own_key = ProviderAccess(provider=OPENROUTER, is_callable=True, lane="own_key", pays=PAYS_OWN_KEY)
    assert deployment_lane_reason(SimpleNamespace(serving_provider=OPENROUTER, workspace_id=None), on_own_key) is None


def test_the_providers_block_is_unchanged(world):
    groups = {g["provider"]: g for g in catalog(world.sessions, world.keyed)["provider_groups"]}

    assert (groups[AZURE]["callable"], groups[AZURE]["who_pays"], groups[AZURE]["model_count"]) == (
        True, PAYS_OWN_KEY, 2)


def test_callable_only_and_who_pays_leave_out_a_deployment_off_its_lane(world):
    def listed(workspace, **params):
        return sorted(by_id(catalog(world.sessions, workspace, **params)))

    assert listed(world.keyed, callable_only=True) == sorted([OURS, OPEN])
    assert listed(world.keyed, who_pays=PAYS_OWN_KEY) == [OURS]
    assert listed(world.plain, callable_only=True) == sorted([INSTALLS, OPEN])
    assert listed(world.keyed) == sorted([INSTALLS, OURS, OPEN])  # the read lists both, each judged

    set_switch(world.db, world.keyed, AZURE, False)
    assert listed(world.keyed, callable_only=True) == sorted([INSTALLS, OPEN])
    assert listed(world.keyed, who_pays=PAYS_INSTALL_KEY) == sorted([INSTALLS, OPEN])


def test_no_query_per_model(world):
    def statements_for_a_page(limit):
        seen = statements(world.sessions)
        catalog(world.sessions, world.keyed, callable_only=True, limit=limit)
        return len(seen)

    for number in range(3):
        add_model(world.db, AZURE, f"more-gpt-{number}")
        add_model(world.db, AZURE, f"our-more-{number}", workspace_id=world.keyed)

    assert statements_for_a_page(5) == statements_for_a_page(1)


def test_every_sentence_names_the_way_out():
    assert DEPLOYMENT_LANE_MESSAGES[REASON_INSTALL_DEPLOYMENT_ON_OWN_KEY].format(name="Azure") == INSTALLS_ON_OWN_KEY
    assert DEPLOYMENT_LANE_MESSAGES[REASON_OWN_DEPLOYMENT_OFF_OWN_KEY].format(name="Azure") == OURS_OFF_OWN_KEY
