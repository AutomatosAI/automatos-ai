"""A workspace agent submitted to the Marketplace is copied without the values that
belong to the submitter's own workspace or computer: its working folder, module
grants, partner packs and MCP servers. Everything else in its configuration stays.
An agent installed into a workspace by the cascade keeps the same fields.

Rows live in the ``db_session`` transaction and are rolled back with it.
"""
from __future__ import annotations

from types import SimpleNamespace as NS
from uuid import UUID

SUBMITTED = {"runtime": "cli", "provider": "claude", "temperature": 0.2,
             "working_directory": "~/example-project", "modules": ["example.records"],
             "partner_packs": ["example-pack"], "mcp_servers": ["examplesrv"]}
SHARED = {"runtime": "cli", "provider": "claude", "temperature": 0.2}


def _workspace_agent(db, ws):
    from core.models.core import Agent

    agent = Agent(name="Session helper", agent_type="custom", description="Works on the project", status="active",
                  configuration=dict(SUBMITTED), workspace_id=ws, created_by="test", owner_type="workspace",
                  owner_id=str(ws))
    db.add(agent)
    db.flush()
    return agent


def test_a_submitted_agents_listing_carries_none_of_the_submitters_own_values(db_session, seed_workspace):
    from api.marketplace import SubmitRequest, submit_item
    from core.models.core import Agent

    ws = UUID(seed_workspace())
    agent = _workspace_agent(db_session, ws)
    ctx = NS(workspace_id=ws, user=NS(id=None, email=None))

    answer = submit_item(SubmitRequest(item_type="agent", metadata={"agent_id": agent.id}), ctx=ctx, db=db_session)

    listed = db_session.get(Agent, answer["item_id"])
    assert listed.owner_type == "marketplace"
    assert listed.configuration == SHARED                     # before: the folder, packs and MCP servers were copied
    db_session.refresh(agent)
    assert agent.configuration == SUBMITTED                   # the workspace's own agent is untouched


def test_a_configuration_that_is_not_a_mapping_is_copied_as_it_is():
    from api.marketplace_submitted_config import marketplace_configuration

    assert marketplace_configuration(None) is None
    assert marketplace_configuration({"runtime": "api"}) == {"runtime": "api"}


def test_an_agent_installed_by_the_cascade_keeps_the_same_fields_a_listing_keeps():
    from api.marketplace_submitted_config import SUBMITTER_ONLY_KEYS
    from modules.tools.discovery.cascade_installer import _configuration_with_runtime
    from services.module_host.agent_modules import CONFIG_KEY as MODULES_KEY

    installed = _configuration_with_runtime(dict(SUBMITTED))

    assert installed == SHARED
    assert not ({MODULES_KEY, *SUBMITTER_ONLY_KEYS} & set(installed))
