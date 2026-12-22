"""PRD-313 US-104 — connections, credentials, channels and API keys: each change leaves its row, on the
thing it belongs to, and no key, token or password is in one."""
from __future__ import annotations

import json
import uuid

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from api import channels as channels_api
from core.auth.hybrid import get_request_context_hybrid
from core.credentials.drivers import oauth2_pkce
from core.credentials.service import CredentialStore
from core.database.database import engine
from core.models.channels import ChannelConnection
from core.models.cloud_sync import CloudSyncConfig
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.composio_cache import AgentAppAssignment
from core.models.core import Agent, Skill, agent_skills
from core.models.credentials import Credential, CredentialType
from core.models.marketplace_plugins import WorkspaceEnabledSkill
from core.models.sdk_api_keys import SdkApiKey
from core.models.tool_assignments import WorkspaceToolConfig
from core.services.api_key_service import ApiKeyService
from tests.helpers_prd313 import as_person, committed_world, signed_in_api

PLANTED = "sk-prd313-never-in-a-row"


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def db(world):
    with Session(bind=engine) as session:
        yield session


def _only(world, action):
    (row,) = world.rows(action)
    return row


def _no_secret(world, *secrets):
    said = json.dumps([[row.details, row.resource_name, row.resource_id] for row in world.rows()])
    for secret in (PLANTED, *secrets):
        assert secret not in said


def _agent(db, world):
    agent = Agent(name="Ada", agent_type="custom", status="active", workspace_id=world.workspace, configuration={})
    skill = Skill(name=f"prd313 {uuid.uuid4().hex[:8]}", skill_type="custom", workspace_id=world.workspace)
    db.add_all([agent, skill])
    db.commit()
    return agent, skill


def _credential(db, world):
    kind = CredentialType(name=f"prd313_{uuid.uuid4().hex[:8]}", display_name="Test", category="api", schema_definition={})
    db.add(kind)
    db.flush()
    login = Credential(name="Mail login", credential_type_id=kind.id, workspace_id=world.workspace,
                       encrypted_data=PLANTED, environment="production")
    db.add(login)
    db.commit()
    return login


def test_a_credential_changed_used_and_deleted(world, db):
    login = _credential(db, world)
    login.encrypted_data = PLANTED + "2"
    db.commit()
    login.test_status = "ok"  # a check, not a change
    db.commit()
    assert _only(world, "credential:updated").details == {"changed": ["encrypted_data"]}
    config = WorkspaceToolConfig(workspace_id=world.workspace, tool_id="mail", display_name="Mail", credential_id=login.id)
    db.add(config)
    db.commit()
    assert CredentialStore(db).delete_credential(login.id, user_id=world.person, force=True)
    assert [r.action for r in world.rows()] == [
        "credential:created", "credential:updated", "tool_config:created", "tool_config:updated", "credential:deleted"]
    assert _only(world, "credential:deleted").resource_name == "Mail login"
    assert _only(world, "tool_config:updated").details["changed"] == ["credential_id"]
    _no_secret(world)


@pytest.mark.asyncio
async def test_a_token_refreshed_by_itself_is_not_a_change_a_new_one_is(world, db):
    login = _credential(db, world)
    fresh = httpx.MockTransport(lambda _: httpx.Response(200, json={"access_token": PLANTED, "expires_in": 3600}))
    data = {"refresh_token": PLANTED, "provider": "example", "token_url": "https://93.184.216.34/token"}
    await oauth2_pkce._refresh_locked(db, credential=login, cred_data=data, workspace_id=world.workspace,
                                      acting_user_id=None, transport=fresh)
    assert [r.action for r in world.rows()] == ["credential:created"]
    login.encrypted_data = PLANTED + "2"
    db.commit()
    assert _only(world, "credential:updated").details == {"changed": ["encrypted_data"]}


def test_an_api_key_made_used_and_revoked(world, db):
    made = ApiKeyService.create_api_key(db, uuid.UUID(world.workspace), "Site key", "server", permissions=["chat"])
    raw = made["key"] if isinstance(made, dict) else made[0]
    created = _only(world, "api_key:created")
    assert (created.resource_name, created.details["after"]["permissions"]) == ("Site key", ["chat"])
    record = ApiKeyService.validate_api_key(db, raw)
    assert record is not None
    db.commit()
    assert world.rows("api_key:updated") == [], "using a key is not a change to it"
    record.is_active = False
    db.commit()
    assert _only(world, "api_key:updated").details["after"] == {"is_active": False}
    _no_secret(world, raw, db.query(SdkApiKey.key_hash).filter(SdkApiKey.id == record.id).scalar())


def test_a_channel_connected_paused_and_removed_by_route(world, db):
    channel = ChannelConnection(workspace_id=world.workspace, platform="telegram", config={"bot_token": PLANTED},
                                status="active", mode="polling", webhook_url=f"https://x.test/{PLANTED}")
    db.add(channel)
    db.commit()
    api = signed_in_api(as_person(world), channels_api.router, sign_in=get_request_context_hybrid)
    assert api.put(f"/api/channels/{channel.id}", json={"config": {"bot_token": PLANTED + "2"}}).status_code == 200
    assert api.post(f"/api/channels/{channel.id}/stop").status_code == 200
    assert api.delete(f"/api/channels/{channel.id}").status_code == 200
    replaced, stopped = world.rows("channel:updated")
    assert (replaced.details["changed"], replaced.user_id) == (["config"], world.person)
    assert (stopped.details["before"], stopped.details["after"]) == ({"status": "active"}, {"status": "inactive"})
    assert _only(world, "channel:deleted").resource_name == "telegram"
    _no_secret(world)


def test_what_an_agent_is_given_is_in_the_agents_own_history(world, db):
    agent, skill = _agent(db, world)
    app = AgentAppAssignment(agent_id=agent.id, app_name="GMAIL", app_type="EXTERNAL", is_active=True)
    agent.skills = [skill]
    db.add(app)
    db.commit()
    app.is_active = False
    db.execute(agent_skills.delete().where(agent_skills.c.agent_id == agent.id))
    db.commit()
    rows = [r for r in world.rows() if r.action.startswith("agent:")]
    assert {r.action for r in rows} == {
        "agent:created", "agent:app_added", "agent:skill_added", "agent:app_changed", "agent:skill_removed"}
    assert {(r.resource_id, r.resource_name) for r in rows} == {(str(agent.id), "Ada")}
    assert _only(world, "agent:skill_removed").details["skill"] == skill.name
    assert _only(world, "agent:app_changed").details["app"] == "GMAIL"


def test_a_list_cleared_and_written_again_says_only_what_came_and_went(world, db):
    from core.workspaces.audit_capture import changes_to

    agent, first = _agent(db, world)
    second = Skill(name=f"prd313 {uuid.uuid4().hex[:8]}", skill_type="custom", workspace_id=world.workspace)
    db.add(second)
    db.flush()
    db.execute(agent_skills.insert().values(agent_id=agent.id, skill_id=first.id))
    with changes_to(db, "agent_skills", agent_id=agent.id):
        db.execute(agent_skills.delete().where(agent_skills.c.agent_id == agent.id))
        db.execute(agent_skills.insert(), [{"agent_id": agent.id, "skill_id": s.id} for s in (first, second)])
    db.commit()
    assert world.rows("agent:skill_removed") == []
    assert _only(world, "agent:skill_added").details["skill"] == second.name


def test_a_connected_app_and_its_sync_are_in_their_workspaces_log(world, db):
    entity = ComposioEntity(workspace_id=world.workspace, composio_entity_id=f"prd313-{uuid.uuid4().hex[:8]}")
    db.add(entity)
    db.flush()
    connection = ComposioConnection(entity_id=entity.id, app_name="GOOGLEDRIVE", status="pending")
    db.add(connection)
    db.commit()
    connection.status, connection.connection_id = "active", PLANTED
    db.add(CloudSyncConfig(connection_id=connection.id, root_folder_path="/Clients/Ada", sync_enabled=True))
    db.commit()
    changed = _only(world, "app_connection:updated")
    assert (changed.resource_name, changed.details["changed"]) == ("GOOGLEDRIVE", ["connection_id", "status"])
    sync = _only(world, "cloud_sync:created")
    assert sync.resource_name == "GOOGLEDRIVE" and "Clients" not in json.dumps(sync.details)
    db.query(CloudSyncConfig).filter(CloudSyncConfig.connection_id == connection.id).delete()
    db.delete(connection)
    db.commit()
    assert _only(world, "app_connection:deleted") and _only(world, "cloud_sync:deleted")
    db.delete(entity)
    db.commit()
    _no_secret(world)


def test_a_skill_switched_on_for_the_workspace_is_named(world, db):
    _, skill = _agent(db, world)
    db.add(WorkspaceEnabledSkill(workspace_id=world.workspace, skill_id=skill.id, enabled_by=world.person))
    db.commit()
    db.query(WorkspaceEnabledSkill).filter(WorkspaceEnabledSkill.workspace_id == world.workspace).delete()
    db.commit()
    for action in ("workspace_skill:created", "workspace_skill:deleted"):
        assert (_only(world, action).resource_id, _only(world, action).resource_name) == (str(skill.id), skill.name)


def test_deleting_an_agent_leaves_one_row_not_one_for_each_thing_it_had(world, db):
    agent, skill = _agent(db, world)
    agent.skills = [skill]
    db.add(AgentAppAssignment(agent_id=agent.id, app_name="GMAIL", app_type="EXTERNAL", is_active=True))
    db.commit()
    before = len(world.rows())
    db.execute(text("DELETE FROM agent_skills WHERE agent_id = :id"), {"id": agent.id})
    db.expire_all()
    db.delete(agent)
    db.commit()
    assert [r.action for r in world.rows()][before:] == ["agent:deleted"]
