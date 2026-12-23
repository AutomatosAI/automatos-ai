"""PRD-314 §4.4, §4.5: the shared app's rows: one Slack team each, the token's one reader, both ways to
disconnect, and what a person or an agent may not write. Over real Postgres; Slack is a stand-in."""
from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from api import channels as channels_api
from api.webhook_signatures import _resolve_slack_signing_secret
from channels import sender
from channels.drivers.slack import SlackDriver
from channels.facts import needs_reconnect
from channels.slack_app import connections, tokens
from channels.slack_app.audit import REMOVE_IN_SLACK
from channels.slack_app.connections import SlackTeamTaken, release
from channels.slack_app.key_rotation import slack_token_store
from channels.slack_app.oauth import REVOKE_URL
from config import config
from core.credentials.encryption import get_encryption_service
from core.models.channels import ChannelConnection
from core.workspaces.audit import AuditService
from services import slack_events
from services import workspace_webhook_address as webhook_address
from tests.helpers_audit_rows import remove_workspace_audit
from tests.helpers_prd314_slack import (  # noqa: F401  (fixtures)
    BOT_TOKEN,
    INSTALLER,
    OTHER_TEAM,
    TEAM,
    connect,
    direct_message,
    new_workspace,
    row_of,
    set_config,
    slack,
    slack_app,
    slack_db,
    slack_tables,
)

POST_MESSAGE = "https://slack.com/api/chat.postMessage"


def _pasted(db, ws) -> str:
    row = ChannelConnection(workspace_id=ws, platform="slack", status="active", mode="webhook",
                            config={"bot_token": "placeholder-pasted", "signing_secret": "placeholder-own"})
    db.add(row)
    db.commit()
    return str(row.id)


# ------------------------------------------------------------------ one team, one workspace


def test_a_second_workspace_cannot_take_a_connected_team(slack_db, slack_app):  # noqa: F811
    first, second = new_workspace(slack_db), new_workspace(slack_db)
    kept = connect(slack_db, first)
    with pytest.raises(SlackTeamTaken):
        connect(slack_db, second)
    assert row_of(slack_db, kept.channel_id).workspace_id == first


def test_reconnecting_keeps_the_agent_the_trust_setting_and_the_channel(slack_db, slack_app):  # noqa: F811
    ws = new_workspace(slack_db)
    made = connect(slack_db, ws)
    set_config(slack_db, made.channel_id, trigger_mode="allow_all", default_channel="C0EXAMPLE1")
    release(row_of(slack_db, made.channel_id))
    slack_db.commit()

    again = connect(slack_db, ws, token="placeholder-second")

    row = row_of(slack_db, again.channel_id)
    assert (again.channel_id, again.reconnected, row.status) == (made.channel_id, True, "active")
    assert (row.config["trigger_mode"], row.config["default_channel"]) == ("allow_all", "C0EXAMPLE1")
    assert tokens.slack_bot_token(row.config) == "placeholder-second"


def test_a_row_used_for_another_team_starts_at_the_strict_setting(slack_db, slack_app):  # noqa: F811
    ws = new_workspace(slack_db)
    made = connect(slack_db, ws)
    set_config(slack_db, made.channel_id, trigger_mode="allow_all")
    release(row_of(slack_db, made.channel_id))
    slack_db.commit()

    other = connect(slack_db, ws, team_id=OTHER_TEAM)

    row = row_of(slack_db, other.channel_id)
    assert other.channel_id == made.channel_id and "trigger_mode" not in row.config


def test_two_pasted_channels_of_one_team_are_still_allowed(slack_db, slack_app):  # noqa: F811
    ws = new_workspace(slack_db)
    _pasted(slack_db, ws), _pasted(slack_db, ws)
    connect(slack_db, ws)
    assert slack_db.query(ChannelConnection).filter(ChannelConnection.workspace_id == ws).count() == 3


# ------------------------------------------------------------------ the token


def test_the_token_is_encrypted_at_rest_and_one_function_reads_it(slack_db, slack_app):  # noqa: F811
    made = connect(slack_db, new_workspace(slack_db))
    stored = slack_db.execute(text("SELECT CAST(config AS text) FROM channel_connections WHERE id = CAST(:i AS uuid)"),
                              {"i": made.channel_id}).scalar()
    assert BOT_TOKEN not in stored and "bot_token\"" not in stored
    assert tokens.slack_bot_token(json.loads(stored)) == BOT_TOKEN


def test_a_token_that_cannot_be_decrypted_reads_as_not_connected(slack_app, caplog):  # noqa: F811
    stored = {tokens.SHARED_APP_KEY: True, tokens.ENCRYPTED_TOKEN_KEY: "placeholder-unreadable"}
    assert tokens.slack_bot_token(stored) == ""
    assert "placeholder-unreadable" not in caplog.text
    checked = asyncio.run(SlackDriver().verify(workspace_id="w", config=stored))
    assert (checked.ok, checked.error) == (False, tokens.NOT_CONNECTED)


def test_a_pasted_token_is_read_as_it_always_was():
    assert tokens.slack_bot_token({"bot_token": " placeholder-pasted "}) == "placeholder-pasted"


def test_the_rotation_entry_finds_the_token_and_swaps_only_the_value_it_read(slack_db, slack_app):  # noqa: F811
    made = connect(slack_db, new_workspace(slack_db))
    store = slack_token_store()
    found, _ = store.fetch_batch(slack_db, None, 1000)
    [sealed] = [value for row_id, value in found if str(row_id) == made.channel_id]
    fresh = get_encryption_service().encrypt("placeholder-rotated")
    assert store.write_cas(slack_db, uuid.UUID(made.channel_id), "something else", fresh) is False
    assert store.write_cas(slack_db, uuid.UUID(made.channel_id), sealed, fresh) is True
    slack_db.commit()
    assert tokens.slack_bot_token(row_of(slack_db, made.channel_id).config) == "placeholder-rotated"


# ------------------------------------------------------------------ sending


@pytest.fixture
def no_notice(monkeypatch):
    async def none(db, **about):
        return SimpleNamespace(text=None, apply=lambda said: said)

    async def nothing(notice):
        return None

    monkeypatch.setattr(sender, "notice_for", none)
    monkeypatch.setattr(sender, "record_notice_sent", nothing)


def _send(db, ws, **how):
    return asyncio.run(sender.send_to_channel(db=db, workspace_id=ws, platform="slack", text="Done", **how))


def test_a_message_of_automatoss_own_goes_to_the_installer(slack_db, slack, no_notice):  # noqa: F811
    ws = new_workspace(slack_db)
    connect(slack_db, ws)
    assert _send(slack_db, ws).ok
    [(url, sent)] = slack.calls
    assert (url, sent["json"]["channel"]) == (POST_MESSAGE, INSTALLER)
    assert sent["headers"]["Authorization"] == f"Bearer {BOT_TOKEN}"


def test_the_channel_an_admin_chose_wins_over_the_installer(slack_db, slack, no_notice):  # noqa: F811
    ws = new_workspace(slack_db)
    made = connect(slack_db, ws)
    set_config(slack_db, made.channel_id, default_channel="C0EXAMPLE1")
    assert _send(slack_db, ws).ok
    assert slack.calls[0][1]["json"]["channel"] == "C0EXAMPLE1"


def test_with_no_target_it_is_not_sent_and_the_older_settings_are_not_used(slack_db, slack, no_notice):  # noqa: F811
    ws = new_workspace(slack_db, {"integrations": {"slack_default_channel": "C0EXAMPLE9"}})
    connect(slack_db, ws, installer_id="")
    sent = _send(slack_db, ws)
    assert not sent.ok and "requires a channel" in sent.error
    assert slack.calls == []


def test_a_row_slack_disconnected_does_not_hide_the_workspaces_other_bot(slack_db, slack, no_notice):  # noqa: F811
    ws = new_workspace(slack_db)
    made = connect(slack_db, ws)
    release(slack_db.get(ChannelConnection, uuid.UUID(made.channel_id)))
    slack_db.commit()
    assert not _send(slack_db, ws, target="C0EXAMPLE1").ok
    _pasted(slack_db, ws)
    assert _send(slack_db, ws, target="C0EXAMPLE1").ok
    [(_, sent)] = slack.calls
    assert sent["headers"]["Authorization"] == "Bearer placeholder-pasted"


def test_a_reply_goes_back_through_its_own_connection_in_its_thread(slack_db, slack, no_notice):  # noqa: F811
    ws = new_workspace(slack_db)
    _pasted(slack_db, ws)
    made = connect(slack_db, ws)
    via = sender.ReplyVia(connection_id=made.channel_id, team_id=TEAM, thread_ts="1700000000.000100")
    assert _send(slack_db, ws, target="D0EXAMPLE1", via=via).ok
    [(_, sent)] = slack.calls
    assert sent["json"]["thread_ts"] == "1700000000.000100"
    assert sent["headers"]["Authorization"] == f"Bearer {BOT_TOKEN}"


def test_a_reply_at_the_workspace_address_never_uses_the_shared_app(slack_db, slack, no_notice):  # noqa: F811
    ws = new_workspace(slack_db)
    connect(slack_db, ws)
    assert not _send(slack_db, ws, target="C0EXAMPLE1", via=sender.ReplyVia(own_app_only=True)).ok
    assert slack.calls == []


# ------------------------------------------------------------------ the workspace address is not weakened


def test_the_shared_row_never_answers_for_the_workspaces_own_signing_secret(slack_db, slack_app):  # noqa: F811
    ws = new_workspace(slack_db)
    connect(slack_db, ws)
    assert _resolve_slack_signing_secret(slack_db, SimpleNamespace(id=ws)) is None
    _pasted(slack_db, ws)
    assert _resolve_slack_signing_secret(slack_db, SimpleNamespace(id=ws)) == "placeholder-own"


def test_a_shared_channel_has_no_address_of_the_workspace_to_change(slack_db, slack_app):  # noqa: F811
    ws = new_workspace(slack_db)
    made, pasted = connect(slack_db, ws), _pasted(slack_db, ws)
    listed = json.dumps(webhook_address.preview(slack_db, ws), default=str)
    assert pasted in listed and made.channel_id not in listed


# ------------------------------------------------------------------ what the screen is told


@pytest.mark.parametrize("setting", [None, "SLACK_SIGNING_SECRET"])
def test_the_button_is_offered_only_with_all_three_settings(slack_db, slack_app, monkeypatch, setting):  # noqa: F811
    if setting:
        monkeypatch.setattr(config, setting, "")
    ctx = SimpleNamespace(workspace_id=new_workspace(slack_db))
    platforms = {p["platform"]: p for p in channels_api.list_supported_platforms(ctx=ctx, db=slack_db)}
    assert platforms["slack"]["one_click"] is (setting is None)
    assert not any(p["one_click"] for name, p in platforms.items() if name != "slack")


def test_a_channel_removed_in_slack_asks_to_be_reconnected(slack_app):  # noqa: F811
    sealed = tokens.sealed_config(BOT_TOKEN)
    assert needs_reconnect({tokens.SHARED_APP_KEY: True}, "inactive") is True
    assert needs_reconnect(sealed, "error") is True
    assert needs_reconnect(sealed, "active") is False
    assert needs_reconnect({"bot_token": "placeholder-pasted"}, "error") is False


# ------------------------------------------------------------------ disconnecting in Automatos


@pytest.fixture
def quiet(monkeypatch):
    async def nothing(channel_id):
        return None

    monkeypatch.setattr(channels_api, "apply_polling_change", nothing)
    monkeypatch.setattr(channels_api, "resolve_user_pk", lambda db, ctx: None, raising=False)


def _delete(db, ws, channel_id):
    ctx = SimpleNamespace(workspace_id=ws, auth_type="clerk", user=SimpleNamespace(id="user_ana", email=None))
    return asyncio.run(channels_api.delete_channel(channel_id, ctx=ctx, db=db))


def _gone(db, channel_id) -> bool:
    return db.execute(text("SELECT count(*) FROM channel_connections WHERE id = CAST(:i AS uuid)"),
                      {"i": channel_id}).scalar() == 0


def test_disconnecting_revokes_the_token_and_removes_the_row(slack_db, slack, quiet):  # noqa: F811
    ws = new_workspace(slack_db)
    made = connect(slack_db, ws)
    answer = _delete(slack_db, ws, made.channel_id)
    [(url, sent)] = slack.calls
    assert (url, sent["headers"]["Authorization"]) == (REVOKE_URL, f"Bearer {BOT_TOKEN}")
    assert _gone(slack_db, made.channel_id) and not answer.get("notice")


def test_when_slack_cannot_be_reached_the_row_still_goes_and_the_person_is_told(slack_db, slack, quiet):  # noqa: F811
    slack.answers[REVOKE_URL] = httpx.ConnectError("no route")
    ws = new_workspace(slack_db)
    made = connect(slack_db, ws)
    answer = _delete(slack_db, ws, made.channel_id)
    assert _gone(slack_db, made.channel_id) and answer["notice"] == REMOVE_IN_SLACK


# ------------------------------------------------------------------ no change without its audit record


@pytest.fixture
def no_audit(monkeypatch):
    """The audit record cannot be written."""
    def refuse(*args, **kwargs):
        raise RuntimeError("audit refused")

    monkeypatch.setattr(AuditService, "_entry", staticmethod(refuse))


def test_a_connect_that_cannot_be_audited_saves_nothing(slack_db, slack_app, no_audit):  # noqa: F811
    ws = new_workspace(slack_db)
    with pytest.raises(RuntimeError):
        connect(slack_db, ws)
    slack_db.rollback()
    assert slack_db.query(ChannelConnection).filter(ChannelConnection.workspace_id == ws).count() == 0


def test_a_disconnect_that_cannot_be_audited_keeps_the_row(slack_db, slack, quiet, request):  # noqa: F811
    ws = new_workspace(slack_db)
    made = connect(slack_db, ws)
    request.getfixturevalue("no_audit")
    with pytest.raises(RuntimeError):
        _delete(slack_db, ws, made.channel_id)
    slack_db.rollback()
    assert not _gone(slack_db, made.channel_id)


def test_a_removal_in_slack_that_cannot_be_audited_changes_nothing(slack_db, slack_app, request):  # noqa: F811
    made = connect(slack_db, new_workspace(slack_db))
    request.getfixturevalue("no_audit")
    body = {**direct_message(), "event": {"type": "app_uninstalled"}, "event_time": int(time.time()) + 5}
    with pytest.raises(RuntimeError):
        slack_events.accept_event(slack_db, body)
    slack_db.rollback()
    row = row_of(slack_db, made.channel_id)
    assert (row.status, row.slack_team_id) == ("active", TEAM)


# ------------------------------------------------------------------ what nobody writes by hand


@pytest.mark.parametrize("key", sorted(tokens.MANAGED_KEYS))
def test_the_keys_add_to_slack_writes_are_refused_from_anyone_else(key):
    with pytest.raises(ValueError):
        tokens.refuse_managed_keys({key: "x"})
    with pytest.raises(ValueError):
        tokens.edited_config({"bot_token": "placeholder-pasted"}, {key: "x"})


def test_an_edit_keeps_the_token_and_takes_only_the_channel_and_the_trust_setting(slack_app):  # noqa: F811
    stored = tokens.sealed_config(BOT_TOKEN)
    edited = tokens.edited_config(stored, {"default_channel": "C0EXAMPLE1"})
    assert edited == {**stored, "default_channel": "C0EXAMPLE1"}
    with pytest.raises(ValueError):
        tokens.edited_config(stored, {"bot_token": "placeholder-other"})


def test_the_team_of_a_disconnected_row_can_be_connected_elsewhere(slack_db, slack_app):  # noqa: F811
    first, second = new_workspace(slack_db), new_workspace(slack_db)
    made = connect(slack_db, first)
    release(row_of(slack_db, made.channel_id))
    slack_db.commit()
    assert row_of(slack_db, connect(slack_db, second).channel_id).slack_team_id == TEAM


# ------------------------------------------------------------------ two installs finishing at once


@pytest.fixture
def committed(test_engine, slack_tables, slack_app):  # noqa: F811
    """Sessions that really commit, one per thread, and a workspace removed again afterwards."""
    with Session(test_engine) as db:
        ws = new_workspace(db)
    yield SimpleNamespace(session=lambda: Session(test_engine), ws=ws)
    with Session(test_engine) as db:
        remove_workspace_audit(db, ws)
        for table, column in (("channel_connections", "workspace_id"), ("workspaces", "id")):
            db.execute(text(f"DELETE FROM {table} WHERE {column} = CAST(:w AS uuid)"), {"w": str(ws)})  # noqa: S608
        db.commit()


def test_two_installs_at_once_never_take_the_same_released_row(committed, monkeypatch):
    first_team, second_team, old_team = (f"T0{uuid.uuid4().hex[:9].upper()}" for _ in range(3))
    with committed.session() as db:
        made = connect(db, committed.ws, team_id=old_team)
        release(row_of(db, made.channel_id))
        db.commit()
    both_chose = threading.Barrier(2)
    choose = connections._row_to_update

    def choose_then_wait(rows, team_id):
        chosen = choose(rows, team_id)
        try:
            both_chose.wait(timeout=2)  # met only when the two saves do not take turns
        except threading.BrokenBarrierError:
            pass
        return chosen

    monkeypatch.setattr(connections, "_row_to_update", choose_then_wait)

    def install(team_id):
        with committed.session() as db:
            return connect(db, committed.ws, team_id=team_id)

    with ThreadPoolExecutor(max_workers=2) as pool:
        saved = list(pool.map(install, (first_team, second_team)))

    with committed.session() as db:
        teams = db.query(ChannelConnection.slack_team_id).filter(ChannelConnection.workspace_id == committed.ws).all()
    assert sorted(team for (team,) in teams) == sorted((first_team, second_team))
    assert len({one.channel_id for one in saved}) == 2
