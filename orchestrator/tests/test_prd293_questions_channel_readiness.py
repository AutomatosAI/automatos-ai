"""PRD-293 US-212 — "What Auto needs" says whether Auto's questions reach a connected channel.

Proven here:

* **where a question goes** (``services.readiness.questions_channel.question_platform``): the channel
  chosen for Auto's questions, else the workspace's default notification channel, else the app; the
  platform is the one ``platform_notify_owner``'s own send picks, for every case below;
* **the item** (``probes.questions_channel``), on the real database: no outside channel chosen is ready,
  with its own sentence (the questions stay in the app); a chosen channel is ready when that platform has a
  connected channel in the workspace, the one the sender would use; a channel with no connection, a
  connection in error and another workspace's connection each need setting up, with the fix to
  Settings → Channels.
"""
from __future__ import annotations

import ast
import asyncio
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from services.readiness import items as i
from services.readiness import probes, service
from services.readiness.items import FIXES, Finding
from services.readiness.questions_channel import question_platform

CHANNELS = "/settings/channels"
ORCH = Path(__file__).resolve().parent.parent


def _settings(preferred=None, default=None):
    settings = {"orchestrator": {"preferred_channel": preferred}} if preferred is not None else {}
    return {**settings, "default_notification_channel": default} if default is not None else settings


CASES = [
    (_settings(), None),
    (_settings(preferred="in_app"), None),
    (_settings(preferred="in_app", default="telegram"), None),
    (_settings(preferred="slack"), "slack"),
    (_settings(preferred="Telegram "), "telegram"),
    (_settings(default="discord"), "discord"),
    (_settings(preferred="orchestrator"), "telegram"),
    (_settings(preferred="webhook"), "webhook"),
]


@pytest.mark.parametrize("settings, platform", CASES)
def test_a_question_goes_to_the_chosen_channel_else_the_default_else_the_app(settings, platform):
    assert question_platform(settings) == platform


@pytest.mark.parametrize("module", ["services/readiness/questions_channel.py", "channels/facts.py"])
def test_no_private_name_is_imported_from_another_module(module):
    tree = ast.parse((ORCH / module).read_text(encoding="utf-8"))
    private = [alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
               for alias in node.names if alias.name.startswith("_")]
    assert private == []


def test_the_check_uses_the_senders_and_the_notification_services_own_names():
    from channels import sender
    from core.services import notification_service
    from services.readiness import questions_channel

    assert questions_channel.route_for is sender.route_for
    assert questions_channel.IN_PROCESS_CHANNELS is notification_service.IN_PROCESS_CHANNELS


@pytest.mark.parametrize("settings, platform", CASES)
def test_the_platform_is_the_one_notify_owner_sends_to(monkeypatch, settings, platform):
    """platform_notify_owner's own send, with the channel sender stood in for: the platform it was handed."""
    from channels import sender
    from channels.drivers import SendResult
    from modules.tools.discovery.handlers_notifications import notify_owner

    sent = []

    async def send(**kwargs):
        sent.append(kwargs["platform"])
        return SendResult(ok=True, latency_ms=0)

    monkeypatch.setattr(sender, "send_to_channel", send)
    db = NS(query=lambda _model: NS(get=lambda _id: NS(settings=settings)))

    asyncio.run(notify_owner(db, uuid.uuid4(), {"message": "Which supplier?", "create_task": False}))

    assert sent == ([platform] if platform else [])


@pytest.fixture
def workspace(db_session, seed_workspace):
    """A workspace whose settings a test writes, on the transactional session."""
    ws = seed_workspace()

    def settle(settings):
        db_session.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:id AS uuid)"),
                           {"s": json.dumps(settings), "id": ws})
        db_session.flush()

    return NS(db=db_session, id=uuid.UUID(ws), settle=settle)


def _connect(db, workspace_id, platform, status, config=None, age_hours=0):
    db.execute(text("INSERT INTO channel_connections (id, workspace_id, platform, config, status, created_at) "
                    "VALUES (CAST(:id AS uuid), CAST(:ws AS uuid), :platform, CAST(:config AS json), :status, "
                    "now() - make_interval(hours => :age))"),
               {"id": str(uuid.uuid4()), "ws": str(workspace_id), "platform": platform, "age": age_hours,
                "config": json.dumps(config or {"bot_token": "123:test"}), "status": status})
    db.flush()


@pytest.mark.parametrize("settings", [_settings(), _settings(preferred="in_app")], ids=["nothing-set", "in-app"])
def test_questions_that_stay_in_the_app_are_ready(workspace, settings):
    workspace.settle(settings)

    assert probes.questions_channel(workspace.db, workspace.id) == Finding("ready", "questions_in_app")


def test_a_chosen_channel_with_no_connection_needs_setting_up(workspace):
    workspace.settle(_settings(preferred="slack"))

    finding = probes.questions_channel(workspace.db, workspace.id)

    assert finding == Finding("needs_setup", "questions_not_connected", fix="fix_connect_channel", where="slack")
    assert FIXES[finding.fix].href == CHANNELS


def test_a_chosen_channel_that_is_connected_is_ready(workspace):
    workspace.settle(_settings(preferred="telegram"))
    _connect(workspace.db, workspace.id, "telegram", "active")

    assert probes.questions_channel(workspace.db, workspace.id) == Finding(
        "ready", "questions_ready", where="telegram")


def test_a_connection_in_error_is_not_connected(workspace):
    workspace.settle(_settings(preferred="telegram"))
    _connect(workspace.db, workspace.id, "telegram", "error")

    assert probes.questions_channel(workspace.db, workspace.id).detail == "questions_not_connected"


def test_the_connection_that_counts_is_the_one_a_question_is_sent_through(workspace):
    """An older row the sender passes over, one Slack disconnected, says nothing about the row it uses."""
    from channels.slack_app.tokens import SHARED_APP_KEY

    workspace.settle(_settings(preferred="slack"))
    _connect(workspace.db, workspace.id, "slack", "inactive", config={SHARED_APP_KEY: True}, age_hours=1)
    assert probes.questions_channel(workspace.db, workspace.id).state == "needs_setup"

    _connect(workspace.db, workspace.id, "slack", "active")
    assert probes.questions_channel(workspace.db, workspace.id) == Finding("ready", "questions_ready", where="slack")


def test_another_workspaces_connection_does_not_count(workspace, seed_workspace):
    workspace.settle(_settings(preferred="telegram"))
    _connect(workspace.db, uuid.UUID(seed_workspace()), "telegram", "active")

    assert probes.questions_channel(workspace.db, workspace.id).state == "needs_setup"


def test_the_item_is_drawn_with_its_label_and_fix(monkeypatch):
    from config import config

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    [item_def] = [item for item in probes.ITEMS if item.id == i.QUESTIONS_CHANNEL]
    in_app = service.Result(item_def, Finding("ready", "questions_in_app"))
    not_connected = service.Result(item_def, Finding("needs_setup", "questions_not_connected",
                                                     fix="fix_connect_channel", where="slack"))

    items = service.render(service.Checked(datetime.now(timezone.utc), (in_app, not_connected)), "en")["items"]

    assert items == [
        {"id": "questions_channel", "label": "A channel for Auto's questions",
         "detail": "Auto's questions stay in this app: no outside channel is chosen for them.",
         "state": "ready", "needed_by": ["check_in"]},
        {"id": "questions_channel", "label": "A channel for Auto's questions",
         "detail": "The channel chosen for Auto's questions isn't connected, so people see them only in this app.",
         "state": "needs_setup", "needed_by": ["check_in"],
         "fix": {"label": "Connect a channel", "href": CHANNELS}},
    ]
