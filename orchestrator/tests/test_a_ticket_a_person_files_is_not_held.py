"""A ticket a person files is their approval, on every edition (the owner's decision, 18 Dec 2026).

Under "Ask before a Mission runs, or a ticket an agent or a key filed" (``always_ask``) a hosted
workspace held every dispatched ticket for a grant, the owner's own included, so each one he filed
waited in Governance. Now (``services.board_consent``):

* a ticket a person files and assigns (a Clerk sign-in, a paired phone or browser, a signed-in
  session) is approved as it is filed, so the dispatcher's claim finds an active grant and it runs;
* a person's Assign on the board is their approval too;
* a ticket a server key files is held, as is one Auto files in chat, a schedule's or a lane's, and
  one whose filer is not known to be a person (no lane, the anonymous lane on a hosted install);
* a Mission plan is still held under ``always_ask``: its gate (``evaluate_approval``) is untouched.

Each case is on an edition with several people (``creation_is_consent`` False), where the old code
held them all. The fake session records what the filing asked of its transaction.
"""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

import core.services.approval_grants as grants  # noqa: E402
from core.auth.server_key_gate import SDK_KEY_AUTH_TYPE  # noqa: E402
from services import board_consent  # noqa: E402
from services.themes.membership import PERSON_AUTH_TYPES  # noqa: E402

WS = uuid4()
TICKET_ID = 522
AGENT_ID = 15


class _Savepoint:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FilingSession:
    """Enough of a session for ``file_ticket``: the new row gets an id at flush."""

    def add(self, obj):
        self.obj = obj

    def flush(self):
        self.obj.id = TICKET_ID

    def begin_nested(self):
        return _Savepoint()

    def commit(self):
        pass

    def refresh(self, obj):
        pass


@pytest.fixture
def given(monkeypatch):
    """An edition with several people, no grant yet; the grants the code gives are listed."""
    import api.board_task_create as create

    monkeypatch.setattr(board_consent, "creation_is_consent", lambda: False)
    monkeypatch.setattr(grants, "find_active_grant", lambda db, ws, **kw: None)
    monkeypatch.setattr(grants, "find_pending_grant", lambda db, ws, **kw: None)
    granted = []

    def _create(db, ws, **kw):
        return SimpleNamespace(id=900 + len(granted), status="pending", **kw)

    def _grant(grant, *, granted_by, now=None):
        grant.status, grant.granted_by = "granted", granted_by
        granted.append(grant)
        return grant

    monkeypatch.setattr(grants, "create_grant", _create)
    monkeypatch.setattr(grants, "grant_grant", _grant)
    monkeypatch.setattr(create, "notify_board_event", lambda db, **kw: None)
    monkeypatch.setattr(create, "notify_task_available", lambda db, **kw: None)
    monkeypatch.setattr(create, "_note_no_host_for_cli", lambda db, task: None)
    return granted


def _ctx(auth_type):
    return SimpleNamespace(workspace_id=WS, auth_type=auth_type,
                           user=SimpleNamespace(id="u-1", clerk_user_id="clerk_owner", email=None))


def _file(ctx):
    from api.board_task_create import file_ticket

    columns = {
        "title": "Weekly numbers", "description": None, "raw_prompt": None, "status": "assigned",
        "priority": "medium", "review_mode": "auto", "assigned_agent_id": AGENT_ID, "parent_task_id": None,
        "source_type": "user", "source_id": None, "tags": [], "planning_data": None, "attachment_ids": [],
    }
    return file_ticket(_FilingSession(), ctx, columns)


@pytest.mark.parametrize("lane", sorted(PERSON_AUTH_TYPES))
def test_a_ticket_a_person_files_is_approved_as_it_is_filed(given, lane):
    _file(_ctx(lane))
    assert [(g.subject_type, g.subject_id, g.status) for g in given] == [("board_task", str(TICKET_ID), "granted")]
    assert given[0].reason == board_consent.WHY_CREATED_AND_ASSIGNED
    assert given[0].granted_by == "user:u-1"


@pytest.mark.parametrize("lane", [SDK_KEY_AUTH_TYPE, None, "anonymous", "service"])
def test_a_ticket_a_key_or_an_unknown_filer_files_is_held(given, lane):
    _file(_ctx(lane))
    assert given == []  # no grant: the dispatcher's gate asks a person, as before


def test_a_ticket_auto_files_in_chat_is_held(given):
    from modules.tools.discovery.handlers_board_tasks import _consent_for_chat_filed

    task = SimpleNamespace(id=TICKET_ID, status="assigned", assigned_agent_id=AGENT_ID)
    _consent_for_chat_filed(_FilingSession(), WS, task, {"_user_id": "u-1"})
    assert given == []


def test_a_ticket_a_schedule_or_a_lane_files_is_held(given):
    task = SimpleNamespace(id=TICKET_ID, status="assigned", assigned_agent_id=AGENT_ID)
    assert board_consent.consent_for_lane_ticket(
        _FilingSession(), workspace_id=WS, task=task, source_type="heartbeat",
    ) == board_consent.SKIPPED
    assert board_consent.consent_for_created_ticket(
        _FilingSession(), workspace_id=WS, task=task, actor="lane:schedule",
        why=board_consent.WHY_SCHEDULED_AND_ASSIGNED,
    ) == board_consent.SKIPPED
    assert given == []


def test_the_filer_is_a_person_only_by_a_persons_lane():
    assert all(board_consent.filed_by_a_person(_ctx(lane)) for lane in PERSON_AUTH_TYPES)
    for lane in (SDK_KEY_AUTH_TYPE, None, "anonymous", "service"):
        assert board_consent.filed_by_a_person(_ctx(lane)) is False
    assert board_consent.filed_by_a_person(None) is False
    assert board_consent.filed_by_a_person(SimpleNamespace()) is False


def test_a_persons_assign_on_the_board_passes_who_assigned_it():
    """The board's Assign (F275) records the consent with ``by_a_person=filed_by_a_person(ctx)``."""
    tree = ast.parse((_ORCH / "api" / "board_tasks.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", None) == "consent_for_created_ticket"]
    assert calls, "the Assign no longer records its consent"
    for call in calls:
        by = {k.arg: k.value for k in call.keywords}.get("by_a_person")
        assert isinstance(by, ast.Call) and by.func.id == "filed_by_a_person"


def test_a_mission_plan_is_still_held_under_always_ask(monkeypatch):
    import core.services.approval_policy as ap

    monkeypatch.setattr(ap, "load_approval_policy", lambda db, ws: {
        "policy": ap.ALWAYS_ASK, "approval_dollar_ceiling": None, "auto_proceed_after_seconds": None})
    assert ap.evaluate_approval(None, WS, 0.0).auto_approve is False


def test_the_rule_says_what_it_holds_in_both_languages():
    from core.services.approval_policy import ALWAYS_ASK
    from modules.policy.rule_sentences import approval_policy_rule, rule_sentence
    from services.board_approval import held_reason

    rule = approval_policy_rule(ALWAYS_ASK)
    assert held_reason(ALWAYS_ASK) == "Ask before a Mission runs, or a ticket an agent or a key filed"
    assert rule_sentence(rule, "pt-BR") == (
        "Perguntar antes de uma Missão rodar, ou um ticket que um agente ou uma chave criou")
