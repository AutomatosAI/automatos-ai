"""PRD-289 Wave 1 (§5.6, US-106): with the policy plane on, the full-autonomy dial skips no card in a room.

``PolicyGate.check()`` reads the workspace's autonomy dial at two places: the admin gate (full autonomy runs the
call as an admin) and the act-vs-ask routing (full autonomy acts without asking). In a room's turn neither
shortcut applies: an app action raises its card, which goes to the asker, and an admin-only action is judged on
the asker. On any other turn, the dial works as before.

The gate's database reads (the registry, the dial, the policy document, the budget, the asker's role) are
replaced with fixed answers, as ``tests/test_prd174_policy_gate.py`` does.
"""
from __future__ import annotations

import pytest

from core.security.room_turn import RoomTurn, room_turn
from modules.policy import gate as gate_mod
from modules.policy import policy_document as pd
from modules.policy.gate import PolicyGate, ToolCall
from modules.policy.types import Decision

ROOM = RoomTurn(room_id="5d1c2f9e-0000-4000-8000-000000000009", workspace_id="ws-1", asker_id=9, agent_id=42)
APP_SEND = "GMAIL_SEND_EMAIL"
ADMIN_ONLY = "platform_prd289_admin_only"


class _ActionDef:
    """The fields of an ActionDefinition the gate reads."""

    def __init__(self, admin_only=False):
        self.permission_level = "write"
        self.admin_only = admin_only
        self.super_admin_only = False
        self.requires_confirmation = False


@pytest.fixture
def gate(monkeypatch):
    """A gate on a workspace dialled to full autonomy, whose asker is not a workspace admin."""
    import core.security.driving_user as driving_user
    from modules.policy.budget import BudgetDecision

    g = PolicyGate(db="fake-db")
    monkeypatch.setattr(g, "_lookup_action", lambda name: {ADMIN_ONLY: _ActionDef(admin_only=True)}.get(name))
    monkeypatch.setattr(g, "_full_autonomy", lambda ws: True)
    monkeypatch.setattr(gate_mod._policy_doc, "load_policy_document",
                        lambda db, ws: pd.PolicyDocument(pd.BALANCED, False, {}))
    monkeypatch.setattr(gate_mod._budget, "check_budget", lambda db, ws, **kw: BudgetDecision(True, "test budget"))
    monkeypatch.setattr(driving_user, "driver_is_workspace_admin", lambda db, ws, ctx: False)
    return g


def _check(gate, name, *, is_composio=None, mark=None):
    call = ToolCall(tool_name=name, parameters={}, workspace_id="ws-1", caller_context={"driving_user_id": 9},
                    is_composio=is_composio)
    with room_turn(mark):
        return gate.check(call)


def test_an_app_action_raises_its_card_in_a_room_on_full_autonomy(gate):
    in_a_room = _check(gate, APP_SEND, is_composio=True, mark=ROOM)

    assert in_a_room.decision is Decision.ASK and in_a_room.error.code == "approval_required"


def test_an_app_action_on_full_autonomy_outside_a_room_acts_without_asking(gate):
    assert _check(gate, APP_SEND, is_composio=True).decision is Decision.ALLOW


def test_an_admin_only_action_in_a_room_is_judged_on_the_asker_on_full_autonomy(gate):
    in_a_room = _check(gate, ADMIN_ONLY, mark=ROOM)

    assert in_a_room.decision is Decision.DENY and in_a_room.error.code == "admin_required"


def test_an_admin_only_action_on_full_autonomy_outside_a_room_runs_as_admin(gate):
    assert _check(gate, ADMIN_ONLY).decision is Decision.ALLOW
