"""PRD-299 Wave 4 (socials-a): what the tests of the Socials plan actions share.

A test file using these defines a module-scoped ``engine`` fixture (conftest's ``new_session`` binds to it), as
tests/helpers_prd299.py describes. The Socials switches are the real ones; only the platform's master switch (a
system setting) and the approvers' notice are stood in for (``switch_on``), as tests/test_prd299_w3_key_social_writes.py
does.

- ``socials_workspace``: a workspace with Socials on (or off);
- ``seed_plan``: a person's active plan that posts text to LinkedIn at 09:00 every day this week;
- ``seed_topic``: a topic in a plan's bank, recorded as someone's;
- ``count``, ``grant_reasons``, ``plan_row``, ``topic_row``: what a test reads back;
- ``run``, ``done``, ``refused``, ``waits``: a key's call through POST /api/v1/mcp, and what it answered.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import text

from tests.helpers_prd299 import call_tool, make_workspace, tool_json, tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

TABLES = ("approval_grants", "tool_execution_logs", "recipe_executions", "workflow_recipes", "social_topics",
          "social_posts", "social_campaigns", "sdk_api_keys")
SOCIALS_ON = {"socials": {"enabled": True}}
SOCIALS_OFF = {"socials": {"enabled": False}}
PERSON = "user_planner01"
PERSON_EMAIL = "planner@example.com"
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
REASONS = "SELECT reason FROM approval_grants WHERE workspace_id = CAST(:w AS uuid) ORDER BY id"
PLANS = "SELECT count(*) FROM social_campaigns WHERE workspace_id = CAST(:w AS uuid)"
TOPICS = "SELECT count(*) FROM social_topics WHERE workspace_id = CAST(:w AS uuid)"
SOURCE = {"kind": "web", "ref": "https://example.com/opening", "label": "Opening page"}


def switch_on(monkeypatch: Any) -> None:
    """The platform's master switch on, no notice for an approval or a post, and no Redis (CI has none)."""
    import modules.socials.notify as notify
    import modules.socials.settings as socials_settings

    monkeypatch.setattr(socials_settings, "read_system_setting", lambda category, key: "true")
    monkeypatch.setattr(notify, "notify_approval_pending", lambda workspace, post_id, title: None)
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    no_redis(monkeypatch)


def socials_workspace(new_session: Any, name: str, settings: Optional[Dict[str, Any]] = None) -> str:
    ws = make_workspace(new_session, name)
    s = new_session()
    s.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
              {"s": json.dumps(settings if settings is not None else SOCIALS_ON), "w": ws})
    s.commit()
    s.close()
    return ws


def seed_plan(s: Any, ws: str, name: str, **over: Any) -> str:
    """A person's active plan that posts text to LinkedIn at 09:00 every day this week; its id."""
    from core.models.socials import SocialCampaign
    from modules.socials import campaigns, plans

    today = datetime.now(timezone.utc).date()
    cadence = plans.validate_cadence([{"channels": ["linkedin"], "format": "text", "days": list(plans.WEEKDAYS),
                                       "time": "09:00"}], {})
    fields = dict(
        workspace_id=UUID(ws), created_by=PERSON, name=name, kind=plans.PLAN, status=plans.ACTIVE,
        approval_mode=campaigns.PER_POST, approved_hash_set=[], goal="Fill the opening week.",
        audience="Coffee drinkers in town.", starts_on=today, ends_on=today + timedelta(days=6), timezone="UTC",
        cadence=cadence, sources=plans.validate_sources(None), make=plans.validate_make(plans.NEW_PLAN_MAKE),
        research=plans.validate_research(None), late_policy=plans.SKIP, slot_overrides={},
    )
    plan = SocialCampaign(**{**fields, **over})
    s.add(plan)
    s.flush()
    return str(plan.id)


def seed_topic(s: Any, ws: str, plan_id: str, title: str, created_by: str, *, used: bool = False) -> str:
    """A topic of the plan's bank, recorded as ``created_by``'s (used now when ``used``); its id."""
    from core.models.socials import SocialTopic

    now = datetime.now(timezone.utc)
    topic = SocialTopic(workspace_id=UUID(ws), campaign_id=UUID(plan_id), title=title, angle="Why it matters.",
                        facts=[{"text": "We rest each roast for a week.", "source": dict(SOURCE)}], formats=[],
                        origin="person" if created_by == PERSON else "research", created_by=created_by,
                        created_at=now, used_at=now if used else None)
    s.add(topic)
    s.flush()
    return str(topic.id)


def count(new_session: Any, sql: str, ws: str) -> int:
    s = new_session()
    try:
        return int(s.execute(text(sql), {"w": ws}).scalar() or 0)
    finally:
        s.close()


def grant_reasons(new_session: Any, ws: str) -> List[str]:
    """What each of ``ws``'s approvals says it asks, oldest first."""
    s = new_session()
    try:
        return [row[0] for row in s.execute(text(REASONS), {"w": ws}).all()]
    finally:
        s.close()


def plan_row(new_session: Any, plan_id: str) -> Optional[Dict[str, Any]]:
    from core.models.socials import SocialCampaign

    s = new_session()
    try:
        plan = s.get(SocialCampaign, UUID(plan_id))
        return plan.to_dict() if plan is not None else None
    finally:
        s.close()


def topic_row(new_session: Any, topic_id: str) -> Optional[Dict[str, Any]]:
    from core.models.socials import SocialTopic

    s = new_session()
    try:
        topic = s.get(SocialTopic, UUID(topic_id))
        return topic.to_dict() if topic is not None else None
    finally:
        s.close()


def run(client: Any, key: str, action: str, params: Dict[str, Any]) -> Dict[str, Any]:
    return call_tool(client, key, "run_action", {"action": action, "params": params})


def done(client: Any, key: str, action: str, params: Dict[str, Any]) -> Dict[str, Any]:
    reply = run(client, key, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def refused(client: Any, key: str, action: str, params: Dict[str, Any]) -> str:
    reply = run(client, key, action, params)
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


def waits(client: Any, key: str, action: str, params: Dict[str, Any]) -> Dict[str, Any]:
    answer = done(client, key, action, params)
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", action)
    return answer


__all__ = ["GRANTS", "PERSON", "PERSON_EMAIL", "PLANS", "SOCIALS_OFF", "SOCIALS_ON", "SOURCE", "TABLES", "TOPICS",
           "count", "done", "grant_reasons", "plan_row", "refused", "run", "seed_plan", "seed_topic",
           "socials_workspace", "switch_on", "topic_row", "waits"]
