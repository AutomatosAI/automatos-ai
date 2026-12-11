"""PRD-299 wave 3 (marketplace, skills): the rows tests/test_prd299_w3_key_marketplace_writes.py and
tests/test_prd299_w3_key_skill_writes.py work with, seeded and removed.

- ``plugin``, ``listing``, ``catalogue_skill``, ``own_skill``: a Marketplace plugin, a Marketplace listing (an
  agent the Marketplace owns), a global skill and a workspace's own skill, each by plain SQL;
- ``from_the_cloud``: a mapping a Sync with Automatos Cloud would write, so the row reads as a Cloud item;
- ``switch_on``: a plugin or a skill switched on for a workspace;
- ``quiet``: no approval notice goes out and the write limit finds no Redis (CI has none);
- ``count``, ``grants``, ``grant_reasons``: what the database holds now;
- ``drop_catalogue``: every row the tests leave, children first, then the catalogue rows of no workspace.
"""
from __future__ import annotations

import json
import uuid
from typing import Any, Dict, Iterable, List, Optional

from sqlalchemy import text

from tests.helpers_prd299_agents import count
from tests.helpers_prd299_w2_playbooks import no_redis

GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
REASONS = "SELECT reason FROM approval_grants WHERE workspace_id = CAST(:w AS uuid) ORDER BY id"
WORKSPACE_TABLES = ("approval_grants", "tool_execution_logs", "workspace_enabled_plugins", "workspace_enabled_skills",
                    "skills", "agents", "sdk_api_keys")
BY_AGENT = ("agent_assigned_plugins", "agent_skills")


def quiet(monkeypatch: Any) -> None:
    """No notice goes out for an approval a test raises, and the write limit finds no Redis."""
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    no_redis(monkeypatch)


def plugin(s: Any, tag: str, suffix: str, *, approval: str = "approved", active: bool = True) -> str:
    """A Marketplace plugin named 'Kitchen <suffix> <tag>', slug 'prd299w3b-<tag>-<suffix>'; its id."""
    plugin_id = str(uuid.uuid4())
    s.execute(text(
        "INSERT INTO marketplace_plugins (id, slug, name, version, description, approval_status, is_active) "
        "VALUES (CAST(:id AS uuid), :slug, :name, '1.0.0', 'Orders for the pass.', :approval, :active)"),
        {"id": plugin_id, "slug": f"prd299w3b-{tag}-{suffix}", "name": f"Kitchen {suffix} {tag}",
         "approval": approval, "active": active})
    return plugin_id


def listing(s: Any, tag: str, suffix: str, *, approved: bool = True) -> int:
    """A Marketplace listing (an agent the Marketplace owns, no workspace), active; its id."""
    return s.execute(text(
        "INSERT INTO agents (name, agent_type, status, configuration, owner_type, is_approved, description, tags) "
        "VALUES (:n, 'custom', 'active', CAST('{}' AS json), 'marketplace', :a, 'Runs the pass.', "
        "CAST('[]' AS json)) RETURNING id"),
        {"n": f"Pass Runner {suffix} {tag}", "a": approved}).scalar()


def catalogue_skill(s: Any, name: str, *, active: bool = True, package: Optional[str] = None) -> int:
    """A global (Marketplace) skill; its id."""
    return s.execute(text(
        "INSERT INTO skills (name, skill_type, workspace_id, is_active, description, prompt_template, package_slug) "
        "VALUES (:n, 'cognitive', NULL, :a, :n, 'Plate from the left.', :p) RETURNING id"),
        {"n": name, "a": active, "p": package}).scalar()


def own_skill(s: Any, ws: str, name: str, *, body: str = "Greet each table.", tools: Optional[list] = None) -> int:
    """A skill of ``ws``'s own, active, with ``tools`` in its tools_schema when given; its id."""
    return s.execute(text(
        "INSERT INTO skills (name, skill_type, workspace_id, is_active, description, prompt_template, tools_schema) "
        "VALUES (:n, 'cognitive', CAST(:w AS uuid), true, :n, :b, CAST(:t AS jsonb)) RETURNING id"),
        {"n": name, "w": ws, "b": body, "t": json.dumps({"tools": tools}) if tools else None}).scalar()


def from_the_cloud(s: Any, *, plugin_id: Optional[str] = None, agent_id: Optional[int] = None) -> None:
    """The mapping a Sync with Automatos Cloud writes for a plugin or a listing."""
    kind, column, value = ("plugin", "plugin_id", plugin_id) if plugin_id else ("agent", "agent_id", agent_id)
    cast = "CAST(:v AS uuid)" if kind == "plugin" else ":v"
    s.execute(text(
        f"INSERT INTO marketplace_cloud_items (item_type, external_id, version, revision, {column}) "  # noqa: S608
        f"VALUES (:k, :x, '1.0.0', :r, {cast})"),
        {"k": kind, "x": uuid.uuid4().hex, "r": uuid.uuid4().hex, "v": value})


def switch_on(s: Any, ws: str, *, plugin_id: Optional[str] = None, skill_id: Optional[int] = None) -> None:
    """``ws`` switches on the plugin or the skill."""
    if plugin_id:
        s.execute(text("INSERT INTO workspace_enabled_plugins (workspace_id, plugin_id) "
                       "VALUES (CAST(:w AS uuid), CAST(:p AS uuid))"), {"w": ws, "p": plugin_id})
    if skill_id:
        s.execute(text("INSERT INTO workspace_enabled_skills (workspace_id, skill_id) VALUES (CAST(:w AS uuid), :s)"),
                  {"w": ws, "s": skill_id})


def grants(new_session: Any, ws: str) -> int:
    """How many approvals ``ws`` holds."""
    return count(new_session, GRANTS, w=ws)


def grant_reasons(new_session: Any, ws: str) -> List[str]:
    """What each of ``ws``'s approvals says it asks, oldest first."""
    s = new_session()
    try:
        return [row[0] for row in s.execute(text(REASONS), {"w": ws}).all()]
    finally:
        s.close()


def drop_catalogue(new_session: Any, workspaces: Iterable[str], tag: str) -> None:
    """Every row the tests leave in ``workspaces`` (children first), the workspaces, then the catalogue rows of no
    workspace whose names or slugs carry ``tag``."""
    s = new_session.sweep()
    for ws in workspaces:
        for table in BY_AGENT:
            s.execute(text(f"DELETE FROM {table} WHERE agent_id IN "  # noqa: S608
                           "(SELECT id FROM agents WHERE workspace_id = CAST(:w AS uuid))"), {"w": ws})
        s.execute(text("DELETE FROM skill_files WHERE skill_id IN "
                       "(SELECT id FROM skills WHERE workspace_id = CAST(:w AS uuid))"), {"w": ws})
        for table in WORKSPACE_TABLES:
            s.execute(text(f"DELETE FROM {table} WHERE workspace_id = CAST(:w AS uuid)"), {"w": ws})  # noqa: S608
        s.execute(text("DELETE FROM workspaces WHERE id = CAST(:w AS uuid)"), {"w": ws})
    like: Dict[str, str] = {"t": f"%{tag}%"}
    s.execute(text("DELETE FROM agent_skills WHERE skill_id IN (SELECT id FROM skills WHERE workspace_id IS NULL "
                   "AND name LIKE :t)"), like)
    s.execute(text("DELETE FROM skills WHERE workspace_id IS NULL AND name LIKE :t"), like)
    s.execute(text("DELETE FROM agents WHERE workspace_id IS NULL AND owner_type = 'marketplace' AND name LIKE :t"),
              like)
    s.execute(text("DELETE FROM marketplace_plugins WHERE slug LIKE :t"), like)
    s.commit()
    s.close()


__all__ = ["catalogue_skill", "drop_catalogue", "from_the_cloud", "grant_reasons", "grants", "listing", "own_skill",
           "plugin", "quiet", "switch_on"]
