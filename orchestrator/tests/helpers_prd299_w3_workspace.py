"""PRD-299 US-301: the rows tests/test_prd299_w3_key_reads_workspace.py reads, seeded and removed.

``seed_workspace`` gives a workspace of the test's own (``helpers_prd299.make_workspace``) what each read
answers from:

- its settings: the autonomy dial, the power mode and the reporting setting (with names stored beside the
  documented shape in the key's own workspace: an address, a note, an address as a route, an object where a
  single value goes); ``store_reporting`` stores another reporting setting in its place;
- three processed documents (one shared, one a team limits, one a person keeps), one agent, one connected
  database, one enabled plugin, one enabled skill of its own and one stored model key.

The second workspace gets the same kinds of row under other names and values, so a key that reads one of
them reads the other workspace's. ``drop_all`` removes it all, children first.
"""
from __future__ import annotations

import json
import uuid
from typing import Any, Dict, Iterable, List

from sqlalchemy import text

from tests.helpers_prd299 import drop_workspace, tool_json, tool_text

WORKSPACE_NAME = "Harbour Lights Kitchen"
OTHER_NAME = "Quayside Bakery"
ADDRESS = "https://hooks.example.test/kitchen"
THEIR_ADDRESS = "https://hooks.example.test/quayside"
NOTE = "page the night cook first"
STORED_KEY = "stored-key-value-never-read"
DATABASE_NAME = "Kitchen orders database"
THEIR_DATABASE = "Quayside orders database"
THEIR_PLUGIN = "Quayside orders"
THEIR_SKILL = "quayside-writer"
# Explicit ids for the connected databases, as the F155 test seeds its own.
DATABASE_IDS = {True: 299301, False: 299302}
TABLES = ("tool_execution_logs", "workspace_enabled_plugins", "workspace_enabled_skills", "skills",
          "database_knowledge_sources", "documents", "user_api_keys", "agents", "sdk_api_keys")

STORED_PREFS: Dict[str, Any] = {
    "enabled": True, "primary_channel": "slack", "fallback_channel": "in_app", "digest_frequency": "daily",
    "quiet_hours": {"enabled": True, "start": "21:00", "end": "07:00", "timezone": "Europe/Lisbon", "note": NOTE},
    "routes": {"approval_pending": "telegram", "task_failed": ADDRESS, "mission_done": {"to": ADDRESS}},
    "webhook_url": ADDRESS, "digest_time": {"at": "09:00", "to": ADDRESS},
}
THEIR_PREFS: Dict[str, Any] = {"primary_channel": "webhook", "webhook_url": THEIR_ADDRESS}


def _settings(mine: bool) -> Dict[str, Any]:
    if mine:
        return {"autonomy": {"level": "full"}, "power_mode": "max", "auto_reporting": STORED_PREFS}
    return {"autonomy": {"level": "standard"}, "power_mode": "light", "auto_reporting": THEIR_PREFS}


def _documents(ws: uuid.UUID, mine: bool) -> List[Any]:
    """A shared, a team-limited and a personal processed document, each with its size and chunk count."""
    from core.models import Document

    prefix = "kitchen" if mine else "quayside"
    rows = (("menu.md", "md", 100, 2, [], True), ("margins.md", "md", 1000, 5, ["finance"], True),
            ("notes.pdf", "pdf", 5000, 9, [], False))
    return [Document(workspace_id=ws, filename=f"{prefix}-{name}", original_filename=name, file_type=kind,
                     file_size=size, chunk_count=chunks, status="completed", team_access=teams, is_shared=shared)
            for name, kind, size, chunks, teams, shared in rows]


def _catalogue_rows(ws: uuid.UUID, mine: bool) -> List[Any]:
    """An enabled plugin and an enabled skill of the workspace's own, and a stored model key; the plugin first."""
    from core.models.core import Skill, UserApiKey
    from core.models.marketplace_plugins import MarketplacePlugin

    tag = uuid.uuid4().hex[:8]
    plugin = MarketplacePlugin(slug=f"prd299-w3-{tag}", name=f"{'Kitchen orders' if mine else THEIR_PLUGIN} {tag}",
                               version="1.0.0")
    skill = Skill(name=f"{'menu-writer' if mine else THEIR_SKILL}-{tag}", skill_type="technical", workspace_id=ws,
                  is_active=True)
    key = UserApiKey(workspace_id=ws, provider="openai" if mine else "anthropic",
                     encrypted_key=STORED_KEY if mine else f"{STORED_KEY}-quayside", display_name="Kitchen key",
                     is_active=True)
    return [plugin, skill, key]


def _rows_by_sql(s: Any, ws: str, mine: bool) -> None:
    """The settings, the agents (one here, two in the other workspace) and the connected database."""
    s.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
              {"w": ws, "s": json.dumps(_settings(mine))})
    for number in range(1 if mine else 2):
        s.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status) "
                       "VALUES (:n, 'custom', CAST(:w AS uuid), 'active')"), {"n": f"Cook {number}", "w": ws})
    s.execute(text("INSERT INTO database_knowledge_sources "
                   "(id, workspace_id, tenant_id, name, credential_id, dialect, is_active, created_at) "
                   "VALUES (:id, CAST(:w AS uuid), 1, :n, 1, 'postgresql', true, now())"),
              {"id": DATABASE_IDS[mine], "w": ws, "n": DATABASE_NAME if mine else THEIR_DATABASE})


def seed_workspace(new_session: Any, ws: str, *, mine: bool) -> uuid.UUID:
    """Seed ``ws`` (the key's own when ``mine``, else the other workspace); the id of its plugin, which belongs
    to the global catalogue and is removed by ``drop_all``."""
    from core.models.marketplace_plugins import WorkspaceEnabledPlugin, WorkspaceEnabledSkill

    workspace = uuid.UUID(ws)
    s = new_session()
    try:
        _rows_by_sql(s, ws, mine)
        plugin, skill, key = _catalogue_rows(workspace, mine)
        s.add_all([*_documents(workspace, mine), plugin, skill, key])
        s.flush()
        s.add_all([WorkspaceEnabledPlugin(workspace_id=workspace, plugin_id=plugin.id),
                   WorkspaceEnabledSkill(workspace_id=workspace, skill_id=skill.id)])
        s.commit()
        return plugin.id
    finally:
        s.close()


def drop_all(new_session: Any, workspaces: Iterable[str], plugin_ids: Iterable[Any]) -> None:
    """Remove each workspace and its rows, then the plugins seeded for them."""
    for ws in workspaces:
        drop_workspace(new_session, ws, TABLES)
    s = new_session.sweep()
    for plugin_id in plugin_ids:
        s.execute(text("DELETE FROM marketplace_plugins WHERE id = CAST(:id AS uuid)"), {"id": str(plugin_id)})
    s.commit()
    s.close()


def store_reporting(new_session: Any, ws: str, prefs: Dict[str, Any]) -> None:
    """Store ``prefs`` as ``ws``'s reporting setting, in place of the one ``seed_workspace`` stored."""
    s = new_session()
    try:
        s.execute(text("UPDATE workspaces SET settings = jsonb_set(settings, '{auto_reporting}', CAST(:p AS jsonb)) "
                       "WHERE id = CAST(:w AS uuid)"), {"w": ws, "p": json.dumps(prefs)})
        s.commit()
    finally:
        s.close()


def called(reply: Dict[str, Any]) -> Any:
    """A tools/call that succeeded: its answer, read as JSON."""
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


__all__ = ["ADDRESS", "DATABASE_NAME", "NOTE", "OTHER_NAME", "STORED_KEY", "THEIR_PLUGIN", "THEIR_SKILL",
           "WORKSPACE_NAME", "called", "drop_all", "seed_workspace", "store_reporting"]
