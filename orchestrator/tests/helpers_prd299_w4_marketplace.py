"""PRD-299 wave 4 (marketplace-a): the rows the tests of the Marketplace's listings, submissions, packages,
plugins, categories, Cloud updates and skills browse work with, seeded and removed.

Each seeded row of no workspace carries the test's ``tag`` in its name or slug, so ``sweep`` removes exactly what a
test made:

- ``person``: a users row (its email carries the tag);
- ``agent_listing`` / ``playbook_listing``: a Marketplace listing (an agent, a Playbook) with its dates set;
- ``sweep``: the tagged catalogue rows, then each workspace's rows (children first), the workspaces, the tagged
  plugins, packages and widgets, and the people;
- ``widget_tables``: the widget Marketplace's three tables, made from their models when the test database has none.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, Optional

from sqlalchemy import text

WORKSPACE_TABLES = ("approval_grants", "tool_execution_logs", "workspace_enabled_plugins", "workspace_enabled_skills",
                    "skills", "agents", "sdk_api_keys")
NOW = datetime(2026, 12, 11, 9, 0, tzinfo=timezone.utc).replace(tzinfo=None)


def person(s: Any, tag: str, name: str) -> int:
    """A person; their id. Their email is ``<name>-<tag>@example.invalid``."""
    handle = f"{name.lower().replace(' ', '-')}-{tag}"
    return s.execute(text(
        "INSERT INTO users (username, email, name, is_active, clerk_user_id) VALUES (:u, :e, :n, true, :c) "
        "RETURNING id"), {"u": handle, "e": f"{handle}@example.invalid", "n": name, "c": f"user_{handle}"}).scalar()


def agent_listing(s: Any, tag: str, suffix: str, *, approved: bool = True, featured: bool = False, installs: int = 0,
                  creator: Optional[int] = None, configuration: Optional[Dict[str, Any]] = None,
                  category: Optional[str] = None, age_days: int = 0, cloned_from: Optional[int] = None) -> int:
    """A Marketplace agent listing named 'Concierge <suffix> <tag>'; its id."""
    stamp = NOW - timedelta(days=age_days)
    return s.execute(text(
        "INSERT INTO agents (name, agent_type, status, configuration, model_config, owner_type, owner_id, "
        "is_approved, is_featured, install_count, original_creator_id, description, tags, marketplace_category, "
        "version, cloned_from_id, created_at, updated_at) VALUES (:n, 'custom', 'active', CAST(:c AS json), "
        "CAST('{}' AS json), 'marketplace', 'marketplace', :a, :f, :i, :o, 'Greets the guests.', "
        "CAST('[\"front-desk\"]' AS json), :cat, '1.0.0', :src, :t, :t) RETURNING id"),
        {"n": f"Concierge {suffix} {tag}", "c": json.dumps(configuration or {}), "a": approved, "f": featured,
         "i": installs, "o": creator, "cat": category, "src": cloned_from, "t": stamp}).scalar()


def playbook_listing(s: Any, tag: str, suffix: str, *, approved: bool = True, installs: int = 0,
                     creator: Optional[int] = None, age_days: int = 0) -> int:
    """A Marketplace Playbook listing named 'Check-in <suffix> <tag>'; its id."""
    stamp = NOW - timedelta(days=age_days)
    steps = [{"step_number": 1, "prompt_template": "Check the bookings."}]
    return s.execute(text(
        "INSERT INTO workflow_recipes (template_id, name, description, owner_type, owner_id, is_approved, "
        "is_featured, install_count, created_by, tags, template_definition, steps, version, original_creator_id, "
        "required_tools, created_at, updated_at) VALUES (:tid, :n, 'Checks the guests in.', 'marketplace', "
        "'marketplace', :a, false, :i, 'marketplace', CAST('[]' AS jsonb), CAST(:d AS jsonb), CAST(:st AS jsonb), "
        "'1.0', :o, CAST('[\"calendar\"]' AS jsonb), :t, :t) RETURNING id"),
        {"tid": f"prd299w4-{tag}-{suffix}", "n": f"Check-in {suffix} {tag}", "a": approved, "i": installs,
         "d": json.dumps({"steps": steps}), "st": json.dumps(steps), "o": creator, "t": stamp}).scalar()


def _catalogue_rows(s: Any, like: Dict[str, str]) -> None:
    listings = ("SELECT id FROM agents WHERE workspace_id IS NULL AND owner_type = 'marketplace' "
                "AND name LIKE :t")
    for table in ("agent_tool_assignments", "agent_skills"):
        s.execute(text(f"DELETE FROM {table} WHERE agent_id IN ({listings})"), like)  # noqa: S608
    s.execute(text(f"DELETE FROM marketplace_cloud_items WHERE agent_id IN ({listings})"), like)  # noqa: S608
    s.execute(text("DELETE FROM agents WHERE workspace_id IS NULL AND owner_type = 'marketplace' AND name LIKE :t"),
              like)
    s.execute(text("DELETE FROM workflow_recipes WHERE owner_type = 'marketplace' AND name LIKE :t"), like)
    s.execute(text("DELETE FROM skill_files WHERE skill_id IN (SELECT id FROM skills WHERE workspace_id IS NULL "
                   "AND name LIKE :t)"), like)
    s.execute(text("DELETE FROM skills WHERE workspace_id IS NULL AND name LIKE :t"), like)


def sweep(new_session: Any, workspaces: Iterable[str], tag: str) -> None:
    """The catalogue rows of no workspace whose names or slugs carry ``tag``, every row the tests leave in
    ``workspaces`` (children first), the workspaces, and the people whose emails carry ``tag``."""
    s = new_session.sweep()
    like = {"t": f"%{tag}%"}
    _catalogue_rows(s, like)  # first: a listing may name a workspace agent it was copied from
    for ws in workspaces:
        for table in ("agent_tool_assignments", "agent_skills"):
            s.execute(text(f"DELETE FROM {table} WHERE agent_id IN "  # noqa: S608
                           "(SELECT id FROM agents WHERE workspace_id = CAST(:w AS uuid))"), {"w": ws})
        for table in WORKSPACE_TABLES:
            s.execute(text(f"DELETE FROM {table} WHERE workspace_id = CAST(:w AS uuid)"), {"w": ws})  # noqa: S608
        s.execute(text("DELETE FROM workspaces WHERE id = CAST(:w AS uuid)"), {"w": ws})
    s.execute(text("DELETE FROM marketplace_plugins WHERE slug LIKE :t"), like)
    s.execute(text("DELETE FROM plugin_categories WHERE slug LIKE :t"), like)
    s.execute(text("DELETE FROM marketplace_widgets WHERE name LIKE :t"), like)
    s.execute(text("DELETE FROM marketplace_packages WHERE slug LIKE :t"), like)
    s.execute(text("DELETE FROM users WHERE email LIKE :t"), like)
    s.commit()
    s.close()


def widget_tables(engine: Any) -> None:
    """The widget Marketplace's tables, made from their models where the test database lacks them: the test
    database is built by ``create_all`` over ``core.models``, which does not import these three models (an install's
    migrations make the tables). The three are imported together so their relationships resolve."""
    from core.models.marketplace_widget import MarketplaceWidget
    from core.models.widget_installation import WidgetInstallation
    from core.models.widget_review import WidgetReview

    for model in (MarketplaceWidget, WidgetInstallation, WidgetReview):
        model.__table__.create(engine, checkfirst=True)


def new_tag() -> str:
    """A tag no other test's rows carry."""
    return uuid.uuid4().hex[:10]


__all__ = ["NOW", "agent_listing", "new_tag", "person", "playbook_listing", "sweep", "widget_tables"]
