"""PRD-299 wave 3 (US-301): shared helpers for the tests of what a server key reads of the catalogue's
marketplace, skills, channels and Shopify categories over POST /api/v1/mcp.

They sit beside tests/helpers_prd299.py (the route, real keys) and add only what these files seed:

- ``set_settings``: a workspace's settings, as a store's install path and the catalog sync write them;
- ``sweep``: one sweep that removes each test workspace's rows (children first), the workspaces, and the
  catalogue rows a test seeded that belong to no workspace (a marketplace skill, plugin or package).
"""
from __future__ import annotations

import json
from typing import Any, Dict, Iterable, Mapping, Tuple

from sqlalchemy import text
from tests.helpers_audit_rows import remove_audit_rows

Statement = Tuple[str, Mapping[str, Any]]


def set_settings(new_session: Any, ws: str, settings: Dict[str, Any]) -> None:
    """Replace the workspace's settings with ``settings``, committed."""
    s = new_session()
    s.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:id AS uuid)"),
              {"s": json.dumps(settings), "id": ws})
    s.commit()
    s.close()


def sweep(new_session: Any, workspaces: Iterable[str], tables: Iterable[str],
          statements: Iterable[Statement] = ()) -> None:
    """In one committed sweep: each of ``workspaces``' rows in ``tables`` (children first), the workspaces,
    then ``statements`` (the seeded rows of no workspace)."""
    s = new_session.sweep()
    for ws in workspaces:
        remove_audit_rows(s, "workspace_id = CAST(:id AS uuid)", id=ws)
        for table in tables:
            s.execute(text(f"DELETE FROM {table} WHERE workspace_id = CAST(:id AS uuid)"), {"id": ws})  # noqa: S608
        s.execute(text("DELETE FROM workspaces WHERE id = CAST(:id AS uuid)"), {"id": ws})
    for statement, params in statements:
        s.execute(text(statement), dict(params))
    s.commit()
    s.close()


__all__ = ["set_settings", "sweep"]
