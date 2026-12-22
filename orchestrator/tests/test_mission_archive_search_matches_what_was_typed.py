"""The archived Missions' search (``GET /api/missions/archive?search=``, ``platform_list_archived_missions``)
matches what was typed.

The search went into ILIKE as it came, so ``%`` or ``_`` matched every goal in the workspace's archive. It is now
matched literally (``modules.socials.text_search.escape_like``): a ``%`` finds only the goals that hold one.
"""
from __future__ import annotations

import json
import uuid
from uuid import UUID

import pytest
from sqlalchemy import text

PRICES = "Raise the coffee prices by 10%"
BAKERY = "Open the bakery in Cascais"
STOCK = "Count the stock_2 shelf"


@pytest.fixture
def archive(db_session, seed_workspace):
    ws = seed_workspace()
    for goal in (PRICES, BAKERY, STOCK):
        db_session.execute(text(
            "INSERT INTO orchestration_archive (id, original_run_id, goal, state, workspace_id, created_by, "
            "created_at, completed_at, archive_data, archived_at) VALUES (CAST(:id AS uuid), CAST(:run AS uuid), "
            ":goal, 'completed', CAST(:w AS uuid), 'owner', now(), now(), CAST(:data AS jsonb), now())"),
            {"id": str(uuid.uuid4()), "run": str(uuid.uuid4()), "goal": goal, "w": ws,
             "data": json.dumps({"run": {"goal": goal}, "tasks": []})})
    db_session.flush()
    return db_session, UUID(ws)


def _goals(archive, search):
    from services.mission_archive_reads import list_archived

    db, ws = archive
    found = list_archived(db, ws, search, None, 20, 0)
    return sorted(row["goal"] for row in found["archives"]), found["total"]


@pytest.mark.parametrize("search, goals", [
    ("%", [PRICES]),                       # before: all three
    ("_", [STOCK]),                        # before: all three
    ("10%", [PRICES]),
    ("BAKERY", [BAKERY]),                  # still regardless of case
])
def test_the_search_matches_the_text_as_typed(archive, search, goals):
    assert _goals(archive, search) == (goals, len(goals))
