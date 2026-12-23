"""PRD-315 2.5: the Missions list says who started each Mission by name (``created_by_name``), never by an id.

* A person active in the workspace reads by their name, else their username, from their sign-in id or their email.
* One who left the workspace, or whose account is gone, reads "Former member".
* An agent reads by its name; a number no agent of this workspace has reads "Deleted agent", another workspace's
  agent included.
* A server key and the platform's own work read as plain words.
* A name that cannot be read leaves the list whole, with no name and no id in its place.

Real Postgres, inside the suite's rolled-back transaction; not run locally, CI is the first run.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import OperationalError

from config import config
from core.models.orchestration import OrchestrationRun
from services.mission_owner_names import DELETED_AGENT, FORMER_MEMBER, owner_names, with_owner_names
from tests.helpers_prd289_rooms import agent, person

NO_SUCH_AGENT = "2000000000"


@pytest.fixture
def crew(db_session, seed_workspace, monkeypatch):
    """A workspace with two people, one who left it, one agent; and another workspace's agent. Many people may
    share a workspace (CI runs the one-person edition)."""
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    ws, other = uuid.UUID(seed_workspace()), uuid.UUID(seed_workspace())
    return NS(db=db_session, ws=ws, ada=person(db_session, ws, "owner", name="Ada Pine"),
              bo=person(db_session, ws, "editor"), left=person(db_session, ws, "editor", active=False, name="Cy Left"),
              scout=agent(db_session, ws, "Scout"), theirs=agent(db_session, other, "Elsewhere"))


def _name(crew, created_by) -> str:
    return owner_names(crew.db, crew.ws, [created_by])[str(created_by)]


def test_a_person_reads_by_name_from_their_sign_in_id_or_their_email(crew):
    assert _name(crew, crew.ada.clerk_id) == "Ada Pine"
    assert _name(crew, crew.ada.email) == "Ada Pine"


def test_a_person_with_no_name_reads_by_username(crew):
    name = _name(crew, crew.bo.clerk_id)

    assert name.startswith("prd289-rooms-") and "user_" not in name


@pytest.mark.parametrize("who", ["user_that_was_deleted", "nobody@example.invalid"])
def test_an_account_that_is_gone_is_a_former_member(crew, who):
    assert _name(crew, who) == FORMER_MEMBER


def test_a_person_who_left_the_workspace_is_a_former_member(crew):
    assert _name(crew, crew.left.clerk_id) == FORMER_MEMBER


def test_an_agent_reads_by_name_and_a_missing_or_foreign_one_is_a_deleted_agent(crew):
    assert _name(crew, crew.scout) == "Scout"
    assert _name(crew, NO_SUCH_AGENT) == DELETED_AGENT
    assert _name(crew, crew.theirs) == DELETED_AGENT


@pytest.mark.parametrize("created_by, said", [
    ("sdk:5f1c0f6e-0000-4000-8000-000000000000", "Server key"), ("api_key", "Server key"), ("agent", "An agent"),
    ("coordinator", "Auto"), ("system", "Auto"), ("unknown", "Not recorded"),
])
def test_what_no_person_started_reads_as_plain_words(crew, created_by, said):
    assert _name(crew, created_by) == said


def test_the_missions_list_carries_the_names_beside_the_ids(crew):
    from api.missions import list_missions

    for created_by in (crew.ada.clerk_id, str(crew.scout), "user_that_was_deleted"):
        crew.db.add(OrchestrationRun(workspace_id=crew.ws, goal="Plan the menu", state="completed",
                                     created_by=created_by, config={}, plan={"tasks": []}))
    crew.db.flush()

    rows = list_missions(state=None, limit=20, offset=0, ctx=NS(workspace_id=crew.ws), db=crew.db)["missions"]

    assert {row["created_by"]: row["created_by_name"] for row in rows} == {
        crew.ada.clerk_id: "Ada Pine", str(crew.scout): "Scout", "user_that_was_deleted": FORMER_MEMBER}


def test_a_name_that_cannot_be_read_leaves_the_list_whole():
    db = MagicMock()
    db.query.side_effect = OperationalError("SELECT", {}, Exception("connection lost"))
    rows = [{"id": "m1", "created_by": "7"}]

    assert with_owner_names(db, uuid.uuid4(), rows) == [{"id": "m1", "created_by": "7", "created_by_name": None}]
    assert rows == [{"id": "m1", "created_by": "7"}]
