"""The memory tool's files are found by their exact path, and it says what it really did.

A file used to be found by searching for words like its path, so an edit could change another file, and a
delete that removed nothing answered "Deleted". The real backend, service and store run over an in-memory
Qdrant; nothing real is dialled.
"""
from __future__ import annotations

import asyncio
import uuid

import pytest

from core.security.end_user_turn import EndUser, end_user_turn
from evals.memory_pipeline import offline_service
from modules.memory.memory_tool import DurableMemoryStoreBackend, MemoryToolBackend

WS = str(uuid.uuid4())
VISITOR, OTHER_VISITOR = EndUser(WS, "visitor-1"), EndUser(WS, "visitor-2")


@pytest.fixture
def service():
    return offline_service()


@pytest.fixture
def run(service):
    """Runs one command of the tool; returns the answer the model reads."""
    tool = MemoryToolBackend(DurableMemoryStoreBackend(service), workspace_id=WS)

    def _run(command, **arguments):
        return asyncio.run(tool.handle({"command": command, **arguments}))
    return _run


def _points(service) -> list:
    return [payload["content"] for _, payload in service._durable._client.points.values()]


def test_a_file_is_read_edited_and_deleted_by_its_path(run, service):
    run("create", path="notes/launch.md", file_text="Launch on Thursday")
    run("create", path="notes/launch-old.md", file_text="Launch on Thursday, notes")
    assert run("str_replace", path="notes/launch.md", old_str="Thursday", new_str="Friday").startswith("Edited")
    assert run("insert", path="notes/launch.md", insert_line=1, insert_text="Ask Sam").startswith("Inserted")
    assert run("view", path="notes/launch.md") == "Launch on Friday\nAsk Sam"
    assert run("view", path="notes/launch-old.md") == "Launch on Thursday, notes"
    assert len(_points(service)) == 2  # the older texts are gone
    assert run("delete", path="notes/launch.md") == "Deleted /memories/notes/launch.md"
    assert run("view", path="notes/launch.md") == "(empty: /memories/notes/launch.md)"
    assert _points(service) == ["Launch on Thursday, notes"]


def test_two_files_with_the_same_text_stay_two_files(run):
    run("create", path="a.md", file_text="the same words")
    run("create", path="b.md", file_text="the same words")
    assert run("view") == "/memories/a.md\n/memories/b.md"
    run("delete", path="a.md")
    assert run("view", path="b.md") == "the same words"


def test_the_hourly_clean_up_never_merges_or_replaces_a_file(run, service):
    same = "The launch party is at the harbour and everyone on the team is invited"
    files = {"a.md": same, "b.md": same, "plan.md": "The launch is on Thursday",
             "plan-b.md": "The launch is on Friday"}
    for path, words in files.items():
        run("create", path=path, file_text=words)
    for lead in ("", "As noted: "):  # two facts that read alike: the clean-up does run, and folds these
        asyncio.run(service.store_long_term(WS, f"{lead}{same}, says the office"))

    done = asyncio.run(service.run_sleep_time_consolidation(workspace_id=WS))

    assert done["merged"] == 1 and done["errors"] == 0
    assert {path: run("view", path=path) for path in files} == files


def test_writing_the_same_text_again_keeps_the_file(run):
    run("create", path="a.md", file_text="once")
    assert run("create", path="a.md", file_text="once").startswith("Created")
    assert run("view", path="a.md") == "once"


def test_deleting_a_file_that_is_not_there_never_says_deleted(run):
    assert run("delete", path="gone.md").startswith("Error: there is no memory file at /memories/gone.md")


def test_a_delete_the_store_did_not_make_never_says_deleted(run, service, monkeypatch):
    run("create", path="a.md", file_text="kept")

    async def refused(**_kwargs):
        raise ConnectionError("the store did not answer")

    monkeypatch.setattr(service._durable._client, "delete", refused)
    assert run("delete", path="a.md") == "Error: /memories/a.md was not deleted"


def test_an_edit_that_was_not_saved_keeps_the_old_text_and_says_so(run, service, monkeypatch):
    run("create", path="a.md", file_text="the old text")

    async def refused(**_kwargs):
        raise ConnectionError("the store did not answer")

    monkeypatch.setattr(service._durable._client, "upsert", refused)
    assert run("create", path="a.md", file_text="the new text").startswith("Error: /memories/a.md was not saved")
    assert run("view", path="a.md") == "the old text"


def test_a_rename_moves_the_file(run):
    run("create", path="a.md", file_text="moved")
    assert run("rename", old_path="a.md", new_path="b.md") == "Renamed /memories/a.md -> /memories/b.md"
    assert run("view") == "/memories/b.md" and run("view", path="b.md") == "moved"


def test_renaming_a_file_that_is_not_there_creates_nothing(run, service):
    assert run("rename", old_path="gone.md", new_path="b.md").startswith("Error: there is no memory file")
    assert _points(service) == []


def test_renaming_a_file_to_its_own_name_keeps_it(run):
    run("create", path="a.md", file_text="here")
    run("rename", old_path="a.md", new_path="/memories/a.md")
    assert run("view", path="a.md") == "here"


def test_a_folder_lists_its_files_and_not_its_neighbours(run):
    for path in ("plans/a.md", "plans/b.md", "plans-old/c.md"):
        run("create", path=path, file_text=path)
    assert run("view", path="plans") == "/memories/plans/a.md\n/memories/plans/b.md"


def test_a_memory_that_is_no_file_is_not_listed(run, service):
    asyncio.run(service.store_long_term(WS, "a fact about /memories/a.md"))
    assert run("view") == "(empty: /memories)"


def test_an_end_users_files_are_theirs_alone_and_the_workspaces_are_read_only(run, monkeypatch):
    async def consented(_end_user):
        return True

    monkeypatch.setattr("core.security.end_user_turn._consented", consented)
    run("create", path="shared.md", file_text="the workspace's")
    with end_user_turn(VISITOR):
        run("create", path="mine.md", file_text="the visitor's")
        assert run("view") == "/memories/mine.md\n/memories/shared.md"
        assert run("view", path="shared.md") == "the workspace's"
        assert run("delete", path="shared.md").startswith("Error:")
        run("create", path="shared.md", file_text="changed by the visitor")
        assert run("view", path="shared.md") == "changed by the visitor"
    with end_user_turn(OTHER_VISITOR):
        assert run("view") == "/memories/shared.md"
        assert run("view", path="shared.md") == "the workspace's"
    assert run("view") == "/memories/shared.md" and run("view", path="shared.md") == "the workspace's"
