"""PRD-299 Wave 4 (socials-b): a server key fills a post's photo spot with a Library picture, and asks a person to
delete a post.

Through POST /api/v1/mcp, with real keys (modules/tools/discovery/handlers_social_post_tools.py,
social_post_tool_key_rules.py, services/socials_library_photo.py, services/socials_post_delete.py):

- platform_set_social_post_photo puts a picture from the workspace's Deliverables in a photo spot of a draft's
  template: the picture is copied under the post's prefix and recorded as the spot's file, and the post's status and
  hash stay. A key that does not read Deliverables is refused by name; a post a person holds (approved) is refused
  with a sentence; a file that is not the workspace's, and a spot the template does not have, are refused; nothing is
  copied then. An agent may fill the spot of an approved post, as the route allows, and the approval stands;
- platform_delete_social_post on a key's turn waits for a person: one approval whose card names the post, and the
  post is still there. A post that went out, one rendering, and another workspace's are refused before anybody is
  asked. On the run after the yes (the handler on the key's turn) the post is deleted and its publish job removed. A
  call a person drives is held to the route's permission (documents:delete): the executor hands the handler the
  person a chat's turn is made for, never a driver the model wrote;
- a key without socials:write is refused each.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.socials import media_store, media_urls, slot_photos
from modules.tools.discovery import handlers_social_post_tools as tools
from modules.tools.discovery.social_key_writes import NOT_EDITABLE
from modules.tools.discovery.social_post_ref import NOT_FOUND
from modules.tools.discovery.social_post_tool_key_rules import CARD_LABEL, NO_DELIVERABLES
from services.socials_library_photo import NOT_IN_LIBRARY
from services.socials_post_delete import BUSY_MESSAGE, WENT_OUT_MESSAGE
from tests.helpers_prd299 import mint_server_key, route_client, tool_text
from tests.helpers_prd299_w3_catalogue_writes import grant_reasons, grants
from tests.helpers_prd299_w4_socials_b import (
    done,
    drop,
    on_a_keys_turn,
    on_an_agents_turn,
    person_post,
    post_row,
    refused,
    run,
    socials_workspace,
    switch_on,
)

PHOTO_KEY = ("mcp:connect", "socials:write", "deliverables:read")
WRITER = ("mcp:connect", "socials:write")
READER = ("mcp:connect", "socials:read")
PHOTO, DELETE = "platform_set_social_post_photo", "platform_delete_social_post"
LIBRARY_ID = "7a3f0c2e-1b4d-4e8f-9a6b-2c5d8e1f0a3b"
SOURCE_KEY = "social-media/library/cover.png"
SLOT = "photo"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


class _Store:
    """The documents bucket, in memory: what a Library picture's copy reads and writes."""

    def __init__(self):
        self.copies = {}

    def configured(self):
        return True

    def copy(self, source_key, key):
        self.copies[key] = source_key


def _photo_template(s, ws):
    from core.models.core import DocumentTemplate
    from modules.documents.social_starters import social_starters

    blocks = next(starter for starter in social_starters() if starter["slug"] == "photo-headline")["blocks"]
    template = DocumentTemplate(workspace_id=UUID(ws), name="Photo headline", format="social_image", data_schema={},
                                blocks=blocks, created_by="owner")
    s.add(template)
    s.flush()
    return template.id


def _seed(new_session, ws, other):
    s = new_session()
    try:
        template = _photo_template(s, ws)
        made = {name: person_post(s, ws, title, status, template_id=template, format="image")
                for name, title, status in (("draft", "Doors open", "draft"), ("approved", "Menu card", "approved"),
                                            ("published", "Went out", "published"),
                                            ("rendering", "Rendering", "rendering"))}
        made["theirs"] = person_post(s, other, "Their draft")
        s.commit()
        return {name: str(post.id) for name, post in made.items()}
    finally:
        s.close()


@pytest.fixture
def desk(new_session, monkeypatch):
    import services.socials_post_delete as delete_service

    switch_on(monkeypatch)
    store, cancelled = _Store(), []
    monkeypatch.setattr(media_store, "MediaStore", lambda *args, **kwargs: store)
    monkeypatch.setattr(delete_service.schedule_jobs, "cancel_job", lambda post_id: cancelled.append(str(post_id)))
    ws, other = socials_workspace(new_session, "prd299-w4-posts"), socials_workspace(new_session, "prd299-w4-away")
    library = media_urls.MediaFile(aspect="", deliverable_id=LIBRARY_ID, name="cover.png", key=SOURCE_KEY,
                                   content_type="image/png", bytes=2048)
    monkeypatch.setattr(media_urls, "deliverable_file", lambda db, workspace_id, deliverable_id, aspect="": (
        library if str(workspace_id) == ws and deliverable_id == LIBRARY_ID else None))
    ids = _seed(new_session, ws, other)
    photo_key, writer = mint_server_key(new_session, ws, PHOTO_KEY), mint_server_key(new_session, ws, WRITER)
    yield NS(ws=ws, other=other, ids=ids, photo_key=photo_key["key"], key=writer["key"],
             principal=f"sdk:{writer['id']}", store=store, cancelled=cancelled, new_session=new_session,
             client=route_client(monkeypatch))
    drop(new_session, ws, other)


def _photo(desk, post, **over):
    return {"post_id": desk.ids[post], "slot": SLOT, "deliverable_id": LIBRARY_ID, **over}


# ── a Library picture in a photo spot ───────────────────────────────────────

def test_a_key_fills_a_drafts_photo_spot_and_the_post_stays_as_it_was(desk):
    before = post_row(desk.new_session, desk.ids["draft"])
    answer = done(desk.client, desk.photo_key, PHOTO, _photo(desk, "draft"))
    name = slot_photos.library_name(LIBRARY_ID, "cover.png")
    copy = media_store.media_key(desk.ws, desk.ids["draft"], name)
    assert desk.store.copies == {copy: SOURCE_KEY}
    after = post_row(desk.new_session, desk.ids["draft"])
    record = after["footage"][SLOT]
    assert (record["toolkit"], record["deliverable_id"], record["name"]) == ("library", LIBRARY_ID, name)
    assert (after["status"], after["content_hash"]) == (before["status"], before["content_hash"])
    assert answer["post"]["id"] == desk.ids["draft"] and answer["slot"] == SLOT


def test_a_key_that_does_not_read_deliverables_is_refused_by_name(desk):
    assert refused(desk.client, desk.key, PHOTO, _photo(desk, "draft")) == NO_DELIVERABLES
    assert desk.store.copies == {} and post_row(desk.new_session, desk.ids["draft"])["footage"] is None


def test_a_post_a_person_holds_is_refused_to_a_key_with_a_sentence(desk):
    said = refused(desk.client, desk.photo_key, PHOTO, _photo(desk, "approved"))
    assert said == NOT_EDITABLE.format(status="approved")
    assert desk.store.copies == {} and post_row(desk.new_session, desk.ids["approved"])["footage"] is None


@pytest.mark.parametrize("over,said", [
    ({"deliverable_id": "0b9e8a7c-1111-4222-8333-944455566677"}, NOT_IN_LIBRARY),
    ({"slot": "hook"}, slot_photos.NOT_A_PHOTO_SPOT.format(slot="hook")),
], ids=["not-the-workspaces-file", "no-such-spot"])
def test_a_file_or_a_spot_that_is_not_there_is_refused_and_nothing_is_copied(desk, over, said):
    assert refused(desk.client, desk.photo_key, PHOTO, _photo(desk, "draft", **over)) == said
    assert desk.store.copies == {} and post_row(desk.new_session, desk.ids["draft"])["footage"] is None


def test_another_workspaces_post_is_not_found(desk):
    assert refused(desk.client, desk.photo_key, PHOTO, {**_photo(desk, "draft"), "post_id": desk.ids["theirs"]}) \
        == NOT_FOUND


def test_an_agent_fills_an_approved_posts_spot_as_the_route_does_and_the_approval_stands(desk):
    answer = on_an_agents_turn(desk.new_session, desk.ws, tools.set_social_post_photo, _photo(desk, "approved"))
    assert answer["success"] is True
    after = post_row(desk.new_session, desk.ids["approved"])
    assert after["status"] == "approved" and after["footage"][SLOT]["toolkit"] == "library"


# ── a delete waits for a person ─────────────────────────────────────────────

def test_a_keys_delete_waits_for_a_person_and_its_card_names_the_post(desk):
    answer = done(desk.client, desk.key, DELETE, {"post_id": desk.ids["draft"]})
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", DELETE)
    (reason,) = grant_reasons(desk.new_session, desk.ws)
    assert f"'Doors open' ({CARD_LABEL.format(status='draft')})" in reason
    assert post_row(desk.new_session, desk.ids["draft"]) is not None and desk.cancelled == []


@pytest.mark.parametrize("post,said", [
    ("published", WENT_OUT_MESSAGE), ("rendering", BUSY_MESSAGE), ("theirs", NOT_FOUND),
])
def test_a_post_that_cannot_be_deleted_is_refused_and_nobody_is_asked(desk, post, said):
    assert refused(desk.client, desk.key, DELETE, {"post_id": desk.ids[post]}) == said
    assert grants(desk.new_session, desk.ws) == 0 and post_row(desk.new_session, desk.ids[post]) is not None


def test_on_the_run_after_the_yes_the_post_is_deleted(desk):
    answer = on_a_keys_turn(desk.new_session, desk.ws, tools.delete_social_post, {"post_id": desk.ids["draft"]},
                            WRITER, desk.principal)
    assert (answer["success"], answer["deleted"], answer["files_retired"]) == (True, desk.ids["draft"], 0)
    assert post_row(desk.new_session, desk.ids["draft"]) is None and desk.cancelled == [desk.ids["draft"]]


def test_the_rule_holds_again_on_the_run_after_the_yes(desk):
    answer = on_a_keys_turn(desk.new_session, desk.ws, tools.delete_social_post, {"post_id": desk.ids["published"]},
                            WRITER, desk.principal)
    assert answer == {"success": False, "error": WENT_OUT_MESSAGE}
    assert post_row(desk.new_session, desk.ids["published"]) is not None


@pytest.mark.parametrize("role,deleted", [("editor", False), ("admin", True)])
def test_a_call_a_person_drives_is_held_to_the_routes_permission(desk, monkeypatch, role, deleted):
    monkeypatch.setattr("modules.tools.discovery.handlers_module_pages.role_of_user",
                        lambda db, workspace_id, user_id, super_admin: role)
    answer = on_an_agents_turn(desk.new_session, desk.ws, tools.delete_social_post,
                               {"post_id": desk.ids["draft"], "_driving_user_id": 42})
    assert answer["success"] is deleted
    if not deleted:
        assert answer["error"] == tools.NOT_YOURS_TO_DELETE
    assert (post_row(desk.new_session, desk.ids["draft"]) is None) is deleted


@pytest.mark.parametrize("role,deleted", [("editor", False), ("admin", True)])
def test_the_executor_holds_a_persons_chat_turn_to_that_persons_role(desk, monkeypatch, role, deleted):
    """The run after the person's yes on the card, through the executor's own path (``_run_cleared``): the
    executor sets ``_driving_user_id`` from the chat's turn and drops the one the model wrote."""
    from modules.tools.discovery.action_registry import get_action_registry
    from modules.tools.discovery.driver_aware_actions import DRIVER_AWARE_ACTIONS
    from modules.tools.discovery.platform_executor import Cleared, PlatformActionExecutor

    person, written_by_the_model = 41, 42
    monkeypatch.setattr("modules.tools.discovery.handlers_module_pages.role_of_user",
                        lambda db, workspace_id, user_id, super_admin: role if user_id == person else "owner")
    chat_turn = {"driving_user_id": str(person), "conversation_id": "chat-1"}
    params = {"post_id": desk.ids["draft"], "_driving_user_id": written_by_the_model}
    s = desk.new_session()
    try:
        executor = PlatformActionExecutor(s, UUID(desk.ws))
        said_yes = Cleared(get_action_registry().get(DELETE), False, 7, False)
        answer = asyncio.run(executor._run_cleared(DELETE, params, chat_turn, said_yes, executor._handlers[DELETE]))
    finally:
        s.close()
    assert DELETE in DRIVER_AWARE_ACTIONS and answer["success"] is deleted, answer
    if not deleted:
        assert answer["error"] == tools.NOT_YOURS_TO_DELETE
    assert (post_row(desk.new_session, desk.ids["draft"]) is None) is deleted


# ── scopes ──────────────────────────────────────────────────────────────────

def test_a_key_without_socials_write_is_refused_each(desk):
    reader = mint_server_key(desk.new_session, desk.ws, READER)["key"]
    for action, params in ((PHOTO, _photo(desk, "draft")), (DELETE, {"post_id": desk.ids["draft"]})):
        reply = run(desk.client, reader, action, params)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    assert grants(desk.new_session, desk.ws) == 0 and desk.store.copies == {}
