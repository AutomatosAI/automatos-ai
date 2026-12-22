"""PRD-303 D5, §5.3: only a product's server key, holding the route's room scope, reaches ``/api/product-rooms``.

Each route of the family sits on ``server_key_only`` (PRD-299's gate) with one of three new key scopes:
``rooms:read``, ``rooms:post``, ``rooms:manage``. A server key listing the scope goes through, bound to its
workspace; a server key holding the other two only, a publishable key holding all three, a person's session and
no token at all are each refused. The scopes are given where every key scope is (``VALID_PERMISSIONS``), offered
on the key screen with their words, and in no preset: no existing key gains one. Real database, real keys
(the pattern of tests/test_prd299_w1_server_key_only_gate.py).
"""
from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

from core.auth import server_key_gate as gate
from core.auth.scopes import ROOMS_MANAGE, ROOMS_POST, ROOMS_READ, VALID_PERMISSIONS
from tests.helpers_prd299 import drop_workspace, key_request, make_workspace, mint_server_key

PERSONS_TOKEN = "a-persons-session"  # a fake person's session token
ROOM_SCOPES = (ROOMS_READ, ROOMS_POST, ROOMS_MANAGE)


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def workspace(new_session):
    ws = make_workspace(new_session, "prd303-gate")
    yield ws
    drop_workspace(new_session, ws)


def _dependency(scope):
    from api.product_rooms import MANAGE_KEY, POST_KEY, READ_KEY

    return {ROOMS_READ: READ_KEY, ROOMS_POST: POST_KEY, ROOMS_MANAGE: MANAGE_KEY}[scope]


def _pass(request, scope):
    return asyncio.run(_dependency(scope)(request))


def _not_a_key(monkeypatch):
    async def never(request):
        raise AssertionError("a server-key-only route must not sign anyone else in")

    monkeypatch.setattr(gate, "limit_this_caller", lambda request: None)
    monkeypatch.setattr(gate, "get_request_context_hybrid", never)


def test_the_three_scopes_are_key_scopes():
    assert set(ROOM_SCOPES) <= set(VALID_PERMISSIONS)
    assert ROOM_SCOPES == ("rooms:read", "rooms:post", "rooms:manage")


@pytest.mark.parametrize("scope", ROOM_SCOPES)
def test_a_server_key_with_the_scope_is_bound_to_its_workspace(new_session, workspace, scope):
    key = mint_server_key(new_session, workspace, (scope,))
    ctx = _pass(key_request(key["key"]), scope)
    assert (str(ctx.workspace_id), ctx.auth_type, ctx.api_key_id) == (workspace, "sdk_key", key["id"])
    assert gate.is_server_key(ctx)


@pytest.mark.parametrize("scope", ROOM_SCOPES)
def test_a_server_key_holding_only_the_other_room_scopes_is_refused(new_session, workspace, scope):
    key = mint_server_key(new_session, workspace, tuple(s for s in ROOM_SCOPES if s != scope))
    with pytest.raises(HTTPException) as refused:
        _pass(key_request(key["key"]), scope)
    assert refused.value.status_code == 403


@pytest.mark.parametrize("scope", ROOM_SCOPES)
def test_a_publishable_key_is_refused_even_with_every_room_scope(new_session, workspace, scope):
    key = mint_server_key(new_session, workspace, ROOM_SCOPES, key_type="public")
    with pytest.raises(HTTPException) as refused:
        _pass(key_request(key["key"]), scope)
    assert (refused.value.status_code, refused.value.detail) == (403, gate.PUBLISHABLE_KEY_REFUSED)


@pytest.mark.parametrize("scope", ROOM_SCOPES)
def test_a_persons_session_and_no_credential_are_refused(monkeypatch, scope):
    _not_a_key(monkeypatch)
    with pytest.raises(HTTPException) as person:
        _pass(key_request(PERSONS_TOKEN), scope)
    with pytest.raises(HTTPException) as nobody:
        _pass(key_request(None), scope)
    assert (person.value.status_code, person.value.detail) == (403, gate.SERVER_KEY_ONLY_REFUSED)
    assert (nobody.value.status_code, nobody.value.detail) == (401, gate.NO_CREDENTIAL)


def test_a_key_minted_without_them_holds_none_of_them(new_session, workspace):
    from core.auth.scopes import AGENTS_CHAT, TASKS_WRITE

    key = mint_server_key(new_session, workspace, (AGENTS_CHAT, TASKS_WRITE))
    for scope in ROOM_SCOPES:
        with pytest.raises(HTTPException) as refused:
            _pass(key_request(key["key"]), scope)
        assert refused.value.status_code == 403


def _route_scopes(router):
    """Each route of ``router`` with the key scope its dependencies carry, and whether any carries a member
    permission or signs in a person."""
    from core.auth.hybrid import get_request_context_hybrid
    from core.auth.workspace_permission import PERMISSION_MARKER_ATTR

    found = {}
    for route in router.routes:
        calls = [dep.call for dep in route.dependant.dependencies]
        scopes = [getattr(call, gate.KEY_SCOPE_MARKER_ATTR) for call in calls
                  if hasattr(call, gate.KEY_SCOPE_MARKER_ATTR)]
        member = any(getattr(call, PERMISSION_MARKER_ATTR, None) or call is get_request_context_hybrid
                     for call in calls)
        for method in route.methods:
            found[(method, route.path)] = (tuple(scopes), member)
    return found


def test_every_route_of_the_family_takes_its_scope_and_no_person():
    from api import product_rooms, product_rooms_posts

    found = {**_route_scopes(product_rooms.router), **_route_scopes(product_rooms_posts.router)}
    room = "/api/product-rooms/{room_id}"
    assert found == {
        ("POST", "/api/product-rooms"): ((ROOMS_MANAGE,), False),
        ("GET", room): ((ROOMS_READ,), False),
        ("POST", f"{room}/members"): ((ROOMS_MANAGE,), False),
        ("DELETE", f"{room}/members"): ((ROOMS_MANAGE,), False),
        ("PATCH", f"{room}/members"): ((ROOMS_MANAGE,), False),
        ("DELETE", room): ((ROOMS_MANAGE,), False),
        ("GET", f"{room}/messages"): ((ROOMS_READ,), False),
        ("POST", f"{room}/messages"): ((ROOMS_POST,), False),
        ("POST", f"{room}/agent-posts"): ((ROOMS_POST,), False),
    }


def test_the_key_screen_offers_them_with_their_words_and_no_preset_holds_them():
    from core.auth.scope_descriptions import NOT_ON_THE_KEY_SCREEN, SCOPE_WORDS
    from services import key_scope_choices as choices_mod

    assert not set(ROOM_SCOPES) & NOT_ON_THE_KEY_SCREEN
    assert [SCOPE_WORDS[s].label for s in ROOM_SCOPES] == ["Rooms: Read", "Rooms: Post", "Rooms: Manage"]
    assert [SCOPE_WORDS[s].writes for s in ROOM_SCOPES] == [False, True, True]
    for preset in (choices_mod.READ_EVERYTHING, choices_mod.READ_AND_WRITE):
        assert not set(ROOM_SCOPES) & set(_preset_scopes(choices_mod, preset)), preset


def _preset_scopes(choices_mod, preset):
    """A preset's scopes, as the key screen answers them."""
    answer = choices_mod.key_scope_choices()
    return next(p.scopes for p in answer.presets if p.id == preset)
