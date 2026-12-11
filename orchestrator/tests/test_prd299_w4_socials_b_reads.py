"""PRD-299 Wave 4 (socials-b): a server key holding socials:read reads the music library, the voice examples, the
sources a post can cite and a post's AI labels.

Through POST /api/v1/mcp, with real keys:

- platform_list_social_music answers the library as GET /api/socials/music does (none, and available false,
  without a renderer); a renderer that fails answers one fixed sentence, never what the renderer said;
- platform_list_social_voice_examples lists the workspace's own examples, newest first, by their documented names,
  and never another workspace's;
- platform_search_social_sources searches only the kinds the key reads: a kind whose scope it lacks is not
  searched and is named in not_read, so total counts what it reads; a key holding documents:read reads only the
  documents no team limits and no person keeps; a Deliverable's preview link is never given to a key. An agent's
  search is as before, and a turn that reads only the shared (a room's) reads only the shared documents;
- a document cited as a post's source resolves as the search finds it: on a turn that reads only the shared, a
  team's or a person's document does not resolve; on a member's turn every document of the workspace does;
- platform_get_social_post with ai_labels true adds what GET /api/socials/posts/{id}/ai-labels answers; without it
  the answer is as before;
- a key without socials:read is refused each.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.socials.music import MUSIC_UNAVAILABLE
from modules.tools.discovery import handlers_social_post_tools as tools
from modules.tools.discovery.social_post_labels import NOT_A_FLAG
from modules.tools.discovery.social_source_key_view import NOT_READ, candidate_for_this_turn
from tests.helpers_prd299 import mint_server_key, route_client, tool_text
from tests.helpers_prd299_w4_socials_b import (
    done,
    drop,
    on_an_agents_turn,
    person_post,
    refused,
    run,
    socials_workspace,
    switch_on,
)

READER = ("mcp:connect", "socials:read")
READS_DOCUMENTS = ("mcp:connect", "socials:read", "documents:read")
BOARD_ONLY = ("mcp:connect", "tasks:read")
MUSIC, EXAMPLES = "platform_list_social_music", "platform_list_social_voice_examples"
SOURCES, GET_POST = "platform_search_social_sources", "platform_get_social_post"
TRACKS = [{"id": "spring-of-2026", "title": "Spring of 2026", "style": "tropical house"}]
RENDERER_SAID = "media-render at render-1.example.invalid answered 502 for job 77"
ADDRESS = "https://harbour.example.com/opening"
WORD = "harbour"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _document(ws, filename, **columns):
    from core.models import Document

    return Document(workspace_id=UUID(ws), filename=filename, original_filename=filename, status="completed",
                    **columns)


def _seed(new_session, ws, other):
    """Three documents with the word (shared, a team's, a person's), voice examples here and elsewhere, and a
    post with one channel."""
    from core.models.socials import SocialPostTarget, SocialVoiceExample

    now = datetime.now(timezone.utc)
    s = new_session()
    try:
        docs = {"shared": _document(ws, f"{WORD}-prices.md", team_access=[], is_shared=True),
                "team": _document(ws, f"{WORD}-margins.md", team_access=["finance"], is_shared=True),
                "personal": _document(ws, f"{WORD}-notes.md", team_access=[], is_shared=False)}
        s.add_all(docs.values())
        post = person_post(s, ws, "Doors open")
        s.add(SocialPostTarget(post_id=post.id, toolkit="linkedin", post_kind="text", action_plan={},
                               idempotency_key=f"{post.id}:linkedin"))
        s.add_all([
            SocialVoiceExample(workspace_id=UUID(ws), post_id=post.id, draft="Doors open Friday.",
                               approved="We open our doors on Friday.", created_at=now - timedelta(days=1)),
            SocialVoiceExample(workspace_id=UUID(ws), post_id=None, draft="New beans.", approved="Fresh beans in.",
                               created_at=now),
            SocialVoiceExample(workspace_id=UUID(other), post_id=None, draft="Theirs.", approved="Their words.",
                               created_at=now),
        ])
        s.commit()
        return {**{name: str(row.id) for name, row in docs.items()}, "post": str(post.id)}
    finally:
        s.close()


@pytest.fixture
def desk(new_session, monkeypatch):
    switch_on(monkeypatch)
    ws, other = socials_workspace(new_session, "prd299-w4-reads"), socials_workspace(new_session, "prd299-w4-else")
    ids = _seed(new_session, ws, other)
    key = mint_server_key(new_session, ws, READER)
    yield NS(ws=ws, other=other, ids=ids, key=key["key"], principal=f"sdk:{key['id']}", new_session=new_session,
             client=route_client(monkeypatch))
    drop(new_session, ws, other)


# ── the music library ───────────────────────────────────────────────────────

def test_the_music_library_is_read_as_the_route_reads_it(desk, monkeypatch):
    from config import config
    from core.media_render_client import MediaRenderClient

    monkeypatch.setattr(config, "SOCIALS_RENDER_URL", "")
    assert done(desk.client, desk.key, MUSIC, {}) == {"tracks": [], "available": False, "total": 0}

    async def listed(self):
        return {"tracks": [*TRACKS, "not a track"]}

    monkeypatch.setattr(config, "SOCIALS_RENDER_URL", "http://media-render:8090")
    monkeypatch.setattr(MediaRenderClient, "music", listed)
    assert done(desk.client, desk.key, MUSIC, {}) == {"tracks": TRACKS, "available": True, "total": 1}


def test_a_renderer_that_fails_reads_as_one_sentence(desk, monkeypatch):
    from config import config
    from core.media_render_client import MediaRenderClient, MediaRenderUnavailable

    async def down(self):
        raise MediaRenderUnavailable("unreachable", RENDERER_SAID)

    monkeypatch.setattr(config, "SOCIALS_RENDER_URL", "http://media-render:8090")
    monkeypatch.setattr(MediaRenderClient, "music", down)
    said = refused(desk.client, desk.key, MUSIC, {})
    assert said == MUSIC_UNAVAILABLE and RENDERER_SAID not in said


# ── the voice examples ──────────────────────────────────────────────────────

def test_a_key_reads_its_workspaces_voice_examples_newest_first(desk):
    answer = done(desk.client, desk.key, EXAMPLES, {})
    assert [row["approved"] for row in answer["examples"]] == ["Fresh beans in.", "We open our doors on Friday."]
    assert answer["total"] == 2
    assert set(answer["examples"][0]) == {"id", "post_id", "draft", "approved", "created_at"}
    assert answer["examples"][1]["post_id"] == desk.ids["post"]


# ── the sources a post can cite ─────────────────────────────────────────────

def test_a_key_searches_only_the_kinds_it_reads(desk):
    answer = done(desk.client, desk.key, SOURCES, {"q": ADDRESS})
    assert [(c["kind"], c["ref"]) for c in answer["candidates"]] == [("url", ADDRESS)] and answer["total"] == 1
    assert answer["not_read"] == [
        NOT_READ.format(kind="deliverable", scope="deliverables:read"),
        NOT_READ.format(kind="report", scope="agent_reports:read"),
        NOT_READ.format(kind="document", scope="documents:read"),
        NOT_READ.format(kind="metric", scope="agent_reports:read"),
    ]


def test_a_key_that_reads_documents_finds_only_the_shared_ones(desk):
    key = mint_server_key(desk.new_session, desk.ws, READS_DOCUMENTS)["key"]
    answer = done(desk.client, key, SOURCES, {"kind": "document", "q": WORD})
    assert [c["ref"] for c in answer["candidates"]] == [desk.ids["shared"]] and answer["total"] == 1
    assert "not_read" not in answer


def test_an_agents_search_is_as_before(desk):
    answer = on_an_agents_turn(desk.new_session, desk.ws, tools.search_social_sources, {"kind": "document", "q": WORD})
    assert {c["ref"] for c in answer["candidates"]} == {desk.ids["shared"], desk.ids["team"], desk.ids["personal"]}


def test_a_turn_that_reads_only_the_shared_finds_only_the_shared_documents(desk, monkeypatch):
    monkeypatch.setattr("core.security.surface.reads_only_the_shared", lambda: True)
    answer = on_an_agents_turn(desk.new_session, desk.ws, tools.search_social_sources, {"kind": "document", "q": WORD})
    assert [c["ref"] for c in answer["candidates"]] == [desk.ids["shared"]]


def _resolved(desk, name):
    """The document ``name`` cited as a source, resolved in the desk's workspace: its ref, or why it did not."""
    from modules.socials import sources

    s = desk.new_session()
    try:
        return sources.resolve(s, UUID(desk.ws), {"kind": "document", "ref": desk.ids[name]}).ref
    except sources.SourceNotResolved as exc:
        return str(exc)
    finally:
        s.close()


def test_a_turn_that_reads_only_the_shared_resolves_only_the_shared_documents(desk, monkeypatch):
    monkeypatch.setattr("core.security.surface.reads_only_the_shared", lambda: True)
    gone = "no document with this id in this workspace"
    assert [_resolved(desk, name) for name in ("shared", "team", "personal")] == [
        desk.ids["shared"], gone, gone]  # before: the team's and the person's resolved by id


def test_a_members_turn_resolves_every_document_of_the_workspace(desk):
    assert [_resolved(desk, name) for name in ("shared", "team", "personal")] == [
        desk.ids["shared"], desk.ids["team"], desk.ids["personal"]]


def test_a_deliverables_preview_link_is_never_a_keys(desk):
    from core.security.surface import SERVER_KEY, turn_surface

    candidate = {"kind": "deliverable", "ref": "d-1", "title": "Menu", "preview_url": "/api/workspace-files/d-1"}
    with turn_surface(SERVER_KEY, ("socials:read", "deliverables:read"), key=desk.principal):
        assert candidate_for_this_turn(candidate) == {"kind": "deliverable", "ref": "d-1", "title": "Menu"}
    assert candidate_for_this_turn(candidate) == candidate


@pytest.mark.parametrize("params,said", [
    ({"kind": "tweet"}, tools.NOT_A_KIND.format(kinds="deliverable, report, document, url, metric")),
    ({"limit": 0}, tools.NOT_A_LIMIT.format(most=50)),
    ({"limit": "5"}, tools.NOT_A_LIMIT.format(most=50)),
    ({"q": "x" * 201}, tools.NOT_A_QUERY.format(most=200)),
])
def test_a_search_out_of_bounds_is_refused(desk, params, said):
    answer = on_an_agents_turn(desk.new_session, desk.ws, tools.search_social_sources, params)
    assert answer == {"success": False, "error": said}


# ── a post's AI labels ──────────────────────────────────────────────────────

def _labels(desk):
    from core.models.socials import SocialPost
    from modules.socials.ai_media import labels_for

    s = desk.new_session()
    try:
        return labels_for(s.get(SocialPost, UUID(desk.ids["post"])))
    finally:
        s.close()


def test_a_posts_ai_labels_are_read_when_asked(desk):
    answer = done(desk.client, desk.key, GET_POST, {"post_id": desk.ids["post"], "ai_labels": True})
    assert answer["ai_labels"] == json.loads(json.dumps(_labels(desk), default=str))
    assert [target["toolkit"] for target in answer["ai_labels"]["targets"]] == ["linkedin"]
    assert "ai_labels" not in done(desk.client, desk.key, GET_POST, {"post_id": desk.ids["post"]})


def test_ai_labels_must_be_true_or_false(desk):
    from modules.tools.discovery.handlers_socials import get_social_post

    s = desk.new_session()
    try:
        answer = asyncio.run(get_social_post(s, UUID(desk.ws), {"post_id": desk.ids["post"], "ai_labels": "yes"}))
    finally:
        s.close()
    assert answer == {"success": False, "error": NOT_A_FLAG}


# ── scopes ──────────────────────────────────────────────────────────────────

def test_a_key_without_socials_read_is_refused_each(desk):
    board = mint_server_key(desk.new_session, desk.ws, BOARD_ONLY)["key"]
    for action, params in ((MUSIC, {}), (EXAMPLES, {}), (SOURCES, {"q": ADDRESS})):
        reply = run(desk.client, board, action, params)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
