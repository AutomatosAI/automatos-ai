"""PRD-299 Wave 4 (socials-b): what the tests of the Socials campaign, read, photo and delete actions share.

A test file using these defines a module-scoped ``engine`` fixture (conftest's ``new_session`` binds to it), as
tests/test_prd299_w3_key_social_writes.py does.

- ``switch_on``: the platform's master switch stood in for (a system setting), no notice for an approval, no Redis;
- ``socials_workspace``: a committed workspace of the test's own with Socials on;
- ``person_post``: a post made as the Socials service makes one, by a person, then given ``fields``;
- ``run``, ``done``, ``refused``: one ``run_action`` call to the route as a key; its answer or its refusal;
- ``on_a_keys_turn``: a handler entered on a server key's turn, as the route (or a granted run) enters it;
- ``count``, ``post_row``: read back what a call left;
- ``drop``: the workspaces and everything the tests leave in them.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Iterable, Optional
from uuid import UUID

from sqlalchemy import text

from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, tool_json, tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

SOCIALS_ON = {"socials": {"enabled": True}}
PERSON = "user_reviewer01"
PERSON_NOTE = "Check the opening times with me first."
COPY = {"base": "Doors open on Friday."}
# Children first: what the route's calls and the seeds leave in a test's workspace.
TABLES = ("approval_grants", "tool_execution_logs", "social_voice_examples", "social_topics", "social_posts",
          "social_campaigns", "document_templates", "documents", "sdk_api_keys")


def switch_on(monkeypatch: Any) -> None:
    """Socials' master switch on, no approvers' notice and no approval notice sent, and no Redis."""
    import modules.socials.notify as notify
    import modules.socials.settings as socials_settings

    monkeypatch.setattr(socials_settings, "read_system_setting", lambda category, key: "true")
    monkeypatch.setattr(notify, "notify_approval_pending", lambda workspace, post_id, title: None)
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    no_redis(monkeypatch)


def socials_workspace(new_session: Any, name: str) -> str:
    """A committed workspace with Socials on; its id."""
    ws = make_workspace(new_session, name)
    s = new_session()
    s.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
              {"s": json.dumps(SOCIALS_ON), "w": ws})
    s.commit()
    s.close()
    return ws


def person_post(s: Any, ws: str, title: str, status: str = "draft", **fields: Any) -> Any:
    """A person's post, made as the Socials service makes one, then in ``status`` with ``fields`` and a person's
    words in its history; flushed, not committed."""
    from modules.socials import service

    post = service.create_draft(s, workspace_id=UUID(ws), created_by=PERSON, title=title, copy=COPY)
    post.status = status
    post.review_log = [{"at": "2026-12-02T10:00:00+00:00", "by": PERSON, "action": "request_changes",
                        "comment": PERSON_NOTE}]
    for name, value in fields.items():
        setattr(post, name, value)
    s.flush()
    return post


def run(client: Any, key: str, action: str, params: Dict[str, Any]) -> Dict[str, Any]:
    return call_tool(client, key, "run_action", {"action": action, "params": params})


def done(client: Any, key: str, action: str, params: Dict[str, Any]) -> Any:
    reply = run(client, key, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def refused(client: Any, key: str, action: str, params: Dict[str, Any]) -> str:
    reply = run(client, key, action, params)
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


def on_a_keys_turn(new_session: Any, ws: str, handler: Any, params: Dict[str, Any], scopes: Iterable[str],
                   principal: str) -> Dict[str, Any]:
    """``handler`` run on a server key's turn holding ``scopes``, as the route enters it."""
    from core.security.surface import SERVER_KEY, turn_surface

    s = new_session()
    try:
        with turn_surface(SERVER_KEY, tuple(scopes), key=principal):
            return asyncio.run(handler(s, UUID(ws), params))
    finally:
        s.close()


def on_an_agents_turn(new_session: Any, ws: str, handler: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """``handler`` run as an agent's call runs it: no surface mark."""
    s = new_session()
    try:
        return asyncio.run(handler(s, UUID(ws), params))
    finally:
        s.close()


def count(new_session: Any, sql: str, **bound: Any) -> int:
    s = new_session()
    try:
        return s.execute(text(sql), bound).scalar()
    finally:
        s.close()


def post_row(new_session: Any, post_id: str) -> Optional[Dict[str, Any]]:
    """The post as stored now (``SocialPost.to_dict``), or None when it is gone."""
    from core.models.socials import SocialPost

    s = new_session()
    try:
        post = s.get(SocialPost, UUID(post_id))
        return post.to_dict() if post is not None else None
    finally:
        s.close()


def shows_no_person(answer: Any) -> bool:
    shown = json.dumps(answer, default=str)
    return PERSON not in shown and PERSON_NOTE not in shown


def drop(new_session: Any, *workspaces: str) -> None:
    for ws in workspaces:
        drop_workspace(new_session, ws, TABLES)


__all__ = ["COPY", "PERSON", "PERSON_NOTE", "SOCIALS_ON", "TABLES", "count", "done", "drop", "on_a_keys_turn",
           "on_an_agents_turn", "person_post", "post_row", "refused", "run", "shows_no_person", "socials_workspace",
           "switch_on"]
