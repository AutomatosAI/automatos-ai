"""PRD-299 Wave 3 (socials): what a server key holding socials:write does with the workspace's Socials.

The owner's decision: drafts are free; what goes live, changes something already public, or pays per call
waits for a person. A key's Socials writes never render, approve, schedule or publish: on a server key's turn

- **every write is the key's.** The actor of each history entry and a post's ``created_by`` is the key's
  ``sdk:<key id>`` (``mission_key_record.key_principal``) and a draft or an edit names the key by its name
  (``key_asks.the_asking_key``), never an agent, never "agent", and never a signer taken from the call
  (``the_keys_actor``, read by ``handlers_socials._agent``). A topic a key adds to a plan's bank is recorded
  as created by the key.
- **platform_add_social_topics adds new topics only.** Each topic's title, angle and fact texts keep no claim
  that the owner said them (``said_instructions.without_unsaid_attributions``, as a key's blog topic). A
  title the plan's bank already holds is refused (the key never changes a topic someone else put there),
  and so is a call that would leave the key more than ``KEY_TOPICS_MAX`` unused topics in the workspace,
  counted from the topics recorded as the key's. The plan maker marks a post made from a key's topic in
  the post's history (``services.socials_plan_maker``).
- **platform_create_social_post makes a draft only.** ``render`` true is refused by name (the handler's
  default is true; for a key it is false), and so are ``voice``, ``footage`` and ``music`` (``RENDER_SETTINGS``:
  what a render spends on a connected app), and channel targets (``channels``; ``targets``): where a post
  publishes is a person's choice. ``chart_report`` fills a post with a report's figures, so it is refused by
  name to a key that does not also hold ``agent_reports:read``.
- **platform_update_social_post changes a post only in draft, needs_approval or changes_requested**
  (``KEY_EDITS``); one approved, scheduled, missed, failed or anywhere else is refused with a sentence (a
  person changes it in Studio). Its render, render settings, channel targets and report charts are refused
  as on create.
- **platform_submit_social_post** sends a draft or a post sent back to a person's review, with the key's
  note, signed by the key.
- **What they answer** follows ``social_post_key_view`` (rules R1 to R3): create and update answer the
  compact post (``social_post_results.post_view``: no person); a submit's post is read as a key reads a post
  (``post_as_a_key_reads``).

Every other turn runs each handler as it is.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional, Tuple

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

CREATE, UPDATE, SUBMIT, TOPICS = "create", "update", "submit", "topics"
RENDER = "render"
CHANNEL_FIELDS = ("channels", "targets")
RENDER_SETTINGS = ("voice", "footage", "music")
CHART_REPORT = "chart_report"
# The statuses a key changes a post in; every other is a person's to change.
KEY_EDITS = frozenset({"draft", "needs_approval", "changes_requested"})
# Server-set on a key's turn (never from the call): the key's name, for the entries its writes log.
KEY_NAME = "_server_key_name"
# What a caller's params never decide on a key's turn: the agent, the signer, the key's name.
SERVER_SET = ("_agent_id", "_agent_name", "_clicked_by", KEY_NAME)
A_SERVER_KEY = "a server key"  # a key whose name cannot be read

NO_RENDER = ("render is not something a server key asks for: a key's post stays a draft, and a person renders "
             "it in Studio. Leave render out or send it false. Nothing was saved.")
NO_CHANNELS = ("{field} is not something a server key sets: where a post publishes is a person's choice in "
               "Studio. Nothing was saved.")
NO_RENDER_SETTING = ("{field} is not something a server key sets: a post's voice, footage and music are chosen "
                     "by a person in Studio, where it renders. Nothing was saved.")
NO_CHART = ("chart_report fills a post with a report's figures, and this key does not read reports "
            "(agent_reports:read). Nothing was saved.")
NOT_EDITABLE = ("A server key changes a post only while it is a draft, waits for approval or was sent back; this "
                "one is {status}, so a person changes it in Studio. Nothing was changed.")
# The most unused topics one key keeps in a workspace's banks, counted from the topics recorded as the key's.
KEY_TOPICS_MAX = 60
TOPIC_TEXT_FIELDS = ("title", "angle")
TITLE_TAKEN = ('The plan\'s bank already holds "{title}", and a server key adds only new topics; a person '
               "changes that one in Studio. Nothing was added.")
TOO_MANY_TOPICS = ("A server key keeps at most {most} unused topics in a workspace; this key has {held} and the "
                   "call sends {sent}. Nothing was added.")


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def the_keys_actor(params: Mapping[str, Any]) -> Optional[Tuple[str, str]]:
    """On a server key's turn, who a Socials write is recorded as: the key's principal, and its name as the
    decorator read it from the key's row (``A_SERVER_KEY`` when it could not); None on every other turn."""
    from services.mission_key_record import key_principal

    principal = key_principal()
    if principal is None:
        return None
    name = params.get(KEY_NAME) if isinstance(params, Mapping) else None
    return principal, name if isinstance(name, str) and name.strip() else A_SERVER_KEY


def _set(params: Mapping[str, Any], field: str) -> bool:
    return params.get(field) is not None


def _field_refused(params: Mapping[str, Any]) -> Optional[str]:
    """Why a key's create or update is refused for what it sends: a render, a channel target, a render
    setting, or a report chart the key does not read; None otherwise."""
    from core.auth.scopes import AGENT_REPORTS_READ
    from core.security.surface import key_reads

    if params.get(RENDER) not in (None, False):
        return NO_RENDER
    channel = next((field for field in CHANNEL_FIELDS if _set(params, field)), None)
    if channel:
        return NO_CHANNELS.format(field=channel)
    setting = next((field for field in RENDER_SETTINGS if _set(params, field)), None)
    if setting:
        return NO_RENDER_SETTING.format(field=setting)
    return NO_CHART if _set(params, CHART_REPORT) and not key_reads(AGENT_REPORTS_READ) else None


def _status_refused(db: Session, workspace_id: Any, params: Mapping[str, Any]) -> Optional[str]:
    """Why a key's update is refused for its post's status; None when the post is one a key changes, and
    when the post is not found or Socials is off (the handler answers both in its own words)."""
    from core.models.workspaces import Workspace
    from modules.socials.settings import socials_off_reason
    from modules.tools.discovery.social_post_ref import post_named

    if socials_off_reason(db.get(Workspace, workspace_id)) is not None:
        return None
    post, _problem = post_named(db, workspace_id, params.get("post_id"))
    if post is None or post.status in KEY_EDITS:
        return None
    return NOT_EDITABLE.format(status=post.status)


def _plain(text: Any) -> Any:
    from modules.tools.discovery.said_instructions import without_unsaid_attributions

    return without_unsaid_attributions(text, ()) if isinstance(text, str) else text


def _plain_topic(item: Any) -> Any:
    """A key's topic (a new dict) whose title, angle and fact texts keep no claim the owner said them."""
    if not isinstance(item, Mapping):
        return item
    out = {**item, **{field: _plain(item[field]) for field in TOPIC_TEXT_FIELDS if field in item}}
    if isinstance(item.get("facts"), list):
        out["facts"] = [{**fact, "text": _plain(fact.get("text"))} if isinstance(fact, Mapping) else fact
                        for fact in item["facts"]]
    return out


def _plain_topics(params: Mapping[str, Any]) -> Dict[str, Any]:
    """The key's topics call (a new dict) with each topic as ``_plain_topic`` writes it."""
    sent = params.get("topics")
    return {**params, "topics": [_plain_topic(item) for item in sent]} if isinstance(sent, list) else dict(params)


def _unused_topics_of_the_key(db: Session, workspace_id: Any) -> int:
    from sqlalchemy import func

    from core.models.socials import SocialTopic
    from services.mission_key_record import key_principal

    return (db.query(func.count(SocialTopic.id))
            .filter(SocialTopic.workspace_id == workspace_id, SocialTopic.created_by == key_principal(),
                    SocialTopic.used_at.is_(None)).scalar() or 0)


def _key_plan(db: Session, workspace_id: Any, plan_id: Any) -> Any:
    """The workspace's plan ``plan_id`` names, or None (Socials off, no such plan, another workspace's:
    the handler answers each in its own words)."""
    from uuid import UUID

    from core.models.workspaces import Workspace
    from modules.socials import plan_store
    from modules.socials.settings import socials_off_reason

    if socials_off_reason(db.get(Workspace, workspace_id)) is not None:
        return None
    try:
        key = UUID(str(plan_id))
    except (TypeError, ValueError, AttributeError):
        return None
    return plan_store.get_plan(db, workspace_id, key)


def _topics_refused(db: Session, workspace_id: Any, params: Mapping[str, Any]) -> Optional[str]:
    """Why a key's topics are refused: a title the plan's bank holds, or more unused topics than a key keeps;
    None otherwise (the handler answers a call it refuses in its own words)."""
    from modules.socials import topics

    sent = _plain_topics(params).get("topics")
    plan = _key_plan(db, workspace_id, params.get("plan_id")) if isinstance(sent, list) else None
    if plan is None:
        return None
    titles = [item.get("title") for item in sent if isinstance(item, Mapping)]
    taken = next((t for t in titles if isinstance(t, str) and t.strip() and topics.has_title(db, plan, t)), None)
    if taken is not None:
        return TITLE_TAKEN.format(title=" ".join(taken.split()))
    held = _unused_topics_of_the_key(db, workspace_id)
    if held + len(sent) > KEY_TOPICS_MAX:
        return TOO_MANY_TOPICS.format(most=KEY_TOPICS_MAX, held=held, sent=len(sent))
    return None


def _refused(db: Session, workspace_id: Any, change: str, params: Mapping[str, Any]) -> Optional[str]:
    if change == TOPICS:
        return _topics_refused(db, workspace_id, params)
    if change not in (CREATE, UPDATE):
        return None
    said = _field_refused(params)
    if said or change == CREATE:
        return said
    return _status_refused(db, workspace_id, params)


def _as_the_keys_call(db: Session, workspace_id: Any, change: str, params: Mapping[str, Any]) -> Dict[str, Any]:
    """The key's call as its handler gets it (a new dict): no agent, no signer, the key's name server-set,
    a create that never renders, and topics that keep no claim the owner said them."""
    from modules.tools.execution.key_asks import the_asking_key

    asker = the_asking_key(db, workspace_id)
    sent = {key: value for key, value in params.items() if key not in SERVER_SET}
    sent[KEY_NAME] = (asker.name if asker is not None else None) or A_SERVER_KEY
    if change == TOPICS:
        return _plain_topics(sent)
    return {**sent, RENDER: False} if change == CREATE else sent


def _as_a_key_reads(change: str, out: Any) -> Any:
    """A submit's post as a key reads a post (``social_post_key_view``); every other answer as it is (create
    and update answer the compact post, which names no person)."""
    from modules.tools.discovery.social_post_key_view import post_as_a_key_reads

    if change != SUBMIT or not isinstance(out, dict) or not isinstance(out.get("post"), Mapping):
        return out
    return {**out, "post": post_as_a_key_reads(out["post"])}


def a_keys_social_write(change: str) -> Callable[[Handler], Handler]:
    """Wrap a Socials write's handler for a server key's turn (see the module); any other turn runs it as
    it is."""
    def decorate(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            if not _server_key_turn():
                return await handler(db, workspace_id, params)
            given = dict(params or {})
            refused = await run_in_threadpool(_refused, db, workspace_id, change, given)
            if refused:
                return {"success": False, "error": refused}
            sent = await run_in_threadpool(_as_the_keys_call, db, workspace_id, change, given)
            return _as_a_key_reads(change, await handler(db, workspace_id, sent))
        return wrapped
    return decorate


__all__ = ["A_SERVER_KEY", "CHANNEL_FIELDS", "CREATE", "KEY_EDITS", "KEY_NAME", "KEY_TOPICS_MAX", "NOT_EDITABLE",
           "NO_CHANNELS", "NO_CHART", "NO_RENDER", "NO_RENDER_SETTING", "RENDER_SETTINGS", "SUBMIT", "TITLE_TAKEN",
           "TOO_MANY_TOPICS", "TOPICS", "UPDATE", "a_keys_social_write", "the_keys_actor"]
