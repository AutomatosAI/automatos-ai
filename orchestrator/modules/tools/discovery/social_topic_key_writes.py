"""PRD-299 Wave 4 (socials): what a server key holding socials:write changes in a Socials plan's content bank.

The owner's decision: a key changes or deletes only topics it added itself that are still unused. Wave 3 let a key
add topics, recorded as the key's (``social_key_writes``: the key never changes a topic someone else put there),
so on a server key's turn:

- ``platform_update_social_topic`` changes, pins or unpins a topic of the workspace's plan whose ``created_by`` is
  the key's ``sdk:<key id>`` and that no post was made from; any other is refused with a sentence and left as it
  was. Its title, angle and fact texts keep no claim that the owner said them
  (``said_instructions.without_unsaid_attributions``), as a key's added topics do. It runs on the call: a draft
  idea in the bank posts nothing.
- ``platform_delete_social_topic`` asks for confirmation in the registry, so it waits for a person. Before anybody
  is asked, the call is put to ``key_rule`` (``modules.tools.execution.key_pre_ask``): the plan and the topic are
  the workspace's (else not found), and the topic is the key's own and unused. The handler holds the rule again
  on the run after the yes (``held_to_the_keys_rule``).

A topic a key changes is read back as ``social_plan_key_view.topic_for_this_turn`` gives it: no ``created_by``.
Every other turn runs each handler as it is.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional, Tuple

from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.social_plan_refs import failed, opened, plan_and_topic

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]
Judged = Tuple[Optional[Dict[str, Any]], Dict[str, Any]]

UPDATE_TOPIC, DELETE_TOPIC = "platform_update_social_topic", "platform_delete_social_topic"
TEXT_FIELDS = ("title", "angle")
NOT_THE_KEYS = ("A server key changes only the topics it added itself; a person or research added this one, so a "
                "person changes it in Studio. Nothing was changed.")
USED = ("A post was made from this topic, so it stays as it is: a server key changes only its own unused topics. "
        "Nothing was changed.")
COULD_NOT_CHECK = "This call could not be checked, so nothing was changed or asked. Try again."


def the_keys_mark() -> Optional[str]:
    from core.security.surface import server_key_principal, server_key_turn

    return server_key_principal() if server_key_turn() else None


def _plain(text: Any) -> Any:
    from modules.tools.discovery.said_instructions import without_unsaid_attributions

    return without_unsaid_attributions(text, ()) if isinstance(text, str) else text


def plain_topic_fields(params: Mapping[str, Any]) -> Dict[str, Any]:
    """A key's topic change (a new dict) whose title, angle and fact texts keep no claim the owner said them."""
    out = {**params, **{field: _plain(params[field]) for field in TEXT_FIELDS if field in params}}
    if isinstance(params.get("facts"), list):
        out["facts"] = [{**fact, "text": _plain(fact.get("text"))} if isinstance(fact, Mapping) else fact
                        for fact in params["facts"]]
    return out


def judged(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Judged:
    """(the refusal or None, the call the handler is given) for a key's topic call: Socials on, the plan and the
    topic the workspace's, the topic the key's own and unused."""
    _, refusal = opened(db, workspace_id)
    if refusal is not None:
        return refusal, params
    _plan, topic, problem = plan_and_topic(db, workspace_id, params)
    if problem:
        return failed(problem), params
    if not topic.created_by or topic.created_by != the_keys_mark():
        return failed(NOT_THE_KEYS), params
    if topic.used_at is not None:
        return failed(USED), params
    return None, (plain_topic_fields(params) if action == UPDATE_TOPIC else params)


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule for a key's call of ``action``, before anybody is asked: None when it may be asked about, or the
    refusal that is the call's answer. Fails closed."""
    try:
        return (await run_in_threadpool(judged, db, workspace_id, action, dict(params or {})))[0]
    except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
        logger.exception("[prd299-social-topics] could not check a key's %s", action)
        return failed(COULD_NOT_CHECK)


def held_to_the_keys_rule(action: str) -> Callable[[Handler], Handler]:
    """Wrap ``action``'s handler: on a server key's turn the call meets the key's rule (again, after a yes) and the
    handler is given the call it judged, with nothing the server sets taken from it; every other turn is the
    handler's."""
    def decorate(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            if the_keys_mark() is None:
                return await handler(db, workspace_id, params)
            sent = {key: value for key, value in (params or {}).items() if not str(key).startswith("_")}
            try:
                refusal, call = await run_in_threadpool(judged, db, workspace_id, action, sent)
            except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
                logger.exception("[prd299-social-topics] could not check a key's %s", action)
                return failed(COULD_NOT_CHECK)
            return refusal if refusal is not None else await handler(db, workspace_id, call)
        return wrapped
    return decorate


__all__ = ["COULD_NOT_CHECK", "DELETE_TOPIC", "NOT_THE_KEYS", "UPDATE_TOPIC", "USED", "held_to_the_keys_rule",
           "judged", "key_rule", "plain_topic_fields", "the_keys_mark"]
