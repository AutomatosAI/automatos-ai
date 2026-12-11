"""Socials content bank handlers (PRD-251B B8; PRD-299 Wave 4): change or delete one topic of a plan's bank.

Each runs what its ``/api/socials/plans/{plan_id}/topics/{topic_id}`` route runs (``api/socials_topics.py``),
through the same functions: the route's body model (``TopicFields``), then ``topics.update_with_pin`` (a change, and
a pin to a day or an unpin) or ``topics.delete_topic``. The bank refuses what it refuses a person: a fact without a
source, a title it already holds, anything on the plan's never-say list, a used topic pinned. With Socials off for
the workspace (D1) each refuses and changes nothing, and another workspace's plan or topic is one that is not
found. A server key's call is held to its rule (``social_topic_key_writes``: its own unused topics only), and the
topic it changes is read as ``social_plan_key_view.topic_for_this_turn`` gives it.
"""
from __future__ import annotations

from typing import Any, Dict

from modules.tools.discovery.social_plan_refs import failed, opened, plan_and_topic
from modules.tools.discovery.social_topic_key_writes import DELETE_TOPIC, UPDATE_TOPIC, held_to_the_keys_rule

REFS = ("plan_id", "topic_id")
NOTHING_TO_CHANGE = "Nothing to change: send the topic's fields to change (title, angle, facts, formats, pinned_on)."
INVALID = "Invalid topic, nothing saved. {problems}"
DELETED = "Deleted the topic '{title}' from the plan's content bank."


def _invalid(exc: Any) -> str:
    """A ``TopicFields`` ValidationError, read as one line (no ctx: it may hold the raised error)."""
    problems = "; ".join(f"{'.'.join(str(part) for part in error['loc']) or 'topic'}: {error['msg']}"
                         for error in exc.errors(include_context=False, include_url=False))
    return INVALID.format(problems=problems)


def _topic_fields(params: Dict[str, Any]) -> Dict[str, Any]:
    """The topic's own fields a call sends: no ids and nothing the server sets."""
    return {key: value for key, value in params.items() if key not in REFS and not key.startswith("_")}


@held_to_the_keys_rule(UPDATE_TOPIC)  # PRD-299 W4: a key's own unused topics only (social_topic_key_writes)
async def update_social_topic(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """Change the topic's title, angle, facts or formats, or pin it to a day (``pinned_on``; null unpins it), as
    ``PUT .../topics/{topic_id}`` does."""
    from pydantic import ValidationError

    from api.socials_topics import TopicFields
    from modules.socials import service, topics
    from modules.tools.discovery.social_plan_key_view import topic_for_this_turn

    _, refusal = opened(db, workspace_id)
    if refusal is not None:
        return refusal
    plan, topic, problem = plan_and_topic(db, workspace_id, params)
    sent = _topic_fields(params)
    if problem or not sent:
        return failed(problem or NOTHING_TO_CHANGE)
    try:
        fields = TopicFields.model_validate(sent).model_dump(exclude_unset=True)
        changed = topics.update_with_pin(db, plan, topic.id, fields)
    except ValidationError as exc:
        return failed(_invalid(exc))
    except service.SocialsError as exc:
        db.rollback()
        return failed(str(exc))
    db.commit()
    db.refresh(changed)
    return {"success": True, "topic": topic_for_this_turn(changed.to_dict()),
            "message": f"Changed {', '.join(sorted(sent))} of the topic '{changed.title}'."}


@held_to_the_keys_rule(DELETE_TOPIC)  # PRD-299 W4: a key's own unused topic, held to its rule after the yes
async def delete_social_topic(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """Delete the topic from the plan's content bank (``topics.delete_topic``), as ``DELETE .../topics/{topic_id}``
    does."""
    from modules.socials import topics

    _, refusal = opened(db, workspace_id)
    if refusal is not None:
        return refusal
    plan, topic, problem = plan_and_topic(db, workspace_id, params)
    if problem:
        return failed(problem)
    topic_id, title = str(topic.id), topic.title
    topics.delete_topic(db, plan, topic.id)
    db.commit()
    return {"success": True, "topic_id": topic_id, "plan_id": str(plan.id), "message": DELETED.format(title=title)}


__all__ = ["delete_social_topic", "update_social_topic"]
