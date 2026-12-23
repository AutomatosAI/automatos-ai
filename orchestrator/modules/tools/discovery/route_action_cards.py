"""PRD-299 Wave 4: what the approval card of one of wave 4's actions names.

``subject_targets.resolve_targets`` names what a gated call acts on from the ids in its parameters, and asks
nobody about a thing that is not there (F091). The actions written so every route has one name their subject
by an id that table does not read (a Socials plan, an end user, a code project, a Site) or by none at all, so
each category's own module says what its card names, and this module asks them in turn:

- ``named_before_the_ids``: the names that need nothing the id table finds;
- ``named_after_the_ids``: the namers that are handed what the id table found and add to it (a knowledge
  write's Deliverable or template, a persona's agents, an agent's plugins).

A namer answers nothing for an action that is not its own, so one call is named by one of them at most.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, List, Optional, Tuple

logger = logging.getLogger(__name__)

Targets = Tuple[List[Any], List[Any]]


def _guarded(namer: Callable[..., Targets], db: Any, workspace_id: Any, params: Any,
             action: Optional[str]) -> Targets:
    """One category's ``(found, missing)``. A namer that raises names nothing, and nothing is asked."""
    from modules.tools.execution.subject_targets import COULD_NOT_NAME, Target

    try:
        return namer(db, workspace_id, params, action)
    except Exception:  # noqa: BLE001 — logged; a card that cannot name what it asks about is not raised
        logger.exception("[route-action-cards] could not name what %s acts on; nothing asked", action)
        return [], [Target("", None, "item", why=COULD_NOT_NAME)]


def named_before_the_ids(db: Any, workspace_id: Any, params: Any, action: Optional[str]) -> Targets:
    """``(found, missing)`` for the card of ``action``'s call, from the categories whose subject no id names."""
    from modules.tools.discovery.blog_status_key_writes import card_targets as post_status_card
    from modules.tools.discovery.dashboard_key_writes import card_targets as dashboard_card
    from modules.tools.discovery.end_user_key_writes import card_targets as end_user_card
    from modules.tools.discovery.intake_scrape_key_writes import card_targets as site_pages_card
    from modules.tools.discovery.knowledge_key_cards import knowledge_card_targets
    from modules.tools.discovery.site_key_writes import site_targets
    from modules.tools.discovery.social_plan_cards import plan_card_targets
    from modules.tools.discovery.social_post_tool_key_rules import card_targets as social_post_card

    found: List[Any] = [
        *end_user_card(db, workspace_id, params, action),   # an end user's fact deleted, an end user erased
        *site_targets(db, workspace_id, params, action),    # a key's new Site, or the Site it changes
    ]
    missing: List[Any] = []
    for named, gone in (
        plan_card_targets(db, workspace_id, action, params),            # a Socials plan or topic
        social_post_card(db, workspace_id, params, action),             # a Socials post's delete
        knowledge_card_targets(db, workspace_id, params, action),       # a code project, the Knowledge Graph
        _guarded(dashboard_card, db, workspace_id, params, action),     # a dashboard deleted or changed
        _guarded(post_status_card, db, workspace_id, params, action),   # a blog post's status change
        _guarded(site_pages_card, db, workspace_id, params, action),    # a key's read of a site's pages
    ):
        found, missing = [*found, *named], [*missing, *gone]
    return found, missing


def named_after_the_ids(db: Any, workspace_id: Any, params: Any, action: Optional[str], found: List[Any],
                        missing: List[Any]) -> Targets:
    """``(found, missing)`` with what a knowledge write and an agent's persona or plugins act on added."""
    from modules.tools.discovery.agent_config_cards import named_on_the_card as agent_config_named
    from modules.tools.discovery.knowledge_write_cards import named_on_the_card as knowledge_named

    found, missing = knowledge_named(db, workspace_id, params, action, found, missing)
    return agent_config_named(db, workspace_id, params, action, found, missing)


__all__ = ["named_after_the_ids", "named_before_the_ids"]
