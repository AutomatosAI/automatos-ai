"""The tools of a short (ATOM) chat turn: the one dispatcher, and the actions named for it.

Ranking the platform's actions against the message needs an embedding, up to a few seconds when the
provider is slow. While the dispatcher's list of actions is the same on every turn (the default,
``turn_narrowing.enum_is_cache_stable``) the ranking decides nothing but one late line of the prompt,
"Most relevant actions for this request". So the tools are ready at once, the ranking runs beside the
rest of the turn's preparation, and ``names_the_ranked_actions`` collects it just before that line is
written. A greeting, a thank-you or a goodbye is not ranked at all: every action stays callable.

A few promoted actions are pinned and carry schemas of their own beside the dispatcher
(``modules.tools.first_class_tools``). Every other promoted action is in the dispatcher's list, as on
the full path, so a short turn can call it too. Both are then trimmed to what the workspace's plan
includes (``within_the_plan``), again as on the full path.

A turn that must answer in text only (a proactive opener) holds no tools and ranks nothing.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
from typing import Any, Dict, List, Optional, Tuple

from consumers.chatbot.small_talk import is_small_talk
from consumers.chatbot.turn_work import turn_task

logger = logging.getLogger(__name__)

TRACE = "short-turn"

Ranked = Tuple[Optional[List[str]], Optional[str], bool]   # the actions, why there are none, whether they are pins
NOT_RANKED: Ranked = (None, None, False)


@dataclasses.dataclass(frozen=True)
class AtomTools:
    """What a short turn is offered, and the ranking still being made for its late line."""

    tools: List[Dict[str, Any]]
    is_super_admin: bool = False
    ranking: Optional["asyncio.Task[Ranked]"] = None


async def _rank(latest_text: str, is_super_admin: bool, workspace_id: Optional[str]) -> Ranked:
    """The same ranking and the same fallback as the full path's (closed pins, never the full list
    by accident). A turn keeps its ranking per workspace: the same ``workspace_id`` text as the rest of
    the turn's preparation passes makes it one ranking, not two."""
    from modules.tools.tool_router import _narrow_dispatcher_actions_async

    return await _narrow_dispatcher_actions_async(
        latest_text, is_admin=False, is_super_admin=is_super_admin, workspace_id=workspace_id)


def _dispatcher(ranked: Ranked, is_super_admin: bool) -> Dict[str, Any]:
    """``platform_execute``. Building it with a ranking also notes that ranking for the late line
    (``turn_narrowing.publish_narrowed_actions``), in the task that calls this."""
    from modules.context.sections.tools import _pinned_names
    from modules.tools.discovery.action_registry import get_action_registry

    allowed, _reason, from_pins = ranked
    registry = get_action_registry()
    beside = _pinned_names(registry)
    if from_pins and allowed:   # the fallback's own few actions stay callable by name here
        beside = beside - set(allowed)
    return registry.to_dispatcher_schema(
        exclude_admin=True,
        exclude_promoted=False,
        allowed_names=allowed,
        include_super_admin=is_super_admin,
        exclude_names=beside,
    )


async def atom_tools(latest_text: str, *, is_super_admin: bool, text_only: bool,
                     workspace_id: Optional[str]) -> AtomTools:
    """The dispatcher for this turn, so a short question about the platform can still be answered
    from it, ranked for the chat's workspace. A dispatcher that could not be built leaves the turn
    without tools, said in the log."""
    from modules.tools.turn_narrowing import clear_narrowed_actions, enum_is_cache_stable

    clear_narrowed_actions()   # never an earlier turn's
    if text_only:
        return AtomTools([])
    try:
        if not enum_is_cache_stable():   # the ranking is the list itself: it cannot come later
            return AtomTools([_dispatcher(await _rank(latest_text, is_super_admin, workspace_id), is_super_admin)])
        tools = [_dispatcher(NOT_RANKED, is_super_admin)]
    except Exception:  # noqa: BLE001 — the turn still answers, without tools
        logger.exception("[chat] the short turn's dispatcher could not be built; the turn has no tools")
        return AtomTools([])
    if is_small_talk(latest_text):
        return AtomTools(tools)
    return AtomTools(tools, is_super_admin, turn_task(_rank(latest_text, is_super_admin, workspace_id)))


async def names_the_ranked_actions(atom: Optional[AtomTools]) -> None:
    """Collect the ranking ``atom_tools`` started and note it for the prompt's late line. A ranking
    that failed costs the turn that line and nothing else."""
    if atom is None or atom.ranking is None:
        return
    try:
        _dispatcher(await atom.ranking, atom.is_super_admin)
    except Exception:  # noqa: BLE001 — the line is a hint; every action is callable without it
        logger.exception("[chat] a short turn's actions could not be ranked; its prompt names none")


def within_the_plan(tools: List[Dict[str, Any]], workspace_id: Any, db: Any) -> List[Dict[str, Any]]:
    """``tools`` without the actions of a capability family the workspace's plan turns off, whether an
    action has a schema of its own or is a name in the dispatcher's list. One read of the plan for both."""
    from modules.tools.tool_router import _apply_tier_exposure

    return _apply_tier_exposure(db, workspace_id, tools, TRACE)


__all__ = ["AtomTools", "atom_tools", "names_the_ranked_actions", "within_the_plan"]
