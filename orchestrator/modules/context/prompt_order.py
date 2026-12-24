"""Where a prompt's changing parts go, so that the provider's prompt cache keeps the rest.

A provider reads a request from its cache up to the first byte that differs from an earlier one.
``ContextService`` puts the stable blocks (identity, skills, the task) first in the system prompt and
the ones that change from turn to turn (``VOLATILE_SECTIONS``) last. In a chat the history follows
the system prompt, so a changed block there still made the provider read the whole history again.

``volatile_after_history`` moves those blocks, word for word, to a system message of their own just
before the person's last message: the system prompt and the history are then the same bytes as on
the turn before. The system prompt keeps its stable blocks and what is appended after every block
(the platform's AI rule).

The prompt keeps its one system message when:

* the call goes to your own model server, whose chat template may take system text only at the
  start (``core.llm.own_server_messages``), or the build names no model to call;
* the route has one place for system text: Gemini, and Claude or Gemini through OpenRouter. A later
  system message is folded back into the system prompt there, so moving the blocks would save
  nothing and put them after the platform's AI rule;
* there is no history yet: nothing would be kept that is not kept already;
* the agent is the Auto CTO, whose turn replaces the whole system prompt with its own.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Optional, TypeVar

from modules.context.sections import SectionContext
from services.agent_org_chart import GLOBAL_CTO_SLUG

BLOCK_JOIN = "\n\n"

# PRD-201 S4: sections whose rendered content changes per-turn or per-query.
# They render AFTER the cache-stable prefix so a change in them never
# invalidates the cached static blocks (identity/skills/catalog). ``datetime``
# changes every turn (the canonical volatile block); ``memory``/``business_graph``
# are query-dependent; ``conversation`` renders no system text at all. Every
# other section is treated as cache-stable.
VOLATILE_SECTIONS = frozenset(
    {
        "datetime_context",
        "platform_actions",      # semantic routing re-ranks the catalog against each turn's query
        "documents_inventory",   # F085-B: counts move every time an agent saves a report
        "memory",
        "business_graph",
        "field_memory",
        "planning_history",
        "conversation",
    }
)

# How the names of the models start, after the vendor, whose later system messages OpenRouter folds
# into the system prompt. "auto" is its own choice of model, which may be one of them.
_FOLDED_BY_OPENROUTER = ("claude", "gemini", "auto")

# A frozen dataclass with ``included``, ``system_prompt`` and ``cacheable_prefix``.
Assembly = TypeVar("Assembly")


def calls_your_own_server(llm_manager: Any) -> bool:
    """Whether the build's call goes to your own model server. False with no manager."""
    from core.llm.model_size import is_own_server  # the LLM stack loads on first use, not with this module

    return is_own_server(getattr(getattr(llm_manager, "config", None), "provider", None))


def _folds_system_text(provider: Any, model: str) -> bool:
    """Whether the route joins every system message into the one system prompt."""
    from core.llm.model_size import provider_slug  # the LLM stack loads on first use, not with this module

    slug = provider_slug(provider)
    if slug != "openrouter":
        return slug == "google"
    return model.lower().rsplit("/", 1)[-1].startswith(_FOLDED_BY_OPENROUTER)


def _takes_late_system_text(ctx: SectionContext) -> bool:
    """Whether this turn's request may carry a system message after the conversation has started."""
    llm_manager = ctx.kwargs.get("llm_manager")
    config = getattr(llm_manager, "config", None)
    model = getattr(config, "model", None)
    if not isinstance(model, str) or not model or calls_your_own_server(llm_manager):
        return False
    if _folds_system_text(getattr(config, "provider", None), model):
        return False
    return getattr(ctx.agent, "slug", None) != GLOBAL_CTO_SLUG


def _place_after_history(messages: list[dict[str, Any]]) -> Optional[int]:
    """The index of the last user message, or None when nothing was said before it."""
    last = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"), 0)
    return last or None


def volatile_after_history(
    ctx: SectionContext, assembly: Assembly, messages: list[dict[str, Any]],
) -> tuple[Assembly, list[dict[str, Any]]]:
    """``assembly`` and ``messages`` with the turn's changing blocks moved out of the system prompt
    to just before the last user message; both as given when the turn keeps one system message.
    Neither argument is changed."""
    place, stable = _place_after_history(messages), assembly.cacheable_prefix
    if place is None or not stable or not _takes_late_system_text(ctx):
        return assembly, messages
    volatile = BLOCK_JOIN.join(
        section.content for section in assembly.included if section.content and section.name in VOLATILE_SECTIONS
    ).rstrip()
    moved = f"{stable}{BLOCK_JOIN}{volatile}"
    if not volatile or not assembly.system_prompt.startswith(moved):
        return assembly, messages
    system_prompt = stable + assembly.system_prompt[len(moved):]
    late = {"role": "system", "content": volatile}
    return (
        dataclasses.replace(assembly, system_prompt=system_prompt),
        [*messages[:place], late, *messages[place:]],
    )


__all__ = ["VOLATILE_SECTIONS", "calls_your_own_server", "volatile_after_history"]
