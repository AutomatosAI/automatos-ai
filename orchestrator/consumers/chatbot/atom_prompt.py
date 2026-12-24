"""The ATOM chat path's prompt, memory and attachments (PRD-68, PRD-127, F232).

These were the body of ChatService._prepare_atom_path, which had grown to 101
lines. F232 adds the product facts that the full path's ProductFactsSection
renders. ATOM skips the sections, and a short question ("can Hana use it from
home?") is exactly the kind of turn that takes this path.
"""
from __future__ import annotations

import logging
from datetime import datetime
from functools import partial
from typing import Any, Dict, List, Optional

from consumers.chatbot.together import together
from core.services.prompt_contracts import fill_prompt
from core.services.prompt_registry import live_prompt
from modules.context.remembered_figures import labels_what_is_remembered  # F316 (night 9b)

logger = logging.getLogger(__name__)


def _last_user_text(messages: List[Dict[str, Any]]) -> Any:
    return next(
        (m.get("content", "") for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "user"),
        "",
    )


@labels_what_is_remembered  # F316 (night 9b): a remembered figure is never today's
async def atom_memory_block(orchestrator: Any, messages: List[Dict[str, Any]], *, workspace_id: Any,
                            agent_id: Any, widget_mode: bool, viewer_subject_id: Any) -> str:
    """The owner's standing rules (PRD-256 FX-015: every turn, as the full path's section) and the
    "What you remember about this user" block; "" when there is nothing to add. The two are read at the
    same time: each reads the memory store on its own, neither the turn's database session."""
    from modules.context.sections.memory import standing_rules_block

    rules, recalled = await together(
        partial(standing_rules_block, workspace_id, viewer_subject_id=viewer_subject_id, widget_mode=widget_mode),
        partial(_recalled_block, orchestrator, messages, workspace_id=workspace_id, agent_id=agent_id,
                widget_mode=widget_mode, viewer_subject_id=viewer_subject_id),
    )
    return (f"\n\n{rules}\n" if rules else "") + recalled


async def _recalled_block(orchestrator: Any, messages: List[Dict[str, Any]], *, workspace_id: Any,
                          agent_id: Any, widget_mode: bool, viewer_subject_id: Any) -> str:
    """The "What you remember about this user" block, or "" when there is nothing to add."""
    manager = getattr(orchestrator, "memory_manager", None) if orchestrator else None
    user_msg = _last_user_text(messages)
    if not user_msg or not manager:
        return ""
    try:
        result = await manager.retrieve_memories(
            workspace_id=str(workspace_id),
            agent_id=agent_id,
            query=user_msg if len(user_msg) > 5 else "user context",
            widget_mode=widget_mode,
            # PRD-206 S7: Q7 private-scope guard needs the viewer.
            viewer_subject_id=viewer_subject_id,
        )
    except Exception:
        logger.exception("[PRD-68] ATOM memory retrieval failed; the turn goes on without memories")
        return ""
    if not (result and result.formatted_context):
        return ""
    logger.info("[PRD-68] ATOM memory: %d memories injected", len(result.memories))
    return f"\n\n## What you remember about this user:\n{result.formatted_context}\n"


def time_of_day(now: Optional[datetime] = None) -> str:
    """The greeting for the hour (UTC, as the ATOM prompt always used)."""
    hour = (now or datetime.utcnow()).hour
    return "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"


async def todays_line_off_loop(db: Any, workspace_id: Any) -> str:
    """Today's date in the workspace's zone (``services.todays_date``), read on a worker thread:
    the zone is a database read, and a pool wait on the event loop stops the process (F105). It reads on
    the turn's own session, so a Stop waits for it: that session is closed as the turn ends."""
    from services.off_the_loop import off_the_loop
    from services.todays_date import today_line

    return await off_the_loop(today_line, db, workspace_id)


def atom_system_prompt(metadata: Any, *, identity: str, memory_block: str, facts: str,
                       today: Optional[str] = None) -> str:
    """The ATOM system prompt: who the agent is, how it talks and, since F232,
    what Automatos is in this workspace (``facts``, empty on a widget turn). F323
    (night 9b): it carried no date, and Auto searched the web for "current date"
    (chat 32bb645f); it now says today's date. F337 (night 10): in the workspace's
    zone (``today``, from :func:`todays_line_off_loop`) as the full path's
    DatetimeContextSection does, so late on a Sunday in London is Monday, not UTC's
    Sunday; UTC without one. The greeting stays on the UTC hour. PRD-264 EUAI-11a: it ends with
    the platform rule that the agent answers truthfully that it is an AI, after the persona, so
    a persona can't remove it. The workspace's public name is not known on this path, so the rule
    names no one (FR-15).

    PRD-294 §4.2: the text is the live version of the stored prompt "auto-short-reply", and the owner's
    rules the live "auto-owner-rules", read here so a version made live is in the next prompt; the
    AI-identity rule is appended by code after them, so no saved version removes it. On a cache miss the
    registry reads the database: the chat runs this on a worker thread."""
    from modules.context.ai_identity_rule import with_ai_identity_rule
    from services.brief_facts import auto_owner_rules
    from services.todays_date import today_line

    description = str(metadata.description).strip() if metadata.description else ""
    description_block = f"\n\n## Agent Description\n{description}\n" if description else ""
    persona_block = f"\n\n{metadata.persona}\n" if metadata.persona else ""
    facts_block = f"\n\n{facts}\n" if facts else ""
    # F322 and F327 (night 9b): the owner's turns, not a widget visitor's, carry Auto's rules on their facts.
    owner_block = f"\n\n## What I Avoid\n{auto_owner_rules()}\n" if facts else ""
    short_reply = live_prompt("auto-short-reply")
    prompt = fill_prompt(
        "auto-short-reply", short_reply.text,
        name=metadata.name, greeting=time_of_day(), today=today or today_line(None, None), identity=identity,
        description_block=description_block, persona_block=persona_block, facts_block=facts_block,
        owner_block=owner_block, memory_block=memory_block,
    )
    return with_ai_identity_rule(prompt, None)


async def resolve_atom_attachments(db: Any, llm_messages: List[Dict[str, Any]], attachment_ids: List[str], *,
                                   workspace_id: Any, model_id: Optional[str], llm_manager: Any = None) -> None:
    """PRD-127: put the turn's attachments into its last user message. The full
    path's ContextService.build_context does this; ATOM bypasses it. On your own model server the
    row for the call's route says whether the model reads images (PRD-285 §5.7). A model that can't
    read images is told they were not shown (PRD-310), never left to guess."""
    from uuid import UUID

    from modules.attachments.resolver import (
        AttachmentResolver,
        VisionNotSupportedError,
        build_vision_unavailable_marker,
        inject_parts_into_last_user_message,
    )

    try:
        parts, failures = await AttachmentResolver(db_session=db).resolve(
            attachment_ids=[UUID(a) for a in attachment_ids],
            workspace_id=UUID(str(workspace_id)),
            model_id=model_id or "", llm_manager=llm_manager,
        )
        if parts:
            inject_parts_into_last_user_message(llm_messages, parts)
            logger.info("[PRD-127] ATOM path: resolved %d attachment parts from %d ids",
                        len(parts), len(attachment_ids))
        if failures:
            # PRD-223 S0.3: the unavailable-marker part is already in `parts`,
            # so the model will say what it cannot see.
            logger.warning("[PRD-223] ATOM path: %d attachment(s) unavailable", len(failures))
    except VisionNotSupportedError as err:  # PRD-310: told, never dropped unsaid
        logger.warning("[PRD-127] ATOM vision not supported: %s", err)
        inject_parts_into_last_user_message(llm_messages, [build_vision_unavailable_marker()])
    except Exception:
        logger.exception("[PRD-127] ATOM attachment resolution failed")
