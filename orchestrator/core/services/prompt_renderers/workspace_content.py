"""Renderers for calibration, check-ins and social posts (PRD-294 §4.2, rows 30, 31 and 33).

* ``calibration``: ``calibration_call``: the given text filled with the case's limits and language, then the
  answer's shape; the case's sources as the user message.
* ``check-in-rules``: Auto's workspace check-in as the runner builds it: ``workspace_check_in`` (the case's
  signals and titles, the given text last) over the window a first check-in has, as the task of the ``check_in``
  context built in the operator's workspace (``runner.check_in_context``), then the start message. The suggestion
  tool goes in ``tools``; its calls are shown, never run.
* ``socials-compose``: the composer's system prompt (``compose._system``) with the given text, its notes chosen
  from the case's material as the composer chooses them from its own, and the platform's built-in Socials
  skills; the material as written as the user message.
"""
from __future__ import annotations

import json
from typing import Any, Mapping
from uuid import UUID

from core.services.prompt_renderers.call import RenderedCall, placeholders_of, system_user, workspace_session


async def render_calibration(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """Calibration: ``text`` filled in and the answer's shape, then the sources."""
    from services.calibration.prompt import calibration_call

    messages = calibration_call(text, case["sources"], **placeholders_of("calibration", case))
    return RenderedCall(messages=tuple(messages))


async def render_check_in_rules(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """Auto's workspace check-in, ``text`` its rules, built in the workspace; its tools beside it."""
    from modules.proactive import check_in_window
    from services.proactive import runner
    from services.proactive.prompts import start_message, workspace_check_in

    now = runner._now()
    task = workspace_check_in(text, case["signals"], check_in_window(None, now), now, case["open_titles"],
                              case["hidden_titles"])
    llm = runner.heartbeat_llm(UUID(str(workspace_id)), None)
    with workspace_session() as db:
        context = await runner.check_in_context(db, runner.AUTO, workspace_id, task, llm)
    return RenderedCall(messages=system_user(context.system_prompt, start_message(now)),
                        tools=tuple(context.tools or ()))


def _compose_context(material: Mapping[str, Any], skills: Mapping[str, str]) -> Any:
    """What the composer's notes are chosen from, read back from the material it sends."""
    from modules.socials.compose import ComposeContext

    return ComposeContext(
        brief=material.get("brief", ""), format=material.get("format"), channels=material.get("channels") or (),
        templates=material.get("templates") or (), candidates=material.get("candidate_sources") or (),
        skills=skills, template_id=material.get("template_id"), length_seconds=material.get("length_seconds"),
        visual_slots=tuple(material.get("visual_slots") or ()),
        recent_openings=tuple(material.get("recent_openings") or ()),
        voice_examples=tuple(material.get("voice_examples") or ()),
        current_take=material.get("current_take") or {}, given_fields=material.get("given_fields") or {},
    )


async def render_socials_compose(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """A social post's draft: the system prompt with ``text`` and its notes, then the material as written."""
    from api.socials_compose import builtin_skills
    from modules.socials.compose import _system

    with workspace_session() as db:
        skills = builtin_skills(db)
    system = _system(_compose_context(json.loads(case["material"]), skills), text)
    return RenderedCall(messages=system_user(system, case["material"]))
