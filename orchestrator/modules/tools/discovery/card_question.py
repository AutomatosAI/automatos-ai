"""PRD-256 FX-008 (B2, F388): an approval card says what it approves.

Night 12, every owner-only card said a verb and no more ('change an agent', 'start a
mission'), and ``question_md`` was empty on every one: CLUB DESK's description was wiped
through a card that said 'change an agent' (A462). The card's question now carries the
subject and the change (``owner_only._ask`` stores it on the grant and in the chat card):
- an agent, ticket, tool or setting change: each changed field, 'field: from → to', the
  current value read from the workspace's row, the new one from the call;
- a new mission: its goal and the steps the owner gave;
- approving or cancelling a mission: its title and its ticket number;
- a Composio send: every recipient (to, cc, bcc), the subject, the body's first line, each
  attachment and every other field it carries (P256-FIX-RVW-26, ``card_question_sends``); the
  AI line an agent's send starts with on its own line before the first (PRD-264 EUAI-07);
- FX-010: a heartbeat's fields, an agent's skills or plugins before and after, a new
  playbook's name and purpose, a playbook's timer, or what a delete takes for good;
- P256-FIX-RVW-14: a timer set through a playbook update, and a plugin or skill taken
  from (or, edited, moved for) every agent of the workspace, naming them;
- P256-FIX-RVW-23: an agent's timer: the agent, when it runs, its delivery and its brief;
- P256-FIX-RVW-28: a cli agent made: its name, 'runtime: cli', the session's CLI and model,
  its description and its prompt's first line;
- P256-FIX-T4: a playbook run: the playbook, each input it is given and its "wait for me".
- P256-FIX-N13-7: a mission's plan changed: the mission, each step's change and the check.
- P256-FIX-N14-7: a skill made: its name, what it does and its instructions' first line.
- P256-FIX-N17-11: a blog post: whether it goes live, its excerpt, category, tags, first line and
  length; a social post sent for approval: the post, its channels, caption and time, the note.
- PRD-299 Wave 4: a Mission from a plan, a Mission saved as a Playbook, a scheduled task resumed
  (``card_question_mission_moves``).

The question is what the owner reads before the click; the click still runs the exact
call it was asked about (the grant's params hash). A question that cannot be read in
full falls back to its first line: the ask itself always stands.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List

from modules.tools.discovery import card_question_agents as agents
from modules.tools.discovery import card_question_apps as apps
from modules.tools.discovery import card_question_intake_blog as intake_blog
from modules.tools.discovery import card_question_mission_moves as mission_moves
from modules.tools.discovery import card_question_plans as plans
from modules.tools.discovery import card_question_publish as publish
from modules.tools.discovery import card_question_playbooks as playbooks
from modules.tools.discovery import card_question_rows as rows
from modules.tools.discovery import card_question_sends as sends
from modules.tools.discovery import card_question_site as site_cards
from modules.tools.discovery import card_question_skill_create as skill_create
from modules.tools.discovery import card_question_skills as skills
from modules.tools.discovery import card_question_social_plans as social_plans
from modules.tools.discovery import card_question_timers as timers
from modules.tools.discovery.card_question_text import question, said_line, shown, value_line

logger = logging.getLogger(__name__)

Lines = Callable[[Any, Any, str, Dict[str, Any]], List[str]]

STEPS = "steps:"
STEP = "  {n}. {step}"
NO_STEPS = "steps: none given; the mission's planner drafts them"
STAFFED = "{agent} does: {does}"
# A Composio send's subject and body, by the names its actions use (its recipients: card_question_sends).
SUBJECT_KEYS = ("subject", "title")
BODY_KEYS = ("body", "message", "text", "content", "commentary", "markdown_text", "caption")
FIRST_LINE = "first line"
AI_NOTICE = "AI notice"   # PRD-264 EUAI-07: the line an agent's send starts with
SEND_FIELDS = (("subject", SUBJECT_KEYS), (FIRST_LINE, BODY_KEYS))


def platform_question(db: Any, workspace_id: Any, action: str, params: Dict[str, Any], act: str) -> str:
    """The card's question for a platform action: ``act``, then what the call changes."""
    lines: List[str] = []
    reader = READERS.get(action)
    if reader is not None:
        try:
            lines = reader(db, workspace_id, action, params)
        except Exception:  # noqa: BLE001 — the ask stands on its first line
            logger.exception("[card_question] could not read what %s changes", action)
    return question(act, lines)


def send_question(act: str, params: Any) -> str:
    """The card's question for a Composio send: ``act``, then everyone it goes to (each
    address, uncut), about what, the body's first line, the files it carries and every
    other field of the call (P256-FIX-RVW-26)."""
    params = params if isinstance(params, dict) else {}
    lines, used = sends.recipient_lines(params), set(sends.SHOWN_KEYS)
    for label, keys in SEND_FIELDS:
        key = first_key(params, keys)
        if key is not None:
            used.add(key)
            said = params[key]
            lines.extend(body_lines(said) if label == FIRST_LINE else [said_line(label, said)])
    return question(act, [*lines, *sends.attachment_lines(params), *sends.other_lines(params, used)])


def body_lines(body: Any) -> List[str]:
    """The card's lines for a send's body: its first line, and before it, on a line of its own,
    the AI line every agent's send starts with (PRD-264 EUAI-07), so the owner sees both what
    goes out at the top and how the message itself begins."""
    from modules.policy.ai_disclosure import split_send_notice

    notice, rest = split_send_notice(str(body).strip())
    first = said_line(FIRST_LINE, _first_line(rest))
    return [said_line(AI_NOTICE, notice), first] if notice else [first]


def first_key(params: Dict[str, Any], keys: tuple) -> Any:
    """The first of ``keys`` the call fills, or None."""
    return next((key for key in keys if params.get(key) not in (None, "", [])), None)


def mission_create_lines(params: Dict[str, Any]) -> List[str]:
    """A new mission's goal, the owner's steps in order, and who does what."""
    lines = [said_line("goal", params.get("goal"))]
    steps = [step for step in _listed(params.get("steps")) if str(step).strip()]
    if steps:
        lines.append(value_line(STEPS))
        lines.extend(STEP.format(n=number, step=shown(step)) for number, step in enumerate(steps, 1))
    else:
        lines.append(value_line(NO_STEPS))
    for entry in _listed(params.get("staffing")):
        if isinstance(entry, dict) and entry.get("agent"):
            lines.append(value_line(STAFFED.format(agent=shown(entry["agent"]), does=shown(entry.get("does")))))
    return lines


def _first_line(value: Any) -> str:
    text = str(value).strip()
    return text.splitlines()[0] if text else ""


def _listed(value: Any) -> List[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


READERS: Dict[str, Lines] = {
    "platform_update_agent": lambda db, ws, action, params: rows.agent_lines(db, ws, params),
    "platform_assign_tool_to_agent": rows.tool_lines,
    "platform_unassign_tool_from_agent": rows.tool_lines,
    "platform_update_task": lambda db, ws, action, params: rows.task_lines(db, ws, params, gives_the_card=True,
                                                                           rebriefs=True),  # N17-1
    "platform_update_task_status": lambda db, ws, action, params: rows.task_lines(db, ws, params),
    "platform_update_system_setting": lambda db, ws, action, params: rows.setting_lines(db, params),
    "platform_create_mission": lambda db, ws, action, params: mission_create_lines(params),
    "platform_approve_mission": lambda db, ws, action, params: rows.mission_lines(db, ws, params),
    "platform_cancel_mission": lambda db, ws, action, params: rows.mission_lines(db, ws, params),
    # FX-010: every agent-setting change, and a playbook made, timed or deleted (Decision D1, amended).
    "platform_configure_agent_heartbeat": agents.heartbeat_lines,
    "platform_delete_agent": agents.delete_agent_lines,
    "platform_assign_skill_to_agent": agents.skill_lines,
    "platform_unassign_skill_from_agent": agents.skill_lines,
    "platform_assign_plugin_to_agent": agents.plugin_lines,
    "platform_create_playbook": playbooks.create_lines,
    "platform_schedule_playbook": playbooks.schedule_lines,
    "platform_delete_playbook": playbooks.delete_lines,
    # P256-FIX-RVW-14: a timer through an update; a plugin or skill taken from every agent.
    "platform_update_playbook": playbooks.update_lines,
    "platform_uninstall_plugin": skills.uninstall_plugin_lines,
    "platform_delete_workspace_skill": skills.delete_skill_lines,
    "platform_update_skill": skills.update_skill_lines,
    # P256-FIX-RVW-23: an agent's timer: the agent, when, how it is delivered, the brief.
    "platform_schedule_task": timers.schedule_task_lines,
    # P256-FIX-RVW-28: a cli agent made: its name, 'runtime: cli', the session's CLI and model, its prompt.
    "platform_create_agent": agents.create_agent_lines,
    # P256-FIX-T4: a playbook run from the chat: the playbook, its inputs, its "wait for me".
    "platform_execute_playbook": playbooks.run_lines,
    # P256-FIX-N13-7: a mission's plan changed from the chat: the mission, each step's change, the check.
    "platform_update_mission_plan": plans.plan_lines,
    # P256-FIX-N14-7: a skill made from the chat: its name, what it does, its instructions' first line.
    "platform_create_workspace_skill": skill_create.create_skill_lines,
    # P256-FIX-N17-11 (F443): a blog post (live or a draft) and a social post sent for approval, shown.
    "platform_publish_blog_post": publish.blog_lines,
    "platform_submit_social_post": publish.social_submit_lines,
    # PRD-286 Wave 4 (US-401): an app disconnected from the chat: the app, and the agents that keep it.
    "platform_disconnect_app": apps.disconnect_lines,
    # PRD-299 Wave 4: a Socials plan created, resumed or ended, or researched now: the plan and what will happen.
    "platform_create_social_plan": social_plans.plan_lines,
    "platform_set_social_plan_status": social_plans.plan_lines,
    "platform_run_social_plan_research": social_plans.plan_lines,
    # PRD-299 Wave 4: the onboarding build (its profile) and a blog post's status (its title, from and to).
    "platform_plan_intake_build": intake_blog.plan_build_lines,
    "platform_set_blog_post_status": intake_blog.post_status_lines,
    # PRD-299 Wave 4: a Mission from a plan (its goal and steps), a Mission saved as a Playbook (the Mission and
    # the Playbook's name), a scheduled task resumed (its schedule, its agent, its status from and to).
    "platform_import_mission_plan": mission_moves.import_plan_lines,
    "platform_save_mission_as_playbook": mission_moves.save_as_playbook_lines,
    "platform_update_scheduled_task_status": mission_moves.resume_lines,
    # PRD-322 US-304: Zero-to-Site bootstrap confirmation shows target repo, Firebase credential, and approval posture.
    "platform_bootstrap_site_pdlc": site_cards.bootstrap_site_lines,
    # PRD-326 US-101 / US-203: governed PDLC concierge confirmations.
    "platform_pdlc_start_change": site_cards.pdlc_start_change_lines,
    "platform_pdlc_compose_blueprint": site_cards.pdlc_compose_blueprint_lines,
}


__all__ = ["AI_NOTICE", "BODY_KEYS", "READERS", "SUBJECT_KEYS", "body_lines", "first_key", "mission_create_lines", "platform_question", "send_question"]
