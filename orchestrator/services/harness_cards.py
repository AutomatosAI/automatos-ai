"""PRD-263 US-054: what the owner reads of each change HARNESS proposes (section 8).

:func:`question` is an Approvals card's text (services.harness_grants raises the card):
five parts, in order, in plain words, with no tool or parameter names: what changes;
why (the counts behind it, and how many agents HARNESS judged); what approving does;
how a change that goes wrong is undone; and when the card expires, true because the
apply action refuses a lapsed grant (US-052) and the daily sweep closes it (US-053).
A prompt change's card (PRD-294 US-305) carries, after "Why", the evidence, the draft's test and
the diff (``services.harness_prompt_card``); a prompt rollback's card (US-306) says which version
goes live again. :func:`evidence_ticket` is the run's one board card: each proposal, its numbers and its
card. Text only: no write, no platform action, no model call (FR-12).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple

from services.harness_changes import (
    APP_KEY, HEARTBEAT_TUNE, INTERVAL_KEY, PROMPT_CHANGE, PROMPT_ROLLBACK, ROLLBACK, TOOL_ASSIGNMENT_REMOVE,
    VERSION_KEY,
)

SECONDS_PER_HOUR = 3600
SECONDS_PER_MINUTE = 60

CHANGE = "Change: {change}."
WHY = "Why: {why}"
APPROVE = "If you approve: {approve}"
UNDO = "If it goes wrong: {undo}"
EXPIRES = ("Expires: {ttl} from now. After that, approving does nothing, and the card closes "
           "within a day.")

HEARTBEAT_CHANGE = "{agent}'s heartbeat, every {before} minutes → every {after} minutes"
HEARTBEAT_APPROVE = "only this setting changes, now, and only if it still reads every {before} minutes."
HEARTBEAT_WHY = ("{met} of {judged} heartbeats this week met their objective. Even allowing for chance, "
                 "fewer than {share} would.")
HEARTBEAT_UNKNOWN = "{unknown} heartbeats reported nothing to judge and are not counted."
REMOVE_CHANGE = "take {app} away from {agent}"
REMOVE_APPROVE = "only this assignment changes, now, and only if {agent} still has {app}."
ROLLBACK_CHANGE = "undo the change HARNESS made to {agent}"
ROLLBACK_APPROVE = "only that setting goes back, now, and only if it still reads as HARNESS left it."
ROLLBACK_UNDO = "this card undoes an earlier HARNESS change and is not itself undone."
WATCHED_UNDO = ("HARNESS compares this agent's next weeks with the {weeks} weeks before the change, "
                "and sends a separate card to undo it if its Tasks or tool errors get worse.")
PROMPT_CHANGE_WORDS = "the stored prompt {prompt}, live version {before} → version {after}"
PROMPT_APPROVE = ("version {after} goes live for the whole install, now, and only if version {before} is "
                  "still live. Only a system admin can approve or deny this card.")
PROMPT_UNDO = ("HARNESS re-runs the prompt's cases each week and sends a separate card to roll it back if "
               "they pass less often than on version {before}; a system admin can also roll it back to "
               "version {before} in Settings > Prompts.")
PROMPT_ROLLBACK_WORDS = "roll the stored prompt {prompt} back, live version {before} → version {after}"
PROMPT_ROLLBACK_APPROVE = ("version {after} goes live again for the whole install, now, and only if version "
                           "{before} is still live. Only a system admin can approve or deny this card.")
COVERAGE = "HARNESS judged {judged} of {active} agents this week."

EVIDENCE_TITLE = "HARNESS proposes {count} change{plural} for {week}"
EVIDENCE_OPENING = ("HARNESS judged {week} and proposes the changes below. Each has its own Approvals "
                    "card, on this ticket and in Command Center > Governance > Approvals, and nothing "
                    "changes until you approve one. Each card expires {ttl} after it was raised.")
EVIDENCE_LINE = "- **{agent}**: {change}. {why} {card}"
CARD_RAISED = "(Approvals card #{grant_id})"
CARD_NOT_RAISED = "(its Approvals card could not be raised; HARNESS proposes it again next week if it still holds)"
SETTING_MOVED = "(no card: the setting changed while HARNESS ran)"
EVIDENCE_CLOSING = ("Approving or cancelling this ticket on the board only closes it: it changes no "
                    "setting. Dragging it to Blocked stops its cards: approving one then changes nothing.")


@dataclass(frozen=True)
class CardSettings:
    """What the card text reads from config.py: the heartbeat detector's share, the
    reference the post-change check compares with, and how long a grant lives."""

    heartbeat_max_met: float
    reference_weeks: int
    ttl_seconds: int


@dataclass(frozen=True)
class Outcome:
    """One proposal on the evidence ticket: what PRESCRIBE suggested, and its card's grant id
    (None when the card could not be raised) or why it got none."""

    proposal: Mapping[str, Any]
    grant_id: Optional[int] = None
    no_card: Optional[str] = None


def settings_from_config() -> CardSettings:
    """The card text's values: HARNESS_HEARTBEAT_MAX_MET, HARNESS_REF_DAYS in weeks, and the
    TTL every approval grant is created with (APPROVAL_GRANT_TTL_SECONDS)."""
    from config import config
    from core.services.approval_grants import DEFAULT_TTL_SECONDS
    from services.harness_diagnose import reference_weeks

    return CardSettings(config.HARNESS_HEARTBEAT_MAX_MET, reference_weeks(), DEFAULT_TTL_SECONDS)


def ttl_words(seconds: int) -> str:
    """'24 hours', '1 hour' or '90 minutes'."""
    if seconds % SECONDS_PER_HOUR == 0:
        hours = seconds // SECONDS_PER_HOUR
        return f"{hours} hour{'' if hours == 1 else 's'}"
    return f"{max(1, seconds // SECONDS_PER_MINUTE)} minutes"


def _value(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, Mapping) else None


def change_and_approve(rx: Mapping[str, Any]) -> Tuple[str, str]:
    """What changes, and what approving does, for a proposal of an apply kind."""
    agent, kind = rx["target_name"], rx["change_type"]
    before, after = rx.get("current_value"), rx.get("proposed_value")
    if kind == HEARTBEAT_TUNE:
        minutes = _value(before, INTERVAL_KEY)
        return (HEARTBEAT_CHANGE.format(agent=agent, before=minutes, after=_value(after, INTERVAL_KEY)),
                HEARTBEAT_APPROVE.format(before=minutes))
    if kind == TOOL_ASSIGNMENT_REMOVE:
        app = _value(before, APP_KEY) or _value(after, APP_KEY)
        return REMOVE_CHANGE.format(app=app, agent=agent), REMOVE_APPROVE.format(agent=agent, app=app)
    if kind == ROLLBACK:
        return ROLLBACK_CHANGE.format(agent=agent), ROLLBACK_APPROVE
    if kind == PROMPT_CHANGE:  # PRD-294 US-303: ``target_name`` is the stored prompt's name
        live, draft = _value(before, VERSION_KEY), _value(after, VERSION_KEY)
        return (PROMPT_CHANGE_WORDS.format(prompt=agent, before=live, after=draft),
                PROMPT_APPROVE.format(before=live, after=draft))
    if kind == PROMPT_ROLLBACK:  # PRD-294 US-306: back to the version a HARNESS prompt change replaced
        live, replaced = _value(before, VERSION_KEY), _value(after, VERSION_KEY)
        return (PROMPT_ROLLBACK_WORDS.format(prompt=agent, before=live, after=replaced),
                PROMPT_ROLLBACK_APPROVE.format(before=live, after=replaced))
    raise ValueError(f"{kind!r} is not a change HARNESS raises a card for")


def _undo(rx: Mapping[str, Any], settings: CardSettings) -> str:
    """How a change that goes wrong is undone: a rollback is not undone; a prompt change is
    watched by its weekly re-runs and can be rolled back by a system admin; an agent's change is
    watched by the post-change check."""
    if rx["change_type"] in (ROLLBACK, PROMPT_ROLLBACK):
        return ROLLBACK_UNDO
    if rx["change_type"] == PROMPT_CHANGE:
        return PROMPT_UNDO.format(before=_value(rx.get("current_value"), VERSION_KEY))
    return WATCHED_UNDO.format(weeks=settings.reference_weeks)


def counts_behind(rx: Mapping[str, Any], settings: CardSettings) -> str:
    """The counts behind one change: a heartbeat's judged runs and how many met their
    objective; for any other kind, the reason its detector gave."""
    evidence = rx.get("evidence") if isinstance(rx.get("evidence"), Mapping) else {}
    if rx["change_type"] != HEARTBEAT_TUNE or not {"met", "judged"} <= set(evidence):
        return str(rx.get("rationale") or "").strip()
    said = HEARTBEAT_WHY.format(met=evidence["met"], judged=evidence["judged"],
                                share=f"{settings.heartbeat_max_met:.0%}")
    if evidence.get("unknown"):
        said = f"{said} {HEARTBEAT_UNKNOWN.format(unknown=evidence['unknown'])}"
    return said


def coverage(diagnosis: Mapping[str, Any]) -> str:
    """How many agents HARNESS judged this week; '' when it had none to judge."""
    counts = diagnosis.get("counts") if isinstance(diagnosis.get("counts"), Mapping) else {}
    if not counts.get("active_agents"):
        return ""
    return COVERAGE.format(judged=counts.get("judged_agents", 0), active=counts["active_agents"])


def why(rx: Mapping[str, Any], diagnosis: Mapping[str, Any], settings: CardSettings) -> str:
    """The counts behind the change, then how many agents HARNESS judged this week."""
    return " ".join(part for part in (counts_behind(rx, settings), coverage(diagnosis)) if part)


def prompt_details(rx: Mapping[str, Any]) -> Tuple[str, ...]:
    """A prompt change's evidence, its draft's test and the diff (PRD-294 US-305); none for any other kind."""
    if rx["change_type"] != PROMPT_CHANGE:
        return ()
    from services.harness_prompt_card import card_lines

    return card_lines(rx.get("evidence"))


def question(rx: Mapping[str, Any], diagnosis: Mapping[str, Any], settings: CardSettings) -> str:
    """The Approvals card's text, its five parts one to a line (the card keeps line breaks); a prompt
    change's evidence, test and diff come after "Why"."""
    change, approve = change_and_approve(rx)
    return "\n".join((
        CHANGE.format(change=change),
        WHY.format(why=why(rx, diagnosis, settings)),
        *prompt_details(rx),
        APPROVE.format(approve=approve),
        UNDO.format(undo=_undo(rx, settings)),
        EXPIRES.format(ttl=ttl_words(settings.ttl_seconds)),
    ))


def evidence_title(week: str, count: int) -> str:
    """The evidence ticket's title: how many changes HARNESS proposes, and for which week."""
    return EVIDENCE_TITLE.format(count=count, plural="" if count == 1 else "s", week=week)


def _evidence_line(outcome: Outcome, settings: CardSettings) -> str:
    rx = outcome.proposal
    if outcome.grant_id is not None:
        card = CARD_RAISED.format(grant_id=outcome.grant_id)
    else:
        card = outcome.no_card or CARD_NOT_RAISED
    change, _ = change_and_approve(rx)
    return EVIDENCE_LINE.format(agent=rx["target_name"], change=change, why=counts_behind(rx, settings), card=card)


def evidence_ticket(week: str, outcomes: Sequence[Outcome], diagnosis: Mapping[str, Any],
                    settings: CardSettings) -> str:
    """The evidence ticket's description: what it is, how many agents HARNESS judged, each
    proposal with its numbers and its card, and what the ticket's own Approve does."""
    opening = EVIDENCE_OPENING.format(week=week, ttl=ttl_words(settings.ttl_seconds))
    return "\n\n".join((
        " ".join(part for part in (opening, coverage(diagnosis)) if part),
        "\n".join(_evidence_line(outcome, settings) for outcome in outcomes),
        EVIDENCE_CLOSING,
    ))


__all__ = ["CardSettings", "Outcome", "SETTING_MOVED", "change_and_approve", "counts_behind", "coverage",
           "evidence_ticket", "evidence_title", "prompt_details", "question", "settings_from_config", "ttl_words"]
