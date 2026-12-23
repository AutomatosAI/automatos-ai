"""When platform_create_mission makes nothing (night 8: F288, F289).

- F288: "Run my New Cafe Onboarding playbook for …" became a mission 9 times of 9, even
  after the owner said "playbook" (#0214, #0217, #0252, #0283, #0336, #0365, #0384,
  #0413, #0439). Each was cancelled before the playbook ran. A request that names one
  of the workspace's playbooks, or asks to run a playbook, runs it.
- F289: "Yes, go ahead." made the mission again and approved the copy, leaving #0393
  waiting; "cancel #0433 and start it again" made an unrelated mission, "Research our
  top 5 competitors…" (#0437): the example goal in Auto's own skill, not the owner's.
  A mission with the goal of one made in the last hour that still waits for the owner
  is not made twice, and a goal none of whose words the owner said is not made.

P256-FIX-N17-2 (F444, night 17): from the owner's chat a mission waits for their click, and
these rules ran only on the click. #2816, Auto's 115-word goal (6 of its words the owner's),
raised "start a mission"; the owner clicked it, the click refused NOT_THEIR_GOAL, the grant
was given back, and they learned it only by asking. Now the rules run before the card
(``refused_before_the_mission_card``, read by ``owner_only``), and the click itself checks
only for a copy still waiting (``clicked``): words said after the card do not undo it.

23 Dec 2026: the goal was held against the owner's latest two messages alone. Asked for an
agent team, Auto wrote the plan; "Yes this is great let's do it." and the "Hey" before it held
none of it, and the owner's own request was refused six times, word for word. A goal is now
theirs, too, when it is made of what they said earlier in the chat, or of the reply of Auto's
they took up (``_from_the_chat``). Asked next to do it "without a mission", Auto called for one
again: the owner saying so makes none, and the answer says to do the work.

PRD-299 Wave 2: on a server key's turn the copy check compares the goal only with the Missions that
key itself started (``created_by`` and the server-set ``started_by`` both name it), and names such
a Mission by its id: never by a card's number, and never another caller's goal.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence

from sqlalchemy.orm import Session

# The owner asking for a mission outright, which no playbook's name overrules.
ASKS_FOR_A_MISSION = re.compile(r"\b(?:start|create|make|set up|launch|begin|new)\s+(?:a\s+|another\s+|the\s+)?"
                                r"mission\b", re.I)
# Night 8: "Don't make a mission this time. Run my saved playbook…" is no ask for one.
NOT_A_MISSION = re.compile(r"\b(?:don['’]?t|do not|never|no need to|not)\s+(?:\w+\s+){0,2}?(?:start|create|make|set up|"
                           r"launch|begin|new)\s+(?:a\s+|another\s+|the\s+)?mission\b", re.I)
# 23 Dec 2026: "Can you try to do the task without a mission?" The clause ends at the word: "without a mission
# statement", "don't start a mission until I say" and "don't make a mission with the Analyst" ask for something else.
_CLAUSE_ENDS = (r"(?=\s*(?:(?:for|on)\s+(?:this|that|it)|here|this time|please|now|again|and|but|then|so|just)\b"
                r"|\s*(?:[,.;:!?\n—-]|$))")
WITHOUT_A_MISSION = re.compile(r"\bwithout\s+(?:(?:using|making|creating|starting|launching)\s+)?(?:a|any|the)\s+"
                               r"mission\b" + _CLAUSE_ENDS, re.I)
NO_MISSION = re.compile(r"\b(?:don['’]?t|do not)\s+(?:use|need|want|make|create|start|launch)\s+(?:a|any)\s+mission\b"
                        + _CLAUSE_ENDS, re.I)
# "Why did it run without a mission?" and "never do this without a mission" ask for none of that.
TELLS_OF_ONE = re.compile(r"\b(?:why|never|not|did|ran|was|were|went)\b|n['’]t\b", re.I)
# "I'm not technical, so please do it without a mission": the ask starts after the last of these.
_ASK_STARTS = re.compile(r"\b(?:so|but|please|can you|could you)\b", re.I)
AS_A_MISSION = re.compile(r"\bas\s+a\s+mission\b|\b(?:make|turn)\s+(?:it|this|that)\s+(?:into\s+)?a\s+mission\b", re.I)
_SENTENCES = re.compile(r"[^.!?\n]+[.!?]?")
MISSION_ACTION = "platform_create_mission"
RUNS_A_PLAYBOOK = re.compile(r"\b(?:run|use|start|kick off|do)\b[^.!?\n]{0,40}\bplaybook\b", re.I)
MIN_PLAYBOOK_NAME = 4
WAITING = ("pending", "planning", "awaiting_approval")
RECENT = timedelta(hours=1)
SAME_GOAL, OWNERS_GOAL = 0.8, 0.3
# Stray words of a long chat add up, so a goal made of what the owner said earlier holds more of it (F289).
EARLIER_GOAL = 0.5
COMMON_WORDS = frozenset({"the", "and", "for", "with", "this", "that", "our", "your", "you", "are", "from",
                          "into", "them", "then", "than", "just", "please", "mission", "start", "get", "make"})
PLAYBOOK_ASKED = ("The owner asked for their playbook '{name}', so no mission was made. Run it: "
                  "platform_execute_playbook {{playbook_name: \"{name}\", input_data: {{the details they gave, "
                  "under the playbook's own input names (platform_get_playbook lists them)}}}}. When two playbooks "
                  "share the name, the one with an agent on every step is the one that runs.")
A_PLAYBOOK_ASKED = ("The owner asked to run one of their playbooks, so no mission was made: find it with "
                    "platform_list_playbooks and run it with platform_execute_playbook.")
ALREADY_WAITING = ("Mission {number} '{goal}' was made {minutes} min ago with this goal and is waiting for the "
                   "owner's approval, so no copy was made. If the owner said go ahead, approve it: "
                   "platform_approve_mission {{mission_id: \"{number}\"}}.")
# PRD-299 Wave 2: a server key's own copy, named by its id alone.
KEYS_COPY_WAITING = ("Mission {mission_id}, which this server key started {minutes} min ago with much the same goal, "
                     "is waiting for a person's approval, so no copy was made. Nothing was changed.")
NOT_THEIR_GOAL = ("The goal isn't what the owner asked for (too little of '{goal}' is in what they said in this chat), "
                  "so no mission was made. Write the goal from their own request.")
WITHOUT_ONE_ASKED = ("The owner asked for this without a mission, so none was made. Do the work in this chat with your "
                     "own tools, one call for each thing they asked for: no number of agents, dashboards or settings "
                     "needs a mission.")


def refusal_for_mission(db: Session, workspace_id: Any, params: Dict[str, Any], said: Sequence[str], *,
                        clicked: bool = False) -> Optional[str]:
    """Why this mission is not made, or None. Outside a chat the owner drives (no
    words of theirs), only the copy check applies; on the owner's click (``clicked``)
    too, as the word rules ran before the card (N17-2)."""
    goal = str((params or {}).get("goal") or "").strip()
    if clicked:
        return _already_waiting(db, workspace_id, goal)
    return (_a_playbook(db, workspace_id, goal, said) or _without_one(said) or _already_waiting(db, workspace_id, goal)
            or _not_their_goal(db, workspace_id, params, goal, said))


def refused_before_the_mission_card(db: Session, workspace_id: Any, action: str,
                                    params: Any) -> Optional[Dict[str, Any]]:
    """The refusal of a mission the click would refuse, read before the owner is asked
    (N17-2), else None. ``params``: the call as its handler gets it, whose server-set
    ``_origin_chat_id`` names the chat the owner's words are read from."""
    if action != MISSION_ACTION or not isinstance(params, dict):
        return None
    from modules.tools.discovery.mission_owner_words import owners_words

    refusal = refusal_for_mission(db, workspace_id, params, owners_words(db, workspace_id, params))
    return {"success": False, "error": refusal} if refusal else None


def _a_playbook(db: Session, workspace_id: Any, goal: str, said: Sequence[str]) -> Optional[str]:
    latest = said[0] if said else ""
    if not latest or ASKS_FOR_A_MISSION.search(NOT_A_MISSION.sub(" ", latest)):
        return None
    from core.models.core import WorkflowTemplate

    names = {str(name).strip() for (name,) in db.query(WorkflowTemplate.name)
             .filter(WorkflowTemplate.workspace_id == workspace_id).all() if name}
    named = sorted((n for n in names if len(n) >= MIN_PLAYBOOK_NAME
                    and re.search(rf"\b{re.escape(n)}\b", f"{latest}\n{goal}", re.I)), key=len, reverse=True)
    if named:
        return PLAYBOOK_ASKED.format(name=named[0])
    return A_PLAYBOOK_ASKED if RUNS_A_PLAYBOOK.search(latest) else None


def _already_waiting(db: Session, workspace_id: Any, goal: str) -> Optional[str]:
    if not goal:
        return None
    from services.mission_key_record import key_principal

    principal = key_principal()  # PRD-299: None on any turn but a server key's
    if principal is not None:
        return _the_keys_copy_waiting(db, workspace_id, goal, principal)
    for run in _recent_waiting(db, workspace_id):
        earlier = str(getattr(run, "goal", None) or "")
        if earlier and share_of_words(goal, [earlier]) >= SAME_GOAL and getattr(run, "created_at", None):
            return ALREADY_WAITING.format(number=_card_number(db, workspace_id, run) or str(run.id),
                                          goal=_short(run.goal), minutes=_minutes_ago(run))
    return None


def _recent_waiting(db: Session, workspace_id: Any, created_by: Optional[str] = None) -> List[Any]:
    """The workspace's Missions made in the last hour that still wait, newest first (only those
    ``created_by`` made, when it is given)."""
    from core.models.orchestration import OrchestrationRun

    since = datetime.now(timezone.utc) - RECENT
    query = db.query(OrchestrationRun).filter(OrchestrationRun.workspace_id == workspace_id,
                                              OrchestrationRun.state.in_(WAITING),
                                              OrchestrationRun.created_at >= since)
    if created_by is not None:
        query = query.filter(OrchestrationRun.created_by == created_by)
    return query.order_by(OrchestrationRun.created_at.desc()).all()


def _the_keys_copy_waiting(db: Session, workspace_id: Any, goal: str, principal: str) -> Optional[str]:
    """PRD-299 Wave 2: a Mission this server key started that waits with much the same goal, by its id."""
    from services.mission_key_record import BY, STARTED_BY

    for run in _recent_waiting(db, workspace_id, created_by=principal):
        started = (run.config or {}).get(STARTED_BY)
        if not (isinstance(started, dict) and started.get(BY) == principal) or not run.created_at:
            continue
        if share_of_words(goal, [str(run.goal or "")]) >= SAME_GOAL:
            return KEYS_COPY_WAITING.format(mission_id=run.id, minutes=_minutes_ago(run))
    return None


def _minutes_ago(run: Any) -> int:
    return max(1, int((datetime.now(timezone.utc) - _aware(run.created_at)).total_seconds() // 60))


def _without_one(said: Sequence[str]) -> Optional[str]:
    """The refusal when the owner's latest words ask for the work without a mission, else None."""
    latest = said[0] if said else ""
    if not any(_asks_for_none(sentence) for sentence in _SENTENCES.findall(latest)):
        return None
    rest = NOT_A_MISSION.sub(" ", WITHOUT_A_MISSION.sub(" ", latest))
    return None if ASKS_FOR_A_MISSION.search(rest) or AS_A_MISSION.search(rest) else WITHOUT_ONE_ASKED


def _asks_for_none(sentence: str) -> bool:
    without = WITHOUT_A_MISSION.search(sentence)
    if without and not TELLS_OF_ONE.search(_ASK_STARTS.split(sentence[:without.start()])[-1]):
        return True
    return bool(NO_MISSION.search(sentence))


def _not_their_goal(db: Session, workspace_id: Any, params: Dict[str, Any], goal: str,
                    said: Sequence[str]) -> Optional[str]:
    """The refusal of a goal that is not the owner's: made neither of their latest words
    (``said``) nor of the rest of the chat, which is read only when those fall short."""
    if not goal or not said or share_of_words(goal, said) >= OWNERS_GOAL:
        return None
    if _from_the_chat(db, workspace_id, params, goal, said):
        return None
    return NOT_THEIR_GOAL.format(goal=_short(goal))


def _from_the_chat(db: Session, workspace_id: Any, params: Dict[str, Any], goal: str, said: Sequence[str]) -> bool:
    """Whether the goal is the reply of Auto's the owner just took up, or what they said earlier
    in the chat. Never on a key's turn (a widget's visitor, a server key): no owner is typing."""
    from core.security.surface import keyed_turn
    from modules.tools.discovery.mission_owner_words import reply_taken_up
    from modules.tools.discovery.said_instructions import chat_owner_turns

    if keyed_turn():
        return False
    latest = [*said, reply_taken_up(db, workspace_id, params, said)]
    return (share_of_words(goal, latest) >= OWNERS_GOAL
            or share_of_words(goal, [*latest, *chat_owner_turns(db, workspace_id, params)]) >= EARLIER_GOAL)


def _card_number(db: Session, workspace_id: Any, run: Any) -> Optional[str]:
    from core.models.core import BoardTask
    from services.ticket_numbers import ticket_number

    card = db.query(BoardTask).filter(BoardTask.workspace_id == workspace_id, BoardTask.source_type == "orchestration",
                                      BoardTask.orchestration_run_id == run.id).first()
    return ticket_number(db, card) if card is not None else None


def share_of_words(text: str, sources: Sequence[str]) -> float:
    """How much of ``text`` (its words of three letters or more) is in ``sources``."""
    said = _words(text)
    if not said:
        return 1.0
    pool = set().union(*(_words(source) for source in sources)) if sources else set()
    return len(said & pool) / len(said)


def _words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9£$%']{3,}", (text or "").lower()) if w not in COMMON_WORDS}


def _aware(when: Any) -> datetime:
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def _short(text: Any, limit: int = 80) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


__all__: List[str] = ["refusal_for_mission", "refused_before_the_mission_card", "share_of_words"]
