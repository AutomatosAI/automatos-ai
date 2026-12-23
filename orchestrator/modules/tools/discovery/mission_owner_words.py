"""What the owner said about a mission they ask Auto for (night 8: F282, F287).

- F282: "check each step" was written eight ways, and sometimes not at all: #0250
  ("Check each step with me before it counts as done") got no setting, and Auto said
  "Yes, it will"; #0454 and #0458 (the sentence that worked on #0428 and #0446) got
  none, and ran start to finish. 10 of 29 missions where the owner asked checked with
  them. When the owner's own words ask for it, the mission checks each step, whatever
  the call carried.
- F287: the planner swapped the agents the owner named (#0323, #0324, #0352, #0356,
  #0394, #0400). Auto passed them as {"Analyst": "Analyst"}, [{"agent_name": …}] or
  not at all, and staffing that names no agent's work pins nobody. The owner's own
  sentence names the work: "the Analyst works out the margin…, and the Operations
  Manager drafts the email…". Each agent named that way is pinned to its work.

The owner's words are their latest messages in the chat the call came from
(``_origin_chat_id``, set by the platform executor, never by the model; else the
turn's own chat, from its usage scope ``chat:<id>``).

Night 9 (F308): "Please set up a mission, and check each step with me before moving
on …" got Auto's "Each step will pause for your approval before proceeding." and a
question; the owner's "Yes — that's what I asked for. Go ahead." made #0033, read
alone, with no check, and it ran start to finish in a minute. A go-ahead takes the
check from the message before it, or from Auto's own last reply that promised it.

23 Dec 2026: "Yes this is great let's do it." took up the plan Auto had just written for the
request the owner made four messages before, and their latest two messages held neither, so
every goal Auto wrote was refused, their own request word for word included. The reply of
Auto's the owner takes up is what they asked for too (``reply_taken_up``).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

# The owner asking for every step to wait for them, as night 8 said it.
ASKS_FOR_CHECKS = re.compile(
    r"\b(?:check\w*|see|show(?: me)?|approv\w*|review\w*|ok|okay)\b[^.!?\n]{0,40}\b(?:each|every|any)\s+step\b"
    r"|\b(?:each|every)\s+step\b[^.!?\n]{0,40}\b(?:wait\w*|stop\w*|paus\w*|check\w*|approv\w*|ok\b|okay)"
    r"|\b(?:stop|pause|wait)\w*\b[^.!?\n]{0,40}\b(?:after|before|on|at|for)\s+(?:each|every)\s+(?:step|one)\b"
    r"|\bdon'?t\s+(?:mark|move on|go on|continue|start)[^.!?\n]{0,60}\buntil\b"
    r"|\bstep[- ]by[- ]step\b", re.I)
LETS_IT_RUN = re.compile(r"\blet it run\b|\bno need to check\b|\bdon'?t (?:check|stop|wait)\b", re.I)
# F308 (night 9): the owner saying go ahead to what they, or Auto, said just before.
GOES_AHEAD = re.compile(r"\b(?:yes|yep|yeah|sure|ok(?:ay)?|go ahead|go on|do it|please do|do that|launch it|"
                        r"start it|run it|approve\w*)\b|\bthat'?s (?:what i asked|it|right)\b", re.I)
# "I'm not sure" and "No, don't do it" are no go-ahead, whatever words they hold.
HOLDS_BACK = re.compile(r"\bnot\s+(?:\w+\s+)?sure\b|\b(?:don['’]?t|do not|never)\s+(?:do|start|run|launch|go|approve)\b"
                        r"(?:\s+(?:it|that|this|ahead|on)\b)?", re.I)
# Auto's reply saying the steps won't wait ("each step runs without stopping") promises no check.
NO_PAUSE = re.compile(r"\b(?:won'?t|will not|doesn'?t|does not|don'?t|do not|not|never|no need to)\s+(?:\w+\s+){0,2}?"
                      r"(?:paus|stop|wait|check)\w*|\bwithout (?:stopping|pausing|waiting|checking)\b"
                      r"|\bruns? (?:straight )?through\b", re.I)
_SENTENCES = re.compile(r"[^.!?\n]+")
CHAT_SCOPE = "chat:"
# A clause that gives a named agent its work: "works out", "writes", "drafts", "to work out".
_WORK_START = re.compile(r"^\W*(?:then\s+|also\s+|first\s+)?(?:to\s+[a-z]+|[a-z]+s)\b", re.I)
_NOT_WORK = frozenset({"is", "was", "has", "keeps", "uses", "says", "seems", "likes", "its", "this", "his"})
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])|\n")
# What joins one agent's work to the next agent's name: "…the margin, and the Content Creator".
_JOINING_TAIL = re.compile(r"(?:[\s,;]*\b(?:and|then|while|with|the|also)\b)+[\s,;]*$", re.I)
SHORT_PREFIXES = ("shopify ",)
MAX_DUTY_CHARS = 500


def owners_words(db: Session, workspace_id: Any, params: Dict[str, Any]) -> List[str]:
    """The owner's latest messages in the chat the call came from, newest first; []
    outside a chat."""
    from modules.tools.discovery.handlers_board_task_review import owner_words

    return [words for words in owner_words(db, workspace_id, chat_of_the_call(params)) if words]


def chat_of_the_call(params: Dict[str, Any]) -> Optional[UUID]:
    """The chat a call came from: the executor's ``_origin_chat_id``, else the turn's
    own chat (its usage scope, ``chat:<id>``); None outside a chat."""
    from core.llm.usage_context import LANE_CHAT, current_usage_scope
    from modules.tools.discovery.handlers_watches import _origin_chat_id

    origin = _origin_chat_id(params or {})
    if origin is not None:
        return origin
    scope = current_usage_scope()
    where = str(scope.get("execution_id") or "")
    if scope.get("request_type") != LANE_CHAT or not where.startswith(CHAT_SCOPE):
        return None
    try:
        return UUID(where[len(CHAT_SCOPE):])
    except ValueError:
        return None


def autos_last_words(db: Session, workspace_id: Any, params: Dict[str, Any]) -> str:
    """Auto's last reply in the chat the call came from, or ""."""
    from modules.tools.discovery.owner_turn import OwnerTurn, autos_last_reply

    chat_id = chat_of_the_call(params)
    if chat_id is None:
        return ""
    return autos_last_reply(db, workspace_id, OwnerTurn(latest="", earlier="", cards=(), chat_id=chat_id))


def reply_taken_up(db: Session, workspace_id: Any, params: Dict[str, Any], said: Sequence[str]) -> str:
    """Auto's last reply in the chat the call came from when the owner's latest words take it
    up ("Yes this is great let's do it."), else ""."""
    latest = HOLDS_BACK.sub(" ", said[0]) if said else ""
    return autos_last_words(db, workspace_id, params) if GOES_AHEAD.search(latest) else ""


def asks_for_checks(said: Sequence[str], autos_reply: str = "") -> bool:
    """Whether the owner's latest words ask for every step to wait for their check:
    themselves, or as a go-ahead to the message before or to Auto's reply that
    promised it (F308)."""
    latest = said[0] if said else ""
    if LETS_IT_RUN.search(latest):
        return False
    if ASKS_FOR_CHECKS.search(latest):
        return True
    if not GOES_AHEAD.search(latest):
        return False
    earlier = said[1] if len(said) > 1 else ""
    return bool(ASKS_FOR_CHECKS.search(earlier) and not LETS_IT_RUN.search(earlier)) or promises_checks(autos_reply)


def promises_checks(reply: str) -> bool:
    """Whether a reply of Auto's says the steps will wait for the owner: a sentence
    about each step pausing for them that doesn't say they won't."""
    return any(ASKS_FOR_CHECKS.search(sentence) and not NO_PAUSE.search(sentence)
               for sentence in _SENTENCES.findall(reply or ""))


def staffing_from_words(db: Session, workspace_id: Any, said: Sequence[str]) -> List[Dict[str, str]]:
    """[{agent, does}] for each agent the owner's words give work to, from the latest
    message that does; [] when none does."""
    roster = _roster(db, workspace_id)
    for text in said:
        staffing = _named_with_work(text or "", roster)
        if staffing:
            return staffing
    return []


def staffing_from_steps(steps: Any, roster_names: Sequence[str]) -> List[Dict[str, str]]:
    """[{agent, does}] from steps that name an agent and say what it does."""
    from modules.tools.discovery.mission_asks import STEP_AGENT_KEYS, STEP_WORK_KEYS

    found: List[Dict[str, str]] = []
    for step in steps if isinstance(steps, list) else []:
        if not isinstance(step, dict):
            continue
        agent = next((str(step[k]).strip() for k in STEP_AGENT_KEYS if step.get(k)), "")
        does = next((str(step[k]).strip() for k in STEP_WORK_KEYS if step.get(k)), "")
        if agent and does and agent.lower() in {name.lower() for name in roster_names}:
            found.append({"agent": agent, "does": does[:MAX_DUTY_CHARS]})
    return _merged(found)


def roster_names(db: Session, workspace_id: Any) -> List[str]:
    return [agent.name for agent in _roster(db, workspace_id)]


def _roster(db: Session, workspace_id: Any) -> List[Any]:
    """The workspace's active agents whose name only one of them has (so a pin by
    name is never a guess)."""
    from core.models.core import Agent

    agents = db.query(Agent).filter(Agent.workspace_id == workspace_id, Agent.status == "active").all()
    names = [str(getattr(agent, "name", None) or "").strip().lower() for agent in agents]
    return [agent for agent, name in zip(agents, names) if name and names.count(name) == 1]


def _named_with_work(text: str, roster: List[Any]) -> List[Dict[str, str]]:
    matches = _mentions(text, roster)
    found: List[Dict[str, str]] = []
    for n, (_start, end, agent) in enumerate(matches):
        stop = matches[n + 1][0] if n + 1 < len(matches) else len(text)
        clause = _JOINING_TAIL.sub("", _SENTENCE_END.split(text[end:stop], maxsplit=1)[0]).strip(" ,;:")
        if _gives_work(clause):
            found.append({"agent": agent.name, "does": clause[:MAX_DUTY_CHARS]})
    return _merged(found)


def _mentions(text: str, roster: List[Any]) -> List[Tuple[int, int, Any]]:
    """Where each agent is named, longest name first, with names inside longer ones
    dropped ("Analyst" inside "Business Analyst")."""
    found: List[Tuple[int, int, Any]] = []
    for agent in roster:
        for variant in _variants(str(agent.name)):
            found.extend((m.start(), m.end(), agent)
                         for m in re.finditer(rf"\b{re.escape(variant)}\b", text, re.I))
    found.sort(key=lambda m: (m[0], -(m[1] - m[0])))
    kept: List[Tuple[int, int, Any]] = []
    for match in found:
        if not any(match[0] >= k[0] and match[1] <= k[1] for k in kept):
            kept.append(match)
    return kept


def _variants(name: str) -> List[str]:
    """"Shopify Operations Manager" is also "Operations Manager" and "Ops Manager"."""
    names = [name]
    for prefix in SHORT_PREFIXES:
        if name.lower().startswith(prefix):
            names.append(name[len(prefix):])
    return names + [n.replace("Operations", "Ops") for n in names if "Operations" in n]


def _gives_work(clause: str) -> bool:
    match = _WORK_START.match(clause)
    return bool(match) and match.group(0).strip(" ,;:").split()[-1].lower() not in _NOT_WORK


def _merged(found: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """One entry per agent, its pieces of work joined."""
    by_agent: Dict[str, List[str]] = {}
    for entry in found:
        by_agent.setdefault(entry["agent"], []).append(entry["does"])
    return [{"agent": agent, "does": "; ".join(works)[:MAX_DUTY_CHARS]} for agent, works in by_agent.items()]


def staffing_names_the_work(staffing: Any) -> bool:
    """Staffing the coordinator can pin: a list of {agent, does}."""
    return isinstance(staffing, list) and bool(staffing) and all(
        isinstance(e, dict) and e.get("agent") and e.get("does") for e in staffing)


def chosen_staffing(db: Session, workspace_id: Any, params: Dict[str, Any],
                    said: Sequence[str]) -> Optional[List[Dict[str, str]]]:
    """The staffing to pin: the call's own when it names each agent's work, else
    the call's steps that do, else the owner's words; None when nothing names work.
    PRD-299 Wave 2: None on a server key's turn: which agent does what is the
    owner's to name, and the planner reads staffing as the owner's choice."""
    from core.security.surface import server_key_turn

    if server_key_turn():
        return None
    if staffing_names_the_work(params.get("staffing")):
        return params["staffing"]
    from_steps = staffing_from_steps(params.get("steps"), roster_names(db, workspace_id))
    return from_steps or staffing_from_words(db, workspace_id, said) or None


__all__ = ["asks_for_checks", "autos_last_words", "chat_of_the_call", "chosen_staffing", "owners_words",
           "promises_checks", "staffing_from_words", "staffing_names_the_work"]
