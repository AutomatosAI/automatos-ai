"""The interview card (PRD-306): what ``platform_ask_interview`` leaves on its reply.

A successful ``platform_ask_interview`` makes the reply carry one ``grill_me_card@1`` part, the last one the turn
asked: a title, an optional context line and 1 to ``QUESTIONS_MAX`` questions, each with 2 to ``OPTIONS_MAX`` options
a person picks from. The card is saved unlocked (``locked`` False, no answers); one person's submit locks it
(``services/chat_interviews.py``), and nothing but the four lock fields ever changes after that.

``card_of_spec`` holds what the model sent to the limits below and says, in a sentence the model reads, what is
wrong. ``card_part`` holds the finished card to the same limits again where the reply's part is built, so a reply
never saves more than a card. Labels, prompts and rationales are one line of plain text: control characters and
the bidi overrides that make text read otherwise than it is are taken out.

Stdlib only: the chat's seams import it.
"""
from __future__ import annotations

import json
import re
import unicodedata
import uuid
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

ASK_INTERVIEW = "platform_ask_interview"
GRILL_ME_CARD_PART = "grill_me_card@1"
CARD_KEY = "grill_me_card"          # the tool's answer: frontend_data.grill_me_card
CARD_MAX_BYTES = 16 * 1024          # the card as asked; a locked card also holds its answers
TITLE_MAX = 160
CONTEXT_MAX = 500
QUESTIONS_MIN, QUESTIONS_MAX = 1, 10
PROMPT_MAX = 400
OPTIONS_MIN, OPTIONS_MAX = 2, 6
LABEL_MAX = 120
RATIONALE_MAX = 240
TARGET_LABEL_MAX = 160             # a linked ticket's or Deliverable's name, cut to this
OTHER_TEXT_MAX = 1000
ID_PATTERN = r"^[a-z0-9_-]{1,32}$"
_ID = re.compile(r"[a-z0-9_-]{1,32}")
_CARD_ID = re.compile(r"gm_[0-9a-f]{8}")
# The marks that change the direction text is read in: a label holding one would show otherwise than it is.
_BIDI: FrozenSet[str] = frozenset("\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
_UNSEEN = frozenset({"Cc", "Cs"})   # control characters, and a lone surrogate, which no row can hold

Card = Dict[str, Any]


class SpecRefused(ValueError):
    """The interview is not one; its text is the sentence the model reads."""


def plain_text(value: str, *, keep: str = "") -> str:
    """``value`` without control characters (``keep`` aside), bidi marks and lone surrogates."""
    return "".join(char for char in value
                   if char in keep or (char not in _BIDI and unicodedata.category(char) not in _UNSEEN))


def _one_line(value: Any, field: str, limit: int) -> str:
    """``value`` as one line of plain text of 1 to ``limit`` characters."""
    text = plain_text(" ".join(value.split())).strip() if isinstance(value, str) else ""
    if not text:
        raise SpecRefused(f"{field} is some text, 1 to {limit} characters.")
    if len(text) > limit:
        raise SpecRefused(f"{field} is {len(text)} characters; it may be at most {limit}. Say it shorter.")
    return text


def _optional_line(value: Any, field: str, limit: int) -> Optional[str]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return _one_line(value, field, limit)


def _an_id(value: Any, field: str, taken: FrozenSet[str]) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise SpecRefused(f"{field} is 1 to 32 of a-z, 0-9, _ and -.")
    if value in taken:
        raise SpecRefused(f"{field} '{value}' is used twice. Each is different.")
    return value


def _a_flag(value: Any, field: str) -> bool:
    if value is None:
        return False
    if not isinstance(value, bool):
        raise SpecRefused(f"{field} is true or false.")
    return value


def _records(value: Any, field: str, low: int, high: int) -> List[Mapping[str, Any]]:
    if not isinstance(value, list) or not all(isinstance(item, Mapping) for item in value):
        raise SpecRefused(f"{field} is a list of {low} to {high} objects.")
    if not low <= len(value) <= high:
        raise SpecRefused(f"{field} holds {len(value)}; it holds {low} to {high}.")
    return value


def _options(question: Mapping[str, Any], where: str, multi_select: bool) -> List[Dict[str, Any]]:
    options: List[Dict[str, Any]] = []
    for option in _records(question.get("options"), f"{where} options", OPTIONS_MIN, OPTIONS_MAX):
        taken = frozenset(made["id"] for made in options)
        options = [*options, {
            "id": _an_id(option.get("id"), f"{where} option id", taken),
            "label": _one_line(option.get("label"), f"{where} option label", LABEL_MAX),
            "rationale": _optional_line(option.get("rationale"), f"{where} option rationale", RATIONALE_MAX),
            "recommended": _a_flag(option.get("recommended"), f"{where} option recommended"),
        }]
    if not multi_select and sum(option["recommended"] for option in options) > 1:
        raise SpecRefused(f"{where} takes one answer, so at most one option is recommended.")
    return options


def _questions(value: Any) -> List[Dict[str, Any]]:
    questions: List[Dict[str, Any]] = []
    for at, question in enumerate(_records(value, "questions", QUESTIONS_MIN, QUESTIONS_MAX), start=1):
        where = f"Question {at}"
        multi_select = _a_flag(question.get("multi_select"), f"{where} multi_select")
        questions = [*questions, {
            "id": _an_id(question.get("id"), f"{where} id", frozenset(made["id"] for made in questions)),
            "prompt": _one_line(question.get("prompt"), f"{where} prompt", PROMPT_MAX),
            "multi_select": multi_select,
            "allow_other": _a_flag(question.get("allow_other"), f"{where} allow_other"),
            "options": _options(question, where, multi_select),
        }]
    return questions


def compact_size(card: Any) -> int:
    """The bytes of ``card`` as compact JSON in UTF-8."""
    return len(json.dumps(card, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _label(value: Any) -> Optional[str]:
    """A linked thing's name as one line, cut to ``TARGET_LABEL_MAX``; None for none."""
    text = plain_text(" ".join(value.split())).strip() if isinstance(value, str) else ""
    return text[:TARGET_LABEL_MAX] or None


def card_of_spec(spec: Mapping[str, Any], *, card_id: Optional[str] = None, target_task_id: Optional[int] = None,
                 target_deliverable_id: Optional[str] = None, target_task_label: Any = None,
                 target_deliverable_label: Any = None) -> Card:
    """The unlocked card of an interview ``spec`` (``title``, ``context``, ``questions``); :class:`SpecRefused`,
    with the sentence, when it is past a limit. The targets are the caller's to have checked; their labels name them to
    the person who answers."""
    card = {
        "type": GRILL_ME_CARD_PART,
        "card_id": card_id or f"gm_{uuid.uuid4().hex[:8]}",
        "title": _one_line(spec.get("title"), "title", TITLE_MAX),
        "context": _optional_line(spec.get("context"), "context", CONTEXT_MAX),
        "questions": _questions(spec.get("questions")),
        "target_task_id": target_task_id,
        "target_deliverable_id": target_deliverable_id,
        "target_task_label": _label(target_task_label),
        "target_deliverable_label": _label(target_deliverable_label),
        "locked": False,
        "answers": None,
        "answered_by": None,
        "answered_at": None,
    }
    if compact_size(card) > CARD_MAX_BYTES:
        raise SpecRefused("The interview is too long. Ask fewer questions, or say them shorter.")
    return card


def _targets(card: Mapping[str, Any]) -> Optional[Tuple[Optional[int], Optional[str]]]:
    """The card's two targets, or None when either is not one."""
    task, deliverable = card.get("target_task_id"), card.get("target_deliverable_id")
    task_fits = task is None or (isinstance(task, int) and not isinstance(task, bool) and task > 0)
    deliverable_fits = deliverable is None or (isinstance(deliverable, str) and 0 < len(deliverable) <= 128)
    return (task, deliverable) if task_fits and deliverable_fits else None


def card_part(card: Any) -> Optional[Card]:
    """The ``grill_me_card@1`` part of the card the tool handed over, built fresh and unlocked; None when it is
    not one. It shares nothing with ``card``."""
    card_id = card.get("card_id") if isinstance(card, Mapping) else None
    if not isinstance(card_id, str) or not _CARD_ID.fullmatch(card_id):
        return None
    targets = _targets(card)
    if targets is None:
        return None
    try:
        return card_of_spec(card, card_id=card_id, target_task_id=targets[0], target_deliverable_id=targets[1],
                            target_task_label=card.get("target_task_label"),
                            target_deliverable_label=card.get("target_deliverable_label"))
    except SpecRefused:
        return None


__all__ = [
    "ASK_INTERVIEW", "CARD_KEY", "CARD_MAX_BYTES", "CONTEXT_MAX", "GRILL_ME_CARD_PART", "ID_PATTERN", "LABEL_MAX",
    "OPTIONS_MAX", "OPTIONS_MIN", "OTHER_TEXT_MAX", "PROMPT_MAX", "QUESTIONS_MAX", "QUESTIONS_MIN", "RATIONALE_MAX",
    "SpecRefused", "TITLE_MAX", "card_of_spec", "card_part", "compact_size", "plain_text",
]
