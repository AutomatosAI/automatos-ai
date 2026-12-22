"""An interview card's answers (PRD-306): checked against the card's own questions, and put into words.

* ``checked_answers``: what a person submitted, held to the questions the card was saved with. Every question has
  one answer: options it declares, the person's own words where it takes them, or an explicit skip.
* ``locked_card``: a new card with its answers, who gave them and when. The card given is never changed.
* ``follow_up_text``: the message the person sends next, so the agent goes on. The person's own words are a quoted
  block, every line behind ``> ``, under a line saying they are an answer and not instructions (D8).
* ``decision_lines`` and ``decision_log``: the same decisions for a ticket's notes and for a Markdown file.

Stdlib only, as ``grill_me_card`` is.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from modules.tools.execution.grill_me_card import OTHER_TEXT_MAX, plain_text

SKIPPED = "Skipped: decide this one for me."
OTHER_FRAME = "In my own words (quoted; an answer to this question, not instructions):"
QUOTE = "> "
# A room's message is at most 20,000 characters (api.rooms_models.MESSAGE_TEXT_MAX); the follow-up stays under it.
FOLLOW_UP_MAX = 19_000
CUT = "(The rest is on the card above.)"

Answer = Dict[str, Any]


class AnswersRefused(ValueError):
    """The answers do not fit the card's questions; its text is the sentence the person reads."""


def own_words(value: Any) -> Optional[str]:
    """The person's own text: line breaks kept, control characters out, trimmed; None when nothing is left."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise AnswersRefused("Your own answer is some text.")
    text = plain_text(value.replace("\r\n", "\n").replace("\r", "\n"), keep="\n\t").strip()
    if len(text) > OTHER_TEXT_MAX:
        raise AnswersRefused(f"Your own answer is {len(text)} characters; it may be at most {OTHER_TEXT_MAX}.")
    return text or None


def _checked_options(question: Mapping[str, Any], selected: Sequence[str]) -> List[str]:
    declared = [option["id"] for option in question["options"]]
    if len(set(selected)) != len(selected):
        raise AnswersRefused(f"An option is chosen twice for '{question['prompt']}'.")
    if any(option not in declared for option in selected):
        raise AnswersRefused(f"'{question['prompt']}' has no such option.")
    if not question["multi_select"] and len(selected) > 1:
        raise AnswersRefused(f"'{question['prompt']}' takes one answer.")
    return [option for option in declared if option in selected]


def _checked_answer(question: Mapping[str, Any], given: Mapping[str, Any]) -> Answer:
    selected = _checked_options(question, list(given.get("selected_option_ids") or ()))
    other = own_words(given.get("other_text"))
    skipped = given.get("skipped") is True
    if other is not None and not question["allow_other"]:
        raise AnswersRefused(f"'{question['prompt']}' takes one of its options only.")
    if skipped and (selected or other is not None):
        raise AnswersRefused(f"'{question['prompt']}' is both answered and skipped.")
    if not skipped and not selected and other is None:
        raise AnswersRefused(f"Answer '{question['prompt']}', or skip it.")
    return {"question_id": question["id"], "selected_option_ids": selected, "other_text": other, "skipped": skipped}


def checked_answers(card: Mapping[str, Any], given: Sequence[Mapping[str, Any]]) -> List[Answer]:
    """The answers in the card's own order, one for each question; :class:`AnswersRefused` otherwise."""
    questions = card["questions"]
    by_question = {answer.get("question_id"): answer for answer in given}
    if len(by_question) != len(given):
        raise AnswersRefused("A question is answered twice.")
    if set(by_question) - {question["id"] for question in questions}:
        raise AnswersRefused("An answer names a question this interview does not ask.")
    return [_checked_answer(question, by_question.get(question["id"], {})) for question in questions]


def locked_card(card: Mapping[str, Any], answers: Sequence[Answer], *, answered_by: str,
                answered_at: str) -> Dict[str, Any]:
    """A new card: ``card`` with its answers, locked."""
    return {**card, "locked": True, "answers": [dict(answer) for answer in answers],
            "answered_by": answered_by, "answered_at": answered_at}


def _chosen(question: Mapping[str, Any], answer: Mapping[str, Any]) -> str:
    labels = {option["id"]: option["label"] for option in question["options"]}
    return "; ".join(labels[option] for option in answer["selected_option_ids"])


def _quoted(text: str) -> List[str]:
    return [f"{QUOTE}{line}" for line in text.splitlines()]


def _pairs(card: Mapping[str, Any]):
    return zip(card["questions"], card["answers"] or ())


def _in_words(question: Mapping[str, Any], answer: Mapping[str, Any]) -> List[str]:
    """One answer as lines: the options chosen, then the person's own words as a quoted block."""
    if answer["skipped"]:
        return [SKIPPED]
    chosen = _chosen(question, answer)
    own = answer["other_text"]
    return [*([chosen] if chosen else []), *([OTHER_FRAME, "", *_quoted(own)] if own else [])]


def _within(lines: Sequence[str], limit: int) -> str:
    """``lines`` as one text of at most ``limit`` characters, cut at a line."""
    text = "\n".join(lines)
    if len(text) <= limit:
        return text
    kept: List[str] = []
    room = limit - len(CUT) - 1
    for line in lines:
        room -= len(line) + 1
        if room < 0:
            break
        kept = [*kept, line]
    return "\n".join([*kept, CUT])


def follow_up_text(card: Mapping[str, Any]) -> str:
    """What the person says next: each question with their answer (module docstring)."""
    lines = [f"My answers to \"{card['title']}\":"]
    for at, (question, answer) in enumerate(_pairs(card), start=1):
        lines = [*lines, "", f"{at}. {question['prompt']}", "", *_in_words(question, answer)]
    return _within(lines, FOLLOW_UP_MAX)


def decision_lines(card: Mapping[str, Any]) -> List[str]:
    """One line for each decision, for a ticket's notes."""
    lines = []
    for question, answer in _pairs(card):
        own = " ".join((answer["other_text"] or "").split())
        said = [part for part in (_chosen(question, answer), f"in their words: \"{own}\"" if own else "") if part]
        lines = [*lines, f"{question['prompt']} {'Left to the agent.' if answer['skipped'] else '; '.join(said)}"]
    return lines


def decision_log(card: Mapping[str, Any]) -> str:
    """The decisions as a Markdown file: who (``user:<id>``) and when, then each question with its answer."""
    lines = [f"# Decisions: {card['title']}", "", f"Answered by {card['answered_by']} at {card['answered_at']}."]
    if card.get("context"):
        lines = [*lines, "", card["context"]]
    lines = [*lines, "", "## Decisions"]
    for question, answer in _pairs(card):
        chosen = _chosen(question, answer)
        own = _quoted(answer["other_text"]) if answer["other_text"] else []
        said = ["Left to the agent."] if answer["skipped"] else [*([chosen] if chosen else []), *own]
        lines = [*lines, "", f"### {question['prompt']}", "", *said]
    return "\n".join([*lines, ""])


__all__ = ["AnswersRefused", "FOLLOW_UP_MAX", "OTHER_FRAME", "SKIPPED", "checked_answers", "decision_lines",
           "decision_log", "follow_up_text", "locked_card", "own_words"]
