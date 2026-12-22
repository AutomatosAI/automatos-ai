"""A test case's checks on one answer (PRD-294 §4.5).

* ``must_contain`` and ``must_not_contain`` are text checks, **ignoring case** (both sides are compared
  case-folded); spaces and punctuation count as written. The answer they read is the model's text and, for a
  section of Auto's prompt, each tool call it asked for, one line each, as ``[tool call] name arguments``
  (``answer_text``): a tool call is shown, never run.
* ``expectation`` is judged by the install's default model (D13) with a fixed judging prompt, a code
  constant like the verifier's (``modules/coordination/verification.py``): it answers pass or fail and one
  line why, read with the verifier's own reader (``_extract_judge_json``). A judge answer that cannot be read,
  or a judge that could not be asked, is a failed check that says so; never a pass.

Each check is ``{"check", "text", "passed", "why"}``; ``why`` is None on a text check that passed.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MUST_CONTAIN, MUST_NOT_CONTAIN, EXPECTATION = "must_contain", "must_not_contain", "expectation"
PASS, FAIL = "pass", "fail"
TOOL_CALL_PREFIX = "[tool call]"
JUDGE_ANSWER_MAX_CHARS = 12_000  # the answer as the judge reads it; the verifier's cut
WHY_MAX_CHARS = 200

JUDGE_SYSTEM_PROMPT = """\
You check one answer against one expectation. You did not write the answer.

Decide only whether the answer meets the expectation as it is written. Do not judge style, length or \
anything the expectation does not ask for. If the answer does not clearly meet the expectation, it fails.

Reply with only this JSON object and nothing else:
{"verdict": "pass" or "fail", "why": "one line, at most 200 characters"}"""

UNREADABLE_JUDGE = "The judge's answer could not be read, so this check fails."
JUDGE_NOT_ASKED = "The judge could not be asked, so this check fails."
NO_REASON_GIVEN = "The judge gave no reason."

Judge = Callable[[List[Dict[str, str]]], Awaitable[str]]


def _tool_call_line(call: Mapping[str, Any]) -> Tuple[str, str]:
    function = call.get("function") if isinstance(call.get("function"), Mapping) else call
    name = str(function.get("name") or "")
    arguments = function.get("arguments")
    text = arguments if isinstance(arguments, str) else json.dumps(arguments or {}, sort_keys=True)
    return name, text


def tool_calls_of(response: Any) -> List[Dict[str, str]]:
    """The tool calls a model answer asked for, as ``{"name", "arguments"}``; none are run."""
    calls = getattr(response, "tool_calls", None) or []
    named = (_tool_call_line(call) for call in calls if isinstance(call, Mapping))
    return [{"name": name, "arguments": arguments} for name, arguments in named]


def answer_text(response: Any) -> str:
    """The text the checks read: the answer's content, then one line per tool call it asked for."""
    content = str(getattr(response, "content", None) or "")
    lines = [f"{TOOL_CALL_PREFIX} {call['name']} {call['arguments']}" for call in tool_calls_of(response)]
    return "\n".join(part for part in (content, *lines) if part)


def text_checks(answer: str, must_contain: Sequence[str], must_not_contain: Sequence[str]) -> List[Dict[str, Any]]:
    """The two text checks, ignoring case, in the case's order."""
    folded = answer.casefold()
    found = [{"check": MUST_CONTAIN, "text": text, "passed": text.casefold() in folded,
              "why": None if text.casefold() in folded else f"The answer does not contain “{text}”."}
             for text in must_contain]
    absent = [{"check": MUST_NOT_CONTAIN, "text": text, "passed": text.casefold() not in folded,
               "why": f"The answer contains “{text}”." if text.casefold() in folded else None}
              for text in must_not_contain]
    return [*found, *absent]


def judge_messages(expectation: str, answer: str) -> List[Dict[str, str]]:
    """The fixed judging prompt, then the expectation and the answer (cut at ``JUDGE_ANSWER_MAX_CHARS``)."""
    shown = answer[:JUDGE_ANSWER_MAX_CHARS]
    user = f"## Expectation\n{expectation}\n\n## Answer\n<answer>\n{shown}\n</answer>"
    return [{"role": "system", "content": JUDGE_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _one_line(value: Any) -> str:
    lines = str(value or "").strip().splitlines()
    return lines[0].strip()[:WHY_MAX_CHARS] if lines else ""


def read_verdict(content: Optional[str]) -> Tuple[bool, str]:
    """(passed, why) from a judge's answer; an answer with no readable pass or fail is a failure, said so."""
    from modules.coordination.verification import _extract_judge_json

    raw = _extract_judge_json(content or "")
    verdict = str((raw or {}).get("verdict", "")).strip().lower()
    if verdict not in (PASS, FAIL):
        return False, UNREADABLE_JUDGE
    return verdict == PASS, _one_line(raw.get("why")) or NO_REASON_GIVEN


async def judged(expectation: str, answer: str, judge: Judge) -> Dict[str, Any]:
    """The expectation's check: the judge's verdict, or a failure that says the judge could not be asked."""
    try:
        content = await judge(judge_messages(expectation, answer))
    except Exception:
        logger.exception("[prompt-test] the judge could not be asked")
        return {"check": EXPECTATION, "text": expectation, "passed": False, "why": JUDGE_NOT_ASKED}
    passed, why = read_verdict(content)
    return {"check": EXPECTATION, "text": expectation, "passed": passed, "why": why}


async def check_answer(case: Mapping[str, Any], answer: str, judge: Judge) -> List[Dict[str, Any]]:
    """Every check of ``case`` on ``answer``: the text checks, then the expectation when it has one."""
    checks = text_checks(answer, case.get(MUST_CONTAIN) or (), case.get(MUST_NOT_CONTAIN) or ())
    expectation = case.get(EXPECTATION)
    if expectation:
        return [*checks, await judged(expectation, answer, judge)]
    return checks


__all__ = [
    "EXPECTATION", "JUDGE_NOT_ASKED", "JUDGE_SYSTEM_PROMPT", "MUST_CONTAIN", "MUST_NOT_CONTAIN", "TOOL_CALL_PREFIX",
    "UNREADABLE_JUDGE", "answer_text", "check_answer", "judge_messages", "judged", "read_verdict", "text_checks",
    "tool_calls_of",
]
