"""What a stored prompt's test case fills in (PRD-294 §4.5): the one list.

A case is run by rebuilding the call its call site makes, with a given text in place of the stored one,
so its ``input`` names every value that call needs:

* **A section of Auto's system prompt** (``AUTO_CHAT_CONTRACTS``, rows 1-13): ``message`` only, the chat
  message the case sends. Auto's prompt is built around the section in the operator's workspace, so the
  section's own placeholders are filled by that build, never by the case.
* **A whole prompt**: the names its contract fills into the stored text (``placeholders``), plus
  ``CALL_SITE_INPUTS[slug]``: what that call site sends beside the stored text (the planner's goal, the
  question being answered, the transcript to checkpoint, the exchange to distill, the prompt HARNESS drafts). A call-site input
  never shares a name with a placeholder.

``case_input_keys`` answers that set; ``case_input_refusal`` refuses a case that names a key outside it or
leaves one out, in one sentence naming the keys the prompt takes. The case routes, the seed and the
runner read this module; data only, like the contracts.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import FrozenSet, Iterable, Mapping, Optional

from core.services.prompt_contracts.auto_chat import AUTO_CHAT_CONTRACTS
from core.services.prompt_contracts.registry import CONTRACTS

CHAT_MESSAGE_KEY = "message"
CHAT_INPUT: FrozenSet[str] = frozenset({CHAT_MESSAGE_KEY})
AUTO_SECTION_SLUGS: FrozenSet[str] = frozenset(contract.slug for contract in AUTO_CHAT_CONTRACTS)

# What each whole prompt's call site sends beside the stored text, by the name a case gives it.
CALL_SITE_INPUTS: Mapping[str, FrozenSet[str]] = MappingProxyType({
    "routing-classifier": frozenset(),
    "complexity-analyzer": frozenset(),
    "agent-identity": frozenset({"task"}),
    "task-decomposer": frozenset({"goal", "agent_roster"}),
    "mission-replanner": frozenset({"goal", "agent_roster", "completed_tasks", "failed_task", "failure_reason"}),
    "clarification-answer": frozenset({"question", "context"}),
    "task-plan-questions": frozenset({"raw_prompt"}),
    "task-plan-refine": frozenset({"raw_prompt", "answers"}),
    "quality-assessor": frozenset({"task_title", "task_description", "definition_of_done", "output"}),
    "mission-consistency": frozenset({"goal", "task_outputs"}),
    "run-judge": frozenset({"success_criteria", "run_inputs", "run_kind", "terminal_state", "output"}),
    "watch-diagnosis": frozenset({"success_criteria", "terminal_state", "verdict_reasoning", "evidence",
                                  "allowed_actions"}),
    "watch-tweak": frozenset({"diagnosed_problem", "steps"}),
    "workspace-digest": frozenset({"snapshot"}),
    "conversation-summary": frozenset({"conversation"}),
    "thread-checkpoint": frozenset({"transcript"}),
    "calibration": frozenset({"sources"}),
    "check-in-rules": frozenset({"signals", "open_titles", "hidden_titles"}),
    "memory-distill": frozenset({"user_message", "assistant_response"}),
    "socials-compose": frozenset({"material"}),
    "harness-prompt-draft": frozenset({"prompt_name", "used_by", "placeholders", "live_text", "failing_cases"}),
})

NO_CONTRACT = "This prompt is not read by the code any more, so it has no test cases."


def case_input_keys(slug: str) -> FrozenSet[str]:
    """The names a case of ``slug`` fills in: ``message`` for a section of Auto's prompt, else the contract's
    placeholders and the call site's own inputs. None for a slug with no contract."""
    contract = CONTRACTS.get(slug)
    if contract is None:
        return frozenset()
    if slug in AUTO_SECTION_SLUGS:
        return CHAT_INPUT
    return contract.placeholders | CALL_SITE_INPUTS.get(slug, frozenset())


def case_input_refusal(slug: str, names: Iterable[str]) -> Optional[str]:
    """Why a case of ``slug`` cannot fill in exactly ``names``, in the words the screen shows; None when it can."""
    return input_refusal(case_input_keys(slug), names) if slug in CONTRACTS else NO_CONTRACT


def input_refusal(wanted: FrozenSet[str], names: Iterable[str]) -> Optional[str]:
    """Why a case of a prompt that takes ``wanted`` cannot fill in exactly ``names``; None when it can."""
    given = frozenset(names)
    if given == wanted:
        return None
    unknown, missing = sorted(given - wanted), sorted(wanted - given)
    problem = "; ".join((
        *([f"it fills in {', '.join(unknown)}, which this prompt does not take"] if unknown else []),
        *([f"it leaves out {', '.join(missing)}"] if missing else []),
    ))
    return f"This case does not fit the prompt: {problem}. It takes {', '.join(sorted(wanted))}."


__all__ = [
    "AUTO_SECTION_SLUGS", "CALL_SITE_INPUTS", "CHAT_INPUT", "CHAT_MESSAGE_KEY", "NO_CONTRACT", "case_input_keys",
    "case_input_refusal", "input_refusal",
]
