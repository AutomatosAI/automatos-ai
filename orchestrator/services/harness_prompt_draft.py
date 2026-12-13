"""HARNESS writes a draft of a stored prompt (PRD-294 §4.7, US-304): HARNESS's one model call.

HARNESS makes no model call for any other kind (FR-12): its reading, judging and card modules are held to
that by ``tests/test_prd263_harness_grep_gate.py``. This module is the exception, for ``prompt_change`` only,
and it is not in that gate. It holds:

* **The call's messages** (:func:`draft_messages`): the stored prompt ``harness-prompt-draft`` (read from the
  store at the call, ``live_prompt``) with the answer shape appended by code (``ANSWER_FORMAT``), then a user
  message built from :func:`case_values`: the prompt's name and use, the names the code fills into it, its
  live text and the cases it fails (JSON, at most ``FAILING_CASES_SENT``). A test case of
  ``harness-prompt-draft`` is the same five values, so its renderer builds the same call.
* **The call** (:func:`write_draft`): one call through ``create_llm_manager`` with the contract's service
  name, booked as ``harness_prompt_draft`` (overhead, D15, ``services/credits/classification.py``) under
  ``execution_id`` ``harness_prompt_draft:<key>``, at most ``DRAFT_TIMEOUT_SECONDS``.
* **The answer** (:func:`read_draft`): the text between the ``<draft>`` and ``</draft>`` lines, or None.

The draft is saved and tested by ``services.harness_prompt_jobs``; nothing here writes.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from core.llm import create_llm_manager
from core.services.prompt_contracts.harness import HARNESS_DRAFT_SLUG
from services.harness_prompt_evidence import FailingCase

logger = logging.getLogger(__name__)

HARNESS_DRAFT_PURPOSE = "harness_prompt_draft"  # services/credits/classification.py: overhead (D15)
DRAFT_EXECUTION_PREFIX = "harness_prompt_draft"
DRAFT_TIMEOUT_SECONDS = 180
FAILING_CASES_SENT = 10
NO_PLACEHOLDERS = "none"
DRAFT_START, DRAFT_END = "<draft>", "</draft>"
SIM_START, SIM_END = "<sim>", "</sim>"
# The answer shape the reader needs: code, after the stored text, so an edit of the prompt cannot break it.
ANSWER_FORMAT = (
    "Answer with the whole new text of the prompt between a line that reads <draft> and a line that reads "
    "</draft>, and nothing else between them."
)
SIM_ANSWER_FORMAT = (
    "When a Self-Improvement Memory (SIM) ledger is provided, include a compact JSON object between <sim> and </sim> "
    "with keys problem_id (or null), problem_name, what, and predicted (list of failing case names), followed by the "
    "full prompt between <draft> and </draft>."
)
USER_TEMPLATE = (
    "Prompt: {prompt_name}\n"
    "What uses it: {used_by}\n"
    "Names the code fills in (keep each one, braces included): {placeholders}\n\n"
    "The live text:\n{live_text}\n\n"
    "The test cases it fails (JSON: each case's name, input and why it failed):\n{failing_cases}"
)


def case_values(prompt_name: str, used_by: str, live_text: str, placeholders: Sequence[str],
                failing: Sequence[FailingCase], *, sim_json: Optional[str] = None) -> Dict[str, str]:
    """The five values a draft is written from, as text: the input of a ``harness-prompt-draft`` case."""
    shown = [{"name": case.name, "input": dict(case.input), "why": case.why} for case in failing[:FAILING_CASES_SENT]]
    names = ", ".join("{" + name + "}" for name in sorted(placeholders)) or NO_PLACEHOLDERS
    values = {"prompt_name": prompt_name, "used_by": used_by, "placeholders": names, "live_text": live_text,
              "failing_cases": json.dumps(shown, ensure_ascii=False)}
    if sim_json is not None:
        values["sim_json"] = sim_json
    return values


def draft_messages(text: str, values: Mapping[str, str]) -> Tuple[Mapping[str, str], ...]:
    """The call: ``text`` (the stored prompt) and the answer shape, then the five values (plus optional SIM)."""
    from core.services.prompt_renderers.call import system_user

    system_text = f"{text.rstrip()}\n\n{ANSWER_FORMAT}"
    user_text = USER_TEMPLATE.format(**values)
    sim_json = values.get("sim_json")
    if sim_json:
        system_text = f"{system_text}\n\n{SIM_ANSWER_FORMAT}"
        user_text = f"{user_text}\n\nSelf-Improvement Memory (SIM):\n{sim_json}"
    return system_user(system_text, user_text)


def read_draft(answer: str) -> Optional[str]:
    """The text between the ``<draft>`` and ``</draft>`` lines of ``answer``; None when there is none."""
    start, end = answer.find(DRAFT_START), answer.rfind(DRAFT_END)
    if start < 0 or end <= start:
        return None
    draft = answer[start + len(DRAFT_START):end].strip("\n")
    return draft if draft.strip() else None


def read_sim_proposal(answer: str) -> Optional[Dict[str, Any]]:
    """Parse optional ``<sim>{...}</sim>`` JSON proposal block; None when absent or malformed."""
    start, end = answer.find(SIM_START), answer.find(SIM_END, max(0, answer.find(SIM_START)))
    if start < 0 or end <= start:
        return None
    raw = answer[start + len(SIM_START):end].strip()
    try:
        parsed = json.loads(raw)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _manager(service: str, provider: Optional[str], model: Optional[str], workspace_id: str) -> Any:
    """The manager of the call, booked as a HARNESS draft (built off the event loop: it reads settings)."""
    return create_llm_manager(service_name=service, provider=provider, model=model, workspace_id=workspace_id,
                              request_type=HARNESS_DRAFT_PURPOSE)


def _stored_text() -> str:
    from core.services.prompt_registry import live_prompt

    return live_prompt(HARNESS_DRAFT_SLUG).text


async def write_draft(values: Mapping[str, str], workspace_id: str, key: str) -> Optional[str]:
    """One model call that writes a draft from ``values`` (:func:`case_values`), where the contract's call goes,
    booked in ``workspace_id`` as HARNESS's overhead; the draft, or None when the answer holds none (logged).
    A call that fails or passes ``DRAFT_TIMEOUT_SECONDS`` raises: the caller logs it and raises no card."""
    from core.llm.usage_context import usage_scope
    from core.services.prompt_registry import collect_prompt_reads
    from core.services.prompt_test_checks import answer_text
    from core.services.prompt_test_route import call_args

    args = call_args(HARNESS_DRAFT_SLUG, None, workspace_id)  # the contract names no model setting: no read
    with collect_prompt_reads(), usage_scope(request_type=HARNESS_DRAFT_PURPOSE, inherit=False,
                                             execution_id=f"{DRAFT_EXECUTION_PREFIX}:{key}",
                                             workspace_id=workspace_id):
        text = await asyncio.to_thread(_stored_text)
        llm = await asyncio.to_thread(_manager, args.service, args.provider, args.model, workspace_id)
        response = await asyncio.wait_for(
            llm.generate_response([dict(message) for message in draft_messages(text, values)]),
            DRAFT_TIMEOUT_SECONDS)
    draft = read_draft(answer_text(response))
    if draft is None:
        logger.warning("[HARNESS] The model's answer for %s held no draft between %s and %s", key, DRAFT_START,
                       DRAFT_END)
    return draft


__all__ = [
    "ANSWER_FORMAT", "DRAFT_TIMEOUT_SECONDS", "FAILING_CASES_SENT", "HARNESS_DRAFT_PURPOSE",
    "case_values", "draft_messages", "read_draft", "write_draft",
]
