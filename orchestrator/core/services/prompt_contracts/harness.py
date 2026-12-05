"""HARNESS's own stored prompt (PRD-294 §4.7, US-304): how it writes a draft of a stored prompt.

``harness-prompt-draft`` is the system message of HARNESS's one model call. It has no placeholders: like the
reviewers' prompts, the stored text is the system message as written, and the call site
(``services/harness_prompt_draft.py``) sends what the draft is written from in the user message: the prompt's
name and use, its live text, the names the code fills into it and the test cases it fails. The answer shape the
call site reads (the draft between two marker lines) is code, appended after the stored text, so no edit can
break the reader.
"""
from __future__ import annotations

from core.services.prompt_contracts.contract import PromptContract, PromptRoute

HARNESS_DRAFT_SLUG = "harness-prompt-draft"
# The drafting call runs on the orchestrator's service: the install's own Auto-tier model.
HARNESS_DRAFT_ROUTE = PromptRoute(service="orchestrator")

_HARNESS_DRAFT = """\
You improve one stored prompt of an AI agent platform. The prompt is sent to a model by the platform's code, \
and some of its test cases now fail. You are given the prompt's name, what uses it, its live text, the names \
the code fills into it, and the cases it fails, each with its input and why it failed.

Write a new version of the whole prompt that would pass those cases and keeps everything that already works.

Rules:
- Keep the prompt's purpose, voice and structure. Change only what the failing cases point to.
- Keep every name the code fills in exactly as written, braces included, and add no new name in braces.
- Never weaken a safety rule, a refusal or an output format the prompt asks for.
- Do not mention the test cases, HARNESS or this task in the new text.
- Prefer a small, precise change over a rewrite.
"""

HARNESS_CONTRACTS = (
    PromptContract(
        slug=HARNESS_DRAFT_SLUG, display_name="HARNESS: a draft of a stored prompt", category="harness",
        used_by="HARNESS writes a draft of a stored prompt whose test cases fail",
        call_site="services/harness_prompt_draft.py", placeholders=frozenset(), default=_HARNESS_DRAFT,
        route=HARNESS_DRAFT_ROUTE,
    ),
)

__all__ = ["HARNESS_CONTRACTS", "HARNESS_DRAFT_ROUTE", "HARNESS_DRAFT_SLUG"]
