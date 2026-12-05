"""The watch decider's two model calls (``services.watch_decider``): their user prompts and messages.

The system message is the stored prompt ("watch-diagnosis", "watch-tweak": PRD-294 §4.2), then the answer shape
the decider parses, where it has one. The decider reads the store and calls the model; a prompt test builds the
same messages here with a draft in place of the live text (§4.5). Kept out of services/watch_decider.py, which is
over 800 lines and does not grow.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional


def diagnosis_prompt(*, success_criteria: str, terminal_state: str, verdict_reasoning: Optional[str],
                     evidence: str, allowed_actions: Any) -> str:
    """The diagnosis call's user prompt: what was asked, what happened, the evidence and the actions allowed, then
    the JSON shape the decider reads. ``allowed_actions`` is written as Python writes it (a list's own text)."""
    return f"""\
## What was asked
{success_criteria}

## What happened
Terminal state: {terminal_state}
{f"Verdict reasoning: {verdict_reasoning}" if verdict_reasoning else ""}

## Evidence
{evidence}

## Allowed actions
{allowed_actions}

## Required JSON output
{{
  "cause": "one-paragraph root cause",
  "proposed_action": "one of {allowed_actions}",
  "step_overrides": {{"<step_id>": {{"prompt_template": "..."}}}} or null,
  "confidence": 0.0-1.0
}}
"""


def tweak_prompt(diagnosed_problem: str, steps: str) -> str:
    """The tweak call's user prompt: the diagnosed problem and the playbook's steps (id and current prompt)."""
    return f"""\
## Diagnosed problem
{diagnosed_problem}

## Playbook steps (id + current prompt)
{steps}

Return the JSON tweak now.
"""


def decider_messages(system_text: str, prompt: str, answer_format: str = "") -> List[Dict[str, str]]:
    """One call's messages: ``system_text`` (the stored prompt) then ``answer_format`` as system, ``prompt`` as user."""
    return [
        {"role": "system", "content": system_text + answer_format},
        {"role": "user", "content": prompt},
    ]
