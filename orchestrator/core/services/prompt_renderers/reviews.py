"""Renderers for the reviewers and judges (PRD-294 §4.2, rows 22-26).

None of these prompts has placeholders: the given text is the system message as written, and the user prompt is
the call site's own builder over the case's input. The JSON shape each parser reads is added by that code.

* ``quality-assessor``: ``_build_judge_prompt`` over the Task, its output and its definition of done, with no
  criteria of its own and the deterministic checks passed (a case carries neither).
* ``mission-consistency``: ``VerificationService._build_consistency_prompt`` over the goal and the outputs (JSON).
* ``run-judge``: ``build_run_judge_prompt`` over the run's criteria, inputs (JSON), kind, state and output; the
  mechanical reliability, which a case does not carry, is ``CASE_MECHANICS_RELIABILITY``.
* ``watch-diagnosis`` / ``watch-tweak``: ``services.watch_decider_prompts``, the tweak's answer shape appended to
  the system message as the decider appends it.
"""
from __future__ import annotations

import json
from typing import Any, Mapping

from core.services.prompt_renderers.call import RenderedCall, system_user

# The mechanics score a run-judge case is shown with: a case says nothing of retries, so the run ran clean.
CASE_MECHANICS_RELIABILITY = 1.0


async def render_quality_assessor(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """The Task reviewer: ``text``, then the judge prompt over the case's Task and output."""
    from modules.coordination.deterministic_checks import DeterministicResult
    from modules.coordination.verification import _build_judge_prompt

    user = _build_judge_prompt(
        task_title=case["task_title"], task_description=case["task_description"], output=case["output"],
        verification_criteria=None, deterministic_result=DeterministicResult(passed=True),
        definition_of_done=case["definition_of_done"],
    )
    return RenderedCall(messages=system_user(text, user))


async def render_mission_consistency(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """The Mission reviewer: ``text``, then the consistency prompt over the goal and the Tasks' outputs."""
    from modules.coordination.verification import VerificationService

    user = VerificationService._build_consistency_prompt(case["goal"], json.loads(case["task_outputs"]))
    return RenderedCall(messages=system_user(text, user))


async def render_run_judge(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """A watched run's judge: ``text``, then the run judge prompt over the case's run."""
    from modules.coordination.run_verdict import RunOutputBundle, build_run_judge_prompt

    bundle = RunOutputBundle(text=case["output"], kind=case["run_kind"], terminal_state=case["terminal_state"],
                             mechanics_reliability=CASE_MECHANICS_RELIABILITY, inputs=json.loads(case["run_inputs"]))
    user = build_run_judge_prompt(success_criteria=case["success_criteria"], bundle=bundle)
    return RenderedCall(messages=system_user(text, user))


async def render_watch_diagnosis(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """The watch's diagnosis: ``text``, then the diagnosis prompt over the case's run and evidence."""
    from services.watch_decider_prompts import decider_messages, diagnosis_prompt

    prompt = diagnosis_prompt(
        success_criteria=case["success_criteria"], terminal_state=case["terminal_state"],
        verdict_reasoning=case["verdict_reasoning"], evidence=case["evidence"], allowed_actions=case["allowed_actions"],
    )
    return RenderedCall(messages=tuple(decider_messages(text, prompt)))


async def render_watch_tweak(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """The watch's step rewrite: ``text`` and the answer shape, then the problem and the steps."""
    from services.watch_decider import _TWEAK_ANSWER_FORMAT
    from services.watch_decider_prompts import decider_messages, tweak_prompt

    prompt = tweak_prompt(case["diagnosed_problem"], case["steps"])
    return RenderedCall(messages=tuple(decider_messages(text, prompt, _TWEAK_ANSWER_FORMAT)))
