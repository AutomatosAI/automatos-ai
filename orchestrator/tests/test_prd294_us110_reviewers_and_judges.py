"""PRD-294 Wave 1 (US-110): the reviewers and judges send their stored prompt, and their answers are still parsed.

Rows 22 to 26 of PRD-294 §4.2: ``quality-assessor`` and ``mission-consistency`` (the Task and Mission
reviewers), ``run-judge`` (a watched run's judge), ``watch-diagnosis`` and ``watch-tweak`` (a watch's two jobs).

* With a saved live version, the system prompt each sends is the saved text, a JSON example's braces as written.
* With the store unreadable, each sends the text it sent before the store was read.
* The answer's shape is code, after the stored text: in the user prompt for four of them, appended to the system
  prompt for ``watch-tweak``. A saved version without it still gets it, and the answer is still parsed.

PURE: the store read and the model are replaced; no database, no model.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

import pytest
from sqlalchemy.exc import OperationalError

from core.services import prompt_registry as registry_module
from core.services.prompt_contracts import get_contract
from core.services.prompt_registry import PromptRegistry
from modules.coordination import run_verdict, verification
from modules.coordination.run_verdict import RunOutputBundle, RunVerdictService
from services.watch_decider import _TWEAK_ANSWER_FORMAT, Diagnosis, WatchDiagnoser

# A saved version with a JSON example and no answer shape of its own.
SAVED = 'Review as a strict editor would. Cite like {"source": "D1"}; never {"invent": true}.'

# The text watch-tweak sent before the store was read: its default then, answer shape included.
TWEAK_BEFORE = (
    "You are drafting a one-shot prompt tweak for a playbook step that produced\n"
    "weak output. Rewrite the step prompt to fix the diagnosed problem while\n"
    "keeping the step's original job. Return ONLY a JSON object:\n"
    '{"step_overrides": {"<step_id>": {"prompt_template": "..."}}}\n'
)


class _Model:
    """Answers ``answer`` and keeps every message list it was sent."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.sent: list = []

    async def generate_response(self, messages):
        self.sent.append(messages)
        return SimpleNamespace(content=self.answer, usage=None)


def _quality(monkeypatch, model):
    monkeypatch.setattr(verification, "create_llm_manager", lambda **kw: model)
    return asyncio.run(verification.VerificationService().verify_task(
        task_title="Write the summary", task_description="Summarise the quarterly report",
        output="Revenue rose 12% in the quarter, led by renewals in the north region, as the report shows.",
        verification_criteria=[]))


def _consistency(monkeypatch, model):
    monkeypatch.setattr(verification, "create_llm_manager", lambda **kw: model)
    return asyncio.run(verification.VerificationService().verify_cross_task_consistency(
        run_id=uuid.uuid4(), goal="Plan the launch",
        task_outputs=[{"task_id": "1", "title": "Dates", "output": "Launch on 3 March."},
                      {"task_id": "2", "title": "Press", "output": "Launch on 9 March."}]))


def _run_judge(monkeypatch, model):
    watch = SimpleNamespace(id=uuid.uuid4(), workspace_id=uuid.uuid4(), success_criteria="The quarterly report")
    bundle = RunOutputBundle(text="Revenue rose 12%.", kind="playbook_execution", terminal_state="completed",
                             mechanics_reliability=1.0)
    return asyncio.run(RunVerdictService()._run_judge(watch, bundle, "hash", lambda w, m: model))


def _diagnosis(monkeypatch, model):
    watch = SimpleNamespace(id=uuid.uuid4(), workspace_id=None, target_type="board_task",
                            success_criteria="Ship the report", title="Watch")
    return asyncio.run(WatchDiagnoser(llm_factory=lambda w: model).diagnose(
        None, watch, terminal_state="failed", verdict_reasoning=None, allowed_actions=["escalate"]))


def _tweak(monkeypatch, model):
    monkeypatch.setattr(WatchDiagnoser, "_collect_recipe_steps", staticmethod(lambda db, watch: "- s1: Write it"))
    watch = SimpleNamespace(id=uuid.uuid4(), workspace_id=None, target_type="playbook_execution", target_id="e-1")
    diagnosis = Diagnosis(cause="The step never names the quarter.", proposed_action="tweak_rerun")
    return asyncio.run(WatchDiagnoser(llm_factory=lambda w: model).draft_tweak(None, watch, diagnosis=diagnosis))


@dataclass(frozen=True, eq=False)
class _Case:
    slug: str
    run: Callable[[Any, _Model], Any]
    answer: dict
    parsed: Callable[[Any], bool]  # the answer was read into the result
    shape_in: str                  # "user": the user prompt holds the shape; "system": appended after the stored text
    shape_marker: str
    appended: str = ""             # what the code appends to the stored text in the system prompt
    before: str = ""               # the text sent before the store was read; "" = the contract's default


CASES = (
    _Case("quality-assessor", _quality,
          {"relevance": 0.9, "completeness": 0.8, "accuracy": 0.9, "format_compliance": 1.0, "confidence": 0.95,
           "reasoning": "Grounded.", "suggestions": ["Name the region's figure."]},
          lambda r: r.scores["completeness"] == 0.8 and r.suggestions == ["Name the region's figure."]
          and r.reasoning == "Grounded.",
          "user", '"format_compliance": 0.0-1.0'),
    _Case("mission-consistency", _consistency,
          {"passed": False, "score": 0.4, "reasoning": "The dates disagree.",
           "issues": [{"task_ids": ["1", "2"], "description": "Launch date differs", "severity": "high"}]},
          lambda r: r.passed is False and r.score == 0.4 and r.issues[0].task_ids == ["1", "2"]
          and r.issues[0].severity == "high",
          "user", '"severity": "high|medium|low"'),
    _Case("run-judge", _run_judge,
          {"business_usefulness": 0.7, "completeness": 0.9, "evidence_quality": 0.9, "clarity": 0.9,
           "actionability": 0.9, "confidence": 0.9, "reasoning": "Usable.", "caveats": ["Figures unaudited"]},
          lambda r: r.dimension_scores["business_usefulness"] == 0.7 and r.caveats == ["Figures unaudited"]
          and not r.judge_failed,
          "user", '"caveats": ["Concrete caveat 1", "Caveat 2"]'),
    _Case("watch-diagnosis", _diagnosis,
          {"cause": "The brief never named the quarter.", "proposed_action": "escalate", "step_overrides": None,
           "confidence": 0.8},
          lambda r: r.cause == "The brief never named the quarter." and r.proposed_action == "escalate"
          and r.confidence == 0.8,
          "user", '"proposed_action": "one of'),
    _Case("watch-tweak", _tweak,
          {"step_overrides": {"s1": {"prompt_template": "Write the Q3 report."}}},
          lambda r: r == {"s1": {"prompt_template": "Write the Q3 report."}},
          "system", '{"step_overrides": {"<step_id>": {"prompt_template": "..."}}}',
          appended=_TWEAK_ANSWER_FORMAT, before=TWEAK_BEFORE),
)
IDS = [case.slug for case in CASES]


@pytest.fixture
def store(monkeypatch):
    """A fresh process registry over a store holding ``store[slug]`` as live version 3; no verifier lookup."""
    saved: dict = {}
    monkeypatch.setattr(registry_module, "prompt_registry", PromptRegistry())
    monkeypatch.setattr(registry_module, "_load_live_version",
                        lambda slug: (saved[slug], 3) if slug in saved else None)
    monkeypatch.setattr(verification, "_select_verifier_model", lambda executor: "judge-model")
    monkeypatch.setattr(run_verdict, "_select_verifier_model", lambda executor: "judge-model")
    return saved


def _sent(case: _Case, monkeypatch) -> tuple:
    model = _Model(json.dumps(case.answer))
    result = case.run(monkeypatch, model)
    assert len(model.sent) == 1, f"{case.slug}: one model call"
    return model.sent[0], result


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_a_saved_version_is_the_system_prompt_sent_with_its_braces_as_written(case, store, monkeypatch):
    store[case.slug] = SAVED

    messages, _ = _sent(case, monkeypatch)

    assert messages[0] == {"role": "system", "content": SAVED + case.appended}


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_the_answer_is_still_parsed_after_a_saved_version_replaces_the_stored_text(case, store, monkeypatch):
    store[case.slug] = SAVED

    messages, result = _sent(case, monkeypatch)

    assert result is not None and case.parsed(result), f"{case.slug}: the answer was not read"
    shaped = messages[-1] if case.shape_in == "user" else messages[0]
    assert case.shape_marker in shaped["content"], "the answer's shape is sent, from code"
    assert case.shape_marker not in SAVED


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_with_the_store_unreadable_the_text_sent_before_is_sent(case, store, monkeypatch):
    def _down(slug):
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    monkeypatch.setattr(registry_module, "_load_live_version", _down)

    messages, result = _sent(case, monkeypatch)

    assert messages[0]["content"] == (case.before or get_contract(case.slug).default)
    assert result is not None and case.parsed(result)


def test_the_tweak_answer_shape_is_code_after_the_stored_text():
    """The parser reads ``step_overrides``: its shape is never in the text a person can edit."""
    default = get_contract("watch-tweak").default

    assert '"step_overrides"' not in default
    assert default + _TWEAK_ANSWER_FORMAT == TWEAK_BEFORE


def test_a_changed_version_is_read_at_the_next_call(store, monkeypatch):
    store["run-judge"] = SAVED
    first, _ = _sent(CASES[2], monkeypatch)
    store["run-judge"] = "Judge as the requester would."
    registry_module.prompt_registry.clear_cache("run-judge")

    second, _ = _sent(CASES[2], monkeypatch)

    assert first[0]["content"] == SAVED
    assert second[0]["content"] == "Judge as the requester would."
