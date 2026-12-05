"""PRD-294 §4.5 (US-204, rows 22-33): rendered with the live text, a case is the call its call site makes today.

For each prompt the call site runs as production runs it, the store holding a live version and a fake model keeping
what it is sent; the same case, rendered with that live text, is the same messages (and tools), byte for byte:

* the Task and Mission reviewers (``verify_task``, ``verify_cross_task_consistency``), a watched run's judge
  (``RunVerdictService._run_judge``), a watch's diagnosis and step rewrite (``WatchDiagnoser``);
* the digest (``digest_service._generate_text``), the chat summary (``ContextGuard._summarize``), the checkpoint
  (``run_thread_checkpoint``), memory from a turn (``SmartMemoryManager._distill_durable_facts``);
* calibration (``calibration_messages``), Auto's workspace check-in (``runner._converse``: its system prompt, start
  message and tools) and a social post's draft (``compose.build_messages``, the conversation ``propose`` sends).

PURE: the store, the model and the workspace's reads are replaced; no database.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import types
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from typing import Mapping

import core.llm as core_llm
from consumers.chatbot import smart_memory
from core.context_guard import ContextGuard
from core.services.prompt_renderers import render_case
from modules.coordination import run_verdict, verification
from modules.coordination.run_verdict import RunOutputBundle, RunVerdictService
from modules.memory import thread_checkpoint as tc
from modules.proactive import check_in_window
from modules.proactive.locale import ENGLISH
from modules.socials import compose
from services import digest_service
from services.calibration import prompt as calibration
from services.calibration.model import MAX_LINE_CHARS, MAX_LINES, OFFERS
from services.proactive import prompts, runner
from services.watch_decider import Diagnosis, WatchDiagnoser
from tests.helpers_prd294_renderers import (  # noqa: F401 - fixtures used by name
    SKILLS,
    WORKSPACE,
    live_text,
    offline,
    store,
)

UNTIL = datetime(2026, 12, 5, 9, 0, tzinfo=timezone.utc)
OUTPUTS = [{"task_id": "1", "title": "Dates", "output": "Launch on 3 March."},
           {"task_id": "2", "title": "Press", "output": "Launch on 9 March."}]
SNAPSHOT = {"counts": {"blocked": 2}, "needs_attention": [{"title": "Invoice run"}], "active": [],
            "recent_completions": [], "state_hash": "h1"}
LINE = 'Keep {transcript}, {prior_block} and {"a": 1} as written'
SAID = 'Keep {user_message} and {"a": {"b": 1}} exactly as I wrote them.'
REPLIED = 'Done: {user_message} stays, and so does {"fact": "x"}.'


class _Model:
    """Answers ``answer``; keeps each call's messages."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.sent: list = []

    async def generate_response(self, messages=None, tools=None, **kwargs):
        self.sent.append(messages)
        return NS(content=self.answer, usage=None)


def _rendered(slug: str, case_input: Mapping[str, str]):
    return asyncio.run(render_case(slug, live_text(slug), case_input, workspace_id=WORKSPACE))


def _judged(monkeypatch) -> None:
    monkeypatch.setattr(verification, "_select_verifier_model", lambda executor: "judge-model")
    monkeypatch.setattr(run_verdict, "_select_verifier_model", lambda executor: "judge-model")


# ── the reviewers and judges ──────────────────────────────────────────────────

def test_the_task_reviewers_call_is_the_render(store, monkeypatch):  # noqa: F811
    _judged(monkeypatch)
    model = _Model(json.dumps({"relevance": 0.9, "completeness": 0.8, "accuracy": 0.9, "format_compliance": 1.0,
                               "confidence": 0.95, "reasoning": "Grounded.", "suggestions": []}))
    monkeypatch.setattr(verification, "create_llm_manager", lambda **kwargs: model)
    output = "Revenue rose 12% in the quarter, led by renewals in the north region, as the report shows."
    asyncio.run(verification.VerificationService().verify_task(
        task_title="Write the summary", task_description="Summarise the quarterly report", output=output,
        verification_criteria=[]))

    case_input = {"task_title": "Write the summary", "task_description": "Summarise the quarterly report",
                  "definition_of_done": "", "output": output}
    assert list(_rendered("quality-assessor", case_input).messages) == model.sent[0]


def test_the_mission_reviewers_call_is_the_render(store, monkeypatch):  # noqa: F811
    _judged(monkeypatch)
    model = _Model(json.dumps({"passed": True, "score": 0.9, "reasoning": "Consistent.", "issues": []}))
    monkeypatch.setattr(verification, "create_llm_manager", lambda **kwargs: model)
    asyncio.run(verification.VerificationService().verify_cross_task_consistency(
        run_id=uuid.uuid4(), goal="Plan the launch", task_outputs=OUTPUTS))

    case_input = {"goal": "Plan the launch", "task_outputs": json.dumps(OUTPUTS)}
    assert list(_rendered("mission-consistency", case_input).messages) == model.sent[0]


def test_a_watched_runs_judge_call_is_the_render(store, monkeypatch):  # noqa: F811
    _judged(monkeypatch)
    model = _Model(json.dumps({"business_usefulness": 0.7, "completeness": 0.9, "evidence_quality": 0.9,
                               "clarity": 0.9, "actionability": 0.9, "confidence": 0.9, "reasoning": "Usable.",
                               "caveats": []}))
    watch = NS(id=uuid.uuid4(), workspace_id=uuid.uuid4(), success_criteria="The quarterly report")
    bundle = RunOutputBundle(text="Revenue rose 12%.", kind="playbook_execution", terminal_state="completed",
                             mechanics_reliability=1.0)
    asyncio.run(RunVerdictService()._run_judge(watch, bundle, "hash", lambda w, m: model))

    case_input = {"success_criteria": "The quarterly report", "run_inputs": "null", "run_kind": "playbook_execution",
                  "terminal_state": "completed", "output": "Revenue rose 12%."}
    assert list(_rendered("run-judge", case_input).messages) == model.sent[0]


def test_a_watchs_diagnosis_call_is_the_render(store, monkeypatch):  # noqa: F811
    evidence = '{"error_message": "timeout"}'
    monkeypatch.setattr(WatchDiagnoser, "_collect_evidence", staticmethod(lambda db, watch, terminal_state: evidence))
    model = _Model(json.dumps({"cause": "No quarter named.", "proposed_action": "escalate", "step_overrides": None,
                               "confidence": 0.8}))
    watch = NS(id=uuid.uuid4(), workspace_id=None, target_type="board_task", success_criteria="Ship the report",
               title="Watch")
    asyncio.run(WatchDiagnoser(llm_factory=lambda w: model).diagnose(
        None, watch, terminal_state="failed", verdict_reasoning="Missing figures", allowed_actions=["escalate"]))

    case_input = {"success_criteria": "Ship the report", "terminal_state": "failed",
                  "verdict_reasoning": "Missing figures", "evidence": evidence, "allowed_actions": "['escalate']"}
    assert list(_rendered("watch-diagnosis", case_input).messages) == model.sent[0]


def test_a_watchs_step_rewrite_call_is_the_render(store, monkeypatch):  # noqa: F811
    monkeypatch.setattr(WatchDiagnoser, "_collect_recipe_steps", staticmethod(lambda db, watch: "- s1: Write it"))
    model = _Model(json.dumps({"step_overrides": {"s1": {"prompt_template": "Write the Q3 report."}}}))
    watch = NS(id=uuid.uuid4(), workspace_id=None, target_type="playbook_execution", target_id="e-1")
    diagnosis = Diagnosis(cause="The step never names the quarter.", proposed_action="tweak_rerun")
    asyncio.run(WatchDiagnoser(llm_factory=lambda w: model).draft_tweak(None, watch, diagnosis=diagnosis))

    case_input = {"diagnosed_problem": "The step never names the quarter.", "steps": "- s1: Write it"}
    assert list(_rendered("watch-tweak", case_input).messages) == model.sent[0]


# ── the summaries and memory ──────────────────────────────────────────────────

def test_the_digest_call_is_the_render(store):  # noqa: F811
    model = _Model("Two Tasks are blocked on the invoice run.")
    asyncio.run(digest_service._generate_text(SNAPSHOT, "ws-1", lambda: model))

    assert list(_rendered("workspace-digest", {"snapshot": json.dumps(SNAPSHOT)}).messages) == model.sent[0]


def test_the_summary_call_is_the_render(store):  # noqa: F811
    conversation = 'User: keep {"a": 1} as I wrote it\nAssistant: Noted.\n' * 400
    model = _Model("They kept the March date.")
    asyncio.run(ContextGuard()._summarize(conversation, model))

    assert list(_rendered("conversation-summary", {"conversation": conversation}).messages) == model.sent[0]


def test_the_checkpoint_call_is_the_render(store, monkeypatch):  # noqa: F811
    model = _Model('{"topic": "T", "last_summary": "", "next_step": null, "decisions": [], "open_questions": []}')
    chat = types.SimpleNamespace(id="chat-1", user_id=7, summary=None)
    messages = [{"role": "user", "parts": [{"type": "text", "text": LINE}]} for _ in range(4)]
    monkeypatch.setattr(tc, "_load_chat", lambda db, ws, cid: chat)
    monkeypatch.setattr(tc, "_load_messages", lambda db, cid: messages)
    monkeypatch.setattr(core_llm, "create_llm_manager", lambda **kwargs: model)
    db = types.SimpleNamespace(commit=lambda: None, rollback=lambda: None)
    asyncio.run(tc.run_thread_checkpoint(db, workspace_id="ws-1", chat_id="chat-1", trigger=tc.IDLE_SWEEP))

    case_input = {"prior_block": "", "answer_format": tc.CHECKPOINT_ANSWER_FORMAT,
                  "transcript": "\n".join([f"User: {LINE}"] * 4)}
    assert list(_rendered("thread-checkpoint", case_input).messages) == model.sent[0]


def test_the_memory_distill_call_is_the_render(store, monkeypatch):  # noqa: F811
    model = _Model("[]")

    async def _no_profile(workspace_id, agent_id):
        return None

    monkeypatch.setattr(core_llm, "create_llm_manager", lambda **kwargs: model)
    monkeypatch.setattr("modules.memory.memory_profiles.distillation_profile", _no_profile)
    manager = object.__new__(smart_memory.SmartMemoryManager)
    asyncio.run(manager._distill_durable_facts(SAID, REPLIED, workspace_id="ws-1", agent_id=7))

    case_input = {"memory_profile": "", "user_message": SAID, "assistant_response": REPLIED}
    assert list(_rendered("memory-distill", case_input).messages) == model.sent[0]


# ── calibration, the check-in and a social post ───────────────────────────────

def test_the_calibration_call_is_the_render(store):  # noqa: F811
    sent = calibration.calibration_messages(ENGLISH, [])

    case_input = {"max_lines": str(MAX_LINES), "line_chars": str(MAX_LINE_CHARS), "offers": str(OFFERS),
                  "offer_chars": str(calibration.OFFER_CHARS), "language": "English", "sources": sent[1]["content"]}
    assert list(_rendered("calibration", case_input).messages) == sent


def test_autos_workspace_check_in_is_the_render(offline, monkeypatch):  # noqa: F811
    specs: list = []

    async def _loop(db, llm, spec):
        specs.append(spec)
        return NS(model="m", tokens=0, cost_usd=0.0, error_class=None)

    monkeypatch.setattr(runner, "run_loop", _loop)
    monkeypatch.setattr(runner, "_now", lambda: UNTIL)
    monkeypatch.setattr("core.llm.usage_context.usage_scope", lambda *args, **kwargs: contextlib.nullcontext())
    monkeypatch.setattr("services.credits.asks.ask_scope", lambda *args, **kwargs: contextlib.nullcontext())
    task = prompts.workspace_task([], check_in_window(None, UNTIL), UNTIL, ["Open one"], [])
    record = NS(run_id=uuid.uuid4(), workspace_id=WORKSPACE, agent_id=None)
    llm = runner.heartbeat_llm(WORKSPACE, None)
    plan = runner._Plan(record=record, task=task, agent=runner.AUTO, reads=(), llm=llm)
    asyncio.run(runner._converse(None, plan, UNTIL))
    [spec] = specs

    rendered = _rendered("check-in-rules", {"signals": "(none)", "open_titles": '"Open one"',
                                            "hidden_titles": "(none)"})

    assert list(rendered.messages) == [{"role": "system", "content": spec.system_prompt},
                                       {"role": "user", "content": spec.start_message}]
    assert rendered.tools == spec.tools
    assert "LIVE[check-in-rules]" in spec.system_prompt


def test_a_social_posts_draft_call_is_the_render(offline):  # noqa: F811
    ctx = compose.ComposeContext(brief="Launch day", format=None, channels=[], templates=[], candidates=[],
                                 skills=dict(SKILLS), template_id="t-1", recent_openings=("We opened early",))
    sent = compose.build_messages(ctx)

    assert list(_rendered("socials-compose", {"material": sent[1]["content"]}).messages) == sent
