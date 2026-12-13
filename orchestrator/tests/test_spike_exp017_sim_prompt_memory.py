"""EXP-017 (IDEA-034 / arXiv:2611.18856v2): SIM prompt-memory invariants & deterministic CRSI replay benchmark."""
from __future__ import annotations

import json
from typing import Dict, Tuple

from services.harness_prompt_draft import case_values, draft_messages, read_draft, read_sim_proposal
from services.harness_prompt_evidence import FailingCase
from services.harness_prompt_sim import (
    MAX_SIM_BYTES,
    calibrate_attempt,
    detect_truncation_fault,
    empty_sim,
    record_attempt,
    record_human_change,
    render_sim_context,
    serialize_sim,
)

SOURCE_CLAUSES = (
    "REDACT_SECRETS",
    "SEPARATE_OPEN_LOOP",
    "NO_RAW_PII",
    "PRESERVE_OWNER_DECISIONS",
    "DISTINGUISH_BUSINESS_FACT",
    "DROP_SMALLTALK",
)
TARGET_CLAUSES = (
    "ISOLATE_GM_SECRET",
    "JSON_FIRST_OUTPUT",
    "KEEP_STORY_TIMELINE",
    "TAG_NPC_RELATIONSHIPS",
    "BOUND_BULLET_LENGTH",
    "EXPLICIT_EMPTY_LIST",
)


def _evaluate_prompt(prompt_text: str) -> Dict[str, bool]:
    """Deterministic 12-case verifier (6 Workspace source safeguards + 6 Story target rules)."""
    results = {f"src_{c.lower()}": (c in prompt_text) for c in SOURCE_CLAUSES}
    results.update({f"tgt_{c.lower()}": (c in prompt_text) for c in TARGET_CLAUSES})
    return results


def _amnesic_proposer(live_text: str, failing_key: str) -> str:
    """Models arXiv:2611.18856v2 HarnessTransfer failure: drops unrecognized source safeguards & retries dead-ends."""
    if failing_key == "tgt_json_first_output":
        # Replaces verbose source safeguards to shorten prompt -> regresses 2 source safeguards!
        trimmed = live_text.replace("REDACT_SECRETS", "").replace("NO_RAW_PII", "")
        return trimmed + "\nJSON_FIRST_OUTPUT"
    clause = failing_key.removeprefix("tgt_").upper()
    return live_text + f"\n{clause}"


def _sim_proposer(live_text: str, failing_key: str, sim: Dict) -> Tuple[str, str]:
    """Models FullSIM: preserves accepted P1 safeguards + human reasons and avoids previously rejected edits."""
    rejected_whats = {
        a["what"] for p in sim["problems"] for a in p["attempts"] if not a["accepted"]
    }
    clause = failing_key.removeprefix("tgt_").upper()
    what = f"append {clause} while preserving P1 source safeguards"
    assert what not in rejected_whats
    return live_text + f"\n{clause}", what


def test_sim_aliases_calibration_human_reasons_and_truncation_fault():
    sim = empty_sim(carried_from="claude-haiku-5-5")
    record_human_change(sim, action="make_live", actor="dave", reason="Keep secret redaction mandatory", at="2026-12-13T10:00:00Z")

    live = {"c1": False, "c2": True, "c3": False}
    # Rejected draft regresses c2 -> must still be logged (Appendix F.2)!
    bad = calibrate_attempt(["c1"], live, {"c1": True, "c2": False, "c3": False})
    assert not bad.accepted and bad.fixed == ["c1"] and bad.regressed == ["c2"]
    record_attempt(sim, round_num=1, domain="workspace", model="gemini-3.8-flash", problem_id=None,
                   problem_name="Ambiguous  Typing", what="rewrite block", predicted=["c1"], outcome=bad)

    # Second attempt uses whitespace-variant name -> merges into P1 via aliases!
    good = calibrate_attempt(["c1", "c3"], live, {"c1": True, "c2": True, "c3": True})
    assert good.accepted and good.missed == [] and good.regressed == []
    record_attempt(sim, round_num=2, domain="workspace", model="gemini-3.8-flash", problem_id=None,
                   problem_name="ambiguous typing", what="add narrow rule", predicted=["c1", "c3"], outcome=good)

    assert len(sim["problems"]) == 1 and sim["problems"][0]["id"] == "P1"
    assert len(sim["problems"][0]["attempts"]) == 2
    assert sim["human_changes"][0]["source"] == "human"
    assert detect_truncation_fault("length", '{"facts": [{"text": "cut') == "parameter_fault:max_tokens_length"
    assert detect_truncation_fault("stop", '{"facts": [{"text": "cut') == "parameter_fault:truncated_json_output"
    assert detect_truncation_fault("stop", '{"facts": []}') is None


def test_sim_stays_under_8kb_after_50_rounds_and_preserves_draft_seam():
    sim = empty_sim(carried_from="claude-haiku-5-5")
    record_human_change(sim, action="make_live", actor="gerard", reason="Never drop secret redaction", at="2026-12-13T10:00:00Z")
    for r in range(1, 51):
        out = calibrate_attempt([f"case_{r}"], {f"case_{r}": False}, {f"case_{r}": (r % 5 == 0)})
        record_attempt(sim, round_num=r, domain="story", model="gemini-3.8-flash", problem_id=None,
                       problem_name=f"Problem {r % 6}", what=("x" * 180) + f" round {r}",
                       predicted=[f"case_{r}"], outcome=out)

    compact = serialize_sim(sim, max_bytes=MAX_SIM_BYTES)
    assert len(compact.encode("utf-8")) <= MAX_SIM_BYTES
    parsed = json.loads(compact)
    assert len(parsed["problems"]) == 6
    assert parsed["human_changes"][0]["reason"] == "Never drop secret redaction"

    # Backward-compatible harness_prompt_draft seam + <sim>/<draft> single-call parsing
    failing = [FailingCase(name="tgt_json_first_output", input={"msg": "hi"}, why="non-json prefix")]
    vals = case_values("memory-distill", "distillation", "Live text", ["text"], failing, sim_json=render_sim_context(sim))
    msgs = draft_messages("System prompt", vals)
    assert "Self-Improvement Memory (SIM)" in msgs[1]["content"]
    raw_answer = '<sim>{"problem_id":"P2","problem_name":"json order","what":"prepend json rule","predicted":["tgt_json_first_output"]}</sim>\n<draft>\nNew prompt\n</draft>'
    assert read_sim_proposal(raw_answer)["problem_id"] == "P2"
    assert read_draft(raw_answer) == "New prompt"


def test_crsi_replay_full_sim_beats_amnesic_harness_transfer():
    seed_prompt = "\n".join(SOURCE_CLAUSES)
    # Seed SIM with P1 provenance from source domain
    sim = empty_sim(carried_from="claude-haiku-5-5")
    seed_outcome = calibrate_attempt(["src_redact_secrets"], {"src_redact_secrets": False}, {"src_redact_secrets": True})
    record_attempt(sim, round_num=0, domain="workspace", model="claude-haiku-5-5", problem_id=None,
                   problem_name="Source safeguards", what="enforce REDACT_SECRETS and NO_RAW_PII",
                   predicted=["src_redact_secrets"], outcome=seed_outcome)

    # Arm A: Amnesic HarnessTransfer attempts tgt_json_first_output -> regresses 2 source safeguards & stalls
    amnesic_prompt = seed_prompt
    amnesic_live = _evaluate_prompt(amnesic_prompt)
    amnesic_candidate = _amnesic_proposer(amnesic_prompt, "tgt_json_first_output")
    amnesic_eval = _evaluate_prompt(amnesic_candidate)
    amnesic_outcome = calibrate_attempt(["tgt_json_first_output"], amnesic_live, amnesic_eval)
    assert not amnesic_outcome.accepted
    assert len(amnesic_outcome.regressed) == 2

    # Arm B: FullSIM solves all 6 target cases across shift with 100% (6/6) source safeguard retention
    sim_prompt = seed_prompt
    for idx, clause in enumerate(TARGET_CLAUSES, start=1):
        key = f"tgt_{clause.lower()}"
        live = _evaluate_prompt(sim_prompt)
        candidate, what = _sim_proposer(sim_prompt, key, sim)
        draft_eval = _evaluate_prompt(candidate)
        outcome = calibrate_attempt([key], live, draft_eval)
        record_attempt(sim, round_num=idx, domain="story", model="gemini-3.8-flash", problem_id="P2",
                       problem_name="Story domain transfer", what=what, predicted=[key], outcome=outcome)
        assert outcome.accepted and outcome.regressed == []
        sim_prompt = candidate

    final_eval = _evaluate_prompt(sim_prompt)
    assert all(final_eval[f"src_{c.lower()}"] for c in SOURCE_CLAUSES)
    assert all(final_eval[f"tgt_{c.lower()}"] for c in TARGET_CLAUSES)
    assert len(serialize_sim(sim).encode("utf-8")) <= MAX_SIM_BYTES
