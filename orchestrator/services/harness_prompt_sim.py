"""EXP-017 (IDEA-034 / arXiv:2611.18856v2): Self-Improvement Memory (SIM) engine for HARNESS prompt evolution.

Pure Python (zero DB, LLM, or tool-executor imports — safe for PRD-263 ``GATED``). Persists structured
causal edit history across rounds, human ``Make Live`` / ``Roll Back`` / ``Reset`` rationales, deterministic
predicted-vs-observed calibration, ``finish_reason == "length"`` truncation fault separation, and lossless
8 KB serialization without vector RAG.
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

MAX_SIM_BYTES = 8192
_SPACE_RE = re.compile(r"\s+")

SIM_USAGE_RULES: tuple[str, ...] = (
    "Read the full SIM ledger before proposing any edit.",
    "Preserve interface-stable safeguards opened by accepted problems or human operators.",
    "Recalibrate model-dependent formatting or budget rules rather than deleting domain safeguards.",
    "Revise or drop dataset-specific heuristics only when observed regressions justify it.",
    "Never retry a rejected direction unless the failure mechanism has changed.",
    "Reuse an existing problem_id via aliases when the root cause matches; open a new problem_id otherwise.",
    "State explicit predicted case names in <sim> so code can calibrate fixed, missed, and regressed outcomes.",
    "Separate parameter/truncation faults (finish_reason=length) from prompt-wording faults.",
)


@dataclass(frozen=True)
class CalibrationOutcome:
    fixed: List[str]
    missed: List[str]
    regressed: List[str]
    passed: int
    total: int
    accepted: bool


def empty_sim(carried_from: Optional[str] = None) -> Dict[str, Any]:
    """Return a fresh Appendix D.3 SIM ledger."""
    return {
        "next_id": 1,
        "carried_from": carried_from,
        "aliases": {},
        "human_changes": [],
        "problems": [],
    }


def normalize_problem_name(name: str) -> str:
    """Deterministic lowercase single-space key used for exact-text alias resolution."""
    return _SPACE_RE.sub(" ", (name or "").strip().lower())


def resolve_or_open_problem(sim: Dict[str, Any], *, problem_id: Optional[str], problem_name: str, round_num: int) -> Dict[str, Any]:
    """Find an existing problem by id or normalized alias, or allocate the next ``P{n}``."""
    norm = normalize_problem_name(problem_name)
    by_id = {p["id"]: p for p in sim["problems"]}
    if problem_id and problem_id in by_id:
        if norm and norm not in sim["aliases"]:
            sim["aliases"][norm] = problem_id
        return by_id[problem_id]

    if norm and norm in sim["aliases"] and sim["aliases"][norm] in by_id:
        return by_id[sim["aliases"][norm]]

    new_id = f"P{sim['next_id']}"
    sim["next_id"] += 1
    problem = {"id": new_id, "name": problem_name.strip() or new_id, "opened_round": int(round_num), "attempts": []}
    sim["problems"].append(problem)
    if norm:
        sim["aliases"][norm] = new_id
    return problem


def calibrate_attempt(
    predicted: Iterable[str],
    live_results: Mapping[str, bool],
    draft_results: Mapping[str, bool],
) -> CalibrationOutcome:
    """Deterministically compare ``draft_results`` against ``live_results`` and the proposer's ``predicted`` list."""
    pred_set = {str(name) for name in predicted}
    fixed = sorted(k for k, was_ok in live_results.items() if not was_ok and draft_results.get(k, False))
    regressed = sorted(k for k, was_ok in live_results.items() if was_ok and not draft_results.get(k, False))
    missed = sorted(k for k in pred_set if k in live_results and not draft_results.get(k, False))
    passed = sum(1 for ok in draft_results.values() if ok)
    total = len(draft_results)
    live_passed = sum(1 for ok in live_results.values() if ok)
    accepted = bool(not regressed and passed > live_passed)
    return CalibrationOutcome(
        fixed=fixed, missed=missed, regressed=regressed, passed=passed, total=total, accepted=accepted,
    )


def detect_truncation_fault(finish_reason: Optional[str], answer_text: str) -> Optional[str]:
    """Classify token-budget truncation before blaming prompt wording."""
    if (finish_reason or "").strip().lower() in {"length", "max_tokens"}:
        return "parameter_fault:max_tokens_length"
    stripped = (answer_text or "").strip()
    if stripped.startswith("{") and not stripped.endswith("}"):
        return "parameter_fault:truncated_json_output"
    return None


def record_attempt(
    sim: Dict[str, Any],
    *,
    round_num: int,
    domain: str,
    model: str,
    problem_id: Optional[str],
    problem_name: str,
    what: str,
    predicted: Sequence[str],
    outcome: CalibrationOutcome,
    sample: int = 1,
    files: Sequence[str] = (),
) -> Dict[str, Any]:
    """Append an accepted or rejected attempt (Appendix F.2) to the SIM ledger."""
    problem = resolve_or_open_problem(sim, problem_id=problem_id, problem_name=problem_name, round_num=round_num)
    entry = {
        "round": int(round_num),
        "sample": int(sample),
        "accepted": bool(outcome.accepted),
        "domain": domain,
        "model": model,
        "what": what.strip(),
        "files": list(files),
        "predicted": list(predicted),
        "fixed": list(outcome.fixed),
        "missed": list(outcome.missed),
        "regressed": list(outcome.regressed),
        "passed": int(outcome.passed),
        "total": int(outcome.total),
    }
    problem["attempts"].append(entry)
    return entry


def record_human_change(
    sim: Dict[str, Any],
    *,
    action: str,
    actor: str,
    reason: str,
    at: str,
) -> Dict[str, Any]:
    """Persist human Make Live / Roll Back / Reset rationale so HARNESS never silently reverts operator intent."""
    record = {"source": "human", "action": action, "actor": actor, "reason": reason.strip(), "at": at}
    sim["human_changes"].append(record)
    return record


def _prune_oldest_rejected(data: Dict[str, Any]) -> bool:
    """Drop the single oldest rejected attempt (keeping at least one attempt per problem) to stay <= max_bytes."""
    for problem in data["problems"]:
        attempts = problem["attempts"]
        if len(attempts) <= 1:
            continue
        for idx, attempt in enumerate(attempts):
            if not attempt.get("accepted"):
                attempts.pop(idx)
                return True
    return False


def _trim_superseded_accepted(data: Dict[str, Any]) -> bool:
    """Compact oldest superseded accepted attempt descriptions only after all extra rejected attempts are pruned."""
    for problem in data["problems"]:
        attempts = problem["attempts"]
        if len(attempts) > 2:
            attempts.pop(0)
            return True
    return False


def serialize_sim(sim: Mapping[str, Any], max_bytes: int = MAX_SIM_BYTES) -> str:
    """Serialize SIM to compact JSON <= ``max_bytes``, preserving open problems, aliases, and human reasons."""
    data = copy.deepcopy(dict(sim))
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    while len(raw.encode("utf-8")) > max_bytes:
        if not _prune_oldest_rejected(data) and not _trim_superseded_accepted(data):
            break
        raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return raw


def render_sim_context(sim: Mapping[str, Any], max_bytes: int = MAX_SIM_BYTES) -> str:
    """Render the 8 usage rules + compact SIM JSON for the prompt drafter."""
    rules = "\n".join(f"{idx}. {rule}" for idx, rule in enumerate(SIM_USAGE_RULES, start=1))
    return f"SIM rules:\n{rules}\n\nSIM ledger (JSON):\n{serialize_sim(sim, max_bytes=max_bytes)}"
