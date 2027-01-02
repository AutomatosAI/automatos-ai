"""PRD-328 Wave 3 (US-302): HARNESS Diagnostics & PDLC Compound Learning Bridge.

Analyzes persisted native or imported external CLI trajectories for recurring canonical tool
failures and crashed/interrupted sandbox actions, then feeds typed ``LearningProposal`` candidates
through ``PRD-325``'s deterministic Stage B1 editorial gate (``services.pdlc.compound_gate``).
Leaves ``harness_diagnose.py``'s ``DIAGNOSE_READS`` contract untouched.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.models.pdlc_compound import (
    COMPOUND_KIND_PITFALL,
    COMPOUND_STATUS_PENDING,
    PdlcCompoundLearning,
)
from core.models.trajectories import TrajectoryRecord
from services.pdlc.base_ref_files import BaseRefFileProvider
from services.pdlc.compound_extract import LearningProposal, Provenance
from services.pdlc.compound_gate import (
    DECISION_ACCEPT,
    DECISION_HOLD_FOR_HUMAN,
    DECISION_SUPERSEDE_REQUIRED,
    GateDecision,
    evaluate_stage_b1,
)
from services.trajectories.redaction import scrub_text_bounded
from services.trajectories.repository import read_trajectory_jsonl

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9._-]+")
_PERSISTABLE_DECISIONS = frozenset({DECISION_ACCEPT, DECISION_HOLD_FOR_HUMAN, DECISION_SUPERSEDE_REQUIRED})


class _EmptyFileProvider(BaseRefFileProvider):
    """Read-only empty repo file provider used when trajectory diagnostics have no git checkout."""

    def __init__(self, base_ref: str = "trajectory") -> None:
        super().__init__(base_ref=base_ref)

    def exists(self, path: str) -> bool:
        return False

    def read_text(self, path: str) -> Optional[str]:
        return None

    def list_files(self, prefix: str = "") -> List[str]:
        return []


@dataclass(frozen=True)
class FailureCluster:
    action_name: str
    canonical_kind: str
    occurrences: int
    sample_error: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_name": self.action_name,
            "canonical_kind": self.canonical_kind,
            "occurrences": self.occurrences,
            "sample_error": self.sample_error,
        }


@dataclass(frozen=True)
class TrajectoryDiagnosticReport:
    trajectory_id: str
    source_runtime: str
    source_kind: str
    status: str
    step_count: int
    action_count: int
    failed_action_count: int
    failure_rate: float
    interrupted_actions: List[Dict[str, str]] = field(default_factory=list)
    failure_clusters: List[FailureCluster] = field(default_factory=list)
    recommended_actions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "source_runtime": self.source_runtime,
            "source_kind": self.source_kind,
            "status": self.status,
            "step_count": self.step_count,
            "action_count": self.action_count,
            "failed_action_count": self.failed_action_count,
            "failure_rate": self.failure_rate,
            "interrupted_actions": list(self.interrupted_actions),
            "failure_clusters": [c.to_dict() for c in self.failure_clusters],
            "recommended_actions": list(self.recommended_actions),
        }


def _extract_error_snippet(action: Dict[str, Any]) -> str:
    err = action.get("error")
    if isinstance(err, dict):
        msg = str(err.get("message") or err.get("code") or "")
        if msg:
            return scrub_text_bounded(msg, redact_pii=True)[:240]
    if isinstance(err, str) and err:
        return scrub_text_bounded(err, redact_pii=True)[:240]
    out = action.get("output")
    parts = out if isinstance(out, list) else (out.get("content") if isinstance(out, dict) else [])
    for part in (parts or []):
        if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
            return scrub_text_bounded(str(part["text"]), redact_pii=True)[:240]
    return "action failed without diagnostic message"


def _is_failed_action(action: Dict[str, Any]) -> bool:
    return bool(action.get("errored") or action.get("error"))


def _collect_step_failures(
    actions: Any,
    counts: Counter[Tuple[str, str]],
    samples: Dict[Tuple[str, str], str],
) -> None:
    if not isinstance(actions, list):
        return
    for action in actions:
        if not isinstance(action, dict) or not _is_failed_action(action):
            continue
        name = str(action.get("name") or "unknown")[:80]
        canonical = action.get("canonical")
        kind = str((canonical.get("type") or canonical.get("kind") or "other") if isinstance(canonical, dict) else "other")[:32]
        key = (name, kind)
        counts[key] += 1
        if key not in samples:
            samples[key] = _extract_error_snippet(action)


def _parse_failure_clusters(jsonl_text: Optional[str]) -> List[FailureCluster]:
    if not jsonl_text:
        return []
    counts: Counter[Tuple[str, str]] = Counter()
    samples: Dict[Tuple[str, str], str] = {}
    for raw_line in jsonl_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("type") == "step":
            step = obj.get("step")
            if isinstance(step, dict):
                _collect_step_failures(step.get("actions"), counts, samples)
    return [
        FailureCluster(action_name=name, canonical_kind=kind, occurrences=cnt, sample_error=samples[(name, kind)])
        for (name, kind), cnt in counts.most_common(10)
    ]


def diagnose_trajectory_record(record: TrajectoryRecord) -> TrajectoryDiagnosticReport:
    """Inspect a persisted trajectory and return structured failure & crash diagnostics."""
    jsonl_text = read_trajectory_jsonl(record)
    clusters = _parse_failure_clusters(jsonl_text)
    interrupted = [
        {str(k): scrub_text_bounded(str(v), redact_pii=True)[:240] for k, v in item.items()}
        for item in (record.interrupted_actions or [])
        if isinstance(item, dict)
    ]
    action_count = int(record.action_count or 0)
    failed_count = int(record.failed_action_count or 0)
    rate = round(failed_count / action_count, 4) if action_count > 0 else 0.0
    recs: List[str] = []
    if interrupted:
        names = ", ".join(sorted({i.get("name") or i.get("action_name") or "action" for i in interrupted})[:5])
        recs.append(f"Guard against sandbox termination during {names}; add timeout or checkpointing.")
    for cluster in clusters[:3]:
        recs.append(
            f"Stabilize {cluster.canonical_kind} tool '{cluster.action_name}' "
            f"({cluster.occurrences}x failure): {cluster.sample_error[:120]}"
        )
    if not recs:
        recs.append("No recurring tool failures or interrupted sandbox actions detected.")
    return TrajectoryDiagnosticReport(
        trajectory_id=str(record.id),
        source_runtime=record.source_runtime,
        source_kind=record.source_kind,
        status=record.status,
        step_count=int(record.step_count or 0),
        action_count=action_count,
        failed_action_count=failed_count,
        failure_rate=rate,
        interrupted_actions=interrupted,
        failure_clusters=clusters,
        recommended_actions=recs,
    )


def _runtime_memory_target(source_runtime: str) -> str:
    slug = _SLUG_CLEAN_RE.sub("-", (source_runtime or "runtime").lower()).strip("-.") or "runtime"
    return f"workspace_memory/trajectory-{slug[:48]}.md"


def _build_candidate_proposals(
    record: TrajectoryRecord,
    report: TrajectoryDiagnosticReport,
) -> List[LearningProposal]:
    """Convert diagnostic signals into typed ``LearningProposal`` candidates for Stage B1."""
    target = _runtime_memory_target(record.source_runtime)
    commit_sha = (record.trajectory_sha256 or "0" * 40)[:40]
    provenance = Provenance(
        source_type="manual",
        source_ref=f"trajectory:{record.id}",
        commit_sha=commit_sha,
        touched_paths=(target,),
        actor="harness_bridge",
    )
    proposals: List[LearningProposal] = []
    if report.interrupted_actions:
        names = ", ".join(sorted({i.get("name") or i.get("action_name") or "tool" for i in report.interrupted_actions})[:3])
        proposals.append(LearningProposal(
            kind=COMPOUND_KIND_PITFALL,
            title=f"Prevent sandbox crash during {names} ({record.source_runtime})"[:240],
            statement=(
                f"When running {record.source_runtime} tasks that invoke {names}, enforce bounded command "
                f"timeouts and incremental checkpointing because {len(report.interrupted_actions)} action(s) "
                f"were interrupted mid-execution without completion."
            ),
            target_artifact=target,
            provenance=provenance,
            evidence_summary=f"Trajectory {record.id} ended with {len(report.interrupted_actions)} interrupted action(s).",
            confidence=0.82,
            severity="high",
        ))
    for cluster in report.failure_clusters[:3]:
        proposals.append(LearningProposal(
            kind=COMPOUND_KIND_PITFALL,
            title=f"Avoid recurring {cluster.canonical_kind} failure in {cluster.action_name}"[:240],
            statement=(
                f"Before invoking {cluster.action_name} ({cluster.canonical_kind}) on {record.source_runtime}, "
                f"validate preconditions and handle error condition: {cluster.sample_error[:180]}"
            ),
            target_artifact=target,
            provenance=provenance,
            evidence_summary=f"Trajectory {record.id} recorded {cluster.occurrences} failure(s) in {cluster.action_name}.",
            confidence=min(0.95, 0.70 + 0.05 * cluster.occurrences),
            severity="high" if cluster.occurrences >= 2 else "medium",
        ))
    return proposals


def _find_active_learning_id(db: Session, workspace_id: UUID, fingerprint: str) -> Optional[str]:
    existing = (
        db.query(PdlcCompoundLearning)
        .filter(
            PdlcCompoundLearning.workspace_id == workspace_id,
            PdlcCompoundLearning.fingerprint == fingerprint,
            PdlcCompoundLearning.status.notin_(("rejected", "superseded")),
        )
        .first()
    )
    return str(existing.id) if existing is not None else None


def _persist_learning_row(
    db: Session,
    workspace_id: UUID,
    proposal: LearningProposal,
    decision: GateDecision,
) -> Optional[str]:
    existing_id = _find_active_learning_id(db, workspace_id, proposal.fingerprint)
    if existing_id is not None:
        return existing_id
    row = PdlcCompoundLearning(
        workspace_id=workspace_id, fingerprint=proposal.fingerprint, kind=proposal.kind,
        title=proposal.title, statement=proposal.statement, target_artifact=proposal.target_artifact,
        provenance=proposal.provenance.to_dict(), evidence_summary=proposal.evidence_summary,
        test_evidence_path=proposal.test_evidence_path, confidence=proposal.confidence,
        severity=proposal.severity, stage_b1_decision=decision.stage_b1_decision,
        stage_b2_nli=decision.stage_b2_nli, decision=decision.decision, reason_code=decision.reason_code,
        explanation=decision.explanation, conflicting_rule_ids=list(decision.conflicting_rule_ids),
        duplicate_of_rule_id=decision.duplicate_of_rule_id, status=COMPOUND_STATUS_PENDING,
    )
    db.add(row)
    try:
        db.commit()
        db.refresh(row)
        return str(row.id)
    except IntegrityError:
        db.rollback()
        return _find_active_learning_id(db, workspace_id, proposal.fingerprint)


def extract_compound_learnings_from_trajectory(
    db: Session,
    workspace_id: UUID,
    record: TrajectoryRecord,
    *,
    persist: bool = True,
) -> Dict[str, Any]:
    """Diagnose a trajectory, gate proposals via PRD-325 Stage B1, and optionally persist to queue."""
    report = diagnose_trajectory_record(record)
    proposals = _build_candidate_proposals(record, report)
    provider = _EmptyFileProvider()
    results: List[Dict[str, Any]] = []
    persisted_ids: List[str] = []

    for proposal in proposals:
        decision = evaluate_stage_b1(proposal, provider, corpus_rules=())
        learning_id: Optional[str] = None
        if persist and decision.decision in _PERSISTABLE_DECISIONS:
            learning_id = _persist_learning_row(db, workspace_id, proposal, decision)
            if learning_id:
                persisted_ids.append(learning_id)
        results.append({
            "fingerprint": proposal.fingerprint,
            "kind": proposal.kind,
            "title": proposal.title,
            "statement": proposal.statement,
            "target_artifact": proposal.target_artifact,
            "decision": decision.decision,
            "reason_code": decision.reason_code,
            "explanation": decision.explanation,
            "learning_id": learning_id,
        })

    return {
        "trajectory_id": str(record.id),
        "diagnostics": report.to_dict(),
        "proposals": results,
        "persisted_learning_ids": persisted_ids,
    }
