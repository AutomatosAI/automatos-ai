"""PRD-325 Wave 1: Deterministic workflow checks for Living Specs and Context Packets.

Extracted into ``services/pdlc/spec_checks.py`` so ``services/workflow_engine/checks/pdlc.py``
stays well under the 800-line hard cap.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Tuple

from core.database.database import SessionLocal
from core.models.workflow_definitions import WorkflowRun
from services.pdlc.base_ref_files import InMemoryBaseRefProvider
from services.pdlc.context_packet import build_packet_from_provider, default_packet_budget
from services.pdlc.living_spec import (
    SpecParseError,
    load_living_spec_deliverable,
    project_coding_agent_brief,
    project_pr_review_rubric,
    project_verifier_checklist,
    render_living_spec,
    validate_traceability,
)
from services.workflow_engine.checks.base import Answer, Call, CheckFailed


def _empty_spec_answer(rubric_markdown: str = "") -> Answer:
    return {
        "has_spec": False,
        "ok": True,
        "deliverable_id": "",
        "spec_id": "",
        "version": 0,
        "digest_sha256": "",
        "ceremony_tier": "",
        "risk_tier": "",
        "acceptance-criteria": "",
        "plan": "",
        "verifier_checklist": "",
        "rubric_markdown": rubric_markdown,
        "spec_markdown": "",
    }


def _read_run_spec_refs(call: Call) -> Tuple[str, str]:
    """Read optional ``(spec_deliverable_id, spec_rubric)`` from ``WorkflowRun`` (releasing DB txn)."""
    db = SessionLocal()
    try:
        run = (
            db.query(WorkflowRun)
            .filter(WorkflowRun.id == call.run_id, WorkflowRun.workspace_id == call.workspace_id)
            .first()
        )
        if run is None:
            return "", ""
        record = run.record if isinstance(run.record, Mapping) else {}
        because = run.because if isinstance(run.because, Mapping) else {}
        facts = run.facts if isinstance(run.facts, Mapping) else {}
        deliv_id = str(
            record.get("spec_deliverable_id")
            or because.get("spec_deliverable_id")
            or facts.get("spec_deliverable_id")
            or ""
        ).strip()
        rubric = str(record.get("spec_rubric") or because.get("spec_rubric") or "").strip()
        return deliv_id, rubric
    finally:
        db.rollback()
        db.close()


def _project_loaded_spec(spec: Any, deliv_id: str) -> Answer:
    trace = validate_traceability(spec)
    if not trace.ok:
        raise CheckFailed(
            f"Living spec '{spec.spec_id}' failed traceability check: "
            f"orphan_reqs={list(trace.orphan_req_ids)}, orphan_acs={list(trace.orphan_ac_ids)}, "
            f"dangling={list(trace.dangling_req_refs)}, duplicates={list(trace.duplicate_ids)}."
        )
    brief = project_coding_agent_brief(spec, include_own_words=False)
    checklist = project_verifier_checklist(spec)
    rubric = project_pr_review_rubric(spec)
    return {
        "has_spec": True,
        "ok": True,
        "deliverable_id": deliv_id,
        "spec_id": spec.spec_id,
        "version": int(spec.version),
        "digest_sha256": spec.digest_sha256,
        "ceremony_tier": spec.ceremony_tier,
        "risk_tier": spec.risk_tier,
        "acceptance-criteria": str(brief["acceptance_criteria_text"]),
        "plan": str(brief["plan_text"]),
        "verifier_checklist": str(checklist["checklist_markdown"]),
        "rubric_markdown": str(rubric["rubric_markdown"]),
        "spec_markdown": render_living_spec(spec),
    }


async def do_load_living_spec(call: Call) -> Answer:
    """Load, verify digest/traceability, and project a workspace-scoped ``living_spec`` Deliverable."""
    deliv_id = str(call.inputs.get("deliverable_id") or "").strip()
    inline_rubric = ""
    if not deliv_id:
        deliv_id, inline_rubric = _read_run_spec_refs(call)
    if not deliv_id:
        return _empty_spec_answer(rubric_markdown=inline_rubric)
    db = SessionLocal()
    try:
        try:
            loaded = await load_living_spec_deliverable(db, call.workspace_id, deliv_id, verify_digest=True)
        except SpecParseError as exc:
            raise CheckFailed(f"Living spec integrity check failed: {exc}") from None
        if loaded is None:
            raise CheckFailed(f"Living spec deliverable '{deliv_id}' not found in this workspace.")
        spec, _row = loaded
        return _project_loaded_spec(spec, deliv_id)
    finally:
        db.rollback()
        db.close()


def _parse_json_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    text = str(raw or "").strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except ValueError:
            pass
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


async def do_compile_context_packet(call: Call) -> Answer:
    """Compile a deterministic, redacted, hard-budgeted Context Packet from provided base files."""
    raw_files = str(call.inputs.get("files_json") or "").strip()
    files: Dict[str, str] = {}
    if raw_files:
        try:
            parsed = json.loads(raw_files)
            if isinstance(parsed, dict):
                files = {str(k): str(v) for k, v in parsed.items()}
        except ValueError as exc:
            raise CheckFailed(f"Invalid files_json payload: {exc}") from None
    base_ref = str(call.inputs.get("base_ref") or "main").strip() or "main"
    raw_budget = call.inputs.get("token_budget")
    budget = int(raw_budget) if raw_budget is not None and int(raw_budget) > 0 else default_packet_budget()
    pkt = build_packet_from_provider(
        task_id=str(call.run_id),
        base_ref_provider=InMemoryBaseRefProvider(files, base_ref=base_ref),
        spec_text=str(call.inputs.get("spec_text") or ""),
        touched_files=_parse_json_list(call.inputs.get("touched_files")),
        token_budget=budget,
        focus_terms=_parse_json_list(call.inputs.get("focus_terms")),
    )
    return {
        "rendered": pkt.fenced_rendered,
        "packet_sha256": pkt.manifest.packet_sha256,
        "total_tokens": int(pkt.manifest.total_tokens),
        "token_budget": int(pkt.manifest.token_budget),
        "context_manifest_json": json.dumps(pkt.manifest.to_dict(), sort_keys=True, separators=(",", ":")),
    }


__all__ = ["do_compile_context_packet", "do_load_living_spec"]
