"""PRD-325 Wave 1: Read-only Living Spec and ContextManifest projections for Change Proof.

Extracted into a dedicated helper module so ``services/pdlc/change_proof.py`` stays well
under the 800-line hard cap. All projections here are strictly read-only (no DB writes)
and strictly GDPR-safe (no raw ``other_text``, no ``answered_by``).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Optional

from core.models.workflow_definitions import WorkflowRun
from services.pdlc.living_spec import SpecParseError, parse_living_spec, project_change_proof_block

_SPEC_STEP_IDS = ("load-spec", "load-living-spec")
_VERIFY_STEP_IDS = ("verify-r3", "verify-r2", "verify-r1")


def _step_answer(run: WorkflowRun, step_id: str) -> Mapping[str, Any]:
    record = run.record if isinstance(run.record, Mapping) else {}
    steps = record.get("steps") if isinstance(record.get("steps"), Mapping) else {}
    entry = steps.get(step_id)
    if not isinstance(entry, Mapping):
        return {}
    for key in ("answer", "gave", "so_far"):
        val = entry.get(key)
        if isinstance(val, Mapping) and val:
            return val
    return {}


def _parse_json_list(raw: Any) -> List[Mapping[str, Any]]:
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, Mapping)]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except ValueError:
            return []
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, Mapping)]
    return []


def _extract_ac_results_from_findings(raw_findings: Any) -> List[Mapping[str, Any]]:
    text = str(raw_findings or "").strip()
    if not text or "ac_results" not in text:
        return []
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return []
    try:
        parsed = json.loads(text[start : end + 1])
    except ValueError:
        return []
    return _parse_json_list(parsed.get("ac_results")) if isinstance(parsed, Mapping) else []


def _extract_verification_results(run: WorkflowRun) -> List[Mapping[str, Any]]:
    for sid in _VERIFY_STEP_IDS:
        ans = _step_answer(run, sid)
        parsed = _parse_json_list(ans.get("ac_results") or ans.get("ac-results"))
        if parsed:
            return parsed
        from_findings = _extract_ac_results_from_findings(ans.get("findings"))
        if from_findings:
            return from_findings
    return []


def _extract_review_findings(run: WorkflowRun) -> List[Mapping[str, Any]]:
    ans = _step_answer(run, "review")
    raw = ans.get("findings-json") or ans.get("findings_json")
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, Mapping)]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except ValueError:
            return []
        if isinstance(parsed, Mapping) and isinstance(parsed.get("findings"), list):
            return [x for x in parsed["findings"] if isinstance(x, Mapping)]
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, Mapping)]
    return []


def extract_spec_projection(run: WorkflowRun) -> Optional[Dict[str, Any]]:
    """Return read-only ``spec`` traceability projection from ``run.record`` / ``run.facts``."""
    facts = run.facts if isinstance(run.facts, Mapping) else {}
    record = run.record if isinstance(run.record, Mapping) else {}

    # 1. Explicit pre-projected block stored on run.record (optional fast path).
    pre = record.get("living_spec_block")
    if isinstance(pre, Mapping) and pre.get("spec_id"):
        return {k: v for k, v in pre.items() if k != "answered_by"}

    # 2. Inline canonical living_spec document loaded by pdlc.load-living-spec step.
    for sid in _SPEC_STEP_IDS:
        ans = _step_answer(run, sid)
        doc = str(ans.get("spec_markdown") or ans.get("document") or "").strip()
        if not doc:
            continue
        try:
            spec = parse_living_spec(doc, verify_digest=True)
        except SpecParseError as exc:
            return {
                "audience": "change_proof",
                "digest_valid": False,
                "error": str(exc),
                "spec_deliverable_id": str(facts.get("spec_deliverable_id") or "") or None,
            }
        block = project_change_proof_block(
            spec,
            verification_results=_extract_verification_results(run),
            review_findings=_extract_review_findings(run),
        )
        block["digest_valid"] = True
        block["spec_deliverable_id"] = str(ans.get("deliverable_id") or facts.get("spec_deliverable_id") or "") or None
        return block

    # 3. Lightweight pointer-only reference (when spec deliverable ID is on facts/record).
    ptr = record.get("spec_pointer") if isinstance(record.get("spec_pointer"), Mapping) else {}
    deliv_id = str(ptr.get("spec_deliverable_id") or facts.get("spec_deliverable_id") or "").strip()
    if deliv_id:
        return {
            "audience": "change_proof",
            "spec_deliverable_id": deliv_id,
            "spec_id": ptr.get("spec_id"),
            "version": ptr.get("spec_version"),
            "ceremony_tier": ptr.get("ceremony_tier"),
            "risk_tier": ptr.get("risk_tier"),
            "digest_sha256": ptr.get("spec_digest_sha256"),
            "digest_valid": None,
            "requirements": [],
            "acceptance_criteria": [],
        }
    return None


def _normalize_manifest(raw: Any, step_id: str) -> Optional[Dict[str, Any]]:
    data: Any = raw
    if isinstance(raw, str) and raw.strip():
        try:
            data = json.loads(raw)
        except ValueError:
            return None
    if not isinstance(data, Mapping) or "packet_sha256" not in data:
        return None
    out = {"step_id": step_id, **dict(data)}
    for key in ("included", "truncated", "excluded"):
        count_key = f"{key}_count"
        if count_key not in out and isinstance(out.get(key), list):
            out[count_key] = len(out[key])
    return out


def _append_unique_manifest(
    raw: Any,
    step_id: str,
    manifests: List[Dict[str, Any]],
    seen_sha: set[tuple[str, str]],
) -> None:
    norm = _normalize_manifest(raw, step_id)
    if norm is None:
        return
    key = (norm["step_id"], str(norm["packet_sha256"]))
    if key in seen_sha:
        return
    seen_sha.add(key)
    manifests.append(norm)


def extract_context_manifests(run: WorkflowRun) -> List[Dict[str, Any]]:
    """Return all ``ContextManifest`` dicts recorded across ``run.record`` steps (read-only)."""
    record = run.record if isinstance(run.record, Mapping) else {}
    manifests: List[Dict[str, Any]] = []
    seen_sha: set[tuple[str, str]] = set()
    top = record.get("context_manifests")
    if isinstance(top, list):
        for entry in top:
            if isinstance(entry, Mapping):
                _append_unique_manifest(entry, str(entry.get("step_id") or "run"), manifests, seen_sha)
    steps = record.get("steps") if isinstance(record.get("steps"), Mapping) else {}
    for sid, entry in steps.items():
        if not isinstance(entry, Mapping):
            continue
        ans = _step_answer(run, str(sid))
        raw = ans.get("context_manifest") or ans.get("context_manifest_json") or entry.get("context_manifest")
        _append_unique_manifest(raw, str(sid), manifests, seen_sha)
    return manifests


def extract_agreement_with_spec_fallback(
    agree_entry: Mapping[str, Any],
    agree_ans: Mapping[str, Any],
    spec_entry: Mapping[str, Any],
    spec_ans: Mapping[str, Any],
) -> Dict[str, Any]:
    """Keep ``${agree.acceptance-criteria}`` / ``${agree.plan}`` populated when spec-backed."""
    has_spec_content = bool(spec_ans.get("has_spec") or spec_ans.get("acceptance-criteria") or spec_ans.get("plan"))
    if agree_ans or not has_spec_content:
        return {
            "state": agree_entry.get("state"),
            "clear": agree_ans.get("clear"),
            "cannot_do": agree_ans.get("cannot-do"),
            "question": str(agree_ans.get("question") or ""),
            "acceptance_criteria": str(agree_ans.get("acceptance-criteria") or ""),
            "plan": str(agree_ans.get("plan") or ""),
        }
    return {
        "state": spec_entry.get("state") or agree_entry.get("state"),
        "clear": bool(spec_ans.get("ok", True)),
        "cannot_do": False,
        "question": "",
        "acceptance_criteria": str(spec_ans.get("acceptance-criteria") or ""),
        "plan": str(spec_ans.get("plan") or ""),
    }


__all__ = [
    "extract_agreement_with_spec_fallback",
    "extract_context_manifests",
    "extract_spec_projection",
]
