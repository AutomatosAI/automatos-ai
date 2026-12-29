"""PRD-325 Wave 1: Four consumer projections from a single canonical ``living_spec@1``.

  1. ``project_coding_agent_brief``   — PRD-321 ``change-r1`` (ephemeral ``OTHER_FRAME`` quoting allowed)
  2. ``project_verifier_checklist``   — PRD-321 ``verify-r1`` (blind: no coder rationale, no ``other_text``)
  3. ``project_pr_review_rubric``     — PRD-323 ``pr_review_bot.py`` (``[AC-XX]`` prefixes)
  4. ``project_change_proof_block``   — PRD-321 ``change_proof.py`` read-only traceability matrix
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence

from services.pdlc.spec_compiler import validate_traceability
from services.pdlc.spec_models import OTHER_FRAME, LivingSpec, escape_md, plain_text


def _quoted_block(text: str) -> List[str]:
    clean = plain_text(text.replace("\r\n", "\n").replace("\r", "\n"), keep="\n\t").strip()
    return [f"> {escape_md(line)}" for line in clean.splitlines()]


def _fingerprint_seed(spec_id: str, target_id: str, statement: str) -> str:
    norm = re.sub(r"\s+", " ", statement.strip().lower())
    return hashlib.sha256(f"{spec_id}:{target_id}:{norm}".encode("utf-8")).hexdigest()[:16]


def _build_own_words_map(spec: LivingSpec, own_words_override: Optional[Mapping[str, str]]) -> Dict[str, str]:
    own_map: Dict[str, str] = dict(spec._ephemeral_own_words)
    if own_words_override:
        for qid, text in own_words_override.items():
            if isinstance(text, str) and text.strip():
                own_map[str(qid)] = text
    return own_map


def _render_brief_markdown(
    spec: LivingSpec,
    active_reqs: Sequence[Any],
    ac_lines: Sequence[str],
    own_map: Mapping[str, str],
    include_own_words: bool,
) -> str:
    lines = [
        f"# Coding Brief: {spec.title} ({spec.ticket_label})",
        f"Spec: `{spec.spec_id}` v{spec.version} | Ceremony: `{spec.ceremony_tier}` | Risk: `{spec.risk_tier}`",
        "",
        "## Requirements",
    ]
    for r in active_reqs:
        lines.append(f"- {r.id} [{r.status}]: {r.statement}")
        if r.rationale:
            lines.append(f"  - Rationale: {r.rationale}")
        if include_own_words and r.source_question_id in own_map:
            lines.append(f"  - {OTHER_FRAME}")
            lines.extend(f"    {ln}" for ln in _quoted_block(own_map[r.source_question_id]))
    lines.extend(["", "## Acceptance Criteria", *ac_lines])
    lines.extend(["", "## Guardrails", *(f"- {g}" for g in spec.guardrails)])
    lines.extend(["", "## Out of Scope", *(f"- {o}" for o in spec.out_of_scope)])
    if spec.open_questions:
        lines.extend(["", "## Deferred Decisions (Document Your Chosen Default)"])
        for q in spec.open_questions:
            rec = f" — recommended: {q.recommended_label}" if q.recommended_label else ""
            lines.append(f"- {q.req_id or q.question_id}: {q.prompt}{rec}")
    return "\n".join(lines) + "\n"


def project_coding_agent_brief(
    spec: LivingSpec,
    *,
    include_own_words: bool = False,
    own_words_override: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Audience 1: Coding-agent brief. Only surface allowed to ephemerally quote ``other_text``."""
    active_reqs = [r for r in spec.requirements if r.status != "removed"]
    active_acs = [ac for ac in spec.acceptance_criteria if ac.status != "removed"]
    own_map = _build_own_words_map(spec, own_words_override)
    ac_lines = [f"- {ac.id} ({', '.join(ac.req_ids)}) [{ac.verification_kind}]: {ac.statement}" for ac in active_acs]
    return {
        "audience": "coding_agent", "spec_id": spec.spec_id, "version": spec.version,
        "digest_sha256": spec.digest_sha256, "ceremony_tier": spec.ceremony_tier, "risk_tier": spec.risk_tier,
        "includes_own_words": bool(include_own_words and own_map),
        "requirements": [r.to_dict() for r in active_reqs],
        "acceptance_criteria": [ac.to_dict() for ac in active_acs],
        "guardrails": list(spec.guardrails), "out_of_scope": list(spec.out_of_scope),
        "open_questions": [q.to_dict() for q in spec.open_questions],
        "acceptance_criteria_text": "\n".join(ac_lines),
        "plan_text": "\n".join(f"- Satisfy {r.id}: {r.statement}" for r in active_reqs),
        "prompt_markdown": _render_brief_markdown(spec, active_reqs, ac_lines, own_map, include_own_words),
    }


def project_verifier_checklist(spec: LivingSpec) -> Dict[str, Any]:
    """Audience 2: Blind verifier checklist (excludes rationale and raw ``other_text``)."""
    active_acs = [ac for ac in spec.acceptance_criteria if ac.status != "removed"]
    req_by_id = {r.id: r for r in spec.requirements if r.status != "removed"}
    items = [
        {
            "ac_id": ac.id,
            "req_ids": list(ac.req_ids),
            "statement": ac.statement,
            "verification_kind": ac.verification_kind,
            "testable": ac.testable,
            "requires_documented_default": any(
                req_by_id.get(rid) and req_by_id[rid].status == "deferred_to_agent"
                for rid in ac.req_ids
            ),
            "expected_verdict_keys": ["ac_id", "status", "evidence"],
        }
        for ac in active_acs
    ]
    negative_checks = (
        [{"check_type": "out_of_scope", "statement": o} for o in spec.out_of_scope]
        + [{"check_type": "guardrail", "statement": g} for g in spec.guardrails]
    )
    lines = [
        f"# Blind Verification Checklist: {spec.ticket_label}",
        f"Spec: `{spec.spec_id}` v{spec.version} | Digest: `{spec.digest_sha256[:16]}`",
        "Verify strictly against the diff and criteria below. Emit structured ac_results JSON.",
        "",
        "## Criteria",
        *[f"- [ ] {it['ac_id']} ({', '.join(it['req_ids'])}) [{it['verification_kind']}]: {it['statement']}" for it in items],
        "",
        "## Negative Checks (Must NOT Occur)",
        *[f"- [ ] Out of scope not implemented: {o}" for o in spec.out_of_scope],
    ]
    return {
        "audience": "blind_verifier",
        "blind": True,
        "spec_id": spec.spec_id,
        "version": spec.version,
        "digest_sha256": spec.digest_sha256,
        "items": items,
        "negative_checks": negative_checks,
        "checklist_markdown": "\n".join(lines) + "\n",
    }


def _rubric_lens_and_severity(verification_kind: str, statement: str, risk_tier: str, ceremony_tier: str) -> tuple[str, str]:
    lower = statement.lower()
    sec_kw = ("auth", "permission", "security", "gdpr", "erasure", "token", "secret")
    if verification_kind == "integration_test" and any(k in lower for k in sec_kw):
        lens = "appsec"
    elif verification_kind == "runtime_check":
        lens = "sre"
    else:
        lens = "correctness"
    if risk_tier == "sensitive" and lens == "appsec":
        severity = "blocker"
    elif ceremony_tier in ("L1", "L2"):
        severity = "major"
    else:
        severity = "minor"
    return lens, severity


def project_pr_review_rubric(spec: LivingSpec) -> Dict[str, Any]:
    """Audience 3: PRD-323 PR Review Bot REQ/AC rubric (``[AC-XX]`` finding title prefixes)."""
    block_on = (
        "blocker" if spec.risk_tier == "sensitive" or spec.ceremony_tier == "L2"
        else "major" if spec.ceremony_tier == "L1"
        else "none"
    )
    active_acs = [ac for ac in spec.acceptance_criteria if ac.status != "removed"]
    req_by_id = {r.id: r for r in spec.requirements if r.status != "removed"}
    rubric_items: List[Dict[str, Any]] = []
    for ac in active_acs:
        lens, severity = _rubric_lens_and_severity(ac.verification_kind, ac.statement, spec.risk_tier, spec.ceremony_tier)
        rubric_items.append({
            "ac_id": ac.id,
            "req_ids": list(ac.req_ids),
            "lens": lens,
            "severity": severity,
            "statement": ac.statement,
            "fingerprint_seed": _fingerprint_seed(spec.spec_id, ac.id, ac.statement),
            "deferred": any(
                req_by_id.get(rid) and req_by_id[rid].status == "deferred_to_agent" for rid in ac.req_ids
            ),
        })
    lenses_used = list(dict.fromkeys(it["lens"] for it in rubric_items)) or ["correctness"]
    lines = [
        f"## Spec Compliance Rubric ({spec.spec_id} v{spec.version}, {spec.ceremony_tier}/{spec.risk_tier})",
        "Emit findings strictly using PRD-323 JSON schema (`summary`, `findings[{path,line,side,severity,title,body}]`).",
        "Prefix finding titles with `[AC-XX]` when flagging a violated criterion. Never emit APPROVE.",
        "",
        *[
            f"- **[{it['severity'].upper()}] [{it['lens']}] {it['ac_id']}** ({', '.join(it['req_ids'])}): {it['statement']}"
            for it in rubric_items
        ],
    ]
    return {
        "audience": "pr_review_bot",
        "spec_id": spec.spec_id,
        "version": spec.version,
        "digest_sha256": spec.digest_sha256,
        "recommended_block_on": block_on,
        "recommended_lenses": lenses_used,
        "allowed_events": ["COMMENT", "REQUEST_CHANGES"],
        "items": rubric_items,
        "out_of_scope_violations_severity": "major",
        "out_of_scope": list(spec.out_of_scope),
        "rubric_markdown": "\n".join(lines) + "\n",
    }


def _verdict_status(entry: Optional[Mapping[str, Any]]) -> str:
    if entry is None:
        return "unverified"
    raw_status = str(entry.get("status") or "").strip().lower()
    if raw_status in ("passed", "pass", "ok", "verified"):
        return "passed"
    if raw_status in ("failed", "fail", "error"):
        return "failed"
    return "passed" if entry.get("passed") is True else "failed" if entry.get("passed") is False else "unverified"


def _index_findings_by_ac(review_findings: Optional[Sequence[Mapping[str, Any]]]) -> Dict[str, List[str]]:
    findings_by_ac: Dict[str, List[str]] = {}
    for f in (review_findings or ()):
        if not isinstance(f, Mapping):
            continue
        title = str(f.get("title") or "")
        fp = str(f.get("fingerprint") or "")
        for m in re.finditer(r"\b(AC-\d{2,})\b", title):
            findings_by_ac.setdefault(m.group(1), []).append(fp or title[:32])
    return findings_by_ac


def _build_trace_rows(
    active_acs: Sequence[Any],
    verdict_by_ac: Mapping[str, Mapping[str, Any]],
    findings_by_ac: Mapping[str, List[str]],
    has_review_findings: bool,
) -> tuple[Dict[str, int], List[Dict[str, Any]], List[Dict[str, Any]]]:
    counts = {"passed": 0, "failed": 0, "unverified": 0}
    matrix: List[Dict[str, Any]] = []
    trace_rows: List[Dict[str, Any]] = []
    for ac in active_acs:
        v_status = _verdict_status(verdict_by_ac.get(ac.id))
        counts[v_status] += 1
        ac_findings = findings_by_ac.get(ac.id, [])
        matrix.append({
            "ac_id": ac.id, "req_ids": list(ac.req_ids), "verification_kind": ac.verification_kind,
            "verifier_status": v_status, "review_finding_refs": ac_findings,
        })
        review_status = "findings" if ac_findings else ("clean" if has_review_findings else None)
        for rid in (ac.req_ids or ("—",)):
            trace_rows.append({
                "req_id": rid, "ac_id": ac.id, "statement": ac.statement,
                "verifier_status": v_status, "review_status": review_status, "findings_count": len(ac_findings),
            })
    return counts, matrix, trace_rows


def project_change_proof_block(
    spec: LivingSpec,
    *,
    verification_results: Optional[Sequence[Mapping[str, Any]]] = None,
    review_findings: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Audience 4: GDPR-safe read-only ``spec`` traceability block for Change Proof."""
    trace = validate_traceability(spec)
    verdict_by_ac = {
        str(v["ac_id"]): v for v in (verification_results or ()) if isinstance(v, Mapping) and v.get("ac_id")
    }
    findings_by_ac = _index_findings_by_ac(review_findings)
    active_reqs = [r for r in spec.requirements if r.status != "removed"]
    active_acs = [ac for ac in spec.acceptance_criteria if ac.status != "removed"]
    counts, matrix, trace_rows = _build_trace_rows(active_acs, verdict_by_ac, findings_by_ac, review_findings is not None)
    return {
        "audience": "change_proof", "spec_id": spec.spec_id, "version": spec.version,
        "digest_sha256": spec.digest_sha256, "ceremony_tier": spec.ceremony_tier, "risk_tier": spec.risk_tier,
        "title": spec.title, "source_interview_id": spec.source_interview_id,
        "source_message_id": spec.source_message_id, "answered_at": spec.answered_at,
        "l0_bypass": spec.l0_bypass, "l0_bypass_reason": spec.l0_bypass_reason,
        "requirements": [r.to_dict() for r in active_reqs],
        "acceptance_criteria": [ac.to_dict() for ac in active_acs],
        "traceability": {
            "ok": trace.ok, "orphan_reqs": list(trace.orphan_req_ids),
            "orphan_acs": list(trace.orphan_ac_ids), "dangling_req_ids": list(trace.dangling_req_refs),
            "matrix": trace_rows,
        },
        "traceability_summary": {
            "ok": trace.ok, "active_requirements": len(active_reqs), "active_acceptance_criteria": len(matrix),
            "open_questions": len(spec.open_questions), **counts,
            "orphan_req_ids": list(trace.orphan_req_ids), "orphan_ac_ids": list(trace.orphan_ac_ids),
            "dangling_req_refs": list(trace.dangling_req_refs),
        },
        "matrix": matrix, "amendment_count": len(spec.amendments),
        "amendments": [a.to_dict() for a in spec.amendments],
    }


__all__ = [
    "project_change_proof_block",
    "project_coding_agent_brief",
    "project_pr_review_rubric",
    "project_verifier_checklist",
]
