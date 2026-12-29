"""PRD-325 Wave 1: Canonical living_spec@1 compiler, parser, validator, and amendments."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from services.pdlc.spec_models import (
    AC_ID_RE,
    CARD_ID_RE,
    CEREMONY_TIERS,
    FRONTMATTER_DELIM,
    GRILL_ME_CARD_PART,
    ID_RE,
    L0_MAX_CHANGED_FILES,
    L0_MAX_LINES_CHANGED,
    LEFT_TO_THE_AGENT,
    OPTIONS_MAX,
    OPTIONS_MIN,
    OTHER_TEXT_MAX,
    OWN_WORDS_ON_THE_CARD,
    QUESTIONS_MAX,
    QUESTIONS_MIN,
    REQ_ID_RE,
    RISK_RANK,
    RISK_TIERS,
    SCHEMA_VERSION,
    AcceptanceCriterion,
    AmendmentRecord,
    LivingSpec,
    OpenQuestion,
    Requirement,
    SpecCompileError,
    SpecParseError,
    TicketContext,
    TraceabilityReport,
    _compute_digest,
    escape_md,
    one_line,
    plain_text,
)
from services.pdlc.yaml12 import load_yaml12

def _validate_questions(card: Mapping[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    questions = card.get("questions")
    if not isinstance(questions, list) or not (QUESTIONS_MIN <= len(questions) <= QUESTIONS_MAX):
        raise SpecCompileError(f"Interview card must have {QUESTIONS_MIN}..{QUESTIONS_MAX} questions.")
    clean: List[Dict[str, Any]] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    for q in questions:
        qid = q.get("id")
        if not isinstance(qid, str) or not ID_RE.fullmatch(qid) or qid in by_id:
            raise SpecCompileError(f"Invalid or duplicate question id '{qid}'.")
        options = q.get("options")
        if not isinstance(options, list) or not (OPTIONS_MIN <= len(options) <= OPTIONS_MAX):
            raise SpecCompileError(f"Question '{qid}' must declare {OPTIONS_MIN}..{OPTIONS_MAX} options.")
        seen_opts: set[str] = set()
        for opt in options:
            oid = opt.get("id")
            if not isinstance(oid, str) or not ID_RE.fullmatch(oid) or oid in seen_opts:
                raise SpecCompileError(f"Invalid or duplicate option id '{oid}' on question '{qid}'.")
            seen_opts.add(oid)
        clean.append(dict(q))
        by_id[qid] = dict(q)
    return clean, by_id


def _clean_other_text(q: Mapping[str, Any], raw_other: Any, qid: str) -> Optional[str]:
    if raw_other is None:
        return None
    if not isinstance(raw_other, str):
        raise SpecCompileError(f"other_text for '{qid}' must be text.")
    if not q.get("allow_other"):
        raise SpecCompileError(f"Question '{qid}' does not allow other_text.")
    cleaned = plain_text(raw_other.replace("\r\n", "\n").replace("\r", "\n"), keep="\n\t").strip()
    if len(cleaned) > OTHER_TEXT_MAX:
        raise SpecCompileError(f"other_text for '{qid}' exceeds {OTHER_TEXT_MAX} characters.")
    return cleaned or None


def _validate_single_answer(
    ans: Any, q_by_id: Mapping[str, Dict[str, Any]], allow_partial: bool,
) -> Dict[str, Any]:
    if not isinstance(ans, Mapping):
        raise SpecCompileError("Each answer must be a mapping.")
    qid = ans.get("question_id")
    if qid not in q_by_id:
        raise SpecCompileError(f"Answer references unknown question '{qid}'.")
    q = q_by_id[qid]
    declared = {opt["id"] for opt in q["options"]}
    selected = list(ans.get("selected_option_ids") or ())
    if len(set(selected)) != len(selected) or any(o not in declared for o in selected):
        raise SpecCompileError(f"Invalid selected_option_ids for question '{qid}'.")
    if not q.get("multi_select") and len(selected) > 1:
        raise SpecCompileError(f"Single-select question '{qid}' received multiple options.")
    other = _clean_other_text(q, ans.get("other_text"), qid)
    skipped = ans.get("skipped") is True
    if skipped and (selected or other is not None):
        raise SpecCompileError(f"Question '{qid}' is both answered and skipped.")
    if not allow_partial and not skipped and not selected and other is None:
        raise SpecCompileError(f"Question '{qid}' has neither an answer nor skipped=true.")
    ordered_ids = [o["id"] for o in q["options"] if o["id"] in selected]
    return {"question_id": qid, "selected_option_ids": ordered_ids, "other_text": other, "skipped": skipped}


def _validate_card(card: Mapping[str, Any], *, allow_partial: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    if not isinstance(card, Mapping) or card.get("type") != GRILL_ME_CARD_PART:
        raise SpecCompileError(f"Expected card type '{GRILL_ME_CARD_PART}'.")
    card_id = card.get("card_id")
    if not isinstance(card_id, str) or not CARD_ID_RE.fullmatch(card_id):
        raise SpecCompileError(f"Invalid PRD-306 card_id '{card_id}'.")
    if card.get("locked") is not True:
        raise SpecCompileError("Only locked (submitted) PRD-306 interview cards can be compiled.")
    clean_questions, q_by_id = _validate_questions(card)
    raw_answers = card.get("answers")
    if not isinstance(raw_answers, list):
        raise SpecCompileError("Locked interview card must include an 'answers' list.")
    answers_by_q: Dict[str, Dict[str, Any]] = {}
    for raw in raw_answers:
        cleaned = _validate_single_answer(raw, q_by_id, allow_partial)
        qid = cleaned["question_id"]
        if qid in answers_by_q:
            raise SpecCompileError(f"Question '{qid}' is answered twice.")
        answers_by_q[qid] = cleaned
    if not allow_partial and set(answers_by_q) != set(q_by_id):
        missing = sorted(set(q_by_id) - set(answers_by_q))
        raise SpecCompileError(f"Missing answers for question(s): {', '.join(missing)}.")
    return clean_questions, answers_by_q


def derive_ceremony_tier(
    ticket: TicketContext,
    *,
    question_count: int = 0,
    explicit_tier: Optional[str] = None,
    l0_bypass: bool = False,
) -> str:
    """Select ceremony tier L0 / L1 / L2. Fails closed for L0 on non-routine, oversized, or unestimated changes."""
    if explicit_tier is not None and explicit_tier not in CEREMONY_TIERS:
        raise SpecCompileError(f"Invalid ceremony_tier '{explicit_tier}'.")
    if ticket.risk_tier == "sensitive":
        if explicit_tier == "L0" or l0_bypass:
            raise SpecCompileError("L0 bypass is forbidden for 'sensitive' risk tier changes.")
        return "L2"
    if l0_bypass or explicit_tier == "L0":
        _check_l0_limits(ticket)
        return "L0"
    if explicit_tier is not None:
        return explicit_tier
    return "L2" if question_count >= 5 else "L1"


def _check_l0_limits(ticket: TicketContext) -> None:
    if ticket.risk_tier != "routine":
        raise SpecCompileError(f"L0 micro-fix bypass requires risk_tier='routine' (got '{ticket.risk_tier}').")
    if ticket.changed_files_estimate is None or ticket.lines_changed_estimate is None:
        raise SpecCompileError(
            "L0 micro-fix bypass requires explicit changed_files_estimate and lines_changed_estimate."
        )
    if ticket.changed_files_estimate > L0_MAX_CHANGED_FILES:
        raise SpecCompileError(f"L0 micro-fix bypass exceeds max {L0_MAX_CHANGED_FILES} changed files.")
    if ticket.lines_changed_estimate > L0_MAX_LINES_CHANGED:
        raise SpecCompileError(f"L0 micro-fix bypass exceeds max {L0_MAX_LINES_CHANGED} changed lines.")


def _default_guardrails(ticket: TicketContext, ceremony_tier: str) -> Tuple[str, ...]:
    branch = ticket.task_branch or f"automatos/task-{ticket.ticket_id}"
    items = [
        f"Scope boundary: only code and test changes for {ticket.label} on branch '{branch}' targeting '{ticket.base_branch}'.",
        "Rule 9: stop and report cannot_do=true if the requirement cannot be satisfied safely.",
        "GDPR hygiene: never copy raw interview other_text into workspace-wide notes, PR reviews, or Change Proof.",
        "PR review governance: automated reviews emit COMMENT or REQUEST_CHANGES only (never silent APPROVE).",
    ]
    if ticket.risk_tier == "sensitive":
        items.append("Sensitive risk tier: independent human approval required; tier cannot be lowered by diff text.")
    if ticket.has_runbook_or_alerts:
        items.append("Traceable app: keep runbook, Prometheus alert rules, and alert rule tests in sync.")
    if ceremony_tier == "L2":
        items.append("L2 ceremony: blind second-agent verification must pass every active AC before merge.")
    for extra in ticket.extra_guardrails:
        cleaned = one_line(extra)
        if cleaned and cleaned not in items:
            items.append(cleaned)
    return tuple(items)


def _infer_verification_kind(prompt: str, labels: Sequence[str], risk_tier: str) -> str:
    haystack = f"{prompt} {' '.join(labels)}".lower()
    if any(k in haystack for k in ("auth", "permission", "security", "secret", "csrf", "token", "erasure", "gdpr")):
        return "integration_test"
    if any(k in haystack for k in ("alert", "metric", "slo", "sli", "latency", "timeout", "health", "log")):
        return "runtime_check"
    if any(k in haystack for k in ("lint", "schema", "type", "yaml", "migration")):
        return "static_check"
    return "integration_test" if risk_tier == "sensitive" else "unit_test"


def _build_spec_obj(fields: Dict[str, Any], *, ephemeral_own_words: Tuple[Tuple[str, str], ...] = ()) -> LivingSpec:
    digest = _compute_digest(fields)
    skip = {"requirements", "acceptance_criteria", "open_questions", "amendments", "risk_reasons", "guardrails", "out_of_scope", "digest_sha256", "answered_by"}
    return LivingSpec(
        **{k: v for k, v in fields.items() if k not in skip},
        risk_reasons=tuple(fields["risk_reasons"]),
        requirements=tuple(Requirement.from_dict(r) for r in fields["requirements"]),
        acceptance_criteria=tuple(AcceptanceCriterion.from_dict(ac) for ac in fields["acceptance_criteria"]),
        guardrails=tuple(fields["guardrails"]),
        out_of_scope=tuple(fields["out_of_scope"]),
        open_questions=tuple(OpenQuestion.from_dict(q) for q in fields["open_questions"]),
        amendments=tuple(AmendmentRecord.from_dict(a) for a in fields["amendments"]),
        digest_sha256=digest,
        _ephemeral_own_words=ephemeral_own_words,
    )


def compile_l0_bypass(
    ticket: TicketContext,
    *,
    reason: str,
    acceptance_statement: Optional[str] = None,
) -> LivingSpec:
    """Compile an L0 micro-fix living spec without requiring a PRD-306 interview card."""
    clean_reason = one_line(reason)
    if not clean_reason:
        raise SpecCompileError("L0 micro-fix bypass requires a non-empty reason.")
    ceremony = derive_ceremony_tier(ticket, question_count=0, l0_bypass=True)
    req_stmt = f"Apply micro-fix for {ticket.label}: {one_line(ticket.title)} ({clean_reason})."
    ac_stmt = one_line(acceptance_statement) or (
        f"Micro-fix resolves '{one_line(ticket.title)}' with existing tests passing and no scope expansion."
    )
    fields: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "spec_id": f"spec_t{ticket.ticket_id}_l0",
        "version": 1,
        "ticket_id": ticket.ticket_id,
        "ticket_label": ticket.label,
        "title": one_line(ticket.title),
        "context": f"L0 micro-fix bypass: {clean_reason}",
        "repo": one_line(ticket.repo),
        "base_branch": one_line(ticket.base_branch, "main"),
        "task_branch": one_line(ticket.task_branch) or None,
        "ceremony_tier": ceremony,
        "risk_tier": ticket.risk_tier,
        "risk_reasons": list(ticket.risk_reasons),
        "source_interview_id": None,
        "source_message_id": None,
        "answered_at": None,
        "l0_bypass": True,
        "l0_bypass_reason": clean_reason,
        "requirements": [Requirement(id="REQ-01", statement=req_stmt, source_question_id=None).to_dict()],
        "acceptance_criteria": [AcceptanceCriterion(id="AC-01", req_ids=("REQ-01",), statement=ac_stmt).to_dict()],
        "guardrails": list(_default_guardrails(ticket, ceremony)),
        "out_of_scope": [one_line(h) for h in ticket.out_of_scope_hints if one_line(h)] or [
            "No behavioral changes beyond the declared micro-fix.",
        ],
        "open_questions": [],
        "amendments": [],
    }
    return _build_spec_obj(fields)


def _build_deferred_entry(
    idx: int,
    q: Mapping[str, Any],
    ans: Optional[Mapping[str, Any]],
) -> Tuple[str, str, str, Dict[str, Any], Optional[str]]:
    req_id, qid, prompt = f"REQ-{idx:02d}", q["id"], one_line(q["prompt"])
    options = q["options"]
    recommended = next((opt for opt in options if opt.get("recommended")), None)
    reason = "unanswered" if ans is None else "skipped"
    rec_label = one_line(recommended["label"]) if recommended else None
    req_stmt = f"{prompt} -> {LEFT_TO_THE_AGENT}" + (f" Default recommendation: '{rec_label}'." if rec_label else "")
    ac_stmt = f"Verify the agent explicitly chose and documented a safe default for '{prompt}'" + (
        f" (recommended: '{rec_label}')." if rec_label else "."
    )
    oq = OpenQuestion(
        question_id=qid, prompt=prompt, reason=reason,
        recommended_option_id=recommended["id"] if recommended else None,
        recommended_label=rec_label, req_id=req_id,
    ).to_dict()
    rationale = one_line(recommended.get("rationale")) if recommended else None
    return "deferred_to_agent", req_stmt, ac_stmt, oq, rationale


def _build_answered_entry(
    q: Mapping[str, Any],
    selected_ids: Tuple[str, ...],
    selected_labels: Tuple[str, ...],
    has_own: bool,
) -> Tuple[str, str, str, Optional[str], List[str]]:
    prompt = one_line(q["prompt"])
    opt_by_id = {opt["id"]: opt for opt in q["options"]}
    parts = (["; ".join(selected_labels)] if selected_labels else []) + ([OWN_WORDS_ON_THE_CARD] if has_own else [])
    req_stmt = f"{prompt} -> {'; '.join(parts)}"
    ac_stmt = (
        f"Confirm implementation satisfies '{prompt}' using: {', '.join(selected_labels)}"
        + (" (plus note on interview card)." if has_own else ".")
        if selected_labels
        else f"Confirm implementation satisfies '{prompt}' per {OWN_WORDS_ON_THE_CARD}."
    )
    rationale = "; ".join(
        one_line(opt_by_id[oid].get("rationale")) for oid in selected_ids if one_line(opt_by_id[oid].get("rationale"))
    ) or None
    oos = (
        [f"Do not implement '{one_line(o['label'])}' for '{prompt}'." for o in q["options"] if o["id"] not in selected_ids]
        if (not q.get("multi_select") and selected_ids)
        else []
    )
    return "active", req_stmt, ac_stmt, rationale, oos


def _compile_question_entry(
    idx: int,
    q: Mapping[str, Any],
    ans: Optional[Mapping[str, Any]],
    risk_tier: str,
) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]], List[str], Optional[Tuple[str, str]]]:
    req_id, ac_id, qid = f"REQ-{idx:02d}", f"AC-{idx:02d}", q["id"]
    prompt = one_line(q["prompt"])
    opt_by_id = {opt["id"]: opt for opt in q["options"]}
    selected_ids = tuple(ans["selected_option_ids"]) if ans else ()
    selected_labels = tuple(one_line(opt_by_id[oid]["label"]) for oid in selected_ids)
    has_own = bool(ans and ans.get("other_text"))
    own_pair = (qid, ans["other_text"]) if has_own and ans else None
    if ans is None or ans["skipped"] is True:
        status, req_stmt, ac_stmt, oq, rationale = _build_deferred_entry(idx, q, ans)
        oos: List[str] = []
    else:
        status, req_stmt, ac_stmt, rationale, oos = _build_answered_entry(q, selected_ids, selected_labels, has_own)
        oq = None
    req = Requirement(
        id=req_id, statement=req_stmt, source_question_id=qid,
        selected_option_ids=selected_ids, selected_labels=selected_labels,
        status=status, rationale=rationale, has_own_words=has_own, origin_version=1,
    ).to_dict()
    ac = AcceptanceCriterion(
        id=ac_id, req_ids=(req_id,), statement=ac_stmt,
        verification_kind=_infer_verification_kind(prompt, selected_labels, risk_tier),
    ).to_dict()
    return req, ac, oq, oos, own_pair


def _collect_compiled_entries(
    questions: Sequence[Mapping[str, Any]],
    answers_by_q: Mapping[str, Mapping[str, Any]],
    ticket: TicketContext,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[str], List[Tuple[str, str]]]:
    requirements, acceptance_criteria, open_questions = [], [], []
    out_of_scope: List[str] = [one_line(h) for h in ticket.out_of_scope_hints if one_line(h)]
    ephemeral: List[Tuple[str, str]] = []
    for idx, q in enumerate(questions, start=1):
        req, ac, oq, oos, own_pair = _compile_question_entry(idx, q, answers_by_q.get(q["id"]), ticket.risk_tier)
        requirements.append(req)
        acceptance_criteria.append(ac)
        if oq is not None:
            open_questions.append(oq)
        for line in oos:
            if line not in out_of_scope:
                out_of_scope.append(line)
        if own_pair is not None:
            ephemeral.append(own_pair)
    return requirements, acceptance_criteria, open_questions, out_of_scope, ephemeral


def compile_living_spec(
    card: Mapping[str, Any],
    ticket: TicketContext,
    *,
    source_message_id: Optional[str] = None,
    ceremony_tier: Optional[str] = None,
    allow_partial: bool = False,
) -> LivingSpec:
    """Compile a locked PRD-306 ``grill_me_card@1`` + ``TicketContext`` into a canonical LivingSpec."""
    questions, answers_by_q = _validate_card(card, allow_partial=allow_partial)
    ceremony = derive_ceremony_tier(ticket, question_count=len(questions), explicit_tier=ceremony_tier)
    requirements, acceptance_criteria, open_questions, out_of_scope, ephemeral = _collect_compiled_entries(
        questions, answers_by_q, ticket,
    )
    fields: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "spec_id": f"spec_t{ticket.ticket_id}_{card['card_id']}",
        "version": 1, "ticket_id": ticket.ticket_id, "ticket_label": ticket.label,
        "title": one_line(card.get("title") or ticket.title), "context": one_line(card.get("context")) or None,
        "repo": one_line(ticket.repo), "base_branch": one_line(ticket.base_branch, "main"),
        "task_branch": one_line(ticket.task_branch) or None, "ceremony_tier": ceremony,
        "risk_tier": ticket.risk_tier, "risk_reasons": list(ticket.risk_reasons),
        "source_interview_id": card["card_id"], "source_message_id": one_line(source_message_id) or None,
        "answered_at": one_line(card.get("answered_at")) or None, "l0_bypass": False, "l0_bypass_reason": None,
        "requirements": requirements, "acceptance_criteria": acceptance_criteria,
        "guardrails": list(_default_guardrails(ticket, ceremony)), "out_of_scope": out_of_scope,
        "open_questions": open_questions, "amendments": [],
    }
    return _build_spec_obj(fields, ephemeral_own_words=tuple(ephemeral))


def _next_id(prefix: str, existing: Sequence[str]) -> str:
    pattern = REQ_ID_RE if prefix == "REQ" else AC_ID_RE
    nums = [int(m.group(1)) for eid in existing if (m := pattern.match(eid))]
    return f"{prefix}-{(max(nums) if nums else 0) + 1:02d}"


def _apply_req_amendments(
    reqs: List[Requirement],
    acs: List[AcceptanceCriterion],
    *,
    next_ver: int,
    update_requirements: Optional[Mapping[str, str]],
    remove_req_ids: Sequence[str],
    add_requirements: Sequence[Mapping[str, Any]],
) -> Tuple[List[str], List[str], List[str], List[str]]:
    req_idx = {r.id: i for i, r in enumerate(reqs)}
    added, updated, removed, added_acs = [], [], [], []
    for rid, new_stmt in (update_requirements or {}).items():
        if rid not in req_idx or reqs[req_idx[rid]].status == "removed":
            raise SpecCompileError(f"Cannot update unknown or removed requirement '{rid}'.")
        old = reqs[req_idx[rid]]
        reqs[req_idx[rid]] = Requirement(**{**old.to_dict(), "statement": one_line(new_stmt), "status": "amended"})
        updated.append(rid)
    for rid in remove_req_ids:
        if rid not in req_idx:
            raise SpecCompileError(f"Cannot remove unknown requirement '{rid}'.")
        reqs[req_idx[rid]] = Requirement(**{**reqs[req_idx[rid]].to_dict(), "status": "removed"})
        removed.append(rid)
    for item in add_requirements:
        stmt = one_line(item.get("statement"))
        if not stmt:
            raise SpecCompileError("Added requirement requires a non-empty statement.")
        new_id = _next_id("REQ", [r.id for r in reqs])
        reqs.append(Requirement(id=new_id, statement=stmt, source_question_id=item.get("source_question_id"), origin_version=next_ver))
        added.append(new_id)
        if item.get("ac_statement"):
            ac_id = _next_id("AC", [a.id for a in acs])
            acs.append(AcceptanceCriterion(
                id=ac_id, req_ids=(new_id,), statement=one_line(item["ac_statement"]),
                verification_kind=str(item.get("verification_kind") or "unit_test"), origin_version=next_ver,
            ))
            added_acs.append(ac_id)
    return added, updated, removed, added_acs


def _apply_ac_amendments(
    acs: List[AcceptanceCriterion],
    *,
    next_ver: int,
    update_acceptance_criteria: Optional[Mapping[str, str]],
    remove_ac_ids: Sequence[str],
    add_acceptance_criteria: Sequence[Mapping[str, Any]],
) -> Tuple[List[str], List[str], List[str]]:
    ac_idx = {a.id: i for i, a in enumerate(acs)}
    added, updated, removed = [], [], []
    for aid, new_stmt in (update_acceptance_criteria or {}).items():
        if aid not in ac_idx:
            raise SpecCompileError(f"Cannot update unknown acceptance criterion '{aid}'.")
        acs[ac_idx[aid]] = AcceptanceCriterion(**{**acs[ac_idx[aid]].to_dict(), "statement": one_line(new_stmt)})
        updated.append(aid)
    for aid in remove_ac_ids:
        if aid not in ac_idx:
            raise SpecCompileError(f"Cannot remove unknown acceptance criterion '{aid}'.")
        acs[ac_idx[aid]] = AcceptanceCriterion(**{**acs[ac_idx[aid]].to_dict(), "status": "removed"})
        removed.append(aid)
    for item in add_acceptance_criteria:
        stmt = one_line(item.get("statement"))
        if not stmt:
            raise SpecCompileError("Added acceptance criterion requires a non-empty statement.")
        new_aid = _next_id("AC", [a.id for a in acs])
        acs.append(AcceptanceCriterion(
            id=new_aid, req_ids=tuple(str(r) for r in (item.get("req_ids") or ())),
            statement=stmt, verification_kind=str(item.get("verification_kind") or "unit_test"),
            testable=bool(item.get("testable", True)), origin_version=next_ver,
        ))
        added.append(new_aid)
    return added, updated, removed


def _resolve_amended_risk(spec: LivingSpec, new_risk_tier: Optional[str]) -> str:
    if new_risk_tier is None:
        return spec.risk_tier
    if new_risk_tier not in RISK_TIERS:
        raise SpecCompileError(f"Invalid new_risk_tier '{new_risk_tier}'.")
    if RISK_RANK[new_risk_tier] < RISK_RANK[spec.risk_tier]:
        raise SpecCompileError(f"Risk tier cannot be lowered from '{spec.risk_tier}' to '{new_risk_tier}'.")
    return new_risk_tier


def amend_spec(
    spec: LivingSpec,
    *,
    amended_by: str,
    amended_at: str,
    reason: str,
    add_requirements: Sequence[Mapping[str, Any]] = (),
    update_requirements: Optional[Mapping[str, str]] = None,
    remove_req_ids: Sequence[str] = (),
    add_acceptance_criteria: Sequence[Mapping[str, Any]] = (),
    update_acceptance_criteria: Optional[Mapping[str, str]] = None,
    remove_ac_ids: Sequence[str] = (),
    add_guardrails: Sequence[str] = (),
    add_out_of_scope: Sequence[str] = (),
    new_risk_tier: Optional[str] = None,
) -> LivingSpec:
    """Create a new versioned LivingSpec without mutating ``spec`` or reusing retired IDs."""
    actor, why = one_line(amended_by), one_line(reason)
    if not actor or not why:
        raise SpecCompileError("Amendments require non-empty amended_by and reason.")
    target_risk = _resolve_amended_risk(spec, new_risk_tier)
    next_ver = spec.version + 1
    reqs, acs = list(spec.requirements), list(spec.acceptance_criteria)
    add_r, upd_r, rem_r, auto_acs = _apply_req_amendments(
        reqs, acs, next_ver=next_ver, update_requirements=update_requirements,
        remove_req_ids=remove_req_ids, add_requirements=add_requirements,
    )
    add_a, upd_a, rem_a = _apply_ac_amendments(
        acs, next_ver=next_ver, update_acceptance_criteria=update_acceptance_criteria,
        remove_ac_ids=remove_ac_ids, add_acceptance_criteria=add_acceptance_criteria,
    )
    rec = AmendmentRecord(
        version=next_ver, amended_at=one_line(amended_at), amended_by=actor, reason=why,
        added_req_ids=tuple(add_r), updated_req_ids=tuple(upd_r), removed_req_ids=tuple(rem_r),
        added_ac_ids=tuple([*auto_acs, *add_a]), updated_ac_ids=tuple(upd_a), removed_ac_ids=tuple(rem_a),
        risk_tier_before=spec.risk_tier, risk_tier_after=target_risk,
    )
    fields = spec.to_dict()
    fields.update({
        "version": next_ver, "ceremony_tier": "L2" if target_risk == "sensitive" else spec.ceremony_tier,
        "risk_tier": target_risk, "requirements": [r.to_dict() for r in reqs],
        "acceptance_criteria": [a.to_dict() for a in acs],
        "guardrails": list(dict.fromkeys([*spec.guardrails, *(one_line(g) for g in add_guardrails if one_line(g))])),
        "out_of_scope": list(dict.fromkeys([*spec.out_of_scope, *(one_line(o) for o in add_out_of_scope if one_line(o))])),
        "amendments": [*[a.to_dict() for a in spec.amendments], rec.to_dict()],
    })
    return _build_spec_obj(fields, ephemeral_own_words=spec._ephemeral_own_words)


def _check_ac_coverage(
    acs: Sequence[AcceptanceCriterion], all_reqs: Mapping[str, Requirement],
) -> Tuple[set[str], List[str], List[str], List[str], List[str]]:
    seen_ac: set[str] = set()
    covered, orphan_acs, dangling, dupes, malformed = set(), [], [], [], []
    for ac in acs:
        if not AC_ID_RE.match(ac.id):
            malformed.append(ac.id)
        if ac.id in seen_ac:
            dupes.append(ac.id)
        seen_ac.add(ac.id)
        if ac.status == "removed":
            continue
        if not ac.req_ids:
            orphan_acs.append(ac.id)
            continue
        live = 0
        for rid in ac.req_ids:
            if rid not in all_reqs:
                dangling.append(f"{ac.id}->{rid}(missing)")
            elif all_reqs[rid].status == "removed":
                dangling.append(f"{ac.id}->{rid}(removed)")
            else:
                covered.add(rid)
                live += 1
        if live == 0:
            orphan_acs.append(ac.id)
    return covered, orphan_acs, dangling, dupes, malformed


def validate_traceability(spec: LivingSpec) -> TraceabilityReport:
    """Detect orphan REQs, orphan ACs, dangling refs, duplicate/malformed IDs, and untracked skips."""
    all_reqs: Dict[str, Requirement] = {}
    active_reqs: Dict[str, Requirement] = {}
    dupes: List[str] = []
    malformed: List[str] = []
    for r in spec.requirements:
        if not REQ_ID_RE.match(r.id):
            malformed.append(r.id)
        if r.id in all_reqs:
            dupes.append(r.id)
        all_reqs[r.id] = r
        if r.status != "removed":
            active_reqs[r.id] = r
    covered, orphan_acs, dangling, ac_dupes, ac_malformed = _check_ac_coverage(spec.acceptance_criteria, all_reqs)
    dupes.extend(ac_dupes)
    malformed.extend(ac_malformed)
    orphan_reqs = sorted(rid for rid in active_reqs if rid not in covered)
    tracked_q = {q.question_id for q in spec.open_questions}
    untracked_skips = sorted(
        r.source_question_id
        for r in active_reqs.values()
        if r.status == "deferred_to_agent" and r.source_question_id and r.source_question_id not in tracked_q
    )
    warnings = []
    if spec.open_questions:
        warnings.append(f"{len(spec.open_questions)} skipped/unanswered question(s) deferred to agent.")
    if spec.l0_bypass:
        warnings.append("Compiled via L0 micro-fix bypass (no interview card).")
    ok = not (orphan_reqs or orphan_acs or dangling or dupes or malformed or untracked_skips)
    return TraceabilityReport(
        ok=ok,
        orphan_req_ids=tuple(orphan_reqs),
        orphan_ac_ids=tuple(sorted(set(orphan_acs))),
        dangling_req_refs=tuple(sorted(set(dangling))),
        duplicate_ids=tuple(sorted(set(dupes))),
        malformed_ids=tuple(sorted(set(malformed))),
        untracked_skipped_questions=tuple(untracked_skips),
        warnings=tuple(warnings),
    )


def render_living_spec(spec: LivingSpec) -> str:
    """Render canonical YAML 1.2 frontmatter + human-readable Markdown living spec."""
    frontmatter = yaml.safe_dump(spec.to_dict(), sort_keys=False, allow_unicode=True)
    lines = [
        FRONTMATTER_DELIM,
        frontmatter.rstrip("\n"),
        FRONTMATTER_DELIM,
        "",
        f"# Living Spec: {escape_md(spec.title)} ({spec.ticket_label})",
        "",
        f"- **Spec ID**: `{spec.spec_id}` (v{spec.version})",
        f"- **Ceremony / Risk**: `{spec.ceremony_tier}` / `{spec.risk_tier}`",
        f"- **Source Interview**: `{spec.source_interview_id or 'l0-bypass'}`",
        f"- **Digest (SHA-256)**: `{spec.digest_sha256}`",
    ]
    if spec.context:
        lines.extend(["", escape_md(spec.context)])
    lines.extend(["", "## Requirements", *[f"- **{r.id}** [{r.status}]: {escape_md(r.statement)}" for r in spec.requirements]])
    lines.extend([
        "", "## Acceptance Criteria",
        *[f"- **{a.id}** [{a.status}] ({', '.join(a.req_ids) or 'NONE'}, `{a.verification_kind}`): {escape_md(a.statement)}" for a in spec.acceptance_criteria],
    ])
    lines.extend(["", "## Guardrails", *[f"- {escape_md(g)}" for g in spec.guardrails]])
    lines.extend(["", "## Out of Scope", *[f"- {escape_md(o)}" for o in spec.out_of_scope]])
    if spec.open_questions:
        lines.extend(["", "## Open Questions (Deferred to Agent)"])
        for q in spec.open_questions:
            rec = f" (recommended: {escape_md(q.recommended_label)})" if q.recommended_label else ""
            lines.append(f"- `{q.question_id}` ({q.reason}): {escape_md(q.prompt)}{rec}")
    if spec.amendments:
        lines.extend(["", "## Amendment History"])
        lines.extend(f"- **v{a.version}** ({a.amended_at}, {a.amended_by}): {escape_md(a.reason)}" for a in spec.amendments)
    return "\n".join(lines) + "\n"


def parse_living_spec(document: str, *, verify_digest: bool = True) -> LivingSpec:
    """Parse a rendered YAML-frontmatter + Markdown living spec back into a ``LivingSpec``."""
    text = document or ""
    if not text.startswith(FRONTMATTER_DELIM + "\n"):
        raise SpecParseError("Living spec must begin with YAML frontmatter delimiter '---'.")
    end = text.find("\n" + FRONTMATTER_DELIM + "\n", len(FRONTMATTER_DELIM) + 1)
    if end == -1:
        raise SpecParseError("Living spec is missing closing YAML frontmatter delimiter '---'.")
    raw_yaml = text[len(FRONTMATTER_DELIM) + 1 : end]
    parsed = load_yaml12(raw_yaml, error_cls=SpecParseError, label="Living spec YAML")
    if not isinstance(parsed, Mapping):
        raise SpecParseError("Living spec YAML frontmatter must be a mapping.")
    return LivingSpec.from_dict(parsed, verify_digest=verify_digest)
