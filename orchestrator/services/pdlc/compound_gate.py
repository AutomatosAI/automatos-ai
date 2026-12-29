"""PRD-325 Wave 3 — Stage B1: Deterministic Editorial, Contradiction & Staleness Gate.

Always runs with zero LLM cost before optional Stage B2 NLI. Rejects secrets, missing or
unverified provenance, disallowed target artifacts (PRD-317 separation), trivial noise,
stale paths verified strictly against ``BaseRefFileProvider``, and near-verbatim duplicates.
Deterministic ordering, polarity, prohibition, and numeric contradictions ALWAYS take
precedence over duplicate matching and emit ``SUPERSEDE_REQUIRED``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from services.pdlc.app_check import redact_secrets
from services.pdlc.base_ref_files import BaseRefFileProvider
from services.pdlc.compound_extract import LearningProposal
from services.pdlc.compound_nli import (
    DECISION_ACCEPT,
    DECISION_HOLD_FOR_HUMAN,
    DECISION_REJECT,
    DECISION_SUPERSEDE_REQUIRED,
    CorpusRuleRef,
    NliEvaluator,
    run_stage_b2_nli,
    tokenize_rule_text,
)

DEFAULT_CORPUS_PATHS: Tuple[str, ...] = ("AGENTS.md", "CLAUDE.md")
_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_HEX_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_PROMPT_REF_PREFIXES = ("workspace_prompt_version:", "system_prompt_version:")
_REPO_PATH_RE = re.compile(r"(?<![A-Za-z0-9_/.-])(?:orchestrator|frontend|clients|docs|scripts)/[A-Za-z0-9_./-]+\.[A-Za-z0-9]+")
_WORKSPACE_MEM_RE = re.compile(r"^workspace_memory/[a-z0-9][a-z0-9._-]{0,80}\.md$")
_CAP_SPEC_RE = re.compile(r"^docs/specs/capabilities/[a-z0-9][a-z0-9._-]{0,80}\.md$")
_EXTRA_SECRET_RE = re.compile(
    r"(?i)(?:api[_-]?key|password|secret|access[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9._/+=-]{12,}"
)
_VAGUE_PHRASES = (
    "be careful", "write better code", "keep it clean", "use good naming",
    "fix typo", "fix formatting", "looks good", "lgtm", "nice work", "consider refactoring",
    "add more comments", "improve readability", "follow best practices",
)
_NEG_WORDS = frozenset({
    "never", "forbid", "forbidden", "prohibit", "prohibited", "disallow", "disallowed",
    "ban", "banned", "disable", "disabled", "reject", "block", "skip", "omit", "drop",
    "avoid", "without", "cannot",
})
_NEG_PHRASES = ("must not", "do not", "don't", "should not", "may not", "not allowed", "no longer", "never persist", "never log")
_POS_WORDS = frozenset({
    "always", "require", "required", "must", "enforce", "enforced", "allow", "allowed",
    "permit", "permitted", "enable", "enabled", "persist", "store", "retain", "keep",
    "log", "include", "emit", "accept",
})
_BOUND_MAX_RE = re.compile(r"(?:<=|at most|no more than|maximum of|max|under|capped at|up to)\s*(\d+(?:\.\d+)?)\s*(kib|kb|mb|ms|s|sec|seconds|tokens|lines|bytes|%)?", re.I)
_BOUND_MIN_RE = re.compile(r"(?:>=|at least|no less than|minimum of|min|over|above)\s*(\d+(?:\.\d+)?)\s*(kib|kb|mb|ms|s|sec|seconds|tokens|lines|bytes|%)?", re.I)
_BARE_UNIT_NUM_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(kib|kb|mb|ms|s|sec|seconds|tokens|lines|bytes|%)\b", re.I)
_UNIT_MULT = {"kib": 1024.0, "kb": 1000.0, "mb": 1024.0 * 1024.0, "ms": 0.001, "s": 1.0, "sec": 1.0, "seconds": 1.0}
_ANTONYM_PAIRS = (
    ({"before", "prior", "first"}, {"after", "afterwards", "afterward", "subsequently", "last"}),
    ({"sync", "synchronous"}, {"async", "asynchronous"}),
    ({"immutable", "read-only"}, {"mutable", "overwrite"}),
    ({"strict", "fail-closed"}, {"permissive", "fail-open"}),
)
_ORDER_RE = re.compile(r"\b(set|apply|run|call|acquire|validate|redact|check)\s+([a-z0-9_.-]+)\s+(before|after|afterwards|afterward|subsequently|first|last)\b(?:\s+([a-z0-9_.-]+))?", re.I)
_DUPLICATE_JACCARD_MIN = 0.50
_DUPLICATE_CONTAIN_MIN = 0.65
_SUBJECT_STOP = frozenset({
    "always", "never", "must", "not", "allow", "allowed", "permit", "permitted", "forbid",
    "forbidden", "prohibit", "prohibited", "require", "required", "enforce", "enable", "disable",
    "skip", "omit", "drop", "keep", "store", "persist", "retain", "log", "reject", "accept",
    "before", "after", "prior", "first", "then", "rule", "change", "code", "file", "value",
    "should", "shall", "may", "can", "will", "with", "from", "into", "when", "that", "this",
    "only", "more", "less", "most", "least", "lines", "tokens", "bytes", "seconds", "every",
})


@dataclass(frozen=True)
class GateDecision:
    """Combined Stage B1 + Stage B2 governance verdict."""

    stage_b1_decision: str
    stage_b2_nli: Optional[Dict[str, Any]]
    decision: str
    reason_code: str
    explanation: str
    conflicting_rule_ids: List[str] = field(default_factory=list)
    duplicate_of_rule_id: Optional[str] = None
    stale_paths: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage_b1_decision": self.stage_b1_decision,
            "stage_b2_nli": dict(self.stage_b2_nli) if isinstance(self.stage_b2_nli, dict) else None,
            "decision": self.decision,
            "reason_code": self.reason_code,
            "explanation": self.explanation,
            "conflicting_rule_ids": list(self.conflicting_rule_ids),
            "duplicate_of_rule_id": self.duplicate_of_rule_id,
            "stale_paths": list(self.stale_paths),
        }


def _extract_paths(text: str) -> frozenset[str]:
    return frozenset(m.group(0).rstrip(".,:;)") for m in _REPO_PATH_RE.finditer(str(text or "")))


def load_corpus_rules(
    provider: BaseRefFileProvider,
    *,
    paths: Sequence[str] = DEFAULT_CORPUS_PATHS,
    extra_rules: Sequence[CorpusRuleRef] = (),
) -> List[CorpusRuleRef]:
    """Load active rules strictly from ``provider`` (protected base ref) plus extra active DB rows."""
    rules: List[CorpusRuleRef] = []
    targets = list(paths)
    cap_files = [p for p in provider.list_files(("docs/specs/capabilities",)) if p.endswith(".md")]
    targets.extend(p for p in cap_files if p not in targets)
    for rel_path in targets:
        content = provider.read_text(rel_path)
        if not content:
            continue
        idx = 0
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith(("- ", "* ")):
                rule_text = stripped[2:].strip()
                if len(rule_text) < 16:
                    continue
                idx += 1
                rules.append(CorpusRuleRef(
                    rule_id=f"{rel_path}#L{idx}",
                    source_path=rel_path,
                    text=rule_text,
                    tokens=tokenize_rule_text(rule_text),
                    paths=frozenset(p.lower() for p in _extract_paths(rule_text)),
                ))
    for extra in extra_rules:
        rules.append(CorpusRuleRef(
            rule_id=extra.rule_id,
            source_path=extra.source_path,
            text=extra.text,
            tokens=extra.tokens or tokenize_rule_text(extra.text),
            paths=extra.paths or frozenset(p.lower() for p in _extract_paths(extra.text)),
        ))
    return rules


def _reject(code: str, explanation: str, *, duplicate_of: Optional[str] = None, stale: Sequence[str] = ()) -> GateDecision:
    return GateDecision(
        stage_b1_decision=DECISION_REJECT,
        stage_b2_nli=None,
        decision=DECISION_REJECT,
        reason_code=code,
        explanation=explanation,
        duplicate_of_rule_id=duplicate_of,
        stale_paths=list(stale),
    )


def _check_secrets(proposal: LearningProposal) -> Optional[GateDecision]:
    if proposal.had_secret:
        return _reject("secret_detected", "Candidate contained secret-like credentials during extraction.")
    for field_text in (proposal.title, proposal.statement, proposal.evidence_summary):
        if redact_secrets(field_text) != field_text or _EXTRA_SECRET_RE.search(field_text):
            return _reject("secret_detected", "Candidate contains secret-like credentials or tokens.")
    return None


def _check_target(proposal: LearningProposal, *, allow_capability_specs: bool) -> Optional[GateDecision]:
    target = str(proposal.target_artifact or "").strip()
    source_type = str(proposal.provenance.source_type or "").strip()
    if source_type == "prompt_version" and not _WORKSPACE_MEM_RE.fullmatch(target):
        return _reject("disallowed_target_artifact", "PRD-317 harness prompt notes may only target workspace_memory/<slug>.md.")
    if target in DEFAULT_CORPUS_PATHS or _WORKSPACE_MEM_RE.fullmatch(target):
        return None
    if _CAP_SPEC_RE.fullmatch(target):
        if allow_capability_specs:
            return None
        return _reject("disallowed_target_artifact", "Capability spec proposals require allow_capability_specs=True.")
    return _reject("disallowed_target_artifact", f"Target artifact '{target}' is outside the Compound Learning allowlist.")


def _check_provenance(proposal: LearningProposal) -> Optional[GateDecision]:
    prov = proposal.provenance
    src_ref = str(prov.source_ref or "").strip()
    if not src_ref:
        return _reject("missing_provenance", "Missing provenance source_ref.")
    has_commit = bool(_HEX_SHA_RE.fullmatch(str(prov.commit_sha or "").strip()))
    has_prompt_digest = (
        prov.source_type == "prompt_version"
        and src_ref.startswith(_PROMPT_REF_PREFIXES)
        and bool(_HEX_SHA256_RE.fullmatch(str(prov.prompt_sha256 or "").strip()))
    )
    if not has_commit and not has_prompt_digest:
        return _reject("unverified_provenance", "Missing or invalid 7-40 hex commit_sha.")
    if not prov.touched_paths:
        return _reject("missing_provenance", "Provenance touched_paths must be non-empty.")
    if len(str(proposal.evidence_summary or "").strip()) < 10:
        return _reject("missing_provenance", "Evidence summary must be at least 10 characters.")
    if float(proposal.confidence) < 0.50:
        return _reject("unverified_provenance", "Confidence below minimum threshold (0.50).")
    return None


def _check_noise(proposal: LearningProposal) -> Optional[GateDecision]:
    if str(proposal.severity or "").strip().lower() == "nit":
        return _reject("trivial_noise", "Nit-severity findings are excluded from Compound Learning.")
    stmt = str(proposal.statement or "").strip()
    lower = stmt.lower()
    if len(stmt) < 15:
        return _reject("trivial_noise", "Candidate statement is shorter than 15 characters.")
    if any(phrase in lower for phrase in _VAGUE_PHRASES):
        return _reject("trivial_noise", "Candidate matches banned vague or trivial advice phrasing.")
    if len(tokenize_rule_text(stmt)) < 3:
        return _reject("trivial_noise", "Candidate lacks sufficient substantive technical terms.")
    return None


def _check_stale_paths(proposal: LearningProposal, provider: BaseRefFileProvider) -> Optional[GateDecision]:
    base_files = set(provider.list_files())
    checked: Set[str] = set()
    stale: List[str] = []
    for p in proposal.provenance.touched_paths:
        norm = p.strip().lstrip("./")
        if _WORKSPACE_MEM_RE.fullmatch(norm):
            continue
        checked.add(norm)
        if norm not in base_files:
            stale.append(norm)
    for ref_path in sorted(_extract_paths(proposal.statement)):
        if ref_path in checked:
            continue
        if ref_path not in base_files:
            stale.append(ref_path)
    if stale:
        uniq = sorted(set(stale))
        return _reject("stale_path", f"Path(s) missing at protected base ref '{provider.ref}': {', '.join(uniq)}.", stale=uniq)
    return None


def _subject_tokens(text: str) -> Set[str]:
    return {t for t in tokenize_rule_text(text) if t not in _SUBJECT_STOP}


def _polarity(text: str) -> int:
    lower = text.lower()
    if any(phrase in lower for phrase in _NEG_PHRASES):
        return -1
    if re.search(r"^\s*(?:allow|permit|enable)\b", lower):
        return 1
    if re.search(r"\b(?:disable|skip|omit|drop|forbid|prohibit|disallow|ban)\b", lower):
        return -1
    words = set(re.findall(r"[a-z]+", lower))
    has_neg = bool(words & _NEG_WORDS)
    has_pos = bool(words & _POS_WORDS)
    if has_neg and not has_pos:
        return -1
    if has_neg and has_pos:
        if re.search(r"\b(?:must|should|shall|always|is)\s+(?:not|never|forbidden|prohibited|disallowed|banned)\b", lower):
            return -1
        return -1 if len(words & _NEG_WORDS) >= len(words & _POS_WORDS) else 1
    return 1 if has_pos else 0


def _clause_polarities(text: str) -> List[Tuple[Set[str], int]]:
    clauses = [c.strip() for c in re.split(r"[;.]\s+", text) if c.strip()]
    return [(_subject_tokens(c), _polarity(c)) for c in (clauses or [text])]


def _norm_order_dir(word: str) -> str:
    w = word.lower()
    if w in ("before", "first"):
        return "before"
    return "after"


def _check_ordering_conflict(cand: str, rule: str) -> bool:
    c_matches = _ORDER_RE.findall(cand)
    r_matches = _ORDER_RE.findall(rule)
    for _, c_a, c_dir, c_b in c_matches:
        for _, r_a, r_dir, r_b in r_matches:
            ca, cb, ra, rb = c_a.lower(), c_b.lower(), r_a.lower(), r_b.lower()
            cd, rd = _norm_order_dir(c_dir), _norm_order_dir(r_dir)
            if ca == ra and cd != rd and (cb == rb or not cb or not rb):
                return True
            if ca == rb and cb == ra and cb and cd == rd:
                return True
    return False


def _parse_unit_nums(text: str, pattern: re.Pattern[str]) -> List[Tuple[float, str]]:
    out: List[Tuple[float, str]] = []
    for num_s, unit_s in pattern.findall(text):
        val = float(num_s)
        unit = (unit_s or "").lower()
        mult = _UNIT_MULT.get(unit, 1.0)
        norm_unit = "bytes" if unit in ("kib", "kb", "mb", "bytes") else ("sec" if unit in ("ms", "s", "sec", "seconds") else unit)
        out.append((val * mult, norm_unit))
    return out


def _unit_compatible(u1: str, u2: str) -> bool:
    return bool(u1) and u1 == u2


def _has_cap_loosening(c_vals: List[Tuple[float, str]], r_max: List[Tuple[float, str]]) -> bool:
    return any(_unit_compatible(cu, ru) and cv > rv for cv, cu in c_vals for rv, ru in r_max)


def _check_numeric_conflict(cand: str, rule: str, shared: Set[str]) -> bool:
    if not shared or " ".join(cand.lower().split()) == " ".join(rule.lower().split()):
        return False
    c_max, c_min = _parse_unit_nums(cand, _BOUND_MAX_RE), _parse_unit_nums(cand, _BOUND_MIN_RE)
    r_max, r_min = _parse_unit_nums(rule, _BOUND_MAX_RE), _parse_unit_nums(rule, _BOUND_MIN_RE)
    if any(_unit_compatible(cu, ru) and cv < rv for cv, cu in c_max for rv, ru in r_min):
        return True
    if any(_unit_compatible(cu, ru) and cv > rv for cv, cu in c_min for rv, ru in r_max):
        return True
    c_bare = _parse_unit_nums(cand, _BARE_UNIT_NUM_RE)
    if len(shared) >= 2 and _has_cap_loosening(c_max, r_max):
        return True
    return bool(shared) and _has_cap_loosening(c_bare, r_max)


def _check_antonym_conflict(cand: str, rule: str, shared: Set[str]) -> bool:
    if len(shared) < 2:
        return False
    c_words = set(re.findall(r"[a-z-]+", cand.lower()))
    r_words = set(re.findall(r"[a-z-]+", rule.lower()))
    for left, right in _ANTONYM_PAIRS:
        if (c_words & left and r_words & right) or (c_words & right and r_words & left):
            return True
    return False


def _clause_polarity_conflict(cand: str, rule: str) -> Optional[str]:
    cand_clauses = _clause_polarities(cand)
    rule_clauses = _clause_polarities(rule)
    for c_subj, cp in cand_clauses:
        if cp == 0:
            continue
        for r_subj, rp in rule_clauses:
            if rp == 0 or len(c_subj & r_subj) < 2:
                continue
            if cp * rp == -1:
                lower = f"{cand} {rule}".lower()
                return "contradiction_prohibition" if ("forbid" in lower or "never" in lower or "disable" in lower) else "contradiction_polarity"
    return None


def _pair_contradiction(cand: str, rule: str, shared: Set[str]) -> Optional[str]:
    if " ".join(cand.lower().split()) == " ".join(rule.lower().split()):
        return None
    if _check_ordering_conflict(cand, rule):
        return "contradiction_ordering"
    if _check_numeric_conflict(cand, rule, shared):
        return "contradiction_numeric"
    pol_code = _clause_polarity_conflict(cand, rule)
    if pol_code is not None:
        return pol_code
    if _check_antonym_conflict(cand, rule, shared):
        return "contradiction_polarity"
    return None


def _check_contradictions(proposal: LearningProposal, rules: Sequence[CorpusRuleRef]) -> Optional[GateDecision]:
    cand_text = proposal.statement
    cand_subj = _subject_tokens(cand_text)
    conflicts: List[str] = []
    reason = ""
    for rule in rules:
        shared = cand_subj & _subject_tokens(rule.text)
        code = _pair_contradiction(cand_text, rule.text, shared)
        if code:
            conflicts.append(rule.rule_id)
            reason = reason or code
    if not conflicts:
        return None
    return GateDecision(
        stage_b1_decision=DECISION_SUPERSEDE_REQUIRED,
        stage_b2_nli=None,
        decision=DECISION_SUPERSEDE_REQUIRED,
        reason_code=reason or "contradiction_polarity",
        explanation=f"Candidate contradicts active rule(s): {', '.join(conflicts)}.",
        conflicting_rule_ids=conflicts,
    )


def _check_duplicates(proposal: LearningProposal, rules: Sequence[CorpusRuleRef]) -> Optional[GateDecision]:
    cand_norm = " ".join(proposal.statement.lower().split())
    cand_tokens = tokenize_rule_text(proposal.statement)
    for rule in rules:
        rule_norm = " ".join(rule.text.lower().split())
        if cand_norm == rule_norm:
            return _reject("duplicate_verbatim", f"Exact duplicate of active rule '{rule.rule_id}'.", duplicate_of=rule.rule_id)
        r_tokens = rule.tokens or tokenize_rule_text(rule.text)
        if not cand_tokens or not r_tokens:
            continue
        inter = len(cand_tokens & r_tokens)
        jaccard = inter / len(cand_tokens | r_tokens)
        contain = inter / min(len(cand_tokens), len(r_tokens))
        if jaccard >= _DUPLICATE_JACCARD_MIN or (contain >= _DUPLICATE_CONTAIN_MIN and _polarity(proposal.statement) == _polarity(rule.text)):
            return _reject("duplicate_verbatim", f"Near-verbatim duplicate of active rule '{rule.rule_id}'.", duplicate_of=rule.rule_id)
    return None


def evaluate_stage_b1(
    proposal: LearningProposal,
    provider: BaseRefFileProvider,
    corpus_rules: Sequence[CorpusRuleRef] = (),
    *,
    allow_capability_specs: bool = False,
) -> GateDecision:
    """Run all deterministic Stage B1 checks (contradictions always precede duplicates)."""
    for check in (
        _check_secrets(proposal),
        _check_target(proposal, allow_capability_specs=allow_capability_specs),
        _check_provenance(proposal),
        _check_noise(proposal),
        _check_stale_paths(proposal, provider),
        _check_contradictions(proposal, corpus_rules),
        _check_duplicates(proposal, corpus_rules),
    ):
        if check is not None:
            return check
    return GateDecision(
        stage_b1_decision=DECISION_ACCEPT,
        stage_b2_nli=None,
        decision=DECISION_ACCEPT,
        reason_code="accepted_verified",
        explanation="Passed all Stage B1 deterministic checks.",
    )


def evaluate_learning_proposal(
    proposal: LearningProposal,
    provider: BaseRefFileProvider,
    corpus_rules: Sequence[CorpusRuleRef] = (),
    *,
    allow_capability_specs: bool = False,
    nli_evaluator: Optional[NliEvaluator] = None,
    require_nli: bool = False,
    nli_enabled: Optional[bool] = None,
    top_k: Optional[int] = None,
) -> GateDecision:
    """Run full two-tier Stage B1 + Stage B2 evaluation on one ``LearningProposal``."""
    b1 = evaluate_stage_b1(
        proposal,
        provider,
        corpus_rules,
        allow_capability_specs=allow_capability_specs,
    )
    if b1.stage_b1_decision != DECISION_ACCEPT:
        return b1
    decision, code, explanation, conflicts, dup_id, nli_meta = run_stage_b2_nli(
        candidate_title=proposal.title,
        candidate_statement=proposal.statement,
        touched_paths=proposal.provenance.touched_paths,
        rules=corpus_rules,
        nli_evaluator=nli_evaluator,
        require_nli=require_nli,
        nli_enabled=nli_enabled,
        top_k=top_k,
    )
    return GateDecision(
        stage_b1_decision=b1.stage_b1_decision,
        stage_b2_nli=nli_meta,
        decision=decision,
        reason_code=code,
        explanation=explanation,
        conflicting_rule_ids=conflicts,
        duplicate_of_rule_id=dup_id,
    )


__all__ = [
    "DECISION_ACCEPT",
    "DECISION_HOLD_FOR_HUMAN",
    "DECISION_REJECT",
    "DECISION_SUPERSEDE_REQUIRED",
    "DEFAULT_CORPUS_PATHS",
    "CorpusRuleRef",
    "GateDecision",
    "evaluate_learning_proposal",
    "evaluate_stage_b1",
    "load_corpus_rules",
]
