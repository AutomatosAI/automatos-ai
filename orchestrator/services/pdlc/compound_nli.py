"""PRD-325 Wave 3 — Stage B2: Optional Semantic NLI Gate over Top-K Active Rules.

Provides a deterministic lexical/path overlap top-K retriever and an injectable
``NliEvaluator`` protocol. Strictly fail-safe:
  - Never overrides a Stage B1 veto.
  - ``contradicts`` upgrades Stage B1 ``ACCEPT`` to ``SUPERSEDE_REQUIRED``.
  - ``entails`` with high confidence (``>= 0.70``) marks ``REJECT`` (``duplicate_entailed``).
  - ``require_nli=True`` without an available evaluator returns ``HOLD_FOR_HUMAN`` (fail-closed).
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

from modules.tools.untrusted_output import fence_external_tool_output
from services.pdlc.app_check import redact_secrets

DECISION_ACCEPT = "ACCEPT"
DECISION_SUPERSEDE_REQUIRED = "SUPERSEDE_REQUIRED"
DECISION_REJECT = "REJECT"
DECISION_HOLD_FOR_HUMAN = "HOLD_FOR_HUMAN"

_VALID_RELATIONS = frozenset({"entails", "contradicts", "neutral"})

_ENTAIL_CONFIDENCE_FLOOR = 0.70
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "when", "then",
    "must", "should", "shall", "never", "always", "only", "not", "all", "any",
    "are", "was", "were", "has", "have", "had", "been", "use", "using", "via",
})
_TOKEN_RE = re.compile(r"[a-z0-9_./:-]{2,}")


@dataclass(frozen=True)
class CorpusRuleRef:
    """Minimal corpus rule projection shared between Stage B1 and Stage B2."""

    rule_id: str
    source_path: str
    text: str
    tokens: frozenset[str] = frozenset()
    paths: frozenset[str] = frozenset()


@dataclass(frozen=True)
class NliVerdict:
    """Structured Stage B2 NLI classification result for one candidate-rule pair."""

    relation: str  # entails | contradicts | neutral
    confidence: float
    rationale: str
    conflicting_rule_id: Optional[str] = None


@runtime_checkable
class NliEvaluator(Protocol):
    """Injectable semantic NLI seam used by Stage B2."""

    def evaluate(
        self,
        *,
        candidate_statement: str,
        candidate_title: str,
        rules: Sequence[CorpusRuleRef],
    ) -> Sequence[NliVerdict]:
        """Classify candidate against ``rules`` and return ``NliVerdict`` entries."""


def tokenize_rule_text(text: str) -> frozenset[str]:
    """Extract normalized technical tokens excluding common filler stopwords."""
    raw = _TOKEN_RE.findall(str(text or "").lower())
    return frozenset(tok.strip(".,:;()'\"`") for tok in raw if len(tok) >= 3 and tok not in _STOPWORDS)


def _default_top_k() -> int:
    try:
        from config import config
        return int(getattr(config, "PDLC_COMPOUND_NLI_TOP_K", 5))
    except (ImportError, AttributeError, ValueError, TypeError):
        return 5


def _default_nli_enabled() -> bool:
    try:
        from config import config
        return bool(getattr(config, "PDLC_COMPOUND_NLI_ENABLED", True))
    except (ImportError, AttributeError, ValueError, TypeError):
        return True


def select_top_k_rules(
    statement: str,
    rules: Sequence[CorpusRuleRef],
    *,
    touched_paths: Sequence[str] = (),
    top_k: Optional[int] = None,
) -> List[CorpusRuleRef]:
    """Deterministically rank and return the top-K most similar active corpus rules."""
    k = max(1, int(_default_top_k() if top_k is None else top_k))
    cand_tokens = tokenize_rule_text(statement)
    cand_paths = {p.strip().lower() for p in touched_paths if p.strip()}
    scored: List[Tuple[float, str, CorpusRuleRef]] = []
    for rule in rules:
        r_tokens = rule.tokens or tokenize_rule_text(rule.text)
        union = len(cand_tokens | r_tokens)
        jaccard = (len(cand_tokens & r_tokens) / union) if union else 0.0
        path_bonus = 0.25 if (cand_paths and rule.paths and (cand_paths & rule.paths)) else 0.0
        score = jaccard + path_bonus
        if score > 0:
            scored.append((score, rule.rule_id, rule))
    if not scored:
        return list(sorted(rules, key=lambda r: r.rule_id)[:k])
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in scored[:k]]


def _parse_single_verdict(item: Any) -> NliVerdict:
    if isinstance(item, NliVerdict):
        rel = str(item.relation or "").strip().lower()
        conf = float(item.confidence)
        if rel not in _VALID_RELATIONS or not (0.0 <= conf <= 1.0) or not item.conflicting_rule_id:
            raise ValueError("Invalid NliVerdict fields.")
        return NliVerdict(relation=rel, confidence=conf, rationale=str(item.rationale or ""), conflicting_rule_id=str(item.conflicting_rule_id))
    if not isinstance(item, dict):
        raise ValueError("NLI verdict entry must be an object.")
    raw_rel = item.get("relation")
    raw_conf = item.get("confidence")
    raw_rid = item.get("rule_id") or item.get("conflicting_rule_id")
    if not isinstance(raw_rel, str) or raw_rel.strip().lower() not in _VALID_RELATIONS:
        raise ValueError(f"Invalid NLI relation: {raw_rel!r}.")
    if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)) or not (0.0 <= float(raw_conf) <= 1.0):
        raise ValueError(f"Invalid NLI confidence: {raw_conf!r}.")
    if not isinstance(raw_rid, str) or not raw_rid.strip():
        raise ValueError("Missing rule_id in NLI verdict.")
    return NliVerdict(
        relation=raw_rel.strip().lower(),
        confidence=float(raw_conf),
        rationale=str(item.get("rationale") or ""),
        conflicting_rule_id=raw_rid.strip(),
    )


def _validate_verdict_coverage(verdicts: Sequence[NliVerdict], selected: Sequence[CorpusRuleRef]) -> None:
    expected = {r.rule_id for r in selected}
    seen = {str(v.conflicting_rule_id or "") for v in verdicts}
    if not seen.issubset(expected):
        raise ValueError("NLI verdict referenced an unknown rule_id.")
    if expected - seen:
        raise ValueError("NLI response did not cover all selected rules.")


def _run_coro_sync(coro: Any, timeout_seconds: float = 30.0) -> Any:
    """Execute ``coro`` synchronously with bounded timeout, safe inside a running event loop."""
    import contextvars
    from concurrent.futures import ThreadPoolExecutor

    async def _bounded() -> Any:
        return await asyncio.wait_for(coro, timeout=timeout_seconds)

    handed_off = False
    try:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            handed_off = True
            return asyncio.run(_bounded())
        if loop.is_running():
            ctx = contextvars.copy_context()
            pool = ThreadPoolExecutor(max_workers=1)
            try:
                future = pool.submit(ctx.run, asyncio.run, _bounded())
                handed_off = True
                return future.result(timeout=timeout_seconds + 2.0)
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
        handed_off = True
        return loop.run_until_complete(_bounded())
    except BaseException:
        if not handed_off and hasattr(coro, "close"):
            coro.close()
        raise


def build_workspace_nli_callable(workspace_id: Any) -> Optional[Callable[..., Any]]:
    """Build a workspace-scoped LLM NLI callable using ``LLMManager``, or ``None`` if unconfigured."""
    if workspace_id is None:
        return None
    try:
        from core.llm.manager import LLMManager, get_provider_and_model_from_settings

        provider, model = get_provider_and_model_from_settings()
        if not provider:
            return None
        manager = LLMManager(
            provider=provider,
            model=model,
            workspace_id=workspace_id,
            request_type="pdlc_compound_nli",
        )
    except (ImportError, RuntimeError, ValueError, TypeError, AttributeError):
        return None

    def _call(*, candidate_title: str, candidate_statement: str, rules: Sequence[Dict[str, str]]) -> Any:
        prompt = (
            "Classify each rule against the candidate learning as strict JSON array of "
            "{rule_id, relation (entails|contradicts|neutral), confidence (0..1), rationale}. "
            f"Candidate title: {candidate_title}\nCandidate: {candidate_statement}\n"
            f"Rules: {json.dumps(list(rules), ensure_ascii=True)}"
        )
        coro = manager.generate_response(messages=[{"role": "user", "content": prompt}])
        raw_resp = _run_coro_sync(coro)
        raw_content = raw_resp.get("content") if isinstance(raw_resp, Mapping) else getattr(raw_resp, "content", raw_resp)
        text = str(raw_content or "").strip()
        start, end = text.find("["), text.rfind("]")
        if start < 0 or end <= start:
            raise ValueError("NLI LLM response did not contain a JSON array.")
        return json.loads(text[start : end + 1])

    return _call


class WorkspaceLlmNliEvaluator:
    """Concrete Stage B2 NLI adapter backed by an optional workspace LLM callable."""

    def __init__(self, llm_call: Optional[Any] = None) -> None:
        self._llm_call = llm_call

    @property
    def is_available(self) -> bool:
        return callable(self._llm_call)

    def evaluate(
        self,
        *,
        candidate_statement: str,
        candidate_title: str,
        rules: Sequence[CorpusRuleRef],
    ) -> Sequence[NliVerdict]:
        if not callable(self._llm_call):
            raise RuntimeError("No workspace LLM NLI evaluator is configured.")
        raw = self._llm_call(
            candidate_title=candidate_title,
            candidate_statement=candidate_statement,
            rules=[{"rule_id": r.rule_id, "source_path": r.source_path, "text": r.text} for r in rules],
        )
        if not isinstance(raw, list):
            raise ValueError("NLI evaluator must return a list of verdicts.")
        verdicts = [_parse_single_verdict(item) for item in raw]
        _validate_verdict_coverage(verdicts, rules)
        return verdicts


def _fence_for_nli(title: str, statement: str, rules: Sequence[CorpusRuleRef]) -> Tuple[str, str, List[CorpusRuleRef]]:
    fenced_title = fence_external_tool_output(
        redact_secrets(title),
        source="compound_candidate_title",
        tool_name="pdlc:compound_nli",
    )
    fenced_cand = fence_external_tool_output(
        redact_secrets(statement),
        source="compound_candidate",
        tool_name="pdlc:compound_nli",
    )
    fenced_rules = [
        CorpusRuleRef(
            rule_id=r.rule_id,
            source_path=r.source_path,
            text=fence_external_tool_output(redact_secrets(r.text), source=r.source_path, tool_name="pdlc:compound_nli"),
            tokens=r.tokens,
            paths=r.paths,
        )
        for r in rules
    ]
    return fenced_title, fenced_cand, fenced_rules


def _serialize_verdicts(verdicts: Sequence[NliVerdict]) -> List[Dict[str, Any]]:
    return [
        {
            "relation": str(v.relation or "").strip().lower(),
            "confidence": round(max(0.0, min(1.0, float(v.confidence))), 4),
            "rationale": redact_secrets(str(v.rationale or ""))[:300],
            "conflicting_rule_id": v.conflicting_rule_id,
        }
        for v in verdicts
    ]


def _apply_verdicts(
    verdicts: Sequence[NliVerdict],
    selected: Sequence[CorpusRuleRef],
) -> Tuple[str, str, str, List[str], Optional[str], Dict[str, Any]]:
    serialized = _serialize_verdicts(verdicts)
    contradictions: List[str] = []
    entailed_id: Optional[str] = None
    rationale = ""
    fallback_ids = [r.rule_id for r in selected]
    for v in verdicts:
        rel = str(v.relation or "").strip().lower()
        rid = v.conflicting_rule_id or (fallback_ids[0] if fallback_ids else None)
        if rel == "contradicts" and rid and rid not in contradictions:
            contradictions.append(rid)
            rationale = rationale or redact_secrets(str(v.rationale or ""))[:300]
        elif rel == "entails" and float(v.confidence) >= _ENTAIL_CONFIDENCE_FLOOR and entailed_id is None:
            entailed_id = rid
            rationale = rationale or redact_secrets(str(v.rationale or ""))[:300]
    meta = {"status": "evaluated", "top_k_rule_ids": fallback_ids, "verdicts": serialized}
    if contradictions:
        return (
            DECISION_SUPERSEDE_REQUIRED,
            "contradiction_nli",
            rationale or f"Stage B2 NLI flagged contradiction against rule(s): {', '.join(contradictions)}.",
            contradictions,
            None,
            meta,
        )
    if entailed_id:
        return (
            DECISION_REJECT,
            "duplicate_entailed",
            rationale or f"Stage B2 NLI determined candidate is entailed by existing rule '{entailed_id}'.",
            [],
            entailed_id,
            meta,
        )
    return (
        DECISION_ACCEPT,
        "accepted_verified",
        "Passed Stage B1 deterministic checks and Stage B2 semantic NLI (neutral).",
        [],
        None,
        meta,
    )


def run_stage_b2_nli(
    *,
    candidate_title: str,
    candidate_statement: str,
    touched_paths: Sequence[str],
    rules: Sequence[CorpusRuleRef],
    nli_evaluator: Optional[NliEvaluator] = None,
    require_nli: bool = False,
    nli_enabled: Optional[bool] = None,
    top_k: Optional[int] = None,
) -> Tuple[str, str, str, List[str], Optional[str], Dict[str, Any]]:
    """Run optional Stage B2 semantic NLI pass on a Stage B1 ``ACCEPT`` survivor."""
    enabled = _default_nli_enabled() if nli_enabled is None else bool(nli_enabled)
    if not enabled and not require_nli:
        return (DECISION_ACCEPT, "accepted_verified", "Passed Stage B1; Stage B2 NLI disabled.", [], None, {"status": "skipped", "reason": "disabled"})
    if isinstance(nli_evaluator, WorkspaceLlmNliEvaluator) and not nli_evaluator.is_available:
        nli_evaluator = None
    if nli_evaluator is None:
        if require_nli:
            return (
                DECISION_HOLD_FOR_HUMAN,
                "nli_unavailable",
                "Stage B2 semantic NLI is required by policy but no evaluator is available.",
                [],
                None,
                {"status": "unavailable", "require_nli": True},
            )
        return (DECISION_ACCEPT, "accepted_verified", "Passed Stage B1; Stage B2 NLI evaluator not configured.", [], None, {"status": "skipped", "reason": "no_evaluator"})
    selected = select_top_k_rules(candidate_statement, rules, touched_paths=touched_paths, top_k=top_k)
    if not selected:
        return (DECISION_ACCEPT, "accepted_verified", "Passed Stage B1; no similar active rules for Stage B2 NLI.", [], None, {"status": "skipped", "reason": "no_similar_rules"})
    fenced_title, fenced_cand, fenced_rules = _fence_for_nli(candidate_title, candidate_statement, selected)
    try:
        verdicts = list(nli_evaluator.evaluate(candidate_statement=fenced_cand, candidate_title=fenced_title, rules=fenced_rules))
        _validate_verdict_coverage(verdicts, selected)
    except (ValueError, TypeError, KeyError) as exc:
        meta = {"status": "invalid_response", "error": str(exc)[:200], "top_k_rule_ids": [r.rule_id for r in selected]}
        if require_nli:
            return (DECISION_HOLD_FOR_HUMAN, "nli_invalid_response", "Stage B2 NLI returned invalid/incomplete output; holding for human.", [], None, meta)
        return (DECISION_ACCEPT, "accepted_verified", "Passed Stage B1; Stage B2 NLI returned invalid output and degraded safely.", [], None, meta)
    except (RuntimeError, TimeoutError, OSError) as exc:
        meta = {"status": "error", "error": str(exc)[:200], "top_k_rule_ids": [r.rule_id for r in selected]}
        if require_nli:
            return (DECISION_HOLD_FOR_HUMAN, "nli_error", "Stage B2 NLI failed while require_nli=True; holding for human.", [], None, meta)
        return (DECISION_ACCEPT, "accepted_verified", "Passed Stage B1; Stage B2 NLI errored and degraded safely.", [], None, meta)
    return _apply_verdicts(verdicts, selected)


__all__ = [
    "DECISION_ACCEPT",
    "DECISION_HOLD_FOR_HUMAN",
    "DECISION_REJECT",
    "DECISION_SUPERSEDE_REQUIRED",
    "CorpusRuleRef",
    "NliEvaluator",
    "NliVerdict",
    "WorkspaceLlmNliEvaluator",
    "build_workspace_nli_callable",
    "run_stage_b2_nli",
    "select_top_k_rules",
    "tokenize_rule_text",
]
