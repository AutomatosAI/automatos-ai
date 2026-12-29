"""PRD-325 Wave 1: Progressive-Disclosure Context Packet Compiler (``context_packet@1``).

Five strict priority tiers (evicted strictly lowest priority first):
  1. ``spec_slice``              (highest priority)
  2. ``touched_files``
  3. ``neighbors_1hop``          (capped at ``max_neighbors_share=0.35``, ``max_neighbor_tokens=350``)
  4. ``path_matched_standards``  (loaded strictly via ``BaseRefFileProvider`` at protected base ref)
  5. ``compound_learnings``      (lowest priority; evicted first)

Reuses ``core.context_guard`` (``cl100k_base``), ``services.pdlc.app_check.redact_secrets``,
``modules.tools.untrusted_output.fence_external_tool_output``, and ``TokenBudgetManager``
hard-ceiling mode. Guarantees bit-for-bit deterministic ``packet_sha256``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from core.context_guard import TOKENIZER_ENCODING, count_tokens, get_tokenizer, truncate_to_token_budget
from modules.tools.untrusted_output import fence_external_tool_output
from services.pdlc.app_check import redact_secrets
from services.pdlc.base_ref_files import BaseRefFileProvider
from services.pdlc.context_graph import (
    DEFAULT_STANDARD_RULES,
    ParsedFileGraph,
    StandardRule,
    build_import_graph,
    build_symbol_slice,
    discover_1hop_neighbors,
    is_ignored_path,
    match_standards,
)

SCHEMA_VERSION = "context_packet@1"
DEFAULT_MAX_NEIGHBORS_SHARE = 0.35
DEFAULT_MAX_NEIGHBOR_TOKENS = 350
DEFAULT_MAX_NEIGHBORS = 12
DEFAULT_TOUCHED_SLICE_LINES = 120

TIER_SPEC_SLICE = "spec_slice"
TIER_TOUCHED_FILES = "touched_files"
TIER_NEIGHBORS_1HOP = "neighbors_1hop"
TIER_PATH_STANDARDS = "path_matched_standards"
TIER_COMPOUND_LEARNINGS = "compound_learnings"

TIER_ORDER: Tuple[str, ...] = (
    TIER_SPEC_SLICE,
    TIER_TOUCHED_FILES,
    TIER_NEIGHBORS_1HOP,
    TIER_PATH_STANDARDS,
    TIER_COMPOUND_LEARNINGS,
)
TIER_RANK: Mapping[str, int] = {name: idx for idx, name in enumerate(TIER_ORDER)}
EVICTION_ORDER: Tuple[str, ...] = tuple(reversed(TIER_ORDER))


def default_packet_budget() -> int:
    from config import config
    return int(getattr(config, "PDLC_CONTEXT_PACKET_DEFAULT_BUDGET", 12_000))


def _tokenizer_name() -> str:
    return TOKENIZER_ENCODING if get_tokenizer() is not None else "chars_div_4"


@dataclass(frozen=True)
class CompoundLearningRef:
    learning_id: str
    path_globs: Tuple[str, ...]
    tags: Tuple[str, ...]
    text: str
    score: float = 0.5


@dataclass(frozen=True)
class ContextItem:
    item_id: str
    tier: str
    path: str
    content: str
    score: float = 0.5
    reason: str = ""
    mode: str = "full"
    symbols: Tuple[str, ...] = ()
    fallback_content: Optional[str] = None
    fallback_mode: str = "signature_stub"
    redacted: bool = False


@dataclass(frozen=True)
class IncludedRecord:
    item_id: str
    tier: str
    path: str
    mode: str
    tokens: int
    original_tokens: int
    score: float
    reason: str
    symbols: Tuple[str, ...]


@dataclass(frozen=True)
class TruncatedRecord:
    item_id: str
    tier: str
    path: str
    original_tokens: int
    kept_tokens: int
    reason: str


@dataclass(frozen=True)
class ExcludedRecord:
    item_id: str
    tier: str
    path: str
    original_tokens: int
    reason: str


@dataclass(frozen=True)
class ContextManifest:
    schema_version: str
    task_id: str
    git_ref: Optional[str]
    token_budget: int
    tokenizer: str
    total_tokens: int
    packet_sha256: str
    budget_by_tier: Dict[str, int]
    included: List[IncludedRecord]
    truncated: List[TruncatedRecord]
    excluded: List[ExcludedRecord]
    mechanical_fanout_refs: List[Dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ContextPacket:
    rendered: str
    fenced_rendered: str
    manifest: ContextManifest
    items: List[ContextItem]

    def to_dict(self) -> Dict[str, object]:
        return {
            "manifest": self.manifest.to_dict(),
            "rendered": self.rendered,
            "fenced_rendered": self.fenced_rendered,
        }


def _render_packet(items: Sequence[ContextItem]) -> str:
    ordered = sorted(items, key=lambda x: (TIER_RANK[x.tier], -x.score, x.path, x.item_id))
    parts = [f"=== [{it.tier}] {it.path} (mode={it.mode}) ===\n{it.content}\n" for it in ordered]
    return "\n".join(parts).strip()


def _dedup_and_redact(
    candidates: Sequence[ContextItem],
    ignore_globs: Sequence[str],
    redact: bool,
) -> Tuple[List[ContextItem], Dict[str, int], List[ExcludedRecord]]:
    deduped: Dict[Tuple[str, str], ContextItem] = {}
    orig_tokens: Dict[str, int] = {}
    excluded: List[ExcludedRecord] = []
    sorted_input = sorted(candidates, key=lambda c: (TIER_RANK.get(c.tier, 99), -c.score, c.path, c.item_id))
    for item in sorted_input:
        if item.tier not in TIER_RANK:
            excluded.append(ExcludedRecord(item.item_id, item.tier, item.path, count_tokens(item.content), "unknown_tier"))
            continue
        if item.tier in (TIER_TOUCHED_FILES, TIER_NEIGHBORS_1HOP) and is_ignored_path(item.path, ignore_globs):
            excluded.append(ExcludedRecord(item.item_id, item.tier, item.path, count_tokens(item.content), "ignored_pattern"))
            continue
        key = (item.tier, item.path)
        if key in deduped:
            excluded.append(ExcludedRecord(item.item_id, item.tier, item.path, count_tokens(item.content), "duplicate"))
            continue
        content = redact_secrets(item.content) if redact and not item.redacted else item.content
        fallback = (
            redact_secrets(item.fallback_content)
            if item.fallback_content is not None and redact and not item.redacted
            else item.fallback_content
        )
        cleaned = ContextItem(
            item_id=item.item_id, tier=item.tier, path=item.path, content=content,
            score=item.score, reason=item.reason, mode=item.mode, symbols=item.symbols,
            fallback_content=fallback, fallback_mode=item.fallback_mode, redacted=True if redact else item.redacted,
        )
        deduped[key] = cleaned
        orig_tokens[cleaned.item_id] = count_tokens(cleaned.content)
    return list(deduped.values()), orig_tokens, excluded


def _compress_tier_fallbacks(
    active: List[ContextItem],
    tier: str,
    budget: int,
    orig_tokens: Mapping[str, int],
    truncated: List[TruncatedRecord],
) -> List[ContextItem]:
    items = sorted([it for it in active if it.tier == tier], key=lambda x: (x.score, x.path, x.item_id))
    for it in items:
        if count_tokens(_render_packet(active)) <= budget:
            break
        if it.fallback_content is None:
            continue
        before, after = count_tokens(it.content), count_tokens(it.fallback_content)
        if after >= before:
            continue
        downgraded = ContextItem(
            item_id=it.item_id, tier=it.tier, path=it.path, content=it.fallback_content,
            score=it.score, reason=it.reason, mode=it.fallback_mode, symbols=it.symbols,
            fallback_content=None, redacted=it.redacted,
        )
        active = [downgraded if x.item_id == it.item_id else x for x in active]
        truncated.append(
            TruncatedRecord(it.item_id, it.tier, it.path, orig_tokens[it.item_id], after, f"compressed_to_{it.fallback_mode}")
        )
    return active


def _evict_or_trim_tier(
    active: List[ContextItem],
    tier: str,
    budget: int,
    orig_tokens: Mapping[str, int],
    truncated: List[TruncatedRecord],
    excluded: List[ExcludedRecord],
) -> List[ContextItem]:
    if tier in (TIER_COMPOUND_LEARNINGS, TIER_PATH_STANDARDS, TIER_NEIGHBORS_1HOP):
        for it in sorted([x for x in active if x.tier == tier], key=lambda x: (x.score, x.path, x.item_id)):
            if count_tokens(_render_packet(active)) <= budget:
                break
            active = [x for x in active if x.item_id != it.item_id]
            excluded.append(ExcludedRecord(it.item_id, it.tier, it.path, orig_tokens[it.item_id], f"evicted_budget_tier:{tier}"))
        return active
    for it in sorted([x for x in active if x.tier == tier], key=lambda x: (x.score, -count_tokens(x.content), x.path, x.item_id)):
        cur_total = count_tokens(_render_packet(active))
        if cur_total <= budget:
            break
        target = max(0, count_tokens(it.content) - (cur_total - budget) - 2)
        if target >= 16:
            clipped = truncate_to_token_budget(it.content, target)
            kept = count_tokens(clipped)
            updated = ContextItem(
                item_id=it.item_id, tier=it.tier, path=it.path, content=clipped,
                score=it.score, reason=it.reason, mode="section" if it.mode == "full" else it.mode,
                symbols=it.symbols, fallback_content=None, redacted=it.redacted,
            )
            active = [updated if x.item_id == it.item_id else x for x in active]
            truncated.append(TruncatedRecord(it.item_id, it.tier, it.path, orig_tokens[it.item_id], kept, f"token_boundary_truncate:{tier}"))
        else:
            active = [x for x in active if x.item_id != it.item_id]
            excluded.append(ExcludedRecord(it.item_id, it.tier, it.path, orig_tokens[it.item_id], f"evicted_budget_tier:{tier}"))
    return active


def _hard_ceiling_loop(
    active: List[ContextItem],
    budget: int,
    orig_tokens: Mapping[str, int],
    truncated: List[TruncatedRecord],
    excluded: List[ExcludedRecord],
) -> List[ContextItem]:
    while active and count_tokens(_render_packet(active)) > budget:
        cur = count_tokens(_render_packet(active))
        victim = max(active, key=lambda x: (TIER_RANK[x.tier], -x.score, x.path, x.item_id))
        target = max(0, count_tokens(victim.content) - (cur - budget) - 4)
        if target >= 8:
            clipped = truncate_to_token_budget(victim.content, target, suffix="")
            kept = count_tokens(clipped)
            if kept < count_tokens(victim.content):
                updated = ContextItem(
                    item_id=victim.item_id, tier=victim.tier, path=victim.path, content=clipped,
                    score=victim.score, reason=victim.reason, mode="section",
                    symbols=victim.symbols, fallback_content=None, redacted=victim.redacted,
                )
                active = [updated if x.item_id == victim.item_id else x for x in active]
                truncated.append(TruncatedRecord(victim.item_id, victim.tier, victim.path, orig_tokens[victim.item_id], kept, "hard_ceiling_trim"))
                continue
        active = [x for x in active if x.item_id != victim.item_id]
        excluded.append(ExcludedRecord(victim.item_id, victim.tier, victim.path, orig_tokens[victim.item_id], "evicted_hard_ceiling"))
    return active


def _apply_budget_policy(
    active: List[ContextItem],
    budget: int,
    orig_tokens: Mapping[str, int],
    truncated: List[TruncatedRecord],
    excluded: List[ExcludedRecord],
) -> List[ContextItem]:
    if budget == 0:
        for it in sorted(active, key=lambda x: (TIER_RANK[x.tier], -x.score, x.path, x.item_id)):
            excluded.append(ExcludedRecord(it.item_id, it.tier, it.path, orig_tokens[it.item_id], "evicted_budget"))
        return []
    if count_tokens(_render_packet(active)) > budget:
        active = _compress_tier_fallbacks(active, TIER_NEIGHBORS_1HOP, budget, orig_tokens, truncated)
    for tier in EVICTION_ORDER:
        if count_tokens(_render_packet(active)) <= budget:
            break
        if tier in (TIER_NEIGHBORS_1HOP, TIER_TOUCHED_FILES):
            active = _compress_tier_fallbacks(active, tier, budget, orig_tokens, truncated)
        active = _evict_or_trim_tier(active, tier, budget, orig_tokens, truncated, excluded)
    return _hard_ceiling_loop(active, budget, orig_tokens, truncated, excluded)


def compile_context_packet(
    *,
    task_id: str,
    candidates: Sequence[ContextItem],
    token_budget: Optional[int] = None,
    git_ref: Optional[str] = None,
    ignore_globs: Sequence[str] = (),
    mechanical_fanout_refs: Sequence[Dict[str, object]] = (),
    redact: bool = True,
) -> ContextPacket:
    """Compile candidate items into a deterministic, hard-budgeted, redacted ``ContextPacket``."""
    budget = max(0, int(default_packet_budget() if token_budget is None else token_budget))
    active, orig_tokens, excluded = _dedup_and_redact(candidates, ignore_globs, redact)
    truncated: List[TruncatedRecord] = []
    active = _apply_budget_policy(active, budget, orig_tokens, truncated, excluded)
    active.sort(key=lambda x: (TIER_RANK[x.tier], -x.score, x.path, x.item_id))
    rendered = _render_packet(active)
    budget_by_tier: Dict[str, int] = {t: 0 for t in TIER_ORDER}
    included_records: List[IncludedRecord] = []
    for it in active:
        tok = count_tokens(it.content)
        budget_by_tier[it.tier] += tok
        included_records.append(IncludedRecord(it.item_id, it.tier, it.path, it.mode, tok, orig_tokens[it.item_id], it.score, it.reason, it.symbols))
    excluded.sort(key=lambda e: (TIER_RANK.get(e.tier, 99), e.path, e.item_id))
    truncated.sort(key=lambda t: (TIER_RANK.get(t.tier, 99), t.path, t.item_id))
    sha = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
    fenced = fence_external_tool_output(rendered, source=f"context_packet:{git_ref or 'unknown'}", tool_name="pdlc:context_packet") if rendered else ""
    manifest = ContextManifest(
        schema_version=SCHEMA_VERSION, task_id=task_id, git_ref=git_ref,
        token_budget=budget, tokenizer=_tokenizer_name(), total_tokens=count_tokens(rendered) if rendered else 0,
        packet_sha256=sha, budget_by_tier=budget_by_tier,
        included=included_records, truncated=truncated, excluded=excluded,
        mechanical_fanout_refs=list(mechanical_fanout_refs),
    )
    return ContextPacket(rendered=rendered, fenced_rendered=fenced, manifest=manifest, items=active)


def _cap_neighbor_body(body: str, max_neighbor_tokens: int) -> Tuple[str, int]:
    if max_neighbor_tokens > 0 and count_tokens(body) > max_neighbor_tokens:
        body = truncate_to_token_budget(body, max_neighbor_tokens, suffix="")
    return body, count_tokens(body)


def _append_fanout_manifest(
    items: List[ContextItem],
    fanout_refs: Sequence[Dict[str, object]],
    *,
    used: int,
    share_cap: int,
    max_neighbor_tokens: int,
) -> None:
    if not fanout_refs:
        return
    ref_lines = [f"- `{r['path']}` ({r['reason']})" for r in fanout_refs[:40]]
    manifest_text = f"# Compact mechanical fan-out references ({len(fanout_refs)} additional file(s))\n" + "\n".join(ref_lines)
    manifest_text, mtok = _cap_neighbor_body(manifest_text, max_neighbor_tokens)
    if share_cap <= 0 or used + mtok <= share_cap:
        items.append(
            ContextItem(
                item_id="neighbor:__mechanical_fanout_manifest__", tier=TIER_NEIGHBORS_1HOP,
                path="__mechanical_fanout_manifest__", content=manifest_text,
                score=0.05, reason=f"mechanical_fanout:{len(fanout_refs)}", mode="reference_list",
            )
        )


def _build_neighbor_candidates(
    provider: BaseRefFileProvider,
    neighbors: Sequence[Tuple[str, float, str]],
    parsed_map: Mapping[str, ParsedFileGraph],
    *,
    token_budget: int,
    max_neighbors: int,
    max_neighbors_share: float,
    max_neighbor_tokens: int,
) -> Tuple[List[ContextItem], List[Dict[str, object]]]:
    items: List[ContextItem] = []
    fanout_refs: List[Dict[str, object]] = []
    share_cap = int(token_budget * max_neighbors_share)
    used = 0
    for rank_idx, (npath, nscore, nreason) in enumerate(neighbors):
        parsed = parsed_map.get(npath)
        syms = list(parsed.defined_symbols[:5]) if parsed else []
        if rank_idx >= max_neighbors:
            fanout_refs.append({"path": npath, "reason": nreason, "symbols": syms})
            continue
        if provider.read_text(npath) is None:
            continue
        raw_body = parsed.stub if parsed is not None else f"# {npath} ({nreason})"
        body, btok = _cap_neighbor_body(raw_body, max_neighbor_tokens)
        if share_cap > 0 and used + btok > share_cap:
            header = f"# {npath} ({nreason})\n# symbols: {', '.join(parsed.defined_symbols[:8]) if parsed else 'n/a'}"
            body, btok = _cap_neighbor_body(header, max_neighbor_tokens)
            if used + btok > share_cap:
                fanout_refs.append({"path": npath, "reason": nreason, "symbols": syms})
                continue
        used += btok
        items.append(ContextItem(
            item_id=f"neighbor:{npath}", tier=TIER_NEIGHBORS_1HOP, path=npath, content=body,
            score=round(max(0.05, min(0.99, nscore)), 4), reason=nreason,
            mode="signature_stub", symbols=parsed.defined_symbols[:15] if parsed else (),
        ))
    _append_fanout_manifest(items, fanout_refs, used=used, share_cap=share_cap, max_neighbor_tokens=max_neighbor_tokens)
    return items, fanout_refs


def _collect_touched_items(
    provider: BaseRefFileProvider,
    touched_files: Sequence[str],
    parsed_map: Mapping[str, ParsedFileGraph],
    focus_terms: Sequence[str],
    max_lines: int,
) -> List[ContextItem]:
    items: List[ContextItem] = []
    for idx, tf in enumerate(touched_files):
        raw = provider.read_text(tf)
        if raw is None:
            continue
        parsed = parsed_map.get(tf)
        use_full = len(raw.splitlines()) <= max_lines or not focus_terms
        body = raw if use_full else build_symbol_slice(tf, raw, focus_terms, max_lines=max_lines)
        fallback = parsed.stub if parsed else truncate_to_token_budget(raw, 250, suffix="")
        items.append(ContextItem(
            item_id=f"touched:{tf}", tier=TIER_TOUCHED_FILES, path=tf, content=body,
            score=round(1.0 - idx * 0.01, 4), reason="primary_target",
            mode="full" if use_full else "symbol_slice",
            symbols=parsed.defined_symbols[:20] if parsed else (), fallback_content=fallback,
        ))
    return items


def _collect_learning_items(
    touched_files: Sequence[str],
    compound_learnings: Sequence[CompoundLearningRef],
) -> List[ContextItem]:
    items: List[ContextItem] = []
    for cl in compound_learnings:
        if any(fnmatch.fnmatch(f, g) or fnmatch.fnmatch(PurePosixPath(f).name, g) for f in touched_files for g in cl.path_globs):
            items.append(ContextItem(
                item_id=f"learning:{cl.learning_id}", tier=TIER_COMPOUND_LEARNINGS,
                path=f"learnings/{cl.learning_id}", content=cl.text.strip(),
                score=cl.score, reason=f"tags:{','.join(cl.tags)}", mode="section",
            ))
    return items


def build_packet_from_provider(
    *,
    task_id: str,
    base_ref_provider: BaseRefFileProvider,
    spec_text: str,
    touched_files: Sequence[str],
    token_budget: Optional[int] = None,
    graph_scope_prefixes: Sequence[str] = (),
    focus_terms: Sequence[str] = (),
    standard_rules: Sequence[StandardRule] = DEFAULT_STANDARD_RULES,
    compound_learnings: Sequence[CompoundLearningRef] = (),
    max_neighbors: int = DEFAULT_MAX_NEIGHBORS,
    max_neighbors_share: float = DEFAULT_MAX_NEIGHBORS_SHARE,
    max_neighbor_tokens: int = DEFAULT_MAX_NEIGHBOR_TOKENS,
    touched_slice_max_lines: int = DEFAULT_TOUCHED_SLICE_LINES,
    spec_source_label: str = "task:spec",
) -> ContextPacket:
    """Gather all 5 tiers strictly via ``base_ref_provider`` (protected base ref) and compile."""
    budget = max(0, int(default_packet_budget() if token_budget is None else token_budget))
    candidates: List[ContextItem] = [
        ContextItem(item_id=f"spec:{task_id}", tier=TIER_SPEC_SLICE, path=spec_source_label,
                    content=spec_text.strip(), score=1.0, reason="task_spec_slice", mode="section"),
    ]
    scope_files = [f for f in base_ref_provider.list_files(graph_scope_prefixes) if not is_ignored_path(f)]
    scope_files.extend(tf for tf in touched_files if tf not in scope_files and base_ref_provider.exists(tf))
    graph, parsed_map = build_import_graph(base_ref_provider, scope_files)
    candidates.extend(_collect_touched_items(base_ref_provider, touched_files, parsed_map, focus_terms, touched_slice_max_lines))
    neighbors = discover_1hop_neighbors(graph, touched_files, focus_terms=focus_terms, provider=base_ref_provider, candidate_files=scope_files)
    neighbor_items, fanout_refs = _build_neighbor_candidates(
        base_ref_provider, neighbors, parsed_map, token_budget=budget,
        max_neighbors=max_neighbors, max_neighbors_share=max_neighbors_share, max_neighbor_tokens=max_neighbor_tokens,
    )
    candidates.extend(neighbor_items)
    for rule, std_content, std_reason in match_standards(base_ref_provider, touched_files, standard_rules):
        candidates.append(ContextItem(
            item_id=f"standard:{rule.rule_id}", tier=TIER_PATH_STANDARDS,
            path=f"{rule.source_path}#{rule.rule_id}", content=std_content,
            score=round(0.4 + rule.priority_boost, 4), reason=std_reason, mode="section",
        ))
    candidates.extend(_collect_learning_items(touched_files, compound_learnings))
    return compile_context_packet(
        task_id=task_id, candidates=candidates, token_budget=budget,
        git_ref=base_ref_provider.ref, mechanical_fanout_refs=fanout_refs,
    )


def manifest_to_json(manifest: ContextManifest) -> str:
    return json.dumps(manifest.to_dict(), sort_keys=True, separators=(",", ":"))


__all__ = [
    "DEFAULT_MAX_NEIGHBORS",
    "DEFAULT_MAX_NEIGHBORS_SHARE",
    "DEFAULT_MAX_NEIGHBOR_TOKENS",
    "SCHEMA_VERSION",
    "TIER_COMPOUND_LEARNINGS",
    "TIER_NEIGHBORS_1HOP",
    "TIER_ORDER",
    "TIER_PATH_STANDARDS",
    "TIER_RANK",
    "TIER_SPEC_SLICE",
    "TIER_TOUCHED_FILES",
    "CompoundLearningRef",
    "ContextItem",
    "ContextManifest",
    "ContextPacket",
    "ExcludedRecord",
    "IncludedRecord",
    "TruncatedRecord",
    "build_packet_from_provider",
    "compile_context_packet",
    "default_packet_budget",
    "manifest_to_json",
]
