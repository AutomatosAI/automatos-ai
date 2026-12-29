"""
Token budget manager — priority-based section trimming.

Manages token allocation across sections. When rendered sections exceed
the available budget, the manager trims lowest-priority sections first
(highest priority number = lowest importance = trimmed first).

Priority 1-2 sections are NEVER dropped, even if over budget.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict, dataclass, field
from typing import Optional

from core.context_guard import count_tokens, truncate_to_token_budget
from modules.context.modes import ContextMode

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TokenBudget:
    """Token budget constraints for a context build.

    ``available_for_sections`` is computed as
    ``total - reserved_for_response - reserved_for_messages - reserved_for_fit``.

    ``reserved_for_fit`` (PRD-285 §5.5 rule 3) is what a small window sets aside besides the answer
    and the conversation: the tool definitions, the margin and the prompt's joins and closing rule
    (``modules.context.window_fit``). 0 everywhere else.
    """

    total: int
    reserved_for_response: int
    reserved_for_messages: int
    reserved_for_fit: int = 0

    @property
    def available_for_sections(self) -> int:
        return self.total - self.reserved_for_response - self.reserved_for_messages - self.reserved_for_fit


@dataclass(frozen=True)
class RenderedSection:
    """A section after rendering, before budget allocation."""

    name: str
    priority: int
    content: str
    token_estimate: int
    max_tokens: Optional[int] = None
    render_ms: float = 0.0  # wall time of the section's render(); copies made after it keep 0.0


@dataclass(frozen=True)
class ContextManifest:
    """Structured audit manifest emitted when ``hard_ceiling=True`` allocation runs (PRD-325)."""

    schema_version: str
    token_budget: int
    total_tokens: int
    packet_sha256: str
    included: list[dict[str, object]] = field(default_factory=list)
    truncated: list[dict[str, object]] = field(default_factory=list)
    excluded: list[dict[str, object]] = field(default_factory=list)
    budget_by_tier: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class TokenBudgetManager:
    """Manages token allocation across rendered sections.

    Algorithm:
        1. Apply each section's ``max_tokens`` cap via truncation.
        2. If total still exceeds budget, drop sections from highest
           priority number (lowest importance) first.
        3. Priority 1-2 sections are NEVER dropped.
        4. Log warnings for every trim/drop.

    Returns ``(included_sections, trimmed_section_names)``.
    """

    def allocate(
        self,
        sections: list[RenderedSection],
        budget: TokenBudget,
        *,
        hard_ceiling: bool = False,
    ) -> tuple[list[RenderedSection], list[str]]:
        """Allocate budget across *sections*, trimming as needed.

        When ``hard_ceiling=True`` (opt-in, PRD-325), priority 1-2 sections may be
        token-boundary truncated or evicted so total tokens never exceed ``available``.
        Existing callers keep default ``hard_ceiling=False`` behavior unchanged.
        """
        included, trimmed, _ = self.allocate_with_manifest(sections, budget, hard_ceiling=hard_ceiling)
        return included, trimmed

    def _cap_sections(self, sections: list[RenderedSection]) -> list[RenderedSection]:
        capped: list[RenderedSection] = []
        for section in sections:
            if section.max_tokens is not None and section.token_estimate > section.max_tokens:
                truncated_content = truncate_to_token_budget(section.content, section.max_tokens, suffix="")
                new_estimate = count_tokens(truncated_content)
                logger.warning(
                    "[TokenBudgetManager] Capped section '%s' from %d to %d tokens (saved %d)",
                    section.name, section.token_estimate, new_estimate, section.token_estimate - new_estimate,
                )
                capped.append(
                    RenderedSection(
                        name=section.name, priority=section.priority, content=truncated_content,
                        token_estimate=new_estimate, max_tokens=section.max_tokens,
                    )
                )
            else:
                capped.append(section)
        return capped

    def _enforce_hard_ceiling(
        self,
        included: list[RenderedSection],
        available: int,
        trimmed_names: list[str],
        truncated_records: list[dict[str, object]],
        excluded_records: list[dict[str, object]],
    ) -> list[RenderedSection]:
        limit = max(0, available)
        total = sum(s.token_estimate for s in included)
        while included and total > limit:
            victim = max(included, key=lambda s: (s.priority, s.token_estimate))
            excess = total - limit
            target = max(0, victim.token_estimate - excess)
            if target >= 8:
                clipped = truncate_to_token_budget(victim.content, target, suffix="")
                kept = count_tokens(clipped)
                if kept < victim.token_estimate:
                    idx = included.index(victim)
                    included[idx] = RenderedSection(
                        name=victim.name, priority=victim.priority, content=clipped,
                        token_estimate=kept, max_tokens=victim.max_tokens,
                    )
                    trimmed_names.append(victim.name)
                    truncated_records.append({
                        "name": victim.name, "priority": victim.priority,
                        "original_tokens": victim.token_estimate, "kept_tokens": kept,
                        "reason": "hard_ceiling_trim",
                    })
                    total = sum(s.token_estimate for s in included)
                    continue
            included = [s for s in included if s is not victim]
            trimmed_names.append(victim.name)
            excluded_records.append({
                "name": victim.name, "priority": victim.priority,
                "original_tokens": victim.token_estimate, "reason": "evicted_hard_ceiling",
            })
            total = sum(s.token_estimate for s in included)
        return included

    def _drop_over_budget(
        self,
        capped: list[RenderedSection],
        available: int,
        trimmed_names: list[str],
        excluded_records: list[dict[str, object]],
    ) -> list[RenderedSection]:
        total_tokens = sum(s.token_estimate for s in capped)
        if total_tokens <= available:
            return capped
        dropped_names: set[str] = set()
        for section in sorted(capped, key=lambda s: s.priority, reverse=True):
            if total_tokens <= available:
                break
            if section.priority <= 2:
                continue
            dropped_names.add(section.name)
            trimmed_names.append(section.name)
            excluded_records.append({
                "name": section.name, "priority": section.priority,
                "original_tokens": section.token_estimate, "reason": "evicted_budget",
            })
            total_tokens -= section.token_estimate
            logger.warning(
                "[TokenBudgetManager] Dropped section '%s' (priority %d, %d tokens) — over budget",
                section.name, section.priority, section.token_estimate,
            )
        return [s for s in capped if s.name not in dropped_names]

    def _build_manifest(
        self,
        included: list[RenderedSection],
        available: int,
        truncated_records: list[dict[str, object]],
        excluded_records: list[dict[str, object]],
    ) -> ContextManifest:
        budget_by_tier: dict[str, int] = {}
        inc_records: list[dict[str, object]] = []
        for s in included:
            key = f"p{s.priority}"
            budget_by_tier[key] = budget_by_tier.get(key, 0) + s.token_estimate
            inc_records.append({"name": s.name, "priority": s.priority, "tokens": s.token_estimate})
        digest = hashlib.sha256("\n".join(s.content for s in included).encode("utf-8")).hexdigest()
        return ContextManifest(
            schema_version="context_budget@1",
            token_budget=max(0, available),
            total_tokens=sum(s.token_estimate for s in included),
            packet_sha256=digest,
            included=inc_records,
            truncated=truncated_records,
            excluded=excluded_records,
            budget_by_tier=budget_by_tier,
        )

    def allocate_with_manifest(
        self,
        sections: list[RenderedSection],
        budget: TokenBudget,
        *,
        hard_ceiling: bool = False,
    ) -> tuple[list[RenderedSection], list[str], ContextManifest]:
        """Allocate sections and return ``(included, trimmed_names, manifest)``."""
        available = budget.available_for_sections
        trimmed_names: list[str] = []
        truncated_records: list[dict[str, object]] = []
        excluded_records: list[dict[str, object]] = []
        capped = self._cap_sections(sections)
        included = self._drop_over_budget(capped, available, trimmed_names, excluded_records)
        if hard_ceiling and sum(s.token_estimate for s in included) > available:
            included = self._enforce_hard_ceiling(included, available, trimmed_names, truncated_records, excluded_records)
        elif sum(s.token_estimate for s in included) > available:
            logger.warning(
                "[TokenBudgetManager] Still over budget after trimming (%d/%d tokens). Only priority 1-2 sections remain.",
                sum(s.token_estimate for s in included), available,
            )
        return included, trimmed_names, self._build_manifest(included, available, truncated_records, excluded_records)


# ---------------------------------------------------------------------------
# Default budgets per mode (from PRD §6.1)
# ---------------------------------------------------------------------------

DEFAULT_BUDGETS: dict[ContextMode, TokenBudget] = {
    ContextMode.CHATBOT: TokenBudget(
        total=128_000,
        reserved_for_response=4_096,
        reserved_for_messages=60_000,
    ),
    ContextMode.TASK_EXECUTION: TokenBudget(
        total=128_000,
        reserved_for_response=4_096,
        reserved_for_messages=20_000,
    ),
    ContextMode.HEARTBEAT_ORCHESTRATOR: TokenBudget(
        total=128_000,
        reserved_for_response=2_048,
        reserved_for_messages=0,
    ),
    ContextMode.HEARTBEAT_AGENT: TokenBudget(
        total=128_000,
        reserved_for_response=4_096,
        reserved_for_messages=0,
    ),
    ContextMode.RECIPE: TokenBudget(
        total=128_000,
        reserved_for_response=4_096,
        reserved_for_messages=10_000,
    ),
    ContextMode.NL2SQL: TokenBudget(
        total=128_000,
        reserved_for_response=2_048,
        reserved_for_messages=2_000,
    ),
    # Router and orchestrator stages use generous defaults.
    ContextMode.ROUTER: TokenBudget(
        total=128_000,
        reserved_for_response=4_096,
        reserved_for_messages=0,
    ),
    ContextMode.ORCHESTRATOR_STAGE: TokenBudget(
        total=128_000,
        reserved_for_response=4_096,
        reserved_for_messages=0,
    ),
    # Planning pack (PRD-164 S1): the pack rides inside another prompt, so the
    # whole budget is section space — no response/message reservations. Callers
    # on hot paths (AutoBrain) pass a tighter max_tokens to
    # build_planning_context.
    ContextMode.PLANNING: TokenBudget(
        total=12_000,
        reserved_for_response=0,
        reserved_for_messages=0,
    ),
    # Check-in (PRD-268 K9): 12,000 tokens of context and at most 800 output tokens a
    # call. No messages: the runner builds its own turn.
    ContextMode.CHECK_IN: TokenBudget(
        total=12_000,
        reserved_for_response=800,
        reserved_for_messages=0,
    ),
    # Lean turns: a conversation like CHATBOT's; what is lean is the sections, not the window.
    ContextMode.LEAN: TokenBudget(
        total=128_000,
        reserved_for_response=4_096,
        reserved_for_messages=60_000,
    ),
}
