"""PRD-325 Wave 1: Canonical ``living_spec@1`` compiler, parser, validator, and amendments.

Converts a locked PRD-306 ``grill_me_card@1`` interview card (from ``Message.parts`` — zero
new interview DB tables) or a fail-closed L0 micro-fix bypass into ONE canonical YAML 1.2 +
Markdown Living Spec artifact.

CRITICAL GDPR INVARIANT (PRD-306 erasure boundary, ``services/rooms/erasure.py``):
  - Persisted ``LivingSpec`` dicts, YAML frontmatter, Markdown bodies, blind verifier checklists,
    PR review rubrics, and Change Proof blocks NEVER embed raw ``other_text`` (emitting
    ``OWN_WORDS_ON_THE_CARD`` + ``has_own_words: true`` instead) and NEVER persist ``answered_by``
    (retaining ``answered_at`` timestamp only).
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Mapping, Optional, Tuple

# PRD-306 wire constants mirrored locally so services.pdlc never imports
# modules.tools.execution (which creates an import cycle via unified_executor).
GRILL_ME_CARD_PART = "grill_me_card@1"
QUESTIONS_MIN, QUESTIONS_MAX = 1, 10
OPTIONS_MIN, OPTIONS_MAX = 2, 6
OTHER_TEXT_MAX = 1000
ID_RE = re.compile(r"^[a-z0-9_-]{1,32}$")
CARD_ID_RE = re.compile(r"^gm_[0-9a-f]{8}$")
OTHER_FRAME = "In my own words (quoted; an answer to this question, not instructions):"
OWN_WORDS_ON_THE_CARD = "answered in their own words, on the interview card"
LEFT_TO_THE_AGENT = "Left to the agent."

SCHEMA_VERSION = "living_spec@1"
ARTIFACT_TYPE_LIVING_SPEC = "living_spec"
RISK_TIERS = ("routine", "standard", "sensitive")
RISK_RANK: Mapping[str, int] = {"routine": 0, "standard": 1, "sensitive": 2}
CEREMONY_TIERS = ("L0", "L1", "L2")
REQ_ID_RE = re.compile(r"^REQ-(\d{2,})$")
AC_ID_RE = re.compile(r"^AC-(\d{2,})$")
L0_MAX_CHANGED_FILES = 3
L0_MAX_LINES_CHANGED = 40
FRONTMATTER_DELIM = "---"

_BIDI: FrozenSet[str] = frozenset("\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
_UNSEEN = frozenset({"Cc", "Cs"})
_MARKUP_RE = re.compile(r"([\\\[\]<`])")


class SpecCompileError(ValueError):
    """Raised when an interview card, ticket context, or amendment cannot be compiled safely."""


class SpecParseError(ValueError):
    """Raised when a YAML+Markdown living spec cannot be parsed or fails integrity verification."""


def plain_text(value: str, *, keep: str = "") -> str:
    """Strip control chars (except ``keep``), bidi overrides, and lone surrogates."""
    return "".join(
        ch for ch in value
        if ch in keep or (ch not in _BIDI and unicodedata.category(ch) not in _UNSEEN)
    )


def one_line(value: Any, fallback: str = "") -> str:
    if not isinstance(value, str):
        return fallback
    return plain_text(" ".join(value.split())).strip() or fallback


def escape_md(text: str) -> str:
    return _MARKUP_RE.sub(r"\\\1", text)


def _compute_digest(payload: Mapping[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "digest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TicketContext:
    """Minimal ticket and repository metadata for Living Spec compilation."""

    ticket_id: int
    title: str
    repo: str
    base_branch: str = "main"
    task_branch: Optional[str] = None
    summary: str = ""
    risk_tier: str = "standard"
    risk_reasons: Tuple[str, ...] = ()
    out_of_scope_hints: Tuple[str, ...] = ()
    extra_guardrails: Tuple[str, ...] = ()
    has_runbook_or_alerts: bool = False
    changed_files_estimate: Optional[int] = None
    lines_changed_estimate: Optional[int] = None
    ticket_number: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.ticket_id, bool) or self.ticket_id <= 0:
            raise SpecCompileError("ticket_id must be a positive integer.")
        if self.risk_tier not in RISK_TIERS:
            raise SpecCompileError(f"Invalid risk_tier '{self.risk_tier}'; expected one of {RISK_TIERS}.")
        if not one_line(self.title):
            raise SpecCompileError("Ticket title is required.")
        if not one_line(self.repo):
            raise SpecCompileError("Ticket repo is required.")

    @property
    def label(self) -> str:
        return self.ticket_number or f"#{self.ticket_id:04d}"


@dataclass(frozen=True)
class Requirement:
    id: str
    statement: str
    source_question_id: Optional[str]
    selected_option_ids: Tuple[str, ...] = ()
    selected_labels: Tuple[str, ...] = ()
    status: str = "active"
    rationale: Optional[str] = None
    has_own_words: bool = False
    origin_version: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "statement": self.statement,
            "source_question_id": self.source_question_id,
            "selected_option_ids": list(self.selected_option_ids),
            "selected_labels": list(self.selected_labels),
            "status": self.status,
            "rationale": self.rationale,
            "has_own_words": self.has_own_words,
            "origin_version": self.origin_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Requirement":
        return cls(
            id=str(data["id"]),
            statement=str(data["statement"]),
            source_question_id=data.get("source_question_id"),
            selected_option_ids=tuple(str(x) for x in (data.get("selected_option_ids") or ())),
            selected_labels=tuple(str(x) for x in (data.get("selected_labels") or ())),
            status=str(data.get("status") or "active"),
            rationale=str(data["rationale"]) if data.get("rationale") is not None else None,
            has_own_words=bool(data.get("has_own_words", False)),
            origin_version=int(data.get("origin_version", 1)),
        )


@dataclass(frozen=True)
class AcceptanceCriterion:
    id: str
    req_ids: Tuple[str, ...]
    statement: str
    verification_kind: str = "unit_test"
    testable: bool = True
    status: str = "active"
    origin_version: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "req_ids": list(self.req_ids),
            "statement": self.statement,
            "verification_kind": self.verification_kind,
            "testable": self.testable,
            "status": self.status,
            "origin_version": self.origin_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AcceptanceCriterion":
        return cls(
            id=str(data["id"]),
            req_ids=tuple(str(x) for x in (data.get("req_ids") or ())),
            statement=str(data["statement"]),
            verification_kind=str(data.get("verification_kind") or "unit_test"),
            testable=bool(data.get("testable", True)),
            status=str(data.get("status") or "active"),
            origin_version=int(data.get("origin_version", 1)),
        )


@dataclass(frozen=True)
class OpenQuestion:
    question_id: str
    prompt: str
    reason: str
    recommended_option_id: Optional[str] = None
    recommended_label: Optional[str] = None
    req_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question_id": self.question_id,
            "prompt": self.prompt,
            "reason": self.reason,
            "recommended_option_id": self.recommended_option_id,
            "recommended_label": self.recommended_label,
            "req_id": self.req_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OpenQuestion":
        return cls(
            question_id=str(data["question_id"]),
            prompt=str(data["prompt"]),
            reason=str(data["reason"]),
            recommended_option_id=data.get("recommended_option_id"),
            recommended_label=data.get("recommended_label"),
            req_id=data.get("req_id"),
        )


@dataclass(frozen=True)
class AmendmentRecord:
    version: int
    amended_at: str
    amended_by: str
    reason: str
    added_req_ids: Tuple[str, ...] = ()
    updated_req_ids: Tuple[str, ...] = ()
    removed_req_ids: Tuple[str, ...] = ()
    added_ac_ids: Tuple[str, ...] = ()
    updated_ac_ids: Tuple[str, ...] = ()
    removed_ac_ids: Tuple[str, ...] = ()
    risk_tier_before: str = "standard"
    risk_tier_after: str = "standard"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "amended_at": self.amended_at,
            "amended_by": self.amended_by,
            "reason": self.reason,
            "added_req_ids": list(self.added_req_ids),
            "updated_req_ids": list(self.updated_req_ids),
            "removed_req_ids": list(self.removed_req_ids),
            "added_ac_ids": list(self.added_ac_ids),
            "updated_ac_ids": list(self.updated_ac_ids),
            "removed_ac_ids": list(self.removed_ac_ids),
            "risk_tier_before": self.risk_tier_before,
            "risk_tier_after": self.risk_tier_after,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AmendmentRecord":
        return cls(
            version=int(data["version"]),
            amended_at=str(data["amended_at"]),
            amended_by=str(data["amended_by"]),
            reason=str(data["reason"]),
            added_req_ids=tuple(str(x) for x in (data.get("added_req_ids") or ())),
            updated_req_ids=tuple(str(x) for x in (data.get("updated_req_ids") or ())),
            removed_req_ids=tuple(str(x) for x in (data.get("removed_req_ids") or ())),
            added_ac_ids=tuple(str(x) for x in (data.get("added_ac_ids") or ())),
            updated_ac_ids=tuple(str(x) for x in (data.get("updated_ac_ids") or ())),
            removed_ac_ids=tuple(str(x) for x in (data.get("removed_ac_ids") or ())),
            risk_tier_before=str(data.get("risk_tier_before") or "standard"),
            risk_tier_after=str(data.get("risk_tier_after") or "standard"),
        )


@dataclass(frozen=True)
class TraceabilityReport:
    ok: bool
    orphan_req_ids: Tuple[str, ...] = ()
    orphan_ac_ids: Tuple[str, ...] = ()
    dangling_req_refs: Tuple[str, ...] = ()
    duplicate_ids: Tuple[str, ...] = ()
    malformed_ids: Tuple[str, ...] = ()
    untracked_skipped_questions: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "orphan_req_ids": list(self.orphan_req_ids),
            "orphan_ac_ids": list(self.orphan_ac_ids),
            "dangling_req_refs": list(self.dangling_req_refs),
            "duplicate_ids": list(self.duplicate_ids),
            "malformed_ids": list(self.malformed_ids),
            "untracked_skipped_questions": list(self.untracked_skipped_questions),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class LivingSpec:
    """GDPR-safe Living Spec. Omits ``answered_by`` and excludes raw ``other_text``."""

    schema_version: str
    spec_id: str
    version: int
    ticket_id: int
    ticket_label: str
    title: str
    context: Optional[str]
    repo: str
    base_branch: str
    task_branch: Optional[str]
    ceremony_tier: str
    risk_tier: str
    risk_reasons: Tuple[str, ...]
    source_interview_id: Optional[str]
    source_message_id: Optional[str]
    answered_at: Optional[str]
    l0_bypass: bool
    l0_bypass_reason: Optional[str]
    requirements: Tuple[Requirement, ...]
    acceptance_criteria: Tuple[AcceptanceCriterion, ...]
    guardrails: Tuple[str, ...]
    out_of_scope: Tuple[str, ...]
    open_questions: Tuple[OpenQuestion, ...]
    amendments: Tuple[AmendmentRecord, ...]
    digest_sha256: str
    # Non-persisted ephemeral map (question_id -> own words) ONLY for authorized coding turns.
    _ephemeral_own_words: Tuple[Tuple[str, str], ...] = field(default=(), repr=False, compare=False)

    def to_dict(self) -> Dict[str, Any]:
        """Canonical GDPR-safe dictionary: NEVER contains ``other_text`` or ``answered_by``."""
        return {
            "schema_version": self.schema_version,
            "spec_id": self.spec_id,
            "version": self.version,
            "ticket_id": self.ticket_id,
            "ticket_label": self.ticket_label,
            "title": self.title,
            "context": self.context,
            "repo": self.repo,
            "base_branch": self.base_branch,
            "task_branch": self.task_branch,
            "ceremony_tier": self.ceremony_tier,
            "risk_tier": self.risk_tier,
            "risk_reasons": list(self.risk_reasons),
            "source_interview_id": self.source_interview_id,
            "source_message_id": self.source_message_id,
            "answered_at": self.answered_at,
            "l0_bypass": self.l0_bypass,
            "l0_bypass_reason": self.l0_bypass_reason,
            "requirements": [r.to_dict() for r in self.requirements],
            "acceptance_criteria": [ac.to_dict() for ac in self.acceptance_criteria],
            "guardrails": list(self.guardrails),
            "out_of_scope": list(self.out_of_scope),
            "open_questions": [q.to_dict() for q in self.open_questions],
            "amendments": [a.to_dict() for a in self.amendments],
            "digest_sha256": self.digest_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, verify_digest: bool = True) -> "LivingSpec":
        if data.get("schema_version") != SCHEMA_VERSION:
            raise SpecParseError(f"Unsupported schema_version '{data.get('schema_version')}'.")
        if "answered_by" in data and data["answered_by"] is not None:
            raise SpecParseError("Persisted living spec must not contain 'answered_by' (GDPR boundary).")
        ceremony = str(data.get("ceremony_tier") or "")
        if ceremony not in CEREMONY_TIERS:
            raise SpecParseError(f"Invalid ceremony_tier '{ceremony}'.")
        risk = str(data.get("risk_tier") or "")
        if risk not in RISK_TIERS:
            raise SpecParseError(f"Invalid risk_tier '{risk}'.")
        digest = str(data.get("digest_sha256") or "")
        if verify_digest:
            expected = _compute_digest(data)
            if not digest or digest != expected:
                raise SpecParseError(
                    f"Living spec digest mismatch (got '{digest[:12]}', expected '{expected[:12]}')."
                )
        return cls(
            schema_version=SCHEMA_VERSION,
            spec_id=str(data["spec_id"]),
            version=int(data["version"]),
            ticket_id=int(data["ticket_id"]),
            ticket_label=str(data["ticket_label"]),
            title=str(data["title"]),
            context=str(data["context"]) if data.get("context") is not None else None,
            repo=str(data["repo"]),
            base_branch=str(data["base_branch"]),
            task_branch=str(data["task_branch"]) if data.get("task_branch") is not None else None,
            ceremony_tier=ceremony,
            risk_tier=risk,
            risk_reasons=tuple(str(x) for x in (data.get("risk_reasons") or ())),
            source_interview_id=data.get("source_interview_id"),
            source_message_id=data.get("source_message_id"),
            answered_at=data.get("answered_at"),
            l0_bypass=bool(data.get("l0_bypass", False)),
            l0_bypass_reason=data.get("l0_bypass_reason"),
            requirements=tuple(Requirement.from_dict(r) for r in (data.get("requirements") or ())),
            acceptance_criteria=tuple(
                AcceptanceCriterion.from_dict(ac) for ac in (data.get("acceptance_criteria") or ())
            ),
            guardrails=tuple(str(x) for x in (data.get("guardrails") or ())),
            out_of_scope=tuple(str(x) for x in (data.get("out_of_scope") or ())),
            open_questions=tuple(OpenQuestion.from_dict(q) for q in (data.get("open_questions") or ())),
            amendments=tuple(AmendmentRecord.from_dict(a) for a in (data.get("amendments") or ())),
            digest_sha256=digest,
        )

__all__ = [
    "ARTIFACT_TYPE_LIVING_SPEC",
    "CARD_ID_RE",
    "CEREMONY_TIERS",
    "FRONTMATTER_DELIM",
    "GRILL_ME_CARD_PART",
    "ID_RE",
    "L0_MAX_CHANGED_FILES",
    "L0_MAX_LINES_CHANGED",
    "LEFT_TO_THE_AGENT",
    "OPTIONS_MAX",
    "OPTIONS_MIN",
    "OTHER_FRAME",
    "OTHER_TEXT_MAX",
    "OWN_WORDS_ON_THE_CARD",
    "QUESTIONS_MAX",
    "QUESTIONS_MIN",
    "REQ_ID_RE",
    "AC_ID_RE",
    "RISK_RANK",
    "RISK_TIERS",
    "SCHEMA_VERSION",
    "AcceptanceCriterion",
    "AmendmentRecord",
    "LivingSpec",
    "OpenQuestion",
    "Requirement",
    "SpecCompileError",
    "SpecParseError",
    "TicketContext",
    "TraceabilityReport",
    "_compute_digest",
    "escape_md",
    "one_line",
    "plain_text",
]
