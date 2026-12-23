"""
PRD-58 · PRD-294: System Prompt Management Models
==================================================

Database models for versioned system prompts, each prompt's record of what was made live, its test
cases and its test runs.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any, Dict, List, Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import relationship

from core.database.base import Base

# A version's states (PRD-294 §4.4): a new version is a draft; one is live; the others are archived.
VERSION_DRAFT = "draft"
VERSION_LIVE = "active"
VERSION_ARCHIVED = "archived"

# What a change to the live version was (``system_prompt_changes.action``).
CHANGE_MAKE_LIVE = "make_live"
CHANGE_ROLL_BACK = "roll_back"
CHANGE_RESET = "reset"
CHANGE_HARNESS = "harness"

# A reason is one line: required on Make live, Roll back and Reset to default.
REASON_MAX_CHARS = 200
CHANGE_NOTE_MAX_CHARS = 500
ONE_LIVE_INDEX = "uq_system_prompt_versions_one_live"

# A prompt's test cases (PRD-294 §4.5): the sizes a case may have.
CASE_NAME_MAX_CHARS = 120
CASE_EXPECTATION_MAX_CHARS = 500
CASE_INPUT_MAX_KEYS = 16
CASE_INPUT_VALUE_MAX_CHARS = 20_000
CASE_CHECKS_MAX = 20  # entries in must_contain, and in must_not_contain
CASE_CHECK_MAX_CHARS = 500
CASE_NAME_INDEX = "uq_system_prompt_test_cases_name"
CASE_SEEDED_AS_INDEX = "uq_system_prompt_test_cases_seeded_as"
CASE_HAS_A_CHECK = "ck_system_prompt_test_cases_has_a_check"
CASE_HAS_A_CHECK_SQL = (
    "jsonb_array_length(must_contain) > 0 OR jsonb_array_length(must_not_contain) > 0 "
    "OR expectation IS NOT NULL"
)

# A test run's states (``system_prompt_test_runs.state``): queued, then running, then done or failed.
RUN_QUEUED = "queued"
RUN_RUNNING = "running"
RUN_DONE = "done"
RUN_FAILED = "failed"
RUN_STATES = (RUN_QUEUED, RUN_RUNNING, RUN_DONE, RUN_FAILED)
RUN_ACTIVE_STATES = (RUN_QUEUED, RUN_RUNNING)
# One run of a prompt at a time: a second queued or running run is refused by the database.
RUN_ONE_ACTIVE_INDEX = "uq_system_prompt_test_runs_one_active"
RUN_ACTIVE_SQL = "state IN ('queued', 'running')"
RUN_ERROR_MAX_CHARS = 300  # why a run failed: one sentence


class SystemPrompt(Base):
    """
    A named system prompt that can have multiple versions.
    slug is the stable identifier used by code (e.g. "chatbot-friendly").
    """

    __tablename__ = "system_prompts"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    slug = Column(String(120), unique=True, nullable=False, index=True)
    display_name = Column(String(255), nullable=False)
    category = Column(
        String(50),
        nullable=False,
        default="general",
        index=True,
    )
    description = Column(Text, nullable=True)
    variables = Column(JSONB, nullable=True)  # e.g. {"agent_name": "str", "tools_list": "str[]"}
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    # Relationships
    versions = relationship(
        "SystemPromptVersion",
        back_populates="prompt",
        cascade="all, delete-orphan",
        order_by="SystemPromptVersion.version_number.desc()",
    )


class SystemPromptVersion(Base):
    """
    An immutable snapshot of a prompt's content.
    One version per prompt is live (status 'active'): the partial unique index ``ONE_LIVE_INDEX`` holds it.
    """

    __tablename__ = "system_prompt_versions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    prompt_id = Column(
        UUID(as_uuid=True),
        ForeignKey("system_prompts.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    version_number = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    change_note = Column(String(CHANGE_NOTE_MAX_CHARS), nullable=True)
    aim = Column(JSONB, nullable=True)  # PRD-317 §5.3: {"problem": str, "predicted": [case_id, ...]}
    status = Column(
        String(20),
        nullable=False,
        default=VERSION_DRAFT,
    )  # draft | active | archived
    created_by = Column(String(255), nullable=True)  # the person's users.id, or "system"
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    prompt = relationship("SystemPrompt", back_populates="versions")

    __table_args__ = (
        UniqueConstraint("prompt_id", "version_number", name="uq_prompt_version"),
        Index(ONE_LIVE_INDEX, "prompt_id", unique=True, postgresql_where=text("status = 'active'")),
    )


class SystemPromptChange(Base):
    """One change to what a prompt sends (PRD-294 §4.4): the version made live, the one it replaced, why,
    who (``users.id``; NULL is the system) and when. Kept as long as the prompt; never the text.

    ``without_test`` (D18) is true for a Make live of a draft that had no finished test run."""

    __tablename__ = "system_prompt_changes"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    prompt_id = Column(
        UUID(as_uuid=True),
        ForeignKey("system_prompts.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    to_version = Column(Integer, nullable=False)
    from_version = Column(Integer, nullable=True)  # NULL when no version was live
    action = Column(String(20), nullable=False)  # make_live | roll_back | reset | harness
    reason = Column(String(REASON_MAX_CHARS), nullable=False)
    made_by = Column(Integer, nullable=True)  # users.id; NULL: the system
    made_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    without_test = Column(Boolean, nullable=False, default=False, server_default=text("false"))


class SystemPromptTestCase(Base):
    """One test case of a stored prompt (PRD-294 §4.5).

    ``input`` holds the values the call site fills in, by placeholder name (for a section of Auto's
    prompt, ``message``: the chat message). The checks: ``must_contain`` and ``must_not_contain`` (lists of
    text) and ``expectation`` (one sentence a judge reads); the database refuses a case with none.

    ``seeded_as`` is the starter case's name when the seed wrote the row (NULL: a person added it); it
    never changes, so a renamed starter case is still the seed's. ``deleted_at`` marks a starter case a
    person deleted: the row stays so the seed, which looks for ``seeded_as``, never writes it again.
    Every reader skips a row with ``deleted_at`` set; a name is unique among a prompt's other cases.
    """

    __tablename__ = "system_prompt_test_cases"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    prompt_id = Column(
        UUID(as_uuid=True),
        ForeignKey("system_prompts.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name = Column(String(CASE_NAME_MAX_CHARS), nullable=False)
    input = Column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    must_contain = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    must_not_contain = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    expectation = Column(String(CASE_EXPECTATION_MAX_CHARS), nullable=True)
    seeded_as = Column(String(CASE_NAME_MAX_CHARS), nullable=True)
    created_by = Column(Integer, nullable=True)  # users.id; NULL: the seed
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    deleted_at = Column(DateTime, nullable=True)  # a deleted starter case

    __table_args__ = (
        Index(CASE_NAME_INDEX, "prompt_id", "name", unique=True, postgresql_where=text("deleted_at IS NULL")),
        Index(CASE_SEEDED_AS_INDEX, "prompt_id", "seeded_as", unique=True,
              postgresql_where=text("seeded_as IS NOT NULL")),
        CheckConstraint(CASE_HAS_A_CHECK_SQL, name=CASE_HAS_A_CHECK),
    )


class SystemPromptTestRun(Base):
    """One Test of a prompt (PRD-294 §4.5): every case run on ``draft_version_id`` and on the live version
    it is compared with (``live_version_id``; NULL when none was live), through the model route the call
    site uses (``route_service``, ``route_provider``, ``route_model``).

    ``state`` is one of ``RUN_STATES``; ``finished_at`` is when it ended, done or failed, and ``error`` why a
    failed run failed (one sentence). One run of a prompt is queued or running at a time
    (``RUN_ONE_ACTIVE_INDEX``). The totals count cases. ``total_cost`` is the sum of the run's
    ``llm_usage.total_cost``. ``results`` holds one entry per case, in run order::

        {"case_id": str, "name": str, "input": {...},
         "draft": {"answer": str, "tool_calls": [{"name": str, "arguments": str}], "passed": bool,
                   "error": str | None,
                   "checks": [{"check": str, "text": str, "passed": bool, "why": str | None}]},
         "live": {same as draft} | None,
         "changed": bool}

    ``error`` on an answer is the one sentence of a case whose model call failed (it then fails, with no
    checks). Deleting a draft deletes its runs; a live version's runs stay with the prompt.
    """

    __tablename__ = "system_prompt_test_runs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    prompt_id = Column(
        UUID(as_uuid=True),
        ForeignKey("system_prompts.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    draft_version_id = Column(
        UUID(as_uuid=True),
        ForeignKey("system_prompt_versions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    live_version_id = Column(
        UUID(as_uuid=True),
        ForeignKey("system_prompt_versions.id", ondelete="SET NULL"),
        nullable=True,
    )
    route_service = Column(String(100), nullable=False)
    route_provider = Column(String(100), nullable=True)
    route_model = Column(String(255), nullable=True)
    started_by = Column(Integer, nullable=True)  # users.id; NULL: the system
    started_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    state = Column(String(20), nullable=False, default=RUN_QUEUED)
    cases_run = Column(Integer, nullable=False, default=0)
    answers_changed = Column(Integer, nullable=False, default=0)
    draft_passed = Column(Integer, nullable=False, default=0)
    draft_failed = Column(Integer, nullable=False, default=0)
    live_passed = Column(Integer, nullable=False, default=0)
    live_failed = Column(Integer, nullable=False, default=0)
    total_cost = Column(Float, nullable=False, default=0.0)
    results = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    finished_at = Column(DateTime, nullable=True)
    error = Column(String(RUN_ERROR_MAX_CHARS), nullable=True)

    __table_args__ = (
        Index(RUN_ONE_ACTIVE_INDEX, "prompt_id", unique=True, postgresql_where=text(RUN_ACTIVE_SQL)),
    )


# ========================================================================
# Pydantic schemas for API serialization
# ========================================================================

from pydantic import (  # noqa: E402
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)


def _one_line(value: str) -> str:
    """A reason is one non-empty line of at most ``REASON_MAX_CHARS`` characters, trimmed."""
    trimmed = value.strip()
    if not trimmed or "\n" in trimmed or len(trimmed) > REASON_MAX_CHARS:
        raise ValueError(f"Give a reason: one line of at most {REASON_MAX_CHARS} characters.")
    return trimmed


class PromptVersionCreate(BaseModel):
    """``POST /api/admin/prompts/{id}/versions``: a new draft."""

    model_config = ConfigDict(extra="forbid")
    content: str = Field(..., min_length=1)
    change_note: Optional[str] = Field(None, max_length=CHANGE_NOTE_MAX_CHARS)


class PromptReason(BaseModel):
    """Make live and Reset to default: the reason, required."""

    model_config = ConfigDict(extra="forbid")
    reason: str

    @field_validator("reason")
    @classmethod
    def _reason_is_one_line(cls, value: str) -> str:
        return _one_line(value)


class PromptRollback(PromptReason):
    """Roll back: the version to make live again, and the reason."""

    version_id: uuid.UUID


class PromptRunRoute(BaseModel):
    """Where a run's answers were asked: the call site's service name, and the provider and model it reached."""

    service: str
    provider: Optional[str] = None
    model: Optional[str] = None


class PromptRunSummary(BaseModel):
    """A test run without its per-case results: its state, totals, cost and when (PRD-294 §4.5)."""

    id: str
    state: str  # queued | running | done | failed
    draft_version_id: str
    draft_version_number: Optional[int] = None
    live_version_id: Optional[str] = None
    live_version_number: Optional[int] = None
    route: PromptRunRoute
    started_by: Optional[int] = None  # users.id; None: the system
    started_by_name: Optional[str] = None  # the person's display name; None: the system, or no such person
    started_at: str
    finished_at: Optional[str] = None
    error: Optional[str] = None  # why a failed run failed
    cases_run: int
    answers_changed: int
    draft_passed: int
    draft_failed: int
    live_passed: int
    live_failed: int
    total_cost: float  # USD, the sum of the run's llm_usage rows


class PromptRunResponse(PromptRunSummary):
    """A test run with each case's result (the shape in ``SystemPromptTestRun``'s docstring)."""

    results: List[Dict[str, Any]]


class PromptRunStart(BaseModel):
    """``POST /api/admin/prompts/{id}/runs``: the draft to test against the live version."""

    model_config = ConfigDict(extra="forbid")
    version_id: uuid.UUID


class PromptRunEstimate(BaseModel):
    """What a run would do before it starts (D13). ``estimated_cost`` is None when no earlier run gives an
    honest figure; ``basis`` says, in one sentence, where the figure comes from or why there is none."""

    cases: int
    answer_calls: int  # every case, once with the draft and once with the live version
    judge_calls: int  # at most: an expectation is judged only when its answer came back
    model_calls: int
    route: PromptRunRoute
    judge_route: PromptRunRoute
    estimated_cost: Optional[float] = None
    runs_used: int = 0
    basis: str


class PromptVersionResponse(BaseModel):
    id: str
    version_number: int
    content: str
    change_note: Optional[str] = None
    aim: Optional[Dict[str, Any]] = None
    status: str
    created_by: Optional[str] = None
    created_by_name: Optional[str] = None  # the person's display name; None: "system", or no such person
    created_at: str
    latest_run: Optional[PromptRunSummary] = None  # the latest test run on this exact version

    model_config = {"from_attributes": True}


class PromptResponse(BaseModel):
    id: str
    slug: str
    display_name: str
    category: str
    description: Optional[str] = None
    placeholders: List[str]  # the names the code fills in (the screen's chips)
    max_chars: int
    is_active: bool
    active_version_number: Optional[int] = None
    active_content: Optional[str] = None
    draft_version_number: Optional[int] = None  # the newest draft's
    version_count: int = 0
    needs_passing_test: bool = False  # the install makes a draft live only once its tests pass (PRD-307)
    created_at: str
    updated_at: str

    model_config = {"from_attributes": True}


class PromptChangeResponse(BaseModel):
    id: str
    action: str
    from_version: Optional[int] = None
    to_version: int
    reason: str
    made_by: Optional[int] = None  # users.id; None: the system
    made_by_name: Optional[str] = None  # the person's display name; None: the system, or no such person
    made_at: str
    without_test: bool = False  # made live with no finished test run on that version (D18)


class DiffLine(BaseModel):
    kind: str  # same | added | removed
    text: str


class PromptCompareResponse(BaseModel):
    base: PromptVersionResponse
    other: PromptVersionResponse
    lines: List[DiffLine]


# ------------------------------------------------------------------------ test cases (PRD-294 §4.5)

CASE_NEEDS_A_CHECK = (
    "A case needs at least one check: text the answer must contain, text it must not contain, or an expectation."
)
CASE_ONE_LINE = "A case's name and expectation are one line each."

CaseName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=CASE_NAME_MAX_CHARS)]
# A check's text is literal: kept exactly as written, spaces included.
CaseCheckText = Annotated[str, StringConstraints(min_length=1, max_length=CASE_CHECK_MAX_CHARS)]
CASE_BLANK_CHECK = "A check's text cannot be blank."
CaseInputValue = Annotated[str, StringConstraints(max_length=CASE_INPUT_VALUE_MAX_CHARS)]
CaseExpectation = Annotated[str, StringConstraints(strip_whitespace=True, max_length=CASE_EXPECTATION_MAX_CHARS)]


def has_a_check(must_contain: List[str], must_not_contain: List[str], expectation: Optional[str]) -> bool:
    """A case checks its answer at least one way (the table's ``CASE_HAS_A_CHECK`` holds the same rule)."""
    return bool(must_contain or must_not_contain or expectation)


class PromptCaseBody(BaseModel):
    """Add or edit a test case: the whole case. Its input's names are checked against the keys the prompt
    takes (``case_input_keys``) by ``core.services.prompt_cases``, which knows the prompt."""

    model_config = ConfigDict(extra="forbid")
    name: CaseName
    input: Dict[str, CaseInputValue] = Field(default_factory=dict, max_length=CASE_INPUT_MAX_KEYS)
    must_contain: List[CaseCheckText] = Field(default_factory=list, max_length=CASE_CHECKS_MAX)
    must_not_contain: List[CaseCheckText] = Field(default_factory=list, max_length=CASE_CHECKS_MAX)
    expectation: Optional[CaseExpectation] = None

    @field_validator("name", "expectation")
    @classmethod
    def _one_line_each(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and "\n" in value:
            raise ValueError(CASE_ONE_LINE)
        return value or None

    @field_validator("must_contain", "must_not_contain")
    @classmethod
    def _no_blank_check(cls, texts: List[str]) -> List[str]:
        if any(not item.strip() for item in texts):
            raise ValueError(CASE_BLANK_CHECK)
        return texts

    @model_validator(mode="after")
    def _checks_something(self) -> "PromptCaseBody":
        if not has_a_check(self.must_contain, self.must_not_contain, self.expectation):
            raise ValueError(CASE_NEEDS_A_CHECK)
        return self


class PromptCaseResponse(BaseModel):
    id: str
    name: str
    input: Dict[str, str]
    must_contain: List[str]
    must_not_contain: List[str]
    expectation: Optional[str] = None
    seeded: bool  # written by the seed as a starter case
    created_by: Optional[int] = None  # users.id; None: the seed
    created_at: str
    updated_at: str
