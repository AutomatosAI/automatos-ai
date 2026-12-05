"""
PRD-58 · PRD-294: System Prompt Management Models
==================================================

Database models for versioned system prompts, and each prompt's record of what was made live.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import List, Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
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
    who (``users.id``; NULL is the system) and when. Kept as long as the prompt; never the text."""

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


# ========================================================================
# Pydantic schemas for API serialization
# ========================================================================

from pydantic import BaseModel, ConfigDict, Field, field_validator  # noqa: E402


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


class PromptVersionResponse(BaseModel):
    id: str
    version_number: int
    content: str
    change_note: Optional[str] = None
    status: str
    created_by: Optional[str] = None
    created_at: str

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
    made_at: str


class DiffLine(BaseModel):
    kind: str  # same | added | removed
    text: str


class PromptCompareResponse(BaseModel):
    base: PromptVersionResponse
    other: PromptVersionResponse
    lines: List[DiffLine]
