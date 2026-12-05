"""
System Settings Database Models
==============================

SQLAlchemy models for system-wide configuration settings.
Replaces .env file with database-backed settings.
"""

from sqlalchemy import Column, Integer, String, Text, DateTime, Boolean, JSON, Float
from sqlalchemy.sql import func
from pydantic import BaseModel, field_validator, model_validator, ConfigDict, ValidationInfo
from typing import Dict, Any, Literal, Optional, List
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

from .core import Base


class SettingCategory(str, Enum):
    """Categories for system settings.

    PRD-136: LLM configuration is collapsed to three tiers — Auto, System,
    Embeddings. The legacy per-service categories (codegraph, chatbot,
    complexity_assessor, coordination, knowledge_graph, memory_management)
    have been merged into `system_llm`. Embeddings is lifted out of `general`
    into its own tier.
    """
    GENERAL = "general"

    # LLM tiers (PRD-136)
    ORCHESTRATOR_LLM = "orchestrator_llm"  # Auto — premium, user-facing
    SYSTEM_LLM = "system_llm"              # System — cheap-fast internal
    EMBEDDINGS = "embeddings"              # Embeddings — vectorization

    # Non-LLM operational categories
    SYSTEM_LOGGING = "system_logging"
    API_RATE_LIMITING = "api_rate_limiting"
    BACKEND_API_KEYS = "backend_api_keys"
    NOTIFICATIONS = "notifications"
    LLM_COST_AUDIT = "llm_cost_audit"  # Cost tracking, budget alerts

    # Tool-loop limits (chatbot conversational + recipe step + heartbeat)
    CHATBOT = "chatbot"
    RECIPE = "recipe"
    AGENT_HEARTBEAT = "agent_heartbeat"

    # PRD-207: Auto Live — the live-voice master switch + Retell credentials.
    VOICE = "voice"

    # PRD-223: which models may hold the orchestrator (Auto) seat + turn cost governor.
    MODEL_POLICY = "model_policy"

    # PRD-248: the decision engine — route, per-hook modes, confidence floor.
    DECISION_ENGINE = "decision_engine"

    # PRD-251: the Socials master switch (modules/socials/settings.py).
    SOCIALS = "socials"

    # PRD-251 S0.6 (D16): the platform-wide Composio deny list (core/composio/deny_list.py).
    COMPOSIO = "composio"

    # PRD-268 / PRD-293 US-413: Proactive Auto's platform mode, ``proactive.mode`` (services/proactive/switches.py).
    PROACTIVE = "proactive"


class SystemSetting(Base):
    """System-wide configuration settings"""
    __tablename__ = "system_settings"
    
    id = Column(Integer, primary_key=True, index=True)
    category = Column(String(50), nullable=False, index=True)
    key = Column(String(100), nullable=False, index=True)
    value = Column(Text, nullable=True)
    value_type = Column(String(20), default="string")  # string, number, boolean, json
    description = Column(Text, nullable=True)
    is_sensitive = Column(Boolean, default=False)  # For password-like fields
    is_required = Column(Boolean, default=False)
    default_value = Column(Text, nullable=True)
    validation_rules = Column(JSON, nullable=True)  # For form validation
    
    # Metadata
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    created_by = Column(String(100), default="system")

    # PRD-293 §4.6 (D10): when a person last saved this row, from a screen or through Auto's settings
    # tool, and who (``users.id``, no foreign key; empty when the caller is no person, as the install's
    # API key is). A row is "set here" when ``set_at`` is not null. Seeds never write them; a reset clears them.
    set_at = Column(DateTime(timezone=True), nullable=True)
    set_by = Column(Integer, nullable=True)

    # Unique constraint
    __table_args__ = (
        {"extend_existing": True},
    )


def record_set(setting: SystemSetting, user_pk: Optional[int]) -> None:
    """Mark ``setting`` as saved now by ``user_pk`` (None when the caller is no person)."""
    mark_saved(setting, SavedBy(user_pk))


def clear_set(setting: SystemSetting) -> None:
    """Mark ``setting`` as saved by nobody: what a reset leaves."""
    setting.set_at = None
    setting.set_by = None


@dataclass(frozen=True)
class SavedBy:
    """A person's save of a setting, for a writer that also serves system jobs: the person's
    ``users.id``, or None when the caller names no person (the install's API key). A system write
    passes no ``SavedBy`` and records neither ``set_at`` nor ``set_by``."""

    user_pk: Optional[int]


def save_marks(saved_by: Optional[SavedBy]) -> Dict[str, Any]:
    """The columns a save writes beside the value: when and who for a person's save, none for a system write."""
    if saved_by is None:
        return {}
    return {"set_at": datetime.now(timezone.utc), "set_by": saved_by.user_pk}


def mark_saved(setting: SystemSetting, saved_by: Optional[SavedBy]) -> None:
    """Write ``save_marks(saved_by)`` onto ``setting``: a person's save records when and who."""
    for column, value in save_marks(saved_by).items():
        setattr(setting, column, value)


# Pydantic Models for API
class SystemSettingResponse(BaseModel):
    """One setting as the system-settings routes answer it (PRD-293 §4.7).

    ``is_set`` says whether the row holds a value; ``set_at`` and ``set_by_name`` say when and by whom a
    person last saved it (the route fills the name). A row marked ``is_sensitive`` never carries its value
    or its default: only ``is_set``. Code inside the server reads a secret from the row, never from here.

    ``source`` says where the value in force comes from (PRD-293 §4.6, D24): ``here`` (set on a screen or
    through Auto), ``environment`` or ``default``; with ``environment`` the route shows the environment's value
    as ``value``, never a secret's. ``locked`` says no screen and no tool may change it (the route fills both).
    """
    id: int
    category: str
    key: str
    value: Optional[str]
    value_type: str
    description: Optional[str]
    is_sensitive: bool = False
    is_required: bool = False
    default_value: Optional[str]
    validation_rules: Optional[Dict[str, Any]]
    created_at: datetime
    updated_at: datetime
    created_by: str = "system"
    is_set: bool = False
    set_at: Optional[datetime] = None
    set_by_name: Optional[str] = None
    source: Literal["default", "here", "environment"] = "default"
    locked: bool = False

    # A row written by raw SQL (no ORM defaults, no server defaults) may carry
    # NULL in these three columns. The contract's defaults apply instead of the
    # whole by-category response failing validation (one bad row = a 500 for
    # the entire Settings page, 2026-09-02).
    @field_validator("is_sensitive", "is_required", mode="before")
    @classmethod
    def _flag_none_is_false(cls, v):
        return False if v is None else v

    @field_validator("created_by", mode="before")
    @classmethod
    def _creator_none_is_system(cls, v):
        return "system" if v is None else v

    # PRD-285 D-10: the in-process embedder is not offered where its library is missing. The
    # stored row keeps its rules; only what the settings screen is given leaves it out.
    @field_validator("validation_rules", mode="after")
    @classmethod
    def _offered_options(cls, v, info: ValidationInfo):
        from core.llm.embedding_options import offered_rules

        return offered_rules(info.data.get("category"), info.data.get("key"), v)

    @model_validator(mode="after")
    def _a_secret_never_leaves(self) -> "SystemSettingResponse":
        """Whether the row holds a value; then a sensitive row loses its value and its default. ``is_set``
        is only ever raised here, so an answer validated again keeps it."""
        self.is_set = self.is_set or bool(self.value)
        if self.is_sensitive:
            self.value = None
            self.default_value = None
        return self

    model_config = ConfigDict(from_attributes=True)


class SystemSettingUpdate(BaseModel):
    """System setting update model"""
    value: str
    description: Optional[str] = None


class SystemSettingCreate(BaseModel):
    """System setting create model"""
    category: str
    key: str
    value: str
    value_type: str = "string"
    description: Optional[str] = None
    is_sensitive: bool = False
    is_required: bool = False
    default_value: Optional[str] = None
    validation_rules: Optional[Dict[str, Any]] = None


class SystemSettingsByCategory(BaseModel):
    """Settings grouped by category"""
    category: str
    settings: List[SystemSettingResponse]
    total_count: int
