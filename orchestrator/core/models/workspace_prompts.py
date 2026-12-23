"""A workspace's own prompts, versioned and tested (PRD-307 §4.3): an agent's persona and a Playbook step's prompt.

The words in use stay where they always were: on the agent (``agents``, ``personas``) and in the Playbook's steps
(``workflow_recipes.steps``). These tables are their history beside them, apart from the install's own
``system_prompts``:

* ``WorkspacePromptVersion``: one text of one target. ``target_kind`` and ``target_id`` name the target: an agent's
  id, or ``<Playbook id>:<step key>`` (``services.workspace_prompts.words.step_key``). One version of a target is
  live (``ONE_LIVE_INDEX``). A version that went live carries its own record: the action, the reason, who, when, the
  version it replaced, and whether it had no finished test.
* ``WorkspacePromptTestCase`` and ``WorkspacePromptTestRun``: the target's test cases and their runs, with the same
  columns as a stored prompt's (``core.models.system_prompts``), so the same runner and the same reads serve both.

A row goes with its agent, its Playbook or its workspace (ON DELETE CASCADE); ``agent_id`` or ``playbook_id``, one
of the two, says which. Times are naive UTC, as the stored prompts' are: one runner compares both.
``alembic/versions/prd307_w3_workspace_prompts_20261223.py`` makes the tables.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, List, Optional

from pydantic import BaseModel
from sqlalchemy import Boolean, CheckConstraint, Column, DateTime, Float, ForeignKey, Index, Integer, String, Text, text
from sqlalchemy import UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID

from core.database.base import Base
from core.models.system_prompts import (
    CASE_EXPECTATION_MAX_CHARS,
    CASE_HAS_A_CHECK_SQL,
    CASE_NAME_MAX_CHARS,
    CHANGE_NOTE_MAX_CHARS,
    REASON_MAX_CHARS,
    RUN_ACTIVE_SQL,
    RUN_ERROR_MAX_CHARS,
    RUN_QUEUED,
    VERSION_DRAFT,
)

AGENT_PERSONA = "agent_persona"
PLAYBOOK_STEP = "playbook_step"
TARGET_KINDS = (AGENT_PERSONA, PLAYBOOK_STEP)

# How a version went live (``WorkspacePromptVersion.action``): Make live, Roll back, or a save made where the words
# are edited (the agent's page, the Playbook's editor, an agent's own tool).
ACTION_EDIT = "edit"

TARGET_KIND_MAX = 20
TARGET_ID_MAX = 128
ONE_LIVE_INDEX = "uq_workspace_prompt_versions_one_live"
ONE_ACTIVE_RUN_INDEX = "uq_workspace_prompt_test_runs_one_active"
CASE_NAME_INDEX = "uq_workspace_prompt_test_cases_name"
_ONE_OWNER = "(agent_id IS NULL) <> (playbook_id IS NULL)"
_TARGET = ("workspace_id", "target_kind", "target_id")


def _key() -> Column:
    return Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)


def _workspace() -> Column:
    return Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)


def _agent() -> Column:
    return Column(Integer, ForeignKey("agents.id", ondelete="CASCADE"), nullable=True, index=True)


def _playbook() -> Column:
    return Column(Integer, ForeignKey("workflow_recipes.id", ondelete="CASCADE"), nullable=True, index=True)


class WorkspacePromptVersion(Base):
    """One text of an agent's persona or of a Playbook step's prompt. Its text never changes once it is written.

    ``status`` is draft, active or archived. ``created_by`` and ``made_live_by`` are ``users.id``; with an agent id
    beside them the agent did it. ``action`` is set when the version went live, and never on the words that were in
    use before the history began."""

    __tablename__ = "workspace_prompt_versions"

    id = _key()
    workspace_id = _workspace()
    target_kind = Column(String(TARGET_KIND_MAX), nullable=False)
    target_id = Column(String(TARGET_ID_MAX), nullable=False)
    agent_id = _agent()
    playbook_id = _playbook()
    version_number = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    change_note = Column(String(CHANGE_NOTE_MAX_CHARS), nullable=True)
    status = Column(String(20), nullable=False, default=VERSION_DRAFT)
    created_by = Column(Integer, nullable=True)
    created_by_agent_id = Column(Integer, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    action = Column(String(20), nullable=True)
    reason = Column(String(REASON_MAX_CHARS), nullable=True)
    from_version = Column(Integer, nullable=True)
    made_live_by = Column(Integer, nullable=True)
    made_live_by_agent_id = Column(Integer, nullable=True)
    made_live_at = Column(DateTime, nullable=True)
    without_test = Column(Boolean, nullable=False, default=False, server_default=text("false"))

    __table_args__ = (
        UniqueConstraint(*_TARGET, "version_number", name="uq_workspace_prompt_versions_number"),
        Index(ONE_LIVE_INDEX, *_TARGET, unique=True, postgresql_where=text("status = 'active'")),
        CheckConstraint(_ONE_OWNER, name="ck_workspace_prompt_versions_one_owner"),
    )


class WorkspacePromptTestCase(Base):
    """One test case of a target: the values its call is built from (``input``) and what the answer is checked for."""

    __tablename__ = "workspace_prompt_test_cases"

    id = _key()
    workspace_id = _workspace()
    target_kind = Column(String(TARGET_KIND_MAX), nullable=False)
    target_id = Column(String(TARGET_ID_MAX), nullable=False)
    agent_id = _agent()
    playbook_id = _playbook()
    name = Column(String(CASE_NAME_MAX_CHARS), nullable=False)
    input = Column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    must_contain = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    must_not_contain = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    expectation = Column(String(CASE_EXPECTATION_MAX_CHARS), nullable=True)
    created_by = Column(Integer, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    updated_at = Column(DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow)

    __table_args__ = (
        Index(CASE_NAME_INDEX, *_TARGET, "name", unique=True),
        CheckConstraint(CASE_HAS_A_CHECK_SQL, name="ck_workspace_prompt_test_cases_has_a_check"),
        CheckConstraint(_ONE_OWNER, name="ck_workspace_prompt_test_cases_one_owner"),
    )


class WorkspacePromptTestRun(Base):
    """One Test of a target's draft against its live version, or of its live version alone (the drift sweep: both
    arms name it). The columns and ``results`` are ``SystemPromptTestRun``'s; one run of a target at a time."""

    __tablename__ = "workspace_prompt_test_runs"

    id = _key()
    workspace_id = _workspace()
    target_kind = Column(String(TARGET_KIND_MAX), nullable=False)
    target_id = Column(String(TARGET_ID_MAX), nullable=False)
    agent_id = _agent()
    playbook_id = _playbook()
    draft_version_id = Column(PGUUID(as_uuid=True), ForeignKey("workspace_prompt_versions.id", ondelete="CASCADE"),
                              nullable=False, index=True)
    live_version_id = Column(PGUUID(as_uuid=True), ForeignKey("workspace_prompt_versions.id", ondelete="SET NULL"),
                             nullable=True)
    route_service = Column(String(100), nullable=False)
    route_provider = Column(String(100), nullable=True)
    route_model = Column(String(255), nullable=True)
    started_by = Column(Integer, nullable=True)
    started_at = Column(DateTime, nullable=False, default=datetime.utcnow)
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
        Index(ONE_ACTIVE_RUN_INDEX, *_TARGET, unique=True, postgresql_where=text(RUN_ACTIVE_SQL)),
        CheckConstraint(_ONE_OWNER, name="ck_workspace_prompt_test_runs_one_owner"),
    )


class WorkspacePromptResponse(BaseModel):
    """``GET /api/workspace-prompts/{kind}/{target}``: the words in use, and what may be done with them."""

    target_kind: str
    target_id: str
    name: str  # the agent's name, or the Playbook's and the step's
    content: str  # the words in use now
    active_version_number: Optional[int] = None  # None: nothing has changed since histories began
    draft_version_number: Optional[int] = None
    version_count: int = 0
    case_keys: List[str]  # the values a test case gives
    max_chars: int
    needs_passing_test: bool  # the install makes a changed prompt live only once its tests pass


def of_target(model: Any, workspace_id: Any, kind: str, target_id: str) -> tuple:
    """The filters that pick one target's rows of ``model`` (any of the three tables), its workspace first."""
    return model.workspace_id == workspace_id, model.target_kind == kind, model.target_id == target_id


__all__ = [
    "ACTION_EDIT", "AGENT_PERSONA", "ONE_ACTIVE_RUN_INDEX", "PLAYBOOK_STEP", "TARGET_ID_MAX", "TARGET_KINDS",
    "WorkspacePromptResponse", "WorkspacePromptTestCase", "WorkspacePromptTestRun", "WorkspacePromptVersion",
    "of_target",
]
