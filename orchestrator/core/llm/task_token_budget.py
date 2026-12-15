"""PRD-308 §5.4 (Wave 4): hard per-task token budget ceiling inside ``LLMManager``.

Enforces ``token_budget_cap`` (default 25,000 tokens for alert-triggered investigations) on EVERY
LLM call inside a ``token_budget_scope(...)`` — unconditionally, including BYOK and local/enterprise
installs where platform credit checks are bypassed. Composes cleanly with workspace USD budgets:
whichever ceiling triggers first halts the call before invoking the provider.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session


class TaskTokenBudgetExceededError(RuntimeError):
    """Raised before an LLM call when the current task has exhausted its ``token_budget_cap``."""

    error_code = "task_token_budget_exceeded"

    def __init__(self, used: int, cap: int) -> None:
        self.used = used
        self.cap = cap
        super().__init__(f"Task token budget exhausted ({used:,} / {cap:,} tokens).")


@dataclass
class _TokenBudgetState:
    cap: int
    used: int = 0
    parent: Optional["_TokenBudgetState"] = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def check(self) -> None:
        with self.lock:
            if self.used >= self.cap:
                raise TaskTokenBudgetExceededError(self.used, self.cap)
        if self.parent is not None:
            self.parent.check()

    def record(self, tokens: int) -> int:
        if tokens <= 0:
            return self.used
        with self.lock:
            self.used += tokens
            current = self.used
        if self.parent is not None:
            self.parent.record(tokens)
        return current

    def remaining(self) -> int:
        with self.lock:
            own = max(0, self.cap - self.used)
        if self.parent is not None:
            return min(own, self.parent.remaining())
        return own


_budget_var: ContextVar[Optional[_TokenBudgetState]] = ContextVar("llm_task_token_budget", default=None)


def current_token_budget() -> Optional[_TokenBudgetState]:
    """The active per-task token budget state, or None when no cap is set."""
    return _budget_var.get()


def remaining_token_budget() -> Optional[int]:
    """Remaining tokens in the active per-task budget, or None when uncapped."""
    state = _budget_var.get()
    return state.remaining() if state is not None else None


def prior_execution_tokens(db: Optional[Session], workspace_id: Any, execution_id: Optional[str]) -> int:
    """Total tokens already consumed by prior attempts of ``execution_id`` in ``workspace_id``."""
    if db is None or workspace_id is None or not execution_id:
        return 0
    from uuid import UUID

    from core.models.core import LLMUsage

    if isinstance(workspace_id, str):
        try:
            workspace_id = UUID(workspace_id)
        except ValueError:
            return 0
    total = (
        db.query(func.coalesce(func.sum(LLMUsage.total_tokens), 0))
        .filter(
            LLMUsage.workspace_id == workspace_id,
            LLMUsage.execution_id == str(execution_id),
        )
        .scalar()
    )
    return max(0, int(total or 0))


def prior_execution_tokens_own_session(workspace_id: Any, execution_id: Optional[str]) -> int:
    """Thread-safe wrapper querying prior execution tokens on a fresh short-lived DB session."""
    if workspace_id is None or not execution_id:
        return 0
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        return prior_execution_tokens(db, workspace_id, execution_id)
    finally:
        db.close()


@contextmanager
def token_budget_scope(cap: Optional[int], *, initial_used: int = 0) -> Iterator[Optional[_TokenBudgetState]]:
    """Enforce a hard per-task token ceiling for all LLM calls inside the block.

    Nested scopes link to their enclosing parent so child spend always debits the parent AND
    whichever ceiling (child or parent) is exhausted first halts the next LLM call.
    """
    if cap is None or isinstance(cap, bool) or cap <= 0:
        yield _budget_var.get()
        return
    parent = _budget_var.get()
    start_used = max(0, int(initial_used)) if not isinstance(initial_used, bool) else 0
    if parent is not None and parent.cap <= cap and start_used == 0:
        yield parent
        return
    state = _TokenBudgetState(cap=int(cap), used=start_used, parent=parent)
    token = _budget_var.set(state)
    try:
        yield state
    finally:
        try:
            _budget_var.reset(token)
        except ValueError:
            _budget_var.set(None)


def before_token_budget_call() -> None:
    """Gate run BEFORE every LLM call (unconditional across BYOK, local, SaaS, and Enterprise)."""
    state = _budget_var.get()
    if state is not None:
        state.check()


def after_token_budget_call(input_tokens: int, output_tokens: int) -> None:
    """Debit actual prompt + completion tokens against the active per-task ceiling."""
    state = _budget_var.get()
    if state is not None:
        total = max(0, int(input_tokens or 0)) + max(0, int(output_tokens or 0))
        state.record(total)


__all__ = [
    "TaskTokenBudgetExceededError",
    "after_token_budget_call",
    "before_token_budget_call",
    "current_token_budget",
    "prior_execution_tokens",
    "remaining_token_budget",
    "token_budget_scope",
]
