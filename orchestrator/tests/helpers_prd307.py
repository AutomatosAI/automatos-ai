"""PRD-307 Wave 1: shared helpers for the tests of a workspace's spending limit, on the real database.

A test file defines a module-scoped ``engine`` fixture on ``get_database_url()`` (conftest's ``new_session`` binds to
it). The gate, the ledger's write and the holds open their own sessions through ``SessionLocal``, on the same
database, so what a test commits they see.

- ``known_price``: every model costs $1 for 1,000 tokens written and nothing for the prompt, and the checks of the
  gate that are not the spending limit's are out of the way. ``manager`` reserves $1 a call (``max_tokens``).
- ``Provider``: a model client that writes ``cost`` dollars' worth of tokens, may take ``seconds``, or fails.
- ``call``: one model call through the real ``LLMManager``, with its ledger write finished when it returns.
- ``at_the_limit``: $1 spent of a daily limit of $1, without a call. ``..._on`` do it on the caller's session.
- ``set_limit``, ``spent``, ``reservations``, ``usage_rows``: the rows, written and read past the code under test.
"""
from __future__ import annotations

import asyncio
import uuid
from contextlib import contextmanager
from decimal import Decimal
from types import SimpleNamespace as NS
from typing import Any, Iterator, List, Optional
from uuid import UUID

from sqlalchemy import event, text

from core import best_effort
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.manager import LLMManager
from services.budgets import known, notices, store
from tests.helpers_audit_rows import remove_workspace_audit

MESSAGES = [{"role": "user", "content": "What is on the board today?"}]
CALL_TOKENS = 1_000
DOLLAR_A_CALL = {"input_per_1k": 0.0, "output_per_1k": 1.0, "tier": "paid", "source": "route", "multiplier": 1.0}
NO_PRICE = {"input_per_1k": 0.0, "output_per_1k": 0.0, "tier": "paid", "source": "none", "multiplier": 1.0}
SPENDING_TABLES = ("workspace_budget", "budget_reservations", "budget_alert_events")
SETTLED_SECONDS = 5


def database_engine() -> Any:
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    return create_engine(get_database_url(), pool_pre_ping=True)


def make_workspace(new_session: Any, name: str = "prd307") -> UUID:
    ws = uuid.uuid4()
    s = new_session()
    s.execute(text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), :name)"),
              {"id": str(ws), "name": name})
    s.commit()
    s.close()
    return ws


def drop_workspace(new_session: Any, ws: UUID, tables: tuple = ()) -> None:
    """The workspace with the rows its calls left; its limits go with it (ON DELETE CASCADE)."""
    best_effort.drain(SETTLED_SECONDS)
    s = new_session.sweep()
    remove_workspace_audit(s, ws)
    for table in (*tables, "llm_usage"):
        s.execute(text(f"DELETE FROM {table} WHERE workspace_id = CAST(:id AS uuid)"), {"id": str(ws)})
    s.execute(text("DELETE FROM workspaces WHERE id = CAST(:id AS uuid)"), {"id": str(ws)})
    s.commit()
    s.close()


def start_again() -> None:
    """Forget what this process knows of every limit and notice, as a new process does."""
    known.forget_all()
    notices.forget_all()


def known_price(monkeypatch: Any, price: Optional[dict] = None) -> None:
    monkeypatch.setattr("core.llm.usage_tracker.resolve_price", lambda *_a, **_k: dict(price or DOLLAR_A_CALL))
    monkeypatch.setattr("core.llm.call_checks.refuse_a_call_it_may_not_make", lambda *_a, **_k: None)
    monkeypatch.setattr(LLMManager, "_call_budget", lambda self: self.config.max_tokens)


def notices_sent(monkeypatch: Any, people: tuple = (7,)) -> List[NS]:
    """Every notice the owners and admins (``people``) are sent, at the dispatcher."""
    from core.services.notification_dispatcher import NotificationDispatcher

    sent: List[NS] = []

    async def _dispatch(self: Any, **kwargs: Any) -> dict:
        sent.append(NS(**kwargs))
        return {"dispatched_to": ["in_app"]}

    monkeypatch.setattr(NotificationDispatcher, "dispatch", _dispatch)
    monkeypatch.setattr("services.push.recipients.workspace_admins", lambda _db, _ws: list(people))
    return sent


class Provider:
    """A model client: writes ``cost`` dollars' worth of tokens after ``seconds``, or raises ``fails``."""

    def __init__(self, cost: float = 1.0, *, seconds: float = 0.0, fails: Optional[Exception] = None) -> None:
        self.cost, self.seconds, self.fails = cost, seconds, fails
        self.calls = 0

    async def generate_response(self, _messages: Any, _tools: Any = None, **_kwargs: Any) -> NS:
        self.calls += 1
        await asyncio.sleep(self.seconds)
        return self._answer()

    def generate_response_sync(self, _messages: Any) -> NS:
        self.calls += 1
        return self._answer()

    def _answer(self) -> NS:
        if self.fails is not None:
            raise self.fails
        return NS(content="Two tickets.", tool_calls=[], finish_reason="stop", model="gpt-4o", provider="openai",
                  usage={"prompt_tokens": 0, "completion_tokens": int(self.cost * 1_000)})


def manager(ws: Any, provider: Any, *, own_key: bool = True) -> LLMManager:
    built = LLMManager(config=LLMConfig(provider=LLMProvider.OPENAI, model="gpt-4o", api_key="made-up-key",
                                        max_tokens=CALL_TOKENS), workspace_id=ws, is_byok=own_key)
    built.provider = provider
    return built


def call(built: LLMManager) -> Any:
    try:
        return asyncio.run(built.generate_response(MESSAGES))
    finally:
        assert best_effort.drain(SETTLED_SECONDS)


_SET_LIMIT = text(
    "INSERT INTO workspace_budgets (workspace_id, daily_limit_usd, monthly_limit_usd, hard_stop, "
    "fail_closed_on_error) VALUES (CAST(:ws AS uuid), :daily, :monthly, :stop, :closed) "
    "ON CONFLICT (workspace_id) DO UPDATE SET daily_limit_usd = :daily, monthly_limit_usd = :monthly, "
    "hard_stop = :stop, fail_closed_on_error = :closed")


def limit_on(db: Any, ws: UUID, *, daily: Any = None, monthly: Any = None, hard_stop: bool = True,
             fail_closed: bool = True) -> None:
    """The workspace's limits as a row on the caller's session, not committed. This process forgets what it knew."""
    db.execute(_SET_LIMIT, {"ws": str(ws), "daily": daily, "monthly": monthly, "stop": hard_stop,
                            "closed": fail_closed})
    known.forget(ws)


def at_the_limit_on(db: Any, ws: UUID) -> None:
    """A daily limit of $1 with $1 spent today, on the caller's session, not committed."""
    limit_on(db, ws, daily=1)
    store.add_spend(db, ws, store.database_now(db), Decimal(1), 0)


def set_limit(new_session: Any, ws: UUID, **limits: Any) -> None:
    """``limit_on`` committed, as another process saves it."""
    s = new_session()
    limit_on(s, ws, **limits)
    s.commit()
    s.close()
    known.forget(ws)


def at_the_limit(new_session: Any, ws: UUID) -> None:
    s = new_session()
    at_the_limit_on(s, ws)
    s.commit()
    s.close()
    known.forget(ws)


def read(new_session: Any, statement: str, **params: Any) -> Any:
    s = new_session()
    try:
        return s.execute(text(statement), params).scalar()
    finally:
        s.close()


def spent(new_session: Any, ws: UUID, kind: str = "day") -> Decimal:
    """What every period of ``kind`` holds for the workspace."""
    return Decimal(read(new_session, "SELECT COALESCE(SUM(accrued_usd), 0) FROM workspace_budget_spend "
                                     "WHERE workspace_id = CAST(:ws AS uuid) AND period_kind = :kind",
                        ws=str(ws), kind=kind))


def reservations(new_session: Any, ws: UUID) -> int:
    return read(new_session, "SELECT count(*) FROM budget_reservations WHERE workspace_id = CAST(:ws AS uuid)",
                ws=str(ws))


def usage_rows(new_session: Any, ws: UUID) -> int:
    return read(new_session, "SELECT count(*) FROM llm_usage WHERE workspace_id = CAST(:ws AS uuid)", ws=str(ws))


@contextmanager
def spending_queries() -> Iterator[List[str]]:
    """The statements the application sends to the spending limit's tables while the block runs."""
    from core.database.database import engine

    seen: List[str] = []

    def _saw(_conn: Any, _cursor: Any, statement: str, *_rest: Any) -> None:
        if any(table in statement for table in SPENDING_TABLES):
            seen.append(statement)

    event.listen(engine, "before_cursor_execute", _saw)
    try:
        yield seen
    finally:
        event.remove(engine, "before_cursor_execute", _saw)
