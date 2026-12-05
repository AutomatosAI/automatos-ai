"""PRD-294 US-304 to US-306: the pieces the HARNESS stored-prompt tests share.

A stored prompt with versions (``helpers_prd294_prompts.stored_prompt``), its test cases, and its test runs as
the runner leaves them: one entry per case with each arm's answer, the totals counted from the entries. Names
here never start with ``test``, so pytest collects none of them where they are imported.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, Optional

from core.models.system_prompts import SystemPromptTestCase, SystemPromptTestRun, SystemPromptVersion

ROUTE = {"route_service": "orchestrator", "route_provider": "openai", "route_model": "model-a"}
ROUTE_LABEL = "model-a (openai)"
FAILED_WHY = "The answer does not name the agent"


def version(db, prompt, number: int) -> SystemPromptVersion:
    """The prompt's version ``number``."""
    db.expire_all()
    return (db.query(SystemPromptVersion)
            .filter(SystemPromptVersion.prompt_id == prompt.id, SystemPromptVersion.version_number == number).one())


def a_case(db, prompt, name: str = "names the agent") -> SystemPromptTestCase:
    """One test case of ``prompt``, with one text check."""
    case = SystemPromptTestCase(prompt_id=prompt.id, name=name, input={"task": name}, must_contain=["agent"])
    db.add(case)
    db.flush()
    return case


def an_answer(passed: bool, why: str = FAILED_WHY) -> Dict[str, Any]:
    """One arm's answer to a case, as the runner records it."""
    return {"answer": "An answer", "tool_calls": [], "passed": passed, "error": None,
            "checks": [{"check": "must_contain", "text": "agent", "passed": passed, "why": None if passed else why}]}


def an_entry(name: str, draft_passed: bool, live_passed: Optional[bool] = None,
             why: str = FAILED_WHY) -> Dict[str, Any]:
    """One case's entry in a run's results; ``live_passed`` None: the run had no live arm."""
    live = None if live_passed is None else an_answer(live_passed, why)
    return {"case_id": str(uuid.uuid4()), "name": name, "input": {"task": name},
            "draft": an_answer(draft_passed, why), "live": live, "changed": live_passed is not None}


def _totals(entries: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    rows = list(entries)
    draft = [row["draft"]["passed"] for row in rows]
    live = [row["live"]["passed"] for row in rows if row["live"] is not None]
    return {"cases_run": len(rows), "draft_passed": sum(draft), "draft_failed": len(draft) - sum(draft),
            "live_passed": sum(live), "live_failed": len(live) - sum(live),
            "answers_changed": sum(1 for row in rows if row["changed"])}


def a_run(db, prompt, draft_number: int, live_number: int, *, entries: Iterable[Dict[str, Any]] = (),
          state: str = "done", started_by: Optional[int] = None, started_at: Optional[datetime] = None,
          cost: float = 0.0) -> SystemPromptTestRun:
    """A run of ``prompt``: version ``draft_number`` against ``live_number``, ``state``, with ``entries``."""
    rows = list(entries)
    run = SystemPromptTestRun(
        prompt_id=prompt.id, draft_version_id=version(db, prompt, draft_number).id,
        live_version_id=version(db, prompt, live_number).id, started_by=started_by, state=state,
        started_at=started_at or datetime.utcnow() - timedelta(minutes=5), total_cost=cost, results=rows,
        finished_at=None if state in ("queued", "running") else datetime.utcnow(), **ROUTE, **_totals(rows))
    db.add(run)
    db.flush()
    return run


__all__ = ["FAILED_WHY", "ROUTE", "ROUTE_LABEL", "a_case", "a_run", "an_answer", "an_entry", "version"]
