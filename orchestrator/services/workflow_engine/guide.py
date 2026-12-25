"""PRD-320 US-203: what Auto has to know to write a workflow: how a file is written, and what this workspace has to put in one."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.core import Agent
from services.workflow_engine import standing, words
from services.workflow_engine.agents import cannot_take_a_step
from services.workflow_engine.checks import checks_here
from services.workflow_engine.format.kinds import said

ACTIVE = "active"
MOST_AGENTS = 60


@lru_cache(maxsize=1)
def _how() -> str:
    return (Path(__file__).parent / "guide.md").read_text(encoding="utf-8")


def guide(db: Session, workspace_id: UUID) -> str:
    return f"{_how()}\n# What this workspace has\n\n**Checks**\n{_checks(db, workspace_id)}\n\n**Agents:** {_agents(db, workspace_id)}\n\n**Standing rules that are on:** {_rules(db, workspace_id)}\n"


def _checks(db: Session, workspace_id: UUID) -> str:
    def parts(kinds) -> str:
        return ", ".join(f"{name} ({said(kind)})" for name, kind in kinds.items())
    return "\n".join(f"- `{name}`: {check.title}. Takes {parts(check.takes)}. Gives {parts(check.gives)}."
                     + (" It changes something outside." if check.changes else "") + (" An approval can be read from it." if check.ticket else "") for name, check in checks_here(db, workspace_id).items())


def _rules(db: Session, workspace_id: UUID) -> str:
    found = [one for one in standing.listed(db, workspace_id) if one["on"] and not one["counts_for_nothing"]]
    return "".join(f"\n- `{one['name']}`: says yes to: {one['covers']}. Until {words.moment(one['ends_at'])}." for one in found) or "none"


def _agents(db: Session, workspace_id: UUID) -> str:
    found = db.query(Agent).filter(Agent.workspace_id == workspace_id, Agent.status == ACTIVE).order_by(Agent.name).limit(MOST_AGENTS)
    names = [agent.name for agent in found if not cannot_take_a_step(agent, agent.name)]
    return ", ".join(names) or "none yet"
