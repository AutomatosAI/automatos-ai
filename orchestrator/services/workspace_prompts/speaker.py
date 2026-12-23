"""Whose call a test of a workspace's own prompt makes, and on which model (PRD-307 §4.3)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from sqlalchemy.orm import Session

from core.cli_runtime import is_cli_agent
from core.models.core import Agent
from core.services.prompt_test_route import JUDGE_SERVICE, CallArgs
from services.workspace_default_model import agent_runs_on, workspace_default_route
from services.workspace_prompts.targets import Target

AGENT_SERVICE = "orchestrator"  # the service an agent's own calls are made as
STEP_HAS_NO_AGENT = "This step has no agent in this workspace, so it cannot be tested. Give it one first."


@dataclass(frozen=True)
class Speaker:
    """The agent whose call a test makes, and where that call goes."""

    agent_id: int
    answer: CallArgs
    judge: CallArgs
    asked_here: bool  # it works as a session elsewhere: the workspace's default answers for it


def speaker_of(db: Session, target: Target) -> Optional[Speaker]:
    """The agent the target's words are sent by, and its model now; None for a step with no agent of the workspace."""
    agent_id = target.agent_id if target.step is None else target.steps[target.place].get("agent_id")
    agent = (db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == target.workspace_id).first()
             if agent_id else None)
    if agent is None:
        return None
    default, elsewhere = workspace_default_route(db, target.workspace_id), is_cli_agent(agent.configuration)
    provider, model = default if elsewhere else agent_runs_on(agent.model_config, default)
    return Speaker(agent.id, CallArgs(AGENT_SERVICE, provider or None, model or None),
                   CallArgs(JUDGE_SERVICE, default[0] or None, default[1] or None), elsewhere)


__all__ = ["AGENT_SERVICE", "STEP_HAS_NO_AGENT", "Speaker", "speaker_of"]
