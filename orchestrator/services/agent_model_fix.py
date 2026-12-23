"""The one-press fix for an agent that cannot run (PRD-287 §4.7, US-405).

When some provider can be called, the fix offered is that provider's suggested model (R12): the agent's own
provider's when it can take it, else the first in the registry's order. A suggested model is offered only
when the save would take it, judged by the rules the saves apply (``model_choice.BARS``: the install lock,
the workspace's row of it, Auto's seat lists for Auto, the owner's limit, a deployment's key, the callable
rule), and only when it does tool calling, as an agent's tools need (D6, R14). A fix a save would refuse is
not offered. It covers an install whose only keys are its own, where no key is saved and §4.6 never runs.

What it reads, once for the whole list: the install's active suggested rows, the workspace's rows of them,
and for Auto's seat the platform's orchestrator lists. Nothing per agent.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from core.llm.model_policy_install import current_install_policy
from core.llm.no_key import provider_label
from core.llm.suggested_models import ACTIVE
from core.models.core import LLMModel
from services.agents_cannot_run import AgentModel, AgentRunState, WorkspaceRead
from services.model_catalog_read import workspace_rows
from services.model_choice import (
    PURPOSE_AGENT,
    PURPOSE_AUTO,
    ChoiceRules,
    auto_lists_for,
    not_choosable_reason,
    tool_calling_note,
)


@dataclass(frozen=True)
class Fix:
    """The model the fix moves an agent to. ``row`` is its catalogue row, for the move; never answered."""

    provider: str
    model_id: str
    display_name: str
    row: Any = field(default=None, compare=False, repr=False)

    @property
    def provider_label(self) -> str:
        return provider_label(self.provider)


def suggested_rows(db: Session) -> List[LLMModel]:
    """The install's active suggested models, one per provider at most, in one query."""
    return (db.query(LLMModel)
            .filter(LLMModel.is_suggested.is_(True), LLMModel.status == ACTIVE, LLMModel.workspace_id.is_(None))
            .all())


def _in_registry_order(rows: Sequence[LLMModel], access: Mapping[str, Any]) -> List[LLMModel]:
    order = {slug: index for index, slug in enumerate(access)}
    return sorted(rows, key=lambda row: (order.get(row.serving_provider, len(order)), row.serving_provider))


def _takes(row: LLMModel, rules: ChoiceRules) -> bool:
    """Would a save of ``row`` for this purpose pass, and can it use an agent's tools?"""
    return not_choosable_reason(row, rules) is None and tool_calling_note(row, rules.purpose) is None


def offered_models(db: Session, workspace_id: Any, read: WorkspaceRead,
                   purposes: Sequence[str]) -> Dict[str, Tuple[LLMModel, ...]]:
    """For each purpose (Auto's seat, an agent), the suggested models a save would take, in the registry's
    order. Reads the suggested rows, the workspace's rows of them and (for Auto) the two lists, once."""
    rows = _in_registry_order(suggested_rows(db), read.access)
    if not rows:
        return {purpose: () for purpose in purposes}
    own_rows = workspace_rows(db, workspace_id, [row.id for row in rows])
    lock = current_install_policy()
    offered: Dict[str, Tuple[LLMModel, ...]] = {}
    for purpose in purposes:
        rules = ChoiceRules(purpose=purpose, access=read.access, workspace_rows=own_rows,
                            auto_lists=auto_lists_for(purpose), lock=lock, limited=read.limited)
        offered = {**offered, purpose: tuple(row for row in rows if _takes(row, rules))}
    return offered


def fix_for(named: AgentModel, offered: Sequence[LLMModel]) -> Optional[Fix]:
    """The agent's fix: its own provider's suggested model when offered, else the first offered; never the
    model it is on. None when nothing is offered."""
    candidates = [row for row in offered if (row.serving_provider, row.model_id) != (named.provider, named.model_id)]
    own = [row for row in candidates if row.serving_provider == named.provider]
    chosen = (own or candidates or [None])[0]
    if chosen is None:
        return None
    return Fix(provider=chosen.serving_provider, model_id=chosen.model_id,
               display_name=chosen.display_name or chosen.model_id, row=chosen)


def fixes(db: Session, workspace_id: Any, read: WorkspaceRead,
          states: Sequence[AgentRunState]) -> Dict[int, Optional[Fix]]:
    """The fix for each agent that cannot run, by its id."""
    stopped = [state for state in states if state.cannot_run]
    if not stopped:
        return {}
    purposes = sorted({PURPOSE_AUTO if state.agent.is_auto else PURPOSE_AGENT for state in stopped})
    offered = offered_models(db, workspace_id, read, purposes)
    return {state.agent.agent_id: fix_for(state.agent, offered[PURPOSE_AUTO if state.agent.is_auto
                                                               else PURPOSE_AGENT])
            for state in stopped}


__all__ = ["Fix", "fix_for", "fixes", "offered_models", "suggested_rows"]
