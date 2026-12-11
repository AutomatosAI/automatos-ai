"""PRD-299 Wave 4 (socials): what the owner's card says for a Socials plan action asked in their chat.

``platform_create_social_plan``, ``platform_set_social_plan_status`` and ``platform_run_social_plan_research`` are
owner-only (``owner_only.OWNER_ONLY_ACTIONS``): a plan that starts posting on its timers, a plan resumed or ended,
and a research run on the workspace's model each wait for the owner's click when Auto asks for them in a person's
chat. The card's lines are what the plan's card names (``social_plan_cards``): the plan, and what will happen
(a new plan's dates, each cadence row and its weekly research; a pause, a resume or an end for good; one research
run now). [] when the call names no plan of the workspace: the ask still stands on its first line.
"""
from __future__ import annotations

from typing import Any, Dict, List

from modules.tools.discovery.card_question_text import value_line


def plan_lines(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> List[str]:
    """One line for each thing the plan's card names (its name, then what will happen)."""
    from modules.tools.discovery.social_plan_cards import plan_card_targets

    found, missing = plan_card_targets(db, workspace_id, action, params)
    if missing:
        return []
    return [value_line(f"'{target.name}' ({target.called})" if target.name else target.called) for target in found]


__all__ = ["plan_lines"]
