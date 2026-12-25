"""PRD-299 wave 4: the Playbook reads' definitions.

- ``LIST_PLAYBOOKS_PARAMETERS``: platform_list_playbooks' parameters, the filters the Playbook list routes take
  (``playbook_list``). The action itself is registered where it always was (``actions_playbooks.py``).
- ``platform_get_playbook_stats``: how the workspace's Playbooks are doing (``handlers_playbook_stats``).
"""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry
from .playbook_list import MOST_LISTED, SEARCH_CHARS, SORTS

LIST_PLAYBOOKS_DESCRIPTION = (
    "List the playbooks (agent steps that run again and again) in the workspace with names, triggers, timers and step counts. "
    "Filters: featured, public_only, search (words in the name or description), sort_by, limit and offset "
    "(the answer then gives total); with_tag_counts adds how many playbooks carry each tag. Use when the user "
    "asks about their playbooks or automations. For workflows, which have checks and approvals, use "
    "platform_list_workflows. For details of ONE playbook, use "
    "platform_get_playbook instead."
)

LIST_PLAYBOOKS_PARAMETERS = {
    "type": "object",
    "properties": {
        "status_filter": {
            "type": "string",
            "enum": ["active", "inactive", "all"],
            "description": "Kept for older calls; a Playbook has no status, so every value lists the same rows.",
        },
        "featured": {"type": "boolean", "description": "Only featured playbooks."},
        "public_only": {"type": "boolean", "description": "Only public playbooks."},
        "search": {"type": "string", "maxLength": SEARCH_CHARS,
                   "description": "Words in the playbook's name or description."},
        "sort_by": {"type": "string", "enum": list(SORTS),
                    "description": "The order: most popular, newest, most used, best rated, or by name. "
                                   "Defaults to the playbooks' ids."},
        "limit": {"type": "integer", "minimum": 1, "maximum": MOST_LISTED,
                  "description": "At most this many playbooks. Defaults to all of them."},
        "offset": {"type": "integer", "minimum": 0, "maximum": 10_000,
                   "description": "Skip this many playbooks first (for paging)."},
        "with_tag_counts": {"type": "boolean",
                            "description": "Also give tag_counts: each tag and how many listed playbooks carry it."},
    },
    "required": [],
}

PLAYBOOK_STATS_PARAMETERS = {
    "type": "object",
    "properties": {
        "playbook_id": {"type": "integer", "minimum": 1,
                        "description": "One Playbook (its id from platform_list_playbooks). Leave out for the "
                                       "whole workspace."},
        "period": {"type": "string", "enum": ["1d", "7d", "30d", "90d"],
                   "description": "The window for runs, success and duration. Defaults to 30d."},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100,
                  "description": "The most Playbooks in the per-Playbook list, by runs. Defaults to 50."},
    },
    "required": [],
}


def register_playbook_reads_actions(registry: ActionRegistry) -> None:
    """Register platform_get_playbook_stats."""
    registry.register(ActionDefinition(
        name="platform_get_playbook_stats",
        description=(
            "How the workspace's Playbooks are doing. Without playbook_id: how many Playbooks and runs there are, "
            "the run status breakdown, average quality and success, the 10 most used Playbooks, and for each "
            "Playbook its runs, success % and average duration in the period. With playbook_id: that Playbook's "
            "numbers in the period plus its quality score and the improvement suggestions, patterns and "
            "performance its run analyses stored. For one run's details use platform_get_playbook_execution."
        ),
        category="playbooks",
        parameters=PLAYBOOK_STATS_PARAMETERS,
        permission_level="read",
        tags=["playbooks", "stats", "metrics", "quality", "suggestions"],
        examples=["how are my playbooks doing?", "why does the onboarding playbook keep failing?",
                  "which playbook runs the most?"],
    ))


__all__ = ["LIST_PLAYBOOKS_DESCRIPTION", "LIST_PLAYBOOKS_PARAMETERS", "PLAYBOOK_STATS_PARAMETERS",
           "register_playbook_reads_actions"]
