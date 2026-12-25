"""PRD-320 US-109: what Auto reads when a person asks about their workflows. A workflow is not a Playbook.

It reads only. A person makes, starts and answers one on the Workflows tab: no tool can (rule 1)."""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry


def register_workflow_actions(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_list_workflows",
        description=(
            "List the workspace's workflows, and what each run that is open waits for, on whom and since when. A workflow takes "
            "work through steps, checks and approvals in a fixed order. It is not a playbook: for those use "
            "platform_list_playbooks. Reads only: the answer says where a person makes, starts and approves one."
        ),
        category="workflows",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="read",
        requires_confirmation=False,
        tags=["workflows", "approvals", "read"],
        examples=["list my workflows", "what are my workflows waiting for", "create a workflow"],
    ))
