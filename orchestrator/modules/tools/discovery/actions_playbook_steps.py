"""platform_add_playbook_step: a step always has the agent that does it (F321, night 9b).

Chat 5247a359: Auto added both steps of "Monday green stock" with ``agent_id: null``,
because this tool said agent_id was "optional — uses default agent if not set". There
is no default agent; the run failed, "steps 1 and 2 have no agent". The tool now asks
for agent_id or agent_name and adds no step without one
(modules/tools/discovery/playbook_staffing.py). It left actions_playbooks.py, whose one
register function is past the length rule.
"""

from .action_registry import ActionDefinition, ActionRegistry
from .agent_refs import agent_id_property

# PRD-298: a review step can send the work back. Shared with platform_update_playbook_step.
REVIEW_GATE_DESCRIPTION = (
    "Makes this step a review: it ends its answer with a verdict (approve, request_changes or escalate; "
    "the run tells it how, so the prompt needs no format instructions). request_changes sends the work "
    "back to an earlier step with the review's feedback and runs on from there, at most max_loops times; "
    "after that, or on escalate or an unreadable verdict, the run stops and asks the owner. "
    '{"send_back_to": <order>, "max_loops": <1-5, default 2>}. send_back_to is the ORDER of the earlier '
    "agent step that redoes the work, as platform_get_playbook shows it in each step's 'order' (step 1 is "
    "the first step), never a 0-based index. A review step's error_handling cannot be skip. The verdict "
    "only routes the run: it approves, merges or deploys nothing."
)
# platform_update_playbook_step's order: it moves the step (handlers: playbook_step_gates.steps_with_moved).
MOVE_STEP_ORDER_DESCRIPTION = (
    "Moves the step: its new 0-based place in the order the steps run (0 puts it first; a place past the "
    "end puts it last). The other steps keep their sequence around it and every step is numbered again by "
    "its place, so the orders platform_get_playbook shows change; each review gate stays on its step and "
    "keeps naming the same step. A review_gate set in the same call names its step by the orders shown "
    "before the move. Not a step's order: review_gate's send_back_to is that. The reply's step_index is "
    "the step's index after the move."
)
REVIEW_GATE_PROPERTIES = {
    "send_back_to": {"type": "integer", "description": "Order of the earlier step that redoes the work."},
    "max_loops": {"type": "integer", "description": "How many times it may send the work back (1-5, default 2)."},
}

_ADD_PLAYBOOK_STEP_PARAMETERS = {
    "type": "object",
    "properties": {
        "playbook_id": {
            "type": "integer",
            "description": "ID of the playbook to add the step to.",
        },
        "prompt_template": {
            "type": "string",
            "description": "The prompt template for this step. Supports {input.*} and {steps[N].*} variable substitution.",
        },
        "agent_id": agent_id_property("The agent that does this step. Give it, or agent_name: there is no "
                                      "default agent, and a step with none is not added"),
        "agent_name": {
            "type": "string",
            "description": ("The agent's name or job title as the owner said it (e.g. 'Inventory Watchdog'), "
                            "when agent_id isn't given. Exactly one agent must answer to it; if none or "
                            "several do, nothing is added and the agents are listed."),
        },
        "order": {
            "type": "integer",
            "description": ("Where to put the step: its 0-based position in the step list (0 puts it "
                            "first). Defaults to the end. Not a step's order: review_gate's send_back_to is that."),
        },
        "error_handling": {
            "type": "string",
            "enum": ["stop", "skip", "retry"],
            "description": "What to do if this step fails. Defaults to 'stop'.",
        },
        "output_key": {
            "type": "string",
            "description": "Key name to store this step's output under (for referencing in later steps).",
        },
        "review_gate": {"type": "object", "properties": REVIEW_GATE_PROPERTIES, "description": REVIEW_GATE_DESCRIPTION},
    },
    "required": ["playbook_id", "prompt_template"],
}


def register_add_playbook_step_action(registry: ActionRegistry) -> None:
    """platform_add_playbook_step."""
    registry.register(ActionDefinition(
        name="platform_add_playbook_step",
        description=(
            "Append a new step to an existing playbook. Each step has a prompt template and "
            "the agent that does it (agent_id or agent_name): a step with no agent can't "
            "run, so none is added without one. Steps execute sequentially; a step with a review_gate "
            "can send the work back to an earlier step."
        ),
        category="playbooks",
        parameters=_ADD_PLAYBOOK_STEP_PARAMETERS,
        permission_level="write",
        requires_confirmation=False,
        tags=["playbooks", "steps", "add", "write"],
        examples=[
            "add a step to playbook 3 that summarizes the results",
            "add a code review step to the bug triage playbook",
        ],
    ))
