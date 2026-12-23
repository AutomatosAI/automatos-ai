"""PRD-299 wave 4: one run of a Playbook, analysed, cancelled or run again (``handlers_playbook_runs``)."""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry

_PLAYBOOK = {"type": "integer", "minimum": 1, "description": "The Playbook's id."}
_RUN = {"type": "string", "maxLength": 64,
        "description": "The run: its execution id (exec-... or rerun-...) or its number."}

ANALYZE_PARAMETERS = {
    "type": "object",
    "properties": {
        "playbook_id": _PLAYBOOK,
        "execution_id": _RUN,
        "analyses": {"type": "array", "items": {"type": "string", "enum": ["learning", "quality"]},
                     "minItems": 1, "maxItems": 2, "uniqueItems": True,
                     "description": "Which analyses to run. Defaults to both."},
    },
    "required": ["playbook_id", "execution_id"],
}

CANCEL_PARAMETERS = {
    "type": "object",
    "properties": {"playbook_id": _PLAYBOOK, "execution_id": _RUN},
    "required": ["playbook_id", "execution_id"],
}

RERUN_PARAMETERS = {
    "type": "object",
    "properties": {
        "playbook_id": _PLAYBOOK,
        "execution_id": {**_RUN, "description": "The run to repeat: its execution id or its number."},
        "step_overrides": {
            "type": "object", "maxProperties": 30,
            "additionalProperties": {"type": "object", "additionalProperties": False, "required": ["prompt_template"],
                                     "properties": {"prompt_template": {"type": "string", "minLength": 1,
                                                                        "maxLength": 20000}}},
            "description": "For this run only: {step_id: {prompt_template}}.",
        },
    },
    "required": ["playbook_id", "execution_id"],
}


def register_playbook_run_control_actions(registry: ActionRegistry) -> None:
    """Register platform_analyze_playbook_execution, platform_cancel_playbook_execution and
    platform_rerun_playbook_execution."""
    registry.register(ActionDefinition(
        name="platform_analyze_playbook_execution",
        description=(
            "Analyse one finished run of a Playbook and store the result on the Playbook. 'learning' finds failure, "
            "slow-step, empty-output, retry and missing-input patterns and suggests prompt, model or tool changes. "
            "'quality' scores completeness, accuracy, efficiency, reliability and cost, grades the run and lists "
            "its bottlenecks, and folds the score into the Playbook's quality score. Both run by default, and "
            "quality then uses the learning result. Read stored results later with platform_get_playbook_stats."
        ),
        category="playbooks", parameters=ANALYZE_PARAMETERS, permission_level="write",
        tags=["playbooks", "runs", "analyse", "quality", "learning"],
        examples=["why did the last onboarding run fail?", "score the quality of run exec-1a2b3c4d5e6f"],
    ))
    registry.register(ActionDefinition(
        name="platform_cancel_playbook_execution",
        description=(
            "Stop a Playbook run that is pending or running. Its card and its session step tickets are cancelled "
            "with it. A run that has already finished is answered so and left as it is."
        ),
        category="playbooks", parameters=CANCEL_PARAMETERS, permission_level="write",
        tags=["playbooks", "runs", "cancel", "stop"],
        examples=["stop that playbook run", "cancel run 412 of the weekly report playbook"],
    ))
    registry.register(ActionDefinition(
        name="platform_rerun_playbook_execution",
        description=(
            "Run a Playbook again from an earlier run: same inputs, linked to the run it repeats, optionally with a "
            "different prompt for some steps for this run only (the Playbook itself is not changed). The "
            "workspace's approval policy decides whether it starts now or waits for approval. To start a fresh run "
            "with new inputs use platform_execute_playbook."
        ),
        category="playbooks", parameters=RERUN_PARAMETERS, permission_level="write",
        tags=["playbooks", "runs", "rerun", "retry"],
        examples=["run that again", "rerun the last failed run with a shorter prompt in step 2"],
    ))


__all__ = ["ANALYZE_PARAMETERS", "CANCEL_PARAMETERS", "RERUN_PARAMETERS", "register_playbook_run_control_actions"]
