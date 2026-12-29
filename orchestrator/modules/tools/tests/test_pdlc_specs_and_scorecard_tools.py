"""Registration, schema, and handler-binding tests for PRD-325 PDLC spec & scorecard Auto tools."""

from __future__ import annotations

from modules.tools.discovery.action_registry import ActionRegistry
from modules.tools.discovery.actions_pdlc_specs import register_pdlc_spec_actions
from modules.tools.discovery.handlers_pdlc_specs import PDLC_SPEC_HANDLERS


def test_pdlc_spec_and_scorecard_actions_registered_with_handlers():
    registry = ActionRegistry()
    register_pdlc_spec_actions(registry)

    expected = {
        "platform_get_living_spec": ["deliverable_id"],
        "platform_preview_context_packet": ["touched_files"],
        "platform_get_verification_scorecard": ["run_id"],
    }
    for name, required in expected.items():
        action = registry.get(name)
        assert action is not None, f"{name} missing from registry"
        assert action.permission_level == "read"
        assert action.requires_confirmation is False
        assert action.category == "pdlc"
        assert action.parameters["required"] == required
        assert name in PDLC_SPEC_HANDLERS
        assert callable(PDLC_SPEC_HANDLERS[name])
