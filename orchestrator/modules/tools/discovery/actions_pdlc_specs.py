"""PRD-325 Wave 1: Read-only Auto actions for Living Specs and Context Packet previews."""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry

_TAGS = ["pdlc", "living-spec", "context-packet", "read"]


def _register_get_living_spec(registry: ActionRegistry) -> None:
    registry.register(
        ActionDefinition(
            name="platform_get_living_spec",
            description=(
                "Fetch and verify a workspace-scoped living_spec@1 Deliverable by its UUID, returning "
                "canonical metadata, SHA-256 digest verification, REQ/AC traceability report, and "
                "GDPR-safe consumer projections (coding brief without other_text, blind verifier checklist, "
                "PR review rubric, Change Proof matrix). Read-only."
            ),
            category="pdlc",
            parameters={
                "type": "object",
                "properties": {
                    "deliverable_id": {
                        "type": "string",
                        "description": "UUID of the living_spec Deliverable in the current workspace.",
                    },
                },
                "required": ["deliverable_id"],
            },
            permission_level="read",
            requires_confirmation=False,
            tags=_TAGS,
            examples=[
                "show living spec 11111111-1111-1111-1111-111111111111",
                "check the REQ and AC traceability for this living spec",
                "get the blind verifier checklist from my living spec",
            ],
        )
    )


def _register_preview_context_packet(registry: ActionRegistry) -> None:
    registry.register(
        ActionDefinition(
            name="platform_preview_context_packet",
            description=(
                "Compile a read-only, deterministic Progressive-Disclosure Context Packet preview from "
                "supplied base-ref file snapshots, touched paths, and spec text. Enforces the hard token "
                "ceiling (default 12,000 cl100k_base tokens), 35% neighbor share cap, pre-output secret "
                "redaction, and returns the auditable ContextManifest (packet_sha256, included/truncated/excluded)."
            ),
            category="pdlc",
            parameters={
                "type": "object",
                "properties": {
                    "task_id": {"type": "string", "description": "Optional identifier for the preview manifest."},
                    "base_ref": {"type": "string", "description": "Protected base branch or SHA (default 'main')."},
                    "spec_text": {"type": "string", "description": "Tier 1 spec or ticket summary text."},
                    "touched_files": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of target repository paths.",
                    },
                    "files": {
                        "type": "object",
                        "description": "Mapping of relative file paths to base-ref UTF-8 contents.",
                    },
                    "token_budget": {
                        "type": "integer",
                        "minimum": 100,
                        "maximum": 64000,
                        "description": "Hard token budget ceiling (default 12,000).",
                    },
                },
                "required": ["touched_files"],
            },
            permission_level="read",
            requires_confirmation=False,
            tags=_TAGS,
            examples=[
                "preview a context packet for orchestrator/services/pdlc/risk.py",
                "check the token budget and manifest for this context packet",
                "show what files fit inside a 12000 token context packet",
            ],
        )
    )


def register_pdlc_spec_actions(registry: ActionRegistry) -> None:
    """Register read-only Living Spec and Context Packet Auto actions."""
    _register_get_living_spec(registry)
    _register_preview_context_packet(registry)


__all__ = ["register_pdlc_spec_actions"]
