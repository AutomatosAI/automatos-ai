"""PRD-328: ATIF v2.0 trajectory interchange, redaction, normalization, and storage."""
from __future__ import annotations

from services.trajectories.atif_v2 import (
    ATIF_SCHEMA_VERSION,
    Action,
    ActionError,
    AgentInfo,
    ApprovalInfo,
    CanonicalAction,
    MediaSource,
    Metrics,
    ModelInfo,
    OutputContentPart,
    Step,
    StepContentPart,
    Trajectory,
    TrajectoryDocument,
    ValidationFinding,
    consolidate_events,
    dump_atif_jsonl,
    load_atif_jsonl,
    validate_atif_jsonl,
)
from services.trajectories.normalizer import AutomatosActionNormalizer, normalize_document_actions
from services.trajectories.redaction import redact_json_value, redact_jsonl_lines, scrub_text_bounded

__all__ = [
    "ATIF_SCHEMA_VERSION",
    "Action",
    "ActionError",
    "AgentInfo",
    "ApprovalInfo",
    "AutomatosActionNormalizer",
    "CanonicalAction",
    "MediaSource",
    "Metrics",
    "ModelInfo",
    "OutputContentPart",
    "Step",
    "StepContentPart",
    "Trajectory",
    "TrajectoryDocument",
    "ValidationFinding",
    "consolidate_events",
    "dump_atif_jsonl",
    "load_atif_jsonl",
    "normalize_document_actions",
    "redact_json_value",
    "redact_jsonl_lines",
    "scrub_text_bounded",
    "validate_atif_jsonl",
    "compute_workspace_trajectory_analytics",
    "diagnose_trajectory_record",
    "extract_compound_learnings_from_trajectory",
]
from services.trajectories.analytics import compute_workspace_trajectory_analytics
from services.trajectories.harness_bridge import (
    diagnose_trajectory_record,
    extract_compound_learnings_from_trajectory,
)
