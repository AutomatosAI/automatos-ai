"""EXP-012 (IDEA-041) spike tests: Grill-Me Decision Interview validation & strict #1045 neutrality guard."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from core.models.approval_grants import (
    APPROVING_MARKERS,
    KIND_APPROVAL,
    KIND_QUESTION,
    SUBJECT_BOARD_TASK,
    SUBJECT_PLAYBOOK_RUN,
)
from core.services.decision_interview import (
    InterviewPolicyError,
    build_interview_details,
    format_interview_answers,
)


def test_build_and_format_multi_question_interview_for_planning_question():
    grant = NS(kind=KIND_QUESTION, subject_type=SUBJECT_BOARD_TASK, details={})
    block = build_interview_details(
        grant,
        [
            {
                "id": "auth",
                "prompt": "Which auth mode?",
                "options": [
                    {"label": "OIDC + SCIM", "recommended": True, "rationale": "Matches enterprise IdP."},
                    {"label": "Local API key"},
                ],
            },
            {
                "id": "targets",
                "prompt": "Target surfaces?",
                "multi_select": True,
                "options": [{"label": "Web"}, {"label": "CLI", "recommended": True}],
            },
        ],
    )
    assert block["mode"] == "interview"
    assert len(block["questions"]) == 2
    md = format_interview_answers(
        block,
        {
            "auth": {"selected": ["OIDC + SCIM"]},
            "targets": {"selected": ["Web", "CLI"], "other": "Automatos Go"},
        },
    )
    assert "- **auth** (Which auth mode?): OIDC + SCIM" in md
    assert "- **targets** (Target surfaces?): Web; CLI; Other: Automatos Go" in md


def test_recommended_interview_is_strictly_forbidden_on_approvals_and_approval_like_questions():
    questions = [{"id": "q1", "prompt": "Proceed?", "options": [{"label": "Approve", "recommended": True}]}]

    # Security approval hold (kind='approval') is rejected.
    with pytest.raises(InterviewPolicyError, match="forbidden on security approvals"):
        build_interview_details(NS(kind=KIND_APPROVAL, subject_type=SUBJECT_BOARD_TASK, details={}), questions)

    # Every approval-like question marker (PRD-292 / #1045) is rejected.
    for marker in APPROVING_MARKERS:
        grant = NS(kind=KIND_QUESTION, subject_type=SUBJECT_BOARD_TASK, details={marker: True})
        with pytest.raises(InterviewPolicyError, match="#1045"):
            build_interview_details(grant, questions)

    # Non-question subject (e.g. playbook_run) is rejected.
    with pytest.raises(InterviewPolicyError, match="non-question subjects"):
        build_interview_details(NS(kind=KIND_QUESTION, subject_type=SUBJECT_PLAYBOOK_RUN, details={}), questions)

    # Single-select cannot mark two options recommended.
    bad_two_recs = [
        {"id": "q1", "prompt": "Pick one", "options": [{"label": "A", "recommended": True}, {"label": "B", "recommended": True}]}
    ]
    with pytest.raises(InterviewPolicyError, match="at most one"):
        build_interview_details(NS(kind=KIND_QUESTION, subject_type=SUBJECT_BOARD_TASK, details={}), bad_two_recs)
