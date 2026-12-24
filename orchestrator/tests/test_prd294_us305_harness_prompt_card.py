"""PRD-294 US-305 (the card) — a HARNESS prompt change's Approvals card shows the evidence, the diff and the test.

``services.harness_prompt_card`` builds the prescription's ``evidence`` from the evidence HARNESS acted on, the
draft's finished test and ``prompt_history.line_diff``; ``harness_cards.question`` puts its blocks after "Why":

* the evidence: which cases failed on the live version, on which model, and the link to that run's result in
  the re-test ticket's form (``/settings/prompts?prompt=<slug>&run=<run id>``);
* the draft's test: cases run, passes and failures on each side, answers changed, cost, and its link;
* the diff, live → draft: removed lines ``- ``, added lines ``+ ``, cut at ``DIFF_LINES_SHOWN``.

Approve, deny and drift are pinned end to end in tests/test_prd294_us305_harness_prompt_apply.py; here the
raised card's own text is read back from Postgres. The pure cases need no database.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS

from core.services.prompt_history import line_diff
from services import harness_cards
from services import harness_prompt_card as card
from services import harness_prompt_change as hpcx
from tests.helpers_prd294_harness_prompts import ROUTE, ROUTE_LABEL
from tests.helpers_prd294_prompts import SLUG, db_session, filled  # noqa: F401 - db_session is a fixture
from tests.test_prd294_us305_harness_prompt_apply import (  # noqa: F401 - fixtures used by name
    DIAGNOSIS, GRANT_ROWS, LIVE, DRAFT, RUN, _quiet, _rows, home,
)

EVIDENCE_RUN = uuid.UUID("00000000-0000-0000-0000-0000000e0294")
TEST_RUN = uuid.UUID("00000000-0000-0000-0000-0000000d0294")
WHY_FAILED = "The answer does not name the agent"
SETTINGS = harness_cards.CardSettings(heartbeat_max_met=0.2, reference_weeks=4, ttl_seconds=86400)


def _summary(failed: int = 1, retest: bool = True) -> dict:
    """What ``PromptEvidence.summary`` gives: a re-test in which ``failed`` of 3 cases failed on version 1."""
    return {"slug": SLUG, "run_id": str(EVIDENCE_RUN), "route": ROUTE_LABEL, "retest": retest, "live_version": LIVE,
            "cases_run": 3, "failed": [{"name": f"case {n}", "why": WHY_FAILED} for n in range(1, failed + 1)]}


def _test_run() -> NS:
    """The draft's finished test: 3 cases; the draft passed 3, the live version 1; 2 answers changed."""
    return NS(id=TEST_RUN, cases_run=3, draft_passed=3, draft_failed=0, live_passed=1, live_failed=2,
              answers_changed=2, total_cost=0.0123, **ROUTE)


def _evidence(base: str = "Keep it short.\nName the agent.", draft: str = "Keep it short.\nAlways name {x}.",
              **summary) -> dict:
    return card.card_evidence(_summary(**summary), _test_run(), line_diff(base, draft), DRAFT)


def _rx(evidence=None) -> dict:
    return hpcx.prompt_prescription(RUN, 1, slug=SLUG, draft_version=DRAFT, live_version=LIVE,
                                    rationale="Version 1 failed 1 of 3 cases.", evidence=evidence)


def test_the_card_names_the_failed_cases_the_model_and_the_link_to_the_evidence():
    lines = card.card_lines(_evidence())

    assert lines[0] == (f"Evidence: 1 of 3 cases failed on version 1, on {ROUTE_LABEL}, in a run the system started "
                        f"on the same words. Its result: /settings/prompts?prompt={SLUG}&run={EVIDENCE_RUN}")
    assert lines[1] == f"- case 1: {WHY_FAILED}"


def test_the_card_gives_the_drafts_test_result_and_its_link():
    lines = card.card_lines(_evidence())

    assert lines[2] == (f"HARNESS's test of version 2 against version 1, on {ROUTE_LABEL}: 3 cases; version 2 passed 3 "
                        "and failed 0; version 1 passed 1 and failed 2; 2 answers changed; it cost $0.0123. "
                        f"Its result: /settings/prompts?prompt={SLUG}&run={TEST_RUN}")


def test_the_card_shows_the_diff_live_to_draft_with_only_the_changed_lines():
    lines = card.card_lines(_evidence())

    assert lines[3:] == ("What changes, version 1 → version 2 (- removed, + added):",
                         "- Name the agent.", "+ Always name {x}.")


def test_a_person_test_is_named_as_such_and_long_lists_are_cut():
    many = "\n".join(f"line {n}" for n in range(card.DIFF_LINES_SHOWN + 5))
    lines = card.card_lines(_evidence(base="", draft=many, failed=card.CASES_SHOWN + 2, retest=False))

    assert "in a test of another draft against it" in lines[0]
    assert lines[card.CASES_SHOWN + 1] == "- and 2 more"
    assert lines[-1] == "… and 5 more changed lines: Compare in Settings > Prompts shows them all."
    assert sum(1 for line in lines if line.startswith("+ line ")) == card.DIFF_LINES_SHOWN


def test_the_question_puts_the_evidence_test_and_diff_between_why_and_approve():
    blocks = card.card_lines(_evidence())

    lines = harness_cards.question(_rx(_evidence()), DIAGNOSIS, SETTINGS).split("\n")

    assert lines[0].startswith("Change: ") and lines[1].startswith("Why: ")
    assert tuple(lines[2:2 + len(blocks)]) == blocks
    assert [line.split(":")[0] for line in lines[2 + len(blocks):]] == ["If you approve", "If it goes wrong",
                                                                         "Expires"]


def test_a_card_with_no_evidence_keeps_its_five_parts():
    assert card.card_lines({}) == () and card.card_lines(None) == ()
    assert len(harness_cards.question(_rx(), DIAGNOSIS, SETTINGS).split("\n")) == 5


def test_the_raised_card_holds_the_evidence_the_diff_and_the_test(db_session, home):  # noqa: F811
    evidence = _evidence(base=filled(), draft=filled(extra=" Be brief."))

    raised = hpcx.propose(db_session, home.ws, RUN, 1, slug=SLUG, draft_version=DRAFT, live_version=LIVE,
                          rationale="Version 1 failed 1 of 3 cases.", diagnosis=DIAGNOSIS, evidence=evidence)

    assert raised.pending == 1
    (grant,) = _rows(db_session, home, GRANT_ROWS)
    question = grant["question_md"]
    assert f"/settings/prompts?prompt={SLUG}&run={EVIDENCE_RUN}" in question
    assert f"- case 1: {WHY_FAILED}" in question
    assert "version 2 passed 3 and failed 0; version 1 passed 1 and failed 2" in question
    assert f"/settings/prompts?prompt={SLUG}&run={TEST_RUN}" in question
    assert f"- {filled()}\n+ {filled(extra=' Be brief.')}" in question
