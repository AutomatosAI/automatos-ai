"""PRD-294 Wave 2 (US-201, §4.5): the starter test cases are seeded insert-if-absent.

* Every starter case in ``STARTER_CASES`` passes the case routes' own validation: the body (``PromptCaseBody``:
  sizes, one line, at least one check) and the input rule (``case_input_refusal``), unchanged by either.
* On Postgres: after the prompts' seed, the cases' seed writes every starter case, skipping none, each marked
  as the seed's (``seeded_as``, no author); a second run writes nothing.
* A case the seed wrote and a person edited is never rewritten. A slug with no stored prompt, a case whose
  name another case holds and a case whose input does not fit are skipped with a warning.
* The boot leader's "System prompts" stage runs the cases' seed after the prompts' seed.
"""
from __future__ import annotations

import inspect
import logging

import pytest
from sqlalchemy import text

from core.models.system_prompts import PromptCaseBody, SystemPromptTestCase
from core.seeds import leader_stage
from core.seeds import seed_prompt_test_cases as seed
from core.seeds.prompt_test_cases import STARTER_CASES, StarterCase
from core.seeds.seed_system_prompts import seed_system_prompts
from core.services.prompt_contracts.case_input import case_input_keys, case_input_refusal
from tests.helpers_prd294_prompts import SLUG, db_session, stored_prompt  # noqa: F401 - fixtures used by name

INPUT = {key: f"An example {key}" for key in sorted(case_input_keys(SLUG))}


def _case(name: str, **fields) -> StarterCase:
    return StarterCase(name=name, input=fields.pop("input", INPUT), must_contain=("Scout",), **fields)


def _rows(db, prompt_id=None) -> list:
    db.expire_all()
    query = db.query(SystemPromptTestCase)
    return (query.filter(SystemPromptTestCase.prompt_id == prompt_id) if prompt_id else query).all()


def _all_starters():
    return [(slug, case) for slug, cases in STARTER_CASES.items() for case in cases]


@pytest.mark.parametrize("slug,case", _all_starters())
def test_every_starter_case_passes_the_case_routes_own_validation(slug, case):
    body = PromptCaseBody(name=case.name, input=dict(case.input), must_contain=list(case.must_contain),
                          must_not_contain=list(case.must_not_contain), expectation=case.expectation)
    assert case_input_refusal(slug, case.input) is None, f"{slug}: {case.name}"
    assert (body.name, body.input, body.must_contain, body.must_not_contain, body.expectation) == (
        case.name, dict(case.input), list(case.must_contain), list(case.must_not_contain), case.expectation)


def test_the_boot_stage_seeds_the_cases_after_the_prompts():
    source = inspect.getsource(leader_stage._seed_system_prompts)
    assert source.index("seed_system_prompts(db)") < source.index("seed_prompt_test_cases(db)")


def test_every_starter_case_is_seeded_once_after_the_prompts(db_session):  # noqa: F811
    db_session.execute(text("DELETE FROM system_prompt_versions"))
    db_session.execute(text("DELETE FROM system_prompts"))
    db_session.flush()
    seed_system_prompts(db_session)

    first = seed.seed_prompt_test_cases(db_session)

    assert (first.created, first.skipped) == (len(_all_starters()), 0)
    rows = _rows(db_session)
    assert len(rows) == first.created
    assert all(row.seeded_as == row.name and row.created_by is None and row.deleted_at is None for row in rows)
    again = seed.seed_prompt_test_cases(db_session)
    assert (again.created, again.skipped) == (0, 0) and len(_rows(db_session)) == len(rows)


def test_a_seeded_case_a_person_edited_is_never_rewritten(db_session):  # noqa: F811
    prompt = stored_prompt(db_session)
    starters = {SLUG: (_case("Names the agent"),)}
    seed.seed_prompt_test_cases(db_session, starters)
    [row] = _rows(db_session, prompt.id)
    row.must_contain, row.expectation = ["Quill"], "It names Quill."
    db_session.commit()

    assert seed.seed_prompt_test_cases(db_session, starters).created == 0
    assert [(r.must_contain, r.expectation) for r in _rows(db_session, prompt.id)] == [(["Quill"], "It names Quill.")]


def test_what_cannot_be_seeded_is_skipped_with_a_warning(db_session, caplog):  # noqa: F811
    prompt = stored_prompt(db_session)
    db_session.add(SystemPromptTestCase(prompt_id=prompt.id, name="Taken", input=INPUT, must_contain=["Scout"]))
    db_session.flush()
    left_out = {key: value for key, value in INPUT.items() if key != "task"}
    starters = {
        SLUG: (_case("Taken"), _case("Leaves out the task", input=left_out), _case("Fits")),
        "no-such-prompt": (_case("Anything"),),
    }

    with caplog.at_level(logging.WARNING, logger=seed.__name__):
        result = seed.seed_prompt_test_cases(db_session, starters)

    assert (result.created, result.skipped) == (1, 3)
    assert sorted(r.name for r in _rows(db_session, prompt.id)) == ["Fits", "Taken"]
    assert "no-such-prompt" in caplog.text and "no stored prompt" in caplog.text
    assert "'Taken'" in caplog.text and "'Leaves out the task'" in caplog.text and "leaves out task" in caplog.text
