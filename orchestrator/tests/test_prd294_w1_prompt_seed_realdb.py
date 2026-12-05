"""PRD-294 Wave 1 (US-105): the stored prompts are seeded from their contracts, against Postgres.

* A fresh database gets exactly the contracts' slugs, each with one live version 1 holding the
  contract's default and the placeholder list the contract declares.
* A second run changes nothing.
* A text a person saved stays live through a run.
* On a database seeded before the contracts, the seven kept slugs each get exactly one new live
  version holding the contract's default, with the PRD's reason, by the system; their earlier
  versions stay. The eight retired slugs are gone with their versions. A second run adds nothing.
* Each of those resets is in the prompt's change record once: from version 1 to 2, by the system.

Each test runs in ``db_session``'s transaction, rolled back after; it first empties the prompt
tables inside that transaction.
"""
from __future__ import annotations

import pytest
from sqlalchemy import text

from core.models.system_prompts import CHANGE_RESET, SystemPrompt, SystemPromptChange, SystemPromptVersion
from core.seeds import seed_system_prompts as seed
from core.services.prompt_contracts import CONTRACTS


@pytest.fixture
def db(db_session):
    db_session.execute(text("DELETE FROM system_prompt_versions"))
    db_session.execute(text("DELETE FROM system_prompts"))
    db_session.flush()
    return db_session


def _versions(db, slug):
    db.expire_all()  # the seed archives with a bulk update; read the rows as stored
    return (db.query(SystemPromptVersion).join(SystemPrompt, SystemPromptVersion.prompt_id == SystemPrompt.id)
            .filter(SystemPrompt.slug == slug).order_by(SystemPromptVersion.version_number).all())


def _live(db, slug):
    return [v for v in _versions(db, slug) if v.status == seed.LIVE]


def _old_row(db, slug, content="An old {task_description} text"):
    prompt = SystemPrompt(slug=slug, display_name=f"Old {slug}", category="orchestrator",
                          description="old", variables={"task_description": "str"}, is_active=True)
    db.add(prompt)
    db.flush()
    db.add(SystemPromptVersion(prompt_id=prompt.id, version_number=1, content=content,
                               change_note="Initial seed version", status=seed.LIVE, created_by="system"))
    db.flush()
    return prompt


def test_a_fresh_database_gets_exactly_the_contracts(db):
    result = seed.seed_system_prompts(db)

    assert result.created == len(CONTRACTS) == 33 and result.reset == 0 and result.removed == 0
    assert {p.slug for p in db.query(SystemPrompt).all()} == set(CONTRACTS)
    for slug, contract in CONTRACTS.items():
        prompt = db.query(SystemPrompt).filter(SystemPrompt.slug == slug).one()
        assert (prompt.display_name, prompt.category, prompt.description) == (
            contract.display_name, contract.category, contract.used_by)
        assert set(prompt.variables or {}) == set(contract.placeholders)
        versions = _versions(db, slug)
        assert [(v.version_number, v.status, v.content, v.created_by) for v in versions] == [
            (1, seed.LIVE, contract.default, seed.SYSTEM_AUTHOR)]


def test_a_second_run_changes_nothing(db):
    seed.seed_system_prompts(db)
    before = db.query(SystemPromptVersion).count()

    again = seed.seed_system_prompts(db)

    assert not again.changed
    assert db.query(SystemPromptVersion).count() == before


def test_a_saved_text_survives_a_run(db):
    seed.seed_system_prompts(db)
    prompt = db.query(SystemPrompt).filter(SystemPrompt.slug == "chatbot-friendly").one()
    db.query(SystemPromptVersion).filter(SystemPromptVersion.prompt_id == prompt.id).update(
        {SystemPromptVersion.status: "archived"})
    db.add(SystemPromptVersion(prompt_id=prompt.id, version_number=2, content="My own friendly text",
                               change_note="mine", status=seed.LIVE, created_by="a-person"))
    db.flush()

    seed.seed_system_prompts(db)

    assert [(v.version_number, v.content) for v in _live(db, "chatbot-friendly")] == [(2, "My own friendly text")]


def test_described_fields_follow_the_contract_without_touching_the_text(db):
    seed.seed_system_prompts(db)
    prompt = db.query(SystemPrompt).filter(SystemPrompt.slug == "auto-base").one()
    prompt.display_name, prompt.variables = "Renamed", {"stale": "str"}
    db.flush()

    result = seed.seed_system_prompts(db)

    db.refresh(prompt)
    assert result.updated == 1 and prompt.display_name == CONTRACTS["auto-base"].display_name
    assert set(prompt.variables) == set(CONTRACTS["auto-base"].placeholders)
    assert len(_versions(db, "auto-base")) == 1


def test_an_older_database_resets_the_kept_slugs_once_and_drops_the_retired(db):
    for slug in sorted(seed.KEPT_SLUGS | seed.RETIRED_SLUGS):
        _old_row(db, slug)

    result = seed.seed_system_prompts(db)

    assert result.reset == 7 and result.removed == 8 and result.created == 33 - 7
    assert {p.slug for p in db.query(SystemPrompt).all()} == set(CONTRACTS)
    old_versions = db.query(SystemPromptVersion).filter(
        SystemPromptVersion.content == "An old {task_description} text").count()
    assert old_versions == 7, "only the kept slugs' old versions remain; the retired slugs' went with their rows"
    for slug in seed.KEPT_SLUGS:
        versions = _versions(db, slug)
        assert [(v.version_number, v.status) for v in versions] == [(1, "archived"), (2, seed.LIVE)]
        assert versions[1].content == CONTRACTS[slug].default
        assert (versions[1].change_note, versions[1].created_by) == (seed.KEPT_RESET_REASON, seed.SYSTEM_AUTHOR)

    again = seed.seed_system_prompts(db)

    assert not again.changed
    for slug in seed.KEPT_SLUGS:
        assert [v.change_note for v in _versions(db, slug)].count(seed.KEPT_RESET_REASON) == 1


def test_a_reset_by_the_seed_is_in_the_prompts_change_record_once(db):
    for slug in sorted(seed.KEPT_SLUGS):
        _old_row(db, slug)

    seed.seed_system_prompts(db)
    seed.seed_system_prompts(db)

    for slug in seed.KEPT_SLUGS:
        prompt = db.query(SystemPrompt).filter(SystemPrompt.slug == slug).one()
        changes = db.query(SystemPromptChange).filter(SystemPromptChange.prompt_id == prompt.id).all()
        assert [(c.from_version, c.to_version, c.action, c.reason, c.made_by) for c in changes] == [
            (1, 2, CHANGE_RESET, seed.KEPT_RESET_REASON, None)]
