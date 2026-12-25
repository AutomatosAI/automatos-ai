"""PRD-320 US-301 against Postgres and the fake provider: a sign-in keeps the person's groups, when a setting names the claim."""
from __future__ import annotations

import dataclasses

import pytest
from sqlalchemy import text

from config import config
from core.auth import person_groups, sign_in_flow
from tests.helpers_fake_oidc_provider import Behaviour, Person
from tests.test_prd277_w4_sign_in_realdb import _sign_in, db_session, install  # noqa: F401  (fixtures)

RELEASE, SECURITY = "Release managers", "sec-ops"


@pytest.fixture
def groups(install, monkeypatch):  # noqa: F811
    """Sign the same person in with what the provider says of their groups, and give back what is kept."""
    monkeypatch.setattr(config, "OIDC_CLAIM_GROUPS", "groups")
    person = Person(name="Sam", extra={})

    def sign_in(*said, claim="groups"):
        install.idp.person = dataclasses.replace(person, extra={claim: said[0]} if said else {})
        answer = _sign_in(install)
        assert "error" not in answer.headers["location"], answer.headers["location"]
        return rows(install.db)
    return sign_in


def rows(db):
    return [dict(row) for row in db.execute(text("SELECT user_id, issuer, names, sent, read_at FROM person_groups ORDER BY issuer")).mappings()]


def test_without_the_setting_a_sign_in_keeps_nothing(install, groups, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "OIDC_CLAIM_GROUPS", "")
    said = []
    execute = install.db.execute
    monkeypatch.setattr(install.db, "execute", lambda sql, *a, **k: (said.append(str(sql)), execute(sql, *a, **k))[1])
    assert groups([RELEASE]) == []
    assert not [sql for sql in said[:-1] if "person_groups" in sql]


def test_a_sign_in_keeps_the_groups_and_who_said_so(install, groups):  # noqa: F811
    kept, = groups([SECURITY, RELEASE])
    assert (kept["issuer"], kept["names"], kept["sent"]) == (install.idp.issuer, sorted([RELEASE, SECURITY]), True)
    assert person_groups.by_person(install.db, [kept["user_id"]]) == {kept["user_id"]: {RELEASE, SECURITY}}


def test_a_group_that_was_taken_away_stops_counting_at_the_next_sign_in(install, groups):  # noqa: F811
    first, = groups([RELEASE, SECURITY])
    then, = groups([SECURITY])
    assert then["names"] == [SECURITY] and then["read_at"] > first["read_at"]


@pytest.mark.parametrize("said", [(), (None,), (7,), ({"a": 1},)])
def test_a_sign_in_that_says_nothing_about_groups_leaves_the_person_in_none(install, groups, said):  # noqa: F811
    groups([RELEASE])
    kept, = groups(*said)
    assert (kept["names"], kept["sent"]) == ([], False)
    assert person_groups.by_person(install.db, [kept["user_id"]]) == {}


def test_only_names_that_a_workflow_could_use_are_kept(groups):
    kept, = groups([RELEASE, "", " spaced ", "line\nbreak", "x" * 256, 7, None, RELEASE])
    assert kept["names"] == [RELEASE] and kept["sent"]


def test_one_name_that_is_not_in_a_list_is_one_group(groups):
    assert groups(RELEASE)[0]["names"] == [RELEASE]


def test_the_same_name_from_two_providers_is_two_groups(install, groups):  # noqa: F811
    kept, = groups([RELEASE])
    person_groups.keep(install.db, kept["user_id"], "https://earlier.example.test", {"groups": [RELEASE, "old"]})
    assert len(rows(install.db)) == 2
    assert person_groups.by_person(install.db, [kept["user_id"]]) == {kept["user_id"]: {RELEASE}}


def test_a_sign_in_whose_groups_cannot_be_kept_is_refused(install, groups, monkeypatch):  # noqa: F811
    from sqlalchemy.exc import OperationalError

    groups([RELEASE])

    def broken(*_, **__):
        raise OperationalError("INSERT", {}, Exception("gone"))
    monkeypatch.setattr(person_groups, "keep", broken)
    assert f"error={sign_in_flow.FAILED}" in _sign_in(install).headers["location"]


def test_a_person_who_is_refused_has_no_groups_kept(install, groups, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "OIDC_REQUIRED_CLAIMS", "department=release")
    install.idp.person = Person(extra={"groups": [RELEASE]})
    assert "error=" in _sign_in(install).headers["location"]
    assert rows(install.db) == []


def test_signing_in_again_for_a_step_up_reads_the_groups_again(install, groups):  # noqa: F811
    from tests.test_prd277_w4_sign_in_realdb import START

    groups([RELEASE, SECURITY])
    install.idp.person = dataclasses.replace(install.idp.person, extra={"groups": [SECURITY]})
    install.idp.behaviour = Behaviour()
    started = install.client.get(START, params={"return_to": "/", "step_up": "1"}, follow_redirects=False)
    answer = install.client.get(install.idp.approve(started.headers["location"]), follow_redirects=False)
    assert "error" not in answer.headers["location"]
    assert rows(install.db)[0]["names"] == [SECURITY]


def test_the_setting_is_off_unless_somebody_sets_it():
    import json
    from pathlib import Path

    surface = json.loads((Path(__file__).resolve().parents[1] / "reports" / "config-surface.json").read_text(encoding="utf-8"))
    assert "OIDC_CLAIM_GROUPS" in surface["settings"] and type(config).OIDC_CLAIM_GROUPS == ""
