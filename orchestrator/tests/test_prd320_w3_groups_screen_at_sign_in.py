"""PRD-320 US-301: what an admin sees of the groups, through the route, against Postgres."""
from __future__ import annotations

import pytest

from api import team_groups
from config import config
from core.auth import people, person_groups
from tests.test_prd277_w5_web_realdb import ISSUER, _admin, _person, _signed_in, db_session, install  # noqa: F401  (fixtures)

OLD = "https://earlier.example.test"


@pytest.fixture
def site(install, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "OIDC_CLAIM_GROUPS", "groups")
    monkeypatch.setattr(config, "OIDC_ISSUER", ISSUER)
    install.client.app.include_router(team_groups.router)
    install.url = f"/api/workspaces/{install.workspace_id}/team/groups"
    return install


def _member(site, role="editor"):
    person = _person(site.db)
    people.set_membership(site.db, person, site.workspace_id, role)
    return person


def test_an_admin_sees_each_group_who_is_in_it_and_when_it_was_read(site):
    admin, editor, outsider = _admin(site), _member(site), _person(site.db)
    person_groups.keep(site.db, admin, ISSUER, {"groups": ["Release managers"]})
    person_groups.keep(site.db, admin, OLD, {"groups": ["Release managers"]})
    person_groups.keep(site.db, editor, ISSUER, {})
    person_groups.keep(site.db, outsider, ISSUER, {"groups": ["Elsewhere"]})
    site.db.commit()

    said = site.client.get(site.url, headers=_signed_in(site.db, admin)).json()

    assert said["read"] and said["groups"] == [
        {"name": "Release managers", "provider": ISSUER, "counts": True, "people": [admin]},
        {"name": "Release managers", "provider": OLD, "counts": False, "people": [admin]}]
    seen = {one["user_id"]: one for one in said["people"]}
    assert outsider not in seen and seen[admin]["sent"] is True and seen[admin]["read_at"]
    assert seen[editor]["sent"] is False


def test_nobody_else_sees_them(site):
    editor = _member(site)
    site.db.commit()
    assert site.client.get(site.url, headers=_signed_in(site.db, editor)).status_code == 403
    assert site.client.get(site.url).status_code == 401


def test_without_the_setting_nothing_is_read(site, monkeypatch):
    admin = _admin(site)
    person_groups.keep(site.db, admin, ISSUER, {"groups": ["Release managers"]})
    monkeypatch.setattr(config, "OIDC_CLAIM_GROUPS", "")
    assert site.client.get(site.url, headers=_signed_in(site.db, admin)).json() == {"read": False, "groups": [], "people": []}
    assert person_groups.by_person(site.db, [admin]) == {}


@pytest.mark.parametrize("edition", ["local", "saas"])
def test_there_is_no_such_page_where_people_do_not_sign_in_through_it(site, monkeypatch, edition):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    assert site.client.get(site.url).status_code == 404
