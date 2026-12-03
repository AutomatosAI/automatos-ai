"""PRD-288 Wave 3 (§11.5, D40): a package's records files are checked when every file it lists arrives.

* With every file given, ``add_package`` reads the records files (``content.check_content``): one that breaks
  §11.1 refuses the package with ``ManifestRefused("records")`` naming the file, and nothing is stored.
* A manifest alone is stored unchecked (its files are checked when they come), and so is a package with only
  some of its files.
* A module of records alone, every file good, is stored present; what it declares is read back from the stored
  package (``declared_for``).

Real Postgres, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

import pytest

from config import config
from core.models.module_host import ModulePackage
from services.module_host.errors import MANIFEST_REFUSAL_CODES, ManifestRefused
from services.module_host.packages import Actor, PackageRequest, add_package
from services.module_host.records import declared as declared_module
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_records as r

BROKEN = {**r.EXAMPLE, "format": "automatos-records/v0"}
SECOND_FILE = "records/more.json"
MORE = {"format": "automatos-records/v1", "types": [r.READING]}


@pytest.fixture
def db(test_engine):
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def actor(db):
    pk, _, _ = h.person(db)
    return Actor(workspace_id=h.workspace(db), user_id=pk)


@pytest.fixture(autouse=True)
def unversioned_build(monkeypatch):
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")


@pytest.fixture(autouse=True)
def fresh_cache():
    declared_module.clear_cache()
    yield
    declared_module.clear_cache()


def _add(db, actor, raw, files) -> ModulePackage:
    return add_package(db, PackageRequest(module_id=raw["module"]["id"], manifest=raw, files=files), actor)


def _stored(db, module_id):
    db.expire_all()
    return db.get(ModulePackage, module_id)


def test_records_is_one_of_the_hosts_refusal_codes():
    assert "records" in MANIFEST_REFUSAL_CODES


def test_a_records_file_that_breaks_the_format_refuses_the_package_and_stores_nothing(db, actor):
    raw, files = r.module({r.RECORDS_FILE: BROKEN})
    with pytest.raises(ManifestRefused) as refused:
        _add(db, actor, raw, files)
    assert refused.value.code == "records" and r.RECORDS_FILE in refused.value.message
    assert _stored(db, raw["module"]["id"]) is None


def test_a_records_file_that_is_not_json_refuses_the_package(db, actor):
    raw, files = r.module({r.RECORDS_FILE: "{not json"})
    with pytest.raises(ManifestRefused) as refused:
        _add(db, actor, raw, files)
    assert refused.value.code == "records"
    assert _stored(db, raw["module"]["id"]) is None


def test_a_manifest_alone_is_stored_unchecked(db, actor):
    raw, _ = r.module({r.RECORDS_FILE: BROKEN})
    package = _add(db, actor, raw, {})
    assert (package.all_files_stored, package.files) == (False, {})


def test_a_package_with_only_some_of_its_files_is_not_checked_yet(db, actor):
    raw, files = r.module({r.RECORDS_FILE: BROKEN, SECOND_FILE: MORE})
    package = _add(db, actor, raw, {SECOND_FILE: files[SECOND_FILE]})
    assert package.all_files_stored is False
    with pytest.raises(ManifestRefused) as refused:
        _add(db, actor, raw, files)
    assert refused.value.code == "records"


def test_a_module_of_good_records_files_is_stored_and_read_back(db, actor):
    raw, files = r.module({r.RECORDS_FILE: r.EXAMPLE, SECOND_FILE: MORE})
    package = _add(db, actor, raw, files)
    assert package.all_files_stored is True
    declared = declared_module.declared_for(_stored(db, raw["module"]["id"]))
    assert [record_type.name for record_type in declared.types] == ["incident", "note", "reading"]
    assert [action.name for action in declared.actions] == ["close"]
