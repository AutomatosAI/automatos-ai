"""PRD-288 Wave 1 (D24, §9.1, §9.2): the operator adds, replaces and removes a module's package.

* A manifest alone makes the module known and not present; with every file it lists, the module is
  present. Adding again replaces the row (version, manifest, files), and audits ``replaced``.
* Each refusal stores nothing: a manifest the host cannot read, a path id that is not the manifest's,
  a core version known and too old (an unknown one is accepted), a hard need the install does not
  know (the refusal names both modules), a file that does not match its sha256, a package over
  ``MODULE_PACKAGE_MAX_BYTES``, the ``automatos`` namespace without a signature, and an empty signature
  object in any namespace (only an absent one is unsigned). Each is the host's one
  refusal, ``ManifestRefused``, with a code it lists; and a body that large reaches the route.
* Removing deletes the package and its audit row is written; every workspace's row for the module stays,
  switched off.
* Presence and its reason: no files, some files, a built-in part this build has no code for (PRD-288 D32), a
  service part not confirmed; a module of data parts with every file is present, and so is one whose service
  the operator confirmed.
  Presence reads ``all_files_stored``, set when the package is stored, never the file texts.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

import pytest
from sqlalchemy import text

from config import config
from core.models.module_host import ModulePackage, WorkspaceModule
from services.module_host import packages
from services.module_host.errors import MANIFEST_REFUSAL_CODES, ManifestRefused
from services.module_host.packages import Actor, PackageRequest, add_package, remove_package
from services.module_host.presence import BUILT_IN_NOT_HERE, FILES_MISSING, presence_of
from tests import helpers_prd288_w1_modules as h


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


def _add(db, actor, raw, files=None, **extra) -> ModulePackage:
    request = PackageRequest(module_id=raw["module"]["id"], manifest=raw, files=files or {}, **extra)
    return add_package(db, request, actor)


def _audits(db, module_id) -> list:
    """The package's own rows. A workspace that switches the module on or off has rows of its own (PRD-313)."""
    return [row[0] for row in db.execute(text(
        "SELECT action FROM audit_logs WHERE resource_type = 'module' AND resource_id = :m AND action LIKE 'module:package%' ORDER BY id"),
        {"m": module_id})]


def _stored(db, module_id):
    db.expire_all()
    return db.get(ModulePackage, module_id)


# --------------------------------------------------------------------------- the helpers' manifests


@pytest.mark.parametrize("raw", [
    h.manifest(h.module_id()),
    h.manifest(h.module_id(namespace="automatos")),
    h.manifest(h.module_id(), parts=[h.data_part("records", h.RECORDS), h.service_part()]),
    h.manifest(h.module_id(), parts=[h.data_part("records", h.RECORDS), h.built_in_part()]),
    h.manifest(h.module_id(), needs=["acme.base"], optional=["acme.extra"], scopes=("tasks:read", "tasks:write"),
               parts=[h.data_part("records", h.RECORDS), h.data_part("screens", h.SCREENS, needs=["acme.extra"])]),
    h.manifest(h.module_id(), permissions=[], scopes=()),
], ids=["data", "reserved", "service", "built-in", "needs", "no-keys"])
def test_every_manifest_the_helpers_build_reads(raw):
    """The helpers build what parse_manifest takes: the envelope's fields and patterns, every body key."""
    manifest = packages.parse_manifest(raw)
    assert manifest.id == raw["module"]["id"] and len(raw["externalId"]) == 32


# --------------------------------------------------------------------------- adding


def test_a_manifest_alone_makes_the_module_known_and_not_present(db, actor):
    raw = h.manifest(h.module_id())

    package = _add(db, actor, raw)

    stored = _stored(db, package.module_id)
    assert (stored.version, stored.files, stored.signed_key_id, stored.added_by) == ("0.1.0", {}, None, actor.user_id)
    assert stored.manifest == raw and stored.all_files_stored is False
    presence = presence_of(stored, packages.manifest_of(stored))
    assert presence.value is False and FILES_MISSING in presence.reason
    assert _audits(db, package.module_id) == [packages.PACKAGE_ADDED]


def test_with_every_file_it_lists_the_module_is_present(db, actor):
    raw = h.manifest(h.module_id())

    package = _add(db, actor, raw, h.files_of(raw, h.ALL_TEXTS))

    stored = _stored(db, package.module_id)
    assert stored.files == h.ALL_TEXTS and stored.all_files_stored is True
    assert presence_of(stored, packages.manifest_of(stored)).value is True
    assert packages.package_of(db, package.module_id) is not None
    assert package.module_id in packages.known_ids(db)
    assert package.module_id in [known.module_id for known in packages.known_packages(db)]


def test_adding_again_replaces_the_row_and_audits_it(db, actor):
    mid = h.module_id()
    _add(db, actor, h.manifest(mid), h.files_of(h.manifest(mid), h.ALL_TEXTS))
    newer = h.manifest(mid, version="0.2.0", name="Example two")

    _add(db, actor, newer)

    stored = _stored(db, mid)
    assert (stored.version, stored.manifest, stored.files) == ("0.2.0", newer, {})
    assert db.query(ModulePackage).filter(ModulePackage.module_id == mid).count() == 1
    assert _audits(db, mid) == [packages.PACKAGE_ADDED, packages.PACKAGE_REPLACED]


def test_the_services_confirmation_is_stored(db, actor):
    raw = h.manifest(h.module_id(), parts=[h.data_part("records", h.RECORDS), h.service_part()])

    package = _add(db, actor, raw, h.files_of(raw, h.ALL_TEXTS), services_confirmed=True)

    assert _stored(db, package.module_id).services_confirmed is True


# --------------------------------------------------------------------------- refusals store nothing


def _refused(db, actor, raw, kind, files=None, module_id=None, **extra):
    mid = module_id or raw["module"]["id"]
    with pytest.raises(kind) as refused:
        add_package(db, PackageRequest(module_id=mid, manifest=raw, files=files or {}, **extra), actor)
    assert _stored(db, raw["module"]["id"]) is None and _audits(db, raw["module"]["id"]) == []
    assert refused.value.code in MANIFEST_REFUSAL_CODES and refused.value.message.endswith(".")
    return refused.value


def test_a_manifest_the_host_cannot_read_is_refused(db, actor):
    raw = h.manifest(h.module_id())
    raw["module"]["schema"] = "automatos-module/v0"
    assert _refused(db, actor, raw, ManifestRefused).message


def test_the_path_must_name_the_manifests_own_module(db, actor):
    raw = h.manifest(h.module_id())
    refused = _refused(db, actor, raw, ManifestRefused, module_id=h.module_id())
    assert refused.code == "id" and raw["module"]["id"] in refused.message


def test_a_core_version_known_and_too_old_is_refused(db, actor, monkeypatch):
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "0.13.0")
    raw = h.manifest(h.module_id(), core=">=0.14.0")
    refused = _refused(db, actor, raw, ManifestRefused)
    assert refused.code == "core-version" and ">=0.14.0" in refused.message and "0.13.0" in refused.message


def test_a_core_version_that_cannot_be_compared_is_accepted(db, actor):
    raw = h.manifest(h.module_id(), core=">=99.0.0")
    assert _add(db, actor, raw).module_id == raw["module"]["id"]


def test_a_hard_need_the_install_does_not_know_is_refused_naming_both_modules(db, actor):
    needed = h.module_id()
    raw = h.manifest(h.module_id(), needs=[needed])

    refused = _refused(db, actor, raw, ManifestRefused)

    assert refused.code == "needs"
    assert raw["module"]["id"] in refused.message and needed in refused.message
    _add(db, actor, h.manifest(needed))  # what the refusal says to do
    assert _add(db, actor, raw).module_id == raw["module"]["id"]


def test_a_file_that_does_not_match_its_sha256_is_refused(db, actor):
    raw = h.manifest(h.module_id())
    files = {**h.files_of(raw, h.ALL_TEXTS), "records.json": '{"types": ["changed"]}'}
    assert _refused(db, actor, raw, ManifestRefused, files=files).message


def test_a_package_over_the_size_limit_is_refused(db, actor, monkeypatch):
    raw = h.manifest(h.module_id())
    files = h.files_of(raw, h.ALL_TEXTS)
    size = packages.package_size(raw, files)
    monkeypatch.setattr(config, "MODULE_PACKAGE_MAX_BYTES", size - 1)

    refused = _refused(db, actor, raw, ManifestRefused, files=files)

    assert refused.code == "size" and str(size) in refused.message
    monkeypatch.setattr(config, "MODULE_PACKAGE_MAX_BYTES", size)
    assert _add(db, actor, raw, files).module_id == raw["module"]["id"]


def test_the_automatos_namespace_without_a_signature_is_refused(db, actor):
    raw = h.manifest(h.module_id(namespace="automatos"))
    assert _refused(db, actor, raw, ManifestRefused).message


@pytest.mark.parametrize("namespace", ["acme", "automatos"])
def test_an_empty_signature_is_refused_not_taken_as_unsigned(db, actor, namespace):
    raw = h.manifest(h.module_id(namespace=namespace))
    refused = _refused(db, actor, raw, ManifestRefused, files=h.files_of(raw, h.ALL_TEXTS), signature={})
    assert refused.code == "signature"


def test_the_size_limit_defaults_to_two_mebibytes():
    assert config.MODULE_PACKAGE_MAX_BYTES == 2 * 1024 * 1024


def test_the_host_has_one_refusal_class():
    assert not hasattr(packages, "PackageRefused")
    assert "size" in MANIFEST_REFUSAL_CODES


def test_a_body_as_large_as_the_package_limit_reaches_the_route():
    """main.py's transport cap for the package route holds a package of MODULE_PACKAGE_MAX_BYTES, sent as the
    route's JSON body: a manifest and one file of that size."""
    import json

    import main

    raw = h.manifest(h.module_id())
    body = json.dumps({"manifest": raw, "files": {"records.json": "x" * config.MODULE_PACKAGE_MAX_BYTES},
                       "signature": None, "services_confirmed": False})
    limit = main._body_limit_for(f"/api/modules/{raw['module']['id']}/package")
    assert len(body.encode("utf-8")) <= limit


# --------------------------------------------------------------------------- removing


def test_removing_deletes_the_package_and_keeps_every_workspaces_row_switched_off(db, actor):
    mid = h.module_id()
    _add(db, actor, h.manifest(mid))
    other = h.workspace(db)
    for ws in (actor.workspace_id, other):
        db.add(WorkspaceModule(workspace_id=ws, module_id=mid, is_on=True))
    db.commit()

    assert remove_package(db, mid, actor) is True

    assert _stored(db, mid) is None
    rows = db.query(WorkspaceModule).filter(WorkspaceModule.module_id == mid).all()
    assert len(rows) == 2 and all(not row.is_on and row.switched_off_at is not None for row in rows)
    assert _audits(db, mid) == [packages.PACKAGE_ADDED, packages.PACKAGE_REMOVED]
    assert remove_package(db, mid, actor) is False  # nothing left to remove


# --------------------------------------------------------------------------- presence


def _presence(db, actor, raw, files=None, **extra):
    package = _add(db, actor, raw, files, **extra)
    return presence_of(_stored(db, package.module_id), packages.manifest_of(package))


def test_some_files_missing_is_not_present(db, actor):
    raw = h.manifest(h.module_id())
    presence = _presence(db, actor, raw, {"records.json": h.RECORDS["records.json"]})
    assert presence.value is False and FILES_MISSING in presence.reason
    assert _stored(db, raw["module"]["id"]).all_files_stored is False


def test_replacing_with_fewer_files_clears_the_stored_flag(db, actor):
    raw = h.manifest(h.module_id())
    _add(db, actor, raw, h.files_of(raw, h.ALL_TEXTS))
    assert _stored(db, raw["module"]["id"]).all_files_stored is True
    _add(db, actor, raw, {"records.json": h.RECORDS["records.json"]})
    assert _stored(db, raw["module"]["id"]).all_files_stored is False


def test_a_built_in_part_whose_code_this_build_lacks_is_not_present(db, actor):
    raw = h.manifest(h.module_id(), parts=[h.data_part("records", h.RECORDS), h.built_in_part()])
    presence = _presence(db, actor, raw, h.files_of(raw, h.ALL_TEXTS))
    assert presence.value is False and BUILT_IN_NOT_HERE in presence.reason


def test_a_service_part_is_present_only_once_the_operator_confirms_it(db, actor):
    parts = [h.data_part("records", h.RECORDS), h.service_part()]
    raw = h.manifest(h.module_id(), parts=parts)
    files = h.files_of(raw, h.ALL_TEXTS)

    waiting = _presence(db, actor, raw, files)
    confirmed = _presence(db, actor, raw, files, services_confirmed=True)

    assert waiting.value is False and "has not confirmed that its services are running" in waiting.reason
    assert confirmed.value is True and confirmed.reason is None


def test_every_gap_is_named_in_one_sentence(db, actor):
    raw = h.manifest(h.module_id(), parts=[h.data_part("records", h.RECORDS), h.service_part(), h.built_in_part()])
    reason = _presence(db, actor, raw).reason
    assert reason.startswith("This install does not have all of this module yet: ") and reason.endswith(".")
    for gap in (BUILT_IN_NOT_HERE, FILES_MISSING, "services are running"):
        assert gap in reason
