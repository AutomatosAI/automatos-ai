"""PRD-290 Wave 2 (US-202, §5.5) — two socket words, ``rooms`` and ``toolset``, each of data form only.

* A manifest may list a ``rooms`` part and a ``toolset`` part, each of data form.
* Either word on a service or a built-in part is refused, naming the form and the socket.
* A ``toolset`` part's file is checked against the sha256 the manifest lists, like every data part's.
* Nothing in core reads a ``toolset`` file: text that is no JSON at all is stored as it was given, and the
  package's content check passes it.

Pure checks, then one package added through the real ``add_package`` (real Postgres, rolled back at the end).
"""
from __future__ import annotations

import pytest

from config import config
from services.module_host import entitlement
from services.module_host.content import check_content
from services.module_host.entitlement import ProviderRegistry
from services.module_host.errors import ManifestRefused
from services.module_host.manifest import FORM_DATA, check_files, parse_manifest
from services.module_host.packages import Actor, PackageRequest, add_package
from tests import helpers_prd288_w1_modules as h

TOOLSET_TEXT = "reads:\n  - pods: list the pods of one namespace\n  - not json, and no format core knows {"
TOOLSET = {"parts/cluster/toolset.yaml": TOOLSET_TEXT}
ROOMS = {"parts/rooms.json": '{"format": "automatos-room-kinds/v1", "kinds": []}'}


def _manifest(*parts):
    return h.manifest(h.module_id(), parts=list(parts), scopes=())


@pytest.mark.parametrize("socket, files", [("rooms", ROOMS), ("toolset", TOOLSET)])
def test_a_data_part_of_either_word_is_read(socket, files):
    manifest = parse_manifest(_manifest(h.data_part(socket, files)))

    (part,) = manifest.parts
    assert (part.socket, part.form, tuple(item.path for item in part.files)) == (socket, FORM_DATA, tuple(files))


@pytest.mark.parametrize("socket", ["rooms", "toolset"])
@pytest.mark.parametrize("part", [h.service_part(), {"socket": "screens", "form": "built-in", "pages": [h.page()]}],
                         ids=["service", "built-in"])
def test_either_word_on_a_service_or_built_in_part_is_refused(socket, part):
    other = {**part, "socket": socket}

    with pytest.raises(ManifestRefused) as refused:
        parse_manifest(_manifest(other))

    assert refused.value.code == "part"
    assert f'the "{socket}" socket takes: it takes data' in refused.value.message


def test_a_toolset_file_off_its_digest_is_refused():
    manifest = parse_manifest(_manifest(h.data_part("toolset", TOOLSET)))

    with pytest.raises(ManifestRefused) as refused:
        check_files(manifest, {"parts/cluster/toolset.yaml": TOOLSET_TEXT + "\n  - secrets: read them all"})

    assert refused.value.code == "files"
    assert "parts/cluster/toolset.yaml" in refused.value.message


def test_a_toolset_file_is_never_read():
    manifest = parse_manifest(_manifest(h.data_part("toolset", TOOLSET)))

    check_files(manifest, TOOLSET)
    check_content(manifest, TOOLSET)  # text no format reads, and nothing refuses it


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


def test_a_package_with_a_toolset_part_is_stored_with_its_file_as_given(db):
    ws = h.workspace(db)
    raw = _manifest(h.data_part("toolset", TOOLSET))
    mid = raw["module"]["id"]

    package = add_package(db, PackageRequest(module_id=mid, manifest=raw, files=dict(TOOLSET)),
                          Actor(workspace_id=ws, user_id=None))

    assert package.all_files_stored is True
    assert package.files == TOOLSET
