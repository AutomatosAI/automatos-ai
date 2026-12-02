"""PRD-288 Wave 2 (D32, §10.4): when a module with a built-in part is present.

It is present when its package is loaded on this install (``built_in.registry.is_loaded``) and every page its
manifest names is one the package registered (``registered_pages``). Otherwise the reason says what this build
lacks: the module's code (``BUILT_IN_NOT_HERE``), or named pages (``PAGES_NOT_HERE``). The rest of presence is
unchanged: a missing file and an unconfirmed service are still named beside it, and a module of data parts is
untouched by the registry. The install request's steps follow it: the built-in step only while this build lacks
the module's code or pages (``presence.built_in_gap``), so a module whose only gap is its files gets the files
step alone.

No database: presence reads the package's stored flags and the manifest, never a row.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from services.module_host import install_request
from services.module_host.built_in import loader
from services.module_host.built_in.registry import REGISTRY
from services.module_host.manifest import parse_manifest
from services.module_host.presence import (
    BUILT_IN_NOT_HERE, FILES_MISSING, NOT_HERE, PAGES_NOT_HERE, SERVICES_UNCONFIRMED, presence_of,
)
from tests import helpers_prd288_w1_modules as h
from tests.fixtures import throwaway_built_in_module as throwaway

PACKAGE = "tests.fixtures.throwaway_built_in_module"
MID = throwaway.MODULE_ID


def _page(page_id: str, path: str) -> dict:
    return {"id": page_id, "path": path, "label": page_id.title(), "menu": True}


def _screens(*pages: dict) -> dict:
    return {"socket": "screens", "form": "built-in", "pages": list(pages)}


BOTH_PAGES = _screens(_page("overview", ""), _page("incidents", "incidents"))


def _manifest(*parts, mid: str = MID):
    return parse_manifest(h.manifest(mid, parts=list(parts)))


def _stored(files: bool = True, services: bool = False) -> SimpleNamespace:
    return SimpleNamespace(all_files_stored=files, services_confirmed=services)


@pytest.fixture(autouse=True)
def empty_registry():
    previous = REGISTRY.reset_for_tests()
    yield REGISTRY
    REGISTRY.reset_for_tests(previous)


def test_its_code_not_in_this_build_is_not_present_and_says_so():
    presence = presence_of(_stored(), _manifest(BOTH_PAGES))
    assert presence.value is False
    assert presence.reason == NOT_HERE.format(missing=BUILT_IN_NOT_HERE)


def test_loaded_with_every_page_its_manifest_names_it_is_present():
    loader.load_built_in_modules([PACKAGE])
    presence = presence_of(_stored(), _manifest(BOTH_PAGES))
    assert presence.value is True and presence.reason is None


def test_a_page_the_build_did_not_register_is_named():
    loader.load_built_in_modules([PACKAGE])
    manifest = _manifest(_screens(_page("overview", ""), _page("timeline", "timeline"), _page("map", "map")))
    presence = presence_of(_stored(), manifest)
    assert presence.value is False
    assert presence.reason == NOT_HERE.format(missing=PAGES_NOT_HERE.format(pages="timeline, map"))


def test_the_build_registering_fewer_pages_than_the_manifest_names_is_not_present():
    REGISTRY.open_module(MID, "tests.one_page")
    REGISTRY.add_page(MID, "overview")
    presence = presence_of(_stored(), _manifest(BOTH_PAGES))
    assert presence.value is False and PAGES_NOT_HERE.format(pages="incidents") in presence.reason


def test_another_module_s_code_does_not_make_it_present():
    loader.load_built_in_modules([PACKAGE])
    presence = presence_of(_stored(), _manifest(BOTH_PAGES, mid="acme.lookalike"))
    assert presence.value is False and BUILT_IN_NOT_HERE in presence.reason


def test_the_other_gaps_are_still_named_beside_it():
    parts = (h.data_part("records", h.RECORDS), h.service_part(), BOTH_PAGES)
    reason = presence_of(_stored(files=False), _manifest(*parts)).reason
    for gap in (BUILT_IN_NOT_HERE, FILES_MISSING, SERVICES_UNCONFIRMED):
        assert gap in reason

    loader.load_built_in_modules([PACKAGE])
    reason = presence_of(_stored(files=False), _manifest(*parts)).reason
    assert BUILT_IN_NOT_HERE not in reason and FILES_MISSING in reason and SERVICES_UNCONFIRMED in reason


def test_a_module_of_data_parts_is_unchanged():
    manifest = parse_manifest(h.manifest(h.module_id()))
    assert presence_of(_stored(), manifest).value is True
    assert presence_of(_stored(files=False), manifest).reason == NOT_HERE.format(missing=FILES_MISSING)


def _install_steps(manifest) -> list:
    """The install request's steps for ``manifest``, its files not all stored (the state's other fields unread)."""
    package = SimpleNamespace(all_files_stored=False, services_confirmed=False, version="1.0.0")
    return install_request.install_steps(SimpleNamespace(manifest=manifest, package=package))


def test_loaded_with_its_pages_a_module_missing_only_its_files_gets_the_files_step_alone():
    loader.load_built_in_modules([PACKAGE])
    steps = _install_steps(_manifest(h.data_part("records", h.RECORDS), BOTH_PAGES))
    assert steps == [install_request.FILES_STEP.format(module=MID)]


def test_not_loaded_the_built_in_step_is_still_given():
    steps = _install_steps(_manifest(h.data_part("records", h.RECORDS), BOTH_PAGES))
    assert steps == [install_request.FILES_STEP.format(module=MID),
                     install_request.BUILT_IN_STEP.format(module=MID, version="1.0.0")]
