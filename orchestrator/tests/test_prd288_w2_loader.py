"""PRD-288 Wave 2 (§10.1, §10.2, D25, D26, D27): the loader for built-in code, its registry and its host.

* ``BUILT_IN_MODULES`` is empty by default, and the loader reads it when it is handed no list.
* Loading the throwaway module (``tests/fixtures/throwaway_built_in_module``) registers its router, both its pages,
  its two permission names and its job ``acme.throwaway:sweep`` on the durable queue with the option it passed,
  then closes the registry; loading again is a no-op.
* Each refusal is a ``BuiltInRefused`` whose sentence names what was refused: a package that cannot be imported,
  a name that is no package name, no ``MODULE_ID``, a ``MODULE_ID`` that is no module id, no ``register``, a
  ``register`` that raises (the package and the cause named), a second package with the same id (both packages
  named), a page, the routes or a job registered twice, anything registered after the registry closed, and a
  permission, page or job name off its form, a router that is not one, a job's options the queue refuses, and a
  job whose kind core already has. A refused job is never kept in the registry, and core's own handler stays.
  A refused load leaves the registry open: the app does not start.
* ``api_prefix`` is ``/api/m/<namespace>/<slug>``.

No database. Each test starts from an empty registry and puts back the one it found
(``REGISTRY.reset_for_tests``), which also takes the test's job kinds off the durable queue.
"""
from __future__ import annotations

import os

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

import pytest  # noqa: E402
from fastapi import APIRouter  # noqa: E402

from config import config  # noqa: E402
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR  # noqa: E402
from core.jobs.registry import forget, job_handler, kind_of, registered  # noqa: E402
from services.module_host.built_in import loader  # noqa: E402
from services.module_host.built_in.errors import BUILT_IN_REFUSAL_CODES, BuiltInRefused  # noqa: E402
from services.module_host.built_in.host import ModuleHost  # noqa: E402
from services.module_host.built_in.registry import (  # noqa: E402
    REGISTRY, is_loaded, registered_pages, table_chains,
)
from services.module_host.errors import ManifestRefused  # noqa: E402
from services.module_host.ids import api_prefix  # noqa: E402
from tests.fixtures import throwaway_built_in_module as throwaway  # noqa: E402
from tests.fixtures.throwaway_built_in_module.jobs import sweep  # noqa: E402
from tests.fixtures.throwaway_built_in_module.variants import register_raises  # noqa: E402

PACKAGE = "tests.fixtures.throwaway_built_in_module"
VARIANTS = f"{PACKAGE}.variants"
KIND = f"{throwaway.MODULE_ID}:{throwaway.JOB}"


@pytest.fixture(autouse=True)
def empty_registry():
    """An empty, open registry for the test; the one found is put back after it."""
    previous = REGISTRY.reset_for_tests()
    yield REGISTRY
    REGISTRY.reset_for_tests(previous)


def _refused(packages) -> BuiltInRefused:
    with pytest.raises(BuiltInRefused) as refused:
        loader.load_built_in_modules(packages)
    assert refused.value.code in BUILT_IN_REFUSAL_CODES
    assert not REGISTRY.closed, "a refused load must not close the registry: the app does not start"
    return refused.value


# --------------------------------------------------------------------------- the setting


def test_the_setting_is_empty_by_default():
    assert "BUILT_IN_MODULES" not in os.environ
    assert config.BUILT_IN_MODULES == ()


def test_with_no_list_the_loader_reads_the_setting(monkeypatch):
    monkeypatch.setattr(config, "BUILT_IN_MODULES", (PACKAGE,))
    loader.load_built_in_modules()
    assert is_loaded(throwaway.MODULE_ID) and REGISTRY.closed


def test_with_the_default_setting_nothing_is_loaded_and_the_registry_closes():
    loader.load_built_in_modules()
    assert REGISTRY.closed and REGISTRY.registrations() == ()


# --------------------------------------------------------------------------- loading


def test_loading_the_throwaway_module_registers_everything_it_names():
    assert not is_loaded(throwaway.MODULE_ID)

    loader.load_built_in_modules([PACKAGE])

    registration = REGISTRY.registration(throwaway.MODULE_ID)
    assert REGISTRY.closed and is_loaded(throwaway.MODULE_ID)
    assert registration.package == PACKAGE
    assert isinstance(registration.router, APIRouter)
    assert registered_pages(throwaway.MODULE_ID) == frozenset(throwaway.PAGES)
    assert registration.pages == throwaway.PAGES
    assert registration.permissions == frozenset({"read", "write"})
    assert registration.jobs == (throwaway.JOB,)
    assert table_chains() == ()


def test_its_job_is_on_the_durable_queue_under_its_kind_with_its_options():
    loader.load_built_in_modules([PACKAGE])
    job = kind_of(KIND)
    assert job.handler is sweep and job.max_attempts == throwaway.JOB_MAX_ATTEMPTS


def test_putting_the_registry_back_takes_the_job_off_the_queue():
    loader.load_built_in_modules([PACKAGE])
    REGISTRY.reset_for_tests()
    assert KIND not in registered()


def test_loading_again_once_it_has_run_does_nothing():
    loader.load_built_in_modules([PACKAGE])
    loader.load_built_in_modules([f"{VARIANTS}.register_raises"])
    assert [r.module_id for r in REGISTRY.registrations()] == [throwaway.MODULE_ID]


def test_a_module_no_package_registered_is_not_loaded_and_has_no_pages():
    loader.load_built_in_modules([PACKAGE])
    assert not is_loaded("acme.other")
    assert registered_pages("acme.other") == frozenset()


# --------------------------------------------------------------------------- the loader's refusals


@pytest.mark.parametrize("package, code, named", [
    (f"{VARIANTS}.absent", "package", "could not be imported"),
    ("../outside", "package", "not an absolute Python package name"),
    (f"{VARIANTS}.no_module_id", "package", "has no MODULE_ID"),
    (f"{VARIANTS}.bad_module_id", "id", "is not a module id"),
    (f"{VARIANTS}.no_register", "package", "has no register(host)"),
    (f"{VARIANTS}.page_twice", "twice", "registered the page overview a second time"),
    (f"{VARIANTS}.routes_twice", "twice", "registered its routes a second time"),
    (f"{VARIANTS}.job_twice", "twice", "registered the job sweep a second time"),
], ids=["cannot-import", "not-a-name", "no-module-id", "bad-module-id", "no-register", "page-twice",
        "routes-twice", "job-twice"])
def test_each_refusal_names_the_package_and_what_was_refused(package, code, named):
    refused = _refused([package])
    assert refused.code == code
    assert named in refused.message
    assert package in refused.message


def test_a_register_that_raises_stops_the_load_naming_the_package_and_the_cause():
    refused = _refused([f"{VARIANTS}.register_raises"])
    assert refused.code == "register"
    assert f"{VARIANTS}.register_raises" in refused.message
    assert register_raises.FAILURE in refused.message and "RuntimeError" in refused.message


def test_two_packages_with_one_module_id_are_refused_naming_both():
    refused = _refused([PACKAGE, f"{VARIANTS}.same_id"])
    assert refused.code == "duplicate"
    assert f"{VARIANTS}.same_id" in refused.message and PACKAGE in refused.message
    assert throwaway.MODULE_ID in refused.message


def test_a_package_after_a_refused_one_is_never_loaded():
    _refused([f"{VARIANTS}.register_raises", PACKAGE])
    assert not is_loaded(throwaway.MODULE_ID)


# --------------------------------------------------------------------------- the host's refusals


def test_nothing_registers_after_the_registry_closed():
    loader.load_built_in_modules([PACKAGE])
    host = ModuleHost(throwaway.MODULE_ID)
    attempts = {
        "the page late": lambda: host.add_page("late"),
        "the job late": lambda: host.add_job("late", sweep),
        "its routes": lambda: host.add_routes(APIRouter()),
        "the permission late": lambda: host.permission("late"),
    }
    for what, attempt in attempts.items():
        with pytest.raises(BuiltInRefused) as refused:
            attempt()
        assert refused.value.code == "closed", what
        assert what in refused.value.message and throwaway.MODULE_ID in refused.value.message
    assert registered_pages(throwaway.MODULE_ID) == frozenset(throwaway.PAGES)
    assert f"{throwaway.MODULE_ID}:late" not in registered()


@pytest.fixture
def host():
    """A host for a module the registry has opened and not closed."""
    REGISTRY.open_module("acme.names", "tests.names")
    return ModuleHost("acme.names")


@pytest.mark.parametrize("attempt, named", [
    (lambda host: host.permission("Read"), "a permission 'Read'"),
    (lambda host: host.permission("read:all"), "a permission 'read:all'"),
    (lambda host: host.add_page("Overview"), "a page 'Overview'"),
    (lambda host: host.add_page("overview_page"), "a page 'overview_page'"),
    (lambda host: host.add_job("nightly sweep", sweep), "a job 'nightly sweep'"),
], ids=["permission-case", "permission-colon", "page-case", "page-underscore", "job-space"])
def test_a_name_off_its_form_is_refused(host, attempt, named):
    with pytest.raises(BuiltInRefused) as refused:
        attempt(host)
    assert refused.value.code == "name" and named in refused.value.message
    assert REGISTRY.registration("acme.names").pages == ()


def test_a_router_that_is_not_one_is_refused(host):
    with pytest.raises(BuiltInRefused) as refused:
        host.add_routes(object())
    assert refused.value.code == "route" and "acme.names" in refused.value.message


def test_a_job_s_options_the_queue_refuses_are_refused_with_its_reason(host):
    with pytest.raises(BuiltInRefused) as refused:
        host.add_job("quick", sweep, lease_seconds=1)
    assert refused.value.code == "job" and "lease_seconds" in refused.value.message
    assert "acme.names:quick" not in registered()
    assert REGISTRY.registration("acme.names").jobs == ()


async def _core_s_own_handler(job) -> None:
    """A handler core registered under a kind before the module asked for it."""
    return None


@pytest.fixture
def taken_kind():
    """``acme.names:taken`` registered on the durable queue as core's own; taken off after the test."""
    kind = "acme.names:taken"
    job_handler(kind)(_core_s_own_handler)
    yield kind
    forget(kind)


def test_a_job_whose_kind_core_already_has_is_refused_and_never_kept(host, taken_kind):
    with pytest.raises(BuiltInRefused) as refused:
        host.add_job("taken", sweep)
    assert refused.value.code == "job" and taken_kind in refused.value.message
    assert REGISTRY.registration("acme.names").jobs == ()
    assert kind_of(taken_kind).handler is _core_s_own_handler


def test_a_permission_asked_for_twice_is_one_name_and_each_gate_carries_its_key(host):
    first, second = host.permission("read"), host.permission("read")
    assert REGISTRY.registration("acme.names").permissions == frozenset({"read"})
    assert getattr(first, PERMISSION_MARKER_ATTR) == getattr(second, PERMISSION_MARKER_ATTR) == "acme.names:read"


def test_a_host_for_a_module_no_package_opened_registers_nothing():
    with pytest.raises(BuiltInRefused) as refused:
        ModuleHost("acme.stranger").add_page("overview")
    assert refused.value.code == "package" and "acme.stranger" in refused.value.message


# --------------------------------------------------------------------------- the prefix


def test_the_api_prefix_is_named_from_the_id():
    assert api_prefix("acme.throwaway") == "/api/m/acme/throwaway"
    assert api_prefix("automatos.cluster-war-room") == "/api/m/automatos/cluster-war-room"
    with pytest.raises(ManifestRefused):
        api_prefix("not an id")
