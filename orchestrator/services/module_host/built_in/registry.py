"""PRD-288 Wave 2 (§10.1, §10.2, D26) — the one registry of what built-in modules registered.

For each module id it holds what that module's package registered through its host (``host.py``): its router,
its permission names, its page ids, its job names and its table chain. It is written only while the app is being
imported, by ``loader.load_built_in_modules``, and closed when the last package's ``register`` returns, so before
the first request. In the house style of ``core.auth.sign_in_methods.SignInRegistry``, it refuses, with a
``BuiltInRefused`` that names what was refused:

* a second package with a module id already registered ('duplicate');
* the same thing registered twice by one module: its routes, a page, a job or its tables ('twice'). A permission
  name is the exception: it is a gate many routes share, so asking for it again returns the same name;
* anything registered after the registry closed ('closed').

Its state is one frozen value replaced whole on each change, so a reader never sees half a registration.
``reset_for_tests`` is the one way to start again (tests only): it swaps the state and returns the one it replaced.

``is_loaded`` and ``registered_pages`` are what presence asks (D32); ``table_chains`` is what runs each module's
own migrations (§10.5).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, FrozenSet, Mapping, Optional, Tuple

from core.jobs.registry import forget as forget_job_kind
from services.module_host.built_in.errors import BuiltInRefused
from services.module_host.ids import KEY_SEPARATOR

if TYPE_CHECKING:  # the chain's type only; ``built_in/tables.py`` makes it
    from services.module_host.built_in.tables import TableChain

SAME_ID = ("The built-in package {package} names the module {module}, which the package {first} already "
           "registered: two packages cannot share a module id.")
TWICE = "The module {module} registered {what} a second time: each is registered once."
CLOSED = ("The module {module} registered {what} after start-up closed the registry: built-in code registers "
          "only while the app is being imported.")
NOT_OPENED = "{what} was refused: no built-in package with the id {module} is being loaded."


@dataclass(frozen=True)
class Registration:
    """What one built-in module registered: its package, router, permission names, page ids, job names and
    table chain."""

    module_id: str
    package: str
    router: Optional[Any] = None  # the module's own fastapi.APIRouter
    permissions: FrozenSet[str] = frozenset()
    pages: Tuple[str, ...] = ()
    jobs: Tuple[str, ...] = ()
    tables: Optional["TableChain"] = None


def _no_modules() -> Mapping[str, Registration]:
    return MappingProxyType({})


@dataclass(frozen=True)
class RegistryState:
    """Every registration by module id, and whether the registry has closed."""

    modules: Mapping[str, Registration] = field(default_factory=_no_modules)
    closed: bool = False


EMPTY = RegistryState()


class BuiltInRegistry:
    """The built-in modules' registrations; closed once start-up has loaded every package."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = EMPTY

    def open_module(self, module_id: str, package: str) -> None:
        """Start ``module_id``'s registration for ``package``; a module id already registered is refused."""
        with self._lock:
            self._refuse_if_closed(module_id, f"the package {package}")
            first = self._state.modules.get(module_id)
            if first is not None:
                raise BuiltInRefused("duplicate", SAME_ID.format(package=package, module=module_id,
                                                                 first=first.package))
            self._put(Registration(module_id=module_id, package=package))

    def add_routes(self, module_id: str, router: Any) -> None:
        """Keep the module's router; once for a module."""
        self._change(module_id, "its routes", lambda current: current.router is not None,
                     lambda current: replace(current, router=router))

    def add_permission(self, module_id: str, name: str) -> None:
        """Keep a permission name; asking for one again keeps it once."""
        self._change(module_id, f"the permission {name}", lambda current: False,
                     lambda current: replace(current, permissions=current.permissions | {name}))

    def add_page(self, module_id: str, page_id: str) -> None:
        """Keep a page id; once for a module."""
        self._change(module_id, f"the page {page_id}", lambda current: page_id in current.pages,
                     lambda current: replace(current, pages=(*current.pages, page_id)))

    def add_job(self, module_id: str, name: str, admit: Callable[[], None]) -> None:
        """Keep a job name; once for a module. ``admit`` (what puts the job on the durable queue) runs once this
        registry's own checks have passed and before the name is kept, so a job it refuses is never kept."""

        def change(current: Registration) -> Registration:
            admit()
            return replace(current, jobs=(*current.jobs, name))

        self._change(module_id, f"the job {name}", lambda current: name in current.jobs, change)

    def add_tables(self, module_id: str, chain: "TableChain") -> None:
        """Keep the module's table chain; once for a module."""
        self._change(module_id, "its tables", lambda current: current.tables is not None,
                     lambda current: replace(current, tables=chain))

    def close(self) -> None:
        """Refuse every registration from now on (idempotent)."""
        with self._lock:
            self._state = replace(self._state, closed=True)

    @property
    def closed(self) -> bool:
        """Whether the registry has closed."""
        return self._state.closed

    def registration(self, module_id: str) -> Optional[Registration]:
        """What ``module_id`` registered, or None when no package registered it."""
        return self._state.modules.get(module_id)

    def registrations(self) -> Tuple[Registration, ...]:
        """Every module's registration, by module id."""
        modules = self._state.modules
        return tuple(modules[module_id] for module_id in sorted(modules))

    def reset_for_tests(self, state: RegistryState = EMPTY) -> RegistryState:
        """Tests only: make ``state`` the registry's and return the state it replaced. The job kinds of every
        module ``state`` does not hold are taken off the durable queue, so no test leaves a handler behind."""
        with self._lock:
            previous, self._state = self._state, state
        for registration in previous.modules.values():
            if registration.module_id not in state.modules:
                for name in registration.jobs:
                    forget_job_kind(f"{registration.module_id}{KEY_SEPARATOR}{name}")
        return previous

    def _change(self, module_id: str, what: str, already: Callable[[Registration], bool],
                change: Callable[[Registration], Registration]) -> None:
        with self._lock:
            self._refuse_if_closed(module_id, what)
            current = self._state.modules.get(module_id)
            if current is None:
                raise BuiltInRefused("package", NOT_OPENED.format(what=what, module=module_id))
            if already(current):
                raise BuiltInRefused("twice", TWICE.format(module=module_id, what=what))
            self._put(change(current))

    def _refuse_if_closed(self, module_id: str, what: str) -> None:
        if self._state.closed:
            raise BuiltInRefused("closed", CLOSED.format(module=module_id, what=what))

    def _put(self, registration: Registration) -> None:
        modules = {**self._state.modules, registration.module_id: registration}
        self._state = replace(self._state, modules=MappingProxyType(modules))


REGISTRY = BuiltInRegistry()


def is_loaded(module_id: str) -> bool:
    """Whether a built-in package registered ``module_id`` on this install."""
    return REGISTRY.registration(module_id) is not None


def registered_pages(module_id: str) -> FrozenSet[str]:
    """The page ids ``module_id`` registered; none when no package registered it."""
    registration = REGISTRY.registration(module_id)
    return frozenset(registration.pages) if registration is not None else frozenset()


def table_chains() -> Tuple["TableChain", ...]:
    """Every table chain registered, by module id."""
    return tuple(registration.tables for registration in REGISTRY.registrations() if registration.tables is not None)


__all__ = [
    "EMPTY", "REGISTRY", "BuiltInRegistry", "Registration", "RegistryState", "is_loaded", "registered_pages",
    "table_chains",
]
