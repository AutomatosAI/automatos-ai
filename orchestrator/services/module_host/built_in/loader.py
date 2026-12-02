"""PRD-288 Wave 2 (§10.1, D25, D26) — the loader for built-in code, run once while the app is being imported.

``load_built_in_modules`` imports each package ``config.BUILT_IN_MODULES`` names (none by default), reads its
``MODULE_ID`` (a module id, ``ids.parse_module_id``), makes its host (``ModuleHost``) and calls its
``register(host)``; when the last one returns it closes the registry. A package that cannot be imported, has no
``MODULE_ID`` or ``register``, or whose ``register`` raises, stops start-up with a ``BuiltInRefused`` naming the
package and the cause: the app is never half loaded. Called again once it has run, it does nothing.

``mount_built_in_routes(app)`` then includes each registered router under ``ids.api_prefix(module_id)``, with the
module's gate (``gate.module_gate``) as a dependency of the whole router. Before it mounts one it checks every
route: only HTTP routes the router declares itself (no included router, websocket or plain Starlette route, which
would not carry the gate), each carrying a permission gate its own module's host made (``ModuleHost.permission``).
Any other route stops start-up. It mounts a copy of the router's routes as they are then, so a route the module
adds later is never served.

With no package named, neither adds a route: the app serves exactly what it serves without built-in code.
"""
from __future__ import annotations

import importlib
import logging
import re
from types import ModuleType
from typing import Any, Callable, Iterator, Optional, Sequence

from fastapi import Depends, FastAPI
from fastapi.routing import APIRoute, APIRouter

from config import config
from services.module_host.built_in.errors import BuiltInRefused
from services.module_host.built_in.gate import BUILT_IN_GATE_ATTR, module_gate
from services.module_host.built_in.host import ModuleHost
from services.module_host.built_in.registry import REGISTRY, Registration
from services.module_host.errors import ManifestRefused
from services.module_host.ids import api_prefix, parse_module_id

logger = logging.getLogger(__name__)

# An absolute, dotted Python package name: identifiers joined by dots, never relative.
PACKAGE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")

NOT_A_PACKAGE_NAME = "BUILT_IN_MODULES names {package!r}, which is not an absolute Python package name."
CANNOT_IMPORT = "The built-in package {package} could not be imported: {cause}"
NO_MODULE_ID = "The built-in package {package} has no MODULE_ID: it names the module it is."
NOT_A_MODULE_ID = "The built-in package {package} has a MODULE_ID that is not a module id: {cause}"
NO_REGISTER = "The built-in package {package} has no register(host) function."
REGISTER_REFUSED = "The built-in package {package} was not loaded: {cause}"
REGISTER_FAILED = "The built-in package {package} was not loaded: its register(host) raised {cause}"
NOT_CLOSED = "Built-in routes are mounted only once load_built_in_modules has run and closed the registry."
NOT_AN_HTTP_ROUTE = ("The module {module} has a route {path} that is not an HTTP route its own router declares "
                     "(an included router, a websocket or a plain Starlette route): it would not carry its gate.")
NO_PERMISSION_GATE = ("The module {module} has a route {methods} {path} with no permission gate: each route "
                      "declares the key it needs with host.permission(name).")


def load_built_in_modules(packages: Optional[Sequence[str]] = None) -> None:
    """Import each package (``config.BUILT_IN_MODULES`` by default), hand its ``register`` a host for its
    ``MODULE_ID``, then close the registry. A no-op once it has run."""
    if REGISTRY.closed:
        logger.info("[module-host] built-in modules were already loaded; nothing more is loaded")
        return
    names = tuple(config.BUILT_IN_MODULES if packages is None else packages)
    for name in names:
        _load(name)
    REGISTRY.close()
    if names:
        logger.info("[module-host] built-in modules loaded: %s", ", ".join(names))


def mount_built_in_routes(app: FastAPI) -> None:
    """Include every registered router under its module's prefix, behind its gate; a route that is not an HTTP
    route of its own router, or carries no permission gate, stops start-up."""
    if not REGISTRY.closed:
        raise BuiltInRefused("closed", NOT_CLOSED)
    for registration in REGISTRY.registrations():
        if registration.router is None:
            continue
        served = gated_routes(registration)
        app.include_router(served, prefix=api_prefix(registration.module_id),
                           dependencies=[Depends(module_gate(registration.module_id))])
        logger.info("[module-host] %d built-in route(s) of %s mounted under %s", len(served.routes),
                    registration.module_id, api_prefix(registration.module_id))


def gated_routes(registration: Registration) -> APIRouter:
    """A new router holding the registered router's routes as they are now, each checked (module docstring)."""
    module_id = registration.module_id
    routes = list(registration.router.routes)
    for route in routes:
        if not isinstance(route, APIRoute):
            raise BuiltInRefused("route", NOT_AN_HTTP_ROUTE.format(module=module_id,
                                                                   path=getattr(route, "path", repr(route))))
        if not _carries_permission_gate(route, module_id):
            raise BuiltInRefused("route", NO_PERMISSION_GATE.format(
                module=module_id, methods="/".join(sorted(route.methods or ())), path=route.path))
    return APIRouter(routes=routes)


def _load(name: Any) -> None:
    """Import the package ``name`` and run its ``register`` with a host for its ``MODULE_ID``."""
    package = _imported(name)
    module_id = _module_id_of(name, package)
    register = getattr(package, "register", None)
    if not callable(register):
        raise BuiltInRefused("package", NO_REGISTER.format(package=name))
    REGISTRY.open_module(module_id, name)
    _registered(name, register, ModuleHost(module_id, REGISTRY))


def _imported(name: Any) -> ModuleType:
    if not isinstance(name, str) or PACKAGE_NAME.fullmatch(name) is None:
        raise BuiltInRefused("package", NOT_A_PACKAGE_NAME.format(package=name))
    try:
        return importlib.import_module(name)
    except Exception as error:
        logger.exception("[module-host] the built-in package %s could not be imported", name)
        raise BuiltInRefused("package", CANNOT_IMPORT.format(package=name, cause=_cause(error))) from error


def _module_id_of(name: str, package: ModuleType) -> str:
    module_id = getattr(package, "MODULE_ID", None)
    if module_id is None:
        raise BuiltInRefused("package", NO_MODULE_ID.format(package=name))
    try:
        return str(parse_module_id(module_id, field=f"{name}.MODULE_ID"))
    except ManifestRefused as refused:
        raise BuiltInRefused("id", NOT_A_MODULE_ID.format(package=name, cause=refused.message)) from refused


def _registered(name: str, register: Callable[[ModuleHost], Any], host: ModuleHost) -> None:
    try:
        register(host)
    except BuiltInRefused as refused:
        raise BuiltInRefused(refused.code, REGISTER_REFUSED.format(package=name, cause=refused.message)) from refused
    except Exception as error:
        logger.exception("[module-host] register(host) of the built-in package %s raised", name)
        raise BuiltInRefused("register", REGISTER_FAILED.format(package=name, cause=_cause(error))) from error


def _carries_permission_gate(route: APIRoute, module_id: str) -> bool:
    """Whether a dependency anywhere in ``route``'s tree is a permission gate ``module_id``'s host made."""
    return any(getattr(call, BUILT_IN_GATE_ATTR, None) == module_id for call in _calls(route.dependant))


def _calls(dependant: Any) -> Iterator[Any]:
    """Every dependency's callable in ``dependant``'s tree, depth first."""
    for sub in dependant.dependencies:
        if sub.call is not None:
            yield sub.call
        yield from _calls(sub)


def _cause(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


__all__ = ["gated_routes", "load_built_in_modules", "mount_built_in_routes"]
