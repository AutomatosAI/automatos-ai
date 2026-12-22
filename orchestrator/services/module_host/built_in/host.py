"""PRD-288 Wave 2 (§10.2, D27) — the host the loader hands a built-in package's ``register``.

One ``ModuleHost`` is made for each package, for its ``MODULE_ID``, and it has exactly five functions. Each puts
the module's id on what it registers, refuses a name off its form, and is refused once the registry has closed
(``registry.py``):

* ``add_routes(router)``: the module's own ``APIRouter``, once. Core mounts it under ``/api/m/<namespace>/<slug>``
  behind the module's gate (``loader.mount_built_in_routes``); the module cannot choose another prefix.
* ``permission(name)``: the dependency a route declares; the caller's role must hold ``<id>:<name>`` (D16,
  ``gate.permission_gate``). The name follows a permission key's grammar (``ids.permission_key_name``).
* ``add_page(page_id)``: a screen this build ships, named as a manifest's page names it (§10.4): a lower-case
  letter, then up to 31 lower-case letters, digits or hyphens.
* ``add_job(name, handler, **options)``: a handler on the durable queue (``core.jobs.registry.job_handler``) under
  the kind ``<id>:<name>``, with the queue's own options.
* ``add_tables(metadata, migrations)``: the module's own tables and their chain, once, as
  ``built_in.tables.checked_chain`` checks and returns them (§10.5).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import APIRouter
from sqlalchemy import MetaData

from core.jobs.registry import Handler, job_handler, registered
from services.module_host.built_in.errors import BuiltInRefused
from services.module_host.built_in.gate import permission_gate
from services.module_host.built_in.registry import REGISTRY, BuiltInRegistry
from services.module_host.ids import KEY_SEPARATOR, permission_key_name
from services.module_host.manifest_pages import PAGE_ID_GRAMMAR

# A page's id (§10.4), by the one rule a manifest's pages follow (``manifest_pages.PAGE_ID_GRAMMAR``).
PAGE_ID = re.compile(PAGE_ID_GRAMMAR)

NOT_A_ROUTER = "The module {module} handed add_routes something that is not a FastAPI APIRouter."
NOT_A_NAME = ("The module {module} named a {what} {name!r}: a {what} name is a lower-case letter, then up to 31 "
              "lower-case letters, digits, '_' or '-'.")
NOT_A_PAGE_ID = ("The module {module} named a page {page!r}: a page id is a lower-case letter, then up to 31 "
                 "lower-case letters, digits or hyphens.")
KIND_TAKEN = "The module {module} registered the job {name}, but core already has a job of the kind {kind}."
JOB_REFUSED = "The module {module} registered the job {name} with options the durable queue refuses: {cause}"


class ModuleHost:
    """What a built-in package's ``register`` is handed: five functions, each for its own module id only."""

    def __init__(self, module_id: str, registry: BuiltInRegistry = REGISTRY) -> None:
        self._module_id = module_id
        self._registry = registry

    @property
    def module_id(self) -> str:
        """The module this host registers for."""
        return self._module_id

    def add_routes(self, router: APIRouter) -> None:
        """Register the module's own router, once; core mounts it under the module's prefix, gated."""
        if not isinstance(router, APIRouter):
            raise BuiltInRefused("route", NOT_A_ROUTER.format(module=self._module_id))
        self._registry.add_routes(self._module_id, router)

    def permission(self, name: str) -> Callable[..., Any]:
        """The dependency a route declares: the caller's role must hold ``<id>:<name>`` (D16)."""
        self._checked_name(name, "permission")
        self._registry.add_permission(self._module_id, name)
        return permission_gate(self._module_id, name)

    def add_page(self, page_id: str) -> None:
        """Register a screen this build ships, by the id a manifest's page names."""
        if not isinstance(page_id, str) or PAGE_ID.fullmatch(page_id) is None:
            raise BuiltInRefused("name", NOT_A_PAGE_ID.format(module=self._module_id, page=page_id))
        self._registry.add_page(self._module_id, page_id)

    def add_job(self, name: str, handler: Handler, **options: Any) -> None:
        """Register ``handler`` on the durable queue under the kind ``<id>:<name>``, with the queue's options.

        The registry's own refusals come first (closed, or the same job twice, which must never put a second
        handler on the queue); then a kind core already has, then the queue's own refusal of the options; the
        job's name is kept in the registry only once the queue has taken it."""
        kind = self._checked_name(name, "job")

        def admit() -> None:
            if kind in registered():
                raise BuiltInRefused("job", KIND_TAKEN.format(module=self._module_id, name=name, kind=kind))
            try:
                job_handler(kind, **options)(handler)
            except (TypeError, ValueError) as refused:
                raise BuiltInRefused("job", JOB_REFUSED.format(module=self._module_id, name=name,
                                                               cause=refused)) from refused

        self._registry.add_job(self._module_id, name, admit)

    def add_tables(self, metadata: MetaData, migrations: Path) -> None:
        """Register the module's own tables and their migration chain, once (§10.5)."""
        # Imported here: the chain's checks read Alembic, which an install with no built-in module never needs.
        from services.module_host.built_in.tables import checked_chain

        self._registry.add_tables(self._module_id, checked_chain(self._module_id, metadata, migrations))

    def add_tool(
        self,
        name: str,
        *,
        description: str,
        parameters: Any,
        handler: Callable[..., Any],
        permission: Optional[str] = None,
        requires_confirmation: Optional[bool] = None,
    ) -> str:
        """Register a tool for this built-in module (PRD-297 §5.4, US-201).

        Named ``m_<namespace>__<slug>__<name>`` (at most 64 characters), registered in the one
        ``ActionRegistry`` (up to ``config.MODULE_MAX_TOOLS`` per module), and offered only while the
        module is on to agents that work with it. Returns the full tool name."""
        from services.module_host.built_in.tools import build_tool, register_in_action_registry

        tool = build_tool(
            self._module_id,
            name,
            description=description,
            parameters=parameters,
            handler=handler,
            permission=permission,
            requires_confirmation=requires_confirmation,
        )
        self._registry.add_tool(self._module_id, tool, lambda: register_in_action_registry(tool))
        return tool.full_name

    def _checked_name(self, name: Any, what: str) -> str:
        """``<id>:<name>`` when ``name`` follows a permission key's grammar; refused otherwise."""
        key = f"{self._module_id}{KEY_SEPARATOR}{name}" if isinstance(name, str) else None
        if key is None or permission_key_name(self._module_id, key) is None:
            raise BuiltInRefused("name", NOT_A_NAME.format(module=self._module_id, what=what, name=name))
        return key


__all__ = ["PAGE_ID", "ModuleHost"]
