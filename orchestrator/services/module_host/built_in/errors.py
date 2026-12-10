"""PRD-288 Wave 2 (§10.1, §10.2) — the one error the loader raises when it refuses built-in code.

A refusal stops start-up: the app is never half loaded. ``code`` says what kind of problem it is; ``message`` is
one sentence for the operator reading the start-up log that names what was refused and why.
"""
from __future__ import annotations

# What each code means:
# 'package'    a package named in BUILT_IN_MODULES cannot be imported, or has no MODULE_ID or register
# 'id'         a package's MODULE_ID is not a module id
# 'register'   a package's register(host) raised
# 'duplicate'  a second package with a module id already loaded
# 'twice'      one module registered the same thing twice (its routes, a page, a job, its tables)
# 'closed'     a registration after the registry closed, or a mount before it closed
# 'name'       a permission, page or job name off its form
# 'route'      a route in a built-in router that is not an HTTP route, answers OPTIONS, carries no permission
#              gate, or changes something with only the read key
# 'job'        the durable queue refused a job's options, or core already has a job of that kind
# 'tables'     a module's tables or their chain (``built_in/tables.py``)
# 'tool'       a module's tool registration (``built_in/tools.py``)
BUILT_IN_REFUSAL_CODES = (
    "package", "id", "register", "duplicate", "twice", "closed", "name", "route", "job", "tables", "tool",
)


class BuiltInRefused(RuntimeError):
    """Built-in code the loader refuses. ``code`` is a short slug; ``message`` is one sentence naming what was
    refused and why."""

    code: str
    message: str

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


__all__ = ["BUILT_IN_REFUSAL_CODES", "BuiltInRefused"]
