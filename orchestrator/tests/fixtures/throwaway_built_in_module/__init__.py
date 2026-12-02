"""A throwaway built-in module that proves PRD-288 Wave 2's loader (§10.1). It lives in the tests and ships in no
image: no setting outside a test names it.

It registers what §10.1's example does, minus tables: a router with a GET and a POST, each behind its own
permission gate (``routes.py``), two pages and one job (``jobs.py``). ``variants/`` holds packages that break one
rule each, for the loader's refusals.
"""
from __future__ import annotations

from tests.fixtures.throwaway_built_in_module.jobs import sweep
from tests.fixtures.throwaway_built_in_module.routes import build_router

MODULE_ID = "acme.throwaway"
PAGES = ("overview", "incidents")
JOB = "sweep"
JOB_MAX_ATTEMPTS = 3


def register(host) -> None:
    """Register the router, both pages and the job with the module's host."""
    host.add_routes(build_router(host))
    for page_id in PAGES:
        host.add_page(page_id)
    host.add_job(JOB, sweep, max_attempts=JOB_MAX_ATTEMPTS)
