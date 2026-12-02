"""Registers the same job twice."""

from tests.fixtures.throwaway_built_in_module.jobs import sweep

MODULE_ID = "acme.jobtwice"


def register(host) -> None:
    """``sweep``, then ``sweep`` again."""
    host.add_job("sweep", sweep)
    host.add_job("sweep", sweep)
