#!/usr/bin/env python3
"""PRD-288 §10.5 (D30) — run each loaded built-in module's own migration chain to its head.

The deploy step that runs core's migrations (``docker-entrypoint.sh``, ``run_migration_step``) runs this right
after them, and only when ``BUILT_IN_MODULES`` names a package: it loads the built-in modules the setting names,
then runs every chain they registered (``services.module_host.built_in.tables.upgrade_chains``), each in one
transaction, on core's database.

* When every chain ran: one line per chain, naming the module. A chain already at its head does nothing, so a
  second run is safe.
* No built-in module, or none with tables: it prints nothing, exits 0 and never connects to the database.
* A module that cannot be loaded or whose chain fails: the refusal, naming the module, on stderr, and exit 1, so
  the boot stops as it does when a core migration fails. Nothing goes to stdout then; when chains before the
  failing one ran, the refusal's last sentence names those modules, whose tables stay at their head.

Usage: python -m scripts.upgrade_built_in_chains   (from /app, as the entrypoint runs it)
"""
from __future__ import annotations

import sys

from services.module_host.built_in.errors import BuiltInRefused
from services.module_host.built_in.loader import load_built_in_modules
from services.module_host.built_in.registry import table_chains
from services.module_host.built_in.tables import upgrade_chains

PREFIX = "upgrade_built_in_chains"


def main() -> int:
    """Load the built-in modules, run their chains to their heads; 0 when every one ran, 1 when one failed."""
    try:
        load_built_in_modules()
        ran = upgrade_chains(table_chains())
    except BuiltInRefused as refused:
        print(f"{PREFIX}: {refused.message}", file=sys.stderr)
        return 1
    for module_id in ran:
        print(f"{PREFIX}: {module_id}: its tables are at their head")
    return 0


if __name__ == "__main__":
    sys.exit(main())
