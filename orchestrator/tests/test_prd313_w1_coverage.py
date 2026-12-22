"""PRD-313 US-106: every route that changes something is in ``reports/audit-coverage.json``, with the audit
rows it leaves or the reason it leaves none; and every tool that is not a read leaves its two.

A new route fails here until somebody decides. Most need no code: a change to a table in
``core.workspaces.audit_watched`` leaves ``<kind>:created``, ``:updated`` or ``:deleted`` by itself. Work outside
our own database takes ``core.workspaces.audit_route.records``. A reason is a claim a reviewer can check, so pick
the one that is true, and say it in the pull request.
"""
from __future__ import annotations

import ast
import inspect
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterator, Set, Tuple

import pytest

from core.workspaces.audit_capture import CREATED, DELETED, PART_VERBS, UPDATED
from core.workspaces.audit_watched import WATCHED
from modules.tools.discovery.action_registry import get_action_registry, normalize_permission_level
from modules.tools.discovery.platform_executor import PLATFORM_HANDLERS
from modules.tools.execution.action_rows import READ, READS, Call, _worth_a_row
from modules.tools.execution.unified_executor import UnifiedToolExecutor

ORCHESTRATOR = Path(__file__).resolve().parents[1]
REPORTS = ORCHESTRATOR / "reports"
CHANGING = {"POST", "PUT", "PATCH", "DELETE"}
COVERAGE = json.loads((REPORTS / "audit-coverage.json").read_text())
ROUTES, REASONS = COVERAGE["routes"], COVERAGE["reasons"]
SAVES = re.compile(r"\.(commit|add|add_all|delete|flush|merge)\(|\b(INSERT INTO|DELETE FROM|UPDATE \w+ SET)\b")
SOURCES = ("api", "channels", "core", "modules", "services", "config.py")
# An action whose last word is chosen where it is written: the file, and how the first part is spelt there.
MADE_WHERE_WRITTEN = {
    "module_record:": "services/module_host/records/audit.py",
    "product.workspace_": "services/product_lifecycle.py",
    "product.": "api/admin_products.py",
}


def _changing_routes() -> Set[str]:
    manifest = json.loads((REPORTS / "route-manifest.json").read_text())["routes"]
    return {f"{route['method']} {route['path']}" for route in manifest if route["method"] in CHANGING}


def _watched_actions() -> Set[str]:
    """What ``audit_capture`` calls the changes it sees."""
    actions: Set[str] = set()
    for watched in WATCHED.values():
        verbs = PART_VERBS.values() if watched.part else (CREATED, UPDATED, DELETED)
        actions |= {f"{watched.kind}:{watched.part}_{verb}" if watched.part else f"{watched.kind}:{verb}" for verb in verbs}
    return actions


def _strings(tree: ast.AST) -> Iterator[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value


@pytest.fixture(scope="module")
def written() -> Set[str]:
    """Every string in the product's own code: an action written by hand is one of them."""
    found: Set[str] = set()
    for source in SOURCES:
        path = ORCHESTRATOR / source
        for file in [path] if path.is_file() else path.rglob("*.py"):
            if "tests" not in file.parts:
                found |= set(_strings(ast.parse(file.read_text())))
    return found


def test_every_changing_route_says_what_it_leaves():
    missing, gone = _changing_routes() - set(ROUTES), set(ROUTES) - _changing_routes()

    assert not missing, f"add these to reports/audit-coverage.json: {sorted(missing)}"
    assert not gone, f"these routes no longer exist, take them out: {sorted(gone)}"


def test_every_action_named_is_one_the_product_writes(written):
    known = _watched_actions() | written
    unknown: Dict[str, list] = {}
    for route, leaves in ROUTES.items():
        for action in leaves if isinstance(leaves, list) else ():
            if action not in known and not _made_where_written(action, written):
                unknown.setdefault(action, []).append(route)

    assert not unknown, f"nothing writes these actions: {unknown}"


def _recorded_routes() -> Iterator[Tuple[str, str, str]]:
    """(method, the end of the path, action) of each route with ``@records(action, …)`` on it."""
    for file in (ORCHESTRATOR / "api").rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text())):
            calls = [d for d in getattr(node, "decorator_list", ()) if isinstance(d, ast.Call) and d.args]
            actions = [c.args[0].value for c in calls if isinstance(c.func, ast.Name) and c.func.id == "records"]
            for call in calls:
                method = call.func.attr.upper() if isinstance(call.func, ast.Attribute) else ""
                if method in CHANGING:
                    yield from ((method, call.args[0].value, action) for action in actions)


def test_a_route_that_records_an_action_is_listed_with_it():
    recorded = list(_recorded_routes())
    unlisted = [each for each in recorded if not any(
        route.startswith(f"{each[0]} ") and route.endswith(each[1]) and each[2] in leaves for route, leaves in ROUTES.items())]
    assert len(recorded) > 30 and unlisted == []


def _made_where_written(action: str, written: Set[str]) -> bool:
    for start, file in MADE_WHERE_WRITTEN.items():
        if action.startswith(start):
            strings = set(_strings(ast.parse((ORCHESTRATOR / file).read_text())))
            return start in strings and action.removeprefix(start) in strings
    return False


def test_a_route_with_no_row_gives_a_reason_and_every_reason_is_used():
    given = Counter(leaves for leaves in ROUTES.values() if isinstance(leaves, str))

    assert set(given) == set(REASONS)
    assert all(leaves for leaves in ROUTES.values()), "an empty list says nothing: name the actions or the reason"


def test_the_list_is_kept_in_order():
    assert list(ROUTES) == sorted(ROUTES)


def test_every_tool_that_is_not_a_read_leaves_its_two_rows():
    """Tools need no list of their own: the gate gives each one a row unless it is marked as a read."""
    actions = get_action_registry().get_all()
    gate = UnifiedToolExecutor.__new__(UnifiedToolExecutor)
    silent = {action.name for action in actions
              if not _worth_a_row(Call(), action.name, gate._classify_risk(action.name, False), False)}
    reads = {action.name for action in actions if normalize_permission_level(action.permission_level) == READ}

    assert silent == reads
    assert READS.isdisjoint({action.name for action in actions} - reads)


def test_a_tool_marked_as_a_read_saves_nothing():
    saving = [action.name for action in get_action_registry().get_all()
              if normalize_permission_level(action.permission_level) == READ and action.name in PLATFORM_HANDLERS
              and SAVES.search(inspect.getsource(inspect.unwrap(PLATFORM_HANDLERS[action.name])))]

    assert saving == [], "mark these as writes, so that a call to one is recorded"
