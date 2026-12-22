"""PRD-313 US-103 — SQL that writes a watched table must be seen by the audit log.

A session records what it saves by itself. SQL written as text, and an ``insert()`` construct, it cannot
read, so each must sit inside ``with changes_to(db, "<table>", ...)``, or be named below with the reason
its change leaves no row. Reads the source; needs no database.

A table named by a variable is not seen. The one such writer is ``services/workspace_move/import_rows.py``:
an import brings a whole workspace in, and has a row of its own (``workspace_move:import``).
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

from core.database.base import Base
from core.workspaces.audit_watched import WATCHED

ROOT = Path(__file__).resolve().parent.parent
PARTS = ("api", "channels", "consumers", "core", "integrations", "modules", "services")
WRITES = re.compile(r"\b(?:INSERT\s+INTO|DELETE\s+FROM|UPDATE(?=\s+\w+\s+(?:AS\s+)?(?:\w+\s+)?SET\b))\s+(\w+)", re.I)
INSERTS = {"insert", "pg_insert"}
TABLES = {"agent_skills": "agent_skills", "agent_skills_table": "agent_skills"}  # joined with no class of its own
BULK = {"bulk_insert_mappings", "bulk_update_mappings"}  # these pass every event of a session by

# (file, table): why the change leaves no audit row of its own.
UNRECORDED: Dict[Tuple[str, str], str] = {
    ("api/agents.py", "agent_skills"): "the agent is deleted with them, and has its own row",
    ("channels/base.py", "channel_connections"): "message counters",
    ("channels/whatsapp_adapter.py", "channel_connections"): "message counters",
    ("core/credentials/usage.py", "workspace_tool_config"): "_execute_scoped, which runs it, compares the rows",
    ("core/llm/key_daily_check.py", "user_api_keys"): "the state of the last check",
    ("core/llm/key_refusals.py", "user_api_keys"): "the state of the last check",
    ("core/llm/model_notice.py", "user_api_keys"): "the state of the last check",
    ("core/seeds/seed_shopify_agents.py", "agent_app_assignments"): "the install's own agents, at start",
    ("services/workspace_webhook_address.py", "channel_connections"): "the workspace's new address, not the channel's",
    ("core/llm/model_refusals.py", "agents"): "the system notes that a provider refused the agent's model",
    ("core/seeds/seed_shopify_agents.py", "agents"): "the install's own agents, at start",
    ("modules/rag/access_tracking.py", "documents"): "read counters",
    ("modules/rag/ingestion/manager.py", "documents"): "recorded with record_with_cursor; the rest is processing state",
    ("services/document_reprocess_all.py", "documents"): "processing state",
    ("services/workspace_move/import_files.py", "documents"): "where an imported file landed; the import has its own row",
}


def _text(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(part.value if isinstance(part, ast.Constant) else " x " for part in node.values)
    return ""


def _covered(node: ast.With | ast.AsyncWith) -> List[str]:
    """The tables a ``with changes_to(db, "<table>", ...)`` names."""
    calls = [item.context_expr for item in node.items if isinstance(item.context_expr, ast.Call)]
    return [_text(call.args[1]) for call in calls
            if getattr(call.func, "id", getattr(call.func, "attr", "")) == "changes_to" and len(call.args) > 1]


def _written(node: ast.AST, models: Dict[str, str]) -> List[str]:
    """The watched tables this node writes, as text or as an ``insert(Model)``."""
    name = getattr(node.func, "id", getattr(node.func, "attr", "")) if isinstance(node, ast.Call) else ""
    if name == "insert" and not node.args and isinstance(node.func, ast.Attribute):  # Model.__table__.insert()
        owner = getattr(node.func.value, "value", node.func.value)
        return [models[owner.id]] if getattr(owner, "id", "") in models else []
    if name in INSERTS | BULK and node.args:
        target = node.args[0].value if isinstance(node.args[0], ast.Attribute) else node.args[0]
        return [models[target.id]] if isinstance(target, ast.Name) and target.id in models else []
    return [table.lower() for table in WRITES.findall(_text(node)) if table.lower() in WATCHED]


def _unseen(node: ast.AST, models: Dict[str, str], covered: Tuple[str, ...] = ()) -> Iterator[Tuple[int, str]]:
    if isinstance(node, (ast.With, ast.AsyncWith)):
        covered = (*covered, *_covered(node))
    for table in _written(node, models):
        if table not in covered:
            yield node.lineno, table
    if isinstance(node, ast.JoinedStr):
        return
    for child in ast.iter_child_nodes(node):
        yield from _unseen(child, models, covered)


def _models() -> Dict[str, str]:
    import main  # noqa: F401  (loads every model)

    named = {m.class_.__name__: m.local_table.name for m in Base.registry.mappers if m.local_table.name in WATCHED}
    return {**named, **TABLES}


def test_every_watched_table_is_a_model():
    models = set(_models().values())
    assert set(WATCHED) <= models


def test_the_list_names_real_columns():
    _models()
    for name, watched in WATCHED.items():
        columns = set(Base.metadata.tables[name].c.keys())
        named = {path.partition(".")[0] for path in watched.values} | watched.sizes | watched.keyed | watched.quiet
        assert named <= columns, f"{name}: {sorted(named - columns)}"
        assert not watched.quiet & ({p.partition(".")[0] for p in watched.values} | watched.sizes), name


def test_sql_that_writes_a_watched_table_is_recorded_or_says_why_not():
    models, found = _models(), set()
    unseen = []
    for part in PARTS:
        for path in sorted((ROOT / part).rglob("*.py")):
            name = path.relative_to(ROOT).as_posix()
            for line, table in _unseen(ast.parse(path.read_text(encoding="utf-8")), models):
                found.add((name, table))
                if (name, table) not in UNRECORDED:
                    unseen.append(f"{name}:{line} writes {table}")
    assert not unseen, "wrap each in changes_to(), or name it in UNRECORDED with its reason:\n" + "\n".join(unseen)
    assert set(UNRECORDED) <= found, f"no longer there: {sorted(set(UNRECORDED) - found)}"
