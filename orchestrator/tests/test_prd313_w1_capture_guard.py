"""PRD-313 US-103 — SQL that writes a watched table must be seen by the audit log.

A session records what it saves by itself. SQL written as text, and an ``insert()`` construct, it cannot
read, so each must sit inside ``with changes_to(db, "<table>", ...)``, or be an insert whose function then calls
``record_new(db, "<table>", ...)``, or be named below with the reason its change leaves no row. Reads the
source; only the columns of the tables that have no model are read from the database.

A table named by a variable is not seen. The one such writer is ``services/workspace_move/import_rows.py``:
an import brings a whole workspace in, and has a row of its own (``workspace_move:import``).
"""
from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import inspect
from sqlalchemy.orm import Session

from core.database.base import Base
from core.database.database import engine
from core.workspaces.audit_watched import NO_MODEL, WATCHED
from tests.helpers_prd289_rooms import scheduled_tasks_table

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
    ("modules/rag/ingestion/new_version.py", "documents"): "recorded with record_with_cursor; the rest is processing state",
    ("modules/rag/ingestion/chunk_store.py", "documents"): "processing state",
    ("modules/rag/ingestion/document_status.py", "documents"): "processing state",
    ("modules/tools/discovery/document_key_writes.py", "documents"): "processing state",
    ("services/document_reprocess_all.py", "documents"): "processing state",
    ("services/workspace_move/import_files.py", "documents"): "where an imported file landed; the import has its own row",
    ("api/codegraph.py", "codegraph_projects"): "indexing state",
    ("api/session_tools.py", "board_tasks"): "the state of the agent's session on the ticket",
    ("core/auth/first_admin.py", "workspaces"): "_TAKE_OWNERSHIP, compared where it runs",
    ("core/credentials/usage.py", "nl2sql_training_examples"): "deleted with their source, which has its own row",
    ("core/credentials/usage.py", "semantic_dimensions"): "deleted with their source, which has its own row",
    ("core/credentials/usage.py", "semantic_metrics"): "deleted with their source, which has its own row",
    ("core/credentials/usage.py", "sandbox_git_grants"): "_execute_scoped, which runs it, compares the rows",
    ("core/models/ticket_numbers.py", "board_tasks"): "prose, not SQL",
    ("core/seeds/seed_default_workspace.py", "workspaces"): "the install's own first workspace, at start",
    ("core/seeds/seed_local_first_run.py", "workspaces"): "the install's own first workspace, at start",
    ("integrations/vertical_products.py", "workspaces"): "which product a workspace came from, as the product is joined",
    ("modules/codegraph/codegraph_service.py", "codegraph_projects"): "indexing state",
    ("modules/codegraph/map_store.py", "codegraph_projects"): "indexing state",
    ("modules/documents/thumbnails/job.py", "deliverables"): "the picture shown for it",
    ("modules/tools/discovery/document_generate_key_view.py", "deliverables"): "which key made it, in the call that did",
    ("services/board_dispatcher.py", "board_tasks"): "the dispatcher moving a run along",
    ("services/cli_host_service.py", "board_tasks"): "a note in the ticket's session",
    ("services/daily_spend_guard.py", "board_tasks"): "the system letting tickets go on once there is money again",
    ("services/deliverable_service.py", "deliverables"): "the two upserts, compared where they run",
    ("services/gdpr_service.py", "workspaces"): "closing a workspace that is being erased, which leaves a receipt",
    ("services/module_host/records/export.py", "workspace_modules"): "when it was last exported; the export has its own row",
    ("services/module_host/switching.py", "workspace_modules"): "switching a module has its own row",
    ("services/proactive/follow_ups.py", "agent_scheduled_tasks"): "a follow-up has its own rows (proactive:follow_up_*)",
    ("services/rooms/schedules.py", "agent_scheduled_tasks"): "a room's schedule has its own rows (room:schedule_*)",
    ("services/rooms/ticket_rooms.py", "board_tasks"): "the link to a room, which has its own row",
    ("services/scheduled_task_endings.py", "agent_scheduled_tasks"): "the last error of a run, or a one-shot skipped when due",
    ("services/scheduled_task_steps.py", "agent_scheduled_tasks"): "the scheduler counting a run",
    ("services/session_uploads.py", "board_tasks"): "the state of the agent's session on the ticket",
    ("services/ticket_pr_merge.py", "board_tasks"): "the merge has its own row (task:pull_request_merged)",
    ("services/ticket_pull_request.py", "board_tasks"): "the agent's own call has a row; taking it off has one (task:pull_request_removed)",
    ("services/watch_service.py", "watches"): "the watcher taking the ones that are due",
    ("services/workspace_move/import_files.py", "deliverables"): "where an imported file landed; the import has its own row",
    ("services/workspace_purge.py", "workspaces"): "the workspace is being erased, which leaves a receipt",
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


def _new_rows(function: ast.AST) -> List[str]:
    """``new:<table>`` for each table whose new row this function names to ``record_new``."""
    return [f"new:{_text(call.args[1])}" for call in ast.walk(function)
            if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "record_new" and len(call.args) > 1]


def _inserts(node: ast.AST) -> bool:
    return bool(re.search(r"\bINSERT\s+INTO\b", _text(node), re.I))


def _unseen(node: ast.AST, models: Dict[str, str], covered: Tuple[str, ...] = ()) -> Iterator[Tuple[int, str]]:
    if isinstance(node, (ast.With, ast.AsyncWith)):
        covered = (*covered, *_covered(node))
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        covered = (*covered, *_new_rows(node))
    for table in _written(node, models):
        if table not in covered and not (_inserts(node) and f"new:{table}" in covered):
            yield node.lineno, table
    if isinstance(node, ast.JoinedStr):
        return
    for child in ast.iter_child_nodes(node):
        yield from _unseen(child, models, covered)


def _models() -> Dict[str, str]:
    import main  # noqa: F401  (loads every model)

    named = {m.class_.__name__: m.local_table.name for m in Base.registry.mappers if m.local_table.name in WATCHED}
    return {**named, **TABLES}


# ``create_all`` does not build agent_reports; its migrations do, and what they made is rolled back.
REPORTS = ("prd76_agent_reports", "prd76_agent_reports_nullable_agent", "wave1c_report_signals", "observability_evidence")


def _columns_without_a_model() -> Dict[str, set]:
    """Of each NO_MODEL table, from the database."""
    with Session(bind=engine) as db:
        scheduled_tasks_table(db)
        connection = db.connection()
        if not inspect(connection).has_table("agent_reports"):
            with Operations.context(MigrationContext.configure(connection)):
                for revision in REPORTS:
                    _migration(revision).upgrade()
        database = inspect(connection)
        found = {name: {column["name"] for column in database.get_columns(name)} for name in NO_MODEL}
        db.rollback()
    return {**found, "agent_reports": found["agent_reports"] | {"deleted_at"}}  # prd133b adds it, with a view


def _migration(revision: str):
    spec = importlib.util.spec_from_file_location(revision, ROOT / "alembic" / "versions" / f"{revision}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_watched_table_is_a_model():
    models = set(_models().values())
    assert set(WATCHED) - NO_MODEL <= models
    assert not NO_MODEL & models, "it has a model now: take it off NO_MODEL"


def test_the_list_names_real_columns():
    _models()
    unmodelled = _columns_without_a_model()
    for name, watched in WATCHED.items():
        columns = unmodelled[name] if name in NO_MODEL else set(Base.metadata.tables[name].c.keys())
        named = {path.partition(".")[0] for path in watched.values} | watched.sizes | watched.keyed | watched.quiet
        assert named <= columns, f"{name}: {sorted(named - columns)}"
        assert name in NO_MODEL or name in TABLES.values() or set(watched.key) == {
            column.name for column in Base.metadata.tables[name].primary_key}, f"{name}: {watched.key} is not its key"
        assert not watched.quiet & ({p.partition(".")[0] for p in watched.values} | watched.sizes), name


def test_sql_that_writes_a_watched_table_is_recorded_or_says_why_not():
    models, found = _models(), set()
    unseen = []
    for part in PARTS:
        for path in sorted((ROOT / part).rglob("*.py")):
            name = path.relative_to(ROOT).as_posix()
            if "/tests/" in name:
                continue
            for line, table in _unseen(ast.parse(path.read_text(encoding="utf-8")), models):
                found.add((name, table))
                if (name, table) not in UNRECORDED:
                    unseen.append(f"{name}:{line} writes {table}")
    assert not unseen, "wrap each in changes_to(), or name it in UNRECORDED with its reason:\n" + "\n".join(unseen)
    assert set(UNRECORDED) <= found, f"no longer there: {sorted(set(UNRECORDED) - found)}"
