"""PRD-286 Wave 2 (R2, R5): prd286_w2_added_to_disconnected_20261201, the wave's one migration.

* The revision chains onto ``prd277_w6b_phone_sign_in_20261121``; PRD-285 Wave 4's
  ``prd285_w4_models_per_workspace_20261202`` chains onto it, PRD-287 Wave 1's
  ``prd287_w1_key_state_and_facts_20261202`` onto that, PRD-288 Wave 1's ``prd288_w1_module_host_20261202``
  onto that, PRD-287 Wave 2's ``prd287_w2_suggested_model_20261202`` onto that, and PRD-289 Wave 1's
  ``prd289_w1_rooms_20261202`` onto that, and ``messages_chat_created_index_20261203`` onto that, and ``prd287_w4_key_tried_at_20261203`` onto that,
  and ``prd288_w3_records_and_pages_20261203`` onto that, ``prd289_w4_room_mute_20261203`` onto that, ``prd289_w2_agent_asks_20261203`` onto that, ``prd290_w1_module_owner_20261203`` onto that, ``prd291_w3_agents_unmapped_columns_20261203`` onto that, ``prd294_w1_scoring_removed_20261205`` onto that, ``prd293_w1_dead_settings_20261205`` onto that is the one head
  both head pins name
  (``test_prd209_alembic_single_head.py``'s ``EXPECTED_HEAD``, ``test_prd236_w1_routes.py``'s chain).
* Its upgrade is one ``UPDATE``: ``composio_connections`` rows ``added`` become ``disconnected``. It
  deletes nothing and changes no schema; its downgrade is the reverse ``UPDATE``.
* On Postgres, inside a transaction rolled back at the end: the upgrade run twice leaves every
  ``added`` row ``disconnected`` and every other row as it was; the downgrade turns them back.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import uuid
from pathlib import Path
from types import SimpleNamespace

from tests.test_prd286_w1_connected_means_connected import engine  # noqa: F401 (the fixture new_session binds to)

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd286_w2_added_to_disconnected_20261201", "prd277_w6b_phone_sign_in_20261121"
CHILD = "prd285_w4_models_per_workspace_20261202"  # PRD-285 Wave 4's revision, on this one
HEAD = "prd324_w3_stage2_drop_legacy_alerts_unique_20261229"  # PRD-321 Wave 3: release provenance & incident links, on PRD-321 Wave 2: rootless container builds & merge opt-in, on PRD-321 Wave 1B: PDLC approvals & GitHub links, on PRD-321 Wave 1A: PDLC apps and run-owned sandboxes, on indexes for frequent reads, on PRD-320 Wave 4: what starts a workflow by itself, on Wave 3: approvals, on Wave 2: drafts of workflows, on PRD-320 Wave 1: workflows, on PRD-317: what a prompt version aims at, on PRD-300: who made each server key, on PRD-300: the servers each telemetry datasource credential is sent to, on PRD-274: the spend cap, on PRD-303 US-C1: a product's end users in rooms, on the GDPR erasure audit change (audit_logs.workspace_id nullable), on PRD-301 US-104: a workspace's Studio look and its locks on theme_workspace_settings, on PRD-273 Wave 2: workspace_import_sources idempotency map, on PRD-300 W2 US-220: converts a module's stored page versions from automatos-page/v1 to A2UI 1.0 messages, on PRD-300 W2 US-201: adds dashboard_feed_values.tried_at, when a tool feed last ran, on agent slugs unique per workspace on every database, on PRD-300 Wave 1: the tables of dashboards and of their stored feed values, on PRD-294 Wave 3: a HARNESS change can name the stored prompt it targets, on PRD-294: the tables of prompt test cases and test runs, on one live version per stored prompt, and the table of prompt changes, on PRD-293 Wave 2, US-210: a model key and a channel credential record when and by whom they were set, on PRD-293 Wave 2, US-111: reranking has one switch and the Cohere key moves to the install's key store, on PRD-293 Wave 2, US-202: the two request limits get their new names and their defaults, and a spend limit somebody chose is marked as set here, on PRD-293 Wave 2, US-205 and US-117: the six seeded top P and penalty rows are deleted by category and key (bound parameters), on Auto's thinking level is Off in every workspace that never chose one, on PRD-293's spend limit, on who set a setting, on PRD-293 Wave 1's dead settings, on PRD-294 Wave 1's scoring drop, on PRD-291 Wave 3's agent columns, on PRD-290 Wave 1's module owner, on PRD-289 Wave 2's agent asks, on PRD-289 Wave 4's room mute, on PRD-288 Wave 3's, on PRD-287 Wave 4's key-check column, on the messages chat index, on PRD-289 Wave 1's, on PRD-287 Wave 2's
MIGRATION = VERSIONS / f"{REVISION}.py"
SCHEMA_CHANGES = re.compile(r"\b(DELETE FROM|TRUNCATE|DROP|ALTER TABLE|CREATE|INSERT INTO)\b", re.IGNORECASE)


def _assigned() -> dict:
    found = {}
    for node in ast.parse(MIGRATION.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return found


def _module():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _statements(step: str) -> list:
    module = _module()
    statements: list = []
    module.op = SimpleNamespace(execute=statements.append)
    getattr(module, step)()
    return statements


def _parents(down) -> list:
    return list(down) if isinstance(down, (list, tuple)) else [down] if down else []


def _revisions() -> dict:
    revisions = {}
    for path in VERSIONS.glob("*.py"):
        values = {}
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ("revision", "down_revision"):
                    values[node.targets[0].id] = ast.literal_eval(node.value)
        if isinstance(values.get("revision"), str):
            revisions[values["revision"]] = values.get("down_revision")
    return revisions


def test_the_revision_chains_onto_wave_6_part_2_and_prd285_w4_chains_onto_it():
    assert (_assigned()["revision"], _assigned()["down_revision"]) == (REVISION, PARENT)
    revisions = _revisions()
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    # PRD-285 Wave 4 chained prd285_w4_models_per_workspace_20261202 onto this revision, PRD-287 Wave 1
    # prd287_w1_key_state_and_facts_20261202 onto that, PRD-288 Wave 1 prd288_w1_module_host_20261202
    # onto that, PRD-287 Wave 2 prd287_w2_suggested_model_20261202 onto that, and PRD-289 Wave 1
    # prd289_w1_rooms_20261202 onto that, and messages_chat_created_index_20261203 onto that, and
    # prd287_w4_key_tried_at_20261203 onto that, and prd288_w3_records_and_pages_20261203 onto that, prd289_w4_room_mute_20261203 onto that, prd289_w2_agent_asks_20261203 onto that, prd290_w1_module_owner_20261203 onto that, prd291_w3_agents_unmapped_columns_20261203 onto that, prd294_w1_scoring_removed_20261205 onto that, prd293_w1_dead_settings_20261205 onto that, prd293_w1_setting_set_by_20261205 onto that, prd293_w1_spend_limit_20261205 onto that, so the one head
    # is PRD-293 Wave 1's (tests/test_prd289_w2_migration.py pins it).
    assert [rev for rev, down in revisions.items() if REVISION in _parents(down)] == [CHILD]
    heads = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    assert heads == {HEAD}
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert REVISION in single_head and f'EXPECTED_HEAD = "{HEAD}"' in single_head
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_upgrade_turns_added_into_disconnected_and_nothing_else():
    assert _statements("upgrade") == [
        "UPDATE composio_connections SET status = 'disconnected' WHERE status = 'added';",
    ]
    assert not [s for s in _statements("upgrade") if SCHEMA_CHANGES.search(s)], "no delete, no schema change"


def test_the_downgrade_reverses_it():
    assert _statements("downgrade") == [
        "UPDATE composio_connections SET status = 'added' WHERE status = 'disconnected';",
    ]
    assert not [s for s in _statements("downgrade") if SCHEMA_CHANGES.search(s)]


def _seed(s, tag):
    """A workspace's entity with one row in each status; answers the entity id."""
    from sqlalchemy import text

    from core.models.composio import ComposioConnection, ComposioEntity

    ws = uuid.uuid4()
    s.execute(text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), 'prd286-w2-migration')"), {"id": str(ws)})
    entity = ComposioEntity(workspace_id=ws, composio_entity_id=f"prd286-w2-{tag}")
    s.add(entity)
    s.flush()
    for app, status, account in (("ADDED", "added", None), ("ACTIVE", "active", "ca_1"),
                                 ("PENDING", "pending", None), ("ENDED", "disconnected", None)):
        s.add(ComposioConnection(entity_id=entity.id, app_name=f"W2M{app}{tag}", status=status, connection_id=account))
    s.flush()
    return entity.id


def _statuses(s, entity, tag):
    from sqlalchemy import text

    rows = s.execute(text("SELECT app_name, status, connection_id FROM composio_connections WHERE entity_id = :e"),
                     {"e": entity}).fetchall()
    return {row[0].replace("W2M", "").replace(tag, ""): (row[1], row[2]) for row in rows}


def test_on_postgres_the_upgrade_twice_and_the_downgrade(new_session):
    from sqlalchemy import text

    tag = uuid.uuid4().hex[:8].upper()
    s = new_session()
    try:
        entity = _seed(s, tag)
        module = _module()
        module.op = SimpleNamespace(execute=lambda sql: s.execute(text(sql)))
        module.upgrade()
        module.upgrade()  # safe to run twice
        assert _statuses(s, entity, tag) == {
            "ADDED": ("disconnected", None), "ACTIVE": ("active", "ca_1"),
            "PENDING": ("pending", None), "ENDED": ("disconnected", None),
        }
        assert s.execute(text("SELECT count(*) FROM composio_connections WHERE entity_id = :e"),
                         {"e": entity}).scalar() == 4, "no row is deleted"
        module.downgrade()
        assert _statuses(s, entity, tag)["ADDED"] == ("added", None)
        assert _statuses(s, entity, tag)["ACTIVE"] == ("active", "ca_1")
    finally:
        s.rollback()
        s.close()
