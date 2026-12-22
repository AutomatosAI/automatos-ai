"""prd314_slack_team_id_20261222: expand-only, bounded in its wait for a lock, and one child of its parent."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

from core.models.channels import ChannelConnection

VERSIONS = Path(__file__).resolve().parents[1] / "alembic" / "versions"
REVISION, PARENT = "prd314_slack_team_id_20261222", "prd311_w1_allow_agent_read_20261216"


def _module():
    spec = importlib.util.spec_from_file_location(REVISION, VERSIONS / f"{REVISION}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _statements(step: str) -> list:
    module, sent = _module(), []
    module.op = SimpleNamespace(execute=sent.append)
    getattr(module, step)()
    return sent


def test_it_follows_its_parent():
    assert (_module().revision, _module().down_revision) == (REVISION, PARENT)


def test_the_upgrade_adds_the_column_and_the_index_and_sets_its_wait_back_last():
    sent = _statements("upgrade")
    assert sent[0] == "SET LOCAL lock_timeout = '10s'" and sent[-1] == "SET LOCAL lock_timeout TO DEFAULT"
    assert "ADD COLUMN IF NOT EXISTS slack_team_id VARCHAR(64)" in sent[1]
    assert sent[2].startswith("CREATE UNIQUE INDEX IF NOT EXISTS uq_channel_connections_slack_team")
    assert sent[2].endswith("WHERE slack_team_id IS NOT NULL") and len(sent) == 4


def test_the_model_declares_what_the_migration_adds():
    table = ChannelConnection.__table__
    assert table.c.slack_team_id.nullable and table.c.slack_team_id.type.length == 64
    [index] = [i for i in table.indexes if i.name == "uq_channel_connections_slack_team"]
    assert index.unique
