"""PRD-328 Wave 1 & Wave 2 CLI tests: automatos trajectory export, import, list."""
from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

from click.testing import CliRunner

from automatos_cli.main import cli


def test_trajectory_export_writes_file_and_uses_human_client(tmp_path: Path):
    run_id = str(uuid4())
    out_file = tmp_path / "run.atif.jsonl"
    sample = '{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"trajectories"}}\n'

    fake_client = MagicMock()
    fake_client.__enter__.return_value = fake_client
    fake_client.request_text.return_value = (sample, {"x-atif-sha256": hashlib.sha256(sample.encode("utf-8")).hexdigest()})

    with patch("automatos_cli.commands.trajectories.human_client", return_value=fake_client):
        result = CliRunner().invoke(
            cli,
            ["trajectory", "export", "pdlc-change", run_id, "--out", str(out_file)],
        )

    assert result.exit_code == 0, result.output
    assert out_file.read_text(encoding="utf-8") == sample


def test_trajectory_import_and_list_commands(tmp_path: Path):
    in_file = tmp_path / "claude.jsonl"
    in_file.write_text('{"type":"user","sessionId":"s1","message":{"role":"user","content":"hi"}}\n', encoding="utf-8")

    fake_client = MagicMock()
    fake_client.__enter__.return_value = fake_client
    fake_client.request_bytes_json.return_value = {"id": str(uuid4()), "source_runtime": "claude-code", "status": "imported"}
    fake_client.request_json.return_value = {"items": [{"id": "t1", "source_runtime": "claude-code", "status": "imported", "action_count": 2, "failed_action_count": 0, "title": "Session"}], "count": 1}

    with patch("automatos_cli.commands.trajectories.human_client", return_value=fake_client):
        r1 = CliRunner().invoke(cli, ["trajectory", "import", str(in_file), "--format", "claude-code"])
        r2 = CliRunner().invoke(cli, ["trajectory", "list", "--status", "imported"])

    assert r1.exit_code == 0, r1.output
    assert r2.exit_code == 0, r2.output
    fake_client.request_bytes_json.assert_called_once()
    fake_client.request_json.assert_called_once()
