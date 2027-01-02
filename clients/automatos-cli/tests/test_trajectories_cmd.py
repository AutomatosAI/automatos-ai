"""PRD-328 Wave 1 CLI tests: automatos trajectory export (HumanApiClient)."""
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
    fake_client.request_text.assert_called_once_with(
        "GET",
        f"/api/v1/pdlc/changes/{run_id}/trajectory.atif.jsonl",
        params={"redact_pii": "true"},
    )
