"""PRD-328 Wave 3 (US-305): Harbor Benchmark Eval Adapter (ATIF v2.0).

Wraps an Automatos agent/step execution inside Harbor's benchmark contract:
  - streams crash-safe redacted ``.atif-e.jsonl`` events during trial execution,
  - consolidates, normalizes & validates canonical ATIF v2.0 ``trajectory.atif.jsonl``,
  - emits Harbor's ``result.json`` manifest alongside ``trajectory.atif.jsonl``.

CLI usage:
    python -m evals.harbor_adapter --task path/to/task.json --out path/to/out_dir
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from uuid import uuid4

from services.trajectories.atif_v2 import (
    ATIF_SCHEMA_VERSION,
    consolidate_events,
    dump_atif_jsonl,
    utc_iso,
    validate_atif_jsonl,
)
from services.trajectories.normalizer import AutomatosActionNormalizer, normalize_document_actions
from services.trajectories.redaction import redact_jsonl_lines, scrub_text_bounded

HARBOR_RESULT_SCHEMA = "harbor-result@1"
DEFAULT_COMMAND_TIMEOUT_S = 60


@dataclass(frozen=True)
class HarborTaskSpec:
    task_id: str
    instruction: str
    commands: Sequence[str] = field(default_factory=tuple)
    expected_substring: Optional[str] = None
    timeout_seconds: int = DEFAULT_COMMAND_TIMEOUT_S
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HarborTaskSpec":
        raw_cmds = data.get("commands") or []
        cmds = tuple(str(c) for c in raw_cmds if isinstance(c, str) and c.strip())
        return cls(
            task_id=str(data.get("task_id") or data.get("id") or f"task-{uuid4().hex[:8]}"),
            instruction=str(data.get("instruction") or data.get("prompt") or ""),
            commands=cmds,
            expected_substring=str(data["expected_substring"]) if data.get("expected_substring") else None,
            timeout_seconds=max(1, min(int(data.get("timeout_seconds") or DEFAULT_COMMAND_TIMEOUT_S), 600)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class HarborTrialResult:
    schema_version: str
    task_id: str
    session_id: str
    status: str
    passed: bool
    reward: float
    trajectory_path: str
    trajectory_sha256: str
    step_count: int
    action_count: int
    failed_action_count: int
    interrupted_actions: List[Dict[str, str]]
    duration_ms: int
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task_id": self.task_id,
            "session_id": self.session_id,
            "status": self.status,
            "passed": self.passed,
            "reward": self.reward,
            "trajectory_path": self.trajectory_path,
            "trajectory_sha256": self.trajectory_sha256,
            "step_count": self.step_count,
            "action_count": self.action_count,
            "failed_action_count": self.failed_action_count,
            "interrupted_actions": list(self.interrupted_actions),
            "duration_ms": self.duration_ms,
            "error": self.error,
        }


StepExecutor = Callable[[str, int], Tuple[int, str]]


def _default_shell_executor(command: str, timeout_seconds: int) -> Tuple[int, str]:
    proc = subprocess.run(
        ["/bin/sh", "-c", command],
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    combined = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    return int(proc.returncode), combined


def _append_event(path: Path, record: Dict[str, Any]) -> None:
    line = scrub_text_bounded(json.dumps(record, separators=(",", ":"), ensure_ascii=False), redact_pii=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()


class HarborAgentAdapter:
    """Runs a Harbor benchmark task and writes validated ATIF v2.0 + result.json artifacts."""

    def __init__(
        self,
        *,
        agent_name: str = "automatos-harbor",
        agent_version: str = "0.10.0",
        executor: Optional[StepExecutor] = None,
    ) -> None:
        self.agent_name = agent_name
        self.agent_version = agent_version
        self._executor = executor or _default_shell_executor

    def _run_commands(
        self,
        spec: HarborTaskSpec,
        journal_path: Path,
        session_id: str,
        trajectory_id: str,
    ) -> Tuple[List[str], int, Optional[str]]:
        outputs: List[str] = []
        failed_cmds = 0
        error_msg: Optional[str] = None
        seq = 2
        for idx, cmd in enumerate(spec.commands, start=1):
            aid = f"cmd-{idx}"
            _append_event(journal_path, {
                "type": "event", "session_id": session_id, "trajectory_id": trajectory_id,
                "event": {
                    "event_id": f"ev-{seq}", "timestamp": utc_iso(),
                    "step": {
                        "source": "agent",
                        "content": [{"type": "action", "action_id": aid}],
                        "actions": [{"action_id": aid, "type": "tool", "name": "shell", "arguments": {"command": cmd}}],
                    },
                },
            })
            seq += 1
            try:
                exit_code, output = self._executor(cmd, spec.timeout_seconds)
                scrubbed = scrub_text_bounded(output, redact_pii=True)
                outputs.append(scrubbed)
                errored = exit_code != 0
                if errored:
                    failed_cmds += 1
                ev_act: Dict[str, Any] = {
                    "action_id": aid, "errored": errored,
                    "output": [{"type": "text", "text": scrubbed[:8192]}], "end_time": utc_iso(),
                }
                if errored:
                    ev_act["error"] = {"code": f"EXIT_{exit_code}", "message": f"exit_code={exit_code}"}
                _append_event(journal_path, {
                    "type": "event", "session_id": session_id, "trajectory_id": trajectory_id,
                    "event": {"event_id": f"ev-{seq}", "timestamp": utc_iso(), "action": ev_act},
                })
                seq += 1
            except (subprocess.TimeoutExpired, OSError, RuntimeError, ValueError) as exc:
                failed_cmds += 1
                error_msg = scrub_text_bounded(str(exc), redact_pii=True)
                _append_event(journal_path, {
                    "type": "event", "session_id": session_id, "trajectory_id": trajectory_id,
                    "event": {
                        "event_id": f"ev-{seq}", "timestamp": utc_iso(),
                        "action": {"action_id": aid, "errored": True, "error": {"code": "EXEC_ERROR", "message": error_msg}, "end_time": utc_iso()},
                    },
                })
                break
        return outputs, failed_cmds, error_msg

    def run_task(self, spec: HarborTaskSpec, out_dir: Path) -> HarborTrialResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        session_id = f"harbor-{spec.task_id}-{uuid4().hex[:8]}"
        trajectory_id = f"traj-{session_id}"
        journal_path = out_dir / "trajectory.atif-e.jsonl"
        trajectory_path = out_dir / "trajectory.atif.jsonl"
        result_path = out_dir / "result.json"

        started = time.monotonic()
        journal_path.write_text(
            json.dumps({"type": "meta", "meta": {"schema_version": ATIF_SCHEMA_VERSION, "document_type": "events"}}, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        _append_event(journal_path, {
            "type": "event", "session_id": session_id, "trajectory_id": trajectory_id,
            "event": {
                "event_id": "ev-0", "timestamp": utc_iso(),
                "trajectory": {"title": spec.task_id, "status": "running", "agent": {"name": self.agent_name, "version": self.agent_version}},
            },
        })
        _append_event(journal_path, {
            "type": "event", "session_id": session_id, "trajectory_id": trajectory_id,
            "event": {
                "event_id": "ev-1", "timestamp": utc_iso(),
                "step": {"source": "user", "content": [{"type": "text", "text": spec.instruction}]},
            },
        })

        outputs, failed_cmds, error_msg = self._run_commands(spec, journal_path, session_id, trajectory_id)
        combined_output = "\n".join(outputs)
        substring_ok = True if not spec.expected_substring else (spec.expected_substring in combined_output)
        passed = failed_cmds == 0 and error_msg is None and substring_ok

        _append_event(journal_path, {
            "type": "event", "session_id": session_id, "trajectory_id": trajectory_id,
            "event": {"event_id": "ev-final", "timestamp": utc_iso(), "trajectory": {"status": "completed" if passed else "failed"}},
        })

        scrubbed_events = "\n".join(redact_jsonl_lines(journal_path.read_text(encoding="utf-8").splitlines(), redact_pii=True)) + "\n"
        doc, interrupted = consolidate_events(scrubbed_events)
        normalize_document_actions(doc, AutomatosActionNormalizer(), overwrite=False)
        dumped = dump_atif_jsonl(doc)
        final_jsonl = "\n".join(redact_jsonl_lines(dumped.splitlines(), redact_pii=True)) + "\n"
        errors = [f for f in validate_atif_jsonl(final_jsonl) if f.severity == "ERROR"]
        if errors:
            raise ValueError(f"Harbor trajectory failed ATIF v2.0 validation: {errors[0]}")

        trajectory_path.write_text(final_jsonl, encoding="utf-8")
        sha256 = hashlib.sha256(final_jsonl.encode("utf-8")).hexdigest()
        all_steps = [s for t in doc.trajectories for s in t.steps]
        all_actions = [a for s in all_steps for a in (s.actions or [])]

        trial = HarborTrialResult(
            schema_version=HARBOR_RESULT_SCHEMA,
            task_id=spec.task_id,
            session_id=session_id,
            status="completed" if passed else "failed",
            passed=passed,
            reward=1.0 if passed else 0.0,
            trajectory_path=str(trajectory_path),
            trajectory_sha256=sha256,
            step_count=len(all_steps),
            action_count=len(all_actions),
            failed_action_count=sum(1 for a in all_actions if a.errored),
            interrupted_actions=list(interrupted),
            duration_ms=int((time.monotonic() - started) * 1000),
            error=error_msg,
        )
        result_path.write_text(json.dumps(trial.to_dict(), indent=2) + "\n", encoding="utf-8")
        return trial


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run an Automatos Harbor benchmark task and emit ATIF v2.0.")
    parser.add_argument("--task", required=True, help="Path to Harbor task JSON spec.")
    parser.add_argument("--out", required=True, help="Output directory for result.json and trajectory.atif.jsonl.")
    args = parser.parse_args(argv)
    spec_data = json.loads(Path(args.task).read_text(encoding="utf-8"))
    spec = HarborTaskSpec.from_dict(spec_data)
    result = HarborAgentAdapter().run_task(spec, Path(args.out))
    sys.stdout.write(json.dumps(result.to_dict()) + "\n")
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
