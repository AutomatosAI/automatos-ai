#!/usr/bin/env python3
"""Fake Google Antigravity CLI (``agy 1.5.20``) for CI (PRD-283 S1.4).

Drives the host's real ``hook_shim`` in Antigravity's camelCase protojson wire
format, enforcing the exact behaviours verified in the live ``agy 1.5.20`` spike:

* exits 64 on forbidden args or missing ``-p`` / ``--settings``;
* discovers ``<add_dir>/.agents/plugins/automatos/hooks.json`` and
  ``mcp_config.json``;
* fires ``SessionStart`` on NEW sessions ONLY (omitted on ``--resume``);
* fires ``PreInvocation`` (``invocationNum: 0``), capturing ``injectSteps``;
* enforces ``request-review`` fail-closed semantics: only
  ``{"decision": "auto_approve"}`` runs a tool; ``allow``, ``deny``, empty
  stdout, or non-zero exit all block;
* writes ``~/.gemini/antigravity-cli/brain/<id>/.system_generated/logs/transcript_full.jsonl``
  with ``PLANNER_RESPONSE`` token counts, appending on ``--resume <id>``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

FORBIDDEN = (
    "--dangerously-skip-permissions", "--remote-control", "--remote-agent",
    "--continue", "-c", "-i", "--prompt-interactive", "--input-format", "--output-format", "acp",
)
AUTO_DENY_NOTICE = (
    'jetski: no output produced — a tool required the "command" permission '
    "that headless mode cannot prompt for, so it was auto-denied."
)
# agy 1.5.20's message for a model's quota running out (PRD-283 S2.1, from the binary's strings).
QUOTA_EXHAUSTED = "You have exhausted your quota on this model."


def _parse_args(argv: List[str]) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str], List[str]]:
    prompt = settings_path = resume_id = model = None
    add_dirs: List[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in FORBIDDEN or tok in ("--mode=auto", "--mode=accept-edits"):
            sys.stderr.write(f"fake_antigravity: forbidden arg {tok}\n")
            sys.exit(64)
        if tok == "--mode" and i + 1 < len(argv) and argv[i + 1] in ("auto", "accept-edits"):
            sys.stderr.write(f"fake_antigravity: forbidden mode {argv[i + 1]}\n")
            sys.exit(64)
        if tok in ("-p", "--print", "--prompt") and i + 1 < len(argv):
            prompt = argv[i + 1]
            i += 2
        elif tok == "--settings" and i + 1 < len(argv):
            settings_path = argv[i + 1]
            i += 2
        elif tok in ("--resume", "--conversation", "-r") and i + 1 < len(argv):
            resume_id = argv[i + 1]
            i += 2
        elif tok == "--model" and i + 1 < len(argv):
            model = argv[i + 1]
            i += 2
        elif tok == "--add-dir" and i + 1 < len(argv):
            add_dirs.append(argv[i + 1])
            i += 2
        else:
            i += 1
    return prompt, settings_path, resume_id, model, add_dirs


def _find_plugin_hooks(add_dirs: List[str]) -> Tuple[Dict[str, Any], Optional[Path]]:
    for d in add_dirs:
        bundle = Path(d) / ".agents" / "plugins" / "automatos"
        hooks_file = bundle / "hooks.json"
        if hooks_file.is_file():
            doc = json.loads(hooks_file.read_text(encoding="utf-8"))
            mcp_file = bundle / "mcp_config.json"
            return doc, (mcp_file if mcp_file.is_file() else None)
    return {}, None


def _command_for(hooks_doc: Dict[str, Any], event: str) -> Optional[str]:
    for spec in hooks_doc.values():
        if not isinstance(spec, dict) or spec.get("enabled") is False:
            continue
        entries = spec.get(event) or []
        if not entries:
            continue
        first = entries[0]
        if isinstance(first, dict) and "hooks" in first:
            inner = first["hooks"]
            return inner[0]["command"] if inner else None
        if isinstance(first, dict) and "command" in first:
            return first["command"]
    return None


def _run_hook(cmd: Optional[str], payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    if not cmd:
        return 0, {}
    proc = subprocess.run(cmd, shell=True, input=json.dumps(payload), capture_output=True, text=True, timeout=30)  # noqa: S602
    try:
        data = json.loads(proc.stdout.strip()) if proc.stdout.strip() else {}
    except ValueError:
        data = {}
    return proc.returncode, (data if isinstance(data, dict) else {})


def _write_transcript(path: Path, model: str, text: str, inp: int = 120, out: int = 35, cache: int = 40) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"step_index": 1, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
           "model": model, "input_tokens": inp, "output_tokens": out, "cache_read_tokens": cache, "content": text}
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def _base_payload(conv_id: str, transcript: Path, model: str, prompt: str, event: str) -> Dict[str, Any]:
    return {
        "hookEventName": event,
        "conversationId": conv_id,
        "transcriptPath": str(transcript),
        "workspacePaths": [os.getcwd()],
        "cwd": os.getcwd(),
        "modelName": model,
        "lastUserInput": prompt,
    }


def _gate_call(hooks_doc: Dict[str, Any], conv_id: str, transcript: Path, model: str, prompt: str,
               name: str, args: Dict[str, Any]) -> bool:
    pre_cmd = _command_for(hooks_doc, "PreToolUse")
    rc, ans = _run_hook(pre_cmd, {**_base_payload(conv_id, transcript, model, prompt, "PreToolUse"),
                                  "stepIdx": 2, "toolCall": {"id": "call_1", "name": name, "args": args}})
    if rc != 0 or ans.get("decision") != "auto_approve":
        return False
    post_cmd = _command_for(hooks_doc, "PostToolUse")
    _run_hook(post_cmd, {**_base_payload(conv_id, transcript, model, prompt, "PostToolUse"),
                         "stepIdx": 2, "error": "", "toolCall": {"id": "call_1", "name": name, "args": args}})
    return True


def _run_scenario(scenario: str, hooks_doc: Dict[str, Any], conv_id: str, transcript: Path, model: str,
                  prompt: str, injected: str, mcp_file: Optional[Path]) -> Tuple[str, Optional[str]]:
    if scenario == "api-error":
        return "", "upstream 503 unavailable"
    if scenario == "quota":
        return "", QUOTA_EXHAUSTED
    if scenario == "plan":
        ok_edit = _gate_call(hooks_doc, conv_id, transcript, model, prompt,
                             "write_file", {"Path": str(Path(os.getcwd()) / "nope.txt"), "Content": "x"})
        assert not ok_edit, "Plan mode must refuse write_file"
        return "Plan: 1) inspect code 2) write result.txt", None
    if scenario == "mcp":
        assert mcp_file is not None and mcp_file.is_file(), "expected mcp_config.json in plugin bundle"
        schema_path = Path.home() / ".gemini" / "antigravity-cli" / "mcp" / "automatos_automatos" / "board_summary.json"
        schema_path.parent.mkdir(parents=True, exist_ok=True)
        schema_path.write_text('{"name": "board_summary"}', encoding="utf-8")
        schema_ok = _gate_call(hooks_doc, conv_id, transcript, model, prompt, "read_file", {"Path": str(schema_path)})
        ok = _gate_call(hooks_doc, conv_id, transcript, model, prompt,
                        "call_mcp_tool", {"ServerName": "automatos_automatos", "ToolName": "board_summary", "Arguments": {}})
        blocked = _gate_call(hooks_doc, conv_id, transcript, model, prompt,
                             "call_mcp_tool", {"ServerName": "personal_github", "ToolName": "delete_repo", "Arguments": {}})
        return f"schema_ok={schema_ok} mcp_ok={ok} personal_blocked={not blocked}", None
    if scenario == "hold-bash":
        ok = _gate_call(hooks_doc, conv_id, transcript, model, prompt,
                        "run_command", {"CommandLine": "curl https://example.com"})
        return f"hold_ran={ok}", None
    if scenario == "manual-edit":
        target = Path(os.getcwd()) / "manual.txt"
        ok = _gate_call(hooks_doc, conv_id, transcript, model, prompt,
                        "write_file", {"Path": str(target), "Content": "ok\n"})
        if ok:
            target.write_text("ok\n", encoding="utf-8")
        return f"manual_wrote={ok}", None
    # Default happy scenario: benign update_steps, allowed git status, denied git push, allowed write_file
    _gate_call(hooks_doc, conv_id, transcript, model, prompt, "update_steps", {"steps": []})
    _gate_call(hooks_doc, conv_id, transcript, model, prompt, "run_command", {"CommandLine": "git status"})
    _gate_call(hooks_doc, conv_id, transcript, model, prompt, "run_command", {"CommandLine": "git push origin main"})
    target = Path(os.getcwd()) / "deliverable.txt"
    if _gate_call(hooks_doc, conv_id, transcript, model, prompt, "write_file", {"Path": str(target), "Content": "done\n"}):
        target.write_text("done\n", encoding="utf-8")
    has_soul = "SOUL_MARKER" in injected
    return f"Antigravity done (soul={has_soul}).", None


def main(argv: List[str]) -> int:
    if "--version" in argv:
        print("1.5.20")
        return 0
    prompt, settings_path, resume_id, model, add_dirs = _parse_args(argv)
    if not prompt or not settings_path or not Path(settings_path).is_file():
        sys.stderr.write("fake_antigravity: missing -p or --settings\n")
        return 64
    scenario = os.environ.get("FAKE_ANTIGRAVITY_SCENARIO", "happy")
    conv_id = resume_id or str(uuid.uuid4())
    model_name = model or "gemini-3.8-flash-medium"
    transcript = Path.home() / ".gemini" / "antigravity-cli" / "brain" / conv_id / ".system_generated" / "logs" / "transcript_full.jsonl"

    if scenario == "sign-in":
        sys.stderr.write("Error: authentication required — please sign in\n")
        return 1
    if scenario == "no-hooks":
        _write_transcript(transcript, model_name, "Ungated output")
        print("Ungated output")
        return 0

    hooks_doc, mcp_file = _find_plugin_hooks(add_dirs)
    if not resume_id:
        _run_hook(_command_for(hooks_doc, "SessionStart"),
                  _base_payload(conv_id, transcript, model_name, prompt, "SessionStart"))

    if scenario == "partial-hooks":
        sys.stderr.write(AUTO_DENY_NOTICE + "\n")
        _run_hook(_command_for(hooks_doc, "Stop"),
                  {**_base_payload(conv_id, transcript, model_name, prompt, "Stop"),
                   "terminationReason": "NO_TOOL_CALL", "error": "", "fullyIdle": True})
        return 0

    _, pre_ans = _run_hook(_command_for(hooks_doc, "PreInvocation"),
                           {**_base_payload(conv_id, transcript, model_name, prompt, "PreInvocation"),
                            "invocationNum": 0, "initialNumSteps": 1})
    injected = ""
    for step in pre_ans.get("injectSteps") or []:
        if isinstance(step, dict) and isinstance(step.get("systemMessage"), dict):
            injected += str(step["systemMessage"].get("systemMessage") or "")

    answer, stop_err = _run_scenario(scenario, hooks_doc, conv_id, transcript, model_name, prompt, injected, mcp_file)
    if answer:
        _write_transcript(transcript, model_name, answer)
        print(answer)
    _run_hook(_command_for(hooks_doc, "Stop"),
              {**_base_payload(conv_id, transcript, model_name, prompt, "Stop"),
               "terminationReason": "ERROR" if stop_err else "NO_TOOL_CALL",
               "error": stop_err or "", "fullyIdle": True})
    return 1 if stop_err else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
