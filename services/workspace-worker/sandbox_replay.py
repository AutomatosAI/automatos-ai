"""Replay a pre-executed sandbox command result for Canvas SDK Bash tool calls.

Reads a one-shot JSON file written by ``canvas_session_service`` after running
the approved Bash command inside ``sandbox-runner``, writes stdout/stderr,
unlinks the temp file, and exits with the container's exit code.
"""

from __future__ import annotations

import json
import os
import sys


def main() -> int:
    if len(sys.argv) != 2:
        sys.stderr.write("sandbox_replay: expected result file path\n")
        return 2
    path = sys.argv[1]
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"sandbox_replay: failed reading result: {exc}\n")
        return 1
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    stdout = data.get("stdout") or ""
    stderr = data.get("stderr") or ""
    if stdout:
        sys.stdout.write(stdout)
        sys.stdout.flush()
    if stderr:
        sys.stderr.write(stderr)
        sys.stderr.flush()
    return int(data.get("exit_code", 0))


if __name__ == "__main__":
    raise SystemExit(main())
