"""What the host announces to the backend about itself and the CLIs/sandbox runtimes it can run.

Moved out of ``session.py`` unchanged (PRD-283), which was past the 800-line bound.
Extended (Track C / IDEA-067) to report local sandbox runtimes (Docker Sandboxes ``sbx``
and ``docker`` CLI) alongside coding CLIs (``antigravity`` / ``agy``, ``claude``, ``codex``,
``copilot``) so remote SaaS hosts can serve both local Antigravity and local ``sbx`` jobs.
"""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from typing import Any, Dict, Optional

from . import __version__, dev_box
from .adapters import adapters
from .config import HostConfig
from .presets import REGISTRY


def _detect_binary_version(binary: str, flag: str = "--version") -> Dict[str, Any]:
    path = shutil.which(binary)
    if not path:
        return {"available": False, "path": None, "version": None}
    version: Optional[str] = None
    try:
        proc = subprocess.run(
            [path, flag], capture_output=True, text=True, errors="replace", timeout=3, check=False,
        )
        line = (proc.stdout or proc.stderr or "").strip().splitlines()
        version = line[0][:120] if line else None
    except (OSError, subprocess.SubprocessError, UnicodeError):
        version = None
    return {"available": True, "path": path, "version": version}


def host_capabilities(cfg: HostConfig) -> Dict[str, Any]:
    """What the host announces: every CLI the registry knows — present, version,
    served (preflight would pass) and, when not, why; ``providers`` is the served
    subset, which the backend's claim filter reads (design §8.2). Never a credential."""
    binaries = getattr(cfg, "cli_binaries", None) or {}
    served = adapters(binaries, getattr(cfg, "session_sandbox", None))
    clis: Dict[str, Any] = {}
    for cli_id, preset in REGISTRY.items():
        if cli_id in served:
            clis[cli_id] = served[cli_id].detect()
        else:
            clis[cli_id] = {"path": None, "version": None, "served": False, "tier": preset.tier,
                            "reason": f"{preset.label} is not served by this host yet (no adapter)"}
    sandbox_runtimes = {
        "sbx": _detect_binary_version("sbx"),
        "docker": _detect_binary_version("docker"),
    }
    return {
        "host_version": __version__,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "clis": clis,
        "providers": [cli_id for cli_id, info in clis.items() if info.get("served")],
        "sandbox_runtimes": sandbox_runtimes,
        "worktrees": cfg.use_worktrees,
        "dev_box": dev_box.enabled(cfg),     # dev-box mode (flag and sandbox): Claude Code sessions publish their work
        # PRD-239 S6: the directories this host may run sessions in — the backend
        # checks an agent's working_directory against them before it is saved.
        "allow_dirs": [str(p) for p in (cfg.allow_dirs or [])],
    }


__all__ = ["host_capabilities"]
