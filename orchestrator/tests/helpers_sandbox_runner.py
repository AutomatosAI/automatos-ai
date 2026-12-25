"""Load the sandbox runner's modules (services/sandbox-runner) in tests.

The runner runs as its own container with its directory on ``sys.path``, so its
modules import their siblings by bare name (``workspace_masks``, ``session_limits``).
Tests load the modules by file path instead; this helper registers those siblings
first so the bare imports resolve to the runner's files.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Optional

RUNNER_DIR = Path(__file__).resolve().parents[2] / "services" / "sandbox-runner"
RUNNER_SIBLINGS = ("workspace_masks", "session_limits", "k8s_exec_bridge")


def _exec_module(name: str, alias: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(alias, RUNNER_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def _is_runner_module(mod: Optional[ModuleType]) -> bool:
    origin = getattr(mod, "__file__", None)
    return bool(origin) and Path(origin).resolve().parent == RUNNER_DIR


def load_runner_module(name: str, alias: Optional[str] = None) -> ModuleType:
    """Load ``services/sandbox-runner/<name>.py`` under ``alias``."""
    for sibling in RUNNER_SIBLINGS:
        if not _is_runner_module(sys.modules.get(sibling)):
            _exec_module(sibling, sibling)
    return _exec_module(name, alias or f"sandbox_runner_{name}")


def runner_sibling(name: str) -> ModuleType:
    """The shared sibling module the runner's modules imported (loaded once, never re-run).

    Re-running it would give a second copy of its classes, and an exception raised by
    one module would not match the class a test checks against.
    """
    if not _is_runner_module(sys.modules.get(name)):
        _exec_module(name, name)
    return sys.modules[name]
