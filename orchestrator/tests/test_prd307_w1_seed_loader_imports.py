"""PRD-307 Wave 1: the boot seed loader can import the spending limit's gate.

``core.llm.manager`` imports ``services.budgets``. ``seed_models`` used to put ``core/`` first on ``sys.path``, so in the
loader ``services`` meant ``core/services``: the Claude list prices were not seeded and every boot ran the loader again.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

CORE = Path(__file__).resolve().parents[1] / "core"


def test_importing_the_model_seeder_leaves_the_import_path_alone():
    from core.seeds import seed_models

    before = list(sys.path)
    importlib.reload(seed_models)
    assert sys.path == before


def test_no_seeder_puts_core_ahead_of_the_app():
    ahead = [path.name for path in (CORE / "seeds").glob("*.py") if "sys.path.insert(0" in path.read_text("utf-8")]
    assert ahead == []
