"""PRD-302 US-302-10 — backend CI parity test for every curated CLI verb.

Loads ``clients/automatos-cli/src/automatos_cli/verbs.py`` directly by file path (stdlib-only,
matching ``scripts/ci/backend_test_plan.py``) so backend PRs fail immediately if any platform
action or parameter name referenced by a curated CLI verb is renamed or removed.
"""
from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, Set

from core.security.server_key_actions import OFFERED
from modules.tools.discovery.action_registry import get_action_registry
from services.mcp_server.route_tools import scoped_route_tools

VERBS_PATH = Path(__file__).resolve().parents[2] / "clients" / "automatos-cli" / "src" / "automatos_cli" / "verbs.py"


def _load_verbs_module() -> Any:
    spec = importlib.util.spec_from_file_location("automatos_cli_verbs", VERBS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_verbs_module_imports_only_stdlib():
    """verbs.py must stay stdlib-only so orchestrator CI can load it without CLI dependencies."""
    tree = ast.parse(VERBS_PATH.read_text(encoding="utf-8"))
    allowed = sys.stdlib_module_names | {"__future__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in allowed, f"Non-stdlib import in verbs.py: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative import not allowed in stdlib-only verbs.py"
            if node.module:
                root = node.module.split(".")[0]
                assert root in allowed, f"Non-stdlib import in verbs.py: {node.module}"


def test_every_curated_cli_verb_matches_offered_actions_and_live_parameter_schemas():
    """Every curated verb's action exists in OFFERED/route_tools and every emitted param exists in inputSchema."""
    verbs_mod = _load_verbs_module()
    registry = get_action_registry()
    route_by_name: Dict[str, Any] = {rt.name: rt for rt in scoped_route_tools()}

    for verb in verbs_mod.CURATED_VERBS:
        if verb.is_route_tool:
            rt = route_by_name.get(verb.action)
            assert rt is not None, f"Curated verb '{verb.command}' references unknown route tool '{verb.action}'"
            props: Set[str] = set(rt.properties.keys())
            required: Set[str] = set(rt.required)
        else:
            assert verb.action in OFFERED, f"Curated verb '{verb.command}' action '{verb.action}' is not in OFFERED"
            action = registry.get(verb.action)
            assert action is not None, f"Curated verb '{verb.command}' action '{verb.action}' missing from registry"
            schema = action.parameters or {}
            props = set((schema.get("properties") or {}).keys())
            required = set(schema.get("required") or ())

        unknown_params = set(verb.all_params) - props
        assert not unknown_params, (
            f"Curated verb '{verb.command}' ({verb.action}) emits unknown params: {sorted(unknown_params)}"
        )
        missing_required = required - set(verb.required_params)
        assert not missing_required, (
            f"Curated verb '{verb.command}' ({verb.action}) misses required params in required_params: "
            f"{sorted(missing_required)}"
        )
