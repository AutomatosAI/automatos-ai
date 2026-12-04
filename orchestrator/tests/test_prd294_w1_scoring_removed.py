"""PRD-294 Wave 1 (US-101): the third-party prompt scoring is not served and no chat turn reaches it.

* The prompts router serves none of the three scoring routes (the toggle, the runs list, the run
  trigger), the committed route manifest lists none of them, and a request to each answers the
  router's own 404: no route matched, so no handler, no auth and no database ran.
* The chat service imports no scoring module, anywhere in the file (a function-level import
  included), the after-reply step names no scoring hook, and the scoring module no longer exists.
* The prompt models declare no scoring column, table or response field.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import uuid
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import admin_prompts

ORCH = Path(__file__).resolve().parents[1]
CHAT_SERVICE = ORCH / "consumers" / "chatbot" / "service.py"
MANIFEST = ORCH / "reports" / "route-manifest.json"
PREFIX = "/api/admin/prompts"
REMOVED = {
    ("PATCH", f"{PREFIX}/{{prompt_id}}/futureagi-toggle"),
    ("GET", f"{PREFIX}/{{prompt_id}}/assessment-runs"),
    ("POST", f"{PREFIX}/{{prompt_id}}/assess"),
}
SCORING_MODULE_WORDS = ("futureagi", "agent_opt")  # in a module's dotted name
HOOK_WORDS = ("futureagi", "live_eval", "scor")  # in the after-reply step's text
ROUTER_NOT_FOUND = {"detail": "Not Found"}


def _served() -> set:
    return {(method, route.path) for route in admin_prompts.router.routes for method in route.methods}


def test_the_prompts_router_serves_none_of_the_scoring_routes():
    served = _served()
    assert ("GET", PREFIX) in served  # the router read is real: the list route is there
    assert served & REMOVED == set()


def test_the_route_manifest_lists_none_of_the_scoring_routes():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    listed = {(route["method"], route["path"]) for route in manifest["routes"]}
    assert listed & REMOVED == set()
    assert manifest["route_count"] == len(manifest["routes"])


def test_each_scoring_route_answers_the_routers_404():
    app = FastAPI()
    app.include_router(admin_prompts.router)
    client = TestClient(app)
    for method, path in sorted(REMOVED):
        response = client.request(method, path.replace("{prompt_id}", str(uuid.uuid4())))
        assert (response.status_code, response.json()) == (404, ROUTER_NOT_FOUND), (method, path)


def _imported_modules(path: Path) -> set:
    """Every module the file imports, at the top or inside a function (``from a import b`` counts as
    ``a`` and ``a.b``: ``b`` may be a module)."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def test_the_chat_service_imports_no_scoring_module():
    imported = _imported_modules(CHAT_SERVICE)
    assert "consumers.chatbot.app_lookup" in imported  # the walk reaches imports inside functions
    modules = {name for name in imported if any(word in name.lower() for word in SCORING_MODULE_WORDS)}
    assert modules == set()
    assert importlib.util.find_spec("core.services.futureagi_service") is None


def test_the_after_reply_step_names_no_scoring_hook():
    source = CHAT_SERVICE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    step = next(node for node in ast.walk(tree)
                if isinstance(node, ast.AsyncFunctionDef) and node.name == "_post_response")
    body = ast.get_source_segment(source, step).lower()
    assert [word for word in HOOK_WORDS if word in body] == []
    assert "orchestrated" not in [arg.arg for arg in step.args.args]


def test_the_prompt_models_declare_no_scoring_column_table_or_field():
    from core.database.base import Base
    from core.models import system_prompts as models

    assert "futureagi_eval_enabled" not in models.SystemPrompt.__table__.columns.keys()
    assert "eval_scores" not in models.SystemPromptVersion.__table__.columns.keys()
    assert "system_prompt_eval_runs" not in Base.metadata.tables
    assert not hasattr(models.SystemPrompt, "eval_runs")
    for gone in ("SystemPromptEvalRun", "EvalRunResponse", "EvalRunCreate"):
        assert not hasattr(models, gone), gone
    assert {"futureagi_eval_enabled", "active_eval_scores"}.isdisjoint(models.PromptResponse.model_fields)
    assert "eval_scores" not in models.PromptVersionResponse.model_fields
