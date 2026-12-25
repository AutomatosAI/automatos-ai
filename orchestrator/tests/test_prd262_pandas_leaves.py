"""PRD-262 US-025: pandas leaves the image.

- PandasAIService binds pandas only once pandasai imports. With neither installed it
  reports itself unavailable, and importing its module never needs pandas.
- POST /api/analytics/charts/generate keeps its 404 "PandasAI service is not
  available…" with pandas and pandasai unimportable: never a 500 or an ImportError.
- pytz, which services/heartbeat_service.py imports and only pandas brought, stays.

Deleting the PandasAI service and its routes instead is §9-Q16, still open.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
import types
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Dummy POSTGRES_* satisfies the config chain at import (the pattern of
# test_prd143_obs_routers_batch1.py); CI exports real ones and setdefault no-ops.
os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

ORCH = Path(__file__).resolve().parents[1]
SERVICE_FILE = ORCH / "modules" / "tools" / "services" / "pandas_ai_service.py"
SERVICE_MODULE = "modules.tools.services.pandas_ai_service"
NOT_AVAILABLE = "PandasAI service is not available. Ensure pandasai is installed and configured."


@pytest.fixture
def no_pandas(monkeypatch):
    """pandas and pandasai unimportable, whatever this environment installs."""
    for name in ("pandas", "pandasai", "pandasai_litellm"):
        monkeypatch.setitem(sys.modules, name, None)


# --------------------------------------------------------------------------- the PandasAI service


def _fresh_service_module() -> types.ModuleType:
    """pandas_ai_service.py loaded from its file (sibling tests stub the package path)."""
    spec = importlib.util.spec_from_file_location("prd262_pandas_ai_service", SERVICE_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_service_imports_without_pandas_and_reports_itself_unavailable(no_pandas):
    module = _fresh_service_module()
    assert module.pd is None
    assert module.get_pandasai_service() is None
    assert module.pd is None


def test_an_enabled_service_binds_pandas_for_its_insights(monkeypatch, tmp_path):
    from config import config

    pandas = types.ModuleType("pandas")
    pandasai = types.ModuleType("pandasai")
    pandasai.SmartDataframe = object
    pandasai_config = types.ModuleType("pandasai.config")
    pandasai_config.Config = lambda **kwargs: kwargs
    litellm_pkg = types.ModuleType("pandasai_litellm")
    litellm = types.ModuleType("pandasai_litellm.litellm")
    litellm.LiteLLM = lambda **kwargs: kwargs
    fakes = {"pandas": pandas, "pandasai": pandasai, "pandasai.config": pandasai_config,
             "pandasai_litellm": litellm_pkg, "pandasai_litellm.litellm": litellm}
    for name, fake in fakes.items():
        monkeypatch.setitem(sys.modules, name, fake)
    monkeypatch.setattr(config, "PANDASAI_API_KEY", "fake-key")
    monkeypatch.setattr(config, "PANDASAI_OUTPUT_DIR", str(tmp_path / "charts"))
    module = _fresh_service_module()
    assert module.pd is None, "loading the module binds nothing"
    service = module.PandasAIService()
    assert service.enabled is True
    assert module.pd is pandas, "generate_insight reads pandas as the module's pd"


# --------------------------------------------------------------------------- the charts route


def test_the_charts_route_keeps_its_404_without_pandas(monkeypatch, no_pandas):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from core.auth.dependencies import RequestContext, UserContext
    from core.auth.hybrid import get_request_context_hybrid
    from core.database.database import get_db

    import api.analytics_charts as charts

    monkeypatch.setitem(sys.modules, SERVICE_MODULE, _fresh_service_module())
    super_admin = UserContext(id="u-prd262", role="admin", system_role="super_admin")
    app = FastAPI()
    app.include_router(charts.router)

    def _db():
        yield MagicMock()

    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=uuid.uuid4(), user=super_admin, auth_type="clerk")
    app.dependency_overrides[get_db] = _db
    response = TestClient(app, raise_server_exceptions=False).post(
        "/api/analytics/charts/generate", json={"query": "cost by model"})
    assert response.status_code == 404, response.text
    assert response.json()["detail"] == NOT_AVAILABLE


# --------------------------------------------------------------------------- requirements


def _names(path: Path) -> set:
    return {re.sub(r"[-_.]+", "-", match.group(1)).lower()
            for line in path.read_text(encoding="utf-8").splitlines()
            if (match := re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)", line.split("#", 1)[0].strip()))}


def test_pytz_stays_for_the_heartbeat_once_pandas_goes():
    """apscheduler 3.11 needs no pytz; heartbeat_service's active hours import it, and only pandas brought it."""
    heartbeat = (ORCH / "services" / "heartbeat_service.py").read_text(encoding="utf-8")
    assert re.search(r"^\s*import pytz\b", heartbeat, re.M), "drop pytz from requirements.in with its last import"
    for name in ("requirements.in", "requirements.lock"):
        names = _names(ORCH / name)
        assert "pytz" in names and "pandas" not in names, name
