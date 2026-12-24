"""PRD-305: Personal :lite 3-container local profile verification suite.

Covers:
- Wave 1: ``split_lock.py --profile lite``, ``orchestrator/Dockerfile.lite``,
  ``docker-compose.lite.yml`` invariants (WEB_CONCURRENCY=1, empty sidecar
  overrides, loopback bindings, pinned pgvector digest, no hardcoded password).
- Wave 2: boot-import guard verifying ``main:app`` and ``core.jobs.worker``
  never import ``LITE_EXCLUDED`` packages at load time.
- Wave 3: ``OptionalCapabilityUnavailable`` -> HTTP 501 handler, lazy/optional
  guards on Leiden / PageRank / PDF image extraction, and top-level
  ``image_profile`` on ``GET /api/system/health`` and ``GET /api/settings/edition``
  while keeping ``onboarding_capabilities()`` strictly ``dict[str, bool]``.
"""
from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
ORCH = ROOT / "orchestrator"
LOCK_TEXT = (ORCH / "requirements.lock").read_text(encoding="utf-8")
DOCKERFILE_FULL = (ORCH / "Dockerfile").read_text(encoding="utf-8")
DOCKERFILE_LITE = (ORCH / "Dockerfile.lite").read_text(encoding="utf-8")
COMPOSE_FULL = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
COMPOSE_LITE = yaml.safe_load((ROOT / "docker-compose.lite.yml").read_text(encoding="utf-8"))


def _load_split_lock():
    spec = importlib.util.spec_from_file_location("split_lock_prd305", ORCH / "scripts" / "split_lock.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["split_lock_prd305"] = mod
    spec.loader.exec_module(mod)
    return mod


split_lock = _load_split_lock()


# ── Wave 1: split_lock.py --profile lite ────────────────────────────────────


def test_split_lock_lite_omits_excluded_and_preserves_hashes():
    stable_text, rest_text = split_lock.split_lite(LOCK_TEXT)
    stable_blocks = split_lock.blocks(stable_text)
    rest_blocks = split_lock.blocks(rest_text)
    assert stable_blocks and rest_blocks

    kept_names = {b.name for b in stable_blocks} | {b.name for b in rest_blocks}
    forbidden = split_lock.LEFT_OUT | split_lock.DEVELOPMENT_ONLY | split_lock.LITE_EXCLUDED
    assert not (kept_names & forbidden), f"lite output kept excluded packages: {kept_names & forbidden}"
    assert all(split_lock.HASH in b.text for b in (*stable_blocks, *rest_blocks))
    assert not (split_lock.LITE_EXCLUDED & split_lock.LEFT_OUT)
    assert not (split_lock.LITE_EXCLUDED & split_lock.DEVELOPMENT_ONLY)


def test_split_lock_cli_lite_mode(tmp_path):
    stable_out = tmp_path / "stable.txt"
    rest_out = tmp_path / "rest.txt"
    rc = split_lock.main(["--profile", "lite", str(ORCH / "requirements.lock"), str(stable_out), str(rest_out)])
    assert rc == 0
    assert stable_out.read_text(encoding="utf-8").strip()
    assert rest_out.read_text(encoding="utf-8").strip()


# ── Wave 1: Dockerfile.lite & docker-compose.lite.yml invariants ────────────


def test_dockerfile_lite_matches_base_pins_and_hardening():
    full_froms = set(re.findall(r"^FROM\s+(\S+)", DOCKERFILE_FULL, flags=re.M))
    lite_froms = re.findall(r"^FROM\s+(\S+)", DOCKERFILE_LITE, flags=re.M)
    external_lite = [img for img in lite_froms if img not in {"base", "compile"}]
    assert external_lite
    for img in external_lite:
        assert "@sha256:" in img, f"Dockerfile.lite base must be digest-pinned: {img}"
        assert img in full_froms, f"Dockerfile.lite pin diverged from orchestrator/Dockerfile: {img}"

    assert "split_lock.py --profile lite" in DOCKERFILE_LITE
    assert "--only-binary :all:" in DOCKERFILE_LITE
    assert "--require-hashes" in DOCKERFILE_LITE
    assert "--invalidation-mode unchecked-hash" in DOCKERFILE_LITE
    assert "ENV AUTOMATOS_IMAGE_PROFILE=lite" in DOCKERFILE_LITE
    assert "ENV WEB_CONCURRENCY=1" in DOCKERFILE_LITE
    non_comments = "\n".join(line for line in DOCKERFILE_LITE.splitlines() if not line.lstrip().startswith("#"))
    assert "gcc" not in non_comments and "g++" not in non_comments


def test_a_stopping_lite_backend_gets_as_long_as_the_full_one():
    """It has the same waits, up to 14.5 s in turn; by default Docker kills it after 10."""
    lite, full = (stack["services"]["backend"]["stop_grace_period"] for stack in (COMPOSE_LITE, COMPOSE_FULL))
    assert lite == full == "30s"


def test_compose_lite_is_three_containers_with_safe_defaults():
    services = COMPOSE_LITE["services"]
    assert set(services.keys()) == {"postgres", "backend", "frontend"}

    assert services["postgres"]["image"] == COMPOSE_FULL["services"]["postgres"]["image"]

    env = services["backend"]["environment"]
    assert str(env["WEB_CONCURRENCY"]) == "1", "WEB_CONCURRENCY must be 1 (never 0)"
    assert env["AUTH_EDITION"] == "local"
    assert env["AUTOMATOS_IMAGE_PROFILE"] == "lite"
    assert env["LOCAL_REMOTE_ACCESS"] == "${LOCAL_REMOTE_ACCESS:-off}"
    assert "API_PUBLISH_ADDRESS" in env and "WEB_PUBLISH_ADDRESS" in env
    assert str(env["MCP_SERVER_ENABLED"]).lower() == "true"
    assert env["TASK_RUNNER_BACKEND"] == "local"
    for cleared in (
        "REDIS_URL", "REDIS_HOST", "REDIS_PORT", "QDRANT_URL",
        "S3_ENDPOINT_URL", "S3_PUBLIC_ENDPOINT_URL",
    ):
        assert env[cleared] == "", f"{cleared} must be explicitly cleared on :lite"
    assert str(env["S3_USE_PATH_STYLE"]).lower() == "false"
    for forwarded in ("CREDENTIAL_ENCRYPTION_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
        assert forwarded in env, f"{forwarded} must be forwarded from .env on :lite"
    assert env["DOCUMENT_UPLOAD_DIR"] == "/app/data/uploads"
    assert env["DOCUMENT_STORAGE_DIR"] == "/app/data/documents"
    assert "DATABASE_URL" in env

    # Secrets must not be hardcoded; require .env substitution.
    assert "POSTGRES_PASSWORD:?" in str(services["postgres"]["environment"]["POSTGRES_PASSWORD"])
    assert "POSTGRES_PASSWORD:?" in str(env["POSTGRES_PASSWORD"])
    assert "API_KEY:?" in str(env["API_KEY"])

    # Workerless :lite must keep workspaces_data writable so Docker can create the nested
    # host bind mountpoint on a fresh volume (matching docker-compose.core.yml).
    backend_vols = [str(v) for v in services["backend"].get("volumes", [])]
    assert "workspaces_data:/workspaces" in backend_vols
    assert "workspaces_data:/workspaces:ro" not in backend_vols
    assert any(":/workspaces/" in v and v.endswith(":ro") for v in backend_vols)

    # Loopback-only binding by default for every published port.
    for svc in ("postgres", "backend", "frontend"):
        for mapping in services[svc].get("ports", []):
            assert "127.0.0.1" in str(mapping), f"{svc} port must bind 127.0.0.1 by default: {mapping}"


# ── Wave 2: boot-import guard ───────────────────────────────────────────────


def test_boot_and_worker_handler_modules_do_not_import_lite_excluded():
    """Verify ``main`` and ``core.jobs.worker`` do not eagerly import any LITE_EXCLUDED package."""
    from scripts.split_lock import LITE_EXCLUDED

    # Map every LITE_EXCLUDED distribution name to its top-level Python import name(s).
    dist_to_imports = {
        "pillow": "PIL",
        "fonttools": "fontTools",
        "python-telegram-bot": "telegram",
        "googleapis-common-protos": "google.rpc",
        "json-schema-to-pydantic": "json_schema_to_pydantic",
        "websocket-client": "websocket",
    }
    blocked = sorted({
        dist_to_imports.get(pkg, pkg.replace("-", "_"))
        for pkg in LITE_EXCLUDED
    } | {
        "opentelemetry.exporter.otlp",
        "opentelemetry.instrumentation.fastapi",
        "opentelemetry.instrumentation.httpx",
        "opentelemetry.instrumentation.sqlalchemy",
        "opentelemetry.instrumentation.redis",
        "opentelemetry.instrumentation.botocore",
        "opentelemetry.instrumentation.asgi",
        "opentelemetry.propagators.aws",
    })
    probe = (
        "import os, sys\n"
        "os.environ.setdefault('AUTH_EDITION', 'local')\n"
        "os.environ.setdefault('AUTOMATOS_IMAGE_PROFILE', 'lite')\n"
        "os.environ.setdefault('REQUIRE_AUTH', 'false')\n"
        "os.environ.setdefault('SKIP_DB_INIT', 'true')\n"
        f"BLOCKED = set({blocked!r})\n"
        "class _Blocker:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        root = fullname.split('.', 1)[0]\n"
        "        if root in BLOCKED or fullname in BLOCKED or any(fullname.startswith(b + '.') for b in BLOCKED):\n"
        "            raise ImportError(f'blocked optional package for :lite test: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "import config\n"
        "import core.utils.optional_deps\n"
        "import modules.knowledge.leiden_partition\n"
        "import modules.codegraph.ranking.pagerank_ranker\n"
        "import modules.codegraph.analysis.architecture_analyzer\n"
        "import core.image_read\n"
        "import core.math.probability_theory\n"
        "import api.system\n"
        "import api.settings_overview\n"
        "import core.jobs.worker\n"
        "import main\n"
        "assert hasattr(main, 'app')\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(ORCH),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Boot import guard failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "OK" in proc.stdout


# ── Wave 3: honest degradation & image_profile surfacing ────────────────────


def test_optional_capability_unavailable_returns_501_payload(monkeypatch):
    import asyncio
    from uuid import uuid4

    from core.utils.optional_deps import OptionalCapabilityUnavailable, require_optional_module
    from main import app as main_app
    from modules.documents.thumbnails.render import OPTIONAL_CAPABILITY_EXIT_CODE, run_isolated

    with pytest.raises(OptionalCapabilityUnavailable) as exc_info:
        require_optional_module("nonexistent_lite_only_pkg_xyz", capability="PDF export")
    exc = exc_info.value
    assert exc.status_code == 501
    payload = exc.to_payload()
    assert payload["capability"] == "PDF export"
    assert "docker-compose.yml" in payload["upgrade_hint"]

    # Real main.app exception handler must be registered and return HTTP 501 JSON.
    handler = main_app.exception_handlers.get(OptionalCapabilityUnavailable)
    assert handler is not None, "main.app must register an OptionalCapabilityUnavailable handler"
    response = asyncio.run(handler(SimpleNamespace(), exc))
    assert response.status_code == 501
    assert b'"capability":"PDF export"' in response.body or b'"capability": "PDF export"' in response.body

    # Subprocess render exit code 51 with multiline stderr must still parse the JSON payload.
    fake_done = SimpleNamespace(
        returncode=OPTIONAL_CAPABILITY_EXIT_CODE,
        stdout=b"",
        stderr=(
            b"WARNING: fontconfig cache unavailable\n"
            b"Traceback (most recent call last):\n"
            b'{"capability": "Brand board rendering", "package": "weasyprint"}\n'
        ),
    )
    monkeypatch.setattr("modules.documents.thumbnails.render.subprocess.run", lambda *a, **kw: fake_done)
    with pytest.raises(OptionalCapabilityUnavailable) as sub_exc:
        run_isolated("modules.documents.brand_board_render", ["pdf"], b"{}")
    assert sub_exc.value.capability == "Brand board rendering"
    assert sub_exc.value.package == "weasyprint"

    # Real API route handlers must propagate OptionalCapabilityUnavailable instead of converting to HTTP 500.
    from api import knowledge_graph

    class _FailGraph:
        async def build_graph(self, _ws):
            raise OptionalCapabilityUnavailable("Knowledge Graph Leiden clustering", package="graspologic-native")

    monkeypatch.setattr("modules.knowledge.graph_service.get_graph_service", lambda: _FailGraph())
    with pytest.raises(OptionalCapabilityUnavailable):
        asyncio.run(knowledge_graph.trigger_graph_build(ctx=SimpleNamespace(workspace_id=uuid4())))

    from api import document_generation

    async def _fail_generate(*_a, **_kw):
        raise OptionalCapabilityUnavailable("PDF generation", package="weasyprint")

    monkeypatch.setattr("modules.documents.generate_registered.generate_and_register", _fail_generate)
    req_body = document_generation.GenerateDocumentRequest(title="Test", format="pdf", data={"k": "v"})
    with pytest.raises(OptionalCapabilityUnavailable):
        asyncio.run(
            document_generation.generate_document(
                body=req_body,
                ctx=SimpleNamespace(workspace_id=uuid4(), user=None, auth_type="anonymous"),
                db=SimpleNamespace(),
            )
        )

    # preview_template must also propagate OptionalCapabilityUnavailable (not convert to HTTP 400).
    class _FakeTemplateService:
        def __init__(self, *_a, **_kw):
            pass

        def get_template(self, *_a, **_kw):
            return fake_tmpl

    class _FailGenService:
        def __init__(self, *_a, **_kw):
            pass

        async def generate(self, *_a, **_kw):
            raise OptionalCapabilityUnavailable("PDF generation", package="weasyprint")

    tmpl_id = uuid4()
    fake_tmpl = SimpleNamespace(id=tmpl_id, name="Invoice", format="pdf", sample_data={"x": 1})
    monkeypatch.setattr("modules.documents.template_service.DocumentTemplateService", _FakeTemplateService)
    monkeypatch.setattr("modules.documents.generation_service.DocumentGenerationService", _FailGenService)
    monkeypatch.setattr(document_generation, "resolve_user_pk", lambda *_a, **_kw: None)
    with pytest.raises(OptionalCapabilityUnavailable):
        asyncio.run(
            document_generation.preview_template(
                template_id=tmpl_id,
                data={"x": 1},
                ctx=SimpleNamespace(workspace_id=uuid4(), user=None, auth_type="anonymous"),
                db=SimpleNamespace(),
            )
        )


def test_leiden_partition_raises_optional_capability_when_native_missing(monkeypatch):
    from core.utils.optional_deps import OptionalCapabilityUnavailable
    from modules.knowledge import leiden_partition

    monkeypatch.setattr(leiden_partition, "graspologic_native", None)
    monkeypatch.setitem(sys.modules, "graspologic_native", None)

    graph = nx.Graph()
    graph.add_edge("a", "b")
    with pytest.raises(OptionalCapabilityUnavailable) as exc_info:
        leiden_partition.partition(graph)
    assert "Leiden" in exc_info.value.capability


def test_pagerank_ranker_falls_back_gracefully_without_scipy(monkeypatch):
    from modules.codegraph.ranking.pagerank_ranker import PageRankRanker

    def _missing_scipy(*_args, **_kwargs):
        raise ImportError("No module named 'scipy'")

    monkeypatch.setattr(nx, "pagerank", _missing_scipy)
    ranker = PageRankRanker()
    symbols = [
        {"id": 1, "name": "core_fn", "signature": "def core_fn()", "file_path": "a.py"},
        {"id": 2, "name": "helper", "signature": "def helper()", "file_path": "b.py"},
    ]
    rels = [{"from_symbol_id": 2, "to_symbol_id": 1, "relationship_type": "calls"}]
    ranked = ranker.rank_symbols(symbols, rels, token_budget=500)
    assert len(ranked) == 2
    assert all(s["importance_rank"] > 0 for s in ranked)


def test_multimodal_pdf_image_raises_optional_capability_without_pillow(monkeypatch):
    from core.utils.optional_deps import OptionalCapabilityUnavailable
    from modules.rag.ingestion.multimodal.processors import ImageProcessor

    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.setitem(sys.modules, "PIL.Image", None)
    proc = ImageProcessor()
    with pytest.raises(OptionalCapabilityUnavailable) as exc_info:
        proc._process_pdf_image(SimpleNamespace(), {"x0": 0, "top": 0, "x1": 1, "bottom": 1}, 0, 0)
    assert "PDF image" in exc_info.value.capability


def test_image_profile_top_level_and_capabilities_booleans_only(monkeypatch):
    from api import settings_overview
    from config import config as app_config
    from core.models.core import SystemHealthResponse

    assert "image_profile" in SystemHealthResponse.model_fields
    monkeypatch.setattr(app_config, "AUTOMATOS_IMAGE_PROFILE", "lite")
    facts = settings_overview.edition_facts()
    assert facts["image_profile"] == "lite"

    # onboarding_capabilities must stay strictly dict[str, bool].
    from services import capability_report

    caps_src = Path(capability_report.__file__).read_text(encoding="utf-8")
    assert "image_profile" not in caps_src
