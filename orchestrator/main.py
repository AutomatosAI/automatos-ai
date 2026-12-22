"""
Main FastAPI Application for Automatos AI
=========================================

Comprehensive API server with WebSocket support for real-time updates. DO NOT COMMENT OUT ANYTHING IN THIS FILE.
"""

import asyncio
import functools
import logging
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional
from typing import TYPE_CHECKING
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect, Depends, Query, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from core.auth.super_admin import require_super_admin
import uvicorn
import time
from datetime import datetime, timezone
from collections import defaultdict, deque

if TYPE_CHECKING:  # annotations only: the boot report and what the leader's seeds did
    from core.models.bootstrap import BootstrapReport
    from core.seeds.leader_stage import LeaderSeeds

# Load .env file BEFORE anything else
env_path = Path(__file__).parent / '.env'
load_dotenv(env_path)

# Import centralized config
from config import config
from router_manifest import mount_manifest_routers  # PRD-155 S3: fail-loud router mounts

# Import database and models
from core.database.database import init_database, get_db, SessionLocal
from core.database import pool_watch
from core import editions, health_dependencies, health_probe, health_readiness  # /health, /health/ready (PRD-282)
from core.models import Base

# Import API routers
import integrations.budstacks  # noqa: F401 — self-registers the budstacks VerticalProvisioner
from api.agents import router as agents_router
from api.agent_execute import router as agent_execute_router
from api.end_user_memory import router as end_user_memory_router
from api.jobs import router as jobs_router
from core.jobs.worker import also_starts_the_job_worker
from api.run_callbacks import router as run_callbacks_router
from api.partner_packs import router as partner_packs_router
from api.workflows import router as workflows_router
from api.workflow_templates import router as workflow_templates_router
from api.workflow_recipes import router as workflow_recipes_router, webhook_router as recipe_webhook_router
from api.webhooks import router as general_webhooks_router
from api.marketplace import router as marketplace_router
from api.documents import router as documents_router
from api.teams import router as teams_router  # PRD-158: Teams entity
from api.cache import router as cache_router
from api.system import router as system_router
from api.widget_memory import router as widget_memory_router  # US-013: Widget memory panel
from api.analytics import router as analytics_router
from api.workflow_history import router as workflow_history_router
from api.memory_stats import router as memory_stats_router
from api.memory_stats import admin_router as memory_stats_admin_router  # PRD-77: delete/consolidate stay super-admin (PRD-143 S7)
from api.memory_profiles import router as memory_profiles_router  # Wave 4: the memory profiles a workspace can pick
from api.context_policy import router as context_policy_router
from api.codegraph import router as codegraph_router  # PRD-11: New CodeGraph implementation
from api.github_webhooks import router as github_webhooks_router  # GitHub PR automation
from api.patterns import router as patterns_router
from api.context import router as context_router
from api.credentials import router as credentials_router  # PRD-18: Enhanced credentials
from api.system_settings import router as system_settings_router  # System Settings Management
from api.tools import router as tools_router
from api.wizard import router as wizard_router  # PRD-130: Business Intake Wizard (PoC)
from api.statistics import router as statistics_router
from api.skills import router as skills_router
from api.templates import router as templates_router
from api.blog import router as blog_router
from api.socials import router as socials_router  # PRD-251: Socials (Deliverables → Socials)
from api.context_summarization import router as context_summarization_router  # Context Engineering 2.0
from api.team import router as team_router, public_router as team_public_router  # PRD-37: Team Management
from api.routing import router as routing_router  # PRD-50: Universal Orchestrator Router
from api.admin_plugins import router as admin_plugins_router  # PRD-42: Admin Plugin Marketplace
from api.admin_workspaces import router as admin_workspaces_router  # Admin workspace lifecycle (pause/delete)
from api.admin_credits import router as admin_credits_router  # PRD-265 US-007: admin credit grants
from api.admin_products import router as admin_products_router  # PRD-274 W5a: products (admin)
from api.products import router as products_router  # PRD-274 W5b: a product's own routes, with its key
from api.rooms import ROOM_HEADERS, router as rooms_router  # PRD-289 W1: rooms, chats with people and agents in them; ROOM_HEADERS, the headers a browser reads
from api.room_crews import router as room_crews_router  # PRD-297 W3: a room kind's crew per workspace
from api.rooms_members import router as rooms_members_router  # PRD-289 W1: a room's members, rename, delete
from api.product_rooms import router as product_rooms_router  # PRD-303: a product's rooms and their members
from api.product_rooms_posts import router as product_rooms_posts_router  # PRD-303: reading, posting, agent posts
from api.billing import router as billing_router  # PRD-265 US-008: balance, status, ledger
from api.billing_manage import router as billing_manage_router  # PRD-265 W2: card, invoices, plan changes in-app
from api.billing_webhooks import STRIPE_WEBHOOK_MAX_BYTES, STRIPE_WEBHOOK_ROUTE  # PRD-265: its body cap
from api.billing_webhooks import router as billing_webhooks_router  # PRD-265 US-010: Stripe webhook (no auth)
from api.voice_speech import MAX_BODY_BYTES as SPEECH_MAX_BODY_BYTES, SPEECH_ROUTE  # its body cap
from api.marketplace_plugins import router as marketplace_plugins_router  # PRD-42: Public Marketplace Plugins
from api.workspace_plugins import router as workspace_plugins_router  # PRD-42: Workspace Plugin Enablement
from api.workspace_skills import router as workspace_skills_router  # PRD-71: Workspace Skill Enablement
from api.agent_plugins import router as agent_plugins_router  # PRD-42: Agent Plugin Assignment
from api.personas import router as personas_router  # PRD-42: Persona API
from api.generated_images import router as generated_images_router  # Generated image serving
from api.notifications import (  # PRD-128: Unified notification system
    router as notifications_router,
    preferences_router as notification_preferences_router,
)
# PRD-261 W-B2: installable themes (import, install/choice, files/boot, looks, settings).
from api.themes_import import router as themes_import_router
from api.themes_install import router as themes_install_router
from api.themes_files import router as themes_files_router
# PRD-261 M-04: the theme as data for the phone (not named themes_*: B2-wire pins its five routers).
from api.themes_mobile import router as mobile_theme_router
from api.themes_looks import router as themes_looks_router
from api.themes_settings import router as themes_settings_router
# PRD-301: Studio's own look (not named themes_*: B2-wire pins its five routers).
from api.themes_studio_look import router as studio_look_router
from core.auth.step_up import install_step_up_handler  # PRD-261 A-07c: the reverification 403 body
from core.auth.session_cookie import install_cookie_session_ended_handler  # PRD-277 Wave 3
from services.budgets.errors import install_spending_stop_handler
from core.security.picture_errors import install_picture_safe_validation  # PRD-310: a 422 never repeats a picture
from services.themes.package import THEME_IMPORT_ROUTE, cap_bytes as theme_cap_bytes
# PRD-261 W-C1: the theme Marketplace (submit, the Themes tab listings, the admin review queue).
from api.marketplace_themes_submit import router as marketplace_themes_submit_router
from api.marketplace_themes import router as marketplace_themes_router
from api.admin_themes import router as admin_themes_router
from services.themes.submissions import THEME_SUBMIT_ROUTE
# PRD-261: the Design Kit's publish job (its own bearer key, never hybrid; services/themes/publish_key.py).
from api.marketplace_themes_publish import router as marketplace_themes_publish_router
from services.themes.publish import THEME_PUBLISH_ROUTE
# PRD-261 W-C3: theme revocations (the hosted feed, the local edition's sync, the admin's list).
# The local edition's pull job rides the shared scheduler (services/scheduler.py registers it).
from api.themes_revocations_feed import router as theme_revocations_feed_router
from api.admin_theme_revocation_sync import router as admin_theme_revocation_sync_router
from api.admin_theme_revocations import router as admin_theme_revocations_router

# PRD-56's /api/tasks direct-step router was DELETED (PRD-192 S6, locked #5):
# an ungoverned side-effecting ingress with zero product callers (grep-proven
# across backend, frontend, SDK, tests). The workspace worker + its exec
# sandbox stay (workspace_github still enqueues background jobs).

# PRD-127: Ephemeral multimodal attachments
from api.attachments import router as attachments_router

# PRD-66: Workspace File Browser (Code Viewer Widget)
from api.workspace_files import router as workspace_files_router

# Import MISSING API routers
from api.analytics_api import router as analytics_api_router
from api.analytics_real import router as analytics_real_router
from api.analytics_real import ws_router as analytics_ws_router  # PRD-185 S12: own-workspace health tiles
from api.harness import router as harness_router  # HARNESS: the Self-Learning tile (PRD-263 US-021)
from api.kpi_api import router as kpi_router  # KPI Command Centre Widgets
from api.knowledge import router as knowledge_router
from api.knowledge_multimodal import router as knowledge_multimodal_router
from api.knowledge_graph import router as knowledge_graph_router
from api.learning import router as learning_router
from api.query import router as query_router
from api.recommendations import router as recommendations_router
# WebSocket removed - using AI SDK SSE streaming instead
from api.chat import router as chat_router  # PRD-27: New streaming chat with history
from api.chat_interviews import router as chat_interviews_router  # PRD-306: an interview card's answers
# document_processing removed - use api/documents.py instead
from api.agent_endpoints import router as agent_endpoints_router
# redis_websocket removed - using AI SDK SSE streaming instead
from api.models_endpoints import router as models_router  # PRD-15: the install's model settings
from api.suggested_models import router as suggested_models_router  # PRD-287 US-205: each provider's suggested model
from api.llm_marketplace import router as llm_marketplace_router  # PRD-54: LLM Marketplace
from api.own_server_models import router as own_server_models_router  # PRD-285: your own model server's models
from api.llm_analytics import router as llm_analytics_router, admin_router as llm_admin_analytics_router, sync_router as llm_sync_analytics_router  # PRD-54: LLM Analytics
from api.composio_analytics import router as composio_analytics_router  # PRD-54: Composio Analytics
from api.analytics_charts import router as analytics_charts_router  # PRD-54: PandasAI Charts
from api.user_api_keys import router as user_api_keys_router  # PRD-54: BYOK API Keys
from api.execution_history import router as execution_history_router  # Enhanced execution history
from api.database_knowledge import router as database_knowledge_router  # PRD-21: Database Knowledge
from api.rag_feedback import router as rag_feedback_router  # PRD-168 S2: RAG feedback (Q87)
from api.database_analytics import router as database_analytics_router  # PRD-21: Real database analytics
from api.document_generation import router as document_generation_router  # PRD-63: Document Generation
from api.widget_workflows import router as widget_workflows_router  # US-014: Widget Workflow Control

# Import Dashboard Integration (PRD-06)
from api.dashboard_integration import (
    register_dashboard_routes,
    startup_dashboard,
    shutdown_dashboard
)

# WebSocket manager removed - using AI SDK SSE streaming instead
from core.observability.otel import (
    FASTAPI_TELEMETRY, instrument_app, instrument_libraries, with_tracing,
)
from core.route_tree import route_template  # PRD-262 US-008: API stats key by the full template
from core.utils.logging_adapter import install_request_context_logging
from core.monitoring.request_context import RequestContextMiddleware  # PRD-282 US-301

# Configure logging — ships to log-relay → Loki when LOG_RELAY_URL is set
from core.monitoring.automatos_logging import setup_logging
setup_logging(service="automatos-backend")
logger = logging.getLogger(__name__)

# API Tracking (in-memory, last 100 calls per endpoint)
KNOWN_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
api_call_stats = defaultdict(lambda: {
    "call_count": 0,
    "total_time": 0,
    "avg_time": 0,
    "min_time": float('inf'),
    "max_time": 0,
    "recent_times": deque(maxlen=100),
    "error_count": 0,
    "last_called": None,
    "status_codes": defaultdict(int)
})

def _seed_social_starters_where_on() -> bool:
    """PRD-251B: a social starter that shipped after a workspace turned Socials on (the photo
    cards) reaches it too. Turning Socials on seeds the starters; this covers the workspaces
    already on. Only the boot leader runs it (the core seeds' advisory lock); it is idempotent,
    so a worker that takes the lock after the leader finds nothing to do. True when every
    workspace got its starters (PRD-262 US-031: the leader stage's fingerprint waits for it)."""
    from core.database.boot_lock import boot_leader_lock
    from core.database.database import engine, get_db_session
    from modules.documents.seed_templates import seed_social_starters_where_on
    from modules.socials.settings import parse_workspace_socials

    try:
        with boot_leader_lock(engine) as is_leader:
            if not is_leader:
                return False
            with get_db_session() as db:
                starters = seed_social_starters_where_on(db, lambda settings: parse_workspace_socials(settings).enabled)
            logger.info("Social starters seed: %s", starters)
            return starters["failed"] == 0
    except Exception:
        logger.exception("Social starters seed failed; the next boot tries again")
        return False


def _seed_document_starters_everywhere() -> bool:
    """#996: a starter that changed after a hosted workspace was provisioned reaches it too
    (the seeder ran only at provisioning there). Boot leader only, like the social starters;
    idempotent, and it never brings back a starter a person deleted or edited. True when
    every workspace got its starters."""
    from core.database.boot_lock import boot_leader_lock
    from core.database.database import engine, get_db_session
    from modules.documents.seed_templates import seed_starters_everywhere

    try:
        with boot_leader_lock(engine) as is_leader:
            if not is_leader:
                return False
            with get_db_session() as db:
                starters = seed_starters_everywhere(db)
            logger.info("Document starters seed: %s", starters)
            return starters["failed"] == 0
    except Exception:
        logger.exception("Document starters seed failed; the next boot tries again")
        return False


async def _run_starters(seeds: "Optional[LeaderSeeds]") -> None:
    """The starters pass: the document starters for every workspace and the social
    starters for workspaces already on Socials.

    PRD-262 US-031: the pass belongs to the leader stage, so it runs only when this
    worker's core phase ran the leader's gated seeds (``seeds`` is what they did; None on
    a worker that did not lead), and the stage's fingerprint is stored after it.
    PRD-262 US-034: the background boot runs it once the server listens, each part in a
    worker thread, off the event loop.
    """
    from core.seeds.leader_stage import finish_leader_stage

    if seeds is None or not seeds.ran:
        return
    documents = await asyncio.to_thread(_seed_document_starters_everywhere)
    socials = await asyncio.to_thread(_seed_social_starters_where_on)
    await asyncio.to_thread(finish_leader_stage, seeds, documents and socials)


async def _boot_phase_1_core():
    """
    Phase 1: Core infrastructure — database tables, then the boot leader's work.

    Only 1 of N workers leads (pg_advisory_lock); the rest skip and return None.
    The leader runs the seeds when seed_fingerprint.leader changed
    (core/seeds/leader_stage.py, PRD-262 US-031), then, on every boot, the local
    first-run seed, the verticals' product records, the notice about the install's stored keys
    (``install_credentials.warn_of_keys_kept_elsewhere``) and the orphaned-run reaper. It returns what the seeds did, for
    the starters pass the background boot runs (PRD-262 US-034); a result that is not
    None also marks this worker as the boot leader. Per-workspace seeding (templates,
    Auto agent) happens at signup time in _provision_new_user_workspace(), NOT here.
    """
    import core.models.system_prompts  # register models with Base.metadata
    import core.models.core  # noqa: F811 — registers all models with Base
    from core.database.database import create_tables, get_db_session, engine
    from core.database.boot_lock import boot_leader_lock
    from core.llm.install_credentials import warn_of_keys_kept_elsewhere
    from core.seeds.leader_stage import run_leader_seeds, seed_local_first_run_on_boot
    from integrations.vertical_products import seed_vertical_products_on_boot

    from services.mobile.edition_change import confirm_edition
    try:  # DDL — safe for all workers (idempotent, fast no-op when tables exist)
        create_tables()
    finally:  # PRD-277 US-601: every worker, before it serves; no device of another edition stays live.
        # In a finally so a worker whose DDL failed still marks the check run or FAILED. confirm_edition
        # never raises, so an error from create_tables is the one that propagates, unchanged.
        confirm_edition()

    with boot_leader_lock(engine) as is_leader:
        if not is_leader:
            return None
        seeds = run_leader_seeds()
        seed_local_first_run_on_boot()
        seed_vertical_products_on_boot()  # PRD-274 W5f: a vertical's product record and its workspaces
        warn_of_keys_kept_elsewhere()  # the install's stored keys are read from its own workspace only

        # ── Orphaned-run reaper (PRD-142 Wave 1 · WS-C · W1-S6) ──
        # Runs under the leader lock so exactly one worker reaps per deploy.
        # In-flight rows whose background executor died with the previous
        # process (board 'in_progress', wizard 'scraping', workflow 'running')
        # are marked terminal here. Guarded: a reaper failure must never abort
        # boot — it surfaces on the ERRORS-by-subsystem tile instead.
        try:
            from core.boot.reaper import reap_orphaned_runs
            with get_db_session() as db:
                await reap_orphaned_runs(db)
        except Exception as reap_err:
            logger.warning("Boot reaper failed (non-fatal): %s", reap_err, exc_info=True)
            from core.utils.exception_telemetry import record_error
            record_error(subsystem="startup", operation="boot_reaper", error=reap_err)
        return seeds


async def _seed_semantic_embeddings(leader: bool):
    """Phase 1 continued: launch the non-blocking boot seeds.

    The seed bodies live in ``core.boot.startup_tasks`` — importable, tested,
    and observable: on failure they report into ``error_events`` via
    ``record_error(subsystem="startup")`` (WS-A sink) instead of dying with
    only a log line. All are self-guarding (never raise), so a bare
    ``create_task`` cannot leak an unretrieved exception. Their synchronous
    work runs in worker threads, off the event loop (PRD-262 US-034).

    PRD-262 US-034: only the boot leader (``leader``: this worker's core phase
    took the boot lock) embeds the agents, because that writes their shared
    embeddings to the database; on Railway each of the four workers used to.
    """
    import asyncio as _asyncio
    from core.boot.startup_tasks import (
        embed_all_agents_on_startup,
        ensure_field_memory_collection,
        warm_action_index_on_startup,
        warm_first_turn_on_startup,
        warm_output_budgets_on_startup,
    )

    await warm_output_budgets_on_startup()  # #836: before the worker serves
    if leader:
        _asyncio.create_task(embed_all_agents_on_startup())
    _asyncio.create_task(ensure_field_memory_collection())
    # Every worker warms its own action index: ActionSemanticIndex keeps the
    # vectors in this process's memory (Redis caches only the texts' embeddings),
    # so a worker that skipped it would rank its first turns on a cold index.
    _asyncio.create_task(warm_action_index_on_startup())
    # F105: and loads its first turn's modules off the loop (tokenizer, graph service, platform executor).
    _asyncio.create_task(warm_first_turn_on_startup())


async def _bootstrap_composio_catalog() -> None:
    """PRD-233 S2: Composio catalogue bootstrap (core/composio/bootstrap.py).

    Key + empty ``composio_apps_cache`` ⇒ full sync on a background thread,
    then the seeded marketplace agents are re-bound; key + populated cache ⇒
    one COUNT and a no-op rebind; no key ⇒ logs why integrations are off.
    Self-guarding — never blocks or fails boot. PRD-262 US-034: the background
    boot runs it while the server serves, so its COUNT and rebind run in a
    worker thread, off the event loop.
    """
    from core.composio.bootstrap import ensure_catalog_on_boot

    await asyncio.to_thread(ensure_catalog_on_boot)


class TrustGateError(RuntimeError):
    """Raised when the trust gate check fails — platform runs in degraded mode."""


def _trust_gate() -> None:
    """
    PRD-123 Pattern #2: Trust gate between Phase 1 and Phase 2.

    Verifies core infrastructure is ready before loading extensions.
    Raises TrustGateError if any check fails (captured by run_stage as 'failed').
    """
    failures: list[str] = []

    # Check 1: Database reachable
    try:
        from sqlalchemy import text as _tg_text
        db = SessionLocal()
        try:
            db.execute(_tg_text("SELECT 1"))
        finally:
            db.close()
    except Exception as e:
        failures.append(f"database unreachable: {e}")

    # Check 2: Critical config present
    if not config.DATABASE_URL:
        failures.append("DATABASE_URL not configured")

    if failures:
        msg = "; ".join(failures)
        logger.warning("Trust gate FAILED — running in degraded mode: %s", msg)
        raise TrustGateError(msg)

    logger.info("Trust gate PASSED — proceeding to Phase 2 extensions")


async def _boot_phase_2_extensions(app_instance: "FastAPI") -> "DeferredInitResult":
    """
    Phase 2: Extensions — dashboard, scheduler, channels.

    PRD-123 Pattern #2: Each extension is independently faulted.
    A single extension failure does not crash startup.
    """
    from core.models.bootstrap import DeferredInitResult

    result = DeferredInitResult()

    # Initialize Dashboard Services (PRD-06)
    try:
        await startup_dashboard(app_instance)
        result.dashboard_initialized = True
        logger.info("Dashboard services initialized successfully")
    except Exception as e:
        logger.warning(f"Dashboard init failed (non-fatal): {e}")

    # PRD-276 §6.4: the process holding the scheduler lock (a Postgres advisory lock) runs the
    # unified scheduler and every scheduled service on it; the others wait to take over.
    try:
        from services.scheduler_boot import start_scheduler_leadership

        await start_scheduler_leadership()
        result.scheduler_started = True
    except Exception:
        logger.exception("Unified scheduler failed to start (non-fatal)")

    # PRD-308 W2: fast telemetry dashboard ticker (only active when both flags are enabled)
    try:
        from services.dashboards.telemetry.ticker import get_dashboard_telemetry_scheduler

        get_dashboard_telemetry_scheduler().start()
    except Exception:
        logger.exception("DashboardTelemetryScheduler failed to start (non-fatal)")

    # Mark remaining flags that don't have dedicated init yet
    result.skills_loaded = True
    result.tools_synced = True

    return result


async def _boot_core(app_instance: "FastAPI", report: "BootstrapReport") -> "tuple[Optional[LeaderSeeds], bool]":
    """PRD-262 US-034: the boot the server waits for before it listens.

    Phase 1 core (tables, the boot leader's seeds, the warm-up launches) and the
    trust gate. Returns what the leader's seeds did (None on a worker that did not
    lead), for the starters pass in the background boot, and whether the trust gate
    passed.
    """
    from core.models.bootstrap import BootstrapStage, run_stage

    # ── Phase 1: Core Infrastructure ──
    core = await run_stage(report, BootstrapStage.DATABASE_INIT, _boot_phase_1_core)
    seeds = core.value
    # Seed embeddings (fire-and-forget background tasks); the leader alone embeds the agents
    await run_stage(report, BootstrapStage.SEMANTIC_EMBEDDINGS,
                    functools.partial(_seed_semantic_embeddings, leader=seeds is not None))

    logger.info("Phase 1 complete: core ready")

    # ── PRD-181 S1: attach the audit handler to the policy bus ──
    # The bus becomes the single write point for the per-tenant Art.12
    # record of every tool call + policy verdict. Only meaningful when the
    # plane is on; idempotent and never fatal (a registration failure must
    # not stop the server booting). Before the server serves, so every tool
    # call is audited.
    try:
        from modules.policy import policy_plane_enabled, register_audit_handler

        if policy_plane_enabled():
            register_audit_handler()
    except Exception as _audit_reg_err:  # noqa: BLE001
        logger.warning("Policy audit handler registration failed: %s", _audit_reg_err)

    # NOTE: Redis client uses lazy initialization via get_redis_client()
    logger.info("Redis client will lazy-initialize on first use")

    # ── Trust Gate ──
    trust_result = await run_stage(report, BootstrapStage.TRUST_GATE, _trust_gate)
    app_instance.state.trust_passed = trust_result.status == "success"
    return seeds, app_instance.state.trust_passed


async def _boot_phase_2_stage(app_instance: "FastAPI", report: "BootstrapReport", trust_passed: bool) -> None:
    """Phase 2: extensions (scheduler, channels), only if the trust gate passed."""
    from core.models.bootstrap import BootstrapStage, DeferredInitResult, run_stage

    if not trust_passed:
        logger.warning("Phase 2 SKIPPED — trust gate failed, running in degraded mode")
        app_instance.state.deferred_init = DeferredInitResult()
        await run_stage(report, BootstrapStage.SCHEDULER_INIT, lambda: None, skip_condition=True)
        return

    logger.info("Phase 2: loading extensions...")

    async def _run_phase_2():
        from dataclasses import replace

        from channels.polling import start_channel_polling

        deferred = await _boot_phase_2_extensions(app_instance)
        # PRD-55: channel polling after the scheduler, whose lock decides the one worker that polls
        app_instance.state.deferred_init = replace(deferred, channels_connected=await start_channel_polling())

    await run_stage(report, BootstrapStage.SCHEDULER_INIT, _run_phase_2)


@also_starts_the_job_worker  # PRD-276: a worker-role process runs the job queue beside board dispatch
def _start_board_dispatch(app_instance: "FastAPI", trust_passed: bool) -> None:
    """PRD-161: the board dispatch spine (single claim/lease/requeue loop).

    Assigned BoardTasks flow through this, not the heartbeat fold-in. It starts
    where it always did, after Phase 2 and before READY (PRD-262 US-034 kept it
    there, inside the background boot).
    """
    if not (trust_passed and config.BOARD_DISPATCH_ENABLED):
        return
    from services.board_dispatcher import run_dispatch_loop

    app_instance.state.board_dispatch_stop = asyncio.Event()
    app_instance.state.board_dispatch_task = asyncio.create_task(
        run_dispatch_loop(stop_event=app_instance.state.board_dispatch_stop)
    )
    logger.info("Board dispatch loop started (PRD-161)")


async def _mark_ready(app_instance: "FastAPI", report: "BootstrapReport") -> None:
    """READY, the last stage: from here /health/ready answers 200 while the database check
    passes, failed stages or not. It waits for the first check first (PRD-282 US-201)."""
    from core.models.bootstrap import BootstrapStage, run_stage

    await health_readiness.first_check(app_instance.state)
    report.ready_at = datetime.now(timezone.utc)
    await run_stage(report, BootstrapStage.READY, lambda: None)
    app_instance.state.ready = True

    failed = report.failed_stages
    if failed:
        logger.warning(
            "Bootstrap completed with %d failed stage(s): %s",
            len(failed),
            [s.stage.value for s in failed],
        )
    else:
        logger.info(
            "Bootstrap completed in %dms — all stages passed",
            report.total_duration_ms,
        )


async def _boot_in_background(
    app_instance: "FastAPI", report: "BootstrapReport", seeds: "Optional[LeaderSeeds]", trust_passed: bool
) -> None:
    """PRD-262 US-034: the rest of the boot, as one task, once the server listens.

    In order: the starters pass (the leader stage's last part), the Composio catalogue,
    sign-in's start-up (PRD-277: registration closes; in enterprise, an oidc_provider
    stage), Phase 2 (scheduler, channels), then board dispatch, as always last. Each stage
    shows in /health/bootstrap. app.state.ready is set once all of them finished, whether
    or not a stage failed; /health/ready also needs the database check. A crash outside a
    stage leaves it at 503.
    """
    from core.auth.sign_in_start_up import finish_sign_in_start_up
    from core.models.bootstrap import BootstrapStage, run_stage

    try:
        await run_stage(report, BootstrapStage.SEED_SYSTEM_DATA, functools.partial(_run_starters, seeds))
        # PRD-233 S2: Composio catalogue — sync on the first keyed boot, re-bind seeds.
        await run_stage(report, BootstrapStage.TOOL_SYNC, _bootstrap_composio_catalog)
        await finish_sign_in_start_up(report)
        await _boot_phase_2_stage(app_instance, report, trust_passed)
        _start_board_dispatch(app_instance, trust_passed)
    except Exception:
        logger.exception("Background boot failed outside its stages; /health/ready stays 503")
        return
    await _mark_ready(app_instance, report)


def _start_serving(
    app_instance: "FastAPI", report: "BootstrapReport", seeds: "Optional[LeaderSeeds]", trust_passed: bool
) -> None:
    """PRD-262 US-034: what starts as the lifespan yields and uvicorn listens.

    /health/bootstrap shows the report from here on, its stages as they finish. The
    loop watchdog starts now, while requests are already served (F105: from here on,
    a stall of the loop logs the stack that caused it; LOOP_STALL_LOG_SECONDS=0
    starts nothing; never raises). So do the background health checks (PRD-282: the
    database's, for readiness, and each dependency's). The background boot runs the rest.
    """
    from core.auth.request_limit_sync import start_request_limit_sync
    from core.loop_watchdog import start_loop_watchdog
    from core.monitoring.log_level_sync import start_log_level_sync

    app_instance.state.bootstrap_report = report
    app_instance.state.loop_watchdog = start_loop_watchdog()
    health_dependencies.start(app_instance.state)
    app_instance.state.log_level_sync = start_log_level_sync()  # PRD-293 US-203: stops with the process
    # PRD-293 US-202: the request limits' rows, read off the event loop; stops with the process
    app_instance.state.request_limit_sync = start_request_limit_sync()
    app_instance.state.background_boot = asyncio.create_task(
        _boot_in_background(app_instance, report, seeds, trust_passed)
    )


async def _stop_background_boot(app_instance: "FastAPI") -> None:
    """A shutdown during the background boot cancels it first, so it starts nothing
    after the steps below stopped what it had started (PRD-262 US-034)."""
    task = getattr(app_instance.state, "background_boot", None)
    if task is None or task.done():
        return
    task.cancel()
    await asyncio.wait({task})
    logger.info("Background boot cancelled by the shutdown, before READY")


async def _stop_board_dispatch(app_instance: "FastAPI") -> None:
    """PRD-161: stop the board dispatch loop at shutdown: its stop event, then a cancel.

    The loop re-raises the cancel (services/board_dispatcher.py), and CancelledError
    is no Exception, so awaiting the task directly ended the lifespan's shutdown there
    and ChannelManager and the dashboard services were never stopped. asyncio.wait
    never raises the task's own outcome; a loop that had failed is logged instead.
    """
    task = getattr(app_instance.state, "board_dispatch_task", None)
    if task is None:
        return
    stop = getattr(app_instance.state, "board_dispatch_stop", None)
    if stop is not None:
        stop.set()
    task.cancel()
    await asyncio.wait({task})
    if not task.cancelled() and task.exception() is not None:
        logger.error("Board dispatch loop had failed before the shutdown", exc_info=task.exception())
    logger.info("Board dispatch loop stopped")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan — PRD-123 Pattern #2 (Trust-Gated Init)
    and Pattern #10 (Named Bootstrap Stages).

    Phase 1: Core (DB, seeds) — must succeed.
    Trust Gate: Verify DB reachable + config valid.
    Then the lifespan yields and uvicorn listens (PRD-262 US-034): /health answers.
    The starters, the Composio catalogue, Phase 2 extensions (dashboard, scheduler,
    channels; independently faulted) and board dispatch run as one background task,
    which sets app.state.ready, so /health/ready 200, once all of them finished.
    """
    from core.models.bootstrap import BootstrapReport

    report = BootstrapReport()
    report.started_at = datetime.now(timezone.utc)

    logger.info("Starting Automatos AI API Server...")
    app.state.ready = False

    # PRD-172 F005 + PRD-186 S3: fail-closed on vector-plane config integrity
    # BEFORE any traffic is served. Raises RuntimeError (aborting boot) if
    # S3 Vectors is enabled without a bucket or with an incoherent dimension.
    # (A shared bucket with no {workspace_id} placeholder is valid — isolation
    # is enforced per-query, fail-closed, by S3VectorsBackend.search(). The
    # Shopify/GDPR machine-lane key is NOT a boot concern: those endpoints
    # fail closed on their own — _verify_internal_key → 503 when unset — and
    # the key is intentionally absent while there is no Automatos-owned
    # Shopify app. Demanding it at boot was the #616 outage.)
    #
    # This MUST stay outside run_stage. It used to live in _boot_phase_1_core,
    # which run_stage wraps in `except Exception` — recording the stage as
    # failed, logging a warning, and letting boot continue. The guard landed
    # 2026-07-11; that wrapper predates it by two months, so it had never once
    # aborted a boot. Production served traffic with the exact config it was
    # written to reject, and everything after the raise in _boot_phase_1_core
    # (create_tables, the idempotent column migrations) was skipped on every
    # boot. A fail-closed guard that serves traffic anyway is not a guard.
    config.validate_security()
    from core.llm.fit_settings import verify_fit_settings  # PRD-285 §5.5: a size setting out of range

    verify_fit_settings()
    # PRD-278: the pod's own cloud role, and an index core may not create, proven in the same
    # hard-fail phase. Each is a no-op, with no call, while its setting is at its default.
    from core.storage.workload_identity import verify_workload_identity
    from modules.search.vector_store.backends.s3_vectors_backend import verify_vector_index

    await verify_workload_identity()
    await verify_vector_index()

    try:
        seeds, trust_passed = await _boot_core(app, report)
    except Exception as e:
        logger.error(f"Failed to initialize services: {e}")
        raise
    # PRD-278 US-502: an embedding model too small for an index refuses the start. After the
    # boot leader seeded the settings it reads, before the server listens; no call is made.
    from core.llm.embedding_sizes import verify_embedding_sizes

    await verify_embedding_sizes()

    # PRD-281 / PRD-295 S0.2: fail-closed startup decryption probe off the event loop.
    from core.credentials.rotation import verify_credential_key_on_boot

    await verify_credential_key_on_boot()

    # PRD-296 S2.2: register edition-permitted coding sandbox drivers when configured.
    from services.sandbox.bootstrap import register_configured_sandbox_drivers

    register_configured_sandbox_drivers()

    # PRD-262 US-034: uvicorn listens once the lifespan yields, so /health answers
    # from here; the rest of the boot runs in the background, and /health/ready
    # answers 503 until it has finished.
    _start_serving(app, report, seeds, trust_passed)

    yield

    # Shutdown
    logger.info("Shutting down Automatos AI API Server...")
    await _stop_background_boot(app)
    await health_dependencies.stop(app.state)

    _watchdog = getattr(app.state, "loop_watchdog", None)
    if _watchdog is not None:
        _watchdog.stop()

    # PRD-55: stop this worker's channel pollers (only the polling worker runs any), before the scheduler
    # gives its lock back: the process that takes it starts polling the same bots.
    if config.CHANNELS_ENABLED:
        from channels.polling import stop_channel_polling

        await stop_channel_polling()

    # Stop unified scheduler (shuts down all heartbeat + recipe + coordinator jobs at once)
    if config.HEARTBEAT_ENABLED or config.RECIPE_SCHEDULER_ENABLED or config.COORDINATOR_ENABLED:
        try:
            from services.scheduler import get_unified_scheduler
            get_unified_scheduler().stop()
            logger.info("Unified scheduler stopped")
        except Exception:
            pass

    await _stop_board_dispatch(app)

    try:
        from services.dashboards.telemetry.ticker import get_dashboard_telemetry_scheduler

        await get_dashboard_telemetry_scheduler().stop()
    except Exception:
        logger.exception("DashboardTelemetryScheduler shutdown failed (non-fatal)")

    # Shutdown Dashboard Services (PRD-06)
    await shutdown_dashboard(app)
    logger.info("Dashboard services shutdown complete")

# Create FastAPI app with enhanced documentation
app = FastAPI(
    title="🤖 Automatos AI API",
    description="""
    ## 🚀 Comprehensive API for Automatos AI Platform
    
    > **World's Most Advanced Multi-Agent AI Orchestration Platform**
    
    ### 🎯 Core Features & Capabilities
    
    #### 🤖 **Agent Management**
    - **Agent Types**: Custom, System, and Specialized agents
    - **Agent Configuration**: Dynamic configuration with performance metrics
    - **Skills Integration**: Cognitive, technical, and communication skills
    - **Pattern Recognition**: Coordination, communication, and decision patterns
    
    #### 👥 **Multi-Agent Systems** 
    - **Collaborative Reasoning**: Consensus mechanisms & conflict resolution
    - **Agent Coordination**: Sequential, parallel, hierarchical, mesh, and adaptive strategies
    - **Behavior Monitoring**: Real-time emergent behavior analysis
    - **System Optimization**: Multi-objective performance optimization
    
    #### 🌐 **Field Theory Integration**
    - **Field Representations**: Scalar, vector, and tensor fields
    - **Field Propagation**: Gradient-based influence propagation
    - **Context Interactions**: Mathematical field-based modeling
    - **Dynamic Management**: Real-time field evolution and optimization
    
    #### 🔄 **Workflow Orchestration**
    - **Workflow Design**: Visual workflow creation and management
    - **Execution Engine**: Robust workflow execution with monitoring
    - **Agent Assignment**: Dynamic agent allocation to workflow tasks
    - **Progress Tracking**: Real-time execution monitoring
    
    #### 📄 **Document Processing**
    - **RAG Integration**: Retrieval-Augmented Generation systems
    - **Document Analysis**: Advanced text analysis and processing
    - **Knowledge Extraction**: Intelligent information extraction
    - **Multi-format Support**: PDF, DOC, TXT, and more
    
    #### 🧠 **Context Engineering**
    - **Information Theory**: Shannon entropy, mutual information
    - **Vector Operations**: Embeddings, similarity, clustering
    - **Mathematical Foundations**: Probability theory, graph theory, optimization
    - **Statistical Analysis**: Advanced statistical modeling and analysis
    
    #### 📊 **Evaluation & Analytics**
    - **Performance Metrics**: Multi-dimensional agent evaluation
    - **Quality Assessment**: Comprehensive quality scoring
    - **Emergence Tracking**: Emergent capability monitoring
    - **System Analytics**: Real-time system performance analytics
    
    #### 🧩 **Memory Systems**
    - **Hierarchical Memory**: Multi-level memory architectures
    - **Memory Management**: Intelligent memory allocation and retrieval
    - **Context Storage**: Long-term context preservation
    - **Memory Optimization**: Efficient memory usage strategies
    
    ### 🔗 **API Endpoints Overview**
    
    | Endpoint Group | Base URL | Description |
    |---|---|---|
    | 🤖 **Agents** | `/api/agents` | Agent lifecycle management |
    | 🌐 **Field Theory** | `/api/field-theory` | Context field management |
    | 🔄 **Workflows** | `/api/workflows` | Workflow orchestration |
    | 📄 **Documents** | `/api/documents` | Document processing |
    | 🧠 **Context Engineering** | `/api/context-engineering` | Mathematical foundations |
    | 📊 **Evaluation** | `/api/evaluation` | System evaluation |
    | ⚙️ **System** | `/api/system` | System configuration |
    
    ### 🔌 **Real-time Features**
    - **WebSocket Endpoint**: `/ws` - Real-time communication
    - **Live Notifications**: System-wide event streaming
    
    ### 🎛️ **Quick Start**
    1. **Health Check**: `GET /health` - Verify system status
    2. **Create Agent**: `POST /api/agents` - Create your first agent
    3. **Add Skills**: `POST /api/agents/{id}/skills` - Enhance agent capabilities
    4. **Create Workflow**: `POST /api/workflows` - Design workflow
    5. **Execute**: `POST /api/workflows/{id}/execute` - Run workflow
    
    ### 📚 **Authentication**
    - **API Key**: Include `X-API-Key` header for authenticated requests
    - **Session-based**: WebSocket connections support session authentication
    
    ### ⚡ **Performance & Scaling**
    - **Load Balancing**: Automatic agent load balancing
    - **Horizontal Scaling**: Multi-instance support
    - **Caching**: Intelligent result caching
    - **Rate Limiting**: Configurable rate limits per endpoint
    
    ### 📝 **Response Formats**
    All endpoints return consistent JSON responses with:
    - `status`: Success/error status
    - `data`: Response payload
    - `message`: Human-readable description
    - `timestamp`: ISO 8601 timestamp
    
    ---
    
    **🌟 Ready to build the future of AI? Start exploring the endpoints below!**
    """,
    version=config.AUTOMATOS_VERSION,  # PRD-279 US-303: the version the image was built as
    contact={
        "name": "Automatos AI Development Team",
        "url": "https://github.com/AutomatosAI/automatos-ai",
        "email": "support@automatos.ai"
    },
    license_info={
        "name": "Apache License 2.0",
        "url": "https://www.apache.org/licenses/LICENSE-2.0"
    },
    servers=[
        {
            "url": "http://localhost:8000",
            "description": "Development server"
        },
        {
            "url": config.API_URL or "http://localhost:8000",
            "description": "Production server"
        }
    ],
    lifespan=with_tracing(lifespan),  # PRD-256 (#847): this process's OpenTelemetry provider, when on
    telemetry=FASTAPI_TELEMETRY,  # FastAPI's own tracing off: instrument_app's spans are the only ones (#1306)
    docs_url="/docs" if config.ENVIRONMENT != "production" else None,
    redoc_url="/redoc" if config.ENVIRONMENT != "production" else None,
    openapi_url="/openapi.json" if config.ENVIRONMENT != "production" else None,
    swagger_ui_parameters={
        "deepLinking": True,
        "displayRequestDuration": True,
        "docExpansion": "none",
        "operationsSorter": "alpha",
        "filter": True,
        "tryItOutEnabled": True,
        "syntaxHighlight.activate": True,
        "syntaxHighlight.theme": "arta",
        "displayOperationId": True,
        "showMutatedRequest": True,
        "defaultModelRendering": "example",
        "defaultModelExpandDepth": 1,
        "defaultModelsExpandDepth": 1,
        "showExtensions": True,
        "showCommonExtensions": True
    }
)

from core.utils.optional_deps import OptionalCapabilityUnavailable  # noqa: E402


@app.exception_handler(OptionalCapabilityUnavailable)
async def _optional_capability_handler(_request: Request, exc: OptionalCapabilityUnavailable):
    """PRD-305: return HTTP 501 with capability name and upgrade hint on slim image profiles."""
    return JSONResponse(status_code=exc.status_code, content=exc.to_payload())


# Pilot fallback health log — platform OpenRouter key kicks in when a user has no BYOK.
# If this is missing, new users without a key cannot run agents/chat.
_platform_or_key = bool((config.OPENROUTER_API_KEY or "").strip())
if _platform_or_key:
    logger.info("Platform OpenRouter fallback ACTIVE (OPENROUTER_API_KEY configured)")
else:
    logger.error(
        "Platform OpenRouter fallback MISSING — OPENROUTER_API_KEY env var not set. "
        "New users without their own BYOK key will fail at first LLM call. "
        "Set OPENROUTER_API_KEY on the API service to unblock pilot users."
    )

# PRD-242 S1: unhandled errors become a JSON 500 INSIDE the CORS layer. Starlette
# wraps later-added middleware OUTSIDE earlier ones, so this must be registered
# BEFORE CORSMiddleware: a 500 minted by the global handler (ServerErrorMiddleware,
# outermost) carries no Access-Control-Allow-Origin and the browser reports every
# backend crash as "TypeError: Failed to fetch" instead of the real status.
from core.observability.error_response import json_500_for_unhandled_errors
app.middleware("http")(json_500_for_unhandled_errors)

# CORS middleware - use centralized config
# Parse and clean CORS origins (handle comma-separated list with whitespace)
cors_origins = [origin.strip() for origin in config.CORS_ALLOW_ORIGINS.split(",") if origin.strip()]
logger.info(f"🌐 CORS configured with allowed origins: {cors_origins}")

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
    # traceparent/tracestate (PRD-256 O2a): a browser that starts a trace can continue it here.
    allow_headers=["Content-Type", "Authorization", "X-API-Key", "X-Workspace-ID", "X-Request-ID",
                   "X-Automatos-Cloud-Review-Token", "traceparent", "tracestate"],
    expose_headers=["X-Request-ID", "X-Routing-Agent-ID", "X-Routing-Confidence", "X-Routing-Type", "X-Routing-Reasoning", "X-Routing-Request-ID", *ROOM_HEADERS],
)

# PRD-38.4: Widget SDK middleware
from api.widgets.cors import WidgetCORSMiddleware
from api.widgets.rate_limit import WidgetRateLimitMiddleware

app.add_middleware(WidgetCORSMiddleware)
app.add_middleware(WidgetRateLimitMiddleware)
from core.security.client_ip import TrustedClientAddressMiddleware  # noqa: E402
app.add_middleware(TrustedClientAddressMiddleware)  # outermost so far: the widget limiter sees the caller

# Requests a minute from one address (PRD-174 F040, PRD-293 US-202): slowapi, its number read on
# every request; it limits while the policy plane enforces or once a value is set on Limits.
from core.auth.app_rate_limit import install_app_rate_limit  # noqa: E402
limiter = install_app_rate_limit(app)
# PRD-261 A-07c: StepUpRequired renders Clerk's reverification body with clerk_error at the top level.
install_step_up_handler(app)
install_spending_stop_handler(app)  # PRD-307: 402 at a workspace's spending limit, 503 when it can't be read
# PRD-277 Wave 3: a 401 for an ended session the cookie held also clears the cookie.
install_cookie_session_ended_handler(app)
install_picture_safe_validation(app)  # PRD-310: no validation error repeats a picture's data

# Request body size limit middleware (10MB default, 50MB for uploads)
MAX_BODY_SIZE = 10 * 1024 * 1024  # 10MB
MAX_UPLOAD_SIZE = 50 * 1024 * 1024  # 50MB
UPLOAD_PATHS = ("/api/documents/upload", "/api/admin/plugins/upload", "/api/documents/templates/upload", "/api/knowledge/graph/import")
# PRD-242 S3: the brand logo is capped at 2 MB by the route; the transport cap
# stays just above it so an oversized multipart body is refused before the
# parser spools it (a 50 MB bucket for a 2 MB file is 25x wasted churn). The
# logo mark's route shares the logo's prefix and cap; PRD-251 D5's font files
# get theirs.
from modules.documents.brand_fonts import BRAND_FONTS_ROUTE, MAX_FONT_BYTES
from modules.documents.brand_logo import BRAND_LOGO_ROUTE, MAX_LOGO_BYTES
PATH_BODY_LIMITS = {
    BRAND_LOGO_ROUTE: MAX_LOGO_BYTES + 512 * 1024,
    BRAND_FONTS_ROUTE: MAX_FONT_BYTES + 512 * 1024,
    # PRD-261 A-07a: a .autotheme up to THEME_MAX_PACKAGE_MB, plus the multipart envelope.
    THEME_IMPORT_ROUTE: theme_cap_bytes("package") + 512 * 1024,
    # PRD-261 C-01a: a Marketplace submission is the same .autotheme, under the same cap.
    THEME_SUBMIT_ROUTE: theme_cap_bytes("package") + 512 * 1024,
    # PRD-261: a publish is the same .autotheme plus its signature envelope (4 KB) and review summary.
    THEME_PUBLISH_ROUTE: theme_cap_bytes("package") + 512 * 1024,
    # PRD-265 W2: Stripe's webhook carries no Clerk auth (its signature is checked after the
    # body is read), so its body is counted on the wire too.
    STRIPE_WEBHOOK_ROUTE: STRIPE_WEBHOOK_MAX_BYTES,
    # Auto's server voice: a sentence of a reply is far under 16 KiB, so a bigger body is refused as it
    # arrives, never read whole first.
    SPEECH_ROUTE: SPEECH_MAX_BODY_BYTES,
    # PRD-295 S2.4: exact-path connector webhook receiver, stream-capped to 1 MB.
    "/api/connectors/webhook": 1_000_000,
    # PRD-314: the shared Slack app's events, counted on the wire: the signature needs the whole body.
    "/api/webhooks/slack/events": 1_000_000,
    # PRD-296 S1.1: Zero-Token Git Branch-Guard Proxy, stream-capped to 50 MiB packfiles.
    "/api/git-proxy/": 50 * 1024 * 1024,
    # PRD-273 Wave 2: .automatos-workspace browser uploads up to WORKSPACE_IMPORT_MAX_UPLOAD_MB + multipart overhead.
    "/api/workspace-move/import/preview": int(config.WORKSPACE_IMPORT_MAX_UPLOAD_MB) * 1024 * 1024 + 2 * 1024 * 1024,
    "/api/workspace-move/import": int(config.WORKSPACE_IMPORT_MAX_UPLOAD_MB) * 1024 * 1024 + 2 * 1024 * 1024,
}


def _body_limit_for(path: str) -> int:
    for prefix, limit in PATH_BODY_LIMITS.items():
        if path.startswith(prefix):
            return limit
    return MAX_UPLOAD_SIZE if any(path.startswith(p) for p in UPLOAD_PATHS) else MAX_BODY_SIZE


# PRD-261 W-C1 (M4): on the capped upload paths the body is counted as it arrives (413 past the cap,
# 411 with no length or chunking) before FastAPI parses it. A chunked body on any other path is
# counted too, against the limit limit_request_body holds a declared Content-Length to on that path.
from core.security.body_limit import CappedBodyMiddleware
app.add_middleware(CappedBodyMiddleware, limits=PATH_BODY_LIMITS, chunked_limit_for=_body_limit_for)


@app.middleware("http")
async def limit_request_body(request, call_next):
    from starlette.responses import JSONResponse
    content_length = request.headers.get("content-length")
    limit = _body_limit_for(request.url.path)
    if content_length:
        try:
            if int(content_length) > limit:
                return JSONResponse(status_code=413, content={"detail": "Payload too large"})
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header"})
    return await call_next(request)

# Security headers middleware
DEFAULT_CONTENT_SECURITY_POLICY = "default-src 'none'; frame-ancestors 'none'"
FRAME_ANCESTORS_NONE = "frame-ancestors 'none'"
DEFAULT_SRC_NONE = "default-src 'none'"


def content_security_policy(route_policy: Optional[str]) -> str:
    """The app's CSP for a response: a route's own policy is kept, never overwritten.

    Routes that serve stored files (theme files, generated images, widget attachments) set
    ``sandbox`` so a file opened as a page runs nothing; the app only adds what the route's
    policy leaves out: ``default-src 'none'`` in front when it names no ``default-src`` (so a
    bare ``sandbox`` still loads nothing), and ``frame-ancestors 'none'`` at the end when it
    does not already say who may frame it.
    """
    policy = (route_policy or "").strip().rstrip("; ")
    if not policy:
        return DEFAULT_CONTENT_SECURITY_POLICY
    if "default-src" not in policy:
        policy = f"{DEFAULT_SRC_NONE}; {policy}"
    if "frame-ancestors" not in policy:
        policy = f"{policy}; {FRAME_ANCESTORS_NONE}"
    return policy


@app.middleware("http")
async def add_security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), geolocation=()"
    response.headers["Content-Security-Policy"] = content_security_policy(
        response.headers.get("Content-Security-Policy"))
    if config.ENVIRONMENT == "production":
        response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains; preload"
    return response

# Install the logging context filter (the request's context comes from RequestContextMiddleware, below)
install_request_context_logging()
# PRD-256 (#847): a server span per request, when OTEL_ENABLED. It wraps the whole
# middleware stack, so it must be in place before the first ASGI call (the lifespan's).
instrument_app(app)
instrument_libraries()   # PRD-256 O2a: SQL, Redis, outbound HTTP and AWS spans under each request

@app.middleware("http")
async def api_tracking_middleware(request, call_next):
    """Track API calls and response times"""
    # Skip tracking for websockets, static files, and OPTIONS (CORS preflight)
    if request.url.path.startswith(("/ws/", "/static/", "/docs", "/openapi.json")) or request.method == "OPTIONS":
        return await call_next(request)
    
    start_time = time.time()
    status_code = 500  # Default to error
    
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    except Exception as e:
        logger.error("Error in request %s (its path, redacted, is the line's own field): %s", request.method, e)
        raise
    finally:
        # Calculate response time
        response_time = (time.time() - start_time) * 1000  # in ms
        # Use route template (e.g. /api/agents/{agent_id}) instead of raw path,
        # and collapse unmatched paths so scanner 404s cannot exhaust the cap.
        try:
            route_path = route_template(request.scope)  # with include prefixes (PRD-262 US-008)
            method = request.method if request.method in KNOWN_METHODS else "OTHER"
            endpoint = f"{method} {route_path or 'unmatched'}"

            # Cap stats dict size to prevent unbounded memory growth
            if endpoint not in api_call_stats and len(api_call_stats) > 500:
                pass  # Skip tracking but don't suppress the response
            else:
                stats = api_call_stats[endpoint]
                stats["call_count"] += 1
                stats["total_time"] += response_time
                stats["avg_time"] = stats["total_time"] / stats["call_count"]
                stats["min_time"] = min(stats["min_time"], response_time)
                stats["max_time"] = max(stats["max_time"], response_time)
                stats["recent_times"].append(response_time)
                stats["last_called"] = datetime.now().isoformat()
                stats["status_codes"][status_code] += 1

                if status_code >= 400:
                    stats["error_count"] += 1
        except Exception:
            pass  # Never let stats tracking break the response


# Include API routers
app.include_router(agents_router)
app.include_router(agent_execute_router)  # PRD-274 Wave 1: a run of one agent, filed as a board ticket
app.include_router(end_user_memory_router)  # PRD-274 Wave 3: a product's end users and their memories
app.include_router(jobs_router)  # PRD-276: a workspace's dead jobs, retried or cleared
app.include_router(run_callbacks_router)  # PRD-274 Wave 1: the callback signing secret
app.include_router(partner_packs_router)  # PRD-275: a workspace's partner packs (404 unless PARTNER_TOOLS_ENABLED)
app.include_router(models_router)  # PRD-15: Model management
app.include_router(suggested_models_router)  # PRD-287 US-205: each provider's suggested model (system admin)
app.include_router(widget_workflows_router)  # US-014: Widget workflow control (pause/resume/cancel) — must be before workflows_router to avoid /{id} catch-all
app.include_router(workflows_router)
app.include_router(workflow_templates_router)  # Legacy - backward compatibility
app.include_router(workflow_recipes_router)  # US-009: Renamed from templates
app.include_router(recipe_webhook_router)  # Recipe webhook triggers (no auth)
app.include_router(general_webhooks_router)  # General workspace webhooks (no auth)
app.include_router(marketplace_router)  # Community Marketplace
app.include_router(document_generation_router)  # PRD-63: Must be BEFORE documents_router (has /templates, /generated specific routes that would otherwise be caught by documents_router's /{document_id} catch-all → 422)
app.include_router(documents_router)
app.include_router(teams_router)  # PRD-158: Teams entity (list/create)
app.include_router(blog_router)  # Authenticated blog management (Deliverables → Blogs)
app.include_router(socials_router)  # PRD-251: every route 404s unless both Socials switches are on
app.include_router(cache_router)  # Cache management and monitoring
app.include_router(system_router)
app.include_router(memory_stats_router)  # PRD-77 memory explorer reads (/browse, /health, /stats/real) — workspace-scoped, member-visible
app.include_router(memory_stats_admin_router)  # PRD-77 memory mutations (delete/consolidate) — super-admin only (PRD-143 S7 obs tier)
app.include_router(memory_profiles_router)  # Wave 4: GET /api/v1/memory/profiles, workspace-scoped, member-visible
app.include_router(widget_memory_router)  # US-013: Widget memory panel (/api/memory)
app.include_router(analytics_router)
app.include_router(workflow_history_router)
app.include_router(execution_history_router)  # Enhanced execution history API
app.include_router(context_policy_router)
app.include_router(codegraph_router)  # PRD-11: CodeGraph
app.include_router(github_webhooks_router)  # GitHub PR automation
app.include_router(patterns_router)
app.include_router(context_router)
app.include_router(credentials_router)  # PRD-18: Enhanced credentials with management
app.include_router(system_settings_router)  # System Settings Management
app.include_router(tools_router)
app.include_router(wizard_router)  # PRD-130: Business Intake Wizard (PoC)
app.include_router(statistics_router)
app.include_router(skills_router)
app.include_router(templates_router)
app.include_router(context_summarization_router)  # Context Engineering 2.0: Self-baking

# Include MISSING API routers
app.include_router(analytics_api_router)
app.include_router(analytics_real_router)
app.include_router(analytics_ws_router)  # PRD-185 S12: own-workspace health tiles (workspace-admin gated)
app.include_router(harness_router)  # HARNESS: the Self-Learning tile (PRD-263 US-021)
app.include_router(kpi_router)  # KPI Command Centre Widgets
app.include_router(knowledge_router)
app.include_router(knowledge_multimodal_router)
app.include_router(knowledge_graph_router)
app.include_router(learning_router)
app.include_router(query_router)
app.include_router(recommendations_router)
# WebSocket routers removed - using AI SDK SSE streaming
app.include_router(chat_router)  # PRD-27: New streaming chat with SSE, history, and artifacts
app.include_router(chat_interviews_router)  # PRD-306: an interview card's answers
# document_processing_router removed - api/documents.py handles all document processing
app.include_router(agent_endpoints_router)
app.include_router(database_knowledge_router)  # PRD-21: Database Knowledge
app.include_router(rag_feedback_router)  # PRD-168 S2: RAG feedback (Q87)
app.include_router(database_analytics_router)  # PRD-21: Database Analytics
app.include_router(attachments_router)  # PRD-127: Ephemeral multimodal attachments
app.include_router(workspace_files_router)  # PRD-66: Workspace file browser
app.include_router(team_router)  # PRD-37: Team Management
app.include_router(team_public_router)  # Accept-invitation public endpoints
app.include_router(routing_router)  # PRD-50: Universal Orchestrator Router
app.include_router(admin_plugins_router)  # PRD-42: Admin Plugin Marketplace
app.include_router(admin_workspaces_router)  # Admin workspace lifecycle
app.include_router(admin_credits_router)  # PRD-265 US-007: admin credit grants
app.include_router(admin_products_router)  # PRD-274 W5a: products, created and kept by an admin
app.include_router(products_router)  # PRD-274 W5b: a product finds or creates its customers' workspaces
app.include_router(room_crews_router)  # PRD-297 W3: /api/rooms/kinds/{module_id}/{kind_name}/crew
app.include_router(rooms_router)  # PRD-289 W1: /api/rooms (404 while ROOMS_ENABLED is off)
app.include_router(rooms_members_router)  # PRD-289 W1: /api/rooms/{room_id} members, leave, rename, delete
app.include_router(product_rooms_router)  # PRD-303: /api/product-rooms, server keys only (404 unless rooms and products are on)
app.include_router(product_rooms_posts_router)  # PRD-303: /api/product-rooms/{room_id} messages and agent posts
app.include_router(billing_router)  # PRD-265 US-008: balance, status, ledger
app.include_router(billing_webhooks_router)  # PRD-265 US-010: Stripe webhook (signature-checked, no auth)
app.include_router(billing_manage_router)  # PRD-265 W2: card, invoices, cancel, plan change — all in Studio
app.include_router(marketplace_plugins_router)  # PRD-42: Public Marketplace Plugins
app.include_router(llm_marketplace_router)  # PRD-54: LLM Provider Marketplace
app.include_router(own_server_models_router)  # PRD-285: your own model server's models
app.include_router(llm_analytics_router)  # PRD-54: LLM Usage Analytics
app.include_router(llm_sync_analytics_router)  # su-only mutating sync (same prefix)
app.include_router(llm_admin_analytics_router)  # PRD-54: Admin Cost Analytics
app.include_router(composio_analytics_router)  # PRD-54: Composio Analytics
app.include_router(analytics_charts_router)  # PRD-54: PandasAI Charts
app.include_router(user_api_keys_router)  # PRD-54: BYOK API Key Management
app.include_router(workspace_plugins_router)  # PRD-42: Workspace Plugin Enablement
app.include_router(workspace_skills_router)  # PRD-71: Workspace Skill Enablement
app.include_router(agent_plugins_router)  # PRD-42: Agent Plugin Assignment
app.include_router(personas_router)  # PRD-42: Persona API
app.include_router(generated_images_router)  # Generated image serving from S3
app.include_router(notifications_router)  # PRD-128: Unified notification system
app.include_router(notification_preferences_router)  # PRD-128: Notification preferences
app.include_router(themes_import_router)  # PRD-261 A-07a: POST /api/themes/import (private upload)
app.include_router(themes_install_router)  # PRD-261 A-07b: installed, active, choice, opt-in, default, versions
app.include_router(themes_files_router)  # PRD-261 A-08a: files by digest + boot data (membership, not ctx.workspace_id)
app.include_router(mobile_theme_router)  # PRD-261 M-04: GET /api/themes/mobile/{install_id} (membership, like boot)
app.include_router(themes_looks_router)  # PRD-261 A-09a: a member's own looks per theme
app.include_router(themes_settings_router)  # PRD-261 A-07e: workspace theme settings
app.include_router(studio_look_router)  # PRD-301: Studio's own look, the workspace's and each person's
app.include_router(marketplace_themes_submit_router)  # PRD-261 C-01a: POST /api/marketplace/themes/submit
app.include_router(marketplace_themes_publish_router)  # PRD-261: POST /api/marketplace/themes/publish (publish key)
app.include_router(marketplace_themes_router)  # PRD-261 C-04a: the Themes tab listings + install by reference
app.include_router(admin_themes_router)  # PRD-261 C-03a: admin review queue (caller_is_admin in each handler)
app.include_router(theme_revocations_feed_router)  # PRD-261 C-05g: GET /api/themes/revocations (public, hosted only)
app.include_router(admin_theme_revocation_sync_router)  # PRD-261 C-05h: the local edition's feed sync + Check now
app.include_router(admin_theme_revocations_router)  # PRD-261 C-05e: list, create and lift revocations (admin)

# PRD-155 S3: conditionally-mounted routers — previously a wall of silent
# import guards that swallowed failures into `x_router = None` (two of which,
# api.auth and api.evaluation, failed on every boot unnoticed). router_manifest.py
# declares each as required or optional; a required router that fails to import now
# aborts boot naming it, unless ALLOW_DEGRADED_BOOT is set. Mounted after the core
# routers so it never disturbs their catch-all ordering.
mount_manifest_routers(app, allow_degraded=config.ALLOW_DEGRADED_BOOT)
# PRD-288 Wave 2: built-in modules (none unless BUILT_IN_MODULES names one), loaded and mounted gated.
from services.module_host.built_in.loader import load_built_in_modules, mount_built_in_routes  # noqa: E402
load_built_in_modules()
mount_built_in_routes(app)

# PRD-73: Monitoring Stack Integration
# Prometheus /metrics endpoint + request instrumentation
try:
    from core.monitoring.automatos_metrics import setup_metrics
    setup_metrics(app, service_name="automatos-backend")
    logger.info("Prometheus /metrics endpoint enabled")
except Exception as e:
    logger.warning(f"Prometheus metrics disabled: {e}")

# PRD-282 US-301: the request's id, method, path and workspace for its logs, its span and its
# X-Request-ID header. Plain ASGI and added last, AFTER setup_metrics: its Prometheus
# middleware runs the rest of the app in a task of its own, so this one must sit outside it
# for uvicorn's access line to carry the request's id. Outermost of the app's own middleware.
app.add_middleware(RequestContextMiddleware)

# AlertManager webhook ingest → infrastructure_alerts table
try:
    from core.monitoring.automatos_alerts import create_alerts_router
    alerts_router = create_alerts_router(get_db)
    app.include_router(alerts_router, prefix="/api")
    logger.info("Alert ingest endpoint enabled at /api/alerts/ingest")
except Exception as e:
    logger.warning(f"Alert ingest disabled: {e}")

# PRD-73 Phase 2: Loki log query API for SENTINEL investigation
try:
    from core.monitoring.automatos_logs_api import create_logs_router
    logs_router = create_logs_router()
    app.include_router(logs_router, prefix="/api")
    logger.info("Loki log query API enabled at /api/logs/query")
except Exception as e:
    logger.warning(f"Loki log query API disabled: {e}")

# Register Dashboard Routes (PRD-06)
register_dashboard_routes(app)

# PRD-274 W1: the routes a server key reaches limit per IP inside their gate, after it knows who calls.
from core.auth.server_key_ip_limit import exempt_server_key_routes  # noqa: E402
exempt_server_key_routes(limiter, app.routes)


# Exports directory served to a platform admin only, through this endpoint instead of an open StaticFiles mount.
# See api/exports.py (or serve via pre-signed URLs in production).
from fastapi.responses import FileResponse

@app.get("/exports/{file_path:path}", tags=["Exports"])
async def serve_export(file_path: str, ctx = Depends(require_super_admin)):
    """Serve exported files (charts, etc.) to a platform admin: the folder is the install's, not a workspace's."""
    from pathlib import Path as _Path
    safe_base = _Path("exports").resolve()
    requested = (safe_base / file_path).resolve()
    # CodeQL py/path-injection: a bare startswith() string compare is bypassed by a
    # sibling directory sharing the same text prefix (e.g. "exports-other"), and
    # file_path is a {file_path:path} converter so it can contain "..". resolve()
    # plus is_relative_to() is the guard this codebase already uses for the
    # equivalent document routes (services/document_downloads.py).
    if not requested.is_relative_to(safe_base):
        raise HTTPException(status_code=403, detail="Access denied")
    if not requested.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(requested)

# WebSocket endpoint removed - using AI SDK SSE streaming instead
# See consumers/workflows/streaming.py and consumers/chatbot/streaming.py

# Readiness probe (PRD-262 US-034, PRD-282 US-201). GET /health answers once the
# lifespan's core is done; the rest of the boot runs in the background, and this
# answers 503 until it has finished. Then 200 while the database check, refreshed in
# the background (core/health_readiness.py), passes ("busy" passes), 503 when not.
# A failed boot stage does not make it 503 (GET /health/bootstrap shows which failed).
@app.get("/health/ready", summary="Readiness probe", tags=["🏥 System Health"])
async def readiness_probe(request: Request):
    status_code, body = health_readiness.answer(request.app.state)
    return body if status_code == health_probe.HTTP_OK else JSONResponse(status_code=status_code, content=body)


# Health check endpoint
@app.get("/health",
         summary="🏥 System Health Check",
         description="Get comprehensive system health status including all components and services",
         tags=["🏥 System Health"],
         response_description="Detailed system health information")
def health_check():
    """
    Probes for database, config and resources; each dependency's last background check.

    A plain ``def`` (F229, F105): its probes (core/health_probe.py) run in the
    threadpool, never on the event loop, and none of them waits long. A full
    connection pool is read from its counters (F458): ``database`` is ``busy`` and
    the answer degraded, at once; a pool full for HEALTH_POOL_STUCK_SECONDS is
    ``stuck`` and answers 503, so the liveness watchdog restarts the backend.

    **Status Values:**
    - `healthy`: All systems operational
    - `degraded`: Some issues but functional
    - `unhealthy`: Critical issues detected
    """
    components = {
        "api_server": "healthy",
        "database": health_probe.database_status(),
        "config": health_probe.config_status(),  # DATABASE_URL or POSTGRES_* (PRD-282 US-203)
    }

    # PRD-123 Pattern #2: Include trust gate and extension health
    trust_passed = getattr(app.state, "trust_passed", None)
    deferred_init = getattr(app.state, "deferred_init", None)

    if trust_passed is not None:
        components["trust_gate"] = "healthy" if trust_passed else "degraded"
    if deferred_init is not None:
        components["extensions"] = "healthy" if deferred_init.all_healthy else "degraded"

    body = {
        "status": health_probe.overall_status(components),
        "service": "automatos-ai-api",
        "version": config.AUTOMATOS_VERSION,
        "timestamp": datetime.utcnow().isoformat(),
        "components": {**components, **health_dependencies.components(app.state)},  # PRD-282 US-202
        "db_pool": pool_watch.pool_numbers(),
        "metrics": health_probe.host_metrics(),
        "extensions": deferred_init.as_dict() if deferred_init else None,
        # PRD-234 S1b: the CLI host serves only an edition with session mode, switched on. Names only.
        "edition": editions.current_name(),
        "session_mode": editions.current().session_mode,
        "cli_runtime_enabled": bool(getattr(config, "CLI_RUNTIME_ENABLED", False)),
    }
    status_code = health_probe.http_status(components)
    return body if status_code == health_probe.HTTP_OK else JSONResponse(status_code=status_code, content=body)


@app.get("/health/bootstrap",
         summary="Bootstrap Report",
         description="Detailed bootstrap stage timing and status report (PRD-123 Pattern #10)",
         tags=["System Health"])
async def bootstrap_health():
    """Return the bootstrap report with per-stage timing and status."""
    report = getattr(app.state, "bootstrap_report", None)
    if report is None:
        return {"status": "not_available", "message": "Bootstrap report not yet generated"}
    return report.as_dict()


@app.get("/api/health/endpoints",
         summary="📡 API Endpoint Health",
         description="Get health statistics for all API endpoints including call counts and response times",
         tags=["🏥 System Health"],
         response_description="API endpoint health and performance statistics",
         # The process's own route timings, across the install: the platform's observability tier.
         dependencies=[Depends(require_super_admin)])
async def api_endpoint_health():
    """
    ## 📡 API Endpoint Health Statistics
    
    Returns real-time statistics for all API endpoints:
    - Call counts
    - Average, min, max response times
    - Status code distribution
    - Error rates
    - Last called timestamp
    """
    try:
        endpoints = []
        total_calls = 0
        total_errors = 0
        
        for endpoint, stats in api_call_stats.items():
            # Calculate health status based on error rate and response time
            error_rate = (stats["error_count"] / stats["call_count"] * 100) if stats["call_count"] > 0 else 0
            avg_time = stats["avg_time"]
            
            if error_rate > 10 or avg_time > 1000:
                health = "unhealthy"
            elif error_rate > 5 or avg_time > 500:
                health = "degraded"
            else:
                health = "healthy"
            
            endpoints.append({
                "endpoint": endpoint,
                "health": health,
                "call_count": stats["call_count"],
                "avg_response_time": round(stats["avg_time"], 2),
                "min_response_time": round(stats["min_time"], 2) if stats["min_time"] != float('inf') else 0,
                "max_response_time": round(stats["max_time"], 2),
                "error_count": stats["error_count"],
                "error_rate": round(error_rate, 2),
                "last_called": stats["last_called"],
                "status_codes": dict(stats["status_codes"])
            })
            
            total_calls += stats["call_count"]
            total_errors += stats["error_count"]
        
        # Sort by call count (most used first)
        endpoints.sort(key=lambda x: x["call_count"], reverse=True)
        
        # Calculate overall health
        overall_error_rate = (total_errors / total_calls * 100) if total_calls > 0 else 0
        overall_status = "healthy"
        if overall_error_rate > 5:
            overall_status = "degraded"
        if overall_error_rate > 10:
            overall_status = "unhealthy"
        
        return {
            "status": overall_status,
            "timestamp": datetime.now().isoformat(),
            "summary": {
                "total_endpoints": len(endpoints),
                "total_calls": total_calls,
                "total_errors": total_errors,
                "overall_error_rate": round(overall_error_rate, 2),
                "healthy_endpoints": len([e for e in endpoints if e["health"] == "healthy"]),
                "degraded_endpoints": len([e for e in endpoints if e["health"] == "degraded"]),
                "unhealthy_endpoints": len([e for e in endpoints if e["health"] == "unhealthy"])
            },
            "endpoints": endpoints[:20]  # Top 20 most used endpoints
        }
        
    except Exception as e:
        logger.error(f"API health check failed: {e}")
        return {
            "status": "error",
            "timestamp": datetime.now().isoformat(),
            "error": "Service check failed",
            "message": "Failed to retrieve API health statistics"
        }

# Root endpoint: what GET / returns, all but its timestamp.
_ROOT_OVERVIEW = {
        "service": "Automatos AI API Server",
        "version": config.AUTOMATOS_VERSION,
        "status": "operational",
        "description": "World's Most Advanced Multi-Agent AI Orchestration Platform",
        
        "📚 documentation": {
            "swagger_ui": "/docs",
            "redoc": "/redoc",
            "openapi_spec": "/api/v1/openapi.json"
        },
        
        "🔌 real_time": {
            "websocket": "/ws"
        },
        
        "🏥 health_monitoring": {
            "system_health": "/health",
            "system_metrics": "/api/system/metrics",
        },
        
        "🛠️ api_endpoints": {
            "🤖 agents": {
                "base_url": "/api/agents",
                "description": "Complete agent lifecycle management",
                "features": ["Create agents", "Manage skills", "Performance tracking", "Agent coordination"]
            },
            "🔄 workflows": {
                "base_url": "/api/workflows",
                "description": "Workflow orchestration and execution",
                "features": ["Workflow design", "Execution engine", "Progress tracking", "Agent assignment"]
            },
            "📄 documents": {
                "base_url": "/api/documents",
                "description": "Document processing and analysis",
                "features": ["RAG integration", "Document analysis", "Knowledge extraction", "Multi-format support"]
            },
            "📊 evaluation": {
                "base_url": "/api/evaluation",
                "description": "System evaluation and benchmarking",
                "features": ["Performance metrics", "Quality assessment", "Emergence tracking", "Analytics"]
            },
            "🧩 memory": {
                "base_url": "/api/memory",
                "description": "Advanced memory management systems",
                "features": ["Hierarchical memory", "Context storage", "Memory optimization", "Intelligent retrieval"]
            },
            "⚙️ system": {
                "base_url": "/api/system",
                "description": "System configuration and management",
                "features": ["Configuration management", "RAG systems", "System monitoring", "Health checks"]
            }
        },
        
        "🎯 quick_start": {
            "1": "GET /health - Check system status",
            "2": "POST /api/agents - Create your first agent", 
            "3": "GET /api/agents/{agent_id} - Retrieve agent details",
            "4": "POST /api/workflows - Create a workflow",
            "5": "POST /api/workflows/{workflow_id}/execute - Execute workflow"
        },
        
        "🔐 authentication": {
            "method": "API Key",
            "header": "X-API-Key",
            "websocket": "Session-based authentication supported"
        },
        
        "📞 support": {
            "documentation": "https://docs.automatos.ai",
            "github": "https://github.com/AutomatosAI/automatos-ai",
            "community": "https://community.automatos.ai"
        },
        
        "⚡ performance": {
            "load_balancing": "Automatic agent load balancing",
            "scaling": "Horizontal multi-instance support",
            "caching": "Intelligent result caching",
            "rate_limiting": "Configurable per endpoint"
        },
    }

@app.get("/",
         summary="🏠 API Overview & Navigation",
         description="Get comprehensive API information, endpoints overview, and quick navigation links",
         tags=["🏠 Getting Started"],
         response_description="API overview with navigation information")
async def root():
    """
    ## 🚀 Welcome to Automatos AI API

    This endpoint provides a comprehensive overview of all available API endpoints,
    documentation links, and system information to help developers get started quickly.
    """
    return {**_ROOT_OVERVIEW, "🕐 timestamp": datetime.utcnow().isoformat()}

# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    logger.error(f"Global exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )

if __name__ == "__main__":
    # Run the server
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=config.IS_DEVELOPMENT,
        log_level="info"
    )
