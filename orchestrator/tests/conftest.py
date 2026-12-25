"""Shared fixtures for plugin system tests."""
import gc
import os
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest


def _module_is_real(mod) -> bool:
    """True iff ``mod`` is a genuinely-loaded module/package, not a test stub.

    Realness is decided by the filesystem, not by ``__spec__`` presence:
      * a real module/regular package has ``__file__`` pointing at a file that
        EXISTS on disk;
      * a real namespace package has a ``__spec__`` carrying
        ``submodule_search_locations``.
    Everything else — bare ``ModuleType`` stubs, ``module_from_spec`` stubs with
    ``origin=None``, and (critically) path-bearing stubs that set
    ``__path__=[realdir]`` but no ``__file__`` (these import as
    "(unknown location)") — is a stub. A ``__spec__``- or ``__path__``-only
    check misses the last shape, which is the PR #434 CI failure.
    """
    f = getattr(mod, "__file__", None)
    if f and os.path.exists(f):
        return True
    spec = getattr(mod, "__spec__", None)
    if spec is not None and getattr(spec, "submodule_search_locations", None):
        return True
    return False


# The real app chain that the heavy test_prd143_* modules import at COLLECTION
# time. Preloaded once while sys.modules is still clean (pytest_configure, below)
# and snapshotted, so those modules resolve from a real cache instead of
# cold-re-importing against a sys.modules already polluted by sibling stubs.
_PRELOAD_TARGETS = (
    "modules.tools.discovery.platform_executor",
    "modules.tools.discovery.action_registry",
    "modules.tools.discovery.platform_actions",
    "modules.tools.tool_router",
    "modules.tools.execution.telemetry",
    "consumers.chatbot.service",
    "core.auth.super_admin",
)
_REAL_APP_SNAPSHOT: dict = {}


def _restore_real_app_modules() -> None:
    """Put the preloaded real modules back over any stub a sibling left.

    Only entries that are currently MISSING or a stub are overwritten — a real
    module already in place (even a different instance) is left untouched, so
    this cannot disturb a test that legitimately holds the real module. No
    package is re-imported, so the cold-import collision the purge approach hit
    ("cannot import name 'tools' from 'modules'") cannot occur.
    """
    for _name, _real in _REAL_APP_SNAPSHOT.items():
        _cur = sys.modules.get(_name)
        if _cur is _real:
            continue
        if not _module_is_real(_cur):
            sys.modules[_name] = _real

# Ensure orchestrator package is importable
_orchestrator_root = str(Path(__file__).resolve().parent.parent)
if _orchestrator_root not in sys.path:
    sys.path.insert(0, _orchestrator_root)


@pytest.fixture(autouse=True)
def _no_setting_left_on_the_object():
    """``monkeypatch.setattr(config, NAME, value)`` is undone by setting the class's value on the object, and that
    copy hides the class: a later test that patches ``type(config)`` changes nothing. Such copies go before each
    test, so it does not matter which tests share a shard. Only a module already imported, as below."""
    settings, absent = getattr(sys.modules.get("config"), "config", None), object()
    if type(settings).__name__ == "Config":  # not a test's stand-in
        for name, value in list(vars(settings).items()):
            if value is getattr(type(settings), name, absent):
                delattr(settings, name)
    yield


@pytest.fixture(autouse=True)
def _reset_composio_deny_list_cache():
    """PRD-251 S0.6: the Composio deny list is cached per process
    (core/composio/deny_list.py), and so is the Socials post gate's list of
    posting actions (S3.5, core/composio/post_gate.py), so no test may inherit
    another test's list. Resets only a module that is already imported:
    importing it here would disturb the tests that stub packages in sys.modules."""
    def _reset():
        for name in ("core.composio.deny_list", "core.composio.post_gate"):
            reset = getattr(sys.modules.get(name), "reset_cache", None)
            if callable(reset):
                reset()

    _reset()
    yield
    _reset()


@pytest.fixture(autouse=True)
def _reset_composio_lookup_cache():
    """F105: Composio lookups are answered from memory for minutes
    (core/composio/lookup_cache.py), so no test may inherit another test's
    answers. Like the deny list above, only a module already imported."""
    def _reset():
        forget_all = getattr(sys.modules.get("core.composio.lookup_cache"), "forget_all", None)
        if callable(forget_all):
            forget_all()

    _reset()
    yield
    _reset()


@pytest.fixture(autouse=True)
def _reset_theme_boot_files():
    """A theme package's checked boot files are kept in memory by digest and storage
    prefix (services/themes/serve.py boot_files), and many tests store different bytes
    under one package's digest, so no test may boot from another test's kept files.
    Like the caches above, only a module already imported."""
    def _reset():
        forget = getattr(sys.modules.get("services.themes.serve"), "forget_boot_files", None)
        if callable(forget):
            forget()

    _reset()
    yield
    _reset()


@pytest.fixture(autouse=True)
def _reset_stored_prompt_cache():
    """PRD-294: a stored prompt's live text is kept in memory for seconds
    (core/services/prompt_registry.py), so no test may send another test's saved
    text. Like the caches above, only a module already imported."""
    def _reset():
        registry = getattr(sys.modules.get("core.services.prompt_registry"), "prompt_registry", None)
        clear = getattr(registry, "clear_cache", None)
        if callable(clear):
            clear()

    _reset()
    yield
    _reset()


@pytest.fixture(autouse=True)
def _reset_setting_values():
    """PRD-293: an install-wide setting's stored row is kept in memory for seconds
    (core/settings_register/resolver.py), so no test may read another test's row.
    Like the caches above, only a module already imported."""
    def _reset():
        forget = getattr(sys.modules.get("core.settings_register.resolver"), "forget", None)
        if callable(forget):
            forget()

    _reset()
    yield
    _reset()


@pytest.fixture(autouse=True)
def _generation_guard_reads_clean(request, monkeypatch):
    """PRD-264 ART5-1: every image, video and voice path asks the generation guard
    (core/generation_guard.py) before it calls a provider, and the guard's read is a
    model call. Outside the tests that check the guard itself (marked
    ``real_generation_guard``), the read answers clean, so a test of a generation path
    tests that path. The read is switched on in every test (it ships off until after Web
    Summit, GENERATION_GUARD_READ_ENABLED), so the guard as built stays proven; the tests of
    the switch turn it off. A test that stubs packages in sys.modules so the guard can't be
    imported never reaches a generation path: it is left alone."""
    if request.node.get_closest_marker("real_generation_guard") is not None:
        yield
        return
    try:
        import core.generation_guard as guard
    except Exception:
        yield
        return

    async def clean(_request, _workspace_id):
        return {"sexual": False, "minor": False, "real_person": False}

    monkeypatch.setattr(guard, "read_answers", clean)
    monkeypatch.setattr(guard.config, "GENERATION_GUARD_READ_ENABLED", True, raising=False)
    yield


@pytest.fixture(autouse=True)
def _repair_stubbed_package_bindings():
    """Repair parent->child module attribute bindings that sibling tests broke.

    Many unit tests inject ``types.ModuleType`` stubs straight into
    ``sys.modules`` (for ``consumers``, ``consumers.chatbot``, ``modules``,
    ``modules.tools`` ...) to dodge a heavy package __init__ that pulls optional
    deps (asyncpg / pdfplumber / tiktoken). A real ``import a.b`` binds
    ``b`` as an attribute on package ``a``; a manual ``sys.modules['a.b'] = stub``
    does NOT. Worse, replacing ``sys.modules['a']`` with a bare stub drops every
    real child attribute it used to carry.

    pytest's ``monkeypatch.setattr("a.b.c.attr", ...)`` resolves its target by
    walking attributes from the top package (``getattr(a, 'b')`` ...). When a
    sibling has left ``a`` as a stub missing ``b``, that walk raises
    ``"'module' object at a.b has no attribute 'b'"`` in whatever test is
    collected after the leak — e.g. test_w1s9 patching
    ``modules.tools.discovery.platform_executor.PlatformActionExecutor`` trips on
    ``modules.tools``; an earlier sibling tripped on ``consumers.chatbot``.

    This autouse fixture re-binds every dotted ``sys.modules`` entry onto its
    parent package when the parent is missing that attribute. It is
    *fill-missing only* — it never overwrites an existing binding, so it cannot
    change a target a healthy test already resolves — and is idempotent / a
    no-op once the real packages are loaded. A failed repair must never break
    collection, so setattr errors are swallowed.
    """
    for name, mod in list(sys.modules.items()):
        if mod is None or "." not in name:
            continue
        parent_name, _, child_attr = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is not None and not hasattr(parent, child_attr):
            try:
                setattr(parent, child_attr, mod)
            except Exception:
                pass
    yield


def _settings_are_the_class_s_again():
    """A setting is an attribute of the Config class. When a test patches one on the ``config`` object, pytest 9.0
    puts the old value back on the object itself. That copy then hides the class, so a later test that patches the
    class changes nothing. Only such copies go: a value that is the class's own."""
    settings = getattr(sys.modules.get("config"), "config", None)
    of_the_class = vars(type(settings))
    for name in [name for name, value in getattr(settings, "__dict__", {}).items() if of_the_class.get(name) is value]:
        delattr(settings, name)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    """F105: best-effort writes a test handed to their threads finish BEFORE its
    fixtures tear down. A usage row booked on the event loop (``UsageTracker.track``
    is ``off_loop``) lands after the call returns; drained only after the fixtures
    (the autouse fixture this replaces ran last), it could land between a real-DB
    sweep's ``DELETE FROM llm_usage`` and its ``DELETE FROM workspaces`` and fail
    that teardown on the FK (test_prd234_s1a_cli_hosts_realdb, refresh 4). A late
    write also never lands in the next test's fakes."""
    best_effort = sys.modules.get("core.best_effort")
    if best_effort is not None and hasattr(best_effort, "drain"):
        best_effort.drain(timeout=5)
    try:
        return (yield)
    finally:
        _settings_are_the_class_s_again()  # once every patch of the test is undone


def pytest_collectstart(collector):
    """Collection-time stub purge for heavy-import test modules.

    The autouse ``_repair_stubbed_package_bindings`` fixture above runs at
    TEST-SETUP time and is fill-missing only — too late and too gentle for a
    module whose *top level* imports the real ``modules.*`` / ``consumers.*``
    app packages at COLLECTION time (e.g. ``test_prd143_boundary_sweep``
    imports ``modules.tools.discovery.platform_executor`` at import). By the
    time such a module is collected, earlier siblings have injected
    non-file-backed ``ModuleType`` stubs (e.g.
    ``test_platform_actions_section_graph`` stubs
    ``modules.tools.discovery.*`` at module level), so the real import resolves
    against a stub and dies at collection — pytest then aborts the WHOLE run
    ("Interrupted: 1 error during collection"). The stubs come in two shapes:
    bare (``__spec__ is None``) AND spec'd-but-pathless ("unknown location"),
    so a ``__spec__``-based guard misses half of them — gate on file-backing.
    Linux collection order makes the stubs live here; macOS order hides it,
    which is why this passed locally and failed only on CI (PR #434).

    Right before one of these modules collects, restore the preloaded real app
    modules over any sibling's stub (see ``_restore_real_app_modules``), so the
    module's collection-time imports resolve to the real, fully-initialised
    packages instead of a stub ("(unknown location)") or a doomed cold re-import
    ("cannot import name 'tools' from 'modules'").
    """
    name = getattr(collector, "name", "")
    if not name.startswith("test_prd143"):
        return
    _restore_real_app_modules()


LONGEST_VALUE_IN_A_NAME = 1_000


def pytest_make_parametrize_id(config, val, argname):
    """A test given a long text is named by the text's size. The name is printed, and one of 7 MB stopped
    GitHub's runner: the shard ran into its time limit and left no log."""
    if isinstance(val, (str, bytes)) and len(val) > LONGEST_VALUE_IN_A_NAME:
        return f"{argname}-of-{len(val)}"
    return None


def pytest_configure(config):
    """Preload the real app chain while sys.modules is still clean.

    Runs once, before any test module is collected (so before sibling tests
    inject their ``modules.*`` / ``consumers.*`` stubs). Importing the chain now
    populates sys.modules with the real, fully-initialised packages and lets us
    snapshot them; ``pytest_collectstart`` then restores that snapshot in front
    of the heavy ``test_prd143_*`` modules. Best-effort: a preload failure (e.g.
    an optional dep missing in a lean dev venv) just leaves the snapshot partial
    — never breaks the run.
    """
    import importlib
    for _tgt in _PRELOAD_TARGETS:
        try:
            importlib.import_module(_tgt)
        except Exception:
            pass
    for _name, _mod in list(sys.modules.items()):
        if _name.split(".")[0] in ("modules", "consumers") and _module_is_real(_mod):
            _REAL_APP_SNAPSHOT[_name] = _mod


# ---- Timing ----

@pytest.fixture
def collector_paused():
    """For a test that times how long the event loop stands still.

    A full garbage collection stops every thread, for up to 0.7 s in a big shard, and
    where it lands depends on what else the shard collected, not on the code under
    test (#2156). Collect first, then pause the collector while the test runs."""
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


# ---- Database mock ----

@pytest.fixture
def mock_db():
    """Mock SQLAlchemy session with chainable query API."""
    db = MagicMock()
    # Make .query().join().filter().order_by().all() chainable
    q = MagicMock()
    q.join.return_value = q
    q.filter.return_value = q
    q.order_by.return_value = q
    q.all.return_value = []
    q.first.return_value = None
    q.delete.return_value = 0
    db.query.return_value = q
    return db


# ---- Plugin model mocks ----

@pytest.fixture
def sample_plugin():
    """A MarketplacePlugin-like object with realistic data."""
    plugin = MagicMock()
    plugin.id = uuid4()
    plugin.slug = "email-automation"
    plugin.name = "Email Automation"
    plugin.version = "1.2.0"
    plugin.description = "Send and manage emails across providers"
    plugin.tags = ["email", "automation", "notification"]
    plugin.skills_count = 5
    plugin.commands_count = 3
    plugin.token_estimate = 1500
    plugin.s3_bucket = "automatos-marketplace"
    plugin.s3_path = "plugins/email-automation/1.2.0/"
    return plugin


@pytest.fixture
def sample_assignment(sample_plugin):
    """An AgentAssignedPlugin-like object."""
    aap = MagicMock()
    aap.agent_id = 42
    aap.plugin_id = sample_plugin.id
    aap.priority = 0
    aap.assigned_at = datetime(2025, 1, 15, 12, 0, 0)
    return aap


@pytest.fixture
def plugin_rows(sample_assignment, sample_plugin):
    """List of (assignment, plugin) tuples — single plugin."""
    return [(sample_assignment, sample_plugin)]


def _make_plugin(slug, name, description=None, tags=None, priority=0, **overrides):
    """Helper to create (assignment, plugin) tuples for multi-plugin tests."""
    plugin = MagicMock()
    plugin.id = uuid4()
    plugin.slug = slug
    plugin.name = name
    plugin.version = overrides.get("version", "1.0.0")
    plugin.description = description
    plugin.tags = tags
    plugin.skills_count = overrides.get("skills_count", 2)
    plugin.commands_count = overrides.get("commands_count", 1)
    plugin.token_estimate = overrides.get("token_estimate", 500)
    plugin.s3_bucket = "automatos-marketplace"
    plugin.s3_path = f"plugins/{slug}/1.0.0/"

    aap = MagicMock()
    aap.agent_id = overrides.get("agent_id", 42)
    aap.plugin_id = plugin.id
    aap.priority = priority
    aap.assigned_at = datetime(2025, 1, 15, 12, 0, 0)
    return aap, plugin


@pytest.fixture
def three_plugins():
    """Three plugins with different priorities and themes."""
    return [
        _make_plugin("db-manager", "Database Manager", "Query and manage databases", ["database", "sql"], priority=2),
        _make_plugin("email-sender", "Email Sender", "Send email notifications", ["email", "notification"], priority=0),
        _make_plugin("slack-bot", "Slack Bot", "Post messages to Slack channels", ["slack", "messaging"], priority=1),
    ]


# ---- Agent mock ----

@pytest.fixture
def mock_agent():
    """A realistic Agent-like mock."""
    agent = MagicMock()
    agent.id = 42
    agent.name = "Test Agent"
    agent.workspace_id = uuid4()
    agent.skills = []
    agent.assigned_plugins = []
    agent.model_config = {"model_id": "gpt-4", "temperature": 0.7}
    agent.description = "A test agent"
    agent.agent_type = "code_architect"
    agent.status = "active"
    agent.configuration = {}
    agent.tags = ["test"]
    agent.created_at = datetime(2025, 1, 1)
    agent.updated_at = datetime(2025, 1, 2)
    agent.created_by = "user_123"
    agent.performance_metrics = {}
    agent.use_custom_persona = False
    agent.custom_persona_prompt = None
    agent.persona_id = None
    return agent


# ---- Playbook mocks ----

@pytest.fixture
def mock_playbook():
    """A WorkflowTemplate (Playbook)-like mock with cron schedule_config."""
    playbook = MagicMock()
    playbook.id = 42
    playbook.template_id = "test-cron-playbook"
    playbook.name = "Test Cron Playbook"
    playbook.workspace_id = uuid4()
    playbook.steps = [
        {"step_id": "s1", "order": 1, "agent_id": 101, "prompt_template": "Do the thing"},
    ]
    playbook.schedule_config = {
        "type": "cron",
        "cron_expression": "0 9 * * *",
    }
    playbook.owner_type = "workspace"
    playbook.is_system = False
    return playbook


@pytest.fixture
def mock_playbook_manual():
    """A WorkflowTemplate (Playbook)-like mock with manual schedule (no cron)."""
    playbook = MagicMock()
    playbook.id = 99
    playbook.template_id = "test-manual-playbook"
    playbook.name = "Test Manual Playbook"
    playbook.workspace_id = uuid4()
    playbook.steps = [
        {"step_id": "s1", "order": 1, "agent_id": 101, "prompt_template": "Manual task"},
    ]
    playbook.schedule_config = {
        "type": "manual",
    }
    playbook.owner_type = "workspace"
    playbook.is_system = False
    return playbook


# ---- Request context mock ----

@pytest.fixture
def mock_ctx(mock_agent):
    """A RequestContext-like mock matching the agent's workspace."""
    ctx = MagicMock()
    ctx.workspace_id = mock_agent.workspace_id
    ctx.user = MagicMock()
    ctx.user.id = "user_123"
    ctx.auth_type = "clerk"
    return ctx


# ---- Real-DB teardown guard: leaked sessions + bounded sweep locks ----
#
# Anatomy of the silent-hang class this kills (first hit: a 30-minute CI hang,
# fixed for one file in 2b86dfeda): a test that dies mid-transaction (e.g. an
# ImportError between flush and commit) abandons its session; pytest pins the
# failed frames -- and with them the session and its uncommitted row locks --
# via ``sys.last_traceback``. pytest-timeout cancels its per-item timer on any
# failure (pytest_exception_interact), so when a later fixture teardown's
# DELETE sweep blocks on the leaked lock, nothing kills the wait: the lane
# hangs silently to the job cap.
#
# ``new_session`` below is the shared cure: it REMEMBERS every session it
# hands out, and ``new_session.sweep()`` rolls them all back before returning
# a fresh session whose transaction carries a bounded lock_timeout -- so a
# future leak fails LOUDLY in seconds instead of hanging the lane.

TEARDOWN_LOCK_TIMEOUT = "5s"


def _release_sessions(sessions) -> None:
    """Roll back + close every recorded session. Never raises: a teardown
    must always reach its DELETE sweep."""
    for leaked in list(sessions):
        try:
            leaked.rollback()
            leaked.close()
        except Exception:  # noqa: BLE001
            pass


@pytest.fixture
def new_session(engine):
    """Tracking session factory shared by the real-DB test files.

    Each file keeps its own module-scoped ``engine`` fixture (schema probes
    and skip messages differ per suite); pytest resolves it per-module.

    * ``new_session()`` -- an independent, committing session
      (``expire_on_commit=False``), recorded so teardown can reclaim it.
    * ``new_session.sweep()`` -- for fixture teardowns that DELETE-sweep
      rows: rolls back + closes every session this factory issued (releasing
      locks a failed test left behind), then returns a fresh session whose
      transaction runs under ``SET LOCAL lock_timeout`` so any residual
      blocker raises instead of hanging. Keep the sweep to a single commit;
      ``SET LOCAL`` lasts only until the first COMMIT/ROLLBACK.

    SQLAlchemy is imported lazily so pure-stdlib collection stays possible
    (see the root conftest).
    """
    from sqlalchemy import text
    from sqlalchemy.orm import sessionmaker

    maker = sessionmaker(bind=engine, expire_on_commit=False)
    created = []

    def factory(**kwargs):
        s = maker(**kwargs)
        created.append(s)
        return s

    def sweep():
        _release_sessions(created)
        s = factory()
        s.execute(text(f"SET LOCAL lock_timeout = '{TEARDOWN_LOCK_TIMEOUT}'"))
        return s

    factory.created = created
    factory.sweep = sweep

    yield factory

    # Files with no sweep of their own must still not pin row locks for the
    # rest of the run -- a leak here would hang a LATER module's sweep.
    _release_sessions(created)


@pytest.fixture
def edition_confirmed(monkeypatch):
    """This process's edition check has passed, as on an install whose boot ran it (#1660).

    A test app has no lifespan, so its check never ran, and a check that never ran refuses device
    tokens and the pairing routes until a request runs it on the real database. Tests of those
    routes that are not about the check say it passed with this fixture.
    """
    from services.mobile import edition_change

    monkeypatch.setattr(edition_change, "_status", edition_change.CONFIRMED)
