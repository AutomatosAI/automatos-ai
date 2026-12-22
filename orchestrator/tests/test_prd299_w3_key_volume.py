"""PRD-299 Wave 3 (US-301): a server key on the workspace's volume.

The owner's decision: all eight volume actions are offered, and every call a key makes waits for a person's
approval before it runs, the three reads included. Through POST /api/v1/mcp with real keys, the workspace
worker stood in for at ``core/workspace_client``'s seam (its HTTP client, so the client's own code runs), and
the approval route's own function for the person's yes. For each of the eight:

- the call waits: it answers ``waiting_on_a_person``, exactly one approval row is committed, and nothing
  reached the worker (no file read, written, listed, searched, run, drawn or published, no Deliverable);
- the action's own scope is needed: a key holding every other volume scope is refused and reaches nothing;
- a call the key's rule refuses (``workspace_key_rules``) answers with the rule's sentence and makes no approval;
- granted, the call reaches the worker once, in the key's own workspace, with exactly the approved parameters;
  a file it writes or a picture it draws is a Deliverable whose source is the key; and the same call again
  waits again;
- the card names what the call does.

And, without the database: the rule's other refusals (a web address goes through core's outbound address
check, whose name lookup is stood in for at its resolver seam, ``web_access._getaddrinfo``: no test here
reaches the network); a room's turn reaches no volume tool; a widget's turn and an agent's run the file tools
as before, through no gate; a key's search drops matches in files the worker keeps to itself; a key's granted
run never gives its yes back, while every other turn's does as before.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import socket
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import httpx
import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.execution import workspace_key_rules as rules
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, \
    tool_json, tool_text

WORKER = "http://worker.prd299.test"
TABLES = ("approval_grants", "deliverables", "tool_execution_logs", "sdk_api_keys")
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + bytes(16)
A_KEY = "sdk:00000000-0000-4000-8000-000000000301"
FILES_READ, FILES_WRITE = "workspace_files:read", "workspace_files:write"
EXEC_WRITE, GIT_WRITE, RENDER_WRITE = "workspace_exec:write", "workspace_git:write", "workspace_render:write"
VOLUME_SCOPES = (FILES_READ, FILES_WRITE, EXEC_WRITE, GIT_WRITE, RENDER_WRITE)
READ_FILE, LIST_DIR, GREP, WRITE_FILE = ("workspace_read_file", "workspace_list_dir", "workspace_grep",
                                         "workspace_write_file")
PUBLIC_URL, EXEC, GIT, HTML_TO_PNG = ("workspace_get_public_url", "workspace_exec", "workspace_git",
                                      "workspace_html_to_png")
VIEWPORT = {"w": 1080, "h": 1350}
RENDER_READY = "[data-render-ready='true']"
PLAN = "# Plan"
# What the stand-in resolver answers for a name; a name not here is not found. An address is its own answer.
NAMES = {"github.com": "140.82.112.3", "example.com": "93.184.216.34", "localhost": "127.0.0.1",
         "orchestrator": "172.18.0.5", "gitea": "172.18.0.9", "intranet.example.com": "10.1.2.3"}

# action -> (its scope, a call of it, the worker request the call makes: method, endpoint, query, body)
CALLS = {
    READ_FILE: (FILES_READ, {"path": "notes/plan.md"}, ("GET", "/files/content", {"path": "notes/plan.md"}, None)),
    LIST_DIR: (FILES_READ, {"path": "notes"}, ("GET", "/files", {"path": "notes"}, None)),
    GREP: (FILES_READ, {"pattern": "launch", "path": "notes"},
           ("GET", "/files/grep", {"pattern": "launch", "path": "notes", "max_results": "50"}, None)),
    WRITE_FILE: (FILES_WRITE, {"path": "notes/plan.md", "content": "# Plan"},
                 ("POST", "/files/write", {}, {"path": "notes/plan.md", "content": "# Plan"})),
    PUBLIC_URL: (FILES_WRITE, {"path": "renders/card.png"},
                 ("GET", "/files/download", {"path": "renders/card.png"}, None)),
    EXEC: (EXEC_WRITE, {"command": "pytest tests", "cwd": "repos/app"},
           ("POST", "/exec", {}, {"command": "pytest tests", "timeout": 120, "cwd": "repos/app"})),
    GIT: (GIT_WRITE, {"operation": "status", "cwd": "repos/app"},
          ("POST", "/git", {}, {"operation": "status", "cwd": "repos/app"})),
    HTML_TO_PNG: (RENDER_WRITE, {"url": "pages/card.html", "viewport": VIEWPORT, "output_path": "renders/card.png"},
                  ("POST", "/html-to-png", {}, {"url": "file:///workspaces/{ws}/pages/card.html", "viewport": VIEWPORT,
                                               "output_path": "renders/card.png", "wait_for": RENDER_READY,
                                               "full_page": False})),
}
ACTIONS = sorted(CALLS)
# What the worker answers each endpoint.
ANSWERS = {
    "/files/content": {"path": "notes/plan.md", "content": "the plan", "size": 8},
    "/files": {"path": "notes", "entries": [{"name": "plan.md", "type": "file", "size": 8}], "truncated": False},
    "/files/grep": {"matches": [{"file": "./plan.md", "line": 1, "content": "launch"}], "total": 1,
                    "truncated": False},
    "/files/write": {"path": "notes/plan.md", "size": 6},
    "/exec": {"exit_code": 0, "stdout": "1 passed", "stderr": "", "duration_ms": 5},
    "/git": {"exit_code": 0, "stdout": "clean", "stderr": ""},
    "/html-to-png": {"success": True, "file_path": "renders/card.png", "file_size_bytes": 2048},
}
# action -> what its card says it does
CARDS = {
    READ_FILE: "read the file 'notes/plan.md'",
    LIST_DIR: "list the folder 'notes'",
    GREP: "search for 'launch' under 'notes', up to 50 matches",
    WRITE_FILE: (f"write the file 'notes/plan.md' (6 bytes, 6 characters, SHA-256 "
                 f"{hashlib.sha256(PLAN.encode()).hexdigest()}; a file already there is replaced), the whole text "
                 f"'{PLAN}'"),
    PUBLIC_URL: "on 'renders/card.png', published at",
    EXEC: "run the command 'pytest tests' in 'repos/app', stopped after 120 seconds",
    GIT: "git 'status' with no arguments in 'repos/app'",
    HTML_TO_PNG: "draw the workspace page 'pages/card.html' at 1080x1350 pixels, saved as 'renders/card.png'",
}
# action -> a call its rule refuses, and the sentence
REFUSED = {
    READ_FILE: ({"path": "../elsewhere/plan.md"}, rules.CLIMBS_OUT.format(name="path")),
    LIST_DIR: ({"path": "/etc"}, rules.NOT_RELATIVE.format(name="path")),
    GREP: ({"pattern": "BEGIN", "path": ".ssh"}, rules.HIDDEN.format(name="path")),
    WRITE_FILE: ({"path": ".gitconfig", "content": "[user]"}, rules.HIDDEN.format(name="path")),
    PUBLIC_URL: ({"path": "notes/plan.md"}, rules.NOT_AN_IMAGE),
    EXEC: ({"command": "cat /etc/hostname"}, rules.COMMAND_PATHS.format(name="command")),
    GIT: ({"operation": "log", "args": "--oneline; cat notes/plan.md"}, rules.GIT_ONE_COMMAND),
    HTML_TO_PNG: ({"url": "http://169.254.169.254/latest", "viewport": VIEWPORT, "output_path": "renders/x.png"},
                  rules.LOCAL_ADDRESS.format(name="url")),
}


def _resolve(host, port, proto=None):
    """The name lookup core's outbound check makes, stood in for: no network is reached."""
    try:
        address = socket.inet_ntoa(socket.inet_aton(host))  # every IPv4 form an address can take
    except OSError:
        address = host.strip("[]") if ":" in host else NAMES.get(host)
    if address is None:
        raise socket.gaierror(f"{host} is not known here")
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    return [(family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (address, port))]


@pytest.fixture(autouse=True)
def no_lookups(monkeypatch):
    monkeypatch.setattr("core.security.web_access._getaddrinfo", _resolve)


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _worker_stand_in(monkeypatch, calls):
    """The workspace worker, at the client's seam: each request is recorded and answered as the worker would."""
    from config import config

    def answer(request):
        parts = request.url.path.split("/")
        endpoint = "/" + "/".join(parts[3:])
        body = json.loads(request.content) if request.content else None
        calls.append((request.method, parts[2], endpoint, dict(request.url.params), body))
        if endpoint == "/files/download":
            return httpx.Response(200, content=PNG_BYTES, headers={"content-type": "image/png"})
        return httpx.Response(200, json=ANSWERS[endpoint])

    monkeypatch.setattr(config, "WORKER_INTERNAL_URL", WORKER)
    monkeypatch.setattr("core.workspace_client._get_client",
                        lambda: httpx.AsyncClient(transport=httpx.MockTransport(answer)))


@pytest.fixture
def volume(new_session, monkeypatch):
    import api.approval_grants as ag

    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    monkeypatch.setattr("core.security.rate_limiter._get_redis", lambda: None)
    monkeypatch.setattr("services.click_memory.remember_the_click", AsyncMock(return_value=None))
    monkeypatch.setattr(ag, "_audit", lambda *a, **k: None)
    monkeypatch.setattr("modules.tools.execution.unified_executor.fire_telemetry", lambda **kw: None)
    calls = []
    _worker_stand_in(monkeypatch, calls)
    published = AsyncMock(return_value="img-299")
    monkeypatch.setattr("core.services.image_store.get_image_store", lambda: NS(save_image=published))
    ws = make_workspace(new_session, "prd299-volume")
    yield NS(ws=ws, client=route_client(monkeypatch), new_session=new_session, calls=calls, published=published)
    drop_workspace(new_session, ws, TABLES)


def _key(volume, *scopes):
    key = mint_server_key(volume.new_session, volume.ws, ("mcp:connect", *scopes))
    return NS(token=key["key"], principal=f"sdk:{key['id']}")


def _run(volume, key, action, params):
    return call_tool(volume.client, key.token, "run_action", {"action": action, "params": params})


def _scalar(volume, sql):
    s = volume.new_session()
    try:
        return s.execute(text(sql), {"w": volume.ws}).scalar()
    finally:
        s.close()


def _grants(volume):
    return _scalar(volume, "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)")


def _deliverables(volume):
    s = volume.new_session()
    try:
        return [tuple(row) for row in s.execute(text(
            "SELECT source_type, source_id, agent_id FROM deliverables WHERE workspace_id = CAST(:w AS uuid)"),
            {"w": volume.ws})]
    finally:
        s.close()


def _grant(volume, grant_id):
    from core.models.approval_grants import ApprovalGrant

    s = volume.new_session()
    try:
        return s.get(ApprovalGrant, grant_id)
    finally:
        s.close()


def _grant_it(volume, grant_id):
    import api.approval_grants as ag

    ctx = NS(workspace_id=UUID(volume.ws), user=NS(id=7, clerk_user_id=None, email="owner@volume.test"))
    s = volume.new_session()
    try:
        return asyncio.run(ag.grant_approval(grant_id, ctx=ctx, db=s))
    finally:
        s.close()


def _waits(volume, key, action, params):
    """The call answers waiting on a person; its approval id."""
    reply = _run(volume, key, action, params)
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", action)
    return answer["approval_id"]


def _the_worker_call(volume, action):
    method, endpoint, query, body = CALLS[action][2]
    if isinstance(body, dict) and isinstance(body.get("url"), str):
        body = {**body, "url": body["url"].format(ws=volume.ws)}
    return (method, volume.ws, endpoint, query, body)


# ── through the route ───────────────────────────────────────────────────────

@pytest.mark.parametrize("action", ACTIONS)
def test_a_keys_call_waits_and_nothing_reaches_the_worker(volume, action):
    scope, params, _request = CALLS[action]
    _waits(volume, _key(volume, scope), action, params)
    assert _grants(volume) == 1  # committed, for a read too
    assert volume.calls == [] and _deliverables(volume) == []
    volume.published.assert_not_awaited()


@pytest.mark.parametrize("action", ACTIONS)
def test_the_actions_own_scope_is_needed(volume, action):
    scope, params, _request = CALLS[action]
    others = _key(volume, *(s for s in VOLUME_SCOPES if s != scope))
    reply = _run(volume, others, action, params)
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
    assert _grants(volume) == 0 and volume.calls == []


@pytest.mark.parametrize("action", ACTIONS)
def test_a_call_the_keys_rule_refuses_makes_no_approval(volume, action):
    params, said = REFUSED[action]
    reply = _run(volume, _key(volume, CALLS[action][0]), action, params)
    assert (reply["isError"], tool_text(reply)) == (True, said)
    assert _grants(volume) == 0 and volume.calls == []


@pytest.mark.parametrize("action", ACTIONS)
def test_the_card_names_what_the_call_does(volume, action):
    scope, params, _request = CALLS[action]
    key = _key(volume, scope)
    grant = _grant(volume, _waits(volume, key, action, params))
    assert CARDS[action] in grant.reason, grant.reason
    assert grant.details["asked_by"]["key"] == key.principal and grant.details["params"] == params


def test_a_long_written_files_card_shows_its_start_its_end_its_hash_and_says_the_middle_is_not_shown(volume):
    from modules.tools.execution.workspace_key_cards import CONTENT_SHOWN_CHARS

    head, middle, tail = "a" * CONTENT_SHOWN_CHARS, "m" * 100, "z" * CONTENT_SHOWN_CHARS
    content = head + middle + tail
    grant = _grant(volume, _waits(volume, _key(volume, FILES_WRITE), WRITE_FILE,
                                  {"path": "notes/long.md", "content": content}))
    digest = hashlib.sha256(content.encode()).hexdigest()
    assert f"({len(content):,} bytes, {len(content):,} characters, SHA-256 {digest};" in grant.reason
    assert (f"beginning {head!r} and ending {tail!r}; the {len(middle):,} characters between them are not shown"
            in grant.reason)
    assert "m" * len(middle) not in grant.reason


@pytest.mark.parametrize("action", ACTIONS)
def test_granted_the_call_reaches_the_worker_once_with_the_approved_parameters(volume, action):
    scope, params, _request = CALLS[action]
    key = _key(volume, scope)
    approval_id = _waits(volume, key, action, params)
    _grant_it(volume, approval_id)
    assert volume.calls == [_the_worker_call(volume, action)]
    grant = _grant(volume, approval_id)
    assert (grant.status, grant.revoked_by) == ("revoked", "system:consumed")  # one yes, one run
    assert grant.details["executed_result"]["success"] is True
    again = _waits(volume, key, action, params)  # the same call again waits again
    assert again != approval_id and _grants(volume) == 2 and len(volume.calls) == 1


# A file that is a Deliverable by its type. A markdown file is a report by its extension, and a report is kept by
# the reports service, never registered as a Deliverable (``services.deliverable_service.register``), for any writer.
A_DOCUMENT = {"path": "notes/plan.txt", "content": "The plan"}


@pytest.mark.parametrize("action,params", [(WRITE_FILE, A_DOCUMENT), (HTML_TO_PNG, CALLS[HTML_TO_PNG][1])])
def test_a_file_the_key_writes_or_draws_is_a_deliverable_made_by_the_key(volume, action, params):
    key = _key(volume, CALLS[action][0])
    _grant_it(volume, _waits(volume, key, action, params))
    assert _deliverables(volume) == [("api_key", key.principal, None)]


def test_a_granted_public_link_is_published_once(volume):
    key = _key(volume, FILES_WRITE)
    _grant_it(volume, _waits(volume, key, PUBLIC_URL, CALLS[PUBLIC_URL][1]))
    volume.published.assert_awaited_once()
    assert volume.published.await_args.kwargs["workspace_id"] == volume.ws


# ── the rule, without the database ──────────────────────────────────────────

WS = str(uuid4())
RULE_REFUSALS = [
    (READ_FILE, {}, rules.REQUIRED.format(name="path")),
    (READ_FILE, {"path": 7}, rules.NOT_TEXT.format(name="path")),
    (READ_FILE, {"path": "a/" * rules.MAX_PATH_CHARS}, rules.TOO_LONG.format(name="path", limit=rules.MAX_PATH_CHARS)),
    (READ_FILE, {"path": "~/notes.md"}, rules.NOT_RELATIVE.format(name="path")),
    (READ_FILE, {"path": "C:/notes.md"}, rules.NOT_RELATIVE.format(name="path")),
    (READ_FILE, {"path": "notes/.task_env_42"}, rules.HIDDEN.format(name="path")),
    (LIST_DIR, {"path": "notes/../../other"}, rules.CLIMBS_OUT.format(name="path")),
    (GREP, {"pattern": " "}, rules.REQUIRED.format(name="pattern")),
    (GREP, {"pattern": "a\nb"}, rules.ONE_LINE.format(name="pattern")),
    (GREP, {"pattern": "a", "max_results": 500}, rules.WHOLE_NUMBER.format(name="max_results", low=1, high=200)),
    (GREP, {"pattern": "a", "max_results": True}, rules.WHOLE_NUMBER.format(name="max_results", low=1, high=200)),
    (WRITE_FILE, {"path": "notes/a.md"}, rules.REQUIRED.format(name="content")),
    (WRITE_FILE, {"path": "notes/a.md", "content": "x" * rules.WORKER_BODY_LIMIT_BYTES},
     rules.TOO_LARGE.format(limit=rules.WORKER_BODY_LIMIT_BYTES)),
    (EXEC, {"command": "x" * (rules.MAX_COMMAND_CHARS + 1)},
     rules.TOO_LONG.format(name="command", limit=rules.MAX_COMMAND_CHARS)),
    (EXEC, {"command": "ls `pwd`"}, rules.ONE_LINE.format(name="command")),
    (EXEC, {"command": "cat $(echo notes)"}, rules.SHELL_EXPANSION),
    (EXEC, {"command": "curl file:///etc/hostname"}, rules.NO_FILE_ADDRESSES.format(name="command")),
    (EXEC, {"command": "cat ../other/notes.md"}, rules.CLIMBS_OUT.format(name="command")),
    (EXEC, {"command": "cat .ssh/id_ed25519"}, rules.HIDDEN.format(name="command")),
    (EXEC, {"command": "pytest", "cwd": "/srv"}, rules.NOT_RELATIVE.format(name="cwd")),
    (EXEC, {"command": "pytest", "timeout": 900}, rules.WHOLE_NUMBER.format(name="timeout", low=1, high=300)),
    (GIT, {"operation": "rebase"}, rules.GIT_OPERATION.format(ops=", ".join(sorted(rules.GIT_OPERATIONS)))),
    (GIT, {"operation": "clone"}, rules.CLONE_ADDRESS),
    (GIT, {"operation": "clone", "args": "http://git.example.com/a.git"}, rules.CLONE_ADDRESS),
    (GIT, {"operation": "clone", "args": "https://user:pw@git.example.com/a.git"}, rules.CLONE_ADDRESS),
    (GIT, {"operation": "clone", "args": "https://gitea/a.git"}, rules.LOCAL_ADDRESS.format(name="args")),
    (GIT, {"operation": "clone", "args": "https://intranet.example.com/a.git"}, rules.LOCAL_ADDRESS.format(name="args")),
    (GIT, {"operation": "clone", "args": "https://unknown.example.org/a.git"}, rules.LOCAL_ADDRESS.format(name="args")),
    (GIT, {"operation": "diff", "args": "-- ../other"}, rules.CLIMBS_OUT.format(name="args")),
    (HTML_TO_PNG, {"url": "pages/card.md", "viewport": VIEWPORT, "output_path": "r.png"}, rules.NOT_A_PAGE),
    (HTML_TO_PNG, {"url": f"file:///workspaces/{uuid4()}/card.html", "viewport": VIEWPORT, "output_path": "r.png"},
     rules.NOT_THIS_WORKSPACE),
    (HTML_TO_PNG, {"url": f"file:///workspaces/{WS}/%2e%2e/x/card.html", "viewport": VIEWPORT, "output_path": "r.png"},
     rules.CLIMBS_OUT.format(name="url")),
    (HTML_TO_PNG, {"url": "http://localhost:8000/", "viewport": VIEWPORT, "output_path": "r.png"},
     rules.LOCAL_ADDRESS.format(name="url")),
    (HTML_TO_PNG, {"url": "http://orchestrator/api", "viewport": VIEWPORT, "output_path": "r.png"},
     rules.LOCAL_ADDRESS.format(name="url")),
    (HTML_TO_PNG, {"url": "http://127.1/", "viewport": VIEWPORT, "output_path": "r.png"},
     rules.LOCAL_ADDRESS.format(name="url")),
    (HTML_TO_PNG, {"url": "http://0x7f.1/", "viewport": VIEWPORT, "output_path": "r.png"},
     rules.LOCAL_ADDRESS.format(name="url")),
    (HTML_TO_PNG, {"url": "http://intranet.example.com/card.html", "viewport": VIEWPORT, "output_path": "r.png"},
     rules.LOCAL_ADDRESS.format(name="url")),
    (HTML_TO_PNG, {"url": "http://[::1]:3000/", "viewport": VIEWPORT, "output_path": "r.png"},
     rules.LOCAL_ADDRESS.format(name="url")),
    (HTML_TO_PNG, {"url": "ftp://example.com/a.html", "viewport": VIEWPORT, "output_path": "r.png"},
     rules.WEB_ADDRESS.format(name="url", schemes="http or https")),
    (HTML_TO_PNG, {"url": "pages/card.html", "viewport": {"w": 5000, "h": 10}, "output_path": "r.png"},
     rules.VIEWPORT.format(high=rules.MAX_VIEWPORT_PX)),
    (HTML_TO_PNG, {"url": "pages/card.html", "viewport": VIEWPORT, "output_path": "../r.png"},
     rules.CLIMBS_OUT.format(name="output_path")),
    (HTML_TO_PNG, {"url": "pages/card.html", "viewport": VIEWPORT, "output_path": "r.png", "full_page": "yes"},
     rules.TRUE_OR_FALSE.format(name="full_page")),
    (PUBLIC_URL, {"path": "/renders/card.png"}, rules.NOT_RELATIVE.format(name="path")),
]
RULE_PASSES = [
    (LIST_DIR, {}),
    (GREP, {"pattern": "def main", "include": "*.py", "max_results": 200}),
    (WRITE_FILE, {"path": "notes/empty.md", "content": ""}),
    (EXEC, {"command": "npm test && pytest -q tests/unit", "timeout": 300}),
    (GIT, {"operation": "commit", "args": '-m "Ship the plan"', "cwd": "repos/app"}),
    (GIT, {"operation": "clone", "args": "https://github.com/acme/site.git"}),
    (HTML_TO_PNG, {"url": f"file:///workspaces/{WS}/pages/card.html", "viewport": VIEWPORT, "output_path": "r"}),
    (HTML_TO_PNG, {"url": "https://example.com/card", "viewport": VIEWPORT, "output_path": "r.png",
                   "full_page": True}),
    (PUBLIC_URL, {"path": "renders/card.WEBP"}),
]


@pytest.mark.parametrize("action,params,said", RULE_REFUSALS)
def test_the_keys_rule_refuses_in_one_plain_sentence(action, params, said):
    assert asyncio.run(rules.key_rule(None, WS, action, params)) == {"success": False, "error": said}


@pytest.mark.parametrize("action,params", RULE_PASSES + [(a, CALLS[a][1]) for a in ACTIONS])
def test_the_keys_rule_lets_a_call_it_can_run_go_on_to_be_asked_about(action, params):
    assert asyncio.run(rules.key_rule(None, WS, action, params)) is None


@pytest.mark.parametrize("character", sorted(rules.SHELL_EXPANSION_CHARACTERS))
def test_a_command_holding_a_character_the_shell_expands_is_refused(character):
    said = rules.ONE_LINE.format(name="command") if character == "`" else rules.SHELL_EXPANSION
    refused = asyncio.run(rules.key_rule(None, WS, EXEC, {"command": f"cat notes/plan{character}md"}))
    assert refused == {"success": False, "error": said}


@pytest.mark.parametrize("option", rules.GIT_REFUSED_OPTIONS)
def test_git_arguments_passing_a_refused_option_are_refused(option):
    for args in (f"--oneline {option} value", f"{option}=value", f"{option}value"):
        refused = asyncio.run(rules.key_rule(None, WS, GIT, {"operation": "log", "args": args}))
        assert refused == {"success": False, "error": rules.GIT_OPTION}, args


def test_a_refused_git_option_is_read_as_the_shell_reads_it_through_quotes():
    for args in ("--upl''oad-pack=x", '"--output"=notes/x', "-\\c core.pager=less"):
        refused = asyncio.run(rules.key_rule(None, WS, GIT, {"operation": "fetch", "args": args}))
        assert refused == {"success": False, "error": rules.GIT_OPTION}, args


def test_an_address_check_that_fails_refuses_plainly(monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("resolver at 10.0.0.7 unreadable")

    monkeypatch.setattr(rules, "resolve_outbound_async", broken)
    params = {"url": "https://example.com/card", "viewport": VIEWPORT, "output_path": "r.png"}
    assert asyncio.run(rules.key_rule(None, WS, HTML_TO_PNG, params)) == {"success": False,
                                                                          "error": rules.RULE_UNREAD}


def test_a_read_the_install_serves_from_another_workspaces_folder_is_refused(monkeypatch):
    monkeypatch.setattr("core.local_projects_mount.projects_mount_workspace", lambda: str(uuid4()))
    said = rules.ELSEWHERE.format(name="path")
    assert asyncio.run(rules.key_rule(None, WS, READ_FILE, {"path": "projects/site/a.md"}))["error"] == said
    assert asyncio.run(rules.key_rule(None, WS, WRITE_FILE, {"path": "projects/site/a.md", "content": "a"})) is None


def test_a_rule_that_fails_refuses_and_parameters_that_are_no_object_are_refused(monkeypatch):
    def broken(*args):
        raise RuntimeError("worker at 10.0.0.7 unreadable")

    assert rules.refusal_of(WS, READ_FILE, ["notes"]) == rules.NOT_AN_OBJECT
    monkeypatch.setattr(rules, "_place", broken)
    assert rules.refusal_of(WS, READ_FILE, {"path": "notes/a.md"}) == rules.RULE_UNREAD


# ── the lane on every other turn ────────────────────────────────────────────

def _lane(tool, params, **context):
    from modules.tools.execution import exec_workspace

    return asyncio.run(exec_workspace.execute_gated_workspace_action(
        NS(db=None), tool, params, workspace_id=UUID(WS), agent_id=42, **context))


@pytest.fixture
def stand_in(monkeypatch):
    from modules.tools.execution import exec_workspace

    run = AsyncMock(return_value={"success": True, "ran": True})
    gates = MagicMock(return_value=None)
    monkeypatch.setattr(exec_workspace, "execute_workspace_action", run)
    return NS(run=run, gates=gates, exec_workspace=exec_workspace)


@pytest.mark.parametrize("action", ACTIONS)
def test_in_a_room_no_volume_tool_runs_even_on_a_keys_turn(stand_in, monkeypatch, action):
    from core.security.room_turn import RoomTurn, room_turn
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.room_reads import NOT_ON_THE_WORKSPACE

    monkeypatch.setattr(stand_in.exec_workspace, "clear_declared_gates", stand_in.gates)
    room = RoomTurn(room_id=str(uuid4()), workspace_id=WS, asker_id=9, agent_id=42)
    for surface in (None, SERVER_KEY):
        with turn_surface(surface, VOLUME_SCOPES, key=A_KEY), room_turn(room):
            answer = _lane(action, CALLS[action][1])
        assert (answer["success"], answer["error"]) == (False, NOT_ON_THE_WORKSPACE)
    stand_in.run.assert_not_called()
    stand_in.gates.assert_not_called()


@pytest.mark.parametrize("action", [a for a in ACTIONS if a != PUBLIC_URL])
def test_a_widgets_turn_and_an_agents_run_the_file_tools_through_no_gate(stand_in, action):
    """``NS(db=None)``: a gate would need the database, so these ran without touching it."""
    from core.security.surface import WIDGET, turn_surface

    context = {"mission_id": "m-1"}
    for surface in (WIDGET, None):
        with turn_surface(surface, (FILES_READ,)):
            assert _lane(action, CALLS[action][1], caller_context=context) == {"success": True, "ran": True}
    for call in stand_in.run.call_args_list:
        assert (call.kwargs["agent_id"], call.kwargs["caller_context"]) == (42, context)


def test_on_a_keys_turn_a_run_is_no_agents_and_its_source_is_the_key():
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.execution.workspace_key_turn import as_the_key_runs

    context = {"telemetry_source": "server_key"}
    with turn_surface(SERVER_KEY, (FILES_WRITE,), key=A_KEY):
        assert as_the_key_runs(0, context) == (None, {**context, "source_type": "api_key", "source_id": A_KEY})
    assert as_the_key_runs(42, context) == (42, context)


def test_a_keys_search_leaves_out_matches_in_files_the_worker_keeps_to_itself():
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.execution.workspace_key_turn import as_the_key_reads

    kept = {"file": "./notes/plan.md", "line": 1, "content": "launch"}
    found = {"matches": [kept, {"file": "./.ssh/id_ed25519", "line": 1, "content": "BEGIN"}], "total": 2}
    with turn_surface(SERVER_KEY, (FILES_READ,), key=A_KEY):
        assert as_the_key_reads(GREP, found) == {"matches": [kept], "total": 1}
        assert as_the_key_reads(READ_FILE, found) == found
    assert as_the_key_reads(GREP, found) == found


def test_on_a_keys_turn_parameters_that_are_no_object_are_refused_before_any_gate():
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.execution.workspace_key_turn import refused_before_the_gate

    with turn_surface(SERVER_KEY, (FILES_READ,), key=A_KEY):
        refused = asyncio.run(refused_before_the_gate(None, WS, READ_FILE, ["notes/plan.md"]))
    assert refused == {"success": False, "error": rules.NOT_AN_OBJECT, "tool": READ_FILE}
    assert asyncio.run(refused_before_the_gate(None, WS, READ_FILE, ["notes/plan.md"])) is None



# ── a person's yes after the run ────────────────────────────────────────────

FAILED_RUN = {"success": False, "exit_code": 3, "stderr": "boom", "error": "the command exited 3: boom"}


def _a_granted_run_that_failed(stand_in, monkeypatch, surface):
    """The lane after a person's yes (approval 9) to a command that ran and exited 3; the stand-in for
    ``tool_grants.give_back_unused``, to read what was given back."""
    from core.security.surface import turn_surface
    from modules.tools.discovery.platform_executor import Cleared
    from modules.tools.execution import tool_grants

    given_back = MagicMock(return_value=True)
    monkeypatch.setattr(tool_grants, "give_back_unused", given_back)
    monkeypatch.setattr(stand_in.exec_workspace, "clear_declared_gates",
                        MagicMock(return_value=Cleared(None, False, 9, False)))
    stand_in.run.return_value = FAILED_RUN
    with turn_surface(surface, (EXEC_WRITE,), key=A_KEY):
        answer = _lane(EXEC, {"command": "make deploy"})
    assert (answer["success"], answer["approved_via_grant_id"]) == (False, 9)
    return given_back


def test_a_keys_granted_run_never_gives_its_yes_back_whatever_it_answered(stand_in, monkeypatch):
    from core.security.surface import SERVER_KEY

    given_back = _a_granted_run_that_failed(stand_in, monkeypatch, SERVER_KEY)
    given_back.assert_not_called()


def test_every_other_turns_granted_run_that_did_nothing_gives_its_yes_back_as_before(stand_in, monkeypatch):
    given_back = _a_granted_run_that_failed(stand_in, monkeypatch, None)
    given_back.assert_called_once_with(None, 9, FAILED_RUN)
