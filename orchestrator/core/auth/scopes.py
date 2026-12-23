"""
Auth scope constants — single source of truth.

Centralises the permission-scope strings used to gate SDK API keys so the
key-minting allowlist (``api/api_keys.py``) and the board auth gate
(``core/auth/hybrid.py``) reference the *same* value rather than duplicated
string literals (honours the project's no-hardcoded-values rule).

Scope format is ``"<resource>:<action>"``, matching the existing convention in
``VALID_PERMISSIONS`` (e.g. ``"documents:read"``, ``"agents:execute"``).

``VALID_PERMISSIONS`` is the list of scopes a key can be given. It lives here so the key routes
(``api/api_keys.py`` imports it, and ``api/admin_products.py`` reads it through there) and the module host
(``services/module_host/manifest.py``, PRD-288 D15: a manifest lists only scopes core can give a
server key) read the same list; a service never imports an ``api`` module.
"""

from __future__ import annotations

from typing import List

# Board task read access for SDK keys (PRD-09 Slice 2 — read-only board).
TASKS_READ = "tasks:read"

# PRD-274 Wave 1: a product's server key may file a ticket (POST /api/v1/tasks) and start an
# agent's run (POST /api/agents/{id}/execute). Each route declares its scope through
# core/auth/server_key_gate.py; a key without it is refused.
TASKS_WRITE = "tasks:write"
AGENTS_EXECUTE = "agents:execute"
# A server key reads (GET /api/memory, /api/memory/search) and stores (POST /api/memory) the
# workspace's memory. It reads only facts no audience limits and none private to a person.
MEMORY_READ = "memory:read"
MEMORY_WRITE = "memory:write"
# A server key starts a Playbook (POST /api/workflow-recipes/{id}/execute) and writes a Deliverable
# (POST /api/documents/generate). A run it starts is an outside product's input, never the owner's
# words (services/playbook_given.TRIGGER_STARTS). documents:write also uploads (POST
# /api/documents/upload) and deletes (DELETE /api/documents/{id}) the workspace's knowledge
# documents, as memory:write also erases.
PLAYBOOKS_EXECUTE = "playbooks:execute"
DOCUMENTS_WRITE = "documents:write"
# A server key lists (GET /api/documents), gets (GET /api/documents/{id}) and searches (POST
# /api/documents/search) the workspace's knowledge documents. It reaches only documents no team
# limits and none private to a person (services/document_key_access.py).
DOCUMENTS_READ = "documents:read"
# A server key chats with a lean agent (POST /api/chat, api/chat_server_key.py), as its own
# service user. Not "chat": that scope is the widget's, and would grant this by accident.
AGENTS_CHAT = "agents:chat"
# A server key reports an agent's reply (POST /api/v1/reports) in a chat its own service user holds,
# for the end user it names (services/content_reports/reporter.py). It reaches no other chat.
REPORTS_WRITE = "reports:write"
# PRD-288 Wave 3 (D44): a module's own key reads (records:read) and writes (records:write) its own
# module's records in its own workspace (api/module_records.py). Any other server key holding them is
# refused there: the scopes reach nothing but the records of the module the key was minted for.
RECORDS_READ = "records:read"
RECORDS_WRITE = "records:write"
# PRD-299 §5.2: a server key connects to Automatos over MCP (POST /api/v1/mcp, api/mcp_server.py).
# It grants the route alone: what the key may call there is the key's other scopes
# (core/security/server_key_scopes.py).
MCP_CONNECT = "mcp:connect"
# PRD-299: a server key reads the workspace's Deliverables over MCP (the actions
# core/security/server_key_actions.py offers under it).
DELIVERABLES_READ = "deliverables:read"
# PRD-299: a server key reads the workspace's agents, Playbooks and Missions over MCP (the actions
# core/security/server_key_actions.py offers under each). Named so the handlers that open them read the
# same string the key list mints; the scopes themselves are unchanged.
AGENTS_READ = "agents:read"
PLAYBOOKS_READ = "playbooks:read"
MISSIONS_READ = "missions:read"
# PRD-299 Wave 2: a server key changes the workspace's agents, Playbooks and Missions over MCP (the
# actions core/security/server_key_actions.py offers under each). Starting a Playbook's run stays
# playbooks:execute, the scope that already grants it (PLAYBOOKS_EXECUTE).
AGENTS_WRITE = "agents:write"
PLAYBOOKS_WRITE = "playbooks:write"
MISSIONS_WRITE = "missions:write"
# PRD-299 Wave 2 (D3): a server key lists the workspace's approvals and reads one over MCP
# (services/mcp_server/approvals.py). It never grants, denies, answers or revokes one.
APPROVALS_READ = "approvals:read"
# PRD-299 Wave 3 (US-301): the reads of the catalogue's other categories, each under its own category's
# read scope (D7). Each opens only the actions core/security/server_key_actions.py offers under it, and
# changes nothing. documents:read also opens platform_grep_documents from this wave.
ANALYTICS_READ = "analytics:read"
GRAPH_READ = "graph:read"
CODEGRAPH_READ = "codegraph:read"
GOVERNANCE_READ = "governance:read"
SETTINGS_READ = "settings:read"
CONFIGURATION_READ = "configuration:read"
DISCOVERY_READ = "discovery:read"
WORKSPACE_READ = "workspace:read"
SCHEDULING_READ = "scheduling:read"
BLOG_READ = "blog:read"
SOCIALS_READ = "socials:read"
MARKETPLACE_READ = "marketplace:read"
SKILLS_READ = "skills:read"
CHANNELS_READ = "channels:read"
SHOPIFY_READ = "shopify:read"
# PRD-299 Wave 3, second part: the categories that needed a decision. Each opens only the actions
# core/security/server_key_actions.py offers under it. agent_reports:read reads the reports agents filed: a
# word of its own (PRD-299 section 5.2), because reports:write above reports an agent's reply.
WEB_READ = "web:read"
ONBOARDING_READ = "onboarding:read"
ONBOARDING_WRITE = "onboarding:write"
CODEGRAPH_WRITE = "codegraph:write"
TEAM_READ = "team:read"
TEAM_WRITE = "team:write"
NOTIFICATIONS_WRITE = "notifications:write"
GOVERNANCE_WRITE = "governance:write"
AGENT_REPORTS_READ = "agent_reports:read"
# The workspace's volume and its coding sandboxes: every action under these waits for a person on a key's
# call, the reads included (server_key_actions.WAITS_FOR_A_PERSON).
WORKSPACE_FILES_READ = "workspace_files:read"
WORKSPACE_FILES_WRITE = "workspace_files:write"
WORKSPACE_EXEC_WRITE = "workspace_exec:write"
WORKSPACE_GIT_WRITE = "workspace_git:write"
WORKSPACE_RENDER_WRITE = "workspace_render:write"
CODING_SANDBOX_READ = "coding_sandbox:read"
CODING_SANDBOX_WRITE = "coding_sandbox:write"
# Drafts, the workspace's own skills, Watches that only report, and what waits for a person: publishing,
# installing, deleting, a timer and the workspace's own rules (server_key_actions.WAITS_FOR_A_PERSON).
BLOG_WRITE = "blog:write"
SOCIALS_WRITE = "socials:write"
MARKETPLACE_WRITE = "marketplace:write"
SKILLS_WRITE = "skills:write"
WATCHES_READ = "watches:read"
WATCHES_WRITE = "watches:write"
SCHEDULING_WRITE = "scheduling:write"
SETTINGS_WRITE = "settings:write"
WIDGETS_READ = "widgets:read"
WIDGETS_WRITE = "widgets:write"
# PRD-299 Wave 4 (section 5.7): the scopes first opened by the actions written so every route has one. Each
# opens only the actions core/security/server_key_route_actions.py offers under it.
GRAPH_WRITE = "graph:write"
DELIVERABLES_WRITE = "deliverables:write"
MODULES_READ = "modules:read"
ROUTING_READ = "routing:read"
# PRD-303 (D5): a product's server key reads (rooms:read), posts in (rooms:post) and makes, changes and deletes
# (rooms:manage) the workspace's product rooms, its end users' and its lean agents' rooms
# (api/product_rooms.py, api/product_rooms_posts.py). The same strings are workspace permissions a role grants
# (api/rooms_common.py); as key scopes they reach only product rooms, never a room of the workspace's people.
ROOMS_READ = "rooms:read"
ROOMS_POST = "rooms:post"
ROOMS_MANAGE = "rooms:manage"
# PRD-300 (the owner's decision of 15 Dec 2026): a server key reads the workspace's dashboards and builds them, over
# MCP and the dashboard routes. No key sees a figure: a feed's answer is its outline.
DASHBOARDS_READ = "dashboards:read"
DASHBOARDS_WRITE = "dashboards:write"
# PRD-313 US-401: a server key reads the workspace's audit log, sealed entries in order (api/audit_feed.py). A key that
# has it has no other scope, so that what it is given to can read the log and nothing else.
AUDIT_READ = "audit:read"
# PRD-316: the Executor's module collects the changes it is asked for, sends each one back written out, and
# reports what it did (api/changes_executor.py). It opens those four routes alone: a key with it cannot sign,
# approve or ask for a change.
CHANGES_EXECUTE = "changes:execute"

# PRD-195 S8 (G1): SDK scopes speak the canonical vocabulary — the legacy
# workflows:* strings are renamed to missions:* + playbooks:* (CLAUDE.md §10).
# Nothing ever CHECKED workflows:* (grep-verified), so already-minted keys
# carrying the old strings lose nothing; the validator only shapes new mints.
VALID_PERMISSIONS: List[str] = [
    "chat",
    "blog",
    DOCUMENTS_READ,  # PRD-274 W1: a server key also lists, gets and searches knowledge documents
    DOCUMENTS_WRITE,  # and uploads and deletes them (api/documents.py)
    "data:query",
    "data:execute",
    AGENTS_READ,
    "agents:execute",
    MISSIONS_READ,
    "missions:execute",
    PLAYBOOKS_READ,
    "playbooks:execute",
    # Board task scopes (PRD-09). Named constant = single source of truth shared
    # with the board auth gate in core/auth/hybrid.py.
    TASKS_READ,
    TASKS_WRITE,  # PRD-274 W1: a server key files a ticket (core/auth/server_key_gate.py)
    MEMORY_READ,  # PRD-274 W1: a server key reads and stores the workspace's memory
    MEMORY_WRITE,
    AGENTS_CHAT,  # PRD-274 W1: a server key chats with a lean agent (api/chat_server_key.py)
    REPORTS_WRITE,  # a server key reports a reply in its own chats (api/content_reports.py)
    RECORDS_READ,  # PRD-288 W3 (D44): a module's key reads and writes its own module's records
    RECORDS_WRITE,
    MCP_CONNECT,  # PRD-299: a server key connects over MCP (api/mcp_server.py)
    DELIVERABLES_READ,  # PRD-299: a server key reads Deliverables over MCP
    AGENTS_WRITE,  # PRD-299 Wave 2: a server key changes agents, Playbooks and Missions over MCP
    PLAYBOOKS_WRITE,
    MISSIONS_WRITE,
    APPROVALS_READ,  # PRD-299 Wave 2: a server key lists approvals and reads one; it decides none
    ANALYTICS_READ,  # PRD-299 Wave 3: the reads of the catalogue's other categories, over MCP
    GRAPH_READ,
    CODEGRAPH_READ,
    GOVERNANCE_READ,
    SETTINGS_READ,
    CONFIGURATION_READ,
    DISCOVERY_READ,
    WORKSPACE_READ,
    SCHEDULING_READ,
    BLOG_READ,
    SOCIALS_READ,
    MARKETPLACE_READ,
    SKILLS_READ,
    CHANNELS_READ,
    SHOPIFY_READ,
    WEB_READ,  # PRD-299 Wave 3, second part: the categories that needed a decision, over MCP
    ONBOARDING_READ,
    ONBOARDING_WRITE,
    CODEGRAPH_WRITE,
    TEAM_READ,
    TEAM_WRITE,
    NOTIFICATIONS_WRITE,
    GOVERNANCE_WRITE,
    AGENT_REPORTS_READ,
    WORKSPACE_FILES_READ,  # the volume and the sandboxes: every call waits for a person
    WORKSPACE_FILES_WRITE,
    WORKSPACE_EXEC_WRITE,
    WORKSPACE_GIT_WRITE,
    WORKSPACE_RENDER_WRITE,
    CODING_SANDBOX_READ,
    CODING_SANDBOX_WRITE,
    BLOG_WRITE,  # drafts freely; what publishes, installs, deletes or runs on a timer waits for a person
    SOCIALS_WRITE,
    MARKETPLACE_WRITE,
    SKILLS_WRITE,
    WATCHES_READ,
    WATCHES_WRITE,
    SCHEDULING_WRITE,
    SETTINGS_WRITE,
    WIDGETS_READ,
    WIDGETS_WRITE,
    GRAPH_WRITE,  # PRD-299 Wave 4: first opened by the actions written so every route has one
    DELIVERABLES_WRITE,
    MODULES_READ,
    ROUTING_READ,
    ROOMS_READ,  # PRD-303: a product's rooms, read for, posted in for and managed for its end users
    ROOMS_POST,
    ROOMS_MANAGE,
    DASHBOARDS_READ,  # PRD-300: a server key reads and builds dashboards, and sees no figure
    DASHBOARDS_WRITE,
    AUDIT_READ,  # PRD-313 US-401: a server key reads the audit log's feed, and that alone
    CHANGES_EXECUTE,  # PRD-316: the Executor collects, drafts and reports changes; it approves none
]
