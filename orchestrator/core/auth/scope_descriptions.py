"""PRD-299 US-204 (section 5.8): each scope a server key may be given, in words, for the key screen.

``core/auth/scopes.py`` names the scopes (``VALID_PERMISSIONS``); this file says what each one lets a
key do, as data: its label, a one-line description and whether it changes anything. The key screen
reads them through ``GET /api/api-keys/scopes`` (``services/key_scope_choices.py``), so the screen
keeps no list of its own.

Every scope of ``VALID_PERMISSIONS`` has an entry here or is in ``NOT_ON_THE_KEY_SCREEN``, and no
entry names a scope that does not exist (orchestrator/tests/test_prd299_w2_key_scopes_route.py).

Pure data: this file imports only the scope names.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import FrozenSet, Mapping

from core.auth.scopes import (
    AGENT_REPORTS_READ,
    AGENTS_CHAT,
    AGENTS_EXECUTE,
    AGENTS_READ,
    AGENTS_WRITE,
    ANALYTICS_READ,
    APPROVALS_READ,
    AUDIT_READ,
    BLOG_READ,
    BLOG_WRITE,
    CHANGES_EXECUTE,
    CHANNELS_READ,
    CODEGRAPH_READ,
    CODEGRAPH_WRITE,
    CODING_SANDBOX_READ,
    CODING_SANDBOX_WRITE,
    CONFIGURATION_READ,
    DASHBOARDS_READ,
    DASHBOARDS_WRITE,
    DELIVERABLES_READ,
    DELIVERABLES_WRITE,
    DISCOVERY_READ,
    DOCUMENTS_READ,
    DOCUMENTS_WRITE,
    GOVERNANCE_READ,
    GOVERNANCE_WRITE,
    GRAPH_READ,
    GRAPH_WRITE,
    MARKETPLACE_READ,
    MARKETPLACE_WRITE,
    MCP_CONNECT,
    MEMORY_READ,
    MEMORY_WRITE,
    MISSIONS_READ,
    MISSIONS_WRITE,
    MODULES_READ,
    NOTIFICATIONS_WRITE,
    ONBOARDING_READ,
    ONBOARDING_WRITE,
    PLAYBOOKS_EXECUTE,
    PLAYBOOKS_READ,
    PLAYBOOKS_WRITE,
    RECORDS_READ,
    RECORDS_WRITE,
    REPORTS_WRITE,
    ROOMS_MANAGE,
    ROOMS_POST,
    ROOMS_READ,
    ROUTING_READ,
    SCHEDULING_READ,
    SCHEDULING_WRITE,
    SETTINGS_READ,
    SETTINGS_WRITE,
    SHOPIFY_READ,
    SKILLS_READ,
    SKILLS_WRITE,
    SOCIALS_READ,
    SOCIALS_WRITE,
    TASKS_READ,
    TASKS_WRITE,
    TEAM_READ,
    TEAM_WRITE,
    WATCHES_READ,
    WATCHES_WRITE,
    WEB_READ,
    WIDGETS_READ,
    WIDGETS_WRITE,
    WORKSPACE_EXEC_WRITE,
    WORKSPACE_FILES_READ,
    WORKSPACE_FILES_WRITE,
    WORKSPACE_GIT_WRITE,
    WORKSPACE_READ,
    WORKSPACE_RENDER_WRITE,
)

# Scopes core accepts on a key that the key screen does not offer: records:read and records:write
# reach only the records of the module a key was minted for (PRD-288 D44), so only a module's own
# key holds them; changes:execute is the Executor's own (PRD-316), given to its module's key when it is switched
# on; "blog" is accepted, and no route or action checks it for a key.
BLOG = "blog"
NOT_ON_THE_KEY_SCREEN: FrozenSet[str] = frozenset({RECORDS_READ, RECORDS_WRITE, CHANGES_EXECUTE, BLOG})

NOT_CHECKED_FOR_A_KEY = "Accepted on a key; no route checks it for a key today."
EVERY_CALL_WAITS = "Every call waits for a person's approval."


@dataclass(frozen=True)
class ScopeWords:
    """One scope in words: its label ("Tasks: Read"), what it lets a key do, and whether it changes
    anything (a read, and mcp:connect, change nothing)."""

    label: str
    description: str
    writes: bool


SCOPE_WORDS: Mapping[str, ScopeWords] = MappingProxyType({
    "chat": ScopeWords("Chat", "Chat with the workspace's agents through the widget's chat.", True),
    DOCUMENTS_READ: ScopeWords(
        "Documents: Read",
        "List, read, search and grep knowledge documents no team limits and no person keeps, and read templates.",
        False),
    DOCUMENTS_WRITE: ScopeWords(
        "Documents: Write",
        "Upload, change and delete knowledge documents and templates, and write or generate a Deliverable. Adding "
        "a Deliverable to knowledge, taking one out, reprocessing every document and generating a social image or "
        "video each wait for a person's approval.", True),
    "data:query": ScopeWords("Data: Query", "Query the workspace's connected databases.", False),
    "data:execute": ScopeWords("Data: Execute", NOT_CHECKED_FOR_A_KEY, True),
    AGENTS_READ: ScopeWords(
        "Agents: Read",
        "Read the workspace's agents, their personas, heartbeats and place in the org chart, and ask which agent "
        "suits a piece of work.", False),
    AGENTS_EXECUTE: ScopeWords("Agents: Execute", "Start an agent's run.", True),
    MISSIONS_READ: ScopeWords(
        "Missions: Read",
        "Read the workspace's Missions, archived ones included: their plans, steps, events, results and counts.",
        False),
    "missions:execute": ScopeWords("Missions: Execute", NOT_CHECKED_FOR_A_KEY, True),
    PLAYBOOKS_READ: ScopeWords("Playbooks: Read", "Read the workspace's Playbooks and their runs' results.", False),
    PLAYBOOKS_EXECUTE: ScopeWords("Playbooks: Execute", "Start a Playbook's run.", True),
    TASKS_READ: ScopeWords(
        "Tasks: Read", "Read the board's Tasks, what each one cost, and the fleet's live state.", False),
    TASKS_WRITE: ScopeWords(
        "Tasks: Write",
        "File, change and assign Tasks, including one assigned to an agent with a prompt. Deleting a Task waits "
        "for a person's approval.", True),
    MEMORY_READ: ScopeWords("Memory: Read", "Read and search memory: the workspace's, and any end user's.", False),
    MEMORY_WRITE: ScopeWords(
        "Memory: Write",
        "Store and delete memory. Also erases an end user entirely: their memories, conversations and consent record.",
        True),
    AGENTS_CHAT: ScopeWords(
        "Agents: Chat", "Chat with an agent as the key's own service user. This workspace pays for each turn.", True),
    REPORTS_WRITE: ScopeWords(
        "Reports: Write", "Report an agent's reply in the key's own chats, for the end user who read it.", True),
    MCP_CONNECT: ScopeWords(
        "MCP: Connect", "Connect an AI client over MCP. What the client may call there is the key's other scopes.",
        False),
    DELIVERABLES_READ: ScopeWords("Deliverables: Read", "Read the workspace's Deliverables.", False),
    AGENTS_WRITE: ScopeWords(
        "Agents: Write",
        "Make, change and delete agents and personas, set an agent's persona, model and heartbeat, and give or "
        "take a skill. Giving a plugin, deleting a persona and running a heartbeat at once each wait for a person's "
        "approval.", True),
    PLAYBOOKS_WRITE: ScopeWords(
        "Playbooks: Write",
        "Make, change, schedule and delete Playbooks and their steps, save a finished Mission as one, and cancel, "
        "run again or analyse a Playbook's run.", True),
    MISSIONS_WRITE: ScopeWords(
        "Missions: Write",
        "Start, change, pause, resume, replan and cancel Missions, and make one from a plan. Deleting a finished "
        "Mission waits for a person's approval.", True),
    APPROVALS_READ: ScopeWords(
        "Approvals: Read",
        "List the workspace's approvals and read one's state; what was asked only when this key asked. It decides none.",
        False),
    ANALYTICS_READ: ScopeWords(
        "Analytics: Read",
        "Read what the workspace's models cost and how its runs went: usage, cost, projections, success, speed, "
        "ranking and how answers from knowledge were rated.", False),
    GRAPH_READ: ScopeWords(
        "Knowledge Graph: Read",
        "Read the Knowledge Graph built from documents no team limits and no person keeps.", False),
    CODEGRAPH_READ: ScopeWords(
        "Code graph: Read", "Read the code projects the workspace indexed: their symbols, calls and source.", False),
    GOVERNANCE_READ: ScopeWords(
        "Governance: Read",
        "Read the workspace's agent blueprints, check an agent against one, and read a Mission's spend and budget state.",
        False),
    SETTINGS_READ: ScopeWords(
        "Settings: Read",
        "Read the workspace's autonomy level, where Auto reports and its theme settings. It changes none of them.",
        False),
    CONFIGURATION_READ: ScopeWords("Configuration: Read", "Read the workspace's power mode.", False),
    DISCOVERY_READ: ScopeWords(
        "Discovery: Read", "List the models the workspace can call and count the documents a key can read.", False),
    WORKSPACE_READ: ScopeWords(
        "Workspace: Read",
        "Read the workspace's name, plan, counts and readiness report, and the plugins, skills and widgets it "
        "switched on.", False),
    SCHEDULING_READ: ScopeWords(
        "Scheduling: Read",
        "Read the workspace's scheduled tasks and its calendar; each other kind of entry only with that kind's scope.",
        False),
    BLOG_READ: ScopeWords("Blog: Read", "Read the workspace's blog posts, drafts included.", False),
    SOCIALS_READ: ScopeWords(
        "Socials: Read",
        "Read the workspace's social posts, plans, campaigns, music, voice examples and what went out. Names no "
        "person.", False),
    MARKETPLACE_READ: ScopeWords(
        "Marketplace: Read",
        "Browse the marketplace's plugins, skills, packages, Playbooks, widgets and approved agents, and list the "
        "updates to what the workspace installed.", False),
    SKILLS_READ: ScopeWords(
        "Skills: Read",
        "Read a skill's record, the instructions of a skill the workspace owns or switched on, and which skills "
        "suit a piece of work.", False),
    CHANNELS_READ: ScopeWords(
        "Channels: Read", "List the workspace's messaging channels and their state. No address and no secret.", False),
    SHOPIFY_READ: ScopeWords(
        "Shopify: Read", "Read the state and counts of the connected store's last product sync.", False),
    WEB_READ: ScopeWords(
        "Web: Read",
        "Search the web and fetch a public page through this install. A search may spend the workspace's credits.",
        False),
    ONBOARDING_READ: ScopeWords("Onboarding: Read", "Read the state and counts of a business site scan.", False),
    ONBOARDING_WRITE: ScopeWords(
        "Onboarding: Write",
        "Correct a business profile's facts and launch its onboarding build. A scan of a business site and a read "
        "of its pages each wait for a person's approval.", True),
    CODEGRAPH_WRITE: ScopeWords(
        "Code graph: Write",
        "Ask to index a repository, index one again, index on every push, or delete an indexed project. Each "
        "waits for a person's approval.", True),
    TEAM_READ: ScopeWords(
        "Team: Read", "List the workspace's members (name, email, role and joining date) and its teams.", False),
    TEAM_WRITE: ScopeWords("Team: Write", "Ask to remove a member. It waits for a person's approval.", True),
    NOTIFICATIONS_WRITE: ScopeWords(
        "Notifications: Write",
        "Send the workspace's owner a message: in the app, or by Telegram or Slack where the workspace set one up.",
        True),
    GOVERNANCE_WRITE: ScopeWords(
        "Governance: Write",
        "Put a question to a person on a Task's card (it needs Tasks: Write as well), and ask to make or change an "
        "agent blueprint, which waits for a person's approval.", True),
    AGENT_REPORTS_READ: ScopeWords(
        "Agent reports: Read", "Read the reports the workspace's agents filed, without their cost figures.", False),
    WORKSPACE_FILES_READ: ScopeWords(
        "Workspace files: Read",
        f"Ask to list, read or search the files on the workspace's volume. {EVERY_CALL_WAITS}", False),
    WORKSPACE_FILES_WRITE: ScopeWords(
        "Workspace files: Write",
        f"Ask to write a file on the workspace's volume, or to make one of its images public. {EVERY_CALL_WAITS}",
        True),
    WORKSPACE_EXEC_WRITE: ScopeWords(
        "Workspace commands: Write", f"Ask to run a command on the workspace's volume. {EVERY_CALL_WAITS}", True),
    WORKSPACE_GIT_WRITE: ScopeWords(
        "Workspace git: Write",
        f"Ask to run git on the workspace's volume, with the workspace's own git connection. {EVERY_CALL_WAITS}",
        True),
    WORKSPACE_RENDER_WRITE: ScopeWords(
        "Workspace render: Write",
        f"Ask to draw a page to a picture on the workspace's volume. {EVERY_CALL_WAITS}", True),
    CODING_SANDBOX_READ: ScopeWords(
        "Coding sandbox: Read",
        f"Ask to list the coding sandboxes, read one's files or fetch its repository. {EVERY_CALL_WAITS}", False),
    CODING_SANDBOX_WRITE: ScopeWords(
        "Coding sandbox: Write", f"Ask to start a coding sandbox, run code in one or remove one. {EVERY_CALL_WAITS}",
        True),
    BLOG_WRITE: ScopeWords(
        "Blog: Write",
        "Start a post's draft and change a draft. Publishing a post, changing a published one, changing a post's "
        "status and making a cover image each wait for a person's approval.", True),
    SOCIALS_WRITE: ScopeWords(
        "Socials: Write",
        "Add and change topics, write and change a post's draft, group posts in campaigns, pause a plan, and send "
        "a draft to a person's review. A new plan, a plan's research, a change of when or what a plan makes, "
        "resuming or ending one, and every delete wait for a person's approval. It renders, approves and "
        "publishes nothing.", True),
    MARKETPLACE_WRITE: ScopeWords(
        "Marketplace: Write",
        "Install a marketplace skill, plugin, agent or Playbook, take an installed skill out, and send one of the "
        "workspace's agents or Playbooks to the marketplace's review. Each waits for a person's approval.",
        True),
    SKILLS_WRITE: ScopeWords(
        "Skills: Write",
        "Write and change the workspace's own skills, instructions only. Deleting a skill or running a skill's "
        "script waits for a person's approval.", True),
    WATCHES_READ: ScopeWords("Watches: Read", "Read the workspace's Watches and what each last found.", False),
    WATCHES_WRITE: ScopeWords(
        "Watches: Write", "Set a Watch that reports and acts on nothing, and cancel a Watch this key set.", True),
    SCHEDULING_WRITE: ScopeWords(
        "Scheduling: Write",
        "Pause a scheduled task. Scheduling a task, resuming a paused one and cancelling one each wait for a "
        "person's approval.", True),
    SETTINGS_WRITE: ScopeWords(
        "Settings: Write",
        "Ask to change what Auto reports on, which waits for a person's approval. Where the owner is reached is "
        "never a key's to set.", True),
    WIDGETS_READ: ScopeWords(
        "Widgets: Read",
        "Read the workspace's Sites and the chat widget's visitor settings, without where its callbacks go.", False),
    WIDGETS_WRITE: ScopeWords(
        "Widgets: Write",
        "Add a Site, change one, and change the chat widget's two visitor settings. A first Site and a new name "
        "for the default Site wait for a person's approval; the widget's callback and AI notice stay the owner's.",
        True),
    GRAPH_WRITE: ScopeWords(
        "Knowledge Graph: Write",
        "Rename a community of the Knowledge Graph. Rebuilding the graph, importing into it and deleting it each "
        "wait for a person's approval.", True),
    DELIVERABLES_WRITE: ScopeWords(
        "Deliverables: Write",
        "Ask to delete a Deliverable, never a blog post or an agent's report. It waits for a person's approval.",
        True),
    MODULES_READ: ScopeWords(
        "Modules: Read",
        "List the modules this install knows and read one's state in the workspace, its parts and what switching "
        "it on would add. No record of a module and no key.", False),
    ROUTING_READ: ScopeWords(
        "Routing: Read",
        "Read the workspace's active routing rules: what each matches and the agent or Playbook it sends messages "
        "to.", False),
    ROOMS_READ: ScopeWords(
        "Rooms: Read",
        "Read a product room, its members and its messages, for an end user who is a member of it. Never a room "
        "of the workspace's people.", False),
    ROOMS_POST: ScopeWords(
        "Rooms: Post",
        "Post an end user's message in a product room they are a member of, and ask an agent member to post once. "
        "The agents answer in front of every member.", True),
    ROOMS_MANAGE: ScopeWords(
        "Rooms: Manage",
        "Make, change and delete product rooms: add and remove end users and lean agents, and rename an end user "
        "in a room.", True),
    DASHBOARDS_READ: ScopeWords(
        "Dashboards: Read",
        "Read the workspace's dashboards, their history, how each feed is doing and what a feed can read. Field "
        "names and types, never a figure.", False),
    DASHBOARDS_WRITE: ScopeWords(
        "Dashboards: Write",
        "Make and change dashboards, and try a feed, which reads a connected app. A save is shown at once, unless "
        "the install holds page changes for approval. Deleting one waits for a person's approval.", True),
    AUDIT_READ: ScopeWords(
        "Audit log: Read",
        "Read every entry of the workspace's audit log, for your own monitoring system: who did what, from which "
        "address. A key with this scope can have no other.", False),
})


__all__ = ["NOT_CHECKED_FOR_A_KEY", "NOT_ON_THE_KEY_SCREEN", "SCOPE_WORDS", "ScopeWords"]
