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
    BLOG_READ,
    BLOG_WRITE,
    CHANNELS_READ,
    CODEGRAPH_READ,
    CODEGRAPH_WRITE,
    CODING_SANDBOX_READ,
    CODING_SANDBOX_WRITE,
    CONFIGURATION_READ,
    DELIVERABLES_READ,
    DISCOVERY_READ,
    DOCUMENTS_READ,
    DOCUMENTS_WRITE,
    GOVERNANCE_READ,
    GOVERNANCE_WRITE,
    GRAPH_READ,
    MARKETPLACE_READ,
    MARKETPLACE_WRITE,
    MCP_CONNECT,
    MEMORY_READ,
    MEMORY_WRITE,
    MISSIONS_READ,
    MISSIONS_WRITE,
    NOTIFICATIONS_WRITE,
    ONBOARDING_READ,
    ONBOARDING_WRITE,
    PLAYBOOKS_EXECUTE,
    PLAYBOOKS_READ,
    PLAYBOOKS_WRITE,
    RECORDS_READ,
    RECORDS_WRITE,
    REPORTS_WRITE,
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
# key holds them; "blog" is accepted, and no route or action checks it for a key.
BLOG = "blog"
NOT_ON_THE_KEY_SCREEN: FrozenSet[str] = frozenset({RECORDS_READ, RECORDS_WRITE, BLOG})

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
        "Documents: Write", "Upload, change and delete knowledge documents and templates, and write a Deliverable.",
        True),
    "data:query": ScopeWords("Data: Query", "Query the workspace's connected databases.", False),
    "data:execute": ScopeWords("Data: Execute", NOT_CHECKED_FOR_A_KEY, True),
    AGENTS_READ: ScopeWords(
        "Agents: Read", "Read the workspace's agents and their heartbeats, and ask which agent suits a piece of work.",
        False),
    AGENTS_EXECUTE: ScopeWords("Agents: Execute", "Start an agent's run.", True),
    MISSIONS_READ: ScopeWords("Missions: Read", "Read the workspace's Missions: their plans, steps and results.", False),
    "missions:execute": ScopeWords("Missions: Execute", NOT_CHECKED_FOR_A_KEY, True),
    PLAYBOOKS_READ: ScopeWords("Playbooks: Read", "Read the workspace's Playbooks and their runs' results.", False),
    PLAYBOOKS_EXECUTE: ScopeWords("Playbooks: Execute", "Start a Playbook's run.", True),
    TASKS_READ: ScopeWords(
        "Tasks: Read", "Read the board's Tasks, what each one cost, and the fleet's live state.", False),
    TASKS_WRITE: ScopeWords(
        "Tasks: Write", "File, change and assign Tasks, including one assigned to an agent with a prompt.", True),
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
        "Make, change and delete agents, set a heartbeat, and give or take a skill. Giving a plugin waits for a person.",
        True),
    PLAYBOOKS_WRITE: ScopeWords(
        "Playbooks: Write", "Make, change, schedule and delete Playbooks and their steps.", True),
    MISSIONS_WRITE: ScopeWords(
        "Missions: Write", "Start, change, pause, resume, replan and cancel Missions.", True),
    APPROVALS_READ: ScopeWords(
        "Approvals: Read",
        "List the workspace's approvals and read one's state; what was asked only when this key asked. It decides none.",
        False),
    ANALYTICS_READ: ScopeWords(
        "Analytics: Read",
        "Read what the workspace's models cost and how its runs went: usage, cost, success, speed and ranking.",
        False),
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
        "Settings: Read", "Read the workspace's autonomy level and where Auto reports. It changes neither.", False),
    CONFIGURATION_READ: ScopeWords("Configuration: Read", "Read the workspace's power mode.", False),
    DISCOVERY_READ: ScopeWords(
        "Discovery: Read", "List the models the workspace can call and count the documents a key can read.", False),
    WORKSPACE_READ: ScopeWords(
        "Workspace: Read", "Read the workspace's name, plan and counts, and the plugins and skills it switched on.",
        False),
    SCHEDULING_READ: ScopeWords(
        "Scheduling: Read",
        "Read the workspace's scheduled tasks and its calendar; each other kind of entry only with that kind's scope.",
        False),
    BLOG_READ: ScopeWords("Blog: Read", "Read the workspace's blog posts, drafts included.", False),
    SOCIALS_READ: ScopeWords(
        "Socials: Read", "Read the workspace's social posts, plans and what went out. Names no person.", False),
    MARKETPLACE_READ: ScopeWords(
        "Marketplace: Read", "Browse the marketplace's plugins, skills, packages and approved agents.", False),
    SKILLS_READ: ScopeWords(
        "Skills: Read", "Read the instructions of a skill the workspace owns or switched on.", False),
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
        "Onboarding: Write", "Ask for a scan of a business site. Each scan waits for a person's approval.", True),
    CODEGRAPH_WRITE: ScopeWords(
        "Code graph: Write",
        "Ask to index a repository, index one again, or index on every push. Each waits for a person's approval.",
        True),
    TEAM_READ: ScopeWords(
        "Team: Read", "List the workspace's members: name, email, role and joining date.", False),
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
        "Start a post's draft and change a draft. Publishing a post, changing a published one and making a cover "
        "image each wait for a person's approval.", True),
    SOCIALS_WRITE: ScopeWords(
        "Socials: Write",
        "Add topics, write and change a post's draft, and send a draft to a person's review. It renders, approves "
        "and publishes nothing.", True),
    MARKETPLACE_WRITE: ScopeWords(
        "Marketplace: Write",
        "Switch on a marketplace skill. Installing a plugin or a marketplace agent waits for a person's approval.",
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
        "Ask to schedule a task or cancel a scheduled one. Each waits for a person's approval.", True),
    SETTINGS_WRITE: ScopeWords(
        "Settings: Write",
        "Ask to change what Auto reports on, which waits for a person's approval. Where the owner is reached is "
        "never a key's to set.", True),
    WIDGETS_READ: ScopeWords(
        "Widgets: Read", "Read the chat widget's visitor settings, without where its callbacks go.", False),
    WIDGETS_WRITE: ScopeWords(
        "Widgets: Write",
        "Change the chat widget's two visitor settings. Its callback and its AI notice stay the owner's.", True),
})


__all__ = ["NOT_CHECKED_FOR_A_KEY", "NOT_ON_THE_KEY_SCREEN", "SCOPE_WORDS", "ScopeWords"]
