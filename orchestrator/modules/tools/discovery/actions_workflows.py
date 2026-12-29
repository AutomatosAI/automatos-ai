"""PRD-320 US-109 and US-203: what Auto can do with a person's workflows. A workflow is not a Playbook.

It reads them, writes a draft, follows a made-up case through one, and shows the form that starts one. A person saves, starts
and answers: no tool can (rule 1)."""
from __future__ import annotations

from .action_registry import ActionDefinition, ActionRegistry

_WHICH = {"type": "string", "description": "The workflow, by its id, name or title"}
_DRAFT = {"type": "string", "description": "The id of an open draft, to read or change that instead of the saved version"}
_TAGS = ["workflows", "approvals"]


def register_workflow_actions(registry: ActionRegistry) -> None:
    for register in (_list, _read, _draft, _try, _offer, _deliveries):
        register(registry)


def _list(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_list_workflows",
        description=(
            "List the workspace's workflows, and what each run that is open waits for, on whom and since when. A workflow takes "
            "work through steps, checks and approvals in a fixed order. It is not a playbook: for those use "
            "platform_list_playbooks. Reads only. To make or change one use platform_draft_workflow; the answer says where a "
            "person saves, starts and approves."
        ),
        category="workflows",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="read",
        requires_confirmation=False,
        tags=[*_TAGS, "read"],
        examples=["list my workflows", "what are my workflows waiting for"],
    ))


def _read(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_read_workflow",
        description=(
            "Read what platform_draft_workflow needs, in two calls. {\"part\": \"guide\"}: how a workflow file is written, and the "
            "checks and agents this workspace has; read it before you write or change one. {\"part\": \"file\", \"workflow_id\": its id or name}: "
            "its file, or with draft_id that of an open draft. A long answer says at which offset to go on. The person never sees the "
            "file: tell them what it does in everyday words."
        ),
        category="workflows",
        parameters={"type": "object", "properties": {
            "part": {"type": "string", "enum": ["guide", "file"]}, "workflow_id": _WHICH, "draft_id": _DRAFT,
            "offset": {"type": "integer", "description": "Where to go on in a long answer"}}, "required": []},
        permission_level="read",
        requires_confirmation=False,
        tags=[*_TAGS, "read"],
        examples=["how does our release workflow work", "what happens after the tests pass in the release workflow"],
    ))


def _draft(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_draft_workflow",
        description=(
            "Write a new workflow, or a change to one, as a draft. Read the guide and the file first (platform_read_workflow). "
            "Nothing is saved: a card under your reply shows the person what changes, and only they can save it. "
            "For a change give workflow_id and edits, never file: {\"workflow_id\": \"release\", \"edits\": [{\"old\": \"count: 1\", \"new\": "
            "\"count: 2\"}], \"note\": \"Two people approve\"}. Each old is text that is in the file exactly once, and new replaces it, "
            "so every other line and comment stays. To go on with a draft that is open, give draft_id and edits. For a new workflow "
            "give file, the whole text. Do what was asked and nothing else. Never take away an approval, or make one weaker, unless the person "
            "asked for exactly that. An agent can never approve. When the request can mean two things that would make different "
            "files, such as who should approve, ask first, one question, with the choices there are. Use only the checks and "
            "agents in the guide, and say so when something is missing. A refusal names the line and the reason: correct it and "
            "call again. In your reply say what will be different, in a few everyday words, and each warning in the answer."
        ),
        category="workflows",
        parameters={"type": "object", "properties": {
            "workflow_id": _WHICH, "draft_id": _DRAFT,
            "edits": {"type": "array", "description": "A list such as [{\"old\": \"count: 1\", \"new\": \"count: 2\"}]", "items": {
                "type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}}, "required": ["old", "new"]}},
            "file": {"type": "string", "description": "The whole file, for a new workflow"},
            "note": {"type": "string", "description": "One short line on what it changes, kept with the version"}}, "required": []},
        permission_level="write",
        requires_confirmation=False,
        tags=[*_TAGS, "draft"],
        examples=["create a workflow", "add a security approval to the release workflow", "make the release workflow wait an hour longer"],
    ))


def _try(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_try_workflow",
        description=(
            "Follow a made-up case through a workflow or a draft: which steps would run and which would be skipped. Nothing is "
            "started. Give values by their path, such as {\"review.risk\": \"high\"}; the answer lists what else the way depends on. "
            "Use it to answer \"what happens if\", and to check a draft with a branch before you show it."
        ),
        category="workflows",
        parameters={"type": "object", "properties": {"workflow_id": _WHICH, "draft_id": _DRAFT,
            "values": {"type": "object", "description": "By path, such as {\"review.risk\": \"high\"}"}}, "required": []},
        permission_level="read",
        requires_confirmation=False,
        tags=[*_TAGS, "read"],
        examples=["what happens in the release workflow if the risk is high", "who has to approve an urgent change"],
    ))


def _offer(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_offer_workflow_start",
        description=(
            "Show the form that starts a workflow, under your reply, with the facts you know filled in. It starts nothing: the "
            "person reads it, fills in the rest and clicks Start. Give only what the person said or what you read; never guess."
        ),
        category="workflows",
        parameters={"type": "object", "properties": {"workflow_id": _WHICH, "facts": {"type": "object", "description": "By name"}},
                    "required": ["workflow_id"]},
        permission_level="read",
        requires_confirmation=False,
        tags=[*_TAGS, "start"],
        examples=["start the release workflow for pull request 12", "take pull request 12 live"],
    ))


def _deliveries(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_list_workflow_deliveries",
        description=(
            "List recent redacted inbound webhook delivery receipts for a workflow (status, outcome, error, run id, and "
            "whether it can be replayed). Read-only: never returns signing secrets or raw encrypted replay payloads."
        ),
        category="workflows",
        parameters={"type": "object", "properties": {
            "workflow_id": _WHICH,
            "limit": {"type": "integer", "description": "Maximum deliveries to return (1..100, default 20)"},
            "outcome": {"type": "string", "description": "Optional outcome filter such as rejected_payload or rejected_auth"}},
            "required": ["workflow_id"]},
        permission_level="read",
        requires_confirmation=False,
        admin_only=True,
        tags=[*_TAGS, "read", "webhooks"],
        examples=["why did the last webhook fail on the order workflow", "list recent webhook deliveries for release"],
    ))
