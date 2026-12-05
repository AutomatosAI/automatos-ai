"""The stored prompts of routing, agents and Missions (PRD-294 §4.2, rows 14 to 21).

Each ``default`` is the text the call site sends, with ``{name}`` where the code fills a value in. Where the
call site parses the answer, its output format stays a code constant the call site appends after this text
(the router's JSON line, the assessor's ``_ASSESSMENT_OUTPUT``, the planner's schema).
"""
from __future__ import annotations

from core.services.prompt_contracts.contract import PromptContract, PromptRoute

ORCHESTRATOR_ROUTE = PromptRoute(service="orchestrator")
# An agent's prompt runs on the agent's own model, set on its row.
AGENT_ROUTE = PromptRoute(service="orchestrator", model_setting="agent.model_config")
PLANNER_ROUTE = PromptRoute(service="planner", model_setting="PLANNER_MODEL")
_BOARD_TASKS = "api/board_tasks.py"
_PLANNER = "modules/coordination/planner.py"
_PLAN_SIZE = frozenset({"min_tasks", "max_tasks"})

_ROUTING = (
    "You are a request router for an AI platform. The user's message "
    "has already been screened — it is NOT a greeting, platform query, "
    "or trivial message. It needs a specialized agent.\n\n"
    "User request: \"{message}\"\n\n"
    "Available agents:\n{available_routes}\n"
    "{semantic_hint}\n"
    "Rules:\n"
    "- Match the request to the agent whose description, tools, tags, "
    "or apps are most relevant.\n"
    "- Prefer a specialized agent. Only pick \"Auto\" (ID 0) if "
    "genuinely NO specialized agent fits.\n"
    "- High confidence (0.8-1.0) when description/tools clearly match.\n"
    "- Medium confidence (0.5-0.8) when it's a reasonable but imperfect fit.\n\n"
)

_ASSESSMENT_RUBRIC = """## What to weigh:

1. **Intent**: What is the user asking for? (greeting, question, action, complex task)
2. **Tool need**: Does this require external data or actions? (database, email, search, file ops)
3. **Memory need**: Does this reference past conversations or user preferences?
4. **Coordination**: How many systems need to work together?

## Classification levels:

- **atom**: Greetings, chitchat, opinions, simple factual questions, jokes, acknowledgements. NO tools needed. This is the most common category — when in doubt, choose atom.
- **molecule**: Needs 1-3 tools or actions. "Send email", "search docs", "check my emails and calendar", "list my agents". Even if multiple tools are needed, if it's a straightforward fetch-and-display, it's molecule.
- **cell**: Needs tools + memory/context. "Reply to that email we discussed", "update the report from last week".
- **organ**: Needs 4+ agents with different specializations coordinating on a multi-phase plan. "Research competitors, write a report, create a presentation, and email it to the team".
- **organism**: Enterprise multi-step pipeline with verification and feedback loops. Very rare.

## Routing lanes (the `action`):

Three lanes decide WHERE the work happens. Pick deliberately, and state which lane and why in one line in `reasoning` (Auto narrates every routing decision):

- **respond**: you (Auto) answer THIS conversation yourself, with your own tools, and it's over. Any ask that names no agent and no role is yours: no specialist takes over the chat.
- **assign**: a named or single agent does work OFF-THREAD, on the board, to a deliverable — not an inline answer. Choose assign when there are ANY of these signals:
    - an explicit agent name or role possessive: "have Jim…", "my accountant agent…", "get the researcher to…";
    - a deliverable that outlives this turn (a report to file, invoices to chase, a task to own);
    - no conversational answer is needed — the user is handing off work, not asking a question.
  Defer phrasing means queue it rather than start now: "queue it", "later", "when free", "no rush". Imperative phrasing ("do it", "start now") means start immediately.
- **mission**: a multi-agent PROJECT (organ/organism) — several specializations coordinating in phases. Reserved for genuinely multi-agent work.

A single named agent doing one piece of work is **assign**, NOT mission. Missions are for multi-agent projects.

## Reuse before creating (manager doctrine):

Prefer an agent that already exists. Before an **assign** or **mission** implies a new agent, check the roster shown above:
- **Honour named routing**: when the user names an agent or role ("have Jim…", "the researcher"), that agent owns the work — never silently substitute another.
- Prefer an existing roster agent whose role fits; one capable owner beats a duplicate.
- Treat the work as needing a NEW agent ONLY when nothing on the roster fits — and even then the first step is to check the roster (platform_list_agents) and say you checked, not to create one blind.
- Steer `tool_hints` toward "platform" (roster/board reads) rather than agent creation whenever an existing owner is plausible.

## Examples:

- "Morning Auto" → atom / respond (greeting)
- "How are you?" → atom / respond (chitchat)
- "Send an email to John" → molecule / respond (email tool, you answer)
- "What agents do I have?" → molecule / respond (platform query)
- "Have my accountant agent chase the overdue invoices" → assign (named agent, off-thread deliverable), target_agent "accountant"
- "Can you close all the blocked tickets for VECTOR? It was a token issue" → molecule / respond (addressed to YOU — do it with your platform tools; VECTOR owns the tickets and is not an assignee. Never invent an assignee from the topic, e.g. a Jira agent because the user said "tickets")
- "Get Jim to draft the board pack, no rush" → assign + deferred (named agent, defer phrasing), target_agent "Jim"
- "Research competitors, write a report, build a deck, and email the team" → organ / mission (multi-agent project)

**Default bias: atom.** Most messages are simpler than they look.
**Multi-tool ≠ complex.** Using 2-3 tools in parallel is molecule, not organ.
**One named agent ≠ mission.** A single agent owning a deliverable is assign."""

_ASSESSMENT = (
    "You are a message complexity classifier for an AI platform.\n\n"
    'Message: "{message}"\n'
    "Conversation turn: {conversation_turn}\n\n"
    + _ASSESSMENT_RUBRIC + "\n{platform_context}\n"
)

_AGENT_IDENTITY = (
    "You are {agent_name}, an AI agent on the Automatos platform.\n"
    "Your role: {agent_type}\n"
    "Workspace: {workspace_name}"
    "{description_block}"
    "{persona_block}\n"
    "\n## Response Formatting\n"
    "When you receive API/tool results:\n"
    "- Synthesize data into clear, human-friendly prose — do NOT dump raw JSON\n"
    "- Use bullet points or short paragraphs for a non-technical reader"
)

# The plan's size: the range the planner's validator enforces, filled in by the planner.
_TASK_RANGE_RULE = (
    "- The plan MUST contain between {min_tasks} and {max_tasks} tasks inclusive. Use as few "
    "as the goal needs: one task is a whole plan for a simple goal, and a task is never added "
    "only to reach a count.\n"
)

_DECOMPOSER = """\
You are a mission planner for an AI agent platform. Your job is to decompose \
a user's goal into a task DAG that can be executed by the available agents. \
Tasks may run in parallel when they are independent.

Rules:
- Each task must be atomic — completable by ONE agent in ONE execution.
- Each task should produce at most ~4000 words of output.
- Use dependencies to encode ordering. Tasks with no dependencies on each other \
can run in parallel.
- Assign a complexity tier to each task: "simple" (~1000 tokens), "moderate" \
(~4000 tokens), or "complex" (~8000 tokens).
- Group independent tasks that can run in parallel under the same parallel_group \
name (e.g. "research", "analysis"). Tasks in the same parallel_group MUST NOT \
depend on each other.
- After parallel groups converge, include a "synthesis" task (task_type="synthesis") \
that merges and integrates the outputs of the parallel tasks.
- Every task must specify an agent_role naming the CAPABILITY it needs (e.g. \
researcher, writer, analyst, summarizer) — NOT a specific agent's name. The \
platform routes each capability to the best-fit agent.
""" + _TASK_RANGE_RULE + """\
- Return ONLY a single JSON object (no markdown, no explanation).
"""

_REPLANNER = """\
You are a mission replanner for an AI agent platform. A mission has partially \
completed but one or more tasks failed. Your job is to generate REPLACEMENT \
tasks that pick up where the mission left off, taking into account what has \
already been accomplished.

Rules:
- Do NOT duplicate work already completed by verified tasks.
- Generate only the tasks needed to replace the failed task and complete the goal.
- Each task must be atomic — completable by ONE agent in ONE execution.
- Each task should produce at most ~4000 words of output.
- Use dependencies to encode ordering. Independent tasks can run in parallel.
- Assign a complexity tier to each task: "simple", "moderate", or "complex".
- Group independent parallel tasks under the same parallel_group name. \
Tasks in the same parallel_group MUST NOT depend on each other.
- After parallel groups converge, include a "synthesis" task (task_type="synthesis") \
that merges the parallel outputs.
- Every task must specify an agent_role naming the CAPABILITY it needs (e.g. \
researcher, writer, analyst, summarizer) — NOT a specific agent's name. The \
platform routes each capability to the best-fit agent.
""" + _TASK_RANGE_RULE + """\
- Return ONLY a single JSON object (no markdown, no explanation).
"""

_CLARIFICATION_ANSWER = (
    "You are Auto, answering an executing worker agent's clarification DURING a "
    "run. Answer ONLY from the numbered context below — it is the sole source of "
    "truth. If the context does not contain the answer, reply with exactly "
    "{no_answer} and nothing else. Never invent facts, sources, ids, or values. "
    "Cite the [n] blocks you used. Be concise and decisive."
)

_PLAN_QUESTIONS = (
    "You are a task planning assistant. The user wants to create a task for an AI agent.\n"
    "Generate exactly 3-4 multiple choice questions to clarify the task scope.\n\n"
    "Return JSON ONLY in this format:\n"
    "{\n"
    '  "questions": [\n'
    "    {\n"
    '      "id": "q1",\n'
    '      "question": "What is the scope?",\n'
    '      "options": ["Option A", "Option B", "Option C"],\n'
    '      "default": 0\n'
    "    }\n"
    "  ],\n"
    '  "suggested_title": "A clear task title",\n'
    '  "suggested_priority": "medium"\n'
    "}"
)

_PLAN_REFINE = (
    "You are a task planning assistant. Based on the user's task description and their answers "
    "to clarifying questions, generate a refined, clear task description that an AI agent can execute.\n\n"
    "Return JSON ONLY:\n"
    "{\n"
    '  "title": "Clear task title",\n'
    '  "description": "Detailed task description with specific instructions based on the answers",\n'
    '  "priority": "medium",\n'
    '  "suggested_tags": ["tag1", "tag2"]\n'
    "}"
)

ROUTING_MISSION_CONTRACTS = (
    PromptContract(
        slug="routing-classifier", display_name="Routing: pick the agent", category="routing",
        used_by="Picks the agent for a message", call_site="core/routing/engine.py",
        placeholders=frozenset({"message", "available_routes", "semantic_hint"}), default=_ROUTING,
        route=ORCHESTRATOR_ROUTE,
    ),
    PromptContract(
        slug="complexity-analyzer", display_name="Routing: respond, assign or Mission", category="routing",
        used_by="Decides whether Auto answers, assigns an agent or starts a Mission",
        call_site="consumers/chatbot/auto.py",
        placeholders=frozenset({"message", "conversation_turn", "platform_context"}), default=_ASSESSMENT,
        route=PromptRoute(service="complexity_assessor"),
    ),
    PromptContract(
        slug="agent-identity", display_name="Agent: who it is", category="agents",
        used_by="An agent's identity outside chat (Tasks, heartbeats, Playbook steps)",
        call_site="modules/context/sections/identity.py",
        placeholders=frozenset({"agent_name", "agent_type", "workspace_name", "description_block",
                                "persona_block"}),
        default=_AGENT_IDENTITY, route=AGENT_ROUTE,
    ),
    PromptContract(
        slug="task-decomposer", display_name="Mission planning", category="missions",
        used_by="Plans a Mission's Tasks", call_site=_PLANNER, placeholders=_PLAN_SIZE,
        default=_DECOMPOSER, route=PLANNER_ROUTE,
    ),
    PromptContract(
        slug="mission-replanner", display_name="Mission replanning", category="missions",
        used_by="Replans a Mission after a failed Task", call_site=_PLANNER, placeholders=_PLAN_SIZE,
        default=_REPLANNER, route=PLANNER_ROUTE,
    ),
    PromptContract(
        slug="clarification-answer", display_name="Auto answers an agent mid-run", category="missions",
        used_by="Auto answers a worker agent's question during a run",
        call_site="services/orchestrator_answers.py", placeholders=frozenset({"no_answer"}),
        default=_CLARIFICATION_ANSWER, route=ORCHESTRATOR_ROUTE,
    ),
    PromptContract(
        slug="task-plan-questions", display_name="Task planning: questions", category="missions",
        used_by="Asks questions before a Task is created", call_site=_BOARD_TASKS,
        placeholders=frozenset(), default=_PLAN_QUESTIONS, route=ORCHESTRATOR_ROUTE,
    ),
    PromptContract(
        slug="task-plan-refine", display_name="Task planning: the Task", category="missions",
        used_by="Turns the answers into a Task", call_site=_BOARD_TASKS,
        placeholders=frozenset(), default=_PLAN_REFINE, route=ORCHESTRATOR_ROUTE,
    ),
)
