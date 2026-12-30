# Missions vs Workflows vs Playbooks

Automatos has three ways to run multi-step work. They are complementary by design: choose the one that matches how deterministic the job needs to be.

## At a glance

| | **Workflows** | **Missions** | **Playbooks** |
|---|---|---|---|
| **Nature** | **Deterministic** state machine | **Non-deterministic** goal planner | Lightweight repeatable agent sequence |
| **Definition** | Versioned YAML (`services/workflow_engine/`, [PRD-320](../PRDS/PRD-320-WORKFLOWS.md) & [PRD-324](../PRDS/PRD-324-WORKFLOW-PRIMITIVES-AND-SAAS-WEBHOOKS.md)) | Dynamic DAG planned from a goal and adapted as agents work | Ordered prompt/agent steps (`workflow_recipes`) |
| **Triggers** | Manual, cron schedule, HMAC-signed inbound webhook, or event signal | Chat with Auto, Command Center, or scheduled kickoff | Manual, chat quick action, or schedule |
| **Control flow** | Explicit `when` guards, bounded `repeat` loops, safe expression transforms (`transform` stages), pauses for external signals, multi-day human approvals | Orchestrator dynamically delegates, retries, and re-plans across specialist agents | Linear step-by-step execution with shared scratchpad and redo |
| **LLM token cost** | **Zero tokens** for deterministic stages (webhooks, transforms, branches, direct Composio actions); invoke an LLM only in explicit `agent` stages | Model-driven planning and coordination throughout | Model-driven per step |
| **Best for** | Business-critical operations where every branch, retry, approval and payload contract must be predictable and auditable | Open-ended research, product discovery, writing, or complex multi-agent problem solving where the plan emerges as you go | Fast personal or team routines (e.g. a weekly brief, recurring content draft, or marketplace package routine) |

## Which one should I use?

1. **Need an inbound webhook, guaranteed field mapping, strict branching, human sign-off, or zero-LLM operational glue?**
   Use a **Workflow**. Examples: *receive a Shopify order webhook -> validate payload -> notify fulfilment -> email customer*; *wait for a production deployment approval -> trigger a release check*; *triage an incoming alert webhook -> route by severity*.
2. **Need several specialist agents to figure out how to achieve an open-ended goal?**
   Use a **Mission**. Examples: *research three competitors, synthesise positioning, and draft a launch memo*; *investigate a broad customer-churn pattern across documents and analytics*.
3. **Need a quick, repeatable sequence of agent prompts without webhook/branching plumbing?**
   Use a **Playbook**. Examples: *the seeded Two-minute brief*, *Socials weekly content pack*, or a simple 3-step research-and-summarise routine.

## Can they work together?

Yes — that is the intended pattern:

- A **Workflow** can invoke an **agent** stage (or trigger a Mission) for the parts that need judgement, while keeping webhooks, data transforms, approvals, and external API calls deterministic and zero-token.
- **PDLC Studio** uses structured specs, deterministic verification gates, and human approval checkpoints around coding agents — combining agentic execution with deterministic governance.

## For contributors

Build all new durable, webhook-driven, branching, or approval-gated automations on **`orchestrator/services/workflow_engine/` (Workflows)** rather than extending the legacy `workflow_recipes` (Playbooks) tables.
