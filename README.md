<div align="center">

# Automatos AI

### The open-source AI Operating System

**Auto, one assistant, runs a team of AI agents on your own machine: any model, 1,500+ apps with your own Composio key, no Automatos account or licence key.**

Apache-2.0 end to end. Runs on your own machine with no Automatos account. Hosted beta opens November 2026.

<sub>You bring your model key, and a Composio key if you connect apps. The iPhone app uses Apple and Expo for notifications and updates.</sub>

[![GitHub stars](https://img.shields.io/github/stars/AutomatosAI/automatos-ai?style=flat&logo=github)](https://github.com/AutomatosAI/automatos-ai/stargazers)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Discussions](https://img.shields.io/github/discussions/AutomatosAI/automatos-ai?logo=github)](https://github.com/AutomatosAI/automatos-ai/discussions)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/AutomatosAI/automatos-ai)

[Quick start](#quick-start-local-edition) · [Self-hosting guide](docs/getting-started/self-hosting.md) · [Docs](docs/README.md) · [Discussions](https://github.com/AutomatosAI/automatos-ai/discussions) · [Hosted beta: join the waitlist](https://studio.automatos.app/#waitlist)

</div>

https://github.com/user-attachments/assets/8e02444e-f05e-439c-a718-b4032ba7790e

<p align="center"><sub>Illustrative · earlier build (4 October 2026)</sub></p>

---

Automatos is an operating system for AI work. You talk to one assistant, **Auto**, and it hands the work to specialised agents, equipped with skills, tools and knowledge, that produce real **Deliverables**: reports, code, content, analysis. Run it yourself with `make up`, bring any model (paid APIs, free hosted open models, or your own Claude Code subscription), and keep your agents, data and Deliverables on infrastructure you control.

## Three ways in

- **Run it yourself** (the local edition). Two commands, then http://localhost:3000 with no login:

  ```bash
  git clone --depth 1 https://github.com/AutomatosAI/automatos-ai.git && cd automatos-ai
  make up                # writes .env with three random secrets, then → http://localhost:3000, no login
  ```

- **Lightweight tryout (`:lite`, 3 containers).** Want a smaller local footprint (`postgres` + slim `backend` built locally from `orchestrator/Dockerfile.lite` + `frontend`, `<500 MB` combined compressed image footprint and `<30 s` cold container boot once built, MCP-In on by default, omitting Redis/Qdrant/MinIO/workspace-worker)? See the [Personal `:lite` section](docs/getting-started/self-hosting.md#personal-lite-profile-3-containers) and run `make env && docker compose -f docker-compose.lite.yml up -d`.

- **Step by step.** New to Docker, or on Windows? [SETUP.md](SETUP.md) walks through every step for macOS, Linux and Windows (WSL2).
- **Hosted.** Automatos Studio is the same code run as a service. The hosted beta opens November 2026: [join the waitlist](https://studio.automatos.app/#waitlist).

**Talk to Gerard, who built it:** [book a call](https://cards.automatos.app/?ref=readme).

## What works today, and what isn't ready yet

*As of 18 November 2026.* **The local edition is Apache-2.0 end to end and runs with no Automatos account.**
You bring your own AI model key. App connections go through Composio, with your own Composio key.

| | Status |
|---|---|
| Local edition: free and open source on your own machine (`make up`, no login, no licence key) | `LIVE` |
| Hosted Studio | `BUILDING NOW` · beta opens November 2026 · [join the waitlist](https://studio.automatos.app/#waitlist) |
| Automatos Go, the iPhone app | `IN BETA` · TestFlight beta · App Store next |
| Themes (Play, HUD): one theme restyles the web app and the phone app | `LIVE` on web · `IN BETA` on the phone |
| Social posts wait for your approval | `LIVE` |
| Board work can be set to ask first | `LIVE` |
| Money actions are off by default | `LIVE` |
| Approve with Face ID in the iPhone app | `IN BETA` |
| Proactive Auto: Auto suggests the next job; it starts only when you tap Start | `BUILDING NOW` · in testing |
| Tool choice that learns from how tools are used | `BUILDING NOW` · we switch it on only when it beats plain search by 5 points in our test |
| Partner themes | `BUILDING NOW` |
| Automatos for Shopify | `BUILDING NOW` |
| Automatos Go on Android | `NEXT, WITH THIS FUNDING` |
| Company sign-in, SOC 2, the enterprise edition | `NEXT, WITH THIS FUNDING` |
| Auto Live voice calls | `NEXT, WITH THIS FUNDING` |
| Microsoft Teams | Not built |

<details>
<summary><strong>What a local install talks to</strong></summary>

- **Your model provider**, with your own key.
- **Composio**, only if you connect apps, with your own Composio key.
- **Automatos's theme withdrawal list**, read once an hour with no account or credentials, so a theme version Automatos withdraws stops running on your install too. Set `THEME_REVOCATIONS_URL=` to empty in `envs/api.local` to switch it off.
- **Automatos Cloud's Marketplace**, only when an owner or admin presses **Sync with Automatos Cloud**: pull only, with no account, workspace or install id. Set `AUTOMATOS_CLOUD_URL=` to empty in `envs/api.local` to switch it off.
- **For the iPhone app, Automatos Go:** Expo (app updates, checked at each launch, and the push relay), Apple (notifications, only if you turn them on), and crash reports to Automatos (scrubbed; on by default, and you can switch them off in Settings).

The local edition sends no usage telemetry.

</details>

## Why an operating system?

Most agent frameworks give you a library. Automatos gives you the whole machine:

| An OS has… | Automatos has… |
|---|---|
| A shell | **Auto** — one chat that routes your request to the right agent, tool, Workflow or Playbook |
| Processes | **Agents** — each with its own model route, persona, skills and metrics |
| Programs | **Workflows** — deterministic, versioned YAML automations with signed webhooks, transforms, branching, approvals and zero-token actions; **Missions** — non-deterministic multi-agent coordination on an open goal; **Playbooks** — lightweight repeatable agent sequences ([comparison guide](docs/concepts/missions-workflows-playbooks.md)) |
| A task manager | **Command Center** — the board, the calendar, live agent status and reports |
| A file system | **Deliverables** and **Knowledge** — RAG over your documents plus a Knowledge Graph |
| Drivers | **1,500+ tools** through Composio and **600+ models across 7+ providers** through one provider registry |
| An app store | **Marketplace** — ready-made agents, Playbooks, packages, skills and plugins: 100+ agents, 20+ Playbooks, 400+ skills and 70+ plugins in the hosted Studio marketplace; 14 agent templates, 5 Playbooks and 3 packages in a fresh local install, plus the open library of 140+ skills to import |

## One codebase, two editions

| Edition | What it is |
|---|---|
| **Local edition** | Clone the repo, set three secrets, `docker compose up`. No login, one workspace, one operator; Postgres + pgvector, Redis and MinIO in the stack; agents can act on files on your own machine through the workspace-worker, and your own Claude Code sessions can be agents. Bring your own keys — paid (OpenRouter, OpenAI, Anthropic, DeepSeek, …), free (NVIDIA's hosted open models) — and, optionally, your own Composio key. [QUICKSTART.md](QUICKSTART.md) · [self-hosting guide](docs/getting-started/self-hosting.md) |
| **Hosted edition** | Automatos Studio — the same code run as a service, opening as a beta in November 2026 ([join the waitlist](https://studio.automatos.app/#waitlist)): accounts, workspaces, teams and plans on top of it. |

The edition is a runtime flag (`AUTH_EDITION=local|saas`). Product capability is not gated: every agent, tool, Workflow, Playbook, Mission, PDLC Studio and Deliverable feature in the code runs in the local edition. Session mode (your own Claude Code as an agent runtime) is local-only by design.

<p align="center">
  <strong>Marketplace agents &middot; 1,500+ Composio tool integrations (bring your own key) &middot; 600+ LLMs across 7+ providers through OpenRouter, direct keys, or NVIDIA for free &middot; Your own Claude Code as an agent &middot; Reusable skills</strong>
</p>

<br>

## One OS, any interface

One workspace and one Auto, with the same agents, Knowledge and Deliverables, wherever you reach them: the web app, a theme you choose, your voice, or your phone.

**Studio** is the web app in this repository (`frontend/`), where you set up and run your workforce: the screens further down this page.

**Themes** redraw Studio. A theme is one `.autotheme` package with its own frame and pages, colours, fonts and mascot, *looks* you tune and save, and a layout for a phone's width. Install one in **Settings › Appearance › Themes**; each member chooses their own. Automatos makes two:

<table>
  <tr>
    <td><img src="docs/assets/showcase/play-1440-chat-ember.png" width="560" alt="Play on a desktop: a chat with Auto, the mascot, beside the reply"></td>
    <td><img src="docs/assets/showcase/play-390-chat-ember.png" width="162" alt="Play on a phone: the same chat in Play's phone layout"></td>
  </tr>
  <tr>
    <td colspan="2"><strong>Play</strong>: warm, with Auto as a mascot (the Ember design).</td>
  </tr>
  <tr>
    <td><img src="docs/assets/showcase/hud-1440-chat-arc.png" width="560" alt="HUD on a desktop: a mission-control console around the chat, with agents, the mission and what needs you"></td>
    <td><img src="docs/assets/showcase/hud-390-chat-arc.png" width="162" alt="HUD on a phone: the console's phone layout with Hold to talk"></td>
  </tr>
  <tr>
    <td colspan="2"><strong>HUD</strong>: a mission-control console (the Command design).</td>
  </tr>
</table>

**Voice.** Hold the microphone button and ask: your browser hears you, the words go to Auto, and the reply is spoken. That works on every plan and in both editions. **Auto Live**, a real-time voice call with Auto, is not ready yet ([status](#what-works-today-and-what-isnt-ready-yet)): its web code is in this repository and runs on Retell, which the local stack doesn't set up. Auto says it is an AI once per browser session for a quick ask, and at the start of an Auto Live call. The voice button sits in Studio's chat box, and every theme can place it through the theme SDK (Play and HUD do). Auto answers in the language you write or speak; a quick ask listens and speaks in your browser's language. Auto's natural voice, which the server runs itself (Kokoro, on CPU), can speak nine languages: the phone and the web's quick ask speak with it where the server runs it, and use the device's or the browser's own voice otherwise. Automatic language detection, for speaking in any of about 100 languages without choosing first, is planned and needs a GPU server: it is not built yet ([PRD-269](docs/PRDS/PRD-269-AUTOMATIC-LANGUAGE.md)).

<p align="center">
  <img src="docs/assets/showcase/hud-1440-voice-listening-arc.png" alt="HUD listening to a question by voice, with Mic live and the AI voice assistant caption" width="720">
</p>

**Automatos Go** is the phone app ([AutomatosAI/automatos-go](https://github.com/AutomatosAI/automatos-go), iOS first, in beta): chat with Auto, the Command Center, push notifications for a question, an approval or a review that needs you, and hold-to-talk voice in English and Portuguese (Brazil), in three styles: Studio, Play and HUD. By default the app follows the theme you choose in Studio and paints its phone skin: the theme's colours, fonts and mascot.

<p align="center">
  <img src="docs/assets/showcase/go-play-chat-laptop.jpg" alt="Automatos Go in Play: Auto's pick of three light laptops for travel" width="200">
  &nbsp;
  <img src="docs/assets/showcase/go-play-shelf-blog.jpg" alt="Automatos Go in Play: the shelf, with the blog posts Auto wrote" width="200">
</p>

**Make your own theme** with the [Automatos Design Kit](https://github.com/AutomatosAI/automatos-design-kit) (Apache-2.0): the command line that packs and checks a theme, a browser harness, the guides, and Play and HUD as worked examples. A theme is built against the theme SDK, which Automatos serves at run time (1.2.0; its types install from `https://widgets.automatos.app/theme-sdk/v1/theme-sdk.tgz`), and a version Automatos reviews can carry a signature from the theme-signing key this server ships, checked before it installs. Guides: [themes](docs/themes/_index.md) · [voice](docs/voice/_index.md).

<br>

## Talk to your agents

One chat, routed to the right agent. The conversation stays where you left it across pages and reloads, opens several conversations as tabs, and a reply finishes even if the browser leaves mid-answer. Auto works in the open: its thinking streams into a collapsible block that gives way to the answer, every tool call stays visible as a line in the activity trail, and when it files a ticket for another agent it can wait, re-check, and report back in the same thread. Quick actions jump straight into coding, creating agents, managing knowledge, or building Playbooks. Or hold the microphone beside Send and ask out loud: Auto's reply is spoken, and the exchange stays in the conversation like a typed one.

<p align="center">
  <img src="docs/assets/01-Chat.png" alt="Chat Interface" width="800">
</p>

<br>

## Manage your AI workforce

A fresh local install starts with five agents: Auto, a Brand Designer and a starter team of Researcher, Writer and Analyst. A new hosted workspace starts with Auto and a Brand Designer; Auto builds the rest of your team during onboarding, from a package or from scratch. More ready-made agents wait in the built-in marketplace — install what you need, when you need it: a fresh local install seeds 14 agent templates (12 Shopify specialists, a Social Media Director and a Brand Designer), and the hosted Studio marketplace holds 100+. Each agent has its own model route, capabilities, persona, and performance metrics. An agent is either an **API agent** (a model route you chose for it) or a **session agent** (your own Claude Code, Codex or GitHub Copilot CLI on your machine, below); you mix them freely on the same board.

<p align="center">
  <img src="docs/assets/02-Agents.png" alt="Agent Management" width="800">
</p>

<br>

## Your own Claude Code, managed

Session mode turns your Claude Code subscription into an agent runtime — without an API key and inside Anthropic's terms. Pair a small host process on the machine that holds your repositories, give an agent the runtime *Claude Code session*, and Automatos becomes the manager above it:

- **Auto files the tickets; the board tracks them.** A ticket for a session agent is claimed by your host, runs as a real interactive Claude Code session under your own login, and lands like any other agent's work: files become Deliverables, the session log becomes the task report, and a permission question the session asks surfaces as an approval card.
- **The agent's persona and skills ride into the session.** What you configured on the agent is what the session is told; playbook steps and mission tasks reach session agents through the same ticket lane.
- **The Runtime Canvas.** Pick a session agent in the chat and the Canvas opens full-screen: a file explorer on the agent's workspace folder on the left, and on the right a terminal in which the host has already launched that agent's own Claude Code session — resumed if it exists. You type alongside it.
- **Your folders, your rules.** The host only runs sessions inside directories you registered; a git repository gets a worktree per ticket; sessions never push. The Claude Code binary is never modified, no token is ever touched or stored, and `-p` and `--bare` are never used.

<p align="center">
  <img src="docs/assets/09-Runtime-Canvas.png" alt="Runtime Canvas — the agent's own Claude Code session beside its files" width="800">
</p>

<p align="center">
  <img src="docs/assets/08-Session-Mode.png" alt="Session mode — pair a Claude Code host" width="800">
</p>

<br>

## 1,500+ tool integrations

Connect your agents to GitHub, Slack, Jira, Stripe, Shopify, Datadog, Notion, HubSpot, and 1,500+ more through the Composio catalogue. Browse, install, and assign integrations to specific agents from a single dashboard — no glue code, no per-tool SDKs. In the local edition this needs your own `COMPOSIO_API_KEY`; without one the Tools page says so and the native platform tools keep working.

<p align="center">
  <img src="docs/assets/03-Marketplace-tools.png" alt="Community Marketplace" width="800">
</p>

<br>

## Tools chosen by meaning, not by menu

An agent with 200+ built-in platform actions cannot be handed all of them on every turn. Before the prompt is assembled, the platform embeds your message and ranks the action catalogue by semantic similarity, so the model is offered the handful of tools that fit what you asked — one ranking per turn, shared by every surface that needs it, cached, and never replaced by the full list when the embedding is slow. Selections and outcomes are recorded for the Intent Graph, a learned layer, seeded from example utterances, that ranks by what worked for phrasings like yours. It records today and does not route yet: it is off by default (`TOOL_ROUTING_GRAPH=false`) and switches on only after it beats plain search by 5 points in the uplift test (`orchestrator/evals/operating_graph_uplift.py`).

## Packages — a ready-made team in one install

A package installs a team in a single step: its agents, each with its skills and tools, plus the Playbooks and report templates it needs. Each agent takes its template's model when this workspace can call that model, else the workspace's default, and the install says which. A model the package names is not installed, since nothing needs to be: the install says whether its provider still needs a key. Three ship in every edition: **Socials** (a Social Media Director and a Brand Designer with five Playbooks), and two Shopify packages, **Shopify Management** (4 agents) and **Shopify Development** (3), drawn from 12 Shopify agent templates. The open skills library adds 21 Shopify skills.

## Reusable skills

Skills are portable, versioned capability packs — a system prompt, a set of tools, and an output contract. The open [automatos-skills](https://github.com/AutomatosAI/automatos-skills) library holds 140+ of them, ready to import, and 12 ship built in; the hosted Studio marketplace has 400+. Drop *Sentinel* onto a security agent, *Scout* onto a research agent, or write your own. One skill, any agent, instantly productive. For a session agent the same skills are rendered into its Claude Code session.

## Paid, free, or on your subscription — one router

Every model provider is a route in one registry, and a model is chosen *per route*. Wherever a model is chosen, for an agent or for Auto, one popup lists the catalogue grouped by provider, with each route's own price: *Kimi K3 · NVIDIA* is free, *Kimi K3 · OpenRouter* is $3 / $15 per million tokens. The providers you hold a working key for come first; the others say what a key would add. Choosing a model saves its route on the agent, and the runtime calls that route: a free route is never silently rerouted to a paid one when it is busy. Keys and models live in one place, **Settings → Models**.

- **OpenRouter** — one key, 400+ models, priced per call — and web search for every model your agents run on ([web access](QUICKSTART.md#what-you-get-in-the-local-edition): reading pages needs no key at all).
- **Direct keys** — OpenAI, Anthropic, Google, DeepSeek, Azure OpenAI, AWS Bedrock, Grok / xAI.
- **NVIDIA** — the hosted open models on build.nvidia.com (Kimi, DeepSeek, Nemotron, Llama, Mistral, …) at no charge, under NVIDIA's trial terms and rate limit; the key is your own agreement with NVIDIA.
- **Your Claude Code subscription** — as a session agent, not as an API.

Mix cheap models for heartbeat work with frontier models for reasoning, and see what each route did and cost per request.

<br>

## Command Center

See your entire AI workforce at a glance: live agent status, the board as a queue (Inbox → Assigned → In Progress → Review → Done), scheduled routines, and agent reports. Dragging a ticket to In Progress or pressing Run Now is the approval. The calendar shows heartbeats and schedules, board deadlines on the grid, and lets you or Auto schedule a board task for later — it is filed on the board when it fires.

<p align="center">
  <img src="docs/assets/04-Command-Center.png" alt="Command Center" width="800">
</p>

<p align="center">
  <img src="docs/assets/10-Calendar.png" alt="Command Center — calendar" width="800">
</p>

<br>

## Full cost visibility

Every call is recorded with the provider that served it and how it bills — a paid API route, a free NVIDIA route, a Claude Code subscription session, an embedding, a rerank. Analytics shows cost by provider, spend by lane (chat, board tickets, missions, heartbeats, retrieval), cost by agent for the selected period, cost by route over time, cache reads, failed calls, and a monthly projection. A session agent shows the tokens it used and "plan" instead of a dollar figure it never spent.

<p align="center">
  <img src="docs/assets/05-Analytics.png" alt="Analytics Dashboard" width="800">
</p>

<br>

## Knowledge bases with a graph

Upload documents, sync folders from Dropbox and cloud storage (the cloud connectors run through Composio), and let the platform chunk, embed, and index everything automatically. Your agents get RAG-powered access to your knowledge base — on pgvector in the local edition, on S3 Vectors in the hosted one — plus the Knowledge Graph built from it (entities, relationships, clusters), a CodeGraph of your repositories, and the memory layer, each with its own tab.

<p align="center">
  <img src="docs/assets/06-Knowledge.png" alt="Knowledge Bases" width="800">
</p>

---

## Core capabilities

| Capability | What it does |
|---|---|
| **Universal Router** | Five-tier routing (your override, cache, rules, semantic similarity, LLM) sends each message to the best-matching agent or workflow |
| **Semantic tool selection** | Ranks the action catalogue against each message before the prompt is built. The learned layer, the Intent Graph, records which tools worked today and switches on only after a measured uplift over plain search (off by default) |
| **Session mode** | Your own Claude Code sessions as agents — tickets, persona, skills, Deliverables, approvals, and a Canvas terminal (local edition) |
| **Provider registry** | One registry of model providers; models chosen per route with per-route prices; paid, free and subscription side by side |
| **Workflows, Missions & Playbooks** | **Workflows** run deterministic, versioned YAML state machines (signed webhooks, transforms, branches, multi-day approvals, signals and zero-token Composio actions); **Missions** coordinate agents dynamically on open goals; **Playbooks** chain lightweight repeatable agent steps ([guide](docs/concepts/missions-workflows-playbooks.md)) |
| **PDLC Studio** | Spec- and intent-driven product delivery: requirements to executable specs, sandboxed coding runs, risk-tiered attestations, PR review, and compound learnings back into living repo context |
| **Calendar & board** | The board is the work queue; the calendar shows routines, deadlines and scheduled tickets |
| **Prompt Optimisation** | Score system prompt versions against live traffic, generate an optimised candidate, and activate or roll back a version yourself (hosted edition) |
| **Workspace Execution** | Sandboxed environments where agents run code, manage files, and interact with Git repos |
| **Cost analytics** | Every call tagged with provider and billing; cost by provider, lane, agent and route |
| **Multi-Tenancy** | Full workspace isolation in the hosted edition — each team gets their own agents, data, and configuration |
| **Plugin System** | Extend agents with skills, plugins, and custom tools from the marketplace or your own repos |
| **Installable themes** | `.autotheme` packages that redraw the web app, each member choosing their own, with looks and a phone skin; built with the [Design Kit](https://github.com/AutomatosAI/automatos-design-kit) |
| **Voice** | Hold-to-talk quick ask in the browser on every plan and edition; Auto's self-hosted natural voice in nine languages; Auto Live real-time calls: not ready yet (`NEXT, WITH THIS FUNDING`); automatic detection of about 100 spoken languages planned (needs a GPU, not built) |

---

## Quick start (local edition)

> **New to Docker, or on Windows?** [SETUP.md](SETUP.md) walks through every step for macOS, Linux and Windows (WSL2), and an AI coding agent can follow it for you: *"Install Automatos by following SETUP.md"*. Prefer nothing to install? The hosted edition opens as a beta in November — [join the waitlist](https://studio.automatos.app/#waitlist).

```bash
git clone --depth 1 https://github.com/AutomatosAI/automatos-ai.git
cd automatos-ai
make up                 # writes .env with POSTGRES_PASSWORD, REDIS_PASSWORD and API_KEY generated, pulls the images
                        # CI published for this commit (about 1.3 GB), then starts the stack
```

`make up` needs Docker Engine 25 or later with Docker Compose 2.24.4 or later, and checks both first.
Then open http://localhost:3000 (API reference at http://localhost:8000/docs).
`make up` pulls instead of building: the first run downloads about 1.3 GB, about a
minute at 200 Mbit/s or three to four at 50 Mbit/s, and builds the database schema.
To update later: `git pull && make up`, which also brings the weekly rebuild with
fresh OS packages ([Updating](docs/getting-started/self-hosting.md#10-updating)).
No login. Add one model key and run the seeded *Two-minute brief* Playbook:

- `OPENROUTER_API_KEY` (400+ models), or `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `DEEPSEEK_API_KEY`;
- `NVIDIA_API_KEY` from build.nvidia.com runs the hosted open models for free: once the key works, NVIDIA's models are in the model popup;
- keys can also be added later under Settings → Models, where a key that works brings in its provider's models. When Auto cannot run on its model, the first key that works there moves Auto to that provider's suggested model.

To run your own Claude Code as an agent: set `CLI_RUNTIME_ENABLED=true` and `LOCAL_PROJECTS_DIR=/path/to/your/projects` in `.env`, `make up`, then Settings → Session mode → *Get a pairing code* and run the command it shows. Everything your agents write lands in one folder on your machine — `AUTOMATOS_WORKSPACE_DIR`, e.g. `/path/to/your/projects/deliverables` — which Deliverables → Explorer, the chat's Code mode and your sessions share. [QUICKSTART.md](QUICKSTART.md) is the short walkthrough; [docs/getting-started/self-hosting.md](docs/getting-started/self-hosting.md) covers every service, dial, session mode in depth, and what the local edition does not include.

---

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | Next.js 15, React, TypeScript, Tailwind CSS, shadcn/ui |
| Backend | Python 3.11, FastAPI, SQLAlchemy, Alembic |
| Data | PostgreSQL 16 with pgvector, Redis 7 |
| AI | One provider registry: OpenRouter, OpenAI, Anthropic, Google, DeepSeek, NVIDIA (free, trial), Azure OpenAI, AWS Bedrock, Grok; bring your own keys |
| Session runtime | A CLI host on your machine runs your own unmodified Claude Code sessions (local edition) |
| Object storage | S3 API — MinIO in the local stack, AWS S3 (+ S3 Vectors for RAG) in the hosted edition |
| Auth | None in the local edition (`AUTH_EDITION=local`); Clerk in the hosted edition |
| Runtime | Docker Compose (local); Railway (hosted) |

---

## Documentation

Platform documentation lives in [`/docs`](docs/README.md) — architecture, APIs, agents, Workflows, Playbooks, Missions, deployment. Most pages are generated from [DeepWiki](https://deepwiki.com/AutomatosAI/automatos-ai); the [Missions vs Workflows vs Playbooks guide](docs/concepts/missions-workflows-playbooks.md), the self-hosting guide, the [themes](docs/themes/_index.md) and [voice](docs/voice/_index.md) guides, the analytics cost-tracking note and the contributing guide are maintained by hand.

---

## Community

- **Questions, ideas and show-and-tell:** [GitHub Discussions](https://github.com/AutomatosAI/automatos-ai/discussions)
- **Bugs:** [open an issue](https://github.com/AutomatosAI/automatos-ai/issues/new/choose) — include your edition and what `make up` printed
- **Security reports:** privately, as [SECURITY.md](SECURITY.md) describes — never in a public issue

If Automatos is useful to you, a ⭐ helps other people find it.

## Contributing

New here? Look for issues labelled [`good first issue`](https://github.com/AutomatosAI/automatos-ai/labels/good%20first%20issue). See [CONTRIBUTING.md](CONTRIBUTING.md). Two things to know before the first PR:

- **Sign off every commit** (`git commit -s`). The `Signed-off-by:` trailer is your [Developer Certificate of Origin](https://developercertificate.org) attestation and the `dco` check verifies it on each pull request. There is no CLA; contributions are Apache-2.0 and ship in every edition.
- **Capability first, core second.** Skills, tools, MCP integrations, Playbooks and agent packages reach both editions unchanged and never conflict with core. Open an issue first for anything touching auth, storage, the tool router or a migration.

### Contributors

Thank you to everyone who has contributed to Automatos.

<a href="https://github.com/AutomatosAI/automatos-ai/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=AutomatosAI/automatos-ai" alt="Contributors to Automatos AI" />
</a>

---

<div align="center">

**[Star on GitHub](https://github.com/AutomatosAI/automatos-ai)** &middot; **[Read the Docs](docs/README.md)** &middot; **[Discussions](https://github.com/AutomatosAI/automatos-ai/discussions)** &middot; **[DeepWiki](https://deepwiki.com/AutomatosAI/automatos-ai)**

*Apache 2.0 &middot; Built by the Automatos AI team*

</div>
