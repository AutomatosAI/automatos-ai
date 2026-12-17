# PRD-312: Chat, Rooms, Modules & Telemetry UX Coherence

**Status:** Draft (Handover Ready — Live AWS Evidence Attached)  
**Owner:** Dave Arthur / Gerard Kavanagh  
**Target Repos:** `AutomatosAI/automatos-ai` (Core) + companion prompt/skill wave in `AutomatosAI/automatos-enterprise`  
**Product Evidence:** `AutomatosAI/automatos-product` — `insights/2026-12-17-chat-rooms-modules-coherence-live-aws.md`  
**Target Personas:** `PER-05` (Kieran — Platform/SRE), `PER-06` (Raj — Eng Lead), `PER-03` (Nikhil — Startup CTO), `PER-04` (Claire — Product Lead)  
**Builds On:** `PRD-288` / `PRD-290` (Module Host), `PRD-289` (Rooms & `@mentions`), `PRD-300` (Dashboards & A2UI Tiles), `PRD-311` (Native Telemetry Tools & Conversational Observability)

---

## 1. Problem Statement & Live Evidence

Live AWS Enterprise verification on `dave-review-dev` (`Core v0.20.0`, `automatos.war-room 0.1.0`, Bedrock Claude Haiku 4.5, EKS `eu-north-1`, Amazon Managed Prometheus) proved that both **PRD-311 conversational telemetry** and **War Room EKS cluster readers** (`reader-kube` + `reader-observer`) work end-to-end when invoked via their exact internal choreography (`@Auto` inside an Incident room with the exact namespace named).

However, real operator usage exposed **six coherence and UX failures** that make Chat, Rooms, Modules, Boards, and Telemetry feel fragmented and brittle:

1. **Auto in `/chat` is blind to enabled workspace modules until reminded:** Asking *"create an incident for payments-worker"* triggered 0 tool calls and a generic refusal mentioning Jira/PagerDuty, even though `automatos.war-room` was ON and `war-room-watchkeeper` was assigned to Auto.
2. **Chat ↔ War Room ↔ Board are disconnected silos:** Auto has no tool to create/open a module Room from `/chat`. It created incident `d5e315c1` with `"room": "default"`, filed Board Task `#0001` with `linked_room: null`, and assigned `#0001` to `SRE Analyst` — whose accurate live diagnosis (`145` restarts) stayed stranded on `#0001` with no link back to War Room.
3. **Room `@mention` silence has zero UI affordance for replying to an agent's question:** `POST /api/rooms/{id}/messages` intentionally stays silent without `@mentions` (`D-019`), which is right for multi-human rooms — **but** Room messages have no **Reply** button, clicking Reply cannot auto-attach `@<Agent>`, and the composer placeholder never tells the user that agents only respond to `@mentions`.
4. **Specialist dead-ends & plain-text `@mentions`:** Addressing `@Observer` first stalled because `Observer` had no namespace discovery (`war-room-demo`) and wrote `@Kube` as plain text (which never wakes `Kube`; only `platform_ask_agent` does).
5. **Duplicate records, unpolled reads, premature status flips & raw schema error leaks:** Human-triggered runs created 3 duplicate incidents (`d5e315c1`, `105abf19`, `c868bddc`) and 2 duplicate tasks (`#0001`, `#0002`); `Kube` created an `incident` record itself and returned without polling reads; Auto set `status: "proposed"` with `0` `fix_proposal` records; and `platform_ask_human` leaked `"subject_type must be one of ('board_task', 'playbook_run', 'tool_call')"` into chat prose.
6. **Bedrock Haiku 4.5 telemetry-charting friction (`PRD-311`):** `orchestrator/services/dashboards/feeds/definition.py:127` (`UNKNOWN_KIND`) still says `"use automatos, module or tool."` (omitting `"datasource"`), trapping Haiku in 6 failed retries; and Prometheus multi-series chart end-labels truncate to `container` on every series.

---

## 2. Design Principles & Non-Negotiable Invariants

- **Preserve `D-019` multi-human room safety:** Plain unmentioned messages in a Room MUST NOT silently wake agents. Fixes belong in **explicit user affordances** (Reply button auto-inserting `@Agent`, quick-mention pills, clear silent-message cue), never implicit background eavesdropping.
- **Preserve Least Agency & RBAC (`PRD-289` / `PRD-290` / `PRD-311`):** Every new tool (`platform_create_room`, module-awareness summary, namespace discovery) runs strictly under the driving human's workspace permissions (`rooms:create`, `module:read`, etc.) and never leaks cross-workspace data or secret metadata.
- **Model-agnostic clarity:** Tool schemas, descriptions, and validation errors must be self-correcting on smaller/faster enterprise models (Bedrock Claude Haiku 4.5, Nova 2 Lite) on attempt #1 — never relying on hidden conventions.

---

## 3. Scope & User Stories

### Track A — Active Workspace Modules Awareness & `/chat` → Room Bridge (`automatos-ai`)

#### US-312-01: Active Workspace Modules Summary in Auto's System Prompt
- **Requirement:** When building Auto's system prompt in `/chat` (and Rooms), inject a compact, bounded **Active Workspace Modules** section listing each module currently `state == "on"` in the workspace:
  - `module_id`, display `name`, declared `record_types`, declared `room_kinds` (e.g. `automatos.war-room/incident`), and attached Auto skill names (e.g. `war-room-watchkeeper`).
- **Bounds & Security:** Cap at `<= 10` active modules / `<= 600` chars; include static manifest metadata only (never user record contents or secret metadata).
- **Acceptance Criteria:** Asking Auto in a fresh `/chat` *"can you open an incident for payments-worker?"* immediately discovers `automatos.war-room` and loads `war-room-watchkeeper` on Turn 1 without the user naming the module.

#### US-312-02: `platform_create_room` Platform Action (Core & Module Room Kinds)
- **Requirement:** Register a permission-gated platform action `platform_create_room` (`{title, room_kind?, member_agent_ids?, link_task_id?}`) backed by `services.rooms.kind_rooms.make_room`:
  - Supports core room kinds and active module room kinds (e.g. `automatos.war-room/incident`), automatically joining the workspace/module crew (e.g. Auto + Kube + Observer).
  - Enforces caller `rooms:create` permission and rejects inactive/disallowed module room kinds (`403`/`409`).
  - Returns `{room_id, title, room_kind, url: "/rooms?room=<room_id>", members}` so Auto renders a clean clickable jump-in link in `/chat`.
  - When `link_task_id` is provided (or when `platform_create_task` is called with `room_id`), populates `task.linked_room` and `incident.room` with the real Room UUID (never `"default"` or free text).
- **Parity:** Register across all platform action parity gates (`mcp-route-parity.json`, `page-manifest.json`, `frontend/lib/generated/page-manifest.ts`, `driver_aware_actions.py`, `session_tools.py`).
- **Acceptance Criteria:** Asking Auto in `/chat` *"open a War Room incident for payments-worker"* creates **one** Incident Room (`automatos.war-room/incident`), links both the `incident` record (`room = <uuid>`) and optional board ticket (`linked_room = <uuid>`), and returns a clickable `/rooms?room=<uuid>` link.

#### US-312-03: Clean `platform_ask_human` Schema & Error Hygiene
- **Requirement:**
  - Ensure `platform_ask_human`'s JSON schema explicitly constrains `subject_type` with `enum: ["board_task", "playbook_run", "tool_call"]` (and consider supporting `"module_record"` if module approvals/questions are desired, or clearly documenting when to ask directly in prose instead of calling `platform_ask_human`).
  - Prevent raw schema validation internals (`subject_type must be one of (...)`) from being prepended verbatim to user-facing replies when Auto already recovered or when the refusal is a malformed tool argument rather than a policy denial.

---

### Track B — Room Reply & `@mention` UX (`automatos-ai` Frontend)

#### US-312-04: Per-Message **Reply** Button with Auto-`@mention` for Agent Messages
- **Files:** `frontend/components/rooms/room-message.tsx`, `frontend/components/rooms/room-composer.tsx`, `frontend/components/rooms/room-view.tsx`.
- **Requirement:**
  - Add an accessible **Reply** action button on Room messages (always keyboard-focusable, visible on hover/focus and on touch devices).
  - Clicking **Reply** on any message sets `replyTo` in the composer (showing a dismissible `"Replying to <Author>: <snippet>"` bar above the textarea).
  - **When replying to an agent message** (and the user has `canMentionAgents`), automatically prepend and bind the structured `@<AgentName>` mention in `useMentionDraft` so hitting Enter immediately wakes that agent — preserving `D-019` because the user explicitly clicked Reply to that agent.

#### US-312-05: Clear Silent-Room Cue & Quick-Mention Agent Pills
- **Files:** `frontend/components/rooms/room-composer.tsx`, `frontend/components/rooms/room-view.tsx`.
- **Requirement:**
  - Update composer placeholder / helper footer when the room contains agents and the current draft has **zero** agent mentions:
    - Subtle muted helper line: `"No agent mentioned — only people will see this message."`
  - Show compact one-click agent mention pills above the composer (e.g. `@Auto`, `@Kube`, `@Observer` for rooms with `<= 5` eligible agents) so operators on desktop or mobile can target an agent in one click without memorizing `@` syntax.
  - Fix `/rooms/<uuid>` deep links to redirect cleanly to `/rooms?room=<uuid>` (instead of returning `404`).

---

### Track C — Telemetry Charting & Haiku 4.5 Reliability Polish (`automatos-ai`, `PRD-311` Follow-Up)

#### US-312-06: Fix Stale `definition.py` `UNKNOWN_KIND` Error & Telemetry Feed Tool Hints
- **Files:**
  - `orchestrator/services/dashboards/feeds/definition.py` (`UNKNOWN_KIND`, line 127)
  - `orchestrator/modules/tools/discovery/actions_dashboards.py` (`platform_show_dashboard_tile`, `platform_compose_dashboard`)
  - Update pinned unit test `orchestrator/tests/test_prd300_w1_feeds_definition.py` and `docs/runbooks/automatos-cli.md` §7 benchmark if MCP token counts shift.
- **Requirement:**
  - Update `UNKNOWN_KIND` to include `"datasource"` (e.g. `"The source of the feed '{key}' has the kind {kind}: use automatos, module, tool or datasource."`) and add a clear hint when `"datasource_id"` is mistakenly passed instead of `"connection_id"`.
  - Add a concise 1-line telemetry datasource feed example directly in `platform_show_dashboard_tile` and `platform_compose_dashboard` descriptions (`{"source": {"kind": "datasource", "connection_id": "<uuid>", "engine": "prometheus"|"loki", "query": "<PromQL/LogQL>", "range_seconds": 3600}, "shape": {"kind": "series"|"value"|"table"}}`), plus an explicit routing hint: *"For ONE figure, chart, or table in chat, call `platform_show_dashboard_tile` (not `platform_compose_dashboard`)."*
- **Acceptance Criteria:** Bedrock Claude Haiku 4.5 succeeds on **attempt #1** (zero schema retries) for both single inline Prometheus charts and multi-tile telemetry dashboards.

#### US-312-07: Readable Prometheus Series Legends & Right-Edge Chart Labels
- **Files:** `orchestrator/services/dashboards/feeds/datasource_runner.py` (or series label formatter) & frontend A2UI chart renderer.
- **Requirement:**
  - Format Prometheus series display names by prioritizing distinguishing workload labels (`pod`, `container`, `deployment`, `service`, `job`) over noisy scrape metadata (`instance`, `endpoint`, `scrape_job`), and drop common constant labels shared across all series in the chart (e.g. show `checkout-api` and `payments-worker` instead of `container=payments-worker, instance=kube-state-metrics.platf`).
  - Preserve **PRD-311 D7** strictly: when `allow_agent_read == false`, series labels MUST still mask to neutral `Series 1`, `Series 2`, ... before reaching the LLM or chart model.

---

### Track D — Companion `automatos-enterprise` War Room Hardening Checklist

To be landed alongside Core `PRD-312` in `AutomatosAI/automatos-enterprise`:

1. **Deduplicate human-triggered incidents (`modules/automatos.war-room/parts/crew/watchkeeper/SKILL.md`):**
   - Require `platform_list_module_records(module_id="automatos.war-room", type="incident")` before creating a new `incident` on **all** triggers (human and alert), reusing an existing open incident for the same service/pod rather than minting duplicates.
   - Do not transition an incident to `status: "proposed"` until at least one `fix_proposal` record has been created.
   - Clarify `/chat` vs Incident Room behavior: from `/chat`, open/link an Incident Room via `platform_create_room` rather than writing `"room": "default"` or assigning a disconnected board task to a non-War-Room agent.
2. **Restrict specialists from creating incidents & enforce polling (`parts/crew/kube.json`, `parts/crew/observer.json`):**
   - Explicitly instruct `Kube` and `Observer`: *"NEVER create an `incident` record — always use the `incident` UUID supplied by Auto or list existing open incidents."*
   - Explicitly instruct both specialists: *"Writing `@Kube` or `@Observer` in message text does NOT wake them — ALWAYS call `platform_ask_agent` to collaborate with another agent in the room."*
   - Require `Kube` to poll `platform_get_module_record(..., wait_seconds=15)` after submitting `read` records before ending its turn (matching `Observer`'s reliable pattern).
3. **Zero-friction single-namespace discovery:**
   - Allow `Observer` and `Kube` to inspect authorized workspace namespaces (via `service` records or workspace telemetry defaults when available) so single-namespace installs (`war-room-demo`) do not stall asking the operator *"which namespace?"*.

---

## 4. Suggested Implementation Waves

| Wave | Scope | Repo |
| --- | --- | --- |
| **Wave 1** | `US-312-06` (`definition.py` `"datasource"` error + tool hints) & `US-312-07` (Prometheus legend/end-label cleanup, D7 preserved) | `automatos-ai` |
| **Wave 2** | `US-312-04` (Room message **Reply** button + auto-`@mention`) & `US-312-05` (silent-room cue, quick-mention pills, `/rooms/<uuid>` redirect) | `automatos-ai` |
| **Wave 3** | `US-312-01` (Active Workspace Modules prompt summary), `US-312-02` (`platform_create_room` + room/incident/task linking), `US-312-03` (`platform_ask_human` schema & error hygiene) | `automatos-ai` |
| **Wave 4** | Track D (`war-room-watchkeeper/SKILL.md`, `kube.json`, `observer.json` + re-pack `automatos.war-room 0.2.0`) | `automatos-enterprise` |

---

## 5. Verification Plan

1. **Unit & Contract Tests (`automatos-ai`):**
   - Prompt builder test verifying Active Workspace Modules summary appears when a module is `on` and disappears when `off`.
   - `platform_create_room` RBAC, module room-kind gating, and parity contract tests (`test_prd143_manifest_parity.py`, `test_prd299_w1_mcp_route.py`, `test_prd302_w4_benchmark.py`).
   - Vitest component tests for `RoomMessage` Reply button auto-inserting `@Agent` and `RoomComposer` silent-room helper cue.
   - `definition.py` `"datasource"` error message + `datasource_id` hint + Prometheus series label formatter (both `allow_agent_read=true` readable labels and `allow_agent_read=false` D7 `Series 1..N` masking).
2. **Live AWS Enterprise Regression (`dave-review-dev`):**
   - Repeat Dave's exact 3 natural journeys on Bedrock Claude Haiku 4.5:
     1. `/chat`: *"graph me live cluster telemetry"* → attempt #1 inline chart with readable `checkout-api` / `payments-worker` labels.
     2. `/chat`: *"create an incident for payments-worker"* → Auto discovers War Room on Turn 1, opens one Incident Room, links 1 incident + 1 task, zero raw tool errors.
     3. Incident Room: click **Reply** on an agent question → auto-mentions agent, wakes it cleanly, zero duplicate incidents, live `reader-kube` + `reader-observer` reads answered in one pass.
