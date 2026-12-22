# PRD-312: Chat, Rooms, Modules & Telemetry UX Coherence

**Status:** Core built. `US-312-04` / `US-312-05` in #2011; `US-312-01`, `-02`, `-03`, `-06` and the backend of `-07` in the PR that carries this line; the chart end labels of `-07` in #2020. Track D (`automatos-enterprise`) follows the core merge. The live journeys of §5.3 have not been run on this code.  
**Owner:** Dave Arthur / Gerard Kavanagh  
**Target Repos:** `AutomatosAI/automatos-ai` (Core) + companion release in `AutomatosAI/automatos-enterprise` (`automatos.war-room` `0.2.1` / `0.3.0`)  
**Product Evidence:** `AutomatosAI/automatos-product` (`#61`) — `insights/2026-12-17-chat-rooms-modules-coherence-live-aws.md`  
**Target Personas:** `PER-05` (Kieran — Platform/SRE), `PER-06` (Raj — Eng Lead), `PER-03` (Nikhil — Startup CTO), `PER-04` (Claire — Product Lead)  
**Builds On:** `PRD-256` (`F449` refusal honesty), `PRD-288` / `PRD-290` (Module Host), `PRD-289` / `PRD-303` (Rooms, `@mentions` & Product Rooms), `PRD-300` (Dashboards & A2UI Tiles), `PRD-311` (Native Telemetry Tools & Conversational Observability)

---

## 1. Problem Statement & Live Evidence

Live AWS Enterprise verification on `dave-review-dev` (`Core v0.20.0`, `automatos.war-room 0.1.0`, Bedrock Claude Haiku 4.5, EKS `eu-north-1`, Amazon Managed Prometheus) proved that both **PRD-311 conversational telemetry** and **War Room EKS cluster readers** (`reader-kube` + `reader-observer`) work end-to-end when invoked via their exact internal choreography (`@Auto` inside an Incident room with the exact namespace named).

However, real operator usage exposed **six coherence and UX failures** that make Chat, Rooms, Modules, Boards, and Telemetry feel fragmented and brittle:

1. **Auto in `/chat` is blind to enabled workspace modules until reminded:** Asking *"create an incident for payments-worker"* triggered 0 tool calls and a generic refusal mentioning Jira/PagerDuty, even though `automatos.war-room` was ON and `war-room-watchkeeper` was already attached to Auto (because `modules/context/sections/skills.py` injects skill L1 metadata, but `watchkeeper/SKILL.md:3` scoped itself strictly to *"Use in an incident room..."*, and Auto has no concise workspace-modules summary on either full or ATOM chat paths).
2. **Chat ↔ War Room ↔ Board are disconnected silos:** Auto has no `platform_create_room` tool to open a module Room from `/chat`. In the live `0.1.0` run (where `incident.room` was still `"type": "text"`), Auto wrote `"room": "default"` on incident `d5e315c1`, filed Board Task `#0001` with `linked_room: null`, and assigned `#0001` to `SRE Analyst` — whose accurate live diagnosis (`145` restarts) stayed stranded on `#0001`. In `0.2.0` (`records.json` upgraded `incident.room` to `FIELD_ROOM`), Core's `services/module_host/records/written.py:57-58` unconditionally refuses caller-supplied `room` values and only populates `FIELD_ROOM` from `current_room_turn()`, so creating an incident from `/chat` leaves `incident.room = null`.
3. **Room `@mention` silence has zero UI affordance for replying to an agent's question:** `POST /api/rooms/{id}/messages` intentionally stays silent without `@mentions` (`D-019`), which is right for multi-human rooms — **but** Room messages (`RoomMessageItem`) have no **Reply** button, `RoomComposer` drops `replyTo` on send, and the composer placeholder never explains that agents only respond to `@mentions`.
4. **Specialist dead-ends & plain-text `@mentions`:** Addressing `@Observer` first stalled because `Observer` had no authorized namespace discovery (`war-room-demo`) and wrote `@Kube` as plain text (which never wakes `Kube`; only `platform_ask_agent` does).
5. **Duplicate records, unpolled reads, premature status flips & raw tool-error leaks:** Human-triggered runs created 3 duplicate incidents (`d5e315c1`, `105abf19`, `c868bddc`) and 2 duplicate tasks (`#0001`, `#0002`); `Kube` created an `incident` record itself and returned without polling reads; Auto set `status: "proposed"` with `0` `fix_proposal` records; and `handlers_asks.py:84-143` returned raw validation strings without `OWNER_REASON`, leaking `"subject_type must be one of ('board_task', 'playbook_run', 'tool_call')"` into chat via `F449` `honesty_lines`.
6. **Bedrock Haiku 4.5 telemetry-charting friction (`PRD-311`):** `orchestrator/services/dashboards/feeds/definition.py:127` (`UNKNOWN_KIND`) still says `"use automatos, module or tool."` (omitting `"datasource"`), and `definition.py:116` (`UNKNOWN_KEY`) still omits `thresholds` and `alert`; additionally, Prometheus multi-series labels include noisy scrape metadata and `chart-cartesian.tsx` (`MARGIN.right = 56`) clips right-edge end-labels to ~7 characters (`container`).

---

## 2. Design Principles & Non-Negotiable Invariants

- **Preserve `D-019` multi-human room safety:** Plain unmentioned messages in a Room MUST NOT silently wake agents. Fixes belong in **explicit user affordances** (Reply button auto-inserting `@Agent`, quick-mention pills, clear silent-message cue), never implicit background eavesdropping.
- **Preserve `F449` / `PRD-256` refusal honesty:** Never weaken `orchestrator/consumers/chatbot/receipts.py:372-383` (`honesty_lines`). Every unsettled refused write MUST continue to surface in owner-friendly words via `OWNER_REASON` (`orchestrator/modules/tools/execution/owner_reasons.py`).
- **Preserve `F155` / `PRD-303` / `PRD-311` confidentiality & Least Agency:**
  - Suppress workspace module metadata whenever `keyed_turn() or nobodys_authority()` is true (`core.security.surface.keyed_turn` covers `widget_turn()` and `server_key_turn()`; `core.security.room_turn.nobodys_authority()` covers `PRD-303` `asked_by_an_end_user()` / `APP_MEMBER` turns and `in_a_later_room_run()`), and filter strictly by `services.module_host.visible.is_visible(state, viewer.role)`.
  - Sanitize all manifest-sourced text (module display names, room kind labels) before injecting into system prompts to eliminate prompt injection.
  - Preserve PRD-311 **D1** (no implicit telemetry datasource grants to specialist agents) and **D7** (neutral `Series 1..N` labels whenever `allow_agent_read == False` **OR** `maker_of(caller) is not None`).
- **Model-agnostic clarity:** Tool schemas, descriptions, and validation errors must be self-correcting on smaller/faster enterprise models (Bedrock Claude Haiku 4.5, Nova 2 Lite) on attempt #1 while staying within MCP `tools/list` token benchmark budgets (`test_prd302_w4_benchmark.py`).

---

## 3. Scope & User Stories

### Track A — Active Workspace Modules Awareness, `/chat` → Room Bridge & Ask Hygiene (`automatos-ai`)

#### US-312-01: Active Workspace Modules Summary in Auto's System Prompt (Full + ATOM Paths)
- **Files:**
  - `orchestrator/modules/context/sections/product_facts.py` (shared by both full `ContextService` and `orchestrator/consumers/chatbot/atom_prompt.py:81-115` so short `/chat` prompts like *"create an incident for payments-worker"* on the ATOM fast path also receive it)
  - `orchestrator/modules/context/sections/base.py` (`SectionContext`), `orchestrator/consumers/chatbot/service.py` (`_prepare_atom_path` & `_prepare_full_path` → `smart_chat.prepare` → `ContextService.build_context`)
  - Companion L1 skill frontmatter update in Track D (`modules/automatos.war-room/parts/crew/watchkeeper/SKILL.md:3` `description:`)
- **Requirement:**
  - **Viewer / Role Plumbing & Event-Loop Safety:** `product_facts(db, workspace_id)` and `SectionContext` do not currently carry viewer/role context (and `viewer_subject_id` is `None` in Rooms). Thread optional `driving_user_id` + `is_super_admin` (resolving workspace role via `handlers_module_pages.role_of_user` with local-edition anonymous-owner fallback) into `SectionContext` (full path) and `_prepare_atom_path` (running `product_facts(...)` inside `asyncio.to_thread` on the ATOM path so `states_for_workspace` never blocks the event loop).
  - **Token Budget (Prevent Silent Truncation):** `ProductFactsSection.max_tokens` is currently `480` (`product_facts.py:168`, sized for up to 40 helper names, truncating from the end). Place the Active Workspace Modules block **before** the 40-helper name list and bump `ProductFactsSection.max_tokens` (e.g. `480 → 680`) so active modules are never silently truncated in populated workspaces.
  - When `config.MODULES_ENABLED` is true and the workspace has at least one `state == "on"` module visible to the driving human (`orchestrator/services/module_host/visible.py:is_visible(state, viewer.role)`), include a compact **Active Workspace Modules** block listing up to 10 active modules (`<= 600` chars total):
    - `module_id` (validated identifier), sanitized single-line `name`, declared `record_types`, declared `room_kinds` (e.g. `automatos.war-room/incident`), and attached Auto skill names (e.g. `war-room-watchkeeper`).
  - **Prompt-injection defense:** Neutralize and single-line-quote every free-text manifest field (`name`, room kind `label`) using the same control-char/bracket/newline neutralization contract as `services/rooms/turn_input.py` (`NEUTRALISED` / `quoted`). Never include record contents, descriptions, or secret metadata.
  - **Confidentiality & zero-overhead gating:** Return `""` (zero tokens added) when `MODULES_ENABLED` is off, zero modules are `on`, OR whenever `keyed_turn() or nobodys_authority()` is true (`core.security.surface.keyed_turn` covers `widget_turn()` and `server_key_turn()`; `core.security.room_turn.nobodys_authority()` covers `PRD-303` end-user / `APP_MEMBER` turns and later room runs).
- **Acceptance Criteria:** Asking Auto in a fresh `/chat` (both full and ATOM paths) *"can you open an incident for payments-worker?"* immediately discovers `automatos.war-room` and loads `war-room-watchkeeper` on Turn 1 without the user naming the module; zero bytes leak on `keyed_turn()` or `nobodys_authority()` turns, and the block is never truncated when 40 helpers exist.

#### US-312-02: `platform_create_room` Platform Action & Server-Verified Chat → Room → Incident/Task Linking
- **Files & Registration Contracts:**
  - Action & handler: `orchestrator/modules/tools/discovery/actions_rooms.py` (or existing rooms actions module) + `handlers_rooms.py` + `platform_executor.py`
  - **Availability & RBAC:** Gate with `available=lambda: bool(config.ROOMS_ENABLED)` (matching `api/rooms.py:21,57`). Require a driving human (`_driving_user_id`; refuse headless/unattended callers) and check `rooms:create` via `handlers_module_pages.role_of_user` + `modules.policy.roles.workspace_has_permission(role, "rooms:create")` (with local-edition single-person owner fallback matching `workspace_permission.py:26-29`). Call `services.rooms.kind_rooms.make_room(...)`. Return platform-action refusal dicts (`{"success": False, "error": ..., "owner_reason": ...}`) on inactive/unknown module room kinds (`KindRefused`), missing permissions, or disallowed members.
  - **Mandatory CI & Security Parity Gates (exact):**
    - `orchestrator/core/security/server_key_excluded.py` (`A_PERSON_ONLY`) — because `POST /api/rooms` is `a-person-only` (`orchestrator/contracts/mcp-route-parity.json:510`), `platform_create_room` MUST be excluded from server keys (and **NOT** added to `orchestrator/services/session_tools.py`, which serves headless `runtime: cli` sessions with no driving human). Keep `mcp-route-parity.json:510` consistent with `test_prd299_w1_action_list.py` and `test_prd299_w1_route_parity.py`.
    - `orchestrator/scripts/check_hierarchy_gate.py` (`ALLOW_LIST`) — register `platform_create_room` so Core's mutating-action hierarchy gate CI check passes.
    - `orchestrator/modules/tools/discovery/room_reads.py` — classify `platform_create_room` in `STARTS_WORK_ELSEWHERE` (or `KEPT_OUT_OF_A_ROOM`) so agents inside an existing room cannot recursively spawn rooms (`test_prd289_w1_room_action_classes.py`).
    - `orchestrator/modules/tools/discovery/question_turns.py` — add `platform_create_room` to `REFUSED_ON_A_QUESTION` so how-to questions (*"how do I create an incident room?"*) never create rooms.
    - `orchestrator/modules/tools/discovery/driver_aware_actions.py` — register so `driving_user_id` is passed cleanly.
    - `orchestrator/consumers/chatbot/claims_backed.py` — add `"opened"` to `FAMILIES` backed by `_starts("create_room", "open_")`, and back `"linked"` on `create_room` **only when the receipt's effect confirms a task was actually linked** (e.g. `_says("linked")`) so an unlinked room creation can never falsely back `"I linked #0001"` (`F449`).
    - `orchestrator/contracts/page-manifest.json` (under the `chat` page `actions` array; neither `admin_only` nor `super_admin_only`) and regenerate `frontend/lib/generated/page-manifest.ts`.
    - `orchestrator/consumers/chatbot/auto.py` (`_PLATFORM_KEYWORDS`) and `orchestrator/core/seeds/utterances/` — add keyword/utterance routing seeds for `platform_create_room` (`test_prd232_us005_utterance_corpus.py`).
- **Server-Verified Linking Contract (Resolving `FIELD_ROOM` & Ticket Linking):**
  - **Bidirectional Ticket ↔ Room Linking (solely on `platform_create_room`):** Keep optional `link_task_id` strictly on `platform_create_room` (do **not** add `room_id` to `platform_create_task`, which is not in `DRIVER_AWARE_ACTIONS` and is exposed to server keys). Reuse `orchestrator/services/rooms/ticket_rooms.py` (`BoardTask.runtime_ref["linked_room_id"]` protected by `core/models/kept_runtime_keys.py` + `Chat.last_context["linked_task_id"]`, atomic `jsonb_set`, non-member redaction in `services/board_task_view.py:40-47`, and `TicketAlreadyHasRoom` conflict refusal so an already-linked task is never silently overwritten). Verify strictly that `link_task_id` belongs to the same workspace before linking.
  - **Resolving `incident.room` (`FIELD_ROOM`) from `/chat` (Core + Enterprise Split):** Core's `orchestrator/services/module_host/records/written.py:57-58` intentionally forbids callers from putting `room` inside `data` (Core fills `FIELD_ROOM` exclusively from `writer.room_id`). To allow `/chat` to open a War Room incident cleanly linked to its newly created Incident Room **without** weakening `written.py`'s client-input ban:
    - **Core (`automatos-ai` Wave 3):** Add a shared server-side room-verification helper and wire optional top-level `room_id: Optional[UUID]` **outside `data`** into **both** `orchestrator/modules/tools/discovery/handlers_module_records.py` (`platform_create_module_record`) and `orchestrator/services/module_host/built_in/tools.py` (`ModuleRecordsReach.create(type_name, data, *, room_id: Optional[str] = None)`).
    - When `current_room_turn()` is `None` (i.e. `/chat`) and `room_id` is supplied, the helper verifies server-side that: (a) `room_id` exists in `ctx.workspace_id`, (b) the driving human is an active member of that room, and (c) if the module declares a room kind, the room's `room_kind` matches — and only then passes that verified `room_id` as `writer.room_id` into `written.py`. When `current_room_turn()` is active (inside a room), `current_room_turn().room_id` always wins and any mismatched `room_id` is refused. Privacy redaction in `services/module_host/records/room_names.py:53-63` remains unchanged.
    - **Enterprise (`automatos-enterprise` Wave 4, depends on Wave 3):** Update `war-room-tools/src/ee/war_room_tools/tools.py` (`m_automatos__war_room__open_incident` + parameter schema at line 493) and `war-room-tools/tests/test_war_room_tools.py` to accept optional top-level `room_id` and forward it to `ctx.records.create("incident", data, room_id=...)`.
  - Return `{room_id, title, room_kind, url: "/rooms?room=<room_id>", members, left_out}` so Auto gives the user a clickable link into the new Incident Room.

#### US-312-03: Reconcile `platform_ask_human` Schema & Attach `OWNER_REASON` (Preserving `F449`)
- **Files:**
  - `orchestrator/modules/tools/discovery/actions_asks.py`
  - `orchestrator/modules/tools/discovery/handlers_asks.py`
  - `orchestrator/modules/tools/execution/owner_reasons.py`
- **Requirement:**
  - Narrow `actions_asks.py:16-20` `subject_type` JSON schema `enum` from `["board_task", "playbook_run", "tool_call"]` to **`["board_task"]`** (matching `handlers_asks.py:103-111`, which unconditionally rejects non-`board_task` subjects in this version; playbook steps intercept `platform_ask_human` via `services/playbook_owner_ask.py:21-22`), and explicitly state in the tool description: *"Use only to park an asynchronous Board Task question; in `/chat` or a Room, ask the person directly in your reply."* (Note: `platform_ask_human` remains excluded from Rooms via `room_reads.py:209` `STARTS_WORK_ELSEWHERE`.)
  - Attach `OWNER_REASON` (e.g. `SENT_WRONG` or plain owner-readable wording from `owner_reasons.py`) on every validation refusal returned by `handlers_asks.py:84-143` (covering `subject_type`, non-integer `subject_id`, missing task, and terminal task) while preserving `"tool_call"` / `"playbook_run"` in the model-facing `error` field (`test_prd225_ask_human.py:159,178`), so `receipts.py` `honesty_lines` renders clean owner copy while **strictly preserving** Core's `F449` anti-hallucination invariant (`test_f449_a_a_refused_call_reads_in_the_owners_words.py`). Do **not** weaken or bypass `honesty_lines`.

---

### Track B — Room Reply & `@mention` UX (`automatos-ai` Frontend)

#### US-312-04: Per-Message **Reply** Button with Auto-`@mention` for Eligible Agent Messages
- **Files:**
  - `frontend/lib/rooms/message-view.ts` (`RoomMessageView`: add `authorId: number | null` and `authorType: MemberType | null` matching `frontend/lib/rooms/types.ts:9`)
  - `frontend/components/rooms/room-message.tsx` (`RoomMessageItem`)
  - `frontend/components/rooms/room-message-list.tsx` (thread `onReply` and `canPost`)
  - `frontend/components/rooms/room-view.tsx` (hold `replyTarget` state, clear `replyTarget` on `roomId` change, pass to `RoomMessageList` and `RoomComposer`)
  - `frontend/components/rooms/room-composer.tsx` (render dismissible `"Replying to <Author>: <snippet>"` bar, pass `replyTo: replyTarget?.id ?? null` in `onSend`, and restore `replyTarget` if `!result.sent`)
  - `frontend/hooks/use-mention-draft.ts` & `frontend/lib/rooms/mentions.ts` (add programmatic `addMention(candidate)` helper that works when no `@query` is open, preserves existing draft text, deduplicates already-mentioned targets, and respects max-mention limits)
- **Requirement:**
  - Render an accessible **Reply** button on `RoomMessageItem` whenever `canPost` is true and the message is neither `removed` nor `pending` (pending client-side IDs are not server UUIDs and would 422 on `replyTo`).
  - Clicking **Reply** sets `replyTarget` (`replyTo = message.id`) and focuses the composer.
  - **When replying to an agent message:** check that `allowAgents` (`abilities.canMentionAgents`) is true **and** the agent (`authorId`) is currently in `mentionableMembers` (`frontend/lib/rooms/members.ts:27-39`, active & `canAnswer !== false`). Only when eligible, programmatically attach `@<AgentName>` via `addMention(candidate)` so sending immediately wakes that agent while preserving `D-019` (explicit user action) and avoiding `422 MentionRefused` for removed/paused/ineligible agents.

#### US-312-05: Clear Silent-Room Cue, Quick-Mention Pills & `/rooms/[roomId]` Redirect
- **Files:**
  - `frontend/components/rooms/room-composer.tsx`, `frontend/components/rooms/room-view.tsx`
  - **New route:** `frontend/app/rooms/[roomId]/page.tsx` (`'use client'`, matching `frontend/app/rooms/page.tsx:1,21-26`)
- **Requirement:**
  - Gate BOTH UI cues strictly on `allowAgents && eligibleAgents.length > 0` (so users without `agents:execute` permission and rooms with zero answerable agents never see broken controls):
    1. When the current draft has zero agent mentions, show a subtle muted helper line beneath/above the composer: `"No agent mentioned — only people will see this message."`
    2. For rooms with `<= 5` eligible answerable agents, show compact one-click agent mention pills (e.g. `@Auto`, `@Kube`, `@Observer`) wired to `useMentionDraft.addMention(candidate)`.
  - Add `frontend/app/rooms/[roomId]/page.tsx` (`'use client'`): check `workspace.rooms === true` (`notFound()` when disabled, matching `frontend/app/rooms/page.tsx:26`), validate `roomId` as a canonical RFC-4122 UUID (`notFound()` if invalid), and redirect via `useRouter().replace(\`/rooms?room=${roomId}\`)`.

---

### Track C — Telemetry Charting & Haiku 4.5 Reliability Polish (`automatos-ai`, `PRD-311` Follow-Up)

#### US-312-06: Fix Stale `definition.py` Validator Messages & Telemetry Feed Hints
- **Files:**
  - `orchestrator/services/dashboards/feeds/definition.py` (`UNKNOWN_KIND` line 127, `UNKNOWN_KEY` line 116, and `UNKNOWN_SOURCE_KEY` hint for `"datasource_id"` — leave `orchestrator/modules/tools/execution/schema_reads.py:166` `normalize_dashboard_feed_params` unchanged so there is zero silent aliasing)
  - `orchestrator/modules/tools/discovery/actions_dashboards.py` (`platform_show_dashboard_tile`, `platform_compose_dashboard`)
  - `orchestrator/tests/test_prd300_w1_feeds_definition.py`
  - `docs/runbooks/automatos-cli.md` §7 benchmark table (if `test_prd302_w4_benchmark.py` token counts shift)
- **Requirement:**
  - Update `definition.py:127` (`UNKNOWN_KIND`) to include `"datasource"`: `"The source of the feed '{key}' has the kind {kind}: use automatos, module, tool or datasource."`
  - Update `definition.py:116` (`UNKNOWN_KEY`) to match `DEFINITION_KEYS` (line 51): include `thresholds` and `alert`.
  - When a `datasource` source mistakenly supplies `"datasource_id"` instead of `"connection_id"`, surface a specific actionable hint (`use "connection_id" (the datasource UUID), not "datasource_id"`) rather than a generic unknown-key error (without silently mutating invalid payloads or weakening schema checks).
  - Add a tight 1-sentence routing clarification in `actions_dashboards.py` (*"For ONE figure, chart, or table in chat, call `platform_show_dashboard_tile`; use `platform_compose_dashboard` for multi-tile dashboards."*) while keeping `feed_words()` (`orchestrator/services/dashboards/tool_parameters.py:62-82`) as the single source of truth for feed shapes so MCP `tools/list` stays well within `test_prd302_w4_benchmark.py` budgets (`>= 50%` vs default, `>= 90%` vs all).
- **Acceptance Criteria:** Bedrock Claude Haiku 4.5 succeeds on **attempt #1** (zero schema retries) for single inline Prometheus charts and multi-tile telemetry dashboards, and `test_prd302_w4_benchmark.py` stays green.

#### US-312-07: Readable Prometheus Series Legends & Unclipped Right-Edge Chart Labels (D7 Preserved)
- **Files:**
  - `orchestrator/services/dashboards/telemetry/adapters.py` (`_series_label`, `_shape_prometheus_range`, `_shape_prometheus_instant`, lines 130-179)
  - `orchestrator/modules/tools/discovery/dashboard_tile.py` (`_clean_series_label`, `telemetry_series_labels`, `rebuild_multi_series_tile`, lines 122-194)
  - `orchestrator/modules/tools/discovery/dashboard_compose.py` (`rebuild_composed_multi_series`, lines 102-128)
  - `frontend/components/dashboards/tiles/chart-cartesian.tsx` (lines 84-93) & `frontend/components/dashboards/tiles/chart-marks.ts` (`MARGIN`, `END_LABEL_GAP`, lines 30-32)
- **Requirement:**
  - **Backend batch label formatter (`adapters.py` + `dashboard_tile.py` + `dashboard_compose.py`):** Format series labels across the full result set (not one metric dict in isolation) so:
    1. Constant labels identical across all series in the chart (e.g. shared `namespace`, `job`, `instance`, `endpoint`) are dropped when distinguishing labels exist.
    2. Distinguishing workload labels (`pod`, `container`, `deployment`, `service`, `statefulset`, `daemonset`) are prioritized and rendered concisely (e.g. `checkout-api`, `payments-worker`) instead of `container=payments-worker, instance=kube-state-metrics.platf`.
    3. **Strict D7 preservation:** Neutral `Series 1`, `Series 2`, ... masking MUST remain enforced whenever **`allow_agent_read == False` OR `maker_of(caller) is not None`** (unattended maker turns), matching `dashboard_tile.py:181` and `dashboard_compose.py:111,118`.
  - **Frontend SVG end-label clipping fix (`chart-cartesian.tsx` & `chart-marks.ts`):** `MARGIN.right = 56` (`END_LABEL_GAP = 6`) currently leaves ~50px (~7 chars), clipping even concise names like `payments-worker`. Either suppress `<LabelList content={endLabel(...)} />` when `ChartLegend` (`chart-legend.tsx`) is already shown for multi-series charts, or dynamically size right margin / ellipsize end-labels cleanly with full tooltip + legend text so no label clips mid-word (`container`).

---

### Track D — Companion `automatos-enterprise` War Room Hardening (`automatos.war-room` `0.2.1` / `0.3.0`)

`AutomatosAI/automatos-enterprise` `main` is already at `automatos.war-room 0.2.0` (`module-v0.2.0`, including `FIELD_ROOM` on `incident.room`, `m_automatos__war_room__*` built-in tools, and `specialist/SKILL.md`). This companion wave bumps to **`0.2.1` (or `0.3.0`)** with updated `sha256` digests in `modules/automatos.war-room/module.json`:

1. **Deduplicate human-triggered incidents & update `/chat` trigger description (`modules/automatos.war-room/parts/crew/watchkeeper/SKILL.md`):**
   - Update frontmatter `description:` (line 3) so Auto knows `war-room-watchkeeper` applies both inside an Incident room **and** when a person in `/chat` asks to open or check a War Room incident (using `platform_create_room` to open/link an Incident Room first).
   - Require checking open `incident` records via `platform_list_module_records` before opening a new one on **both** human and alert triggers, reusing an existing unresolved incident for the same service/pod instead of creating duplicates.
   - Do not set `status: "proposed"` until at least one `fix_proposal` record has been created.
2. **Forward `room_id` on `m_automatos__war_room__open_incident` (`war-room-tools/src/ee/war_room_tools/tools.py`, depends on Core Wave 3):**
   - Add optional top-level `room_id` parameter to `m_automatos__war_room__open_incident` (schema at line 493) and forward it to `ctx.records.create("incident", data, room_id=...)` so `/chat` Watchkeeper runs cleanly populate `FIELD_ROOM` (`incident.room`). Update `war-room-tools/tests/test_war_room_tools.py` accordingly.
3. **Harden specialists (`modules/automatos.war-room/parts/crew/kube.json`, `observer.json`, and `specialist/SKILL.md`):**
   - Align with `0.2.0` built-in tools (`m_automatos__war_room__ask_for_read` which polls automatically) and, when falling back to raw `platform_create_module_record` / `platform_get_module_record`, require `wait_seconds: 15` polling before ending the turn.
   - Explicitly instruct `Kube`, `Observer`, and `specialist/SKILL.md`: *"NEVER create an `incident` record — always use the `incident` UUID supplied by Auto or list existing open incidents."* *(Note: Core's `automatos-records/v1` currently grants write permissions per module role rather than per agent per record type, so this is prompt-level enforcement in Track D; hard per-record-type agent ACLs are out of scope for PRD-312 unless Core extends `automatos-records/v1`.)*
   - Explicitly instruct all specialists: *"Writing `@Kube` or `@Observer` in message text does NOT wake them — ALWAYS call `platform_ask_agent` to collaborate with another agent in the room."*
4. **Authorized namespace discovery without weakening PRD-311 D1:**
   - Do **not** grant `Observer` or `Kube` implicit access to workspace telemetry datasources (PRD-311 D1 explicit per-agent grants remain strictly enforced).
   - Instead, let specialists discover authorized namespaces from (a) War Room `service` records (`parts/records.json`), or (b) an explicit read-only `namespaces` list exposed by the War Room reader / module config (from `readers.namespaces` in `module-war-room` values) so single-namespace installs (`war-room-demo`) work zero-friction without prompting the operator.

---

## 4. Suggested Implementation Waves

| Wave | Scope | Repo |
| --- | --- | --- |
| **Wave 1** | `US-312-06` (`definition.py` `UNKNOWN_KIND`/`UNKNOWN_KEY` + `datasource_id` hint + tool wording) & `US-312-07` (`adapters.py`/`dashboard_tile.py`/`dashboard_compose.py` batch label formatting with D7 preserved + `chart-cartesian.tsx`/`chart-marks.ts` clipping fix) | `automatos-ai` |
| **Wave 2** | `US-312-04` (`RoomMessageView.authorId`, `RoomMessageItem` **Reply** button, `room-message-list.tsx`, `use-mention-draft.ts` `addMention`, `room-composer.tsx` `replyTo`) & `US-312-05` (`allowAgents`-gated silent-room cue + quick-mention pills + `frontend/app/rooms/[roomId]/page.tsx`) | `automatos-ai` |
| **Wave 3** | `US-312-01` (sanitized, `keyed_turn() or nobodys_authority()`-gated Active Workspace Modules summary in `product_facts.py` + `SectionContext`/`service.py` viewer plumbing + `max_tokens` bump for full + ATOM paths), `US-312-02` (`platform_create_room` + all parity/hierarchy/room/claims/question/exclusion/keyword gates + server-verified `room_id` on `platform_create_module_record` & `ModuleRecordsReach.create` + `ticket_rooms.py` linking), `US-312-03` (`actions_asks.py` `enum: ["board_task"]` + `OWNER_REASON` in `handlers_asks.py:84-143`) | `automatos-ai` |
| **Wave 4** | Track D (`war-room-tools/src/ee/war_room_tools/tools.py` `open_incident(room_id=...)` + `modules/automatos.war-room/parts/crew/watchkeeper/SKILL.md`, `specialist/SKILL.md`, `kube.json`, `observer.json` + re-pack signed `automatos.war-room 0.2.1` / `0.3.0`) | `automatos-enterprise` |

---

## 5. Verification Plan

1. **Backend Unit & Parity Contract Tests (`automatos-ai`):**
   - `product_facts.py` & `atom_prompt.py`: verify Active Workspace Modules block appears on both full and ATOM chat paths when a module is `on`, is placed before the 40-helper list without truncation, neutralizes injection characters in module names/labels, respects `services.module_host.visible.is_visible`, and is completely omitted on `keyed_turn()` and `nobodys_authority()` turns.
   - `platform_create_room` & linking: RBAC (`rooms:create`), `ROOMS_ENABLED` gate, cross-workspace/non-member IDOR refusal on `room_id`/`link_task_id`, `TicketAlreadyHasRoom` conflict refusal, `FIELD_ROOM` population via server-verified `room_id` (both `platform_create_module_record` and `ModuleRecordsReach.create`), `ticket_rooms.py` bidirectional link, `claims_backed.py` (`opened` + conditional `linked`), plus all contract suites: `orchestrator/scripts/check_hierarchy_gate.py`, `orchestrator/tests/test_prd143_manifest_parity.py`, `orchestrator/tests/test_prd299_w1_action_list.py`, `orchestrator/tests/test_prd299_w1_route_parity.py`, `orchestrator/tests/test_prd289_w1_room_action_classes.py`, `orchestrator/tests/test_prd232_us005_utterance_corpus.py`, and `orchestrator/tests/test_prd302_w4_benchmark.py`.
   - `platform_ask_human`: `test_f449_a_a_refused_call_reads_in_the_owners_words.py` and `test_prd225_ask_human.py` stay green while `handlers_asks.py` validation refusals surface clean `OWNER_REASON` copy.
   - Telemetry charting: `orchestrator/tests/test_prd300_w1_feeds_definition.py`, `datasource_id` hint test, and batch series-label formatting tests covering both readable workload labels (`allow_agent_read=True`, human turn) and neutral `Series 1..N` masking (`allow_agent_read=False` **and** `maker_of(caller) is not None`).
2. **Frontend Vitest Tests (`automatos-ai/frontend`):**
   - `RoomMessageItem`, `RoomMessageList`, `RoomComposer`, `use-mention-draft`: Reply button hidden on `removed`/`pending`, auto-mentions active eligible agent on Reply, skips auto-mention for paused/removed/ineligible agent, restores `replyTo` on failed send, gates silent-room cue & quick-mention pills on `allowAgents && eligibleAgents.length > 0`.
   - `frontend/app/rooms/[roomId]/page.tsx`: redirects valid UUID when `workspace.rooms === true`, calls `notFound()` on invalid UUID or disabled rooms.
   - `chart-cartesian.tsx`: multi-series telemetry chart renders unclipped labels with legend.
3. **Live AWS Enterprise Regression (`dave-review-dev`):**
   - Repeat Dave's exact 3 natural journeys on Bedrock Claude Haiku 4.5:
     1. `/chat`: *"graph me live cluster telemetry"* → attempt #1 inline chart with readable, unclipped `checkout-api` / `payments-worker` labels.
     2. `/chat`: *"create an incident for payments-worker"* → Auto discovers War Room on Turn 1, opens one Incident Room, links 1 incident (`incident.room = <uuid>`) + 1 task (`linked_room_id = <uuid>`), zero raw tool errors.
     3. Incident Room: click **Reply** on an agent question → auto-mentions agent, wakes it cleanly, zero duplicate incidents, live `reader-kube` + `reader-observer` reads answered in one pass.
