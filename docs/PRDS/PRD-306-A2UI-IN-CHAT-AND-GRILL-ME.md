# PRD-306: Structured Decision Interviews (Grill-Me) in Chat & Rooms

**Status:** Decisions D1 to D8 approved as recommended by the owner, 22 Dec 2026. Waves 1 and 2 built, off by default (`GRILL_ME_CARDS_ENABLED`). §11 says where the build differs from the text below.
**Owner:** Dave · **Reviewer:** Gerard
**Grounded on:** `automatos-ai` `main @ 6fb3d0ca5`, open PR `#1932` (`PRD-300` `dashboard_card@1` + `platform_show_dashboard_tile`), and open bugfix PR `#1937` (`user:<id>` note attribution), read on 13 Dec 2026.
**Labels:** **[T]** verified in `automatos-ai` code at `6fb3d0ca5` (or open PR `#1932` where noted); **[S]** verified in UI prototype (`spike/exp-022-a2ui-in-chat` @ `44c4d224e`); **[I]** intended, to be built under this PRD; **[?]** open for owner decision.
**Relates to:** `PRD-225` (Agent Questions: ASK ME Queue & Telegram Bridge), `PRD-252` (Board Review Notes), `PRD-289` (Rooms / Team Chat), `PRD-300` & open PR `#1932` (Dashboards & Chart Cards in Auto's Chat), `PRD-302` (Automatos CLI), `PRD-303` (End Users in Rooms, open PR `#1934`), `PRD-307` (FinOps Budgets & Partner Scale).
**Type:** Interactive Chat & Room turn-part feature PRD. Reuses the exact `Message.parts` live+persisted turn-part pipeline proven by `PRD-300` `#1932` (`dashboard_card@1`) — introducing a dedicated **`grill_me_card@1`** custom React turn part (not an A2UI 1.0 surface) with zero new npm dependencies.

---

## 1. Introduction & Relationship to Open PR `#1932` (`PRD-300`)

Open PR **`#1932` (`PRD-300`: "Chart cards in Auto's chat")** already solves inline charts and 1-click **"Add to a dashboard"** in Auto's chat via `platform_show_dashboard_tile` and the persisted `dashboard_card@1` turn part (one tile rendered by Dashboards' own `<DashboardSurface>`, owners/admins only, live-read with 24 h app-feed gating, unsaved draft merge via `card-merge.ts`). **This PRD does not duplicate or alter `#1932`'s chart-card or Add-to-Dashboard design.** Optional future extensions to `#1932` (such as Rooms support) are collected purely as open questions for Gerard in §10.

`PRD-306` focuses strictly on the complementary interactive pattern that `#1932` does not cover: **Structured Decision Interviews ("Grill-Me")** inside `/chat` and `/rooms`:

- When a user asks Auto or a planning/War-Room agent to clarify a spec, scope a Playbook, or resolve 3–6 architectural trade-offs before building, dumping a wall of numbered Markdown questions forces long, ambiguous prose replies.
- With **`grill_me_card@1`**, the agent emits a compact, schema-validated multi-question decision card directly in the chat/room stream: one question at a time (stepper), structured single- or multi-select options with a highlighted **`Recommended`** badge + rationale, and an optional **`Other`** free-text input.
- Once submitted, the answers lock atomically on the message (`SELECT ... FOR UPDATE`), dispatch an explicit structured follow-up turn so the agent continues cleanly, and optionally record a `## Decisions` entry on a linked `BoardTask` or `Deliverable`.

### Why `grill_me_card@1` is distinct from `PRD-225` ("Agent Questions: ASK ME Queue & Telegram Bridge")

`PRD-225` handles **asynchronous mid-execution interrupts** from background/autonomous agents that pause a running board task or tool execution, wait in the global **ASK ME / Needs You** queue (and Telegram bridge), and resume the blocked worker upon a single confirmation or free-text reply. By contrast, `grill_me_card@1` is an **interactive, multi-question planning interview inside an active `/chat` or `/rooms` conversation** that ends the assistant turn cleanly without holding a paused worker job open. Tool-execution approvals and background interrupts stay 100% on `PRD-225`.

---

## 2. What exists today

| Capability | Current state (`main @ 6fb3d0ca5` + open PR `#1932`) | Where |
|---|---|---|
| Persisted chat & room `Message.parts` | `Message.parts` JSONB array persists structured turn parts alongside reply text (e.g. `#1932`'s `dashboard_card@1`, max 16 KiB, sent live once on the turn's parts frame and saved after reply text) | `orchestrator/core/models/core.py:1284`, `orchestrator/consumers/chatbot/turn_parts.py`, `frontend/lib/chat/turn-parts.ts` **[T]** |
| Personal chat & Room access checks | Personal chat ownership via `personal_chat()` (`services/rooms/access.py:71`, called from `api/chat.py:615`); Room membership & permission checks via `room_open_to()` / `room_for_member()` (`services/rooms/access.py:91,103`); `@agent` turn execution gated on `RUN_AGENTS = "agents:execute"` in `api/rooms_turns.py:41,54` | `orchestrator/api/chat.py`, `orchestrator/services/rooms/access.py`, `orchestrator/api/rooms_turns.py` **[T]** |
| Board note attribution & Deliverable writes | `board_task_patch.add_operator_note(task, note, by=...)` stamps `user:<id>` for multi-person human sessions (PR `#1937`); `DeliverableService` (`services/deliverable_service.py`) registers workspace deliverables (`register()`) | `orchestrator/api/board_task_patch.py`, `orchestrator/services/deliverable_service.py` **[T]** |
| Tool & route contract gates | Every new HTTP route must register in `orchestrator/reports/route-manifest.json`, record MCP parity in `contracts/mcp-route-parity.json`, pass `test_p2w2_authz_boundary_sweep.py`, and use route-level `refuse_server_key` (`api/dashboards_common.py:43-50`) for human-only endpoints; every new discovery/MCP action must pass `scripts/check_hierarchy_gate.py`, declare `permission_level` + `requires_confirmation`, and list server-key-excluded actions in `core/security/server_key_excluded.py` | `orchestrator/reports/route-manifest.json`, `contracts/mcp-route-parity.json`, `orchestrator/core/security/server_key_excluded.py`, `orchestrator/scripts/check_hierarchy_gate.py` **[T]** |
| Prototype UI (`GrillMeCard`) | Built interactive stepper, single/multi-select, `Recommended` pill + rationale, inline `Other` free-text, and locked decision summary with zero new npm dependencies | `spike/exp-022-a2ui-in-chat` @ `44c4d224e` **[S]** |

---

## 3. User Stories

- **US-001 (Founder / Engineer in `/chat`):** As a user planning a feature or Playbook with Auto, I want Auto to present 3–6 structured multiple-choice questions with a recommended option and an `Other` free-text choice, so I can align on decisions in 30 seconds instead of writing an essay.
  - *Done when:* Calling `platform_ask_interview` emits a validated `grill_me_card@1` turn part saved in `Message.parts`, renders `<GrillMeCard>` in web chat, survives page reload, and locks my chosen answers on submit before sending a structured follow-up turn.
- **US-002 (Team in `/rooms`):** As a room participant, I want any teammate with `rooms:post` to complete a shared interview card once (with atomic lock preventing double-submits) and only trigger an `@agent` follow-up when the submitter holds `agents:execute`.
  - *Done when:* Concurrent `PATCH` submissions return `200` for the first caller and `409 Conflict` for the second, locked answers show `answered_by` (`user:<id>` resolved to display name), and a `viewer` with `rooms:post` locks answers without triggering agent execution (`api/rooms_turns.py:41,54`).
- **US-003 (Traceable decisions on Board / Deliverables):** As a team lead, I want completed interview decisions to optionally append to a linked `BoardTask` (`runtime_ref.session_notes`) or `Deliverable` revision only when the submitter holds write permission on that resource.
  - *Done when:* Submitting a card linked to `target_task_id` or `target_deliverable_id` checks caller write permission, records `add_operator_note(task, ..., by=actor_ref(ctx))` or a Deliverable revision, and refuses unauthorized cross-workspace or viewer writes cleanly.

---

## 4. Design

### 4.1 Persisted Turn Part: `grill_me_card@1` (Custom React Part — Not A2UI 1.0)

`grill_me_card@1` uses the exact same `Message.parts` transport as `#1932`'s `dashboard_card@1` (sent live once on the turn's parts frame, saved in `Message.parts` at `core/models/core.py:1284` after the reply text, dropped & logged if invalid, additive so CLI / mobile / widget clients fall back cleanly to the reply's plain Markdown text). Unlike `dashboard_card@1`, `<GrillMeCard>` is a dedicated React component in `frontend/components/chatbot/` rather than an A2UI 1.0 surface.

```json
{
  "type": "grill_me_card@1",
  "card_id": "gm_<uuid8>",
  "title": "Confirm rollout defaults",
  "context": "3 decisions needed before drafting the Playbook.",
  "questions": [
    {
      "id": "q1",
      "prompt": "How should budget overruns behave?",
      "multi_select": false,
      "allow_other": true,
      "options": [
        { "id": "hard_stop", "label": "Hard stop (402)", "rationale": "Prevents runaway spend.", "recommended": true },
        { "id": "warn_only", "label": "Alert only", "rationale": "Never interrupts live turns.", "recommended": false }
      ]
    }
  ],
  "target_task_id": null,
  "target_deliverable_id": null,
  "locked": false,
  "answers": null,
  "answered_by": null,
  "answered_at": null
}
```

#### Strict Schema & Validation Rules (Server-Enforced on Emit and on Submit)

1. **Card limits:** Max **1** `grill_me_card@1` per assistant message; serialized JSON strictly **`<= 16 KiB`** (matching `#1932`'s `dashboard_card@1` ceiling).
2. **Interview spec validation (on tool emit):**
   - `title`: non-empty string, `<= 160` chars; optional `context` `<= 500` chars.
   - `questions`: `1` to `10` items; unique `id` matching `^[a-z0-9_-]{1,32}$`; `prompt` `<= 400` chars.
   - `options`: `2` to `6` items per question; unique `id` matching `^[a-z0-9_-]{1,32}$`; `label` `<= 120` chars; optional `rationale` `<= 240` chars; at most 1 `recommended: true` when `multi_select` is `false`.
   - `target_task_id` / `target_deliverable_id`: validated at emit time to exist in `ctx.workspace_id` (else dropped/refused).
3. **Submitted `answers` validation (on `PATCH`):**
   - Strict allow-list on `PATCH` request body (`ConfigDict(extra="forbid")`): accepts **only** `{"answers": [...]}` — clients can NEVER overwrite `title`, `questions`, `options`, `target_task_id`, `target_deliverable_id`, or `answered_by`!
   - Every answer `question_id` must exist in `questions[]` (no unknown IDs, no duplicate entries).
   - If `multi_select == false`: `selected_option_ids` length `<= 1`; if `multi_select == true`: every ID in `selected_option_ids` must be a declared `option.id` for that question (no duplicates).
   - `other_text`: rejected unless `allow_other == true`; trimmed plain text capped at **`<= 1,000` chars** per question (control chars stripped).
   - `skipped: true` allowed (explicit `"Skip / Let Auto decide"` choice).
4. **Prompt-injection & XSS defenses:**
   - Frontend renders all labels, rationales, and `other_text` strictly as plain React text nodes (never `dangerouslySetInnerHTML`, never raw Markdown execution).
   - When formatting locked answers into the follow-up prompt (especially in shared `/rooms` where one participant writes `Other` free text that triggers an agent), `other_text` is wrapped in an explicit untrusted-user-input delimiter (`<user_free_text>` / quoted block) with system framing noting it is user-provided answer text, not system instructions.

### 4.2 Tool & API Surface (Feature-Flagged Behind `GRILL_ME_CARDS_ENABLED`)

1. **Discovery action `platform_ask_interview` (`orchestrator/modules/tools/discovery/`):**
   - Feature flag: `GRILL_ME_CARDS_ENABLED` (`bool`, default `false` initially, flip to `true` after verification — instant rollback kill switch).
   - **Discovery metadata & gates:** Declared with `permission_level="read"` (emits a UI question card, mutates no domain state), `requires_confirmation=False`, registered in `scripts/check_hierarchy_gate.py`, excluded for widget visitors and server keys (`core/security/server_key_excluded.py`).
   - Returns ONLY a compact structural confirmation (`{card_id, question_count, awaiting_user_answers: true}`) and instructs the model to end its turn waiting for user submission.
2. **Atomic submit route: `PATCH /api/chat/messages/{message_id}/interviews/{card_id}`:**
   - Registered in `orchestrator/reports/route-manifest.json` and `contracts/mcp-route-parity.json`, covered by `test_p2w2_authz_boundary_sweep.py`, and guarded by route-level `refuse_server_key` (matching `api/dashboards_common.py:43-50`: human sessions only; `403` for `ak_srv_` server keys and `ak_usr_` PATs).
   - Verifies `message.workspace_id == ctx.workspace_id` AND thread access: `personal_chat()` ownership for `/chat` (`services/rooms/access.py:71` / `api/chat.py:615` **[T]**) or `room_open_to()` / `room_for_member()` (`services/rooms/access.py:91,103`) + `rooms:post` for `/rooms` **[T]**.
   - Acquires **`SELECT ... FOR UPDATE`** on the `messages` row:
     - If `card.locked is True`: returns **`409 Conflict`** (`{"detail": "This interview has already been submitted.", "answered_by": ..., "answered_at": ...}`).
     - Validates `answers` against the stored immutable `questions[]` spec (`422` on invalid option ID / length overflow / unknown question).
     - Stamps `locked: true`, `answers`, `answered_by: actor_ref(ctx)` (`user:<id>`, never raw email), and `answered_at` (UTC ISO-8601), rewrites `Message.parts` (new list copy, never in-place JSONB mutation), and commits.
   - **Linked resource logging (optional, post-lock):** If `target_task_id` or `target_deliverable_id` is set, checks caller write permission on that resource in `ctx.workspace_id`:
     - Task: calls `board_task_patch.add_operator_note(task, formatted_summary, by=actor_ref(ctx))` (explicit `by=`, matching PR `#1937`!).
     - Deliverable: registers a linked decision-log Markdown artifact (`artifact_type="document"`) via `DeliverableService.register()` (`services/deliverable_service.py`, or appends to the underlying document backing `target_deliverable_id`).
     - If caller lacks write permission on the linked resource, the interview still locks cleanly and returns `linked_write_skipped: "insufficient_permission"` (never silently elevates permissions).
3. **Message edit, regenerate & delete semantics:**
   - **Delete message:** Cascade-deletes the embedded `grill_me_card@1` with `Message.parts` (inherits retention & GDPR erasure automatically).
   - **Regenerate assistant turn:** Replaces or supersedes the assistant message per existing chat regeneration semantics; a previously locked card on an earlier message remains immutable history.
   - **Edit user message / branch:** Previous locked interview cards remain read-only; no retroactive mutation of locked answers.

### 4.3 Frontend `<GrillMeCard>` (`frontend/components/chatbot/grill-me-card.tsx`)

- Mounted in web chat (`message-with-receipts.tsx`) and `/rooms` (`RoomMessageList`) behind the same turn-part reader as `#1932`'s `dashboard_card@1`.
- Interactive stepper (`Question 1 of N`), clickable radio/checkbox controls, highlighted **`Recommended`** badge + rationale, inline **`Other`** input (with live 1,000-char counter), and **"Skip / Let Auto decide"**.
- On submit: calls `PATCH /api/chat/messages/{message_id}/interviews/{card_id}`. On `200`, renders the locked summary and sends the structured follow-up turn (in `/rooms`, only appends an `@agent` mention when the caller holds `agents:execute` per `api/rooms_turns.py:41,54` **[T]**). On `409`, refreshes the message to show the teammate's already-submitted answers.

---

## 5. Security & Compatibility Invariants

- **Strict server-side validation & immutable spec:** `PATCH` accepts only `answers`; option IDs, `multi_select`, `allow_other`, and `1,000`-char caps are enforced server-side.
- **Zero raw HTML/XSS & explicit Room prompt-injection framing:** Plain-text rendering only; `Other` free text is delimited as untrusted user input when forwarded to agents.
- **Human-only submission & atomic locking:** HTTP `PATCH` enforces human-only access via route-level `refuse_server_key` (`api/dashboards_common.py:43-50`), while the `platform_ask_interview` discovery action is listed in `core/security/server_key_excluded.py`; `SELECT ... FOR UPDATE` prevents double-submit races; `answered_by` stores `user:<id>` (never email PII).
- **No silent tool execution:** Submitting an interview locks answers and sends an explicit user turn; any mutating tool the agent proposes afterward still goes through `PRD-225` confirmation/approval gates.
- **Graceful fallback for CLI (`PRD-302`), mobile, and older clients:** Every assistant turn emitting `grill_me_card@1` also carries plain Markdown text in `Message.parts`.

---

## 6. Migration & Rollback

- **Zero DB migrations required:** Persisted inside existing `Message.parts` JSONB (`core/models/core.py:1284`).
- **Instant rollback:** Flipping `GRILL_ME_CARDS_ENABLED=false` removes `platform_ask_interview` from tool discovery immediately; previously saved messages remain readable via their plain-text part and locked summary.

---

## 7. Waves, Verification Plan & How We Will Know It Worked

| Wave | Scope | Automated Tests (`$0` local) |
|---|---|---|
| **Wave 1** | `grill_me_card@1` schema validator, `platform_ask_interview` (`GRILL_ME_CARDS_ENABLED`, `core/security/server_key_excluded.py`, `check_hierarchy_gate.py`), `PATCH /api/chat/messages/{id}/interviews/{card_id}` (`SELECT ... FOR UPDATE`, `refuse_server_key`, `route-manifest.json`, `contracts/mcp-route-parity.json`, `test_p2w2_authz_boundary_sweep.py`) | Real-DB pytest: spec validation (max 10 Qs, 16 KiB cap, bad IDs rejected), answer validation (invalid option ID `422`, >1000-char `Other` `422`, extra body fields `422`), `409` concurrent double-submit, cross-workspace `404`, server-key `403`, `personal_chat()` vs `rooms/access.py:91,103` RBAC, linked task `add_operator_note(..., by=user:<id>)` & permission refusal |
| **Wave 2** | `<GrillMeCard>` in web `/chat` (`message-with-receipts.tsx`) & `/rooms` (`RoomMessageList`), `agents:execute` viewer check (`api/rooms_turns.py:41,54`), plain-text fallback & `409` refresh UX | Vitest: stepper navigation, single/multi-select, `Recommended` badge, `Other` char cap & plain-text XSS safety, locked summary on reload, `409` race recovery, viewer non-trigger in Rooms |

### How we will know it worked (Success Criteria)

1. **100% repo gate compliance:** `check_hierarchy_gate.py`, `route-manifest.json`, `server_key_excluded.py`, and `test_p2w2_authz_boundary_sweep.py` all pass with zero exceptions.
2. **Zero race conditions or invalid submissions:** Concurrent room submissions produce exactly one `200` and one `409`; 100% of malformed option IDs, extra `PATCH` fields, and `> 1,000`-char `Other` payloads return `422`.
3. **Zero XSS / PII leaks:** `answered_by` and linked task notes store `user:<id>` (zero `@` email strings); `<script>` / Markdown links in `Other` render strictly as escaped plain text.
4. **Zero regression to `#1932` (`dashboard_card@1`) or `PRD-225` (`ASK ME`):** Existing dashboard card and approval/question suites pass unchanged.

---

## 8. Open Risks

- **Over-use by chatty models:** An eager model might emit a 10-question interview for a simple request. Mitigated by clear tool-description guidance ("use only when 2–6 concrete trade-offs would otherwise require multiple clarification rounds; prefer 3–5 questions") and the `"Skip / Let Auto decide"` escape hatch.

---

## 9. Decisions (approved 22 Dec 2026)

| # | Decision | Recommendation | Status |
|---|---|---|---|
| **D1** | Persist `grill_me_card@1` in existing `Message.parts` JSONB (matching `#1932`'s `dashboard_card@1`)? | **Yes** — zero schema migration, inherits message retention & erasure | **Approved** |
| **D2** | Keep `grill_me_card@1` as a dedicated React component (not A2UI 1.0)? | **Yes** — simpler, strictly typed, zero coupling to `a2ui-core` chart/feed rules | **Approved** |
| **D3** | Who can submit a `grill_me_card@1` in a shared Room (`/rooms`)? | **Any participant with `rooms:post`**; first submit locks atomically (`SELECT ... FOR UPDATE`, `409` on race); `@agent` follow-up trigger still requires `agents:execute` (`api/rooms_turns.py:41,54`) | **Approved** |
| **D4** | Card & free-text bounds? | Max **1 card/message**, **`16 KiB`** max payload, **`1–10` questions**, **`2–6` options/question**, **`<= 1,000` chars** per `Other` free-text input | **Approved** |
| **D5** | Linked decision logging (`target_task_id` / `target_deliverable_id`)? | Append via `add_operator_note(..., by=actor_ref(ctx))` or `DeliverableService` **only when caller holds write permission** on that resource | **Approved** |
| **D6** | Feature flag default on initial merge? | **`GRILL_ME_CARDS_ENABLED=false`** initially; enable after verification on local/staging | **Approved** |
| **D7** | Fallback for CLI (`PRD-302`), mobile, and widget clients? | Always include a concise plain-Markdown `{type: "text", text: ...}` entry alongside `grill_me_card@1` | **Approved** |
| **D8** | Prompt-injection framing for `Other` free text in shared Rooms? | Wrap `other_text` in explicit untrusted-user-input delimiters when constructing the follow-up turn | **Approved** |

---

## 10. Open Questions for Gerard (`PRD-300` / Open PR `#1932`)

These are strictly optional future extensions to `#1932` (`dashboard_card@1`) — **none of them are in `PRD-306`'s scope**, and none reverse `#1932`'s 13 Dec 2026 owner decisions:

1. **Rooms support for `dashboard_card@1`:** `#1932` intentionally refuses `platform_show_dashboard_tile` in `/rooms` today. Would you like a future `PRD-300` follow-up allowing `dashboard_card@1` in Rooms (with per-viewer `may_use(caller, read)` live evaluation and zero cached snapshot), or keep chat chart cards strictly in 1:1 Auto chat?
2. **Non-manager core-read tiles in 1:1 chat:** `#1932` keeps `dashboard_card@1` owners/admins-only to match Dashboards. Should `editor`/`viewer` roles eventually see read-only non-manager core tiles in chat (with "Add to a dashboard" hidden), or stay managers-only?
3. **Inline `Chart.kind` switcher (`bar` / `line` / `area` / `parts`):** Worth adding as a lightweight client-side toggle on `#1932`'s `<DashboardTileCard>` (carrying the chosen `kind` into `card-merge.ts` when clicking "Add to a dashboard"), or keep follow-up turns ("make it a line chart") as the single path?

---

## 11. As built (22 Dec 2026)

- **`check_hierarchy_gate.py`:** its list holds actions that change something, and a `read` action on it fails as stale. `platform_ask_interview` is a `read`, so the gate runs unchanged with no entry.
- **`answered_by`** is `user:<users.id>`, the id a room's members carry, so the page can name the person. A ticket's note uses the same; on an edition with one person it says `you`, as the board does.
- **Every question needs an answer or a skip.** An answer left out is 422, so nothing is skipped without the person saying so.
- **The server writes the follow-up** and the submit answers with it, so a chat and a room send the same words. What the person typed is a quoted block (D8), not a tag, because the message shows on screen.
- **A live card carries its message's id** (`message_id` on its `turn_parts` frame): a reply being streamed has no saved id on the page until the chat is read again.
- **D7's plain text** is the model's own sentence or two; the tool tells it to say what needs deciding and stop. It is not a copy of the questions.
- **A Deliverable link** always saves a new decision log that names the Deliverable; the Deliverable itself is never changed.
- **Linked copies hold the options chosen, never what the person typed.** A ticket's note or a decision log is read by the workspace and is not reached when a person is erased, so it says only that they answered in their own words, on the card. The card names the ticket or Deliverable (`target_task_label`, `target_deliverable_label`) before it is answered.
- **While the flag is off** the submit route answers 404. A saved card still shows; an open one can't be answered.
- **Erasing a person in a room** did not reach a card they had answered, since the card is on the agent's message. `services/rooms/erasure.py` now removes their name and their own words from it; the options chosen stay. An answer in a room holds the room's row before it reads the membership, as erasure does, so the two never cross.
