# PRD-304: SaaS PLG Activation, Multi-Player Teams & Local-to-SaaS Continuity

**Status:** Draft for review, 13 Dec 2026. Decisions D1 to D10 (§9) carry recommendations and await owner approval (`[?]`).
**Owner:** Dave · **Reviewer:** Gerard
**Grounded on:** `automatos-ai` `main @ 6fb3d0ca5` (plus companion bugfix PR `#1937` and open PR `#1934`), read on 13 Dec 2026.
**Labels:** **[T]** verified in `automatos-ai` code at `6fb3d0ca5`; **[I]** intended, to be built under this PRD; **[?]** open for owner decision.
**Relates to:** `PRD-222` (Auto-Led Onboarding & Setup Checklist), `PRD-252` (Board Review Notes), `PRD-265` (Trial Credits & Stripe Billing), `PRD-273` (Workspace Export/Import, §8-Q8 & §9), `PRD-288` (Module Host), `PRD-299` (MCP-In, D5), `PRD-300` (Dashboards), `PRD-302` (Automatos CLI, D5), `PRD-303` (End Users in Rooms, open PR `#1934`), `PRD-306` (Grill-Me Interviews), `PRD-307` (FinOps Budgets & Partner Scale).
**Type:** Hosted SaaS activation, multi-player collaboration, channel onboarding, and Local-to-SaaS continuity PRD. Waves 1, 2, and 3 are scoped so each can be approved or split into independent implementation PRDs if preferred.

---

## 1. Introduction

Companion bugfix PR `#1937` resolves six immediate Day-1 SaaS traps (least-privilege `"viewer"` invite default, `user:<id>` multi-person board note attribution without email PII, edition-safe onboarding checklist deep links, manager-only `/settings/billing` link on `CreditBalancePill`, hosted Integrations copy on SaaS, and `X-Workspace-ID` forwarding on `/api/workspaces/current` with stale-ID fallback while preserving paused-workspace `403`s).

Beyond those surgical fixes, structural SaaS and multi-player gaps remain across four areas:

1. **Trial-grant throttle & self-serve seat ceilings:** `TRIAL_GLOBAL_DAILY_CREDITS=2500` in `services/credits/trial.py:48-65` compares today's platform-wide trial credits **spent** (`trial_spent_today()`, summing `bucket='trial'` `debit`/`refund` rows) against `2,500` (= 5 × 500-credit trial balances) and blocks **new** workspace trial grants (`grant_trial()` returns `daily_cap_reached`) once reached; existing trial workspaces keep spending their granted balance **[T]**. Self-serve billing stops at 5 seats (`business` 25-seat tier has `self_serve=False` in `config.py:3384-3435`) **[T]**, and `TrialExhaustedBanner` (`frontend/components/onboarding/trial-exhausted-banner.tsx`) leads with BYOK API keys ahead of upgrading to Pro **[T]**.
2. **Multi-workspace switching & team RBAC gaps:** There is no user-facing `GET /api/workspaces` endpoint and `StudioSidebar` has no workspace switcher for users belonging to multiple workspaces **[T]**. Default Clerk session JWTs omit name claims and `user_link.py:112-114` skips backfilling `NULL` `users.name`; invite email-mismatch errors offer no Sign-Out button; `editor` cannot delete own drafts or mint personal CLI/MCP keys; and `admin` cannot update teammate roles **[T]**.
3. **Single-player Kanban, private-only Chat & concurrent-edit clobbering:** `BoardTask` (`core/models/core.py`) has no human owner or reviewer fields, no `@mentions`, and no optimistic concurrency (`lock_version`), while shared Playbooks (`workflow_recipes`) and Skills (`skills`) silently overwrite concurrent edits **[T]**. `DASHBOARDS_ENABLED` and `ROOMS_ENABLED` default to `false` on SaaS, inline Deliverable cards do not persist across chat reloads, and Deliverables Hub lacks share/fork-to-mission actions **[T]**.
4. **Manual channel setup & disabled Local→SaaS import:** Connecting Slack or WhatsApp requires manual developer-console webhooks/tokens **[T]**, hosted SaaS disables `.automatos-workspace` import (`workspace_import=False` in `editions.py:317`, per `PRD-273` §8-Q8) **[T]**, and CLI/MCP-In (`PRD-299` D5 / `PRD-302` D5) currently require workspace server keys (`ak_srv_`) minted only by workspace managers **[T]**.

---

## 2. What exists today

| Surface | Current state (`main @ 6fb3d0ca5` + `#1937`) | Where |
|---|---|---|
| Trial grant throttle | `TRIAL_GLOBAL_DAILY_CREDITS = 2500` compares platform-wide daily trial credits **spent** (`trial_spent_today()`, `bucket='trial'` `debit`/`refund`) against `2,500` (5 × 500-credit balances) and blocks **new** workspace trial grants (`grant_trial()` returns `daily_cap_reached`; existing trial users are not paused); no per-IP/domain velocity limit | `orchestrator/config.py`, `services/credits/trial.py:48-65` **[T]** |
| Self-serve plans & seats | `PLAN_TIERS` (`_PLAN_TIERS_DEFAULTS`): `pro` caps at 5 seats; `business` (`seats=25`) has `self_serve = False` | `orchestrator/config.py:3384-3435`, `services/billing/plans.py`, `scripts/stripe_setup.py`, `services/billing/checkout.py` **[T]** |
| Exhaustion CTA | `TrialExhaustedBanner` (and Theme SDK `cards.TrialExhaustedBanner`) renders on `isWorkPaused(summary)` and leads with `PowerUpCard` (BYOK API keys) ahead of Stripe Pro upgrade | `frontend/components/onboarding/trial-exhausted-banner.tsx`, `frontend/lib/theme-sdk/host-cards/chrome.tsx` **[T]** |
| Workspace switching | `WorkspaceProvider` forwards `X-Workspace-ID` (`#1937`), but no user-facing `GET /api/workspaces` endpoint exists (`api/workspaces.py` only has `/current*`) and `StudioSidebar` has no switcher | `orchestrator/api/workspaces.py`, `core/auth/person.py`, `frontend/components/layout/studio-sidebar.tsx` **[T]** |
| Team & RBAC | Default invite role fixed to `"viewer"` (`#1937`); `user_link.py:112-114` skips updating `NULL` `users.name`; `editor` lacks own-draft delete & PAT; `admin` lacks `members:change_role` (which requires `STEP_UP` in `api/team.py:40`) | `orchestrator/core/auth/user_link.py`, `modules/policy/roles.py`, `api/team.py`, `frontend/app/accept-invitation/page.tsx` **[T]** |
| Board & shared assets | `BoardTask` note attribution uses `user:<id>` (`#1937`); `BoardTask`, `WorkflowTemplate` (`workflow_recipes`), and `Skill` (`skills`, which already has semantic `Skill.skill_version` + `SkillVersion` history) lack optimistic concurrency (`lock_version`); `BoardTask` lacks `owner_user_id`/`reviewer_user_id`/`@mentions` | `orchestrator/core/models/core.py`, `api/board_tasks.py`, `api/workflow_recipes.py`, `api/skills.py` **[T]** |
| Feature flags on SaaS | `DASHBOARDS_ENABLED` and `ROOMS_ENABLED` default `false`; `PRD-300` intentionally defaults new dashboards to `audience='managers'`; open PR `#1934` (`PRD-303`) adds End Users in Rooms | `orchestrator/config.py`, `services/dashboards/`, PR `#1934` **[T]** |
| Channels | Manual token/webhook forms for Slack & WhatsApp; WhatsApp ignores inbound media; Discord has no inbound gateway; Telegram locks first chat ID; connector OAuth state lives in `api/connectors_oauth.py` | `orchestrator/channels/drivers/`, `orchestrator/api/connectors_oauth.py` **[T]** |
| Local→SaaS & Team CLI | `workspace_import=False` on `saas` (`editions.py:317`; `PRD-273` §8-Q8/§9 deferred SaaS import pending upload bounds & re-embedding billing); `api/workspace_move.py:325` runs via in-process `BackgroundTasks`; `PRD-299` D5 / `PRD-302` D5 restrict MCP-In/CLI to `ak_srv_` workspace server keys | `orchestrator/core/editions.py`, `api/workspace_move.py`, `services/workspace_move/table_map.py`, `core/auth/bearer_registry.py`, `api/api_keys.py` **[T]** |

---

## 3. Commercial Decisions for the Owner (Before Implementation)

The commercial parameters below carry real direct-cost and revenue impact and require Gerard's explicit sign-off before Wave 1 or Wave 3 ships:

1. **Daily new-trial grant cap & worst-case platform spend exposure (D2):** Raising `TRIAL_GLOBAL_DAILY_CREDITS` from `2,500` (5 new workspaces/day) to e.g. `100,000` (200 new workspaces/day × 500 credits) raises worst-case daily platform LLM exposure by 40× if every granted trial is consumed. Owner must confirm the exact daily credit cap, hard monthly trial budget ceiling, and whether Clerk bot protection + disposable-domain blocking are mandatory prerequisites before raising the cap.
2. **Self-serve `business` tier pricing & seat add-ons (D1):** Flipping `business.self_serve = True` (`25` seats) and/or adding Stripe per-seat add-ons on `pro` requires owner confirmation of live Stripe Price IDs, seat overage proration rules, and invoice/dunning posture.
3. **Paid re-embedding billing on SaaS `.automatos-workspace` import (`PRD-273` §8-Q8 & §9, D7):** Re-importing a local workspace with documents/knowledge into SaaS triggers embedding calls on platform AI keys (unless the workspace uses BYOK). Owner must choose whether SaaS import (a) meters re-embedding against the workspace's credit balance with a pre-import estimate and hard cap, (b) allows importing metadata/agents/playbooks immediately while deferring document re-embedding until credits/BYOK are available, or (c) requires a paid plan (`pro`+) for `.automatos-workspace` import.

---

## 4. Goals and non-goals

### Goals

- **Wave 1 — Activation & Multi-Workspace Switching:** Replace the 5-workspace/day global new-trial grant cliff with owner-approved velocity controls, unlock self-serve >5 seats (across `config.py`, `stripe_setup.py`, `checkout.py`), reorder `TrialExhaustedBanner` CTA to Upgrade-first (plus a separate low-balance nudge), ship user-facing `GET /api/workspaces` + `StudioSidebar` switcher, backfill `users.name` from Clerk, enable `DASHBOARDS_ENABLED=true` and `ROOMS_ENABLED=true` on SaaS (reconciling `PRD-303` `#1934` and `PRD-300` audience defaults), and persist `deliverable_card@1` **[I]** in `Message.parts`.
- **Wave 2 — Multi-Player Collaboration & 1-Click Channels:** Add `owner_user_id`/`reviewer_user_id` (`ON DELETE SET NULL`) + `@mentions` on `board_tasks`, add optimistic concurrency (`lock_version` → `409 Conflict`) on `board_tasks`, `workflow_recipes`, and `skills`, add route-level own-draft deletion for `editor` and `editor`/`viewer` role changes for `admin` (retaining `STEP_UP`), add Deliverables Share/Fork-to-Mission, and ship 1-click **Add to Slack** OAuth + **Meta Embedded Signup** for WhatsApp (reusing `connectors_oauth.py`), honest Discord outbound-only badging, and a Telegram target-chat picker.
- **Wave 3 — Local→SaaS Import & User-Bound PATs (`ak_usr_`):** Enable sandboxed `.automatos-workspace` import on SaaS (`workspace_import=True`, S3 staging, durable `PRD-276` worker job, re-embedding billing per §3.3) and ship user-bound Personal Access Tokens (`ak_usr_...`, deliberately extending `PRD-299` D5 and `PRD-302` D5) + RFC 8628 browser CLI login (`automatos auth login --browser`).

### Non-goals (this PRD)

- **Inline chat charts (`PRD-300` `#1932`) and Grill-Me decision interviews (`PRD-306`).** Covered in those PRDs.
- **FinOps USD budgets and external AI Gateways.** Covered in draft `PRD-307`.
- **Hosted multi-tenant coding sandboxes on SaaS.** Remains gated behind isolated sandbox runners.
- **Enterprise OIDC/SCIM directory sync.** Covered by `PRD-277`.

---

## 5. Design

### 5.1 Wave 1 — Activation Funnel & Multi-Workspace Switching

1. **Scalable new-trial grant abuse protection (`services/credits/trial.py`, `config.py`):**
   - Raise `TRIAL_GLOBAL_DAILY_CREDITS` to the owner-approved launch cap (§3.1) AND add per-identity/IP/email-domain velocity controls in `grant_trial()` (1 trial grant per verified user, configurable burst cap per `/24`, disposable-domain blocklist) plus a 75% daily-grant-pool ops alert.
2. **Self-serve team monetization (`config.py`, `scripts/stripe_setup.py`, `services/billing/checkout.py`, `frontend/components/onboarding/trial-exhausted-banner.tsx`):**
   - Flip `business.self_serve = True` (`25` seats) once owner approves Stripe Price IDs (§3.2), wiring `stripe_setup.py`, `checkout.py`, and seat-limit enforcement.
   - Keep `TrialExhaustedBanner` (and Theme SDK `cards.TrialExhaustedBanner`) strictly on `isWorkPaused(summary)` for contract compatibility, reordering its primary CTA to **Upgrade to Pro** with **"Or bring your own API key"** as a secondary disclosure; add a separate low-balance nudge banner (`summary.low && !isWorkPaused(summary)`) linking to `/settings/billing` (for managers) or prompting non-managers to contact their workspace admin.
3. **User-facing `GET /api/workspaces`, `StudioSidebar` switcher & Clerk identity polish:**
   - **New endpoint `GET /api/workspaces`** (`orchestrator/api/workspaces.py`, reusing `core.auth.person.workspaces_of`, registered in `route-manifest.json` and covered by `test_p2w2_authz_boundary_sweep.py`): returns all active workspaces the signed-in user belongs to (`id`, `name`, `role`, `is_personal`).
   - Add a compact workspace switcher dropdown in `StudioSidebar` updating `localStorage.last_active_workspace` and invalidating React Query caches cleanly.
   - Backfill `users.name` in `core/auth/user_link.py:112-114` whenever `users.name IS NULL` (from Clerk JWT custom claim, webhook, or one-time Clerk Backend API lookup).
   - Add a **"Sign out and switch account"** button on `/accept-invitation` on email mismatch.
4. **SaaS defaults & persistent chat Deliverables (`config.py`, `consumers/chatbot/turn_parts.py`):**
   - Enable `DASHBOARDS_ENABLED=true` and `ROOMS_ENABLED=true` by default under `AUTH_EDITION=saas` (retaining env kill switches; coordinates with open PR `#1934` `PRD-303` End Users in Rooms).
   - **Owner decision on `PRD-300` dashboard default audience (D4):** `PRD-300` currently defaults new dashboards to `audience="managers"` so cost/telemetry tiles are not accidentally exposed to viewers. Keeping `audience="managers"` as default while making the `"Share with whole workspace"` toggle one click on creation avoids reversing `PRD-300`'s safety default (alternatively, owner may opt to default non-manager-feed dashboards to `audience="workspace"`).
   - Introduce and persist `deliverable_card@1` **[I]** in `Message.parts` (matching `dashboard_card@1` in `#1932`) so Deliverable previews generated in chat survive page reload.

### 5.2 Wave 2 — Multi-Player Collaboration & 1-Click Channels

1. **Multi-player Kanban & optimistic concurrency (`core/models/core.py`, `api/board_tasks.py`, `api/workflow_recipes.py`, `api/skills.py`):**
   - Add nullable `owner_user_id` and `reviewer_user_id` (`ForeignKey("users.id", ondelete="SET NULL")`) strictly to **`board_tasks`** (never `workflow_recipes` or `skills`, which mix global Marketplace items with workspace items).
   - Add `lock_version` (`Integer`, default `1`, server-incremented on every mutation) to **`board_tasks`**, **`workflow_recipes`**, and workspace **`skills`** (named `lock_version` to avoid colliding with `Skill.skill_version` and `SkillVersion`!).
   - Accept optional `If-Match` / `expected_version` on `PATCH`/`PUT`; return HTTP `409 Conflict` with `{current_version, updated_by, updated_at}` on concurrent edit mismatch.
   - Support `@mentions` in board comments/notes (`@<handle>` resolved against active workspace members) emitting in-app notifications.
2. **Refined Team RBAC (`modules/policy/roles.py`, `api/board_tasks.py`, `api/deliverables.py`, `api/team.py`):**
   - **Own-draft deletion for `editor` (route-level ownership check — NOT widening global `documents:delete`):**
     - `BoardTask`: `editor` may delete a task in `status == "inbox"` where `created_by_type == "user"` and `created_by_id == str(caller_user_id)`.
     - `Deliverable`: add nullable `created_by_user_id` (`FK -> users.id`, `ON DELETE SET NULL`) and allow `editor` to delete an unshared/draft deliverable they created.
     - *(Dashboards remain `workspace:manage`-only per `PRD-300` — `editor` cannot create or delete dashboards.)*
   - Grant `admin` `members:change_role` strictly for `editor` ↔ `viewer` transitions, **preserving `STEP_UP` (`api/team.py:40` **[T]**) and `F152`** (never promoting to `owner`, never demoting `owner`, and only `owner` promotes/demotes `admin`).
3. **Deliverables Hub collaboration (`frontend/components/deliverables/`, `api/deliverables.py`):**
   - Implement **Share** (workspace-scoped permalink + role check) and **Fork to Mission** (pre-fills a new Mission brief with the Deliverable attached).
4. **1-Click SMB Channels (reusing `api/connectors_oauth.py` state/CSRF infrastructure):**
   - **OAuth security baseline:** HMAC-signed, single-use `state` bound to `(workspace_id, user_id)`, strict redirect-URI pinning, and `workspace:manage` + `require_step_up`.
   - **Slack:** 1-click **"Add to Slack"** OAuth v2 install storing encrypted bot token + team ID and verifying webhook signatures.
   - **WhatsApp:** **Meta Embedded Signup** (behind `WHATSAPP_EMBEDDED_SIGNUP_ENABLED`) + inbound image/PDF/audio attachment extraction (`<= 10 MiB`, MIME allowlist) + 24-hour session-window template notice.
   - **Discord:** Badge explicitly as **"Outbound notifications only"** until inbound Gateway/Interactions support ships.
   - **Telegram:** Store known authorized chat IDs and expose a default-chat picker in Channel Settings.

### 5.3 Wave 3 — Local-to-SaaS Import & User-Bound PATs (`ak_usr_`)

1. **Sandboxed `.automatos-workspace` import on SaaS (`core/editions.py`, `api/workspace_move.py`, `services/workspace_move/`, resolving `PRD-273` §8-Q8 & §9):**
   - Enable `workspace_import=True` on `AUTH_EDITION=saas` with an explicit SaaS upload ceiling (`WORKSPACE_IMPORT_SAAS_MAX_UPLOAD_MB = 50`, separate from self-hosted `WORKSPACE_IMPORT_MAX_UPLOAD_MB = 512` at `config.py:1381` **[T]**).
   - Stage uploaded archives in S3/object storage and execute imports as a durable **`PRD-276` `jobs.jobs` worker job** (replacing `api/workspace_move.py:325`'s in-process `BackgroundTasks` + local temp file).
   - Retain `PRD-273` `table_map.py`'s strict exclusion of credentials (`reconnect: {apps, channels}`), enforce zip-slip & zip-bomb bounds, remap owner/member references to the importing workspace owner, enforce owner-approved re-embedding billing/quota (§3.3), and validate imported skills through Core's real skill validator pipeline (`core/services/skill_materializer.py` + `core/security/git_sanitizer.py`).
2. **User-bound Personal Access Tokens (`ak_usr_...`) & RFC 8628 Browser CLI Login (deliberately extending `PRD-299` D5 & `PRD-302` D5):**
   - *Explicit reconciliation with `PRD-299` D5 & `PRD-302` D5:* `PRD-299` D5 and `PRD-302` D5 intentionally shipped v1 MCP-In and CLI with workspace-scoped `ak_srv_` keys only. This wave adds user-bound `ak_usr_...` tokens as a Phase 2 extension so non-admin teammates (`editor`, `admin`, `owner`) can authenticate CLI and MCP-In under their own live identity without needing a workspace admin key.
   - **Minting & scopes:** Requires **`require_step_up`** on creation (matching `api/api_keys.py:41` **[T]**), binds each PAT to a **single `(user_id, workspace_id)`** (ignoring conflicting `X-Workspace-ID` headers with `403` so a PAT minted for workspace A can never pivot to workspace B!), and accepts optional scope narrowing (`cli:read`, `cli:write`, `mcp:call`).
   - **Runtime evaluation (`core/auth/bearer_registry.py` & `/api/v1/mcp`):** Unlike `ak_srv_` (`user_id=None`), `ak_usr_` populates `RequestContext.user` / `user_id` with `auth_type="pat"`, intersects declared PAT scopes with the user's **live** `WorkspaceMember` role on every request (removing a user or lowering their role takes effect immediately), works on `/api/v1/mcp` under the user's live workspace permissions (still honoring `core/security/server_key_excluded.py` for MCP/discovery actions excluded from bearer keys), and is **refused on human-only HTTP routes** via route-level `refuse_server_key` (`api/dashboards_common.py:43-50`, `api/dashboards.py:30`, billing, role changes, and key minting/revocation — a PAT can never mint/revoke keys or escalate privileges).
   - **RFC 8628 device-authorization (`automatos auth login --browser`):** `POST /api/auth/device-code`, Studio approval page `/auth/cli`, 10-minute expiry, 5-second poll interval + `slow_down`, per-IP rate limit, single-use consumption, CSRF check, and `require_step_up` on browser approval.

---

## 6. Security & Compatibility Invariants

- **PAT privilege ceiling & workspace pinning:** An `ak_usr_` PAT is bound to one `(user_id, workspace_id)`, never honors a mismatched `X-Workspace-ID`, never exceeds the user's live workspace role, is excluded from `refuse_server_key` human-only HTTP routes (`api/dashboards_common.py:43-50`), `core/security/server_key_excluded.py` MCP actions, and key-management / billing / role-change endpoints, and is revoked immediately upon workspace removal.
- **SaaS import isolation:** Imported `.automatos-workspace` bundles never carry credentials, cannot override plan tiers or roles, run off-request in durable `PRD-276` workers via object storage, validate skills via `skill_materializer.py` + `git_sanitizer.py`, and fail closed on zip-bombs or unpaid re-embedding overages.
- **OAuth CSRF & media safety:** Channel OAuth binds `state` to `(workspace_id, user_id)` with `require_step_up`; WhatsApp inbound media enforces MIME allowlist and `<= 10 MiB` cap before staging.
- **Backward compatibility:** Clients omitting `expected_version` continue to succeed; Theme SDK `TrialExhaustedBanner` preserves exhausted-only semantics; existing `ak_srv_` keys and `PRD-300` dashboard guards remain unchanged.

---

## 7. Migration & Rollback

- **Additive migrations only:** `board_tasks.owner_user_id`, `board_tasks.reviewer_user_id`, `deliverables.created_by_user_id`, and `lock_version` (`DEFAULT 1 NOT NULL`) on `board_tasks`, `workflow_recipes`, and `skills` are additive with safe defaults; rolling back the app binary ignores the extra columns cleanly.
- **Feature-flag kill switches:** `DASHBOARDS_ENABLED`, `ROOMS_ENABLED`, `WHATSAPP_EMBEDDED_SIGNUP_ENABLED`, `WORKSPACE_IMPORT_SAAS_MAX_UPLOAD_MB` (setting `0` disables SaaS import), and `PAT_ENABLED` allow instant rollback of every wave without schema rollback.

---

## 8. Waves, Verification Plan & How We Will Know It Worked

| Wave | Scope | Verification (`$0` local) |
|---|---|---|
| **Wave 1** | Raised trial grant cap + velocity throttle, `business.self_serve=True` (+ Stripe checkout/setup), Upgrade-first `TrialExhaustedBanner` + low-balance nudge, `GET /api/workspaces` + `StudioSidebar` switcher, Clerk `users.name` backfill, SaaS defaults, `deliverable_card@1` | Pytest (`GET /api/workspaces`, `grant_trial` velocity throttle, Clerk name backfill, `Message.parts` persistence, `route-manifest.json` + authz sweep) + Vitest (switcher, banner CTA order & Theme SDK compat, invite sign-out) |
| **Wave 2** | `board_tasks` `owner_user_id`/`reviewer_user_id`/`@mentions`, `lock_version` `409` optimistic lock, route-level `editor` own-draft delete & `admin` role update (`STEP_UP`), Deliverables Share/Fork, Slack OAuth + WhatsApp Embedded Signup + Discord badge + Telegram picker | Pytest (`409` conflict, ownership/RBAC + `STEP_UP` matrix, OAuth state/CSRF, media byte/MIME caps) + Vitest (board assignee/mentions, conflict banner, channel UI) |
| **Wave 3** | Sandboxed SaaS `.automatos-workspace` import (`PRD-276` job + S3 staging + `50 MiB` cap + `skill_materializer.py` + re-embedding billing), `ak_usr_` PATs (`STEP_UP`, live role intersection, workspace pinning, `/api/v1/mcp`, `refuse_server_key` + `server_key_excluded.py`), RFC 8628 browser CLI login | Pytest (zip-bomb/credential-exclusion/skill-validation import tests, PAT cross-workspace `403`, instant revocation, `refuse_server_key`/`server_key_excluded` refusal, device-code rate limit/expiry/CSRF) + `automatos-cli` ASGI contract tests |

### How we will know it worked (Success Criteria)

1. **Zero false trial-grant lockouts under organic launch load:** Simulated 50 unique-user signups/day succeed while 20 rapid signups from one `/24` or disposable domain are blocked by velocity rules before exhausting the daily pool.
2. **Zero silent concurrent-edit clobbers:** Two simultaneous Studio `PATCH` calls on the same `BoardTask`, `WorkflowTemplate`, or workspace `Skill` result in `200` for the first and `409 Conflict` with `{current_version, updated_by, updated_at}` for the second.
3. **100% live-role enforcement for `ak_usr_` PATs:** Demoting an `editor` to `viewer` or removing them from a workspace causes the very next CLI or `/api/v1/mcp` call with their `ak_usr_` token to fail with `403`/`401` immediately, and presenting a workspace-A PAT with `X-Workspace-ID: B` always returns `403`.
4. **End-to-end Local→SaaS migration passes cleanly:** Exporting a local workspace (`.automatos-workspace`) and importing it via the SaaS worker job restores agents, playbooks, and validated skills with zero leaked credentials and deterministic re-embedding billing.

---

## 9. Decisions (Awaiting Owner Approval)

| # | Decision | Recommendation | Status |
|---|---|---|---|
| **D1** | Unlock >5 seats self-serve on SaaS (§3.2)? | **Flip `business.self_serve = True` (25 seats)** after owner confirms Stripe Price IDs; optionally add per-seat add-ons on `pro` | **[?]** |
| **D2** | New `TRIAL_GLOBAL_DAILY_CREDITS` grant cap on SaaS (§3.1)? | Owner-confirmed daily cap paired with per-user + IP-velocity limits, disposable-domain blocking, and 75% ops alert | **[?]** |
| **D3** | Default `DASHBOARDS_ENABLED` and `ROOMS_ENABLED` on `AUTH_EDITION=saas`? | **`true` for both** (retaining env flags as kill switches; coordinated with `PRD-303` `#1934`) | **[?]** |
| **D4** | Default `audience` for newly created dashboards? | **Keep `PRD-300`'s `audience="managers"` default** with a prominent 1-click `"Share with workspace"` option (avoids weakening `PRD-300`'s safety posture unless owner opts to flip it) | **[?]** |
| **D5** | Optimistic locking (`lock_version`) when `expected_version` is omitted? | **Accept for backward compatibility** on API/CLI callers; Studio UI always sends `expected_version` and enforces `409 Conflict` | **[?]** |
| **D6** | `admin` `members:change_role` scope? | Allow `admin` to change `editor` ↔ `viewer` (keeping `STEP_UP`); only `owner` promotes/demotes `admin` (preserving `F152`) | **[?]** |
| **D7** | SaaS `.automatos-workspace` cap, worker execution & re-embedding billing (§3.3)? | **`50 MiB` cap**, S3 staging + `PRD-276` worker job, credentials stripped (`PRD-273` `table_map.py`), skill validation via `skill_materializer.py` + `git_sanitizer.py`, plus owner-chosen re-embedding billing option | **[?]** |
| **D8** | User-bound PAT (`ak_usr_`) contract (extending `PRD-299` D5 & `PRD-302` D5)? | Single-workspace bound (`X-Workspace-ID` mismatch → `403`), `require_step_up` on creation, live role intersection on REST + `/api/v1/mcp`, excluded from `refuse_server_key` HTTP routes, `server_key_excluded.py` MCP actions, and key/billing/role endpoints | **[?]** |
| **D9** | Should `automatos auth login --browser` default to minting a user PAT? | **Yes** (RFC 8628 device-code flow with `require_step_up`, 30-day default expiry, user-revocable in Studio) | **[?]** |
| **D10** | Split Waves 1–3 into separate implementation PRDs or track under `PRD-304`? | **Keep unified here for review; execute as independent Wave 1 / Wave 2 / Wave 3 PR stacks** | **[?]** |
