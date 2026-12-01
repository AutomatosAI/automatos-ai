# PRD-284: Enterprise install-wide Bedrock model lock, automatic first-boot wiring, and enterprise UI honesty

**Status:** Draft for review (rev 2 — addresses PRD & CodeRabbit review), 1 Dec 2026. No code has been written.
**Owner:** Dave · **Reviewer:** Gerard
**Grounded on:** `automatos-ai` `main @ ef99bc5cf` (`v0.11.0`), read on 1 Dec 2026. 284 is the next free number (`PRD-283` is the highest on `main`).
**Labels:** **[T]** read in code at `ef99bc5cf`; **[L]** observed live on a hosted `v0.11.0` enterprise install; **[I]** intended, to be confirmed during build; **[?]** open for decision.
**Relates to:** `PRD-223` (orchestrator/agent model policy), `PRD-262` (seed fingerprinting), `PRD-277` (`enterprise` edition), `PRD-278` (workload identity, Bedrock chat & embeddings, S3 Vectors), `PRD-280` (Helm chart), `PRD-282` (outbound callers inventory), and enterprise install architecture change **C-20** (install-wide model lock) & **C-11** (Bedrock embeddings).

---

## 1. Introduction

Live deployment of `v0.11.0` in `enterprise` edition proved that Automatos already authenticates to AWS services via EKS Pod Identity (`AWS_USE_WORKLOAD_IDENTITY=true`) with zero static keys, and `PRD-278` already implemented both Bedrock Converse chat (`bedrock_client.py`) and Bedrock Titan v2 embeddings (`bedrock_embedding.py`).

Four concrete gaps remain before an enterprise install boots straight into a working, zero-click, locked-down AWS Bedrock deployment:

1. **No install-wide provider/model lock (C-20).** `PRD-223` already provides workspace-level model policy (`orchestrator/core/llm/model_policy.py` **[T]**), but there is no outer install-wide env lock holding an enterprise install to AWS Bedrock and its approved model IDs. On a fresh install, `orchestrator_llm`, `system_llm`, and newly seeded agents still default to `anthropic` / `claude-haiku-5-5` (`orchestrator/core/llm/defaults.py:18-19` **[T]**), and several direct SDK callers bypass `LLMManager` and `EmbeddingManager` (`PRD-282 US-101` **[T]**).
2. **Allowed Bedrock models are missing from the model catalog (`llm_models`).** `seed_models.py` only seeds legacy Claude 3.x / Llama 3.1 Bedrock rows, `provider_catalog_sync.SYNCABLE_PROVIDERS` has no Bedrock entry, and `_get_or_create_from_cache` only auto-creates OpenRouter routes **[T]**. Attempting to save `eu.anthropic.*` or `amazon.nova-*` through Settings → Orchestrator or agent model endpoints currently fails (`422 Unknown model` / `400 Invalid model_id`) and leaves pickers empty.
3. **Helm chart & Settings UI gaps for Bedrock and S3 Vectors.** `charts/automatos/values.yaml` has no structured `edition.enterprise.models` block mirroring `automatos-enterprise`'s `workload_roles.models` (`foundation_models` / `inference_profiles` + `embedding`), and both `seed_system_settings.py:260` and `frontend/components/settings/LLMTierCard.tsx:55-58` omit `bedrock` from embedding provider options (and `LLMTierCard.tsx` omits `s3vectors` from `VECTOR_STORE_OPTIONS`) **[T]**.
4. **Enterprise exposure returns `"local"` / `"Local edition"`.** Because `enterprise` sets `billing=False`, `GET /api/workspaces/current` falls into `exposure_for_local_edition()` (`orchestrator/api/workspaces.py:131-134` **[T]**), returning `exposure.plan = "local"` and `exposure.display_name = "Local edition"` on a hosted enterprise install.

This PRD closes all four gaps so that deploying Automatos Enterprise with Terraform + Helm automatically wires Bedrock chat, system LLM, catalog entries, and embeddings on first boot, enforces the install's allowed model list fail-closed across every writer and runtime caller, and reports honest enterprise exposure identity.

---

## 2. What exists today

| Area | Today (`ef99bc5cf` / `v0.11.0`) | Where |
|---|---|---|
| Bedrock chat auth | `BedrockProvider` uses `bedrock-runtime` Converse API; with `AWS_USE_WORKLOAD_IDENTITY=true` and no stored key, `with_workload_identity()` binds the pod's IAM role and `AWS_REGION` (`PRD-278 US-103/US-105`). | `orchestrator/core/llm/clients/bedrock_client.py:19-93`, `core/llm/key_resolver.py:134-150`, `core/llm/providers.py:170-174, 289-316` **[T]** |
| Bedrock embeddings & sizes | `embedding_manager._provider_and_model()` already reads `EMBEDDING_PROVIDER=bedrock` from env before any DB row (`PRD-278 US-501`), and `embedding_sizes.py` reads `EMBEDDING_MODEL`, `VECTOR_STORE_DIMENSIONS`, `S3_VECTORS_DIMENSION`, and `FIELD_EMBEDDING_DIM` exclusively from env for Bedrock. | `orchestrator/core/llm/clients/bedrock_embedding.py:5-147`, `core/llm/embedding_manager.py:25-103`, `core/llm/embedding_sizes.py` **[T]** |
| Existing model policy (PRD-223) | `core/llm/model_policy.py` implements `check_orchestrator_model` and `check_model_for_agent` (DB-backed `system_settings` category `model_policy`, fail-open when storage is unreadable), already wired into `api/agent_model_config.py:37`, `api/workspaces.py:871`, `modules/agents/factory/agent_factory.py:921`, `modules/tools/discovery/handlers_agents.py:225,361`, and `consumers/chatbot/spoken_model.py:102`. No outer env-driven install lock exists yet. | `orchestrator/core/llm/model_policy.py:41-120` **[T]** |
| Model catalog (`llm_models`) | `seed_models.py` only seeds legacy Claude 3.x / Llama 3.1 Bedrock rows; `core/services/provider_catalog_sync.py` `SYNCABLE_PROVIDERS` is `("openrouter", "nvidia", "anthropic")`; `_get_or_create_from_cache` only auto-creates OpenRouter routes. | `orchestrator/core/seeds/seed_models.py`, `core/services/provider_catalog_sync.py`, `api/agent_model_config.py`, `api/workspaces.py` **[T]** |
| Default provider & seed fingerprinting | `defaults.py` hardcodes `DEFAULT_LLM_PROVIDER = "anthropic"` and `DEFAULT_LLM_MODEL = "claude-haiku-5-5"`. `seed_system_settings` runs in the fingerprint-gated leader stage (`core/seeds/leader_stage.py`, `core/seeds/fingerprint.py`) and promises never to overwrite existing user values. `auto_model_sync.restamp_inheriting_auto_agents(db)` only updates inheriting Auto rows. | `orchestrator/core/llm/defaults.py:18-19`, `core/seeds/seed_system_settings.py:58-65, 883-898`, `core/seeds/fingerprint.py`, `core/llm/auto_model_sync.py:199-262` **[T]** |
| Direct SDK / non-`LLMManager` callers | Multiple modules instantiate provider SDK clients or sync external catalogs outside `LLMManager`/`EmbeddingManager` (`services/themes/llm_stage.py:262`, `core/services/plugin_security_scanner.py:386`, `modules/rag/ingestion/multimodal/processors.py:721`, `api/memory_stats.py:848`, `core/llm/rerank_manager.py`, `core/llm/decisions/*`, `openrouter_analytics.py`, `anthropic_catalog_sync.py`, `openrouter_sync_service.py`, image generation, `empty_completion_fallback_model`). | `docs/PRDS/PRD-282-US-101-OUTBOUND-CALLERS.md` and cited modules **[T]** |
| Inference profiles on Bedrock | Live AWS Bedrock check in `eu-north-1` shows `amazon.titan-embed-text-v2:0` and `amazon.nova-lite-v1:0` support `ON_DEMAND`, whereas every Anthropic Claude 4.x/5.x model (`anthropic.claude-haiku-4-5-20251001-v1:0`, `claude-sonnet-4-6`, etc.) supports `INFERENCE_PROFILE` only (`eu.anthropic.*`). `bedrock_client.py:45` lists `("us.", "eu.", "apac.", "jp.", "au.", "global.")`, whereas `automatos-enterprise` TF validation currently omits `jp.`. | `orchestrator/core/llm/clients/bedrock_client.py:44-45, 105-111` **[T]**; AWS Bedrock `eu-north-1` **[L]** |
| System settings write routes | `api/system_settings.py` exposes `PUT /{setting_id}`, `POST /`, `POST /bulk-update`, `POST /reset-to-defaults`, and `DELETE /{setting_id}`; Auto also writes via `platform_update_system_setting` (`modules/tools/discovery/actions_workspace.py:244`). `seed_system_settings.py:260` `embeddings.provider` options omit `bedrock`. | `orchestrator/api/system_settings.py`, `modules/tools/discovery/actions_workspace.py:244`, `core/seeds/seed_system_settings.py:260` **[T]** |
| Settings UI dropdowns | `EMBEDDING_PROVIDER_OPTIONS` omits `bedrock`; `VECTOR_STORE_OPTIONS` omits `s3vectors`. | `frontend/components/settings/LLMTierCard.tsx:55-58` **[T]** |
| Enterprise workspace exposure | `GET /api/workspaces/current` branches on `editions.current().billing`, calling `exposure_for_local_edition()` (`plan="local"`, `display_name="Local edition"`) in `enterprise`. `seed_default_workspace.py:30` seeds `DEFAULT_WORKSPACE_NAME = "Default workspace"`. | `orchestrator/api/workspaces.py:131-134`, `services/plan_tiers.py:325-345`, `core/seeds/seed_default_workspace.py:30` **[T]** |

---

## 3. Goals, Prerequisites & Non-goals

### Goals
- An enterprise install configured with `edition.enterprise.models` boots ready to chat, run system tasks, and embed documents on AWS Bedrock via EKS Pod Identity with **zero manual Settings UI setup**.
- When the install lock is active, **every model and embedding path in scope fails closed** if a caller tries to leave the locked provider or call an unapproved model ID — across API writes (`422`), `LLMManager`, `EmbeddingManager`, and the inventoried non-`LLMManager` callers in §4.2.
- Every allowed Bedrock model/profile ID is seeded into `llm_models` (with metadata and pricing) so pickers, agent saves, and `turn_cost_ceiling_usd` work out of the box.
- Both direct foundation models (`amazon.nova-lite-v1:0`, `amazon.titan-embed-text-v2:0`) and Bedrock geographic inference profiles (`eu.anthropic.*`, `us.anthropic.*`, etc.) work first-class.
- `GET /api/workspaces/current` reports honest `enterprise` exposure identity (never `"local"` / `"Local edition"`), and Settings UI supports `bedrock` embeddings, `s3vectors`, and locked-mode display.

### Hard prerequisites & security boundary
- **AWS IAM (`automatos-enterprise` `workload-roles` + bootstrap ceiling) is the real enforcement boundary.** The application-layer allowlist (`ENTERPRISE_ALLOWED_MODELS`) provides early fail-closed UX and prevents unintended calls; it **must be a subset of the API pod role's IAM `bedrock:InvokeModel*` grants** (otherwise an allowed-but-ungranted model fails with Bedrock `AccessDeniedException` on first call).
- **Zero-click Claude in EU regions is gated on `automatos-enterprise` `ENT-007 §9 Q7`.** In `automatos-enterprise`, `install/modules/workload-roles/variables.tf:90-93` notes that the bootstrap ceiling currently permits foundation models in the install's own region only, refusing cross-region inference profiles at runtime until `ENT-007 §9 Q7` (the measured 38-character ceiling widening + `network.model_destination_regions`) lands. Because live AWS Bedrock checks in `eu-north-1` showed every Claude 4.x/5.x model is `INFERENCE_PROFILE`-only, **a locked `eu-north-1` install can prove Nova (`amazon.nova-lite-v1:0`) + Titan Embed v2 (`amazon.titan-embed-text-v2:0`) immediately, while the "zero-click Claude" acceptance criterion is explicitly gated on `ENT-007 §9 Q7` landing in `automatos-enterprise`**.

### Non-goals
- **Worker coding agent proxy (C-15):** proxying `automatos-worker` model calls through `automatos-api` (`#1618`) remains a separate `[Production]` change.
- **Per-workspace Bedrock IAM roles:** all locked enterprise model calls use the API pod's workload identity role (`PRD-278`) — static AWS keys are refused under the lock.
- **Azure OpenAI / Vertex AI lock implementations:** the seam uses `providers.py`'s `workload_identity=True` capability so future clouds plug in cleanly (`PRD-278 G3`), with AWS Bedrock implemented first.

---

## 4. Design

### 4.1 Environment settings & start-up validation (Wave 1 — `US-101`)

Five enterprise-only environment variables (all unset by default so `local`, `saas`, and unlocked `enterprise` installs are unaffected):

| Variable | Form | Meaning |
|---|---|---|
| `ENTERPRISE_LLM_PROVIDER` | `bedrock` (empty = unlocked) | Locks the install to this provider. Refused in non-`enterprise` editions if set; refused on any value other than `bedrock` (until another `workload_identity=True` provider exists). |
| `ENTERPRISE_ALLOWED_MODELS` | Comma-separated chat model / inference-profile IDs | Required when `ENTERPRISE_LLM_PROVIDER` is set. Every chat/orchestrator/system/agent call must match an exact trimmed entry. Accepts direct chat model IDs (`amazon.nova-lite-v1:0`) and geographic inference profiles (`eu.anthropic.claude-haiku-4-5-20251001-v1:0`). **Refuses known embedding IDs (`BEDROCK_EMBEDDING_MODELS`)** to prevent flattening hazards. |
| `ENTERPRISE_DEFAULT_MODEL` | One ID in `ENTERPRISE_ALLOWED_MODELS` | Optional when `ENTERPRISE_ALLOWED_MODELS` has exactly 1 entry (defaults to that entry); **required when more than 1 model is listed** so list order cannot silently pick the wrong default. Seeds `orchestrator_llm.model` and Auto. |
| `ENTERPRISE_SYSTEM_MODEL` | One ID in `ENTERPRISE_ALLOWED_MODELS` | Optional; defaults to `ENTERPRISE_DEFAULT_MODEL`. Seeds `system_llm.model`. |
| `ENTERPRISE_EMBEDDING_MODEL` | One ID in `BEDROCK_EMBEDDING_MODELS` (e.g. `amazon.titan-embed-text-v2:0`) | **Required when `ENTERPRISE_LLM_PROVIDER=bedrock`** (so a full lock never leaves embeddings unlocked on an outside provider), and **refused when `ENTERPRISE_LLM_PROVIDER` is unset** (no half-locked embedding-only state). |

**Start-up rules (`core/edition_start_up.py`, all raising `EditionNotReady`):**
1. **All-or-none lock:** Setting any of `ENTERPRISE_ALLOWED_MODELS`, `ENTERPRISE_DEFAULT_MODEL`, `ENTERPRISE_SYSTEM_MODEL`, or `ENTERPRISE_EMBEDDING_MODEL` without `ENTERPRISE_LLM_PROVIDER` is refused. Setting `ENTERPRISE_LLM_PROVIDER=bedrock` without both `ENTERPRISE_ALLOWED_MODELS` and `ENTERPRISE_EMBEDDING_MODEL` is refused.
2. **Workload identity mandatory:** When `ENTERPRISE_LLM_PROVIDER=bedrock`, **`AWS_USE_WORKLOAD_IDENTITY=true` is required** and static `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_BEARER_TOKEN_BEDROCK` env credentials are refused — matching the single workload-identity guarantee in §3 (and CodeRabbit's finding).
3. **Raw `AWS_REGION` check:** Because `config.py:1657` defaults `AWS_REGION` to `us-east-1`, start-up reads `os.environ.get("AWS_REGION")` directly and refuses if unset or blank.
4. **Canonical profile prefixes & region-geography validation:** Define one canonical `BEDROCK_PROFILE_PREFIXES = ("us.", "eu.", "apac.", "au.", "jp.", "global.")` in `model_policy_install.py` (reused by `bedrock_client.py`, error hints, Helm validation, and synced with `automatos-enterprise` TF validation). Start-up checks that every regional prefix (`eu.`, `us.`, `apac.`, `au.`, `jp.`) in `ENTERPRISE_ALLOWED_MODELS` matches the geography of `AWS_REGION` (e.g. `eu.*` requires `eu-*`; `global.*` is allowed in any region only when explicitly listed), turning runtime 4xx errors into an immediate start-up `EditionNotReady`.
5. **Embedding ID & dimension checks:** Refuse any ID from `BEDROCK_EMBEDDING_MODELS` inside `ENTERPRISE_ALLOWED_MODELS`. Refuse `ENTERPRISE_EMBEDDING_MODEL` not in `BEDROCK_EMBEDDING_MODELS`, and verify `EMBEDDING_PROVIDER=bedrock` and dimension env vars (`VECTOR_STORE_DIMENSIONS`, `S3_VECTORS_DIMENSION`, `FIELD_EMBEDDING_DIM`) agree with the model's declared dimension (e.g. `1024` for Titan v2). On an existing database or S3 Vectors index whose stored vector dimension disagrees (e.g. upgrading from 2048-dim `qwen/qwen3-embedding-8b` to 1024-dim Titan v2), **fail closed at start-up with `EditionNotReady` naming the mismatch and pointing to the re-embed runbook** rather than orphaning stored vectors.

### 4.2 Integration with PRD-223 `model_policy.py`, single write chokepoint & caller disposition (Wave 1 — `US-103`)

**No parallel policy stack:**
- Put the pure, DB-free env parser and validator in `orchestrator/core/llm/model_policy_install.py` (`InstallModelPolicy`, `current_install_policy()`, `check_install_chat_model(provider, model_id)`, `check_install_embedding_model(provider, model_id)`).
- Wire `check_install_chat_model` as the **outermost (first) check** inside PRD-223's existing `core/llm/model_policy.py` (`check_orchestrator_model` and `check_model_for_agent`), following PRD-223's *"a workspace may restrict, never loosen"* rule. Because the install lock reads env rather than the DB, it is **fail-closed, always** — it must never inherit PRD-223's `"storage unreadable → ALLOW"` fallback.
- Every existing PRD-223 call site (`api/agent_model_config.py`, `api/workspaces.py::_validate_orchestrator_model`, `agent_factory.py`, `handlers_agents.py`, `spoken_model.py`) inherits the install lock automatically.

**Write-boundary chokepoint (`HTTP 422` matching PRD-223):**
- Route every `system_settings` mutation through a single settings-service chokepoint (`check_system_setting_write(category, key, value)`), enforced across **all** writers:
  - `api/system_settings.py`: `PUT /{setting_id}`, `POST /`, `POST /bulk-update`, `POST /reset-to-defaults`, `DELETE /{setting_id}`
  - Auto's `platform_update_system_setting` tool (`modules/tools/discovery/actions_workspace.py:244`)
  - BYOK provider key save/override endpoints (refuse enabling non-locked providers with `422`)
- Under an active lock, `seed_system_settings` seeds `default_value` for `orchestrator_llm`, `system_llm`, and `embeddings` from the active policy so `POST /reset-to-defaults` resets to the locked Bedrock defaults rather than `anthropic` / `claude-haiku-5-5` (and `reset-to-defaults` also passes through the chokepoint).
- Add a unit test enumerating every route/tool that writes `system_settings` and asserting all pass through the chokepoint and return `HTTP 422` on violation.

**Runtime enforcement & non-`LLMManager` caller disposition:**
- `LLMManager._create_provider()` calls `check_install_chat_model()` and raises `DisallowedModelError` fail-closed before constructing any provider client.
- `EmbeddingManager` enforces `check_install_embedding_model()` (complementing `PRD-278 US-501`'s env-first `EMBEDDING_PROVIDER=bedrock` path).
- **Explicit disposition of callers outside `LLMManager`/`EmbeddingManager` (`PRD-282 US-101` inventory):**

| Caller (`ef99bc5cf`) | Disposition under active install lock |
|---|---|
| `core/llm/decisions/*` (`decision_engine.provider` defaults to `openrouter`) | **Gated & reconciled:** seed/reconcile `decision_engine.provider`/`model` to locked Bedrock default and enforce `check_install_chat_model`. |
| `services/themes/llm_stage.py:262`, `core/services/plugin_security_scanner.py:386` (direct `anthropic.Anthropic`) | **Disabled / refused under lock** (`DisallowedModelError`) unless refactored onto `LLMManager`; never instantiate direct `Anthropic` client when locked. |
| `modules/rag/ingestion/multimodal/processors.py:721`, `api/memory_stats.py:848` (direct `OpenAI`) | **Disabled / refused under lock** (`DisallowedModelError`); never instantiate direct `OpenAI` client when locked. |
| `core/llm/rerank_manager.py` (Cohere rerank) | **Disabled under lock** (no-op / skip rerank with info log, never call external Cohere API). |
| `core/llm/clients/openrouter_embedding.py`, `openrouter_analytics.py`, `anthropic_catalog_sync.py`, `openrouter_sync_service.py` | **Disabled under lock** (sync/analytics jobs return skipped; `openrouter_embedding` refused). |
| Image generation (`DEFAULT_IMAGE_GEN_MODEL`), `empty_completion_fallback_model` | **Disabled / refused under lock** unless explicitly in `ENTERPRISE_ALLOWED_MODELS` (no silent fallback to an outside model). |
| Memory store embedder (`FIELD_EMBEDDING_DIM`) | **Wired to Bedrock Titan v2** via env (`US-201` renders `FIELD_EMBEDDING_DIM=1024`). |

- Add an AST regression test (modeled on `test_prd277_no_raw_edition_checks.py`) forbidding new direct third-party LLM SDK instantiations (`anthropic.Anthropic`, `openai.OpenAI`, `AsyncOpenAI`, etc.) outside `orchestrator/core/llm/clients/`.

### 4.3 Bedrock catalog seeding (`llm_models`), fingerprint-safe seeding & reconciliation (Wave 1 — `US-102`, `US-104`)

1. **Bedrock catalog upsert (`US-104`):**
   - Add a Bedrock metadata registry (covering Bedrock Nova, Titan, and Claude 4.x/5.x models and their geographic inference profile aliases: `context_window`, `max_output_tokens`, `supports_functions=True` for chat/tool models, and input/output pricing for `turn_cost_ceiling_usd` & usage tracking) with safe documented defaults for future unlisted Bedrock IDs.
   - During the seed stage when the install lock is active, upsert an `llm_models` row (`serving_provider="bedrock"`, `is_active=True`) for every ID in `ENTERPRISE_ALLOWED_MODELS` (plus install into `workspace_models` for the default workspace), and mark all non-allowed `llm_models` rows `is_active=False` so Settings pickers and `_get_or_create_from_cache` accept every allowed model and hide disallowed ones.
2. **Fingerprint-safe seeding & reconciliation (`US-102`):**
   - Add all five `ENTERPRISE_*` env names to `core/seeds/fingerprint.py` `CONFIG_NAMES` and `core/llm/model_policy_install.py` (plus the Bedrock catalog metadata file) to `INPUT_FILES` so `test_prd262_seed_fingerprint.py` passes and a `helm upgrade` changing only `edition.enterprise.models` reliably re-runs the leader seed stage.
   - Add `'bedrock'` to `embeddings.provider` `validation_rules.options` in `core/seeds/seed_system_settings.py:260`.
   - **Explicit documented exception to `seed_system_settings`'s "never overwrites existing user values" invariant:** document in `seed_system_settings.py` and `llm_tier_route.py` that when an active install lock renders an existing `orchestrator_llm`, `system_llm`, `decision_engine`, or `embeddings` row disallowed, `seed_system_settings` reconciles that row to the policy default, updates `default_value`, commits the session, writes an **admin audit-log entry** recording the previous and new values (in addition to a structured log line), and then calls `restamp_inheriting_auto_agents(db)` (after commit, matching `restamp_after_settings_change`). Rows already satisfying the active lock are untouched.
   - **Non-inheriting agents (`workspace_choice` Auto rows and non-Auto agents pinned to disallowed models):** they are **not silently overwritten** on boot; they fail closed at runtime (`DisallowedModelError`) and surface an actionable `"Model disallowed by install policy — select an allowed model"` notice in the agent editor (and an admin audit/banner listing affected agents).
   - `config.LLM_PROVIDER` and `config.LLM_MODEL` fall back to the active policy's provider and default model instead of `DEFAULT_LLM_PROVIDER` / `DEFAULT_LLM_MODEL`.

### 4.4 Helm chart `edition.enterprise.models` (Wave 2 — `US-201`)

Mirror `automatos-enterprise`'s `workload_roles.models` structure so D-4's Terraform-to-values wiring is a straight copy:

```yaml
edition:
  enterprise:
    models:
      # Empty: unlocked (existing behaviour). Set to "bedrock" to lock the install.
      provider: ""
      # Chat models & geographic inference profiles allowed for this install.
      # Embedding model IDs are refused here.
      chat:
        foundationModels: []
        inferenceProfiles: []
      # Required when chat has >1 entry; defaults to the sole entry when length is 1.
      default: ""
      # Optional; defaults to default.
      system: ""
      # Required when provider is "bedrock" (e.g. amazon.titan-embed-text-v2:0).
      embedding: ""
```

- Rendered into `automatos.apiEnv` (shared by `automatos-api` and `automatos-migrate`):
  - `ENTERPRISE_LLM_PROVIDER` from `provider`
  - `ENTERPRISE_ALLOWED_MODELS` joined from `chat.foundationModels` + `chat.inferenceProfiles`
  - `ENTERPRISE_DEFAULT_MODEL` / `ENTERPRISE_SYSTEM_MODEL` / `ENTERPRISE_EMBEDDING_MODEL`
  - **Plus PRD-278 US-501 embedding env vars derived directly from `embedding`:** `EMBEDDING_PROVIDER=bedrock`, `EMBEDDING_MODEL`, `VECTOR_STORE_DIMENSIONS=1024`, `S3_VECTORS_DIMENSION=1024`, `FIELD_EMBEDDING_DIM=1024` (from the model's known dimension).
- Chart render-time validation in `_enterprise_api.tpl` refuses:
  - `provider` set without both non-empty `chat` and non-empty `embedding` (or vice versa)
  - any known embedding ID (`amazon.titan-embed-*`, `cohere.embed-*`) in `chat.foundationModels` or `chat.inferenceProfiles`
  - `chat` with >1 entry and empty `default`, or `default`/`system` not in `chat`
  - invalid inference profile prefix (outside canonical `us.`, `eu.`, `apac.`, `au.`, `jp.`, `global.`)
  - `provider: bedrock` without `config.AWS_USE_WORKLOAD_IDENTITY: "true"` or `config.AWS_REGION`, or with conflicting raw `config` keys (`ENTERPRISE_*`, `LLM_PROVIDER`, `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`)
- Full `helm unittest` and `kubeconform -strict` coverage (1.31.0 and 1.37.0).

### 4.5 Enterprise UI honesty & Bedrock settings polish (Wave 3 — `US-301`, `US-302`)

1. **Enterprise exposure identity (`US-301`):**
   - Add an explicit capability field `exposure_profile: Literal["plan", "local", "enterprise"]` to `EditionCapabilities` in `orchestrator/core/editions.py` (`_SAAS → "plan"`, `_LOCAL → "local"`, `_ENTERPRISE → "enterprise"`), replacing the `if editions.current().billing` branch in `orchestrator/api/workspaces.py:131-134` with zero raw `current_name()` checks (keeping `test_prd277_no_raw_edition_checks.py` green).
   - For `"enterprise"`, return `exposure_for_plan("enterprise")` with `display_price_usd=None` and `price_label=None` (reusing `plan_tiers`'s existing unrestricted `enterprise` tier with `"display_name": "Enterprise edition"` rather than duplicating a third builder).
   - **Surface clarity:** Explicitly confirm and document the API consumer (`GET /api/workspaces/current` `exposure.plan` / `exposure.display_name`, consumed by `workspace-provider.tsx` and mobile/theme surfaces) AND audit workspace header/settings/seed surfaces to confirm where any `"Local Workspace"` text appeared on a hosted install (plus optionally support `edition.enterprise.defaultWorkspaceName` per D-3, defaulting to `"Default workspace"`).
2. **Bedrock & S3 Vectors in Settings UI + `GET /api/models/policy` (`US-302`):**
   - Add `'bedrock'` to `EMBEDDING_PROVIDER_OPTIONS` and `'s3vectors'` to `VECTOR_STORE_OPTIONS` in `frontend/components/settings/LLMTierCard.tsx:55-58`.
   - Add `GET /api/models/policy` in `orchestrator/api/models_endpoints.py`:
     - **Declared BEFORE `GET /api/models/{model_id}`** (line 79, matching `/platform-default`), with a unit test confirming `GET /api/models/policy` never 404s as a model lookup.
     - Protected by `agents:read` permission (same as `/platform-default`, so agent form pickers can read it).
     - Registered in `orchestrator/reports/route-manifest.json` (`test_route_manifest.py` green).
     - Returns `{locked, provider, allowed_models, default_model, system_model, embedding_model}` (no secrets).
   - When `locked: true`, Settings → Models and agent model pickers filter to the allowed provider/models, disable external BYOK key creation, and show a clear notice (*"Model provider and allowed models are managed by this install's deployment settings"*).

---

## 5. User stories & execution waves

### Prerequisite (in `automatos-enterprise`, before live EU Claude verification)
- **`ENT-007 §9 Q7`:** Apply the measured 38-character bootstrap ceiling update for geographic inference profiles + wire `workload_roles.models` → `edition.enterprise.models` in `scripts/core_values.py`, ensuring `ENTERPRISE_ALLOWED_MODELS` is always a subset of the API role's IAM grants.

### Wave 1 — Core backend policy, catalog, seeding & enforcement (C-20)
- **US-101 (`M`):** `model_policy_install.py` + `config.py` + `core/edition_start_up.py` validation (all-or-none lock, mandatory `AWS_USE_WORKLOAD_IDENTITY=true`, raw `os.environ` `AWS_REGION`, canonical profile prefixes & region-geography validation, embedding-ID rejection in chat list, 2048→1024 dimension mismatch refusal).
- **US-104 (`M`):** Bedrock `llm_models` + `workspace_models` catalog seeder (metadata, `supports_functions`, pricing for `turn_cost_ceiling_usd`, deactivating disallowed rows under lock).
- **US-102 (`M`):** Fingerprint updates (`fingerprint.CONFIG_NAMES`, `INPUT_FILES`), `seed_system_settings.py` reconciliation + audit-log entry + post-commit `restamp_inheriting_auto_agents(db)`, adding `'bedrock'` to `embeddings.provider` options, and clear fail-closed notice for pinned non-inheriting agents.
- **US-103 (`M`):** Wire `model_policy_install` as outermost fail-closed layer in PRD-223 `model_policy.py`, single settings-write chokepoint (`HTTP 422`, covering all `system_settings.py` routes + `platform_update_system_setting`), `LLMManager` & `EmbeddingManager` gates, disposition of all non-`LLMManager` callers in §4.2's table, and AST test blocking new direct SDK clients outside `core/llm/clients/`.

### Wave 2 — Helm chart & deployment values
- **US-201 (`S`):** `edition.enterprise.models` (`provider`, `chat.foundationModels`, `chat.inferenceProfiles`, `default`, `system`, `embedding`) rendering both `ENTERPRISE_*` and PRD-278 `EMBEDDING_*` / dimension env vars, with full render-time validation, `helm unittest`, and `kubeconform`.

### Wave 3 — Enterprise UI honesty & Settings polish
- **US-301 (`S`):** `EditionCapabilities.exposure_profile` + `GET /api/workspaces/current` returning `enterprise` exposure (reusing `exposure_for_plan("enterprise")` with null pricing) + UI audit of any `"Local"` copy leakage.
- **US-302 (`S`):** `GET /api/models/policy` (before `/{model_id}`, `agents:read`, updated `route-manifest.json`), `'bedrock'` & `'s3vectors'` in `LLMTierCard.tsx`, and locked-mode Settings/agent picker UX.

---

## 6. Open decisions for review `[?]`

| # | Question | Recommendation |
|---|---|---|
| D-1 | Should `BEDROCK_PROFILE_PREFIXES` be unified as `("us.", "eu.", "apac.", "au.", "jp.", "global.")` across `model_policy_install.py`, `bedrock_client.py`, Helm validation, and `automatos-enterprise` TF validation, with `global.` allowed only when explicitly listed? | **Yes.** One shared prefix set avoids drift between core and Terraform, and exact-list matching ensures `global.` is never enabled implicitly. |
| D-2 | On upgrade of an existing enterprise install with disallowed `system_settings` rows, should `seed_system_settings` reconcile them automatically (with an admin audit-log entry) while leaving pinned non-inheriting agents to fail closed with a clear editor notice rather than silently rewriting user-chosen agent configs? | **Yes.** Platform tiers (`orchestrator_llm`, `system_llm`, `decision_engine`) and inheriting Auto agents recover automatically with full auditability; user-pinned agents fail closed until an admin chooses an allowed model. |
| D-3 | Should `edition.enterprise.defaultWorkspaceName` be supported in `values.yaml` (defaulting to `"Default workspace"`)? | **Yes (optional in US-301)** — clean for enterprise branding while preserving `"Default workspace"` as default. |
| D-4 | Prerequisite in `automatos-enterprise`: land `ENT-007 §9 Q7` (38-char bootstrap ceiling update for geographic inference profiles) before testing zero-click Claude in `eu-north-1`? | **Yes (hard prerequisite for Claude in `eu-north-1`; Nova + Titan v2 can be proved immediately).** |
