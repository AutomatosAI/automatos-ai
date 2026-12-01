# PRD-284: Enterprise install-wide Bedrock model lock, automatic first-boot wiring, and enterprise UI honesty

**Status:** Draft for review, 1 Dec 2026. No code has been written.
**Owner:** Dave · **Reviewer:** Gerard
**Grounded on:** `automatos-ai` `main @ ef99bc5cf` (`v0.11.0`), read on 1 Dec 2026. 284 is the next free number (`PRD-283` is the highest on `main`).
**Labels:** **[T]** read in code at `ef99bc5cf`; **[L]** observed live on a hosted `v0.11.0` enterprise install; **[I]** intended, to be confirmed during build; **[?]** open for decision.
**Relates to:** `PRD-277` (the `enterprise` edition), `PRD-278` (cloud workload identity, Bedrock chat & embeddings, S3 Vectors), `PRD-280` (Helm chart), and enterprise install architecture change **C-20** (install-wide model lock) & **C-11** (Bedrock embeddings).

---

## 1. Introduction

Live deployment of `v0.11.0` in `enterprise` edition proved that Automatos already authenticates to AWS services via EKS Pod Identity (`AWS_USE_WORKLOAD_IDENTITY=true`) with zero static keys, and `PRD-278` already implemented both Bedrock Converse chat (`bedrock_client.py`) and Bedrock Titan v2 embeddings (`bedrock_embedding.py`).

Three concrete gaps remain before an enterprise install boots straight into a working, zero-click, locked-down AWS Bedrock deployment:

1. **No install-wide provider/model lock (C-20).** On a fresh enterprise install, `orchestrator_llm`, `system_llm`, and newly seeded agents still default to `anthropic` / `claude-haiku-5-5` (`orchestrator/core/llm/defaults.py:18-19` **[T]**). `LLM_PROVIDER` and `LLM_MODEL` are only fallbacks behind database `system_settings`, and nothing stops a workspace admin or stale DB row from selecting an outside provider or an unapproved model ID.
2. **Bedrock and S3 Vectors are incomplete in the chart & Settings UI.** The Helm chart (`charts/automatos/values.yaml`) has no structured `edition.enterprise.models` block to declare the allowed Bedrock models (including **geographic inference profiles** such as `eu.anthropic.claude-haiku-4-5-20251001-v1:0`, which AWS Bedrock requires for every Claude 4.x/5.x model in `eu-north-1` **[L]**). Meanwhile the Settings UI omits `bedrock` from `EMBEDDING_PROVIDER_OPTIONS` and `s3vectors` from `VECTOR_STORE_OPTIONS` (`frontend/components/settings/LLMTierCard.tsx:55-58` **[T]**).
3. **Enterprise edition leaks `"local"` / `"Local edition"` exposure identity.** Because `enterprise` sets `billing=False`, `GET /api/workspaces/current` falls into `exposure_for_local_edition()` (`orchestrator/api/workspaces.py:131-134` **[T]**), returning `exposure.plan = "local"` and `exposure.display_name = "Local edition"` on a hosted enterprise install **[L]**.

This PRD closes all three gaps so that deploying Automatos Enterprise with Terraform + Helm automatically wires Bedrock chat, system LLM, and embeddings on first boot, enforces the install's allowed model list at both API write and call execution boundaries, and presents accurate enterprise edition branding in the UI.

---

## 2. What exists today

| Area | Today (`ef99bc5cf` / `v0.11.0`) | Where |
|---|---|---|
| Bedrock chat auth | `BedrockProvider` uses `bedrock-runtime` Converse API; with `AWS_USE_WORKLOAD_IDENTITY=true` and no stored key, `with_workload_identity()` binds the pod's IAM role and `AWS_REGION` (`PRD-278 US-103/US-105`). | `orchestrator/core/llm/clients/bedrock_client.py:19-93`, `core/llm/key_resolver.py:134-150`, `core/llm/providers.py:170-174, 289-316` **[T]** |
| Bedrock embeddings | `EMBEDDING_PROVIDER=bedrock` calls `bedrock-runtime` `InvokeModel` for `amazon.titan-embed-text-v2:0` (1024 dims) via workload identity (`PRD-278 US-501`). | `orchestrator/core/llm/clients/bedrock_embedding.py:5-147`, `core/llm/embedding_manager.py:25-103` **[T]** |
| Default provider & model | Hardcoded `DEFAULT_LLM_PROVIDER = "anthropic"` and `DEFAULT_LLM_MODEL = "claude-haiku-5-5"`. `seed_system_settings` seeds `orchestrator_llm` and `system_llm` from these defaults. | `orchestrator/core/llm/defaults.py:18-19`, `core/seeds/seed_system_settings.py:58-65`, `config.py:309-332` **[T]** |
| Provider/model enforcement | None. Any workspace admin can save any provider/model in `system_settings` or agent `model_config`, and `LLMManager` attempts to instantiate whatever row is in PostgreSQL. | `orchestrator/core/llm/manager.py:501-662` **[T]** |
| Inference profiles on Bedrock | Live check of AWS Bedrock in `eu-north-1` shows `amazon.titan-embed-text-v2:0` and `amazon.nova-lite-v1:0` support `ON_DEMAND`, while all Claude 4.x/5.x models (`anthropic.claude-haiku-4-5-20251001-v1:0`, `anthropic.claude-sonnet-4-6`, etc.) support `INFERENCE_PROFILE` only (e.g. `eu.anthropic.claude-haiku-4-5-20251001-v1:0`). `bedrock_client.py` already recognises `_PROFILE_PREFIXES = ("us.", "eu.", "apac.", "jp.", "au.", "global.")`. | `orchestrator/core/llm/clients/bedrock_client.py:44-45, 105-111` **[T]**; AWS Bedrock `eu-north-1` **[L]** |
| Helm chart enterprise block | `edition.enterprise` configures `publicUrl`, `clientIpHeader`, `bootstrapAdmins`, `defaultRole`, `hostedServices`, `devicePairing`, `oidc`, and `database` TLS — no `models` block. | `charts/automatos/values.yaml:50-110`, `templates/_enterprise_api.tpl` **[T]** |
| Settings UI dropdowns | `EMBEDDING_PROVIDER_OPTIONS` lists `openrouter`, `openai`, `google`, `cohere`, `huggingface_local`, `huggingface_api`, `disabled` (no `bedrock`); `VECTOR_STORE_OPTIONS` lists `pgvector`, `faiss`, `chroma`, `pinecone`, `weaviate` (no `s3vectors`). | `frontend/components/settings/LLMTierCard.tsx:55-58` **[T]** |
| Enterprise workspace exposure | `GET /api/workspaces/current` branches on `editions.current().billing`: `False` calls `exposure_for_local_edition()`, returning `{"plan": "local", "display_name": "Local edition"}` even in `enterprise`. | `orchestrator/api/workspaces.py:131-134`, `services/plan_tiers.py:325-345` **[T]** |

---

## 3. Goals & Non-goals

### Goals
- An enterprise install configured with `edition.enterprise.models` boots ready to chat, run system tasks, and embed documents on AWS Bedrock via Pod Identity with **zero manual Settings UI setup**.
- No LLM or embedding call can leave the locked provider or call an unapproved model ID, even if an admin edits settings or a stale DB row exists.
- Both direct foundation models (`amazon.nova-lite-v1:0`, `amazon.titan-embed-text-v2:0`) and Bedrock geographic inference profiles (`eu.anthropic.*`, `us.anthropic.*`, etc.) work first-class.
- Enterprise installs never report `"local"` / `"Local edition"` in workspace exposure or default workspace surfaces, and Settings UI honestly reflects Bedrock, S3 Vectors, and locked-model state.

### Non-goals
- **Worker coding agent proxy (C-15):** proxying `automatos-worker` model calls through `automatos-api` remains a separate `[Production]` change.
- **Per-workspace Bedrock IAM roles:** all enterprise model calls use the install's API workload identity role (`PRD-278`).
- **Azure OpenAI / Vertex AI lock implementations:** the lock seam uses `providers.py`'s `workload_identity=True` capability so future clouds plug in without redesign, but AWS Bedrock is the first implemented provider (`PRD-278 G3`).

---

## 4. Design

### 4.1 Environment settings & start-up validation (Wave 1)

Five enterprise-only environment variables (all unset by default so `local` and `saas` are unaffected, and an enterprise install without a lock remains backward-compatible):

| Variable | Form | Meaning |
|---|---|---|
| `ENTERPRISE_LLM_PROVIDER` | `bedrock` (empty = unlocked) | Locks all chat/orchestrator/system/agent LLM calls to this provider. Refused in non-`enterprise` editions if set; refused on any value other than `bedrock` (until another `workload_identity=True` provider is added). |
| `ENTERPRISE_ALLOWED_MODELS` | Comma-separated model or inference-profile IDs | Required when `ENTERPRISE_LLM_PROVIDER` is set. Every chat/orchestrator/system/agent call must match an exact entry in this list (trimmed, deduplicated, non-empty). Accepts both direct model IDs (`amazon.nova-lite-v1:0`) and geographic inference profile IDs (`eu.anthropic.claude-haiku-4-5-20251001-v1:0`). |
| `ENTERPRISE_DEFAULT_MODEL` | One model ID in `ENTERPRISE_ALLOWED_MODELS` | Optional; defaults to the first entry in `ENTERPRISE_ALLOWED_MODELS`. Seeds `orchestrator_llm.model` and Auto's default model. |
| `ENTERPRISE_SYSTEM_MODEL` | One model ID in `ENTERPRISE_ALLOWED_MODELS` | Optional; defaults to `ENTERPRISE_DEFAULT_MODEL`. Seeds `system_llm.model`. |
| `ENTERPRISE_EMBEDDING_MODEL` | One supported Bedrock embedding ID (e.g. `amazon.titan-embed-text-v2:0`) | Optional; when set, locks `EMBEDDING_PROVIDER=bedrock` and `EMBEDDING_MODEL` to this value (validated against `BEDROCK_EMBEDDING_MODELS` at start-up). |

**Start-up rules (`core/edition_start_up.py`):**
- Refuse (`EditionNotReady`) if `ENTERPRISE_LLM_PROVIDER` is set without `ENTERPRISE_ALLOWED_MODELS`, or if `ENTERPRISE_ALLOWED_MODELS` / `ENTERPRISE_DEFAULT_MODEL` / `ENTERPRISE_SYSTEM_MODEL` is set without `ENTERPRISE_LLM_PROVIDER`.
- Refuse if `ENTERPRISE_DEFAULT_MODEL` or `ENTERPRISE_SYSTEM_MODEL` is not an exact member of `ENTERPRISE_ALLOWED_MODELS`.
- Refuse if `ENTERPRISE_LLM_PROVIDER=bedrock` (or `ENTERPRISE_EMBEDDING_MODEL` is set) and neither `AWS_USE_WORKLOAD_IDENTITY=true` nor explicit AWS credentials are configured, or `AWS_REGION` is unset.
- Refuse if `ENTERPRISE_EMBEDDING_MODEL` is not in `BEDROCK_EMBEDDING_MODELS`.

### 4.2 Pure policy module & two-layer enforcement (Wave 1)

A single pure module `orchestrator/core/llm/model_policy.py` (no DB dependency, unit-testable in isolation):
- `current_policy() -> Optional[InstallModelPolicy]`: reads the validated `ENTERPRISE_*` config. Returns `None` when unlocked.
- `validate_chat_model(provider: str, model_id: str) -> None`: canonicalises provider aliases (`bedrock` / `aws_bedrock` via `providers.enum_for`) and raises `DisallowedModelError` (naming the allowed provider and models, never echoing secrets) if either violates the active lock.
- `validate_embedding_model(provider: str, model_id: str) -> None`: same for embeddings when `ENTERPRISE_EMBEDDING_MODEL` is set.

**Enforced at two layers:**
1. **Write boundary (API):** `PUT /api/system-settings` (for `orchestrator_llm`, `system_llm`, `embeddings`), agent create/update endpoints, and BYOK override enablement call `model_policy` and return `HTTP 400` with a clear plain-language refusal when a caller tries to set a disallowed provider or model.
2. **Execution boundary (runtime):** `LLMManager._create_provider()` and `EmbeddingManager` call `model_policy` before opening any provider client. Even if a stale DB row exists (e.g. from before the lock was enabled), the call fails closed with `DisallowedModelError` rather than sending data to an outside provider.

### 4.3 Automatic first-boot seeding & reconciliation (Wave 1)

When `current_policy()` is active:
- `seed_system_settings(db)` (`orchestrator/core/seeds/seed_system_settings.py`) seeds `orchestrator_llm` (`provider=bedrock`, `model=ENTERPRISE_DEFAULT_MODEL`), `system_llm` (`provider=bedrock`, `model=ENTERPRISE_SYSTEM_MODEL`), and — if `ENTERPRISE_EMBEDDING_MODEL` is set — `embeddings` (`provider=bedrock`, `model=ENTERPRISE_EMBEDDING_MODEL`, `dimensions=<model.dimension>`).
- On subsequent boots / upgrades, if an existing `orchestrator_llm`, `system_llm`, or `embeddings` row in `system_settings` violates the active policy (for example, the pre-lock `anthropic` / `claude-haiku-5-5` seed row), `seed_system_settings` reconciles it to the policy default and runs `restamp_auto_agents()` (`auto_model_sync.py`) so Auto and background tasks immediately use Bedrock with zero manual intervention. Rows that already satisfy the active policy are never overwritten.
- `config.LLM_PROVIDER` and `config.LLM_MODEL` fall back to the active policy's provider and default model instead of `DEFAULT_LLM_PROVIDER` / `DEFAULT_LLM_MODEL`.

### 4.4 Helm chart `edition.enterprise.models` (Wave 2)

Add an optional `models` block under `edition.enterprise` in `charts/automatos/values.yaml` and `charts/automatos/templates/_enterprise_api.tpl`:

```yaml
edition:
  enterprise:
    models:
      # Empty: unlocked (existing behaviour). Set to "bedrock" to lock the install.
      provider: ""
      # Allowed model IDs and/or Bedrock inference profile IDs (e.g. eu.anthropic.claude-haiku-4-5-20251001-v1:0).
      allowed: []
      # Optional; defaults to the first entry of allowed.
      default: ""
      # Optional; defaults to default.
      system: ""
      # Optional Bedrock embedding model (e.g. amazon.titan-embed-text-v2:0).
      embedding: ""
```

- Rendered into `automatos.apiEnv` (shared by both `automatos-api` and `automatos-migrate`).
- Chart render-time validation in `_enterprise_api.tpl` mirrors start-up rules: fails if `provider` is set with empty `allowed`, if `default`/`system` is not in `allowed`, or if raw `config` also sets `ENTERPRISE_LLM_PROVIDER`, `ENTERPRISE_ALLOWED_MODELS`, `ENTERPRISE_DEFAULT_MODEL`, `ENTERPRISE_SYSTEM_MODEL`, `ENTERPRISE_EMBEDDING_MODEL`, `LLM_PROVIDER`, or `EMBEDDING_PROVIDER` while `edition.enterprise.models.provider` is set.
- `helm unittest` tests cover valid direct + inference-profile renders and every refusal case.

### 4.5 Enterprise UI honesty & Bedrock settings polish (Wave 3)

1. **Fix enterprise exposure identity (`US-301`):**
   - Add `exposure_for_enterprise_edition()` in `orchestrator/services/plan_tiers.py` returning `{"plan": "enterprise", "display_name": "Enterprise edition", ...}` with the same unrestricted capabilities as `exposure_for_local_edition()`.
   - Update `orchestrator/api/workspaces.py:131-134` to pick `exposure_for_plan(...)` when `editions.current().billing`, `exposure_for_enterprise_edition()` when `editions.current_name() == "enterprise"` (or via a dedicated `EditionCapabilities` field — keeping `test_prd277_no_raw_edition_checks.py` green!), and `exposure_for_local_edition()` only for `local`.
   - Audit workspace header, switcher, and Settings → Workspace surfaces to confirm `"Local Workspace"` / `"Local edition"` never renders in `enterprise` mode.
2. **Bedrock & S3 Vectors in Settings UI + locked-mode UX (`US-302`):**
   - Add `'bedrock'` to `EMBEDDING_PROVIDER_OPTIONS` and `'s3vectors'` to `VECTOR_STORE_OPTIONS` in `frontend/components/settings/LLMTierCard.tsx`.
   - Add `GET /api/models/policy` returning `{locked: bool, provider: str | null, allowed_models: list[str], default_model: str | null, system_model: str | null, embedding_model: str | null}` (no secrets).
   - When `locked: true`, Settings → Models filters provider/model pickers to the install's allowed provider and models, disables external BYOK key addition, and displays a clear note (*"Model provider and allowed models are managed by this install's deployment configuration"*).

---

## 5. User stories & parallel execution waves

### Wave 1 — Core backend policy, seeding, and enforcement (C-20)
- **US-101 (`M`):** `model_policy.py` + `config.py` + `core/edition_start_up.py` validation for `ENTERPRISE_LLM_PROVIDER`, `ENTERPRISE_ALLOWED_MODELS`, `ENTERPRISE_DEFAULT_MODEL`, `ENTERPRISE_SYSTEM_MODEL`, `ENTERPRISE_EMBEDDING_MODEL` (supporting both direct model IDs and geographic inference profiles). Unit tests covering every valid & refused shape.
- **US-102 (`M`):** First-boot seeding & policy-violation reconciliation in `seed_system_settings.py` + `auto_model_sync.py` so `orchestrator_llm`, `system_llm`, `embeddings`, and Auto agent automatically initialize to Bedrock on first deploy with zero manual clicks. Real-DB / SQLite tests proving fresh seed, idempotent re-run, and stale `anthropic` → `bedrock` reconciliation.
- **US-103 (`M`):** Two-layer runtime enforcement in `LLMManager._create_provider`, `EmbeddingManager`, `PUT /api/system-settings`, and agent create/update routes. Failure-mode tests proving disallowed providers/models are refused with 400 at API write and `DisallowedModelError` at call execution.

### Wave 2 — Helm chart & deployment values
- **US-201 (`S`):** `edition.enterprise.models` in `charts/automatos/values.yaml`, `templates/_enterprise_api.tpl`, `templates/_helpers.tpl`, and `charts/automatos/README.md` with full `helm unittest` and `kubeconform` coverage.

### Wave 3 — Enterprise UI honesty & Settings polish
- **US-301 (`S`):** Add `exposure_for_enterprise_edition()` (via `EditionCapabilities`, respecting `test_prd277_no_raw_edition_checks.py`), update `GET /api/workspaces/current`, and verify no `"Local edition"` / `"Local Workspace"` text leaks in enterprise UI.
- **US-302 (`S`):** Add `GET /api/models/policy`, add `bedrock` & `s3vectors` options in `LLMTierCard.tsx`, and filter/annotate Settings → Models when `locked: true`.

---

## 6. Open decisions for review `[?]`

| # | Question | Recommendation |
|---|---|---|
| D-1 | Should `ENTERPRISE_ALLOWED_MODELS` accept AWS Bedrock geographic inference profiles (`eu.*`, `us.*`, `apac.*`, `au.*`, `jp.*`) alongside direct foundation models, and should `global.*` require explicit listing? | **Yes.** Live Bedrock inspection in `eu-north-1` showed all Claude 4.x/5.x models require `INFERENCE_PROFILE` (`eu.anthropic.*`). Exact-match list semantics let each install explicitly name the exact profile IDs its customer security team approved — never silently adding `global.*`. |
| D-2 | On upgrade of an existing enterprise install where `system_settings` already has `anthropic` / `claude-haiku-5-5`, should `seed_system_settings` automatically reconcile disallowed rows to `ENTERPRISE_DEFAULT_MODEL`? | **Yes**, logging the change clearly, while leaving rows that already satisfy `ENTERPRISE_ALLOWED_MODELS` untouched. Otherwise an upgrade that turns on the lock would break chat until an admin manually edited Settings. |
| D-3 | Should `edition.defaultWorkspaceName` also be configurable in `values.yaml` (defaulting to `"Default workspace"` in enterprise)? | **Optional / nice-to-have in US-301** — defaults to `"Default workspace"` (`seed_default_workspace.py:30`), and if set via `ENTERPRISE_DEFAULT_WORKSPACE_NAME`, names the seeded enterprise workspace on first boot. |
| D-4 | Paired enterprise repo work (`automatos-enterprise`): answer `ENT-007 §9 Q7` (38-character bootstrap ceiling update for geographic inference profiles) and wire `workload_roles.models` → `edition.enterprise.models` in `scripts/core_values.py`? | **Yes — track alongside this PRD in `automatos-enterprise`** so one Terraform + Helm deploy gives end-to-end zero-click Bedrock chat & embeddings. |
