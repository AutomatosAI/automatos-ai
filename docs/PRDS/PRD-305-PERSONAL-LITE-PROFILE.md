# PRD-305: Personal `:lite` Local Profile — 3-Container <500 MB Pull & <30 s Cold Boot

**Status:** Draft for review, 13 Dec 2026. Decisions D1 to D8 (§9) carry recommendations and await owner approval (`[?]`).
**Owner:** Dave · **Reviewer:** Gerard
**Grounded on:** `automatos-ai` `main @ 6fb3d0ca5` and empirical local Docker slimming spike (`spike/exp-019-lite-image` @ `cd951d3ca`), read on 13 Dec 2026.
**Labels:** **[T]** verified in `automatos-ai` code at `6fb3d0ca5`; **[S]** measured empirically on local Docker build; **[I]** intended, to be built under this PRD; **[?]** open for owner decision.
**Relates to:** `PRD-233` (Open-Core Local Edition), `PRD-262` (Container Diet & `docker-compose.core.yml`), `PRD-273` (Workspace Export/Import), `PRD-299` / `PRD-302` (MCP-In & Automatos CLI), `PRD-307` (FinOps Budgets & Partner Scale).
**Type:** Distribution, packaging, and local-developer ergonomics PRD. Zero runtime regressions to the full production/enterprise image (`orchestrator/Dockerfile`) or `docker-compose.yml`. Wave 3's local `github/clone` fallback is independently approvable/deferrable.

---

## 1. Introduction

Evaluating Automatos locally today via the default `docker-compose.yml` pulls 7 default containers (`postgres`, `redis`, `qdrant`, `minio`, `workspace-worker`, `automatos-api`, `automatos-frontend`, plus the `minio-volume-owner` init container; `searxng` is behind `profiles: ["search"]`) **[T]**, totaling **`~1.0 GB` compressed pull** post-`PRD-262` (and `> 2.5 GiB` combined RAM). Prior art already exists in `docker-compose.core.yml` (`make up CORE=1`), which trims optional sidecars while still running the full `automatos-api` image **[T]**.

An empirical local slimming spike (`spike/exp-019-lite-image` @ `cd951d3ca`) proved that Automatos boots cleanly in **3 containers** (`automatos-api:lite` + `automatos-frontend` + `pgvector/pgvector:pg16`) with **zero application code changes**, achieving:
- **`195.3 MB` gzip** for `automatos-api:lite` (`linux/amd64`, measured via `docker save | gzip -c | wc -c`, down `-22.0%` from `250.2 MB` full `automatos-api`) **[S]**;
- **`~426.3 MB` gzip** combined 3-container pull on `linux/amd64` (`195.3 MB` `automatos-api:lite` + `68.6 MB` `automatos-frontend` + `162.4 MB` `pgvector/pgvector:pg16`; `~445 MB` OCI compressed) **[S]**;
- **`17.80 s`** blank-DB cold boot through Alembic migrations and 22 marketplace seeds to `GET /health 200` inside **`537.6 MiB` combined idle RAM** (`395.3 MiB` API + `142.3 MiB` Postgres) **[S]**;
- All **985 OpenAPI routes** and **`POST /api/v1/mcp`** live (`401` auth-enforced) **[S]**.

This PRD productizes `:lite` as a first-class, CI-gated distribution target alongside the full stack, with honest documentation of what `:lite` intentionally omits.

---

## 2. What exists today (and what `:lite` omits)

### 2.1 Measured comparison (`linux/amd64`, `docker save | gzip -c | wc -c`)

| Metric / Component | Full Default Stack (`main @ 6fb3d0ca5`, post-`PRD-262`) | Proven `:lite` Spike (`cd951d3ca`) | CI Gate (`PRD-305`) |
|---|---|---|---|
| Default containers required | 7 (`postgres`, `redis`, `qdrant`, `minio`, `workspace-worker`, `api`, `frontend`, plus `minio-volume-owner` init) **[T]** | **3** (`pgvector:pg16`, `automatos-api:lite`, `automatos-frontend`) **[S]** | 3 containers **[I]** |
| `automatos-api` compressed (`gzip`, `amd64`) | `250.2 MB` **[S]** | **`195.3 MB`** (`-54.9 MB` / `-22.0%`) **[S]** | **`<= 240 MB` gzip** **[I]** |
| Combined 3-container pull (`gzip`, `amd64`) | `~1,000 MB` (7 containers) | **`426.3 MB`** (`195.3` api-lite + `68.6` frontend + `162.4` pgvector; `~445 MB` OCI) **[S]** | **`< 500 MB`** **[I]** |
| Blank-DB cold boot (`GET /health 200`) | ~45–60 s (7 services) | **`17.80 s`** (incl. Alembic + 22 seeds) **[S]** | **`< 30 s`** **[I]** |
| Combined idle RAM (API + Postgres) | `> 2.5 GiB` | **`537.6 MiB`** (`395.3` API + `142.3` PG) **[S]** | `< 768 MiB` **[I]** |
| Prior slim compose | `docker-compose.core.yml` (`make up CORE=1`) trims sidecars on the full API image **[T]** | Dedicated `:lite` image + `docker-compose.lite.yml` | Coexists cleanly **[I]** |

### 2.2 What `:lite` does NOT have (honest capability matrix)

| Omitted dependency / service | Runtime behavior on `:lite` | Exact call sites audited (`main @ 6fb3d0ca5`) |
|---|---|---|
| **Qdrant** (`QDRANT_URL=""`) | **L3 / Field memory is OFF.** PostgreSQL `pgvector` serves document RAG & knowledge vector search only — `:lite` does **not** run Qdrant L3 episodic/field memory | `core/memory/` Qdrant client gracefully disabled when `QDRANT_URL=""` **[T]** |
| **`workspace-worker` + Redis** (`REDIS_URL=""`, `REDIS_HOST=""`, `REDIS_PORT=""`, `TASK_RUNNER_BACKEND=local`) | Isolated coding sandboxes, workspace file browser in Deliverables, and Code Canvas tools return `"Workspace worker not running"`; in-process `local` task runner executes lightweight jobs | `api/workspace_github.py:203`, `orchestrator/services/capability_report.py:69` (`redis_configured == False`) **[T]** |
| **MinIO / S3** (`S3_ENDPOINT_URL=""`) | Uploaded documents & artifacts store on the local Docker volume `/app/data/storage` (`DOCUMENT_STORAGE_DIR=/app/data/storage`) instead of object storage | `config.py:2183` **[T]** |
| **`scipy` / `graspologic-native` / `tree-sitter*`** | **CodeGraph analysis, Leiden community partitioning, PageRank ranking, and Bayesian probability utilities are OFF** (return structured `501` / clear refusal instead of `ModuleNotFoundError`) | `orchestrator/modules/knowledge/leiden_partition.py:37` (currently top-level `import graspologic_native` — converted to lazy import in Wave 3), `orchestrator/modules/codegraph/ranking/pagerank_ranker.py:73`, `orchestrator/modules/codegraph/analysis/architecture_analyzer.py:184`, `orchestrator/core/math/probability_theory.py:63` **[T]** |
| **`weasyprint` / `pytesseract` / `openpyxl` / `docxtpl` / `pillow` / `pypdfium2`** | **PDF/Office export, OCR, PDF page rendering, and image/multimodal preprocessing are OFF** (return structured `501` / clear refusal) | `orchestrator/core/image_read.py:43`, `orchestrator/modules/rag/ingestion/multimodal/processors.py:354`, export services **[T]** |
| **`composio*` / `python-telegram-bot` / `pysher` / OTel exporters** | Managed Composio app catalogue, Telegram bot polling, Pusher client, and OTel OTLP exporters are OFF (native tools, MCP-Out, Partner Packs, and MCP-In remain 100% active) | Lazy-imported connectors & exporters **[T]** |

---

## 3. Goals and non-goals

### Goals

- **Wave 1 — First-class `:lite` image & compose profile:** Extend `orchestrator/scripts/split_lock.py` (`PRD-262` US-022) with `--profile lite` (derived strictly from hash-pinned `orchestrator/requirements.lock`), add `orchestrator/Dockerfile.lite`, and ship `docker-compose.lite.yml` with **`WEB_CONCURRENCY=1`** (NOT `0`!), `AUTH_EDITION=local`, `MCP_SERVER_ENABLED=true`, explicit empty overrides `REDIS_URL=""`, `REDIS_HOST=""`, `REDIS_PORT=""`, `QDRANT_URL=""`, `S3_ENDPOINT_URL=""`, `.env` secret guards, and loopback-only binding by default (`LOCAL_REMOTE_ACCESS=false`).
- **Wave 2 — CI size, boot, and lazy-import guards:** Publish multi-arch (`linux/amd64`, `linux/arm64`) `ghcr.io/automatosai/automatos-api:<tag>-lite` in `.github/workflows/images.yml`, enforce `<= 240 MB` gzip (`automatos-api:lite`) in `.github/image-budgets.json`, run blank-DB boot smoke (`< 30 s`, `GET /health 200`, `POST /api/v1/mcp 401`, `redis_configured == False`) in `.github/workflows/smoke-images.yml`, and guard `LITE_EXCLUDED` imports in `orchestrator/tests/test_lite_profile_boot_imports.py`.
- **Wave 3 — Honest degradation (and optional local `github/clone`):** Wrap all `LITE_EXCLUDED` call sites (including `modules/knowledge/leiden_partition.py:37`, `modules/codegraph/ranking/pagerank_ranker.py:73`, `modules/codegraph/analysis/architecture_analyzer.py:184`, `core/image_read.py:43`, `modules/rag/ingestion/multimodal/processors.py:354`, `core/math/probability_theory.py:63`) behind `core/utils/optional_deps.py`, expose `image_profile` at the top level of `GET /api/system/health` and `GET /api/settings/overview` (**never** inside `onboarding_capabilities()`, which returns `dict[str, bool]`), and — **independently approvable/deferrable** — add a hardened local shallow `github/clone` fallback in `services/git_clone_local.py`.

### Non-goals (this PRD)

- **Replacing PostgreSQL with SQLite.** Automatos relies on `JSONB`, `pgvector`, advisory locks (`core/jobs/leadership.py`), and `SKIP LOCKED` (`PRD-276`).
- **Splitting `automatos-frontend` into a separate `:lite` image.** At `~68.6 MB` gzip (`amd64`), one frontend image serves all profiles.
- **Enterprise or hosted SaaS running `:lite`.** Production SaaS and Enterprise continue running the full image (`orchestrator/Dockerfile`).

---

## 4. Design

### 4.1 Wave 1 — `split_lock.py --profile lite`, `Dockerfile.lite` & `docker-compose.lite.yml`

1. **Single source of truth for dependencies (`orchestrator/scripts/split_lock.py`):**
   - Extend `split_lock.py` (guarded by `test_prd262_left_out_packages.py` **[T]**) with `--profile lite`, filtering out the audited `LITE_EXCLUDED` set (~45 optional packages listed in §2.2).
   - Omitting `pysher` (the sole `--no-binary` sdist at `orchestrator/Dockerfile:76` **[T]**) lets `Dockerfile.lite` install strictly via `pip install --require-hashes --no-deps --only-binary :all:` without `gcc`/`g++`.
2. **Slim runtime stage (`orchestrator/Dockerfile.lite`):**
   - Drops native PDF/OCR/font packages (`tesseract-ocr`, `libpango-*`, `libharfbuzz-subset0`, `libcairo2`, `fonts-*`), keeping `curl`, `git`, `postgresql-client`, and `libmagic1`.
   - **Retains `PRD-262` pre-compiled `.pyc` bytecode** (`--invalidation-mode unchecked-hash` + `PYTHONHASHSEED=0` across site-packages, stdlib, and `scripts/boot_modules.py`, matching `orchestrator/Dockerfile:162-165,336-337,368` **[T]**) so cold boot stays `< 30 s`.
   - Bakes `ENV AUTOMATOS_IMAGE_PROFILE=lite` and `ENV WEB_CONCURRENCY=1`.
3. **3-container compose file (`docker-compose.lite.yml`):**
   - Services: `postgres` (`pgvector/pgvector:pg16`), `backend` (`automatos-api:lite`), `frontend` (`automatos-frontend`).
   - **Critical worker-count invariant:** Sets **`WEB_CONCURRENCY=1`** explicitly — **NEVER `WEB_CONCURRENCY=0`**, because `orchestrator/docker-entrypoint.sh:620-641` **[T]** resolves `0` / `auto` to 1 worker per CPU up to `WEB_CONCURRENCY_MAX=4`, which would quadruple `:lite` RAM on multi-core laptops!
   - **Complete sidecar clearing:** Explicitly sets `REDIS_URL=""`, `REDIS_HOST=""`, `REDIS_PORT=""`, `QDRANT_URL=""`, and `S3_ENDPOINT_URL=""` (overriding all defaults in `envs/api.defaults` so `redis_configured` evaluates cleanly to `False`).
   - **Secrets & loopback posture:** Requires `.env` with `POSTGRES_PASSWORD` (no weak hardcoded default password in committed compose; fails fast via `${POSTGRES_PASSWORD:?Set POSTGRES_PASSWORD in .env}` or reuses the repo's `.env.example` generator) and optional `API_KEY`; binds ports to `127.0.0.1` by default (`LOCAL_REMOTE_ACCESS=false`), matching `docker-compose.yml` security posture.
   - **Storage:** Sets `DOCUMENT_STORAGE_DIR=/app/data/storage` (`config.py:2183` **[T]**) and mounts named volumes at `/app/data` and `/workspaces` (uid `1000`).
   - **Docs parity:** Updates `docs/getting-started/self-hosting.md` alongside root `README.md` (preserving `test_prd262_self_host_docs.py:37` **[T]**) and documents how `docker-compose.lite.yml` relates to `docker-compose.core.yml` (`make up CORE=1`).

### 4.2 Wave 2 — CI Publishing & Regression Gates

1. **Lazy-import guard test (`orchestrator/tests/test_lite_profile_boot_imports.py`):**
   - Subprocess + static import audit verifying that importing `main:app` and `core/jobs/worker.py` `HANDLER_MODULES` never imports any `LITE_EXCLUDED` package at load time.
2. **Release, budget & smoke workflows:**
   - Extend `.github/workflows/images.yml` for multi-arch (`linux/amd64`, `linux/arm64`) `automatos-api:<tag>-lite`.
   - Record `<= 240 MB` gzip (`automatos-api:lite`) in `.github/image-budgets.json` (`Dockerfile:385` **[T]**).
   - Add a `:lite` smoke lane in `.github/workflows/smoke-images.yml` asserting `GET /health` returns `200` within **`< 30 s`**, `POST /api/v1/mcp` returns `401`, `uvicorn workers: 1` is logged (`WEB_CONCURRENCY=1`), and `redis_configured` is `False`.

### 4.3 Wave 3 — Honest Optional-Feature Degradation (& Independently Approvable Local `github/clone`)

1. **Shared optional-dependency helper (`orchestrator/core/utils/optional_deps.py`):**
   - Guards all audited `LITE_EXCLUDED` call sites — `modules/knowledge/leiden_partition.py:37` (moving top-level `import graspologic_native` inside the function), `modules/codegraph/ranking/pagerank_ranker.py:73`, `modules/codegraph/analysis/architecture_analyzer.py:184`, `core/image_read.py:43`, `modules/rag/ingestion/multimodal/processors.py:354`, `core/math/probability_theory.py:63`, plus PDF/OCR/Office/Composio/Telegram/OTel paths — raising `OptionalCapabilityUnavailable` mapped to HTTP `501` / crisp tool refusal naming the capability and full-image upgrade path.
   - Surfaces `image_profile: "full" | "lite"` (from `config.AUTOMATOS_IMAGE_PROFILE`) as a **top-level string field** on `GET /api/system/health` and `GET /api/settings/overview` (`api/settings_overview.py:86` **[T]**) — **NEVER** inside `services/capability_report.py:onboarding_capabilities()` (whose return type is strictly `dict[str, bool]` **[T]**).
2. **Optional / deferrable local `github/clone` fallback (`orchestrator/api/workspace_github.py` + `services/git_clone_local.py`):**
   - *Independently approvable (D8):* May be deferred if owner prefers keeping git clone strictly inside `workspace-worker`.
   - If approved: under `AUTH_EDITION=local` + `TASK_RUNNER_BACKEND=local`, performs a bounded shallow clone (`--depth 1 --no-recurse-submodules`, `-c core.hooksPath=/dev/null -c core.symlinks=false`, `120 s` timeout, disk cap, `/workspaces/<ws>/` containment, `resolve_outbound_async(..., purpose="git_proxy")`, ephemeral `0600` `GIT_ASKPASS` script deleted in `finally`, `GIT_TERMINAL_PROMPT=0` — zero tokens in argv, logs, DB, or `.git/config`).

---

## 5. Upgrade (`:lite` → Full Stack) & Rollback

1. **Upgrading from `:lite` to the full 7-container stack:**
   - Stop `docker-compose.lite.yml` (keeping the named `postgres_data` and `automatos_data` volumes intact — PostgreSQL schema is 100% identical!).
   - Start `docker-compose.yml` pointing at the same Postgres volume; if local documents were stored under `/app/data/storage`, either keep `S3_ENDPOINT_URL=""` temporarily or run the documented one-shot sync into MinIO (or use `PRD-273` `.automatos-workspace` export/import).
   - Enable Qdrant (`QDRANT_URL`) to activate L3/field memory and `workspace-worker` + Redis for sandboxes/Code Canvas.
2. **Rollback:** `orchestrator/Dockerfile`, `docker-compose.yml`, and `docker-compose.core.yml` are untouched; reverting `:lite` affects zero full-stack deployments.

---

## 6. Changes That Need the Maintainer's Yes

1. **Root `README.md` quickstart ordering (D7):** Whether `:lite` leads the quickstart ahead of the 7-container `docker-compose.yml` or sits alongside it as a "Quick tryout (3 containers, <500 MB)" option (and updating `docs/getting-started/self-hosting.md` to keep `test_prd262_self_host_docs.py` green).
2. **Tag convention & GHCR publishing (D1):** Publishing `<version>-lite` / `:lite` tags in the existing `automatos-api` GHCR repo via `.github/workflows/images.yml`.
3. **Scope of Wave 3 local `github/clone` (D8):** Approve hardened local clone in `api/workspace_github.py`, or defer it and keep `github/clone` full-stack-only.

---

## 7. Waves, Verification Plan & How We Will Know It Worked

| Wave | Scope | Verification (`$0` local) |
|---|---|---|
| **Wave 1** | `split_lock.py --profile lite`, `Dockerfile.lite`, `docker-compose.lite.yml`, `README.md` & `docs/getting-started/self-hosting.md` | Local `docker build` + blank-DB boot smoke (`< 30 s`, `< 500 MB` 3-container pull, `uvicorn workers: 1`, `redis_configured == False`, `GET /health 200`, `POST /api/v1/mcp 401`, `test_prd262_self_host_docs.py`) |
| **Wave 2** | `test_lite_profile_boot_imports.py`, `.github/workflows/images.yml` + `smoke-images.yml` + `.github/image-budgets.json` | Pytest boot-import guard + `test_prd262_left_out_packages.py` + CI image budget check (`<= 240 MB` gzip) |
| **Wave 3** | `optional_deps.py` (all 6 audited call sites + export/connector paths), top-level `image_profile` on `/api/system/health` & `/api/settings/overview`, (optional) `services/git_clone_local.py` | Pytest mocking missing optional deps (`501`/refusal, never `ModuleNotFoundError`), `onboarding_capabilities()` remains `dict[str, bool]`, local clone token/hook/containment tests |

### How we will know it worked (Success Criteria)

1. **`automatos-api:lite` compressed gzip size <= `240 MB` (`linux/amd64`)** and combined 3-container pull (`api:lite` + `frontend` + `pgvector:pg16`) **`< 500 MB`**.
2. **Blank-DB cold boot to `GET /health 200` < `30 s`** in CI smoke with **`uvicorn workers: 1`**, `redis_configured == False`, and combined idle RAM `< 768 MiB`.
3. **Zero unhandled `ModuleNotFoundError`s** when invoking any excluded capability (`leiden_partition`, `pagerank_ranker`, `architecture_analyzer`, `image_read`, `multimodal/processors`, `probability_theory`, PDF/OCR/Office export) on `:lite`.
4. **Zero regressions** to `orchestrator/Dockerfile`, `docker-compose.yml`, `docker-compose.core.yml`, or `test_prd262_*` tests.

---

## 8. Not Checked

- **`linux/arm64` compressed pull size in CI:** Spike numbers (`195.3` / `68.6` / `162.4 MB`) were measured on `linux/amd64`; `linux/arm64` layer sizes will be measured and recorded in Wave 2 CI smoke.
- **Live `:lite` → full-stack MinIO document sync script:** Volume compatibility is verified structurally (`DOCUMENT_STORAGE_DIR`), while the documented MinIO migration command will be verified end-to-end in Wave 1.

---

## 9. Decisions (Awaiting Owner Approval)

| # | Decision | Recommendation | Status |
|---|---|---|---|
| **D1** | Image tag convention for the lite API image? | **`ghcr.io/automatosai/automatos-api:<version>-lite`** (and `:lite` moving tag on release) in the existing GHCR repo | **[?]** |
| **D2** | Default `WEB_CONCURRENCY` and `MCP_SERVER_ENABLED` in `docker-compose.lite.yml`? | **`WEB_CONCURRENCY=1`** (never `0`, preventing multi-worker RAM blowup via `docker-entrypoint.sh:620-641`) and **`MCP_SERVER_ENABLED=true`** | **[?]** |
| **D3** | Keep `pgvector/pgvector:pg16` vs plain `postgres:16-alpine`? | **Keep `pgvector/pgvector:pg16`** (`~162 MB` gzip `amd64`) so document RAG & knowledge vector search work out of the box (while explicitly documenting that Qdrant L3/field memory is OFF on `:lite`) | **[?]** |
| **D4** | Where should `:lite` expose `image_profile`? | Top-level `image_profile: "full" \| "lite"` on `GET /api/system/health` and `GET /api/settings/overview` (never inside `onboarding_capabilities()`, which stays `dict[str, bool]`) | **[?]** |
| **D5** | Exclude `composio`, `scipy`, `tree-sitter*`, `pillow`, `pypdfium2`, `weasyprint`, `pytesseract` from `:lite`? | **Yes** — clearly documented in §2.2 with structured `501`/refusal messages pointing to the full image | **[?]** |
| **D6** | Hard CI size & boot ceilings? | **`<= 240 MB` gzip** for `automatos-api:lite` (`< 500 MB` 3-container pull) and **`< 30 s`** blank-DB cold boot | **[?]** |
| **D7** | Quickstart placement in root `README.md`? | Offer 3-container `:lite` as the fast local tryout beside full `docker-compose.yml`, keeping `docs/getting-started/self-hosting.md` (`test_prd262_self_host_docs.py`) in sync | **[?]** |
| **D8** | Include hardened local `github/clone` in Wave 3 or defer? | **Independently approvable in Wave 3** (defer if owner wants git clone restricted to `workspace-worker`) | **[?]** |
