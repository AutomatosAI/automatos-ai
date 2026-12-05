# Runbooks & Operational Docs

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [.gitleaksignore](.gitleaksignore)
- [Makefile](Makefile)
- [docs/PRDS/PRD-206-MEMORY-CONTINUITY-PERSONAL-CONTEXT.md](docs/PRDS/PRD-206-MEMORY-CONTINUITY-PERSONAL-CONTEXT.md)
- [docs/PRDS/PRD-234-SESSION-MODE-SUBSCRIPTION-RUNTIME.md](docs/PRDS/PRD-234-SESSION-MODE-SUBSCRIPTION-RUNTIME.md)
- [docs/getting-started/self-hosting.md](docs/getting-started/self-hosting.md)
- [docs/runbooks/S10-MEMORY-BASELINE-FREEZE.md](docs/runbooks/S10-MEMORY-BASELINE-FREEZE.md)
- [frontend/components/__tests__/prd205-auto-speaks.test.ts](frontend/components/__tests__/prd205-auto-speaks.test.ts)
- [frontend/components/settings/sections/session-mode/session-mode-section.tsx](frontend/components/settings/sections/session-mode/session-mode-section.tsx)
- [orchestrator/core/models/system_settings.py](orchestrator/core/models/system_settings.py)
- [orchestrator/core/seeds/seed_system_settings.py](orchestrator/core/seeds/seed_system_settings.py)
- [orchestrator/evals/graphiti_vs_baseline.py](orchestrator/evals/graphiti_vs_baseline.py)
- [orchestrator/modules/memory/write_contract.py](orchestrator/modules/memory/write_contract.py)
- [orchestrator/services/cli_host_service.py](orchestrator/services/cli_host_service.py)
- [orchestrator/tests/test_prd198_graphiti_gate.py](orchestrator/tests/test_prd198_graphiti_gate.py)
- [orchestrator/tests/test_prd205_auto_speaks.py](orchestrator/tests/test_prd205_auto_speaks.py)
- [orchestrator/tests/test_prd206_write_contract.py](orchestrator/tests/test_prd206_write_contract.py)
- [orchestrator/tests/test_prd234_s1a_cli_hosts_realdb.py](orchestrator/tests/test_prd234_s1a_cli_hosts_realdb.py)
- [orchestrator/tests/test_system_settings_null_flags.py](orchestrator/tests/test_system_settings_null_flags.py)
- [services/cli-host/automatos_cli_host/allowlist.py](services/cli-host/automatos_cli_host/allowlist.py)
- [services/cli-host/automatos_cli_host/hook_server.py](services/cli-host/automatos_cli_host/hook_server.py)

</details>



This page covers the key operational documentation and runbooks essential for understanding, operating, and self-hosting the Automatos AI platform. It consolidates references to critical runbooks such as memory baseline freeze and disaster recovery procedures, the self-hosting setup guide, as well as audit and review processes. It also points to contribution guidelines that facilitate ongoing maintenance and collaboration.

---

## 1. Runbooks Folder — `docs/runbooks`

The `docs/runbooks` directory contains curated operational runbooks, including:

- **Memory Baseline Freeze Runbook (`S10-MEMORY-BASELINE-FREEZE.md`):** 

  This runbook defines the baseline measurement for memory continuity improvements (PRD-198). It serves as a checkpoint to measure progress and gate adoption of new memory features such as Graphiti recall enhancements. The memory baseline freeze ensures that any new memory model or retrieval upgrades yield measurable improvements relative to a stable, known baseline.

- **Disaster Recovery (DR):**

  Procedural documents detailing the steps for recovering from service failures, data corruptions, or infrastructure outages. It includes database restoration, configuration resets, and component restart sequences (leveraging existing infrastructure such as PostgreSQL with pgvector, Redis, MinIO object store, and Qdrant vector database).

These runbooks are authored primarily as markdown files fully grounded in code and deployment realities.

---

## 2. Self-Hosting Guide

The official self-hosting guide is located at:

```
docs/getting-started/self-hosting.md
```

It provides a detailed walkthrough of running Automatos AI locally with Docker Compose. The guide is comprehensive and references committed configuration templates and environment defaults:

- Pre-requisites: Docker Desktop/Engine with Compose v2, Git, disk space, free network ports.
- Essential secret variables: `POSTGRES_PASSWORD`, `REDIS_PASSWORD`, `API_KEY` (backend API principal).
- Service roles:
  - **Postgres with pgvector (port 5432):** Persistent relational and vector chunk storage for RAG search.
  - **Redis (port 6379):** Cache, queues, pub/sub.
  - **MinIO (ports 9000/9001):** S3-compatible store for documents, deliverables, and assets.
  - **Backend (port 8000):** FastAPI application serving API endpoints.
  - **Frontend (port 3000):** Next.js SPA for user interaction.
  - **Workspace Worker (no external port):** Containerized sandbox for code canvas, agent execution, and command runs.
  - Additional optional services: adminer for DB GUI (`--profile all`).
- Configuration files and layering:
  - `.env` for secrets substituted by Compose.
  - `envs/api.defaults` and `envs/frontend.defaults` for code defaults.
  - Codebase configuration module `orchestrator/config.py` reading environment.
- Notes on update, reset, debug workflows.

This guide serves as the authoritative source of truth for local and private deployment, easing operator onboarding and safe experimentation.

---

## 3. Audits and Reviews

The platform maintains structured processes for audits and reviews to guarantee system reliability, data privacy, compliance, and security:

- **Audit Trails:** Full audit logs are recorded in database tables enabling traceability of actions and changes (linked to audit_service and GDPR erasure pipelines).
- **Memory Write Contract Validation:** Dual-path memory writes (distill and platform tool paths) conform to a unified metadata contract to prevent secret leakage or inconsistent data. Tests validate that private data scopes and user consent are respected across memory writes.
- **Code Reviews & PRD-Driven Development:** PRDs (Product Requirement Documents) in `docs/PRDS` drive implementation with enforced acceptance by automation scripts (`ralph acceptance scripts`, `prd_parity`).
- **Security Hardening:** Includes CORS guards, webhook HMAC verification, and strict permission enforcement with hierarchical capabilities and bypass audit logging.
- **AI Act & GDPR (partial):** Art. 12 audit logging and Art. 14 oversight mapping exist (scaffold); Article 50 notices and marking are in progress (PRD-264). GDPR export and erasure cascades are real (`docs/compliance/README.md`).
  
These systems are crucial for delivering a trustworthy platform in customer environments.

---

## 4. Contribution Guidelines — `CONTRIBUTING.md`

Development and maintenance of the Automatos AI codebase are governed by the contribution guide, which outlines:

- Coding standards and linting rules.
- Git workflow: branch naming, PRs, reviews, and approvals.
- Testing requirements, including unit, integration, and end-to-end tests.
- PRD alignment: contributions must link to relevant PRD tickets.
- Documentation updates: every feature or bugfix requires corresponding docs or wiki updates.
- Security and privacy expectations in code changes.
  
Following these rules helps maintain code quality and project coherence.

---

## 5. Key System Settings for Operations & Self-Hosting

The configuration of Automatos AI centers on system settings stored in the database in the `system_settings` table, managed by models and seed scripts:

### 5.1 SystemSetting Model (`orchestrator/core/models/system_settings.py`)

- Represents a key/value pair with metadata: category, description, type, sensitivity, validation rules.
- Categories include `general`, `orchestrator_llm` (the Auto brain LLM), `system_llm`, `embeddings`, and operational areas like monitoring, backups, API rate limiting.
- Supports typed values with validation hints.
- Settings support default values and flags for required or sensitive inputs.

### 5.2 System Settings Seed and the settings register

Every setting has one entry in the settings register, `orchestrator/core/settings_register/` (PRD-293 §4.8). The entries are split by Settings section over its modules (`models_tiers.py`, `models_embeddings.py`, `models_advanced.py`, `auto.py`, `limits.py`, `logging_entries.py`, `install_rows.py`, `workspace.py`). An entry says:

- where the setting lives: a `system_settings` category and key, or category `workspace` and the path in a workspace's settings, such as `orchestrator.heartbeat.enabled`;
- the Settings section that draws it (one of the 24 in `sections.py`), its label, and whether it sits in the section's folded Advanced card;
- who may change it: `operator`, `manager`, `person`, or `environment` (never on a screen);
- the files that read it, its default, whether it is a secret (a secret names no default), and the environment variable that can also set it.

The seed, `orchestrator/core/seeds/seed_system_settings.py`, writes one `system_settings` row for each entry that carries `seed` (the row's type, description, whether required, and validation), and nothing else. A new row starts at its default; a later boot updates a row's default, description, validation and flags, never its value, except where an install's model lock refuses the value (PRD-284). The Voice, Socials and Composio rows are seeded by their own Alembic revisions; their entries carry no `seed`.

**To add a setting:**

1. Add its entry to the module of its section, with `seed` (built with `seed_fields`) when the seed should create its row. Name every file that reads it; each must contain the key as text.
2. Name an environment variable only when the reader lets that variable apply over a row nobody set (PRD-293 D24); the settings resolver reads it in that order.
3. Regenerate the dump: `cd orchestrator && python -m scripts.dump_settings_register`, and commit `orchestrator/reports/settings-register.json` with the change.

CI fails when a seeded row has no entry, when a reader file does not contain its key, when the committed dump differs from the register, when a section is not one of the 24, when two entries share a category and key, or when a secret names a default (`orchestrator/tests/test_prd293_us306_register.py`).

---

## 6. Operational Data Flow & Interaction

### Memory Baseline Freeze & Runbooks Interaction

The process to freeze memory baseline metrics and run evaluations is automated via test suites such as:

- `orchestrator/tests/test_prd198_graphiti_gate.py` — Implements gates comparing baseline memory recall versus new treatment variants for evaluating memory continuity improvements.

### Hosting & CLI Host Contract

The CLI host service manages pairing, claims, heartbeats, and reconciliation with the orchestrator:

- Hosts pair via an 8-character code (one-time secret) to receive a token.
- Host tokens are hashed and stored; validation employs constant-time comparison for security.
- Hosts claim tasks (board tasks) filtered by `runtime: cli`.
- Heartbeats update host presence, renegotiate claimed tasks, and reconcile running sessions.
- Task outputs may be placed in workspace volumes and registered as deliverables.

This contract enables orchestration of user-side runtime agents obeying platform security and operational guards.

---

## 7. Diagrams

### 7.1 Natural Language to Code Entities — System Settings Configuration Flow

```mermaid
flowchart TD
  A["Admin UI: Settings, Platform sections and install cards"] --> B["API: system_settings routes"]
  B --> C["BulkUpdateItem Pydantic model"]
  C --> D["SQLAlchemy Model: SystemSetting (db table system_settings)"]
  D --> E["Seed Script: seed_system_settings(db: Session)"]
  E --> F["Categories: general, orchestrator_llm, system_llm, embeddings, ..."]
  F --> G["LLM Tiers Settings: provider, model, temperature, max_tokens, ..."]
```

*This diagram shows how user/system settings flow from frontend UI through API validation into persistent storage and seeding.*

---

### 7.2 Natural Language to Code Entities — CLI Host Pairing and Task Claim Workflow

```mermaid
sequenceDiagram
  participant UI as Operator UI
  participant Backend as FastAPI Backend
  participant DB as Database
  participant Host as CLI Host (Client)

  UI->>Backend: Request create_pairing_code(workspace_id, optional name)
  Backend->>DB: Insert CliHost with PENDING status and code hash
  DB-->>Backend: Return host record + pairing code plaintext
  Backend-->>UI: Return pairing code (shown once)

  Host->>Backend: pair_host(pairing_code, name, capabilities)
  Backend->>DB: Find CliHost by pairing_code_hash, check expiry & status PENDING
  DB-->>Backend: Return host record or None
  Backend->>DB: Update status to PAIRED, set token_hash, clear code hash
  DB-->>Backend: Return updated host + token
  Backend-->>Host: Return token (shown once)

  Host->>Backend: claim_tasks(worker_id="host", runtime="cli")
  Backend->>DB: Query BoardTask with runtime:cli agents, for update skip lock
  DB-->>Backend: Return claimable tasks
  Backend-->>Host: Return tasks list
```

*This sequence illustrates the pairing code issuance, token exchange, and task claiming flow between operator UI, backend, database, and the CLI host client agent.*

---

## Summary

This leaf page documents the critical operational and runbook resources embedded in the Automatos AI codebase. It covers the procedural and technical aspects of managing system settings, enabling local self-hosting deployments, running memory continuity baselines, handling CLI host lifecycle for session mode agents, and maintaining rigorous audit and security compliance. The links between natural language operational concepts and the underlying code modules and database models are clearly bridged by diagrams and model explanations to empower operators and developers alike.

---

## Sources

- `docs/getting-started/self-hosting.md`  
- `docs/runbooks/S10-MEMORY-BASELINE-FREEZE.md` (referenced)  
- `orchestrator/core/seeds/seed_system_settings.py:1-171`  
- `orchestrator/core/models/system_settings.py:1-152`  
- `orchestrator/services/cli_host_service.py:1-197`  
- `orchestrator/tests/test_prd198_graphiti_gate.py:1-106`  
- `orchestrator/tests/test_prd206_write_contract.py:1-189`

---