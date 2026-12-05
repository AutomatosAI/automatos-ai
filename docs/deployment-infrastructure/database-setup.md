# Database Setup

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [.github/workflows/test.yml](.github/workflows/test.yml)
- [docker-compose.yml](docker-compose.yml)
- [frontend/.dockerignore](frontend/.dockerignore)
- [frontend/Dockerfile](frontend/Dockerfile)
- [infrastructure/.env.example](infrastructure/.env.example)
- [infrastructure/railway-manifest.json](infrastructure/railway-manifest.json)
- [orchestrator/Dockerfile](orchestrator/Dockerfile)
- [orchestrator/conftest.py](orchestrator/conftest.py)
- [orchestrator/core/database/migrations/044_pinned_documents.sql](orchestrator/core/database/migrations/044_pinned_documents.sql)
- [orchestrator/core/redis/client.py](orchestrator/core/redis/client.py)
- [orchestrator/modules/codegraph/tests/conftest.py](orchestrator/modules/codegraph/tests/conftest.py)
- [orchestrator/modules/learning/tests/conftest.py](orchestrator/modules/learning/tests/conftest.py)
- [orchestrator/modules/rag/pinned_context.py](orchestrator/modules/rag/pinned_context.py)
- [orchestrator/modules/rag/retrieval_filters.py](orchestrator/modules/rag/retrieval_filters.py)
- [orchestrator/modules/search/tests/conftest.py](orchestrator/modules/search/tests/conftest.py)
- [orchestrator/modules/search/tests/test_math_foundations.py](orchestrator/modules/search/tests/test_math_foundations.py)
- [orchestrator/modules/tools/discovery/actions_documents.py](orchestrator/modules/tools/discovery/actions_documents.py)
- [orchestrator/modules/tools/discovery/handlers_documents.py](orchestrator/modules/tools/discovery/handlers_documents.py)
- [orchestrator/requirements.in](orchestrator/requirements.in)
- [orchestrator/scripts/init_test_db.py](orchestrator/scripts/init_test_db.py)
- [orchestrator/tests/test_dockerfile_prod_parity.py](orchestrator/tests/test_dockerfile_prod_parity.py)
- [orchestrator/tests/test_document_pinning.py](orchestrator/tests/test_document_pinning.py)
- [orchestrator/tests/test_read_document_tool.py](orchestrator/tests/test_read_document_tool.py)
- [orchestrator/tests/test_retrieval_filters.py](orchestrator/tests/test_retrieval_filters.py)

</details>



## Purpose and Scope

This document covers the PostgreSQL database configuration, initialization, and management for Automatos AI. It details the connection management via SQLAlchemy, the `pgvector` extension setup, schema initialization, and the versioned system prompt registry.

For application-level data models and ORM patterns, see [Backend Architecture](18.3). For complete environment variable reference, see [Environment Variables](20.3).

---

## PostgreSQL with pgvector

Automatos AI uses **PostgreSQL** with the **pgvector extension** for vector similarity search. The system relies on native vector operations for semantic routing and memory retrieval across its 5-layer memory architecture.

pgvector is the Postgres extension only: the code casts to `vector` in SQL and never imports the Python package, so the API does not install it (PRD-262 US-015) [orchestrator/requirements.in](). The Docker Compose setup uses the `pgvector/pgvector:pg16` image for the `postgres` service, ensuring the extension is available [docker-compose.yml:31]().

### Connection Management

The database layer uses SQLAlchemy for connection pooling and session management.

*   **Engine Configuration**: The engine is created with a `pool_size` of 10 and `max_overflow` of 20, recycling connections every hour to ensure stability [orchestrator/core/database/database.py:83-91]().
*   **SSL Enforcement**: In production environments, the system automatically appends `sslmode=require` to the database URL [orchestrator/core/database/database.py:74-80]().
*   **Credential Resolution**: The system attempts to fetch connection parameters (host, port, user, password) from a secure `credential_resolver` before falling back to standard environment variables like `DATABASE_URL` [orchestrator/core/database/database.py:23-67]().

### Session Lifecycle and Safety

To prevent "idle in transaction" states that can block DDL and hold row locks during long-lived LLM calls, the system implements strict session handling:

*   **`get_db()`**: A FastAPI dependency that ensures a `rollback()` is performed before `close()` in the `finally` block, ensuring no transaction lingers [orchestrator/core/database/database.py:105-116]().
*   **`end_open_transaction()`**: A utility to explicitly commit a transaction before an `await` block (e.g., an LLM call), sitting idle instead of idle-in-transaction [orchestrator/core/database/database.py:132-146]().

**Sources:** [orchestrator/core/database/database.py:23-146](), [orchestrator/tests/test_w1s8_get_db_lifecycle.py:1-13](), [orchestrator/requirements.in](), [docker-compose.yml:31]()

---

## Schema Initialization and Migrations

### Database Bootstrapping Flow

The system initializes through a tiered process: structural creation, versioning via Alembic, and prompt seeding.

```mermaid
flowchart TD
    subgraph "Phase 1: Structure (SQLAlchemy)"
        [core.database.database] --> ["create_tables()"]
        ["create_tables()"] --> ["Base.metadata.create_all()"]
    end

    subgraph "Phase 2: Versioning (Alembic)"
        ["Base.metadata.create_all()"] --> [Migration_Scripts]
        [Migration_Scripts] --> [seed_auto_agents_existing_workspaces.py]
    end

    subgraph "Phase 3: Prompt Seeding"
        [seed_auto_agents_existing_workspaces.py] --> [seed_system_prompts.py]
        [seed_system_prompts.py] --> ["CONTRACTS (prompt_contracts)"]
        ["CONTRACTS (prompt_contracts)"] --> [Database_Ready]
    end
```
**Sources:** [orchestrator/core/database/database.py:96-104](), `orchestrator/core/seeds/seed_system_prompts.py`

### Alembic Migrations

Alembic is used for database schema migrations. The `orchestrator` Dockerfile's `development` stage includes a `CMD` that runs `alembic upgrade heads` before starting the Uvicorn server [orchestrator/Dockerfile:124](). This ensures that the database schema is always up-to-date with the application code. The `heads` argument is used to apply all pending migrations, even if there are multiple unmerged branches in the migration history.

### `init_fresh_db` and `init_test_db.py`

For fresh installations or testing environments, the system provides mechanisms to initialize the database without relying on a full migration history.

*   **`init_test_db.py`**: This script is used in the CI environment to create all tables directly from SQLAlchemy models [orchestrator/scripts/init_test_db.py:53](). It also handles the creation of tables that do not have SQLAlchemy models, such as `document_chunks` and `codegraph_projects`, using raw SQL [orchestrator/scripts/init_test_db.py:63-151](). This script checks for `pgvector` availability and conditionally adds the `vector` type to columns [orchestrator/scripts/init_test_db.py:30-45]().
*   **`init_fresh_db`**: While not explicitly shown in the provided files, this typically refers to a similar process for local development setups, often involving `Base.metadata.create_all()` and seeding.

The `orchestrator-tests` job in `test.yml` explicitly calls `python scripts/init_test_db.py` to prepare the test database [test.yml:109]().

### SQL Migrations Directory

The `orchestrator/core/database/migrations` directory contains SQL migration scripts. For example, `044_pinned_documents.sql` is a raw SQL migration for pinned documents [orchestrator/core/database/migrations/044_pinned_documents.sql](). These are managed by Alembic.

**Sources:** [orchestrator/Dockerfile:124](), [orchestrator/scripts/init_test_db.py:53-151](), [test.yml:109](), [orchestrator/core/database/migrations/044_pinned_documents.sql]()

### System Prompt Management (PRD-58)

Automatos AI stores the prompts it sends to models in the database, one text per prompt for the whole install. To change, make live or roll back a prompt, see the [stored prompts runbook](../runbooks/stored-prompts.md).

*   **`SystemPrompt`** (`system_prompts`): one stored prompt, identified by a unique `slug` (for example `routing-classifier`). The code reads a prompt by its slug.
*   **`SystemPromptVersion`** (`system_prompt_versions`): one text of a prompt, with a status of `draft`, `active` (live) or `archived`. A partial unique index (`uq_system_prompt_versions_one_live`) allows one live version per prompt.
*   **`SystemPromptChange`** (`system_prompt_changes`): the prompt's own record of each change to its live version: the version made live, the version it replaced, the action (`make_live`, `roll_back`, `reset`), the reason, who made it (`users.id`; empty for the system) and when. It never holds the text.

Each prompt has a contract in code (`orchestrator/core/services/prompt_contracts/`): what uses it, the `{name}` placeholders the code fills in, and its default text. A slug with no contract is not a stored prompt.

**Sources:** `orchestrator/core/models/system_prompts.py`, `orchestrator/core/services/prompt_contracts/`

---

## Natural Language to Code Entity Mapping

This section bridges conceptual data requirements with specific code implementations.

### Prompt Retrieval and Interpolation

A call site reads a prompt with `live_prompt(slug)` and fills in its names with `fill_prompt(slug, text, **values)`.

*   `live_prompt` returns the text of the prompt's live version and its version number. The text is kept in a per-process cache for 5 seconds (`PROMPT_CACHE_SECONDS`).
*   A change made through the prompts routes clears the slug at once in the process that made it. Every other process reads the store again within the cache's life.
*   When the store cannot be read, or holds no live version of the slug, `live_prompt` returns the `default` text of the slug's contract with version `None`, and logs a warning naming the slug.
*   `fill_prompt` replaces only the `{name}` placeholders the contract declares. Any other brace is sent as written, and the values given must be exactly the declared names.
*   Each read is noted, slug and version, and the next model call books them on its `llm_usage` row in `prompt_versions` (`{"slug": version}`; `null` means the default text was sent).

```mermaid
graph LR
    CallSite["Call site: live_prompt(slug)"] --> Cache{"Fresh in the process cache (5 s)?"}
    Cache -- "Yes" --> Text["LivePrompt: text and version"]
    Cache -- "No" --> Store["system_prompt_versions: the live version"]
    Store -- "Found" --> Text
    Store -- "Unreadable or no live version" --> Default["PromptContract.default, version None"]
    Default --> Text
    Text --> Fill["fill_prompt(slug, text, values)"]
    Text --> Reads["PromptReads, then llm_usage.prompt_versions"]
```
**Sources:** `orchestrator/core/services/prompt_registry.py`, `orchestrator/core/services/prompt_contracts/registry.py`, `orchestrator/core/llm/usage_tracker.py`

### Admin Configuration Mapping

System-wide settings are transitioned from `.env` files to database-backed `SystemSetting` models for real-time updates.

```mermaid
graph TD
    subgraph "Natural Language Space"
        ["'Update the API rate limit'"]
        ["'Change system-wide LLM'"]
    end

    subgraph "Code Entity Space"
        ["SystemSetting (key, value)"]
        ["SystemSettingUpdate (Pydantic)"]
        ["update_system_setting()"]
        ["_require_admin(ctx)"]
    end

    ["'Update the API rate limit'"] --> ["update_system_setting()"]
    ["'Change system-wide LLM'"] --> ["update_system_setting()"]
    ["update_system_setting()"] -.-> ["_require_admin(ctx)"]
    ["_require_admin(ctx)"] --> ["SystemSetting (key, value)"]
```
**Sources:** [orchestrator/api/system_settings.py:41-47, 162-186](), [orchestrator/core/models/system_settings.py:23-27]()

---

## Seed Data and Defaults

The database is populated with essential operational data via seeders:

### System Prompts
`seed_system_prompts` builds the stored prompts from their contracts. It runs in the boot leader's "System prompts" stage. Each run:
*   writes a prompt and its version 1, live, from the contract's `default` when the slug is absent;
*   keeps each prompt's display name, category, description and placeholder list in step with its contract, and never touches a text a person saved;
*   gives seven slugs that were seeded before their contracts existed (`chatbot-friendly`, `chatbot-professional`, `chatbot-technical`, `routing-classifier`, `complexity-analyzer`, `task-decomposer`, `quality-assessor`) the contract's default as a new live version, once, with the earlier versions archived;
*   deletes the prompts of eight retired slugs, with their versions.

A second run changes nothing.

### Default Text
The default text of each prompt lives in its contract, in code. The seed writes it as version 1, "Reset to default" saves it as a new version, and `live_prompt` sends it when the store cannot be read or has no live version of the slug.

**Sources:** `orchestrator/core/seeds/seed_system_prompts.py`, `orchestrator/core/services/prompt_contracts/`, `orchestrator/core/services/prompt_registry.py`

---

## Key Database Functions and Services

| Function / Class | File Path | Purpose |
|----------|-----------|---------|
| `get_db` | `core/database/database.py` | FastAPI dependency for thread-safe session management with automatic rollback [orchestrator/core/database/database.py:105-116](). |
| `live_prompt` / `PromptRegistry` | `core/services/prompt_registry.py` | Reads a stored prompt's live version with a per-process cache of 5 seconds. Falls back to the contract's default text when the store cannot be read. Notes each read for `llm_usage.prompt_versions`. |
| `prompt_versions` | `core/services/prompt_versions.py` | Save a draft, Make live, Roll back, Reset to default and Delete a draft. Each change of the live version writes a `system_prompt_changes` row and an `audit_logs` row in one transaction, or changes nothing. |
| `_require_admin` | `api/admin_prompts.py` | Security gate on every prompts route: a system admin signed in as a person. A key (API or SDK) is refused whatever its role. |
| `AuditService` | `core/services/audit_service.py` | Logs security-relevant database and setting changes to the `audit` logger [orchestrator/core/services/audit_service.py:55-90](). |
| `list_system_settings` | `api/system_settings.py` | Endpoint for retrieving system-wide configuration with admin-only access [orchestrator/api/system_settings.py:50-67](). |

**Sources:** [orchestrator/core/database/database.py:105-116](), `orchestrator/core/services/prompt_registry.py`, `orchestrator/core/services/prompt_versions.py`, `orchestrator/api/admin_prompts.py`, [orchestrator/core/services/audit_service.py:55-122](), [orchestrator/api/system_settings.py:50-67]()

---