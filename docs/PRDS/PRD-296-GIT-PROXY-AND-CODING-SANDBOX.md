# PRD-296: Zero-Token Git Branch-Guard Proxy & External Coding Sandbox Bridge

**Status:** Draft RFC for owner decisions, 6 Dec 2026. Nothing in this PRD is built. **No decision stands automatically:** every decision in §7 names its decider (Gerard or Dave) and awaits explicit sign-off before Wave 1 starts.
**Author:** Dave · **Reviewers:** Gerard, Dave
**Grounded on:** `automatos-ai` `main @ fd4c6e8b9` and `PRD-295` (`docs/PRDS/PRD-295-IN-BOUNDARY-CONNECTORS-AND-SANDBOX-BRIDGE.md`, Waves 0–2 PRs `#1787`–`#1794` in review).
**Labels:** **[T]** read in `automatos-ai` code at `fd4c6e8b9` (or `PRD-295` `#1787`–`#1794`); **[B]** measured in pre-PRD live benchmarks (summary figures only); **[I]** proposed, to be confirmed during build; **[?]** open for decision.
**Relates to:** `PRD-295` (In-Boundary Connectors — Plane 1 `github_app`, `OUTBOUND_PRIVATE_ALLOW` `purpose="git_proxy"`, `fence_external_tool_output`, `github_pdlc_v2` pack), `PRD-281` (Credential key rotation), `PRD-282` (`OUTBOUND_PRIVATE_ALLOW`), `PRD-277` (Edition capabilities), `PRD-276` (Durable job queue), `PRD-234`/`PRD-245`/`PRD-283` (CLI Session Mode & `--dev-box`).
**Type:** Companion extension to `PRD-295`. `PRD-295` builds the in-boundary connector, auth, policy, and GitHub REST/MCP planes (Waves 0–2). This PRD builds the code-execution side of the development lifecycle: a zero-token host-side Git Branch-Guard Proxy and a pluggable `SandboxConnector` bridge so agents can clone, build, test, and push ticket branches inside ephemeral isolated environments without touching the host filesystem or holding raw Git credentials.

---

## 1. Introduction & Why

`PRD-295` solves in-boundary SaaS/internal API access and native GitHub REST operations (issues, PRs, check runs, webhooks) without Composio. However, **code execution, test runs, and `git push` are not REST problems.** Running autonomous coding workflows against a live orchestrator or shared host filesystem creates three structural problems:

1. **Stale & shared git working trees.** Long-lived host checkouts drift from upstream branches, accumulate untracked build artifacts, and leak state across concurrent tickets. Ephemeral per-task sandboxes start from a clean clone on a dedicated ticket branch and are destroyed when the task finishes.
2. **Credential exposure inside sandboxes.** Today, `cli-host`'s `--dev-box` mode (`services/cli-host/automatos_cli_host/dev_box.py:53, 86-275`) works locally for Claude Code only and injects a static personal GitHub token (`GH_TOKEN`) directly into the sandbox environment **[T]**. Even with output scrubbing, any code executed inside the sandbox (including malicious test dependencies or indirect prompt injections) can read `/proc/self/environ` or exfiltrate `GH_TOKEN`.
3. **No in-boundary code-execution bridge for server-side or Enterprise agents.** `cli-host` is a local developer-machine daemon and is not deployed in Enterprise installs **[T]**. Regulated Enterprise installs also enforce strict cluster boundaries: API pods hold no Kubernetes cluster tokens, network policies are chart-fixed, images must be signed from the customer's private registry, and protected branches land through approver-signed change governance rather than agent self-merges.

### Core Separation of Concerns

This PRD separates **two cleanly composable layers**:

1. **Zero-Token Host-Side Git Branch-Guard Proxy (§5.1):** A Smart-HTTP Git proxy (`git-upload-pack` / `git-receive-pack`) running strictly outside the sandbox. The sandbox receives only an opaque, short-lived, task-scoped `gtok_*` grant; **zero real GitHub tokens or GitHub App private keys ever enter the sandbox**. On `git push`, the proxy parses every pkt-line ref update before contacting GitHub, allows pushes **only** to `refs/heads/automatos/task-<id>-*`, refuses `main`/`master`/tags/deletes with HTTP `403`, and mints a single-repo `contents: write` token (never `workflows: write`) via `PRD-295`'s `github_app` driver.
2. **Pluggable `SandboxConnector` Bridge (§5.2–§5.3):** A narrow async protocol (`create_session`, `sync_repo`, `exec(argv)`, `copy_files`, `read_artifacts`, `destroy_session`) backed by edition-appropriate drivers — `docker_local` for `local`, a dedicated pre-provisioned `k8s_sandbox_runner` service for `enterprise` (keeping API pods cluster-token-free), and cloud managed microVM drivers (`agentcore`, `azure_aca`) strictly gated behind Phase 2 custom-image and IAM-budget verification.

### Governance Boundary (PDLC Hand-Off)

A coding sandbox is a **propose-only build & verification environment**:
- **Inside the sandbox:** clone repo via Git Proxy, create ticket branch, edit code, run linters/tests/builds, collect bounded artifacts, and push the ticket branch (`automatos/task-<id>-*`).
- **Outside the sandbox (Orchestrator + Policy Gate):** open a draft or ready PR via `PRD-295`'s `github_pdlc_v2` pack, present test evidence and diff to a human reviewer.
- **Landing to protected branches:** never performed by the sandbox. On `local`/`saas`, a human approves and merges; on `enterprise`, protected-branch landing remains gated behind approver-signed change grants and branch-forward execution (consistent with `PRD-295` §5.4).

---

## 2. What Exists Today (`main @ fd4c6e8b9` + `PRD-295` Waves 0–2)

All paths are under `orchestrator/` unless prefixed with `services/`, `frontend/`, or `docs/`.

| Area | Today **[T]** | Where |
|---|---|---|
| Plane 1 `github_app` driver (`PRD-295` `#1790`) | Mints single-repo, minimal-permission GitHub App installation tokens via `web_access.build_pinned_request()`, refuses `workflows` permission (with best-effort `DELETE /installation/token` revocation if unexpectedly returned), supports custom GHES `api_base_url`, caches ≤45 min per tenant/credential/PEM, and enforces fail-closed `credential_audit_logs`. | `core/credentials/drivers/github_app.py` *(PR `#1790`)* |
| Outbound private allowlist (`PRD-295` `#1787`) | `OUTBOUND_PRIVATE_ALLOW` already supports `purpose="git_proxy"` with exact `host:port` validation (`saas` refuses private hosts; link-local/IMDS unconditionally blocked). | `core/security/outbound_allow.py`, `core/security/web_access.py` *(PR `#1787`)* |
| External output fencing & risk model (`PRD-295` `#1789`) | `fence_external_tool_output()` fences untrusted external text; `ActionDefinition.permission_level` supports `read`/`internal_write`/`external_write`/`destructive`; `_EXTERNAL_TOOL_PREFIXES = ("composio_", "workspace_exec")` preserves external-exec precedence in `classify_action()`. | `modules/tools/untrusted_output.py`, `modules/policy/policy_document.py:235` |
| Native GitHub PDLC pack (`PRD-295` `#1791`, `#1794`) | 12-op `github_pdlc_v2` pack covers issues, branches, PR creation/comments, check runs, and review threads; `workspace_github.py` and `ticket_pr_merge.py` work natively without Composio (`ENTERPRISE_CORE_PR_MERGE_ENABLED=false` default). | `modules/tools/partner/packs/github_pdlc_v2.json`, `api/workspace_github.py`, `services/ticket_pr_merge.py` |
| Credential encryption & durable jobs (`PRD-295` `#1788`, `PRD-276`) | Multi-key Fernet encryption with fail-closed startup and durable `PRD-276` background job queue + schedules (Postgres-backed). | `core/credentials/encryption.py`, `core/jobs/` |
| Local CLI `--dev-box` (`PRD-234`/`PRD-283`) | Local-only OS sandbox for Claude Code that loads a static `agent-github-token` file into `GH_TOKEN` env and scrubs logs. Not available for non-Claude CLIs, server-side agents, or Enterprise installs. | `services/cli-host/automatos_cli_host/dev_box.py:53, 86-275` |
| Edition capabilities (`PRD-277`) | Typed `EditionCapabilities` dataclass (`local`, `saas`, `enterprise`) with startup validation in `edition_start_up.py` and zero raw edition string checks in runtime code. | `core/editions.py`, `core/edition_start_up.py` |

---

## 3. What Stops It Today

| # | Blocker | Where |
|---|---|---|
| B1 | **No host-side Git Branch-Guard Proxy.** Agents running in containers have no way to `git clone`/`fetch`/`push` without injecting raw GitHub tokens into the container environment. | Not built **[T]** |
| B2 | **No `gtok_*` Ticket Git Grant store or revocation lifecycle.** Grants need durable expiry, session binding, single-repo/branch-prefix scoping, and immediate revocation when a sandbox terminates. | Not built **[T]** |
| B3 | **No `SandboxConnector` protocol, session ledger, or orphan reaper.** Server-side agents have no typed interface to spin up isolated build/test containers, stream bounded outputs, read test artifacts, or clean up crashed sessions. | Not built **[T]** |
| B4 | **Enterprise API pods hold no cluster token and network policies are chart-fixed.** An orchestrator-hosted Kubernetes client calling `create_namespaced_pod` directly would violate Enterprise pod-security and least-privilege boundaries; a dedicated sandbox-runner service/namespace is required. | Enterprise install topology **[T]** |
| B5 | **Air-gapped/`proxy_only` sandboxes cannot pull PyPI/npm packages by default.** Running `pytest` or `npm ci` inside a network-confined sandbox requires an explicit dependency strategy (pre-baked signed base images or an operator-configured internal package mirror). | Runtime constraint **[T]** |
| B6 | **Cloud managed microVM custom images are unverified.** Pre-PRD testing verified built-in air-gapped shells only (AWS AgentCore built-in Code Interpreter and Azure ACA Dynamic Sessions built-in `Shell`), neither of which ships `git`/`pytest`/`uv`. Custom PDLC container images (`AgentCore Runtime` in VPC + IAM policy budget fit, and `ACA Dynamic Sessions CustomContainer` in VNet) remain **unverified** (Phase 2 open) **[B]**. | Pre-PRD benchmark **[B]** |
| B7 | **Plane 1 lacks `aws_iam` (workload-identity SigV4) and `mtls` auth drivers.** Needed for authenticated internal sandbox-runner communication, mTLS internal git/package hosts, and any future AWS-native sandbox runtime without static keys. | `core/credentials/drivers/` **[T]** |

---

## 4. Goals & Non-Goals

### Goals
- **Zero real Git credentials inside any coding sandbox.** Every `git clone`, `fetch`, and `push` traverses the host-side Git Branch-Guard Proxy using an opaque, short-lived, task-scoped `gtok_*` token over TLS (loopback HTTP permitted on `127.0.0.1` local dev only).
- **Cryptographically and protocol-enforced branch & workflow isolation.** Pushes outside `refs/heads/automatos/task-<id>-*`, ref deletions (unless explicitly permitted), tag pushes, and `.github/workflows/` modifications are refused before GitHub is contacted (HTTP `403` at pkt-line inspection + `contents: write` only / zero `workflows` permission).
- **Clean ephemeral workspaces for every coding task.** Eliminate stale host-filesystem git checkouts by running clone → edit → build/test → push inside disposable, resource-capped sandboxes with automatic reaping of leaked/expired sessions.
- **Edition-clean driver architecture.** `docker_local` works immediately on `local`; `enterprise` uses a dedicated `k8s_sandbox_runner` service with zero cluster tokens on API pods, `restricted` PodSecurity, signed customer-registry images, and chart-fixed egress; cloud microVM drivers (`agentcore`, `azure_aca`) wait cleanly behind an explicit Phase 2 custom-image & IAM gate.
- **Full Policy Gate, fencing, and fail-closed audit parity with `PRD-295`.** Every sandbox tool call, exec output, artifact read, and git proxy request is policy-gated, output-fenced (`fence_external_tool_output()`), and fail-closed audited.

### Non-Goals
- **No mounting the host Docker socket (`/var/run/docker.sock`) inside any sandbox or enabling `docker_local` on `saas`/`enterprise`.**
- **No Kubernetes cluster-admin or pod-creation RBAC on Automatos API pods.**
- **No self-merging or bypassing Enterprise change governance.** The sandbox pushes a ticket branch only; protected-branch landing stays outside the sandbox.
- **No building cloud microVM drivers (`agentcore`, `azure_aca`) before Phase 2 custom-image and IAM-budget verification passes.**
- **No interactive SSH / shell exposure into sandboxes from the public internet.**
- **No arbitrary internet egress from Enterprise sandboxes.** `proxy_only` is the default network mode; package dependencies come from signed pre-baked images or an explicitly configured internal package mirror.

---

## 5. Architecture — Git Branch-Guard Proxy & `SandboxConnector`

```mermaid
flowchart TB
  subgraph Core["Automatos Orchestrator (Control Plane)"]
    Agent["Agent Turn (PDLC / Coding Task)"]
    Policy["Policy Gate · ActionDefinition · Output Fencing · Fail-Closed Audit"]
    Mgr["SandboxManager + Postgres sandbox_sessions + PRD-276 Reaper"]
    Auth["Plane 1 Auth Drivers (github_app | mtls | aws_iam)"]
  end

  subgraph GitProxy["Host-Side Git Branch-Guard Proxy (TLS off-loopback)"]
    Grant["gtok_* Grant Verifier (workspace · task · repo · branch prefix)"]
    Pkt["Smart-HTTP pkt-line Inspector (403 non-prefix / delete / tags)"]
    Pin["web_access.build_pinned_request(purpose='git_proxy')"]
  end

  subgraph Runtime["Isolated Sandbox Runtime (proxy_only egress · zero Git tokens)"]
    DrvLocal["docker_local (local edition)"]
    DrvK8s["k8s_sandbox_runner (enterprise · dedicated namespace · signed images)"]
    DrvCloud["Cloud MicroVM (Wave 4 · Phase-2 gated)"]
    Box["Ephemeral Sandbox (git · build · pytest/vitest · bounded artifacts)"]
  end

  GH["GitHub.com / GitHub Enterprise Server (443)"]
  Mirror["Optional Internal Package Mirror (443)"]

  Agent --> Policy --> Mgr
  Mgr --> DrvLocal & DrvK8s & DrvCloud --> Box
  Box -- "HTTPS + gtok_* (only)" --> Grant --> Pkt --> Auth --> Pin --> GH
  Box -. "optional chart-allowed" .-> Mirror
```

---

### 5.1 Host-Side Smart-HTTP Git Branch-Guard Proxy

The Git Branch-Guard Proxy is a lightweight, zero-shell Python ASGI/HTTP service (mounted on the orchestrator for `local` dev and deployable as a dedicated internal ClusterIP service in `enterprise` so large packfile traffic stays intra-cluster and never hits an external WAF's body-size cap).

#### A. Transport & Grant Model (`gtok_*`)
- **TLS mandatory off-loopback:** Any non-loopback proxy URL must use `https://` (enforced at config validation and grant issuance). Plain `http://` is permitted **only** when bound to `127.0.0.1` / `localhost` on `local` edition.
- **Opaque `GitGrant` (`gtok_*`):**
  - Stored in Postgres `sandbox_git_grants` as a SHA-256 hash of a 256-bit random token (raw token returned once to configure the sandbox's git remote/credential helper; never logged or persisted in plaintext).
  - Bound to:
    - `grant_id`, `workspace_id`, `task_id`, `session_id`, `credential_id` (must be an active `github_app` credential in the same workspace)
    - `repo` (`owner/name`, exact single repository)
    - `allowed_branch_prefix` (default `automatos/task-<task_id>-`, strict regex `^[A-Za-z0-9._/-]+$`, never empty, never `main`/`master`)
    - `allow_write: bool` (default `True` for coding sandboxes, `False` for read-only analysis sandboxes)
    - `allow_delete: bool = False`, `allow_tags: bool = False`
    - `expires_at` (short TTL matching session lifetime, max 60 min; renewable only while session is active) and `revoked_at` (set immediately on `destroy_session()` or reaper sweep).
- **Zero credentials in sandbox:** The sandbox receives only `https://x-access-token:<gtok>@<proxy-host>/git-proxy/<grant_id>/<owner>/<repo>.git` (or an internal `GIT_ASKPASS` helper returning the `gtok_*` token). Inspecting `env`, `/proc/self/environ`, or `.git/config` inside the sandbox yields zero GitHub App private keys and zero GitHub installation tokens **[B]**.

#### B. Smart-HTTP Protocol Enforcement

| Endpoint | Proxy Behaviour | Upstream GitHub App Token |
|---|---|---|
| `GET /git-proxy/{grant_id}/{owner}/{repo}.git/info/refs?service=git-upload-pack` | Validates `gtok_*` + exact `owner/repo` match + active grant; forwards upstream via `web_access.build_pinned_request(purpose="git_proxy")`. | Single-repo `{"contents": "read"}` |
| `POST /git-proxy/{grant_id}/{owner}/{repo}.git/git-upload-pack` | Streams clone/fetch packfile from upstream with configurable byte & timeout limits; writes fail-closed audit row (`git_proxy_fetch`). | Single-repo `{"contents": "read"}` |
| `GET /git-proxy/{grant_id}/{owner}/{repo}.git/info/refs?service=git-receive-pack` | Requires `allow_write=True`. Proxies ref advertisement back to `git push` so discovery works cleanly; filters advertised refs to default branch + `refs/heads/<allowed_branch_prefix>*` so unrelated branches are not enumerated. | Single-repo `{"contents": "read"}` |
| `POST /git-proxy/{grant_id}/{owner}/{repo}.git/git-receive-pack` | Requires `allow_write=True`. Decompresses `Content-Encoding: gzip` safely with strict decompression-ratio & byte caps (default 50 MB max packfile), parses **every** pkt-line command (`<old-oid> <new-oid> <refname>[\0<caps>]`) up to flush-pkt `0000` **before contacting upstream**. | Single-repo `{"contents": "write"}` ONLY (**never `workflows`**) |

#### C. `git-receive-pack` Pkt-Line Guard Rules
Every ref-update command in the pkt-line header must satisfy **all** of the following, or the entire push is rejected with **HTTP `403`** and a fail-closed `credential_audit_logs` entry (`git_proxy_push_refused`) **before** any request is sent to GitHub:
1. Strict 4-hex-digit pkt-line framing; rejects malformed lengths, truncated headers, unknown control packets, or header blocks exceeding 64 KB.
2. `<refname>` MUST start with `refs/heads/<allowed_branch_prefix>` (canonicalized, no `..`, no control characters, no whitespace). `refs/heads/main`, `refs/heads/master`, `refs/heads/release/*`, `refs/tags/*` (unless `allow_tags=True`), `refs/notes/*`, `refs/pull/*`, and other tickets' prefixes are unconditionally `403`-refused.
3. Ref deletion (`<new-oid> == "0" * 40`) is `403`-refused when `allow_delete=False`.
4. **Force-push semantics:** Because pkt-line headers alone cannot prove commit ancestry without unpacking the packfile, non-fast-forward updates are **explicitly permitted inside the ticket's exclusive `automatos/task-<id>-*` prefix** (where only that ticket writes); strict fast-forward enforcement outside the prefix is unnecessary because every non-prefix ref is already `403`-refused.
5. **No workflow poisoning:** The upstream installation token is minted with `permissions: {"contents": "write"}` ONLY — never `workflows: write` — and `github_app.py` revokes and refuses any token where GitHub unexpectedly returns a forbidden permission **[T]**.
6. **CI secret-exposure boundary (operator requirement):** Pushing agent-written code to `automatos/*` branches triggers repository CI workflows. Repositories adopting automated PDLC **must** withhold deployment, cloud, or signing secrets from `push`/`pull_request` workflows on `automatos/*` branches (e.g., via protected GitHub Actions environments requiring explicit human approval before any secret-bearing job runs).

---

### 5.2 `SandboxConnector` Protocol, Lifecycle & Output Fencing

```python
class SandboxConnector(Protocol):
    async def create_session(self, spec: SandboxSpec) -> SandboxHandle: ...
    async def sync_repo(self, handle: SandboxHandle, grant: GitGrant) -> RepoSyncResult: ...
    async def exec(
        self,
        handle: SandboxHandle,
        argv: Sequence[str],
        *,
        cwd: Optional[str] = None,
        timeout_s: int = 300,
    ) -> ExecResult: ...
    async def copy_files(self, handle: SandboxHandle, files: Mapping[str, bytes]) -> None: ...
    async def read_artifacts(self, handle: SandboxHandle, paths: Sequence[str]) -> Dict[str, bytes]: ...
    async def destroy_session(self, handle: SandboxHandle) -> None: ...
```

Key contract invariants:
- **`argv` sequence only:** `exec` accepts `Sequence[str]` (never a raw shell string) and runs with `shell=False` to prevent shell-quoting and command-injection bugs.
- **Bounded outputs & prompt-injection fencing:** `ExecResult` caps `stdout`/`stderr` (default 64 KB combined, head+tail preserved) and passes every output and text artifact returned to an agent through `PRD-295`'s `fence_external_tool_output()` so malicious repository comments, test logs, or compiler messages cannot hijack the agent turn.
- **Clean repo sync (`sync_repo`):** Clones into `/workspace/repo` via the Git Branch-Guard Proxy using the session's `gtok_*` grant, checks out the base ref, creates/switches to `automatos/task-<id>-<slug>`, and configures explicit `user.name`/`user.email` commit identity (never reading host `~/.gitconfig`).
- **Safe file transfer (`copy_files` / `read_artifacts`):** Rejects absolute paths, `..` traversal, symlinks escaping `/workspace`, and files exceeding configurable size limits (default 2 MB per file, 10 MB total per call).
- **Durable session ledger & reaper (`PRD-276`):**
  - Postgres `sandbox_sessions` table stores `(id, workspace_id, task_id, agent_id, user_id, driver, external_ref, status, git_grant_id, image_ref, created_at, expires_at, destroyed_at)` — classified `not_moved` in `services/workspace_move/table_map.py` (ephemeral runtime state never exported across workspaces).
  - Hard defaults: max session TTL 60 min (configurable up to operator ceiling), max concurrent sessions per workspace (default 3), CPU/memory/PID/disk quotas per sandbox.
  - A `PRD-276` scheduled reaper sweeps expired or orphaned sessions every 2 minutes, calls `destroy_session()` idempotently, and revokes the associated `gtok_*` grant.
- **Dependency strategy under `proxy_only` egress:** Because sandboxes run with `egress_mode="proxy_only"` by default (no open internet), `pytest`/`npm ci`/`cargo test` require one of three explicit operator choices:
  1. **Pre-baked dependency layers** in the signed sandbox image (recommended default for fast, reproducible, fully air-gapped runs);
  2. **Operator-configured internal package mirror** (Artifactory / Nexus / AWS CodeArtifact / GitHub Packages) added to chart egress on port 443; or
  3. **Explicit `local`-only registry allowlist** for developer laptops.

---

### 5.3 Pluggable Drivers & Edition Gating (`core/editions.py`)

No raw edition string checks in runtime code (`PRD-277` rule). Add typed capabilities to `EditionCapabilities`:
- `allows_coding_sandboxes: bool` (`local=True`, `saas=False` until microVM driver lands, `enterprise=False` default / `ENTERPRISE_CODING_SANDBOXES_ENABLED=true` opt-in once sandbox-runner chart is deployed).
- `allowed_sandbox_drivers: frozenset[str]` (`local={"docker_local"}`, `enterprise={"k8s_sandbox_runner"}` — plus `"agentcore"`/`"azure_aca"` only after Wave 4 Phase 2 sign-off, `saas=frozenset()` until Wave 4).

| Driver | Edition | Isolation & Security Posture | Verification Status |
|---|---|---|---|
| **`docker_local`** *(Wave 2)* | `local` only (refused in `saas`/`enterprise`) | Ephemeral container (or local microVM runtime such as `sbx`) with `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--read-only` rootfs, writable `/workspace` & `/tmp` size-capped volumes, `--pids-limit=256`, `--memory`/`--cpus` caps, non-root UID, isolated internal Docker network reaching ONLY the host Git Branch-Guard Proxy (no `--network=host`, no `/var/run/docker.sock`). | **Live-verified pattern** (local microVM + Branch-Guard Proxy proved `git clone`, `pytest`, ticket-branch push, `HEAD:main` `403`, zero tokens in `/proc/self/environ`) **[B]**. |
| **`k8s_sandbox_runner`** *(Wave 3)* | `enterprise` (primary) | **Zero cluster tokens on API pods.** Core calls a dedicated in-cluster `sandbox-runner` service over internal mTLS/authenticated HTTP. The runner lives in a pre-provisioned namespace with a narrow chart-defined Role (`pods`/`pods/exec` in the fixed `automatos-sandboxes` namespace ONLY), fixed chart `NetworkPolicy` (deny-all egress except internal Git Proxy ClusterIP:443 and optional configured package mirror:443), `restricted` PodSecurity Admission (`runAsNonRoot`, `allowPrivilegeEscalation: false`, `seccompProfile: RuntimeDefault`, `capabilities.drop: ["ALL"]`, `readOnlyRootFilesystem: true`), and **signed images from the customer's private registry only**. | **Architecture aligned; build & staging verification in Wave 3** **[I]**. |
| **`agentcore` / `azure_aca`** *(Wave 4 — Phase-2 gated)* | Optional cloud-managed (`enterprise` / `saas`) | Cloud-managed microVM/container pools inside customer VPC/VNet (`AWS Bedrock AgentCore Runtime` via `aws_iam` workload identity, or `Azure ACA Dynamic Sessions CustomContainer`). | **Built-in shells tested air-gapped only; custom PDLC container images & IAM boundary fit UNVERIFIED (Phase 2 gate required before Wave 4 build)** **[B]**. |

---

### 5.4 Plane 1 Auth Drivers Restored (`aws_iam` & `mtls` — Wave 3)

To support authenticated Enterprise sandbox-runner calls, mTLS internal git/package hosts, and any future AWS-native sandbox runtime without static secrets, Wave 3 adds two Plane 1 drivers under `orchestrator/core/credentials/drivers/` following `PRD-295`'s exact driver contract (Fernet-encrypted `CredentialStore`, fail-closed `credential_audit_logs`, `PRD-286` 4-state health):
- **`mtls`:** Stores client certificate PEM, client private key PEM, and optional private CA bundle PEM (workspace-scoped, never echoed in API responses or logs); builds a pinned `ssl.SSLContext` for `httpx` + `web_access.build_pinned_request()`.
- **`aws_iam`:** Signs outbound SigV4 requests using ambient pod workload identity (IRSA / Pod Identity) with an explicit `service` and `region` allowlist — **never** storing static `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` in the vault.

---

### 5.5 Agent Tool Surface, Policy Gate & Audit

Expose five explicit tools through `modules/tools/` with `ActionDefinition` registration:

| Tool | `permission_level` | Default Policy / Notes |
|---|---|---|
| `sandbox_create` | `external_write` | Creates ephemeral session + `gtok_*` grant; enforces workspace concurrency & TTL caps; excluded from lean read-only turns. |
| `sandbox_sync_repo` | `read` *(or `external_write` if `allow_write=True`)* | Clones/checks out clean ticket branch via Git Proxy; no secrets returned. |
| `sandbox_exec` | `external_write` | Runs `argv` with timeout + output caps; returns fenced stdout/stderr + exit code; preserves `workspace_exec` policy-precedence rules. |
| `sandbox_read_artifacts` | `read` | Reads bounded, path-validated files from `/workspace`; text outputs fenced before returning to model. |
| `sandbox_destroy` | `internal_write` | Destroys container/pod idempotently and immediately revokes `gtok_*` grant. |

Fail-closed audit rows (`credential_audit_logs` / `audit_logs`) are written for every `git_proxy_fetch`, `git_proxy_push` (allowed or `403`-refused, recording `repo`, `ref`, `old_oid`, `new_oid`, `task_id`, `session_id`), `sandbox_create`, `sandbox_exec` (redacted `argv[0]` + exit code + duration), and `sandbox_destroy`.

---

## 6. Enterprise Install Alignment & Boundaries

This PRD is explicitly designed so regulated Enterprise installs adopt it without weakening any platform security invariant:

1. **No cluster token on API pods:** API pods never talk to the Kubernetes API server; pod lifecycle runs exclusively through the dedicated `k8s_sandbox_runner` service with a chart-defined namespace-scoped Role.
2. **Chart-fixed network rules & signed images:** Sandbox namespaces, `NetworkPolicy` manifests, and image-signature policies live in the install chart (never dynamically created by the orchestrator). Only signed images from the customer's registry may start.
3. **Internal Git Proxy path (no WAF collision):** In Enterprise installs, sandboxes talk to the Git Branch-Guard Proxy over an internal ClusterIP HTTPS service (never traversing the external WAF's body-size limits). Egress from the Git Proxy to GitHub.com or GitHub Enterprise Server leaves on port 443 only via explicit chart egress rules and `PRD-282` `OUTBOUND_PRIVATE_ALLOW` (`purpose="git_proxy"`).
4. **No `cli-host` dependency:** Server-side agents use `SandboxConnector` directly; `cli-host` remains `local`-only.
5. **No default package mirror assumed:** Air-gapped installs use pre-baked signed images by default; internal package mirrors are explicit opt-in chart values.
6. **No IAM policy budget surprises:** `k8s_sandbox_runner` requires zero new AWS IAM statements on the core bootstrap role. Any future `agentcore` driver is gated on Phase 2 proving its IAM footprint fits inside install policy headroom.
7. **Change governance preserved:** Sandboxes push ticket branches and open PRs/evidence only; protected-branch changes still land via approver-signed Executor grants in Enterprise.

---

## 7. Decisions (All Open for Sign-Off Before Wave 1)

| # | Decision | Decider | Proposed Recommendation | Rationale |
|---|---|---|---|---|
| **D1** | Git Branch-Guard Proxy deployment topology | **Gerard & Dave** | Mount as an ASGI route on the orchestrator for `local` (`127.0.0.1` loopback), and run the same ASGI app as a dedicated internal ClusterIP HTTPS service in `enterprise` (and `saas`). | Keeps local dev zero-config while isolating packfile memory/streaming and bypassing external WAF body limits in Enterprise. |
| **D2** | Branch-prefix convention & force-push semantics | **Dave** | Enforce `refs/heads/automatos/task-<id>-*`; allow force-push inside that exclusive ticket prefix; refuse all other refs, deletes (`allow_delete=False`), and tags (`allow_tags=False`) with HTTP `403`. | Eliminates stale-branch conflicts on retries while guaranteeing protected branches and other tickets cannot be touched. |
| **D3** | First sandbox driver per edition | **Gerard & Dave** | `docker_local` first on `local` (Wave 2); dedicated `k8s_sandbox_runner` as primary `enterprise` driver (Wave 3); cloud microVMs (`agentcore`, `azure_aca`) gated in Wave 4. | Unblocks local autonomous PDLC immediately, matches Enterprise cluster-first posture, and avoids building on unverified cloud runtimes. |
| **D4** | Enterprise `k8s_sandbox_runner` isolation boundary | **Gerard** | Separate pre-provisioned `automatos-sandboxes` namespace + dedicated runner Deployment with narrow Role (`pods`/`pods/exec` in that namespace only), `restricted` PodSecurity, signed customer-registry images, and chart-fixed egress. | Keeps API pods completely free of Kubernetes API tokens and preserves static chart NetworkPolicies. |
| **D5** | Dependency resolution under `proxy_only` egress | **Gerard & Dave** | Pre-baked signed base images (Python/Node/Go toolchains + lockfile cache) as default; optional operator-configured internal package mirror on port 443; never open internet egress in `enterprise`. | Makes air-gapped `pytest`/`vitest` fast and deterministic without opening arbitrary outbound HTTP. |
| **D6** | Cloud sandbox Phase 2 verification gate | **Gerard & Dave** | Require live Phase 2 pass (custom PDLC image running `git clone` → tests → branch push via TLS Git Proxy inside VPC/VNet + IAM policy budget sign-off) before writing any `agentcore` or `azure_aca` driver code. | Prevents building drivers against runtimes whose custom-image networking or IAM footprint is unproven. |
| **D7** | Plane 1 `mtls` and `aws_iam` auth drivers | **Gerard** | Add `mtls` (Fernet-encrypted cert/key/CA) and `aws_iam` (ambient workload-identity SigV4, zero static keys) under `core/credentials/drivers/` in Wave 3. | Reuses Plane 1 vault + fail-closed audit for internal sandbox-runner mTLS, mTLS Git hosts, and future AWS runtimes. |
| **D8** | PDLC approval & landing boundary | **Gerard** | Sandbox tools can push ticket branches and collect evidence; PR creation goes through `PRD-295` Policy Gate; protected-branch landing remains human-approved (`local`/`saas`) or Executor-granted (`enterprise`). | Guarantees an autonomous coding sandbox can never self-approve or bypass change control. |

---

## 8. Phased Waves & Stories (`PRD-296`)

### Wave 1 — Zero-Token Host-Side Git Branch-Guard Proxy (2 PRs)
- **S1.1 · `GitGrant` Store & Smart-HTTP Branch-Guard Proxy (M)**
  - **Files:** `orchestrator/core/models/sandbox_git_grants.py`, Alembic migration (single head), `orchestrator/services/workspace_move/table_map.py`, `orchestrator/services/git_proxy/{grants,pktline,proxy}.py`, `orchestrator/api/git_proxy.py`, `orchestrator/router_manifest.py`, tests.
  - **Acceptance:**
    - [ ] `GitGrant` stores hashed `gtok_*` tokens bound to `(workspace_id, task_id, session_id, credential_id, repo, allowed_branch_prefix)` with TTL and instant revocation; raw tokens are never logged or stored in plaintext.
    - [ ] `GET /info/refs` (`git-upload-pack` & `git-receive-pack`) and `POST /git-upload-pack` / `/git-receive-pack` work over `web_access.build_pinned_request(purpose="git_proxy")` using `PRD-295`'s `github_app` driver.
    - [ ] Pkt-line parser handles `gzip` safely (with size & ratio caps), permits pushes **only** to `refs/heads/<allowed_branch_prefix>*`, and returns HTTP `403` + fail-closed audit row before contacting GitHub for `main`, `master`, `release/*`, tags, deletes, other tickets' prefixes, or malformed pkt-lines.
    - [ ] Upstream push token requests `{"contents": "write"}` ONLY (never `workflows`); non-loopback `http://` proxy URLs are refused at startup and grant issuance.
- **S1.2 · Live End-to-End Proxy Verification & Optional `cli-host` Proxy Mode (S)**
  - **Files:** `orchestrator/tests/test_prd296_w1_git_proxy.py`, optional `services/cli-host/automatos_cli_host/dev_box.py` hook to use `gtok_*` proxy URL instead of static `GH_TOKEN` when configured.
  - **Acceptance:**
    - [ ] End-to-end test against a local bare Git remote / mock GitHub HTTP backend proves `git clone` → commit → `git push origin HEAD:automatos/task-42-fix` succeeds, `git push origin HEAD:main` fails with HTTP `403`, and zero real GitHub tokens appear in sandbox env or git config.

### Wave 2 — `SandboxConnector` Protocol + `docker_local` Driver + Reaper (2 PRs)
- **S2.1 · `SandboxConnector` Protocol, `sandbox_sessions` Ledger, Reaper & Policy-Gated Agent Tools (M)**
  - **Files:** `orchestrator/core/editions.py`, `orchestrator/core/edition_start_up.py`, `orchestrator/core/models/sandbox_sessions.py`, Alembic migration, `orchestrator/services/workspace_move/table_map.py`, `orchestrator/services/sandbox/{protocol,manager,reaper}.py`, `orchestrator/modules/tools/sandbox_tools.py`, `orchestrator/modules/tools/discovery/action_registry.py`, tests.
  - **Acceptance:**
    - [ ] `EditionCapabilities` gates `allows_coding_sandboxes` and `allowed_sandbox_drivers` (zero raw edition checks); `sandbox_sessions` is classified `not_moved`.
    - [ ] `PRD-276` reaper destroys expired/orphaned sessions and revokes their `gtok_*` grants idempotently.
    - [ ] Agent tools (`sandbox_create`, `sandbox_sync_repo`, `sandbox_exec`, `sandbox_read_artifacts`, `sandbox_destroy`) enforce `argv`-only exec, path-traversal guards, byte caps, Policy Gate checks, fail-closed audit logging, and `fence_external_tool_output()`; lean read-only turns receive zero sandbox write/exec tools.
- **S2.2 · `docker_local` Driver & Local PDLC Verification (M)**
  - **Files:** `orchestrator/services/sandbox/drivers/docker_local.py`, `orchestrator/tests/test_prd296_w2_docker_local.py`.
  - **Acceptance:**
    - [ ] Refuses to run unless `allowed_sandbox_drivers` includes `"docker_local"`; launches containers with `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--read-only`, PID/CPU/memory limits, non-root user, and isolated `proxy_only` network (never `--network=host` or Docker socket mount).
    - [ ] Full local PDLC smoke test: issue → `sandbox_create` → `sandbox_sync_repo` → `sandbox_exec(["pytest"])` → ticket-branch push via Git Proxy → PR opened via `PRD-295` `github_pdlc_v2` → `sandbox_destroy` (verifying container removed and `gtok_*` revoked).

### Wave 3 — Enterprise `k8s_sandbox_runner` & Plane 1 `mtls`/`aws_iam` Drivers (3 PRs)
- **S3.1 · Plane 1 `mtls` & `aws_iam` (Workload-Identity SigV4) Auth Drivers (M)**
  - **Files:** `orchestrator/core/credentials/types.py`, `orchestrator/core/credentials/drivers/{mtls,aws_iam}.py`, tests.
  - **Acceptance:**
    - [ ] `mtls` stores encrypted cert/key/CA bundle with redacted API responses and pinned TLS context; `aws_iam` signs SigV4 using ambient workload identity with explicit service/region allowlist and zero static AWS keys; both enforce fail-closed audit logging.
- **S3.2 · Dedicated `k8s_sandbox_runner` Service & Core Client Driver (L)**
  - **Files:** `services/sandbox-runner/` (standalone hardened service + Dockerfile), `orchestrator/services/sandbox/drivers/k8s_runner_client.py`, tests.
  - **Acceptance:**
    - [ ] Core API pods require zero Kubernetes API tokens; all pod creation/exec/artifact reads/destruction go through `k8s_sandbox_runner` over authenticated internal HTTPS/mTLS.
    - [ ] Runner enforces `restricted` PodSecurity, fixed target namespace, signed customer-registry image allowlist, resource quotas, and `proxy_only` egress to internal Git Proxy ClusterIP:443 (plus optional configured package mirror).
- **S3.3 · Enterprise Staging Verification & Runbook (S)**
  - **Acceptance:**
    - [ ] Staging verification confirms an air-gapped Enterprise sandbox pod runs tests, pushes a ticket branch through the internal Git Proxy, fails `HEAD:main` with HTTP `403`, and hands off cleanly to PR/Executor review with zero cluster tokens in the API pod or sandbox.

### Wave 4 — Cloud Managed MicroVMs (Gated on Phase 2 Verification)
- **S4.0 · Phase 2 Custom-Image & IAM-Budget Verification Gate (Spike — Prerequisite)**
  - **Acceptance:**
    - [ ] Custom PDLC container image (`git` + `python`/`node` + test runner) runs end-to-end inside VPC/VNet (`AWS Bedrock AgentCore Runtime` and/or `Azure ACA Dynamic Sessions CustomContainer`) against the TLS Git Branch-Guard Proxy with zero tokens inside the sandbox.
    - [ ] Documented IAM permission delta fits cleanly inside install policy headroom (sign-off by Gerard).
- **S4.1 · Verified Cloud Driver Implementation & SaaS MicroVM Selection (M–L)**
  - Implemented only for runtime(s) passing `S4.0`.

---

## 9. Security Model & Risks

| Threat / Risk | Mitigation |
|---|---|
| Malicious code or dependency inside sandbox steals GitHub credentials | Zero real GitHub tokens or PEMs ever enter the sandbox; only an opaque, short-lived, single-repo, branch-scoped `gtok_*` token is provided over TLS (§5.1). |
| Sandbox pushes directly to `main`, deletes branches, or tags a release | Smart-HTTP pkt-line inspector parses every ref-update before contacting GitHub and returns HTTP `403` + fail-closed audit row for any ref outside `refs/heads/automatos/task-<id>-*`, deletes, or tags (§5.1.C). |
| Sandbox modifies `.github/workflows/` to exfiltrate CI secrets | Upstream GitHub App token is minted with `{"contents": "write"}` ONLY — never `workflows: write` — and `github_app.py` revokes any token unexpectedly granted `workflows`. |
| Sandbox-pushed branch triggers existing CI workflow that exposes deploy secrets | Operator requirement (§5.1.C): repositories adopting automated PDLC must gate secret-bearing CI jobs behind protected environments / manual approvals on `automatos/*` branches. |
| Gzip bomb or oversized packfile DoS against Git Branch-Guard Proxy | Strict streaming decompression cap, max pkt-line header size (64 KB), max packfile size (50 MB default), request timeout, and isolated proxy deployment in Enterprise (§5.1.B). |
| Container escape, host network/socket access, or resource exhaustion | `docker_local` enforces `--cap-drop=ALL`, `--no-new-privileges`, `--read-only`, PID/CPU/RAM limits, non-root UID, and `proxy_only` bridge network (refused in `saas`/`enterprise`); Enterprise `k8s_sandbox_runner` enforces `restricted` PodSecurity, fixed namespace, and signed customer-registry images (§5.3). |
| API pod compromise escalates to cluster pod creation | Enterprise API pods hold zero Kubernetes API tokens; pod orchestration is isolated behind `k8s_sandbox_runner` with namespace-scoped RBAC (§6). |
| Crashed/abandoned tasks leak containers, pods, or active `gtok_*` tokens | Postgres `sandbox_sessions` ledger + `PRD-276` periodic reaper destroys expired/orphaned sandboxes and revokes `gtok_*` grants automatically (§5.2). |
| Indirect prompt injection via repository files, compiler errors, or test output | `sandbox_exec` and `sandbox_read_artifacts` enforce size caps and wrap all text returned to agents with `PRD-295`'s `fence_external_tool_output()` (§5.2). |

---

## 10. Open Questions & Verify at Build

1. **GitLab / Bitbucket support (`[?]`):** Wave 1 targets GitHub.com and GitHub Enterprise Server via `PRD-295`'s `github_app` driver. Supporting self-hosted GitLab over Smart-HTTP requires only an adapter mapping `GitGrant` to a scoped GitLab project/OAuth token — confirm whether GitLab is Wave 1.5 or post-Wave 3.
2. **SaaS managed microVM runtime (`[?]`):** Confirm preferred SaaS sandbox backend (e.g., `k8s_sandbox_runner` with gVisor/Kata vs cloud microVM pool from Wave 4) before enabling `allows_coding_sandboxes` on `saas`.
3. **Interactive build-log streaming in UI (`[?]`):** Wave 2 returns bounded `ExecResult` to the agent turn and audit trail; streaming live sandbox logs into the ticket/room UI can follow cleanly once the core `SandboxConnector` contract stabilizes.
4. **Verify at build:**
   - Live Smart-HTTP `git-receive-pack` pkt-line parsing with both uncompressed and `Content-Encoding: gzip` push bodies, multi-ref pushes (rejecting entire push if ANY ref is outside prefix), and shallow clones (`--depth 1`).
   - Confirm `git push --force` succeeds inside `automatos/task-<id>-*` and fails with HTTP `403` on `main`, `master`, `refs/tags/*`, and `automatos/task-<other>-*`.
   - Confirm `sandbox_sessions` and `sandbox_git_grants` are registered in `table_map.py` (`not_moved`) and pass single-head Alembic checks (`alembic upgrade head` from zero).
   - Confirm `docker_local` cannot reach `169.254.169.254`, host loopback services other than the Git Proxy, or public internet under `proxy_only`.
