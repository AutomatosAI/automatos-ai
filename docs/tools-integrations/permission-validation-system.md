# Permission & Validation System

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [docs/PRDS/136-LLM-CONTEXT-BUDGET-SETTINGS.md](docs/PRDS/136-LLM-CONTEXT-BUDGET-SETTINGS.md)
- [frontend/components/settings/sections/api-keys/api-keys-section.tsx](frontend/components/settings/sections/api-keys/api-keys-section.tsx)
- [frontend/components/settings/sections/models/install-cards.tsx](frontend/components/settings/sections/models/install-cards.tsx)
- [frontend/components/settings/sections/models/tier-card.tsx](frontend/components/settings/sections/models/tier-card.tsx)
- [frontend/components/widgets/CodeWidget/index.tsx](frontend/components/widgets/CodeWidget/index.tsx)
- [frontend/components/widgets/DataWidget/index.tsx](frontend/components/widgets/DataWidget/index.tsx)
- [frontend/components/widgets/ImageWidget/index.tsx](frontend/components/widgets/ImageWidget/index.tsx)
- [frontend/components/widgets/WidgetBase.tsx](frontend/components/widgets/WidgetBase.tsx)
- [frontend/components/widgets/WidgetWrapper.tsx](frontend/components/widgets/WidgetWrapper.tsx)
- [frontend/components/widgets/__tests__/registration-manifest.test.ts](frontend/components/widgets/__tests__/registration-manifest.test.ts)
- [frontend/components/widgets/registry.ts](frontend/components/widgets/registry.ts)
- [frontend/stores/index.ts](frontend/stores/index.ts)
- [frontend/stores/workspace-store.ts](frontend/stores/workspace-store.ts)
- [orchestrator/alembic/versions/f156_harness_task_ledger.py](orchestrator/alembic/versions/f156_harness_task_ledger.py)
- [orchestrator/alembic/versions/prd136_collapse_llm_tiers.py](orchestrator/alembic/versions/prd136_collapse_llm_tiers.py)
- [orchestrator/alembic/versions/prd181_s2_approval_grants.py](orchestrator/alembic/versions/prd181_s2_approval_grants.py)
- [orchestrator/alembic/versions/prd185_s1b_toollog_user_nullable.py](orchestrator/alembic/versions/prd185_s1b_toollog_user_nullable.py)
- [orchestrator/api/approval_grants.py](orchestrator/api/approval_grants.py)
- [orchestrator/core/models/approval_grants.py](orchestrator/core/models/approval_grants.py)
- [orchestrator/core/models/workspaces.py](orchestrator/core/models/workspaces.py)
- [orchestrator/core/seeds/utterances/notifications.yaml](orchestrator/core/seeds/utterances/notifications.yaml)
- [orchestrator/core/services/approval_grants.py](orchestrator/core/services/approval_grants.py)
- [orchestrator/modules/tools/discovery/workspace_actions.py](orchestrator/modules/tools/discovery/workspace_actions.py)
- [orchestrator/modules/tools/execution/exec_file_ops.py](orchestrator/modules/tools/execution/exec_file_ops.py)
- [orchestrator/modules/tools/execution/exec_workspace.py](orchestrator/modules/tools/execution/exec_workspace.py)
- [orchestrator/modules/tools/execution/telemetry.py](orchestrator/modules/tools/execution/telemetry.py)
- [orchestrator/modules/tools/execution/tool_grants.py](orchestrator/modules/tools/execution/tool_grants.py)
- [orchestrator/services/board_approval.py](orchestrator/services/board_approval.py)
- [orchestrator/services/budget_ceiling.py](orchestrator/services/budget_ceiling.py)
- [orchestrator/tests/test_board_run_file_is_its_cards_deliverable.py](orchestrator/tests/test_board_run_file_is_its_cards_deliverable.py)
- [orchestrator/tests/test_f179a_only_an_image_is_made_public.py](orchestrator/tests/test_f179a_only_an_image_is_made_public.py)
- [orchestrator/tests/test_f179b_one_approval_is_one_publish.py](orchestrator/tests/test_f179b_one_approval_is_one_publish.py)
- [orchestrator/tests/test_f179b_publishing_an_image_asks_first.py](orchestrator/tests/test_f179b_publishing_an_image_asks_first.py)
- [orchestrator/tests/test_f193_a_destructive_yes_that_did_nothing_is_given_back.py](orchestrator/tests/test_f193_a_destructive_yes_that_did_nothing_is_given_back.py)
- [orchestrator/tests/test_f193_two_approvals_at_once_resume_once.py](orchestrator/tests/test_f193_two_approvals_at_once_resume_once.py)
- [orchestrator/tests/test_grant_approve_commit_ordering.py](orchestrator/tests/test_grant_approve_commit_ordering.py)
- [orchestrator/tests/test_human_directed_gate.py](orchestrator/tests/test_human_directed_gate.py)
- [orchestrator/tests/test_p2w0_telemetry_user_id.py](orchestrator/tests/test_p2w0_telemetry_user_id.py)
- [orchestrator/tests/test_p2w2_grant_mutation_admin_gate.py](orchestrator/tests/test_p2w2_grant_mutation_admin_gate.py)
- [orchestrator/tests/test_p2w2_grant_resume.py](orchestrator/tests/test_p2w2_grant_resume.py)
- [orchestrator/tests/test_p2w2_tool_grant_consume.py](orchestrator/tests/test_p2w2_tool_grant_consume.py)
- [orchestrator/tests/test_p2w2_tool_grant_issue.py](orchestrator/tests/test_p2w2_tool_grant_issue.py)
- [orchestrator/tests/test_prd139_telemetry.py](orchestrator/tests/test_prd139_telemetry.py)
- [orchestrator/tests/test_prd143_full_surface_positive.py](orchestrator/tests/test_prd143_full_surface_positive.py)
- [orchestrator/tests/test_prd143_selection_metric.py](orchestrator/tests/test_prd143_selection_metric.py)
- [orchestrator/tests/test_prd177_composio_telemetry.py](orchestrator/tests/test_prd177_composio_telemetry.py)
- [orchestrator/tests/test_telemetry_session_ownership.py](orchestrator/tests/test_telemetry_session_ownership.py)

</details>



## Purpose & Scope

This page describes the permission and validation mechanisms evidenced in the supplied code: hierarchy checks at the platform-action boundary, permission levels on registered workspace tools, durable approval grants for tool calls, workspace approval review, and best-effort tool-execution telemetry. The supplied excerpts do not include the full hierarchy implementation or a policy-plane mode implementation, so those internals are not inferred here. [orchestrator/tests/test_prd143_full_surface_positive.py:126-161](), [orchestrator/modules/tools/discovery/workspace_actions.py:15-45](), [orchestrator/modules/tools/execution/tool_grants.py:1-29](), [orchestrator/api/approval_grants.py:1-15]()

Sources: [orchestrator/tests/test_prd143_full_surface_positive.py:126-161](), [orchestrator/modules/tools/discovery/workspace_actions.py:15-45](), [orchestrator/modules/tools/execution/tool_grants.py:1-29](), [orchestrator/api/approval_grants.py:1-15]()

---

## 1. Hierarchy Permissions

The available positive-path test shows `PlatformActionExecutor.execute` consulting `can_actor_modify` for a destructive `platform_delete_agent` action. The test supplies an actor agent ID, `TARGET_AGENT`, the target agent ID, `change_type="delete"`, and `source="platform_tool"`; it verifies that the hierarchy gate is called even when full autonomy allows the action to proceed. [orchestrator/tests/test_prd143_full_surface_positive.py:126-161]()

The supplied test also documents the intended distinction between autonomy and authorization: the full-autonomy case still consults the hierarchy gate, while the same destructive action is expected to require confirmation at standard autonomy. The provided excerpt does not include the implementation of `can_actor_modify`, so it does not establish the complete hierarchy algorithm or its denial cases. [orchestrator/tests/test_prd143_full_surface_positive.py:1-16](), [orchestrator/tests/test_prd143_full_surface_positive.py:126-161]()

Sources: [orchestrator/tests/test_prd143_full_surface_positive.py:1-16](), [orchestrator/tests/test_prd143_full_surface_positive.py:126-161]()

### Natural-language request to hierarchy gate

A request to delete an agent becomes a registered platform action, then reaches `PlatformActionExecutor.execute`; the tested call consults `can_actor_modify` with the actor and target information before the handler executes. [orchestrator/tests/test_prd143_full_surface_positive.py:68-76](), [orchestrator/tests/test_prd143_full_surface_positive.py:126-161]()

**Diagram: `platform_delete_agent` request through the hierarchy gate**

```mermaid
flowchart LR
    subgraph NaturalLanguageSpace["Natural Language Space"]
        Prompt["Request to delete an agent"]
        ToolCall["platform_delete_agent"]
    end
    subgraph CodeEntitySpace["Code Entity Space"]
        Registry["register_all_actions"]
        Executor["PlatformActionExecutor.execute"]
        Gate["can_actor_modify"]
        Target["TARGET_AGENT and target_id"]
        Handler["Registered action handler"]
    end
    Prompt --> ToolCall
    ToolCall --> Registry
    Registry --> Executor
    Executor --> Gate
    Gate --> Target
    Gate --> Handler
```

Sources: [orchestrator/tests/test_prd143_full_surface_positive.py:68-76](), [orchestrator/tests/test_prd143_full_surface_positive.py:126-161]()

---

## 2. Capability Filters & Action Execution

Workspace capabilities are registered as `ActionDefinition` objects through `register_workspace_actions`. The shown definitions assign `permission_level="read"` to `workspace_read_file`, `workspace_list_dir`, and `workspace_grep`, and `permission_level="write"` to `workspace_write_file`. These definitions also include schemas, descriptions, tags, examples, and promotion metadata. [orchestrator/modules/tools/discovery/workspace_actions.py:15-161]()

| Action | Declared permission level | Parameters shown |
|---|---|---|
| `workspace_read_file` | `read` | `path` |
| `workspace_write_file` | `write` | `path`, `content` |
| `workspace_list_dir` | `read` | Optional `path` |
| `workspace_grep` | `read` | `pattern`, optional `path`, `include`, and `max_results` |
| `workspace_exec` | `destructive` | `command`, optional `path`, `timeout_seconds`, `env` |

Sources: [orchestrator/modules/tools/discovery/workspace_actions.py:15-161](), [orchestrator/modules/tools/discovery/workspace_actions.py:163-175]()

`exec_file_ops.execute_file_op` maps legacy file-operation names to registered `workspace_*` actions and delegates each operation to `exec_workspace.execute_gated_workspace_action`. It resolves the workspace ID from the argument or executor state, forwards the caller context and trace ID, and returns an error for unknown operations. [orchestrator/modules/tools/execution/exec_file_ops.py:34-50](), [orchestrator/modules/tools/execution/exec_file_ops.py:58-124]()

The workspace action registry excerpt does not show all registered actions or the complete gating implementation. The separate publishing test states that `workspace_get_public_url` is a write requiring confirmation and that the hierarchy audit counts workspace tools; those statements are test assertions, not a complete description of the gate implementation. [orchestrator/tests/test_f179b_publishing_an_image_asks_first.py:30-50]()

Sources: [orchestrator/modules/tools/execution/exec_file_ops.py:34-50](), [orchestrator/modules/tools/execution/exec_file_ops.py:58-124](), [orchestrator/tests/test_f179b_publishing_an_image_asks_first.py:30-50]()

### Workspace action mapping: natural language to code entities

**Diagram: file-operation names mapped to workspace action executors**

```mermaid
flowchart LR
    subgraph NaturalLanguageSpace["Natural Language Space"]
        Read["Read a file"]
        Write["Write a file"]
        List["List a directory"]
        Delete["Delete a file"]
        Execute["Execute command"]
    end
    subgraph CodeEntitySpace["Code Entity Space"]
        FileOps["execute_file_op"]
        ReadAction["workspace_read_file"]
        WriteAction["workspace_write_file"]
        ListAction["workspace_list_dir"]
        ExecAction["workspace_exec"]
        Gated["execute_gated_workspace_action"]
    end
    Read --> FileOps --> ReadAction --> Gated
    Write --> FileOps --> WriteAction --> Gated
    List --> FileOps --> ListAction --> Gated
    Delete --> FileOps --> ExecAction --> Gated
    Execute --> FileOps --> ExecAction --> Gated
```

Sources: [orchestrator/modules/tools/execution/exec_file_ops.py:34-46](), [orchestrator/modules/tools/execution/exec_file_ops.py:58-118]()

---

## 3. Tool Call Approval Grants

`tool_grants.py` provides a shared seam between a confirmation request and the approval-grant system. Its documented contract is to issue or reuse a pending grant for the call, attach grant and risk information to the ask response, and resolve an authorizing grant before allowing a retried call to pass the confirmation gate. The module is fail-safe: errors on the issue or consult side preserve the ask rather than raising into the executor or allowing execution. [orchestrator/modules/tools/execution/tool_grants.py:1-29]()

### Canonical parameters and deterministic subjects

`canonical_params` accepts dictionaries and removes keys whose names begin with `_`, excluding server-injected plumbing from the call identity. `params_hash` serializes the canonical parameters with sorted JSON keys and hashes the result with SHA-256. `tool_call_subject_id` combines the workspace ID, action name, and parameter hash into a deterministic subject ID with an action-name prefix. [orchestrator/modules/tools/execution/tool_grants.py:66-100]()

| Function | Role |
|---|---|
| `canonical_params` | Removes underscore-prefixed keys from dictionary parameters. |
| `params_hash` | Produces a stable SHA-256 hash of canonical parameters. |
| `tool_call_subject_id` | Derives the subject key from workspace, action, and parameter hash. |
| `_risk_class_for` | Calls `classify_action`; on classifier failure, falls back to `destructive` for destructive permission levels and otherwise `internal_write`. |
| `_lane_for` | Labels calls as `chat`, `board`, or `agent` from caller context. |

Sources: [orchestrator/modules/tools/execution/tool_grants.py:66-125]()

`issue_tool_grant` creates or reuses a pending `tool_call` grant for an exact call. It receives workspace, action, parameters, permission level, caller context, and presentation details; its documented contract is to return the grant or `None` on failure, without raising. [orchestrator/modules/tools/execution/tool_grants.py:132-151]()

The module documents the consumption rule: a grant must be `GRANTED`, unexpired, and match the parameters hash. Destructive grants are single-use and retired on use; write-class grants use a TTL window. The implementation details of `consume_tool_grant` are not included in the supplied excerpt. [orchestrator/modules/tools/execution/tool_grants.py:14-19]()

The grant service stages grants as `PENDING`, assigns an expiry, adds the grant to the caller-owned database session, and flushes without committing. `find_active_grant` searches for granted rows scoped by workspace, subject type, and subject ID, then checks whether a grant is authorizing at read time. [orchestrator/core/services/approval_grants.py:43-99](), [orchestrator/core/services/approval_grants.py:134-165]()

**Diagram: deterministic tool-call approval flow**

```mermaid
flowchart LR
    subgraph NaturalLanguageSpace["Natural Language Space"]
        Attempt["Attempt restricted tool call"]
        Ask["Confirmation ask"]
        Human["Human approval"]
        Retry["Retry same tool call"]
    end
    subgraph CodeEntitySpace["Code Entity Space"]
        Executor["PlatformActionExecutor.execute"]
        Canonical["canonical_params"]
        Hash["params_hash"]
        Subject["tool_call_subject_id"]
        Issue["issue_tool_grant"]
        Model["ApprovalGrant"]
        Consume["consume_tool_grant"]
    end
    Attempt --> Executor
    Executor --> Canonical --> Hash --> Subject
    Subject --> Issue --> Model
    Issue --> Ask --> Human
    Human --> Model
    Retry --> Executor
    Executor --> Consume
    Consume --> Canonical
    Consume --> Model
```

Sources: [orchestrator/modules/tools/execution/tool_grants.py:1-29](), [orchestrator/modules/tools/execution/tool_grants.py:66-100](), [orchestrator/modules/tools/execution/tool_grants.py:132-151](), [orchestrator/core/services/approval_grants.py:43-99]()

---

## 4. Policy Plane Modes & Approval Grants API

`AUTOMATOS_POLICY_PLANE` sets the policy plane's stage. The order below is the rollout order, and each stage can be turned back to the one before it. [orchestrator/modules/policy/flag.py]()

| Stage | What it does |
|---|---|
| `off` (the default) | Nothing is judged. Each router's own gates apply, and what a tool did is still recorded. |
| `shadow` | Every tool call is judged and the verdict is recorded in the audit log. Nothing is blocked, asked about, limited or widened: a call answers as it does with the plane off. `python -m scripts.policy_shadow_report` reads what it recorded. |
| `destructive` | Verdicts are enforced for the high-risk classes: destructive, external side effect and publish. The rest are recorded only. |
| `on` | Every verdict is enforced. |

While the plane enforces (`destructive` and `on`), the limit on requests a minute from one address also applies where nobody set one on **Settings → Limits**, and a workspace's "agents inherit admin" policy takes effect. [orchestrator/core/auth/request_limits.py](), [orchestrator/modules/tools/discovery/platform_executor.py]()

**An enforced ask runs on a person's yes.** When the gate answers "ask" for a call it would block, `policy_asks.settled` decides what happens [orchestrator/modules/tools/execution/policy_asks.py]():

*   A platform action that requires confirmation, or that waits for a person on a server key's turn, goes on to its own confirmation gate, which asks for it. Nobody is asked twice.
*   A call that no card could show exactly is refused, and nobody is asked: a connected app's action under a name the catalogue does not hold (the executor may run another action for it), or an argument whose name starts with an underscore. The answer says what to change.
*   A call a person already approved, with exactly these parameters, runs. The yes covers one run, and a run that did nothing gives it back. A command's yes is never given back, because a command that failed may have changed something. A write inside Automatos keeps its yes until it expires.
*   Any other call raises one approval card. The click runs the call again, as the same agent.

This is the same for connected apps, MCP servers and partner packs. An MCP or partner tool that requires confirmation is refused, with no card, while the plane does not enforce for its class. [orchestrator/modules/tools/mcp_out/runner.py](), [orchestrator/modules/tools/partner/runner.py]()

**A connected app's read is a read.** A Composio action has no permission level of its own, so it counts as an external side effect unless it only reads. That is decided by the rule dashboards use, from the action's name and the provider's marks in the action cache; an action the cache does not hold under exactly that name never counts as a read. [orchestrator/modules/tools/execution/composio_reads.py](), [orchestrator/services/dashboards/feeds/read_rule.py]()

A grant's risk class comes from `_risk_class_for`, which delegates to `modules.policy.policy_document.classify_action` and applies a conservative fallback if classification fails. [orchestrator/modules/tools/execution/tool_grants.py]()

### Grant lifecycle

The approval-grant service documents the authorization semantics: a grant authorizes its subject only while its status is `GRANTED` and its `expires_at` has not passed. A `PENDING` grant blocks; `REVOKED`, `EXPIRED`, and `DENIED` grants do not authorize. Expiry is evaluated when reading the grant, so authorization does not depend on a background expiry sweep. [orchestrator/core/services/approval_grants.py:7-11]()

`create_grant` stages a pending row with workspace, subject type and ID, optional tool and risk information, request and expiry timestamps, and optional details. The service leaves transaction ownership with its caller. [orchestrator/core/services/approval_grants.py:43-99]()

### Workspace review API

The approval-grant router is mounted at `/api/v1/approval-grants`. Its list route requires `require_workspace_question_reader`, which lets any workspace role list questions (`kind=question`); any other list, including one with no `kind`, also calls `require_workspace_answerer` (owner, admin, or editor). It scopes results to `ctx.workspace_id`, optionally filters by status and kind, orders newest first, and limits the result set to 200. The list response enriches grants with oversight information and owner data; question-kind grants can include cascade details for board-task subjects. [orchestrator/api/approval_grants.py:42-56](), [orchestrator/api/approval_grants.py:59-73](), [orchestrator/api/approval_grants.py:108-131]()

The API module’s documentation distinguishes answering from revoking: workspace owners, admins, and editors grant or deny approvals; questions are answered or dismissed by owners, admins, editors, and members, while viewers only read them; only owners and admins may revoke a live grant. Grant, deny, and answer use `require_grant_answerer`, which picks the rule by the grant's kind in the caller's workspace; an id the workspace doesn't hold falls under the approvals rule, so a member or viewer gets 403, not 404. A question card answered as an approval (a held command, a session's plan, a brand kit proposal, or a question on any subject but a ticket or a step) also uses the approvals rule, and its list payload carries `answered_by_approvers: true`. It also states that state changes are audited as governance actions with the human approver as actor. [orchestrator/api/approval_grants.py:8-16](), [orchestrator/core/auth/workspace_admin.py:192-220]()

`grant_with_oversight` attaches the risk-based oversight mapping to the grant payload using `oversight_for_risk`. This keeps the rationale in the server response rather than requiring the client to invent it. [orchestrator/api/approval_grants.py:45-56]()

Sources: [orchestrator/modules/tools/execution/tool_grants.py:102-110](), [orchestrator/core/services/approval_grants.py:7-11](), [orchestrator/core/services/approval_grants.py:43-99](), [orchestrator/api/approval_grants.py:8-14](), [orchestrator/api/approval_grants.py:42-56](), [orchestrator/api/approval_grants.py:59-73](), [orchestrator/api/approval_grants.py:108-131]()

---

## 5. Bypass, Approval, and Audit Boundaries

The supplied tests distinguish an approval ask from a denial. A confirmation-required action can create a pending `ApprovalGrant` scoped to `tool_call`; the returned ask carries grant and risk/oversight fields. The tests also state that a failure to create the grant must still return the ask, and that a denial is not itself an ask and must not create a grant. [orchestrator/tests/test_p2w2_tool_grant_issue.py:1-20]()

The hierarchy positive-path test demonstrates that full autonomy is not equivalent to skipping the hierarchy check: the tested destructive action executes while `can_actor_modify` is still consulted. The test also identifies an autonomy change as affecting the next call, rather than relying on a cached decision. [orchestrator/tests/test_prd143_full_surface_positive.py:1-18](), [orchestrator/tests/test_prd143_full_surface_positive.py:126-161]()

The `_human_directed_admin` function in `platform_executor.py` determines if a tool call should bypass confirmation. This occurs if the call is from an interactive chat lane (indicated by `conversation_id`) and the driving user is an owner or admin of the workspace. Agent-lane calls (heartbeat, cadence, board, mission) never skip confirmation via this mechanism. Errors in role resolution or missing/invalid principals also cause a fail-closed behavior, meaning the ask stands. [orchestrator/tests/test_human_directed_gate.py:53-89]()

For approval mutations, `_audit` records a governance action through `AuditService`, including workspace, actor, action, resource type and ID, subject metadata, status, and actor reference. Audit exceptions are caught and logged as warnings. [orchestrator/api/approval_grants.py:76-105]()

Sources: [orchestrator/tests/test_p2w2_tool_grant_issue.py:1-20](), [orchestrator/tests/test_prd143_full_surface_positive.py:1-18](), [orchestrator/tests/test_prd143_full_surface_positive.py:126-161](), [orchestrator/api/approval_grants.py:76-105](), [orchestrator/tests/test_human_directed_gate.py:53-89]()

---

## 6. Universal Tool Execution Telemetry

`write_telemetry` is the telemetry writer for tool calls. Its module documentation says it records executions from platform, workspace, Composio, and MCP dispatch paths to `tool_execution_logs`, and that telemetry failure must not fail the tool call. [orchestrator/modules/tools/execution/telemetry.py:1-7]()

### Action naming and privacy

`resolve_action_name` preserves ordinary tool names. For `composio_execute`, it reads the action identifier from `parameters["action"]` or `parameters["action_name"]`, then normalizes it to uppercase. The function documents that it reads the action identifier, not secret parameter values. [orchestrator/modules/tools/execution/telemetry.py:22-47]()

### Isolated, best-effort writes

`write_telemetry` is designed for fire-and-forget use and runs through `awaitable_off_loop`. It opens and owns its database session, adds a log entry, commits on success, catches failures and rolls back, and closes the session. This prevents the telemetry writer from managing a caller’s live transaction. [orchestrator/modules/tools/execution/telemetry.py:104-167]()

The telemetry status vocabulary includes `success`, `error`, and `asked`; `asked` represents a call that requested owner confirmation but did not execute or fail. The writer also resolves string caller user IDs to the integer ID expected by the log column, using a bounded cache for Clerk IDs. [orchestrator/modules/tools/execution/telemetry.py:49-76](), [orchestrator/modules/tools/execution/telemetry.py:54-65]()

Sources: [orchestrator/modules/tools/execution/telemetry.py:1-7](), [orchestrator/modules/tools/execution/telemetry.py:22-47](), [orchestrator/modules/tools/execution/telemetry.py:49-76](), [orchestrator/modules/tools/execution/telemetry.py:104-167]()

### Tool execution to telemetry entities

**Diagram: action resolution and best-effort telemetry write**

```mermaid
flowchart LR
    subgraph NaturalLanguageSpace["Natural Language Space"]
        Request["Tool request"]
        Result["Execution result or confirmation ask"]
    end
    subgraph CodeEntitySpace["Code Entity Space"]
        Tool["tool_name and parameters"]
        Resolve["resolve_action_name"]
        Writer["write_telemetry"]
        Entry["_log_entry"]
        Table["tool_execution_logs"]
    end
    Request --> Tool
    Tool --> Resolve
    Resolve --> Writer
    Result --> Writer
    Writer --> Entry --> Table
```

Sources: [orchestrator/modules/tools/execution/telemetry.py:22-47](), [orchestrator/modules/tools/execution/telemetry.py:104-151]()

---