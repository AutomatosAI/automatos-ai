# PRD-313: An audit trail a data protection officer can sign off

**Status:** Ready for review, 22 Dec 2026. Nothing is built. The decisions in §9 are Dave's, given on 22 Dec 2026. One check is open: a DPO confirms D1 before Wave 2 ships.
**Owner:** Dave Arthur · **Reviewer:** Gerard Kavanagh
**Grounded on:** `automatos-ai` `main @ f77cc2ee7`, read on 22 Dec 2026.
**Labels:** **[T]** read in code at `f77cc2ee7`; **[M]** measured by a script on that commit (method in §10); **[S]** tried on a throwaway PostgreSQL 16 on 22 Dec 2026; **[U]** unverified.
**Product link:** `IDEA-042`; personas `PER-08` (data protection officer), `PER-07` (security).
**Builds on:** PRD-181 (policy verdict rows), PRD-192 (the policy dial), PRD-196 (Governance tab, retention), PRD-277 (sign-in rows), PRD-288 (module records), PRD-309 D8 (credential log kept and scrubbed on erasure).
**Type:** Extension. The table, writer, Governance tab and retention sweep all exist.

---

## 1. The need

A data protection officer (DPO) or security lead asks four things of an audit trail before they let staff or customer data near an agent:

1. **Is everything in it?** Who changed what, including what agents did.
2. **Can I trust it?** Would I know if someone altered it?
3. **Can I use it?** Search it, export it, send it to our own monitoring.
4. **Does it respect the law?** Kept long enough, not too long, held during a dispute, and compatible with a person's right to erasure.

Core has a real audit log. It answers each question only in part.

## 2. What exists today

### What works

- `audit_logs` records people, agents, modules and the system, with action, resource and details. A row with no human actor is allowed on purpose. **[T]** (`core/workspaces/audit.py`)
- Sign-ins, refusals, step-up checks, role and member changes, approvals, rooms, dashboards, module records and module package changes write to it. **[T]**
- A module record's row is in the same transaction as the write, so an unrecorded write cannot happen. **[T]** (`services/module_host/records/audit.py`)
- Workspace admins can read and filter it. Rows are kept for 365 days by default, and never under 180. **[T]** (`api/governance.py`, `services/audit_retention.py`)

### What does not

| # | Gap | Evidence |
| --- | --- | --- |
| **G1** | **Most changes made through the API are not recorded.** Of 600 handlers that take POST, PUT, PATCH or DELETE, a call path to an `audit_logs` write was found for 111. Some of the rest change nothing (a search, a test), so this is a work list, not a coverage score | **[M]** |
| **G2** | **Everyday edits are among them.** A person creating, changing or deleting an agent or a Playbook, or deleting a document, leaves no row | **[T] [M]** |
| **G3** | **Tool decisions are not recorded by default.** The verdict row is written only when `AUTOMATOS_POLICY_PLANE` is not `off`, and `off` is the default. Recording and enforcing share one switch | **[T]** `modules/policy/flag.py`, `main.py:489-492` |
| **G4** | **A failed write is easy to miss.** `AuditService.log` logs the error and returns `None`. Most callers do not check. It also commits the caller's session | **[T]** |
| **G5** | **Some rows do not say who acted in the usual columns.** Rows for a change to the policy or budget settings, and GDPR rows, leave `user_id` empty and put the person in `details`. They carry no address or browser | **[T]** `api/governance.py`, `services/gdpr_service.py` |
| **G6** | **What changed is thin.** Module records name the changed fields. Most other rows say only that something happened | **[T]** |
| **G7** | **The log can be edited without a trace.** It is an ordinary table, with no guard in the database and no hash | **[T]** |
| **G8** | **It goes with the workspace.** Deleting a workspace deletes its rows. Only the erasure receipt stays | **[T]** `ondelete="CASCADE"` |
| **G9** | **The trail is split.** `credential_audit_logs`, `database_query_audit`, `skill_audit_log` and `tool_execution_logs` are separate, and the audit pane reads only `audit_logs`. A second class named `AuditService` writes log lines, not rows | **[T]** `core/services/audit_service.py` |
| **G10** | **Two of those logs hold people's words and have no retention sweep that we found.** `tool_execution_logs.user_query` and `database_query_audit.natural_language_query` | **[T]** columns; the absence is by search |
| **G11** | **No legal hold, and no export** of the audit log for an auditor or a monitoring system | **[T]** by search |

## 3. Goals and non-goals

### Goals

- Every change to a workspace's agents, Playbooks, knowledge, connections, settings and members is recorded with who, what and when.
- Every agent action that changes something is recorded, whatever the policy dial says.
- Altered, removed or reordered rows are detected.
- Erasing a person or a workspace still works, and the trail still verifies afterwards.
- A DPO can answer "who did this?" and hand over evidence without asking an engineer.

### Non-goals

- **Undo.** This records before and after for some fields. It does not restore them.
- **Recording every read.** Reads of audit data, credentials and connected databases are in. Ordinary page views are not.
- **Changing what the policy plane blocks.** That stays PRD-192's dial.
- **A certification claim.** This gives evidence towards EU AI Act Article 12, GDPR Articles 5 and 30, and SOC 2. It does not make an install compliant.

## 4. Design

### 4.1 One writer, two promises (Wave 1)

`core/workspaces/audit.py` stays the only way to write a row. Every call picks one of two modes:

| Mode | Used for | If the row cannot be written |
| --- | --- | --- |
| **With the change** (`add`, exists) | Any change to stored data | The change is rolled back |
| **After the fact** (`log`) | Things already done: a sign-in refusal, a tool call to an outside system | The caller continues. The failure is logged at ERROR and counted, and Governance shows it |

`log` stops committing the caller's session and writes on its own. Each existing caller that relies on that commit is moved to `add`. The log-line `AuditService` is renamed so that only one class has the name, and its events are written as rows too.

### 4.2 What a row says (Wave 1)

- **Actor:** `user_id`, `actor_type`, the agent and the person it acted for, plus address and browser when there is a request. One helper builds this from the request context, which fixes G5.
- **Change:** `details.changed` lists field names. `details.before` and `details.after` hold values only for fields on an allow-list for that resource, such as an agent's model, status or tools.
- **Never in a row:** secrets, prompts, message text, document content, or a sensitive module field. A long text field records its length and a keyed hash, so a reader can see that it changed.

The allow-list lives beside each resource's audit action. A field that is not listed is recorded by name only.

### 4.3 Coverage that cannot slip (Wave 1)

A committed file, `orchestrator/reports/audit-coverage.json`, lists every changing route and every write or destructive platform tool. Each entry names its audit action, or gives a reason that it needs none. CI fails when:

- a new route or tool has no entry;
- an entry names an action that no code writes.

The list alone proves nothing, so each resource family also gets a test that makes the change, both by route and by tool, and reads the row back.

Order of work: agents, Playbooks, documents and knowledge; then connections, credentials, channels and API keys; then workspace settings, Missions, Tasks and skills; then the rest of the list.

### 4.4 Record what agents do, whatever the dial says (Wave 1)

Recording is split from enforcing. At `off`, a call to a write or destructive tool, or to a connected app, leaves one row: tool, actor, the person it acted for, outcome and any approval used. It never holds the arguments. The gate is not evaluated, so `off` still changes no behaviour.

At `shadow`, `destructive` and `on`, today's verdict row stays, and the outcome is added.

### 4.5 Append-only in the database (Wave 2)

A PostgreSQL trigger refuses UPDATE, DELETE and TRUNCATE on `audit_logs` and `credential_audit_logs`. Retention and erasure switch it off for their own transaction only, through a transaction-local setting.

We tried this. **[S]** Two findings shape the design:

- **The simple version breaks deletion.** Deleting a workspace cascades into `audit_logs`, and deleting a user sets `user_id` to null. In the trial the trigger refused both, so the workspace and user deletes failed.
- **With the setting on for that transaction, the user delete worked.** The next ordinary delete was refused again.

So every path that deletes a workspace or a user goes through the erasure function in §4.7 first. The migration does not ship until a test covers each path.

**What this does not stop:** core connects as the owner of the table, and an owner can switch a trigger off. It stops bugs, stray scripts and SQL run without care. §4.6 is what shows deliberate tampering.

### 4.6 Seals that show tampering (Wave 2)

A background job seals new rows about once a minute. For each row it stores a digest. Each seal holds the digest of its rows, their count, and the hash of the seal before it. There is one chain per workspace, and one for install-wide rows.

- **Why not hash as each row is written?** Each write would wait for the one before it, which would slow every audited change in a workspace.
- **Why not seal a range of row numbers?** A slow transaction can commit a lower number after a higher one. **[S]** The job seals "rows with no seal yet", so late rows go into the next seal.
- **New tables:** `audit_seals` and `audit_seal_rows` (row id, seal id, digest, salt). `audit_logs` itself is never updated.

**Checking:** `POST /api/v1/governance/audit/verify` and a command-line script recompute the chain. The answer is one of: intact; altered at row N; rows missing from seal N; or intact with M rows erased or expired, each with its receipt.

**The limit of a chain kept in the same database.** Someone with full database access could rewrite the rows and every later seal. So the newest seal of each chain, the **anchor**, has to be kept somewhere else. Core offers it for download and through the API. The enterprise edition can send it to storage the customer controls.

| Who tampers | Shown by |
| --- | --- |
| A bug or a stray script | The trigger refuses it |
| Someone with database access who edits rows | The seal no longer matches |
| Someone who also rewrites the seals | The anchor kept elsewhere no longer matches |
| Someone who edits a row before it is sealed | **Not shown.** The window is the sealing interval |
| Someone who controls the running application | **Not shown.** They can write false rows |

### 4.7 Erasure and the chain together (Wave 2)

A chain that cannot forget would block a person's right to erasure. The rule:

- The digest covers the row's content plus a random salt, which is different for each row.
- Erasure replaces personal values with a marker and deletes that row's salt. The digest stays, so the chain still adds up. Without the salt it cannot be used to test guesses about what was there.
- The erasure writes its own row, the **receipt**: which rows, when, who asked, and no personal data. The receipt is sealed like any other row, so a false "erased" marker shows as one with no receipt.
- `user_id` is replaced by a pseudonym, as PRD-309 D8 does for credential logs.

When a workspace is deleted, its audit rows are kept in this scrubbed form until retention removes them. This replaces today's cascade (G8) and matches what `credential_audit_logs` already does.

Whether a kept digest and pseudonym are acceptable under GDPR is our reading, not legal advice. **[U]** A DPO confirms it before Wave 2 ships (§9, D1).

### 4.8 Retention and legal hold (Wave 3)

- **Retention** removes whole seals, writes a receipt, and keeps the seal headers so that older history still links up.
- **A workspace can keep its log longer** than the install's default, never shorter than 180 days.
- **Legal hold:** an admin places a hold on a workspace or a person, with a reason. While it stands, retention skips those rows. An erasure that meets a hold is queued and reported as held, never silently skipped. Placing and lifting a hold are audited, and need a fresh sign-in check where the edition has one.
- **Other logs:** `tool_execution_logs` and `database_query_audit` get a retention window. The free-text columns are cleared sooner than the rest of the row.

### 4.9 One place to look (Wave 3)

The Governance audit pane becomes the single view:

- It reads all the logs in G9 through one read model. The tables stay as they are.
- Filters: person, agent, resource, action, date. A resource's page links to its own history.
- A status line: last sealed, last checked, failed writes, holds in force, retention window.
- **Evidence export:** a date range as JSON Lines and CSV, with its seals, an anchor and a short guide to checking it without Automatos. Exports and views of the audit log are audited.

### 4.10 A feed for the customer's monitoring (Wave 4)

`GET /api/v1/governance/audit/feed` returns sealed rows in order from a cursor, for a key that holds a new `audit:read` scope and nothing else. Delivery to a security monitoring system or write-once storage reads this feed. How far behind it is shows on the status line.

## 5. By edition

| Capability | Local | Hosted | Enterprise |
| --- | --- | --- | --- |
| Coverage, actor, tool actions (4.1 to 4.4) | Yes | Yes | Yes |
| Append-only, seals, check (4.5 to 4.7) | Yes | Yes | Yes |
| One view and evidence export (4.9) | Yes | Yes | Yes |
| Retention override, legal hold (4.8) | Yes | Yes | Yes |
| Feed (4.10) | Yes | Yes | Yes |
| Managed delivery to monitoring and write-once storage | No | No | Yes, built in the enterprise edition |

Trust in the record is free. Delivering it into a company's own systems is paid for (§9, D3).

## 6. Waves and stories

Each wave ships on its own, in pull requests of one story or less.

### Wave 1: everything is in it

- **US-101 The writer.** *Done when:* a failed row rolls back a change made with `add`; `log` never commits its caller's session; a failure raises the counter; one class is called `AuditService`.
- **US-102 The actor.** *Done when:* policy-setting, budget and GDPR rows carry `user_id`, address and browser.
- **US-103 Agents, Playbooks, documents and knowledge.** *Done when:* create, change and delete leave a row, by route and by tool, with changed fields; and a test proves that no prompt or secret is in one.
- **US-104 Connections, credentials, channels and API keys.** *Done when:* the same holds, and no secret or token value is stored.
- **US-105 Agent actions at `off`.** *Done when:* a write tool leaves a row with its outcome at every stage of the dial, and behaviour at `off` is unchanged.
- **US-106 The coverage file and CI check.** *Done when:* a pull request that adds an unlisted changing route fails.
- **US-107 The rest of the list.** *Done when:* no entry is blank, and a maintainer has agreed each "needs none" reason.

### Wave 2: it can be trusted

- **US-201 Erasure and deletion paths.** *Done when:* every path that deletes a workspace or user goes through one function, the scrubbed rows stay, a receipt is written, and a DPO has confirmed D1.
- **US-202 The append-only guard.** *Done when:* UPDATE, DELETE and TRUNCATE are refused, and retention, erasure, workspace delete and user delete pass on a real PostgreSQL.
- **US-203 Seals.** *Done when:* a row that commits late is sealed, two workers cannot fork a chain, and existing rows are sealed once, marked "sealed on upgrade".
- **US-204 Checking.** *Done when:* tests that edit, delete, insert and reorder rows are each reported, and an erased row with a receipt is not.
- **US-205 The anchor.** *Done when:* a chain rewritten from the start is caught by an anchor saved earlier.

### Wave 3: a DPO can use it

- **US-301 One view.** *Done when:* an admin finds "who changed this agent" from the agent's page, and cannot see another workspace's rows.
- **US-302 Evidence export.** *Done when:* someone without Automatos can check an export by following its guide.
- **US-303 Legal hold.** *Done when:* retention skips held rows, and an erasure under hold is reported as held.
- **US-304 Retention for the other logs.** *Done when:* both logs in G10 have a window, and free text is cleared on its shorter one.

### Wave 4: it reaches the customer's systems

- **US-401 The feed.** *Done when:* a reader that stops and resumes misses nothing and repeats nothing, and the key can read nothing else.

## 7. Risks

| Risk | What we do |
| --- | --- |
| **Volume.** Recording agent actions adds rows in busy workspaces. The rate is unknown **[U]** | Count for a week on the first install before setting defaults. Add an index only if a query needs it |
| **Slower changes.** An extra insert in each change | One insert in the same transaction. Measure the agent-save route before and after |
| **A change fails because its audit row fails** | Intended for changes. The writer is kept simple, with no network call |
| **The trigger blocks a path we missed** | US-201 lands first. The guard logs without refusing for one release, then refuses |
| **The log becomes a store of personal data** | The allow-list in 4.2, and a test on the never-store list |
| **False alarms on checking** | A check reports a mismatch and never repairs it |

## 8. How we will know it worked

- Every changing route and every write tool has an entry, with no blanks.
- On a test install, a scripted set of 20 everyday changes gives 20 rows that name the right person.
- A tampering test (edit, delete, insert, reorder, rewrite the chain) is caught in every case that 4.6 says is shown.
- A DPO, or someone acting as one, answers "who changed this agent, and what was it before?" and "prove this log is unaltered" without help. No DPO has been asked yet **[U]**.

## 9. Decisions

Given by Dave on 22 Dec 2026. Waves 2 and 3 change existing data and how user data is removed, which AGENTS.md says needs a maintainer's yes. Approving this document gives it.

| # | Decision | Why |
| --- | --- | --- |
| **D1** | Scrubbed audit rows stay after a workspace is deleted, until retention removes them | Credential logs already work this way (PRD-309 D8). **Open check:** a DPO confirms it before Wave 2 ships. If the answer is no, the rows are deleted with the workspace and only the receipt stays |
| **D2** | A change to stored data fails when its audit row cannot be written | Otherwise the log cannot claim to be complete |
| **D3** | Legal hold, the retention override and the feed are in open core. Managed delivery to monitoring and write-once storage is enterprise only | Erasure code has to respect a hold, so the hold belongs beside it |
| **D4** | Every edition records agent actions by default: write and destructive tools, and connected apps | What an agent changed is the first thing an owner asks |
| **D5** | New rows are sealed every minute, as a setting | It keeps the unsealed window short without slowing each change |

## 10. How the figures were made

- **600 and 111 [M]:** a script parsed every module in `orchestrator/api`, listed handlers with a POST, PUT, PATCH or DELETE decorator, and followed calls by name up to eight levels deep to code that builds an `AuditLog` or calls `AuditService`. It leaves out the row that a module's own key writes on any request, because that is not a person's change. It cannot follow dynamic calls or `Depends`, and it does not count rows in `credential_audit_logs`, so the true figure may be higher. US-106 replaces it with a maintained list.
- **The PostgreSQL trial [S]:** a cut-down `audit_logs` with the same two foreign-key rules, on `postgres:16-alpine`. It tested the trigger, both cascades, the transaction-local setting and an out-of-order commit. It did not test load, or the real schema.
