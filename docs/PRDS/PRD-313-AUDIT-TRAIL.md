# PRD-313: An audit trail a data protection officer can sign off

**Status:** Ready for review, 22 Dec 2026. All four waves are built, in pull requests stacked on this one (AutomatosAI/automatos-ai#2040 to #2069). None is merged. Decisions D2 to D5 in §9 are Dave's, given on 22 Dec 2026. No DPO is available, so Dave asked for the best position under European law; D1 and D10 record it, with the sources in §4.7. D6 to D9 are the author's. All stand unless a maintainer changes them.
**Owner:** Dave Arthur · **Reviewer:** Gerard Kavanagh
**Grounded on:** `automatos-ai` `main @ f77cc2ee7`, read on 22 Dec 2026.
**Labels:** **[T]** read in code at `f77cc2ee7`; **[M]** measured by a script on that commit (method in §10); **[S]** tried on a throwaway PostgreSQL 16, or in a small model of the checks, on 22 Dec 2026 (§10); **[U]** unverified.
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
| **G4** | **A failed write is easy to miss.** `AuditService.log` logs the error and returns `None`. Most callers do not check. It also commits the caller's session when it works, and rolls it back when it fails | **[T]** |
| **G5** | **Some rows do not say who acted in the usual columns.** Rows for a change to the policy or budget settings, and GDPR rows, leave `user_id` empty and put the person in `details`. They carry no address or browser | **[T]** `api/governance.py`, `services/gdpr_service.py` |
| **G6** | **What changed is thin.** Module records name the changed fields. Most other rows say only that something happened | **[T]** |
| **G7** | **The log can be edited without a trace.** It is an ordinary table, with no guard in the database and no hash | **[T]** |
| **G8** | **It can vanish.** Deleting a workspace deletes its rows, as it should, but nothing offers the log first and the receipt cannot be checked. The onboarding reset with `wipe_built` (off unless a setting allows it) deletes the rows of a workspace that carries on | **[T]** `ondelete="CASCADE"`; `services/workspace_purge.py` `purge_built_artifacts` |
| **G9** | **The trail is split.** `credential_audit_logs`, `database_query_audit`, `skill_audit_log`, `permission_bypass_log` and `tool_execution_logs` are separate, and the audit pane reads only `audit_logs`. `skill_audit_log` has no workspace column, so it cannot be shown safely as it stands. A second class named `AuditService` writes log lines, not rows | **[T]** `core/services/audit_service.py` |
| **G10** | **Two of those logs hold people's words and have no retention sweep that we found.** `tool_execution_logs.user_query` and `database_query_audit.natural_language_query`. Error messages and the stored SQL can hold personal data too. `credential_audit_logs` has no sweep either | **[T]** columns; the absence is by search |
| **G11** | **No legal hold, and no export** of the audit log for an auditor or a monitoring system | **[T]** by search |

## 3. Goals and non-goals

### Goals

- Every change to a workspace's agents, Playbooks, knowledge, connections, settings and members is recorded with who, what and when.
- Every agent action that changes something is recorded, whatever the policy dial says. If a record cannot be written, that shows.
- Altered, forged or removed rows are detected, within the limits that §4.6 states.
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

`log` uses its own short database session, so it never commits or rolls back its caller's work. Each existing caller that relies on that commit is moved to `add`. So is a caller that logs about a workspace or user it has not committed yet, because the row's foreign key would fail from another session.

Because `add` can now stop a change, the writer must not fail over bad input. It cuts names to their column's length and refuses nothing else: a value that cannot be stored as JSON is replaced by its type name.

The log-line `AuditService` is renamed so that only one class has the name, and its events are written as rows too.

**Change capture.** Most changes are not written by hand. A list names the database models that matter, each with its resource type, its name field and the fields that may be stored. When a session saves a change to one of them, the writer adds the row to the same transaction. One place then covers a route, an agent's tool and a background job alike, and D2 holds without extra code. A change to a field that only the system uses, such as a last-seen time, leaves no row.

### 4.2 What a row says (Wave 1)

- **Actor:** `user_id`, `actor_type`, the agent and the person it acted for, plus address and browser when there is a request. One helper builds this from the request context, which fixes G5. Work that runs in the background, such as an erasure, captures these before it starts.
- **Change:** `details.changed` lists field names. `details.before` and `details.after` hold values only for fields on an allow-list for that resource, such as an agent's model, status or tools.
- **Never in a row:** secrets, prompts, message text, document content, or a sensitive module field. A long text field records that it changed and its length before and after. It has no hash: that would be one more trace of the text to erase.

The allow-list lives beside each resource's audit action. A field that is not listed is recorded by name only.

The other logs in G9 keep their tables, for detail. Each event in them that matters also writes a short row to `audit_logs`, with no free text: a credential created, changed, deleted or shown; a database query run; a skill changed or run; a permission bypass. Routine use of a stored credential stays in the credential log. This gives one trail with one workspace rule.

### 4.3 Coverage that cannot slip (Wave 1)

A committed file, `orchestrator/reports/audit-coverage.json`, lists every changing route in `route-manifest.json`, wherever its router lives. Each entry names its audit actions, or one of a short list of reasons that it needs none. CI fails when:

- a new route has no entry, or an entry's route is gone;
- an entry names an action that no code writes;
- a reason is not defined, or is not used.

**Tools need no list.** The gate every tool call passes gives each one its two rows (§4.4) unless it is marked as a read. CI fails when a tool marked as a read saves something, because its calls would then leave nothing.

The list alone proves nothing, so each resource family also gets a test that makes the change, both by route and by tool, and reads the row back.

Order of work: agents, Playbooks, documents and knowledge; then connections, credentials, channels and API keys; then workspace settings, Missions, Tasks and skills; then the rest of the list.

### 4.4 Record what agents do, whatever the dial says (Wave 1)

Recording is split from enforcing. For a call to a write or destructive tool, or to a connected app, two rows are written, linked by the call's trace id:

1. **Started**, before the call: tool, actor, the person it acted for, and any approval used.
2. **Finished**, after it: outcome and duration.

A "started" row with no "finished" row means the outcome is unknown, for example after a crash. Neither row holds the arguments.

This is new work. Today's verdict row is written before the tool runs, and nothing fires the policy bus's `POST_TOOL_USE` event. **[T]** At `shadow`, `destructive` and `on`, the verdict row becomes the "started" row, so a call never leaves three.

At `off`, the executor works out the tool's risk class, which it can do without evaluating the gate, and blocks nothing. If a row cannot be written the call still goes ahead, and the failure is counted (D7).

The scheduled checks (the workspace heartbeat and the check-ins) call platform actions without the executor. They leave the same two rows. Features of our own that use a connected app, such as a social post, a pull request merge or a file sync, are not an agent's tool call: each is recorded as its own event, or has its reason in the coverage list (§4.3).

### 4.5 Append-only in the database (Wave 2)

A PostgreSQL trigger on `audit_logs` refuses UPDATE, DELETE and TRUNCATE. Two jobs may switch it off, each for its own transaction and its own operation: **erasure** may update a row, or delete the rows of one workspace, and **retention** may delete.

**The table's two foreign keys go.** Today, deleting a workspace deletes its audit rows, and deleting a user empties `user_id`. With the guard on, the database refused both, so the parent delete failed. **[S]** Without the foreign keys, both deletes work with no special setting. **[S]** The purge then handles audit rows itself (§4.7). A daily check removes the rows of any workspace that was deleted some other way.

Three paths delete audit rows today and change in the same story:

| Path | Today | After |
| --- | --- | --- |
| Workspace purge and GDPR erasure (`purge_workspace_sync`) | Deletes every table with a `workspace_id` | Deletes the workspace's audit rows and seals as its own step, with a signed closing receipt (§4.7) |
| Onboarding reset (`purge_built_artifacts`) | The same | Skips the audit tables. The trail survives a reset (D6) |
| Retention (`sweep_expired_audit_logs`) | Deletes by date | Deletes under the retention setting, as in §4.8 |

The purge finds its tables by looking for a `workspace_id` column, so every new table in this document joins its skip list. Otherwise the purge would delete the seals.

`credential_audit_logs` is neither guarded nor sealed. Deleting a credential empties `credential_id` there, and that must keep working. Its important events are in `audit_logs` (§4.2).

Tests that clean up `audit_logs` rows move to one shared helper that uses the retention setting. No test loses a check.

**What this does not stop:** core connects as the owner of the table, and an owner can switch a trigger off. It stops bugs, stray scripts and SQL run without care. §4.6 is what shows deliberate tampering.

### 4.6 Signed rows and seals (Wave 2)

**Each row is signed as it is written.** The writer computes three digests and signs them together (HMAC-SHA256) with an audit key:

- **The fixed part:** event id, workspace, actor type, action, resource type and time. It names nobody and is never erased.
- **The actor part:** `user_id`, address and browser.
- **The content part:** resource id and name, and `details`.

The actor and content parts each have their own random salt of 32 bytes.

The key is its own setting, read through `config.py` and never stored in the database. A row records which key signed it, so keys can be changed. Without a key, rows are sealed but not signed, and the status line says so.

**Seals show removal.** A background job seals new rows about once a minute. A seal holds the id and signature of each of its rows, and the hash of the seal before it, and is signed too. There is one chain per workspace, and one for rows with no workspace. A lock keeps two workers from sealing the same chain.

- **Why not chain as each row is written?** Each write would wait for the one before it, which would slow every audited change in a workspace.
- **Why not seal a range of row numbers?** A slow transaction can commit a lower number after a higher one. **[S]** The job seals "rows with no seal yet", so late rows go into the next seal.
- **New tables:** `audit_seals` and `audit_seal_rows`, with the same guard as `audit_logs`.
- **Existing rows** are sealed on upgrade and marked "not signed". The seals prove nothing about their life before that day.

**The anchor.** A copy of the database from last week also has valid signatures. So a signed list of the newest seal of every chain, the anchor, has to be kept somewhere else. Core offers a workspace's own anchor to its admin, and the full list to the install's operator. The enterprise edition can send it to storage the customer controls.

**Checking.** `POST /api/v1/governance/audit/verify` and a command-line script answer: intact; or the rows that were altered, unsigned or missing; plus how many have an erased part, and how many expired. A check never repairs anything.

| Who tampers | Shown? |
| --- | --- |
| A bug or a stray script | Refused by the trigger |
| Someone with database access who edits or adds a row | Yes. The signature does not match |
| The same person removing a sealed row, or faking an erasure | Yes. The seal lists the row, and the mark on an erased part is signed |
| The same person cutting off the newest seals, or restoring an old copy | Only by the anchor kept elsewhere |
| The same person deleting a row before it is sealed | **No.** The window is the sealing interval |
| Someone who controls the running application, or has the audit key | **No** for new rows. For older history, only by the anchor |

### 4.7 Erasure and the trail together (Wave 2)

A trail that cannot forget would block a person's right to erasure. This is our reading of the law. It is not legal advice, and a customer's own DPO may ask for more.

| Case | What happens | Why |
| --- | --- | --- |
| **One person is erased** | In the rows they made, the actor part and its salt are deleted. In the rows that name them, the content part and its salt are deleted. The fixed part stays | Without the salt, a digest should no longer be linkable to the original (EDPB 02/2025, para 52). Data that can no longer identify anyone meets an erasure request (para 103) |
| **Their account number** | Deleted with the actor part | A number that stays the same links one person's rows to each other, which must be prevented (para 64) |
| **A workspace is deleted** | All its audit rows and seals are deleted. A signed closing receipt stays: workspace id, dates, number of rows and the hash of the last seal. The customer can export the log first | A host works for its customer, and at the end must delete or return all personal data unless a law requires it to be kept (GDPR Art. 28(3)(g)). We know of no such law for these rows |
| **A legal hold applies** | The erasure or deletion waits until the hold is lifted | Data needed for legal claims is exempt (GDPR Art. 17(3)(e)) |

- **A member's own trail stays while they are a member.** Without this, an admin could wipe a colleague's history, or their own, by asking to erase their address. The answer says so. Once they have left, the same request erases it.
- **A customer's id counts only where one is expected,** such as `customer_id`. An email address counts anywhere.
- **Marks, not lists.** Each erased part gets a mark signed with the audit key, so a check can tell a true erasure from tampering. The receipt gives the date and the number of rows, never which rows, because a list would link them again.
- **The receipt does not name the person.** The answer to the erasure request carries a random reference, and the receipt carries the same one.
- **What is left is still treated with care.** In a workspace of one, "someone changed an agent at 10:02" may still point to a person. So erased rows keep the normal retention period and access rules, on the ground of security and accountability (GDPR Art. 5(1)(e), 5(2) and recital 49).
- **How long is long enough:** 365 days by default. France's regulator suggests six months to a year for logs like these, and longer if a reason is written down. The EU AI Act asks for at least six months for high-risk systems, from 2 December 2027 at the earliest.
- **Copies** in backups, exports and the feed are outside this step. Backups expire on their own schedule. The export guide and the feed's documentation tell the holder to erase their copy.

Sources, read on 22 Dec 2026: [EDPB Guidelines 02/2025, version 2.0](https://www.edpb.europa.eu/system/files/2026-07/edpb_guidelines_202502_blockchain_v2_en.pdf), which are about blockchains, the closest guidance to a sealed log; GDPR Articles [5](https://gdpr-info.eu/art-5-gdpr/), [17](https://gdpr-info.eu/art-17-gdpr/) and [28](https://gdpr-info.eu/art-28-gdpr/) and [recital 49](https://gdpr-info.eu/recitals/no-49/); [EU AI Act Article 19](https://artificialintelligenceact.eu/article/19/); [CNIL on logging](https://www.cnil.fr/fr/la-cnil-publie-une-recommandation-relative-aux-mesures-de-journalisation).

### 4.8 Retention and legal hold (Waves 2 and 3)

- **Retention (Wave 2)** removes expired rows one by one, so a held row and an expired one can share a seal. It writes a signed receipt that lists what it removed. A receipt is kept for as long as a remaining row or seal depends on it. The seal keeps the ids and signatures until all its rows have gone, and then only its header, so the chain still links up.
- **A workspace can keep its log longer (Wave 3)** than the install's default, never shorter than 180 days. This reverses a recorded choice: `config.py` says "No per-workspace override in v1 (Gerard's call)".
- **Legal hold (Wave 3):** an admin places a hold on a workspace or a person, with a reason. While it stands, retention skips those rows. An erasure that meets a hold is queued and reported as held, never silently skipped. Placing and lifting a hold are audited, and need a fresh sign-in check where the edition has one.
- A workspace under a hold cannot be purged until the hold is lifted. It can still be closed.
- **Other logs (Wave 3):** every log in G10 gets a retention window. Free text, error messages and stored SQL are cleared sooner than the rest of the row.

### 4.9 One place to look (Wave 3)

The Governance audit pane becomes the single view:

- It reads `audit_logs` only, which by then holds the important events of the other logs (§4.2). A row links to its detail where that still exists.
- Filters: person, agent, resource, action, date. A resource's page links to its own history.
- A status line: last sealed, last checked, failed writes, holds in force, retention window.
- **Evidence export:** a date range as JSON Lines and CSV, with its seals, an anchor and a small checking script that needs only Python. The script checks seals and digests. Checking signatures needs the audit key, which never leaves the install, so the report from core's own check goes in the export too. Exports and views of the audit log are audited.

### 4.10 A feed for the customer's monitoring (Wave 4)

`GET /api/v1/governance/audit/feed` returns sealed rows from a cursor, for a server key that a workspace admin makes with a new `audit:read` scope and nothing else. The cursor is the seal's number and the row's place in it, never the row's id or time, because a late row would be missed. If retention has removed rows the reader had not reached, the answer says so and gives the receipt. Rows with no workspace are for the install's operator only. Delivery to a security monitoring system or write-once storage reads this feed. A copy elsewhere is out of reach of an erasure, so an erasure leaves a row, `audit:person_erased`, that says how many rows it emptied and not whose (GDPR Art. 19). How far behind it is shows on the status line.

## 5. By edition

| Capability | Local | Hosted | Enterprise |
| --- | --- | --- | --- |
| Coverage, actor, tool actions (4.1 to 4.4) | Yes | Yes | Yes |
| Append-only, signatures, seals, check (4.5 to 4.7) | Yes | Yes | Yes |
| One view and evidence export (4.9) | Yes | Yes | Yes |
| Retention override, legal hold (4.8) | Yes | Yes | Yes |
| Feed (4.10) | Yes | Yes | Yes |
| Managed delivery to monitoring and write-once storage | No | No | Yes, built in the enterprise edition |

Trust in the record is free. Delivering it into a company's own systems is paid for (§9, D3).

## 6. Waves and stories

Each wave ships on its own, in pull requests of one story or less.

### Wave 1: everything is in it

- **US-101 The writer.** *Done when:* a failed row rolls back a change made with `add`; `log` never commits or rolls back its caller's session; an over-long name or an unusual value does not stop a change; a failure raises a counter that `GET /api/v1/governance/status` returns; one class is called `AuditService`.
- **US-102 The actor.** *Done when:* policy-setting, budget and GDPR rows carry `user_id`, address and browser. A receipt for an erased requester is still written.
- **US-103 Agents, Playbooks, documents and knowledge.** *Done when:* create, change and delete leave a row, by route and by tool, with changed fields; and a test proves that no prompt or secret is in one.
- **US-104 Connections, credentials, channels and API keys.** *Done when:* the same holds, and no secret or token value is stored.
- **US-105 Agent actions at `off`.** *Done when:* a write tool leaves one "started" and one "finished" row at every stage of the dial, a call that dies leaves only the first, and `off` still blocks nothing.
- **US-106 The coverage file and CI check.** *Done when:* a pull request that adds an unlisted changing route fails.
- **US-107 The other logs.** *Done when:* the events named in §4.2 from credentials, database queries, skills and permission bypass each leave a row with a workspace and no free text.
- **US-108 The rest of the list.** *Done when:* no entry is blank, and a maintainer has agreed each "needs none" reason.

### Wave 2: it can be trusted

Ship these in order. US-201 to US-203 go in one release, because the guard stops today's purge and retention.

- **US-201 Erasure and deletion.** *Done when:* the foreign keys are gone; deleting a workspace removes its audit rows and leaves a closing receipt; erasing a person leaves rows that hold nothing about them and no way to link them; an onboarding reset keeps the trail; and the GDPR export still includes the audit log.
- **US-202 Retention.** *Done when:* the sweep deletes under its own setting, writes a receipt that lists what it removed, and still honours the 180-day floor.
- **US-203 The append-only guard.** *Done when:* on a real PostgreSQL, UPDATE, DELETE and TRUNCATE are refused; every path in §4.5 passes; deleting a credential works and keeps its log rows; and the whole backend suite passes with the guard on.
- **US-204 Signed rows.** *Done when:* every way of writing a row signs it, a row read back from the database gives the same digest (numbers, accents and time zones included), and rows signed by an old key still check.
- **US-205 Seals.** *Done when:* a row that commits late is sealed, two workers cannot fork a chain, and existing rows are sealed once, marked "not signed".
- **US-206 Checking.** *Done when:* every "Yes" in the §4.6 table has a test that tampers and is caught; an edit to an erased row is caught, and so is a part emptied without a signed mark; and true erasures and retention are not reported.
- **US-207 The anchor.** *Done when:* cutting off the newest seals, restoring an old copy and deleting a whole chain are each caught by an anchor saved earlier.

### Wave 3: a DPO can use it

- **US-301 One view.** *Done when:* an admin finds "who changed this agent" from the agent's page, and cannot see another workspace's rows.
- **US-302 Evidence export.** *Done when:* CI runs the checking script on a good export and on tampered ones, and it gives the right answer for each.
- **US-303 Legal hold and longer windows.** *Done when:* retention skips held rows and honours a workspace's longer window, and an erasure or purge under hold waits and is reported as held.
- **US-304 Retention for the other logs.** *Done when:* every log in G10 has a window, and free text, errors and SQL are cleared on a shorter one.
- **US-305 Status line and access log.** *Done when:* the line shows last sealed, last checked, failed writes, holds and window, and reading or exporting the log leaves a row. As built, a log that nobody checked for a week is checked by itself, so that "last checked" means something.

### Wave 4: it reaches the customer's systems

- **US-401 The feed.** *Done when:* a reader that stops and resumes misses nothing and repeats nothing, late rows included; it is told when retention removed rows first; and the key can read nothing else.

## 7. Risks

| Risk | What we do |
| --- | --- |
| **Volume.** Recording agent actions adds two rows for each call in busy workspaces. The rate is unknown **[U]** | Count for a week on our own test install before US-105 is released. D4 stands unless the count says otherwise. Add an index only if a query needs it |
| **Slower changes.** An extra insert in each change | One insert in the same transaction. Measure the agent-save route before and after |
| **A change fails because its audit row fails** | Intended for changes. The writer is kept simple, with no network call |
| **The guard blocks a path we missed** | The paths move first (US-201, US-202), and the whole backend suite runs with the guard on before it ships |
| **The audit key is lost** | Old rows can no longer be checked by signature. Seals and the anchor still show removal. The install guide says to back the key up with the others |
| **The log becomes a store of personal data** | The allow-list in 4.2, and a test on the never-store list |
| **False alarms on checking** | A check reports a mismatch and never repairs it |

## 8. How we will know it worked

- Every changing route and every write tool has an entry, with no blanks.
- On a test install, a scripted set of 20 everyday changes gives 20 rows that name the right person.
- Every kind of tampering that the §4.6 table says is shown is caught by a test, and the ones it says are not shown are stated in the export.
- A DPO, or someone acting as one, answers "who changed this agent, and what was it before?" and "prove this log is unaltered" without help. No DPO has been asked yet **[U]**.

## 9. Decisions

D2 to D5 were given by Dave on 22 Dec 2026. D1 and D10 are the author's reading of European law, which Dave asked for. D6 to D9 are the author's. Waves 2 and 3 change existing data and how user data is removed, which AGENTS.md says needs a maintainer's yes. Approving this document gives it, including the reversal of the earlier choice on per-workspace retention (§4.8).

| # | Decision | Why |
| --- | --- | --- |
| **D1** | When a workspace is deleted, its audit rows go too, and only a signed closing receipt stays. This replaces the first answer, which kept the rows without names | A host must delete or return a customer's personal data at the end (§4.7). Rows with no names would also prove very little. The customer can export the log first |
| **D2** | A change to stored data fails when its audit row cannot be written | Otherwise the log cannot claim to be complete |
| **D3** | Legal hold, the retention override and the feed are in open core. Managed delivery to monitoring and write-once storage is enterprise only | Erasure code has to respect a hold, so the hold belongs beside it |
| **D4** | Every edition records agent actions by default: write and destructive tools, and connected apps | What an agent changed is the first thing an owner asks |
| **D5** | New rows are sealed every minute, as a setting | It keeps the unsealed window short without slowing each change |
| **D6** | An onboarding reset keeps the audit trail | The workspace carries on, so its history should too |
| **D7** | An agent action goes ahead when its audit row cannot be written, and the failure is counted and shown. A change to our own stored data still follows D2 | Refusing would stop agents whenever the log has a fault. An install that wants refusal can ask for it later |
| **D8** | Rows are signed with a key kept outside the database | A chain alone cannot tell a real row or receipt from one added by someone with database access |
| **D9** | Only `audit_logs` is guarded, signed and sealed. The other logs write their important events to it | One trail and one workspace rule. Their own tables keep working as they do now |
| **D10** | When a person is erased, their account number goes from the audit rows too | One number across many rows still points to one person (§4.7) |

## 10. How the figures were made

- **600 and 111 [M]:** a script parsed every module in `orchestrator/api`, listed handlers with a POST, PUT, PATCH or DELETE decorator, and followed calls by name up to eight levels deep to code that builds an `AuditLog` or calls `AuditService`. It leaves out the row that a module's own key writes on any request, because that is not a person's change. It cannot follow dynamic calls or `Depends`, and it does not count rows in `credential_audit_logs`, so the true figure may be higher. US-106 replaces it with a maintained list.
- **The PostgreSQL trials [S]:** a cut-down `audit_logs`, on `postgres:16-alpine`. The first had today's two foreign-key rules and the guard, and both parent deletes failed. The second had no foreign keys and the guard in §4.5: both deletes worked, the rows stayed, and each job could do only its own operation. An out-of-order commit was tried too. Neither tested load, or the real schema.
- **The model of §4.6 and §4.7 [S]:** a short Python model of signing, sealing, erasure, retention and checking, run on 13 cases, before the actor and content parts were split. Twelve gave the answer the table promises, and deleting a row before it was sealed was not shown, as the table says. It is not the implementation.
