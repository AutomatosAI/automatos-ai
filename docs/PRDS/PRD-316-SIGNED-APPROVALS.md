# PRD-316: Approvals a person signs, bound to one exact change

**Status:** Wave 1 approved on 22 Dec 2026, on the recommendations in section 9. In build.
**Owner:** Gerard Kavanagh · **Reviewer:** Dave Arthur
**Repositories:** `automatos-ai` (this document, the board side) and the Executor module (its half is section 6).
**Builds on:** PRD-181 (approval grants), PRD-193 (an approval bound to a call's exact parameters), PRD-274 (server keys with scopes), PRD-277 (sign-in and fresh sign-in checks), PRD-288 and PRD-290 (modules and their keys), PRD-313 (the audit trail).

Labels: **[C]** read in the code on `main`. **[X]** read in the Executor's code. **[I]** intended, not built.

---

## 1. The problem

An agent finds a fault in a customer's system and works out the fix. A person approves it. Today two things are missing before that approval can safely change anything:

- **The approval is a row the platform writes.** It records who clicked and when, and nothing in it proves that the person did. Someone who controls the platform or its database could write one. **[C]**
- **Nothing in core hands an approved change to the component that applies it.** That component, the Executor, exists as a tested program. It runs on the customer's side, holds the only credential that can write, and applies a change only under a signed approval for exactly that change. It has no connection to Automatos: a change and an approval reach it as files. **[X]**

This PRD connects them. A person sees the exact change, signs it with a key only they hold, and the Executor applies that change, once, or refuses.

## 2. What will be true when it is done

1. A change to a customer's system is applied only if a person signed that exact change.
2. Automatos cannot sign for them. A copy of the whole Automatos database and every key in it is not enough to approve a change.
3. One approval works once, for one change, on one Executor, for at most an hour.
4. If the target moved after the approval, nothing is applied and the ticket says so.
5. The ticket shows what happened: applied, refused and why, checked, or rolled back.

**What this does not cover.** Ordinary approvals, such as a tool call or a held ticket, stay as they are: a recorded click. Their audit rows are signed by PRD-313. Only a change that goes through the Executor needs a person's signature.

## 3. What exists today

| Piece | Today | Where |
|---|---|---|
| Approval records, the inbox and the approval card | Built. An approval can hold a hash of the call it covers | `core/models/approval_grants.py`, `modules/tools/execution/tool_grants.py`, `approvals-inbox.tsx` **[C]** |
| One place every new "yes" to an approval passes through | Built: `approval_values`, used by the API and by the service. The only other code that sets an approval to granted gives back a tool call's own unused yes. A question's answer has its own path | `core/services/approval_grants.py` **[C]** |
| Server keys limited by scope, and a key minted when a module is switched on | Built | `core/auth/scopes.py`, `services/module_host/switching.py` **[C]** |
| A fresh sign-in check on sensitive routes | Built | `core/auth/step_up.py` **[C]** |
| The format of a change, its hash, and a signed approval | Fixed by the Executor: `automatos.fix-proposal.v1` and `automatos.grant.v1` in a DSSE envelope | its `proposal.py`, `grants.py`, `canonical.py` **[X]** |
| Drafting a change from a template | Built as a hand-run command, `draft`, described as standing in for the board | its `standins.py` **[X]** |
| A person's signing key | Ed25519 keys kept in a file, for trying things out | its `keygen` **[X]** |
| An approver's key on a device | Nothing, on either side | |
| The Executor against real GitHub and a real metric store | Never run | its README **[X]** |

## 4. How it works

1. **Ask.** An agent, or a person, names a fix template and its parameters on a ticket: "scale payments-api to 12 replicas". It cannot write the change itself.
2. **Draft.** The Executor collects the request, checks the parameters against the customer's own templates, reads the target and writes the exact change: the difference it makes, the rollback, the check that proves it worked, the risk. It sends that back. Core never needs access to the customer's repository or a copy of the templates.
3. **Show.** Core checks the document, works out its hash, and puts a card in the approvals inbox and on the ticket.
4. **Sign.** The approver reads the card and presses **Sign and approve**. The browser works out the hash from the change on the screen and asks for the approver's passkey: a fingerprint, a face or a security key. A high-risk change waits for a second person.
5. **Apply.** The Executor collects the signed approval, checks it against its own configuration, and applies or refuses.
6. **Report.** It sends back each result, and the ticket shows it.

The Executor calls Automatos. Nothing calls the Executor, so it needs no open port.

### 4.1 Who is trusted with what

| If this is taken over | Can it change the customer's system? |
|---|---|
| An agent, or text that fools one | No. It picks a template and values inside the customer's limits, and a person must sign |
| The Automatos database | No. It holds public keys and finished signatures. The approver's private key never leaves their device |
| The Executor's key to Automatos | No. It collects work and reports. It cannot sign |
| **The running Automatos web app** | **Partly.** It cannot sign without the approver's touch. It could show one change and ask for a signature on another. The Executor would still allow only what the customer's templates allow |
| The approver's unlocked device, with them present | Yes, within that approver's limits. High risk needs a second person |

The fourth row is the honest limit of signing in a web page. Signing in the phone app removes it, because the app's code does not come from the server (section 8, Wave 2).

Two more limits follow from it:

- **Adding a key needs an honest page at that moment.** A taken-over page could show the lines of someone else's key. So the lines come from the key the browser itself made, never from the server's answer, and the approver reads the key's id to whoever adds the lines by phone or in person. That person also checks that all of one approver's keys carry the same `subject`, or one approver could count as two.
- **Only Automatos knows who asked for a change.** So "nobody approves their own medium or high-risk change" (D4) is checked by core, not by the Executor. A high-risk template that needs two people is checked by both.

### 4.2 The approver's key

- An approver adds an **approval key** in Settings, under Phones & devices, after a fresh sign-in check. It is a passkey, separate from any passkey they sign in with. Core stores its public half, its id, a name and the date.
- **Core cannot make a key count.** The page shows the lines to add to the Executor's configuration, and someone on the customer's side adds them through their own review. Until then the Executor refuses that signature, and the card says that the Executor does not know this key yet. The lines are shown once, when the key is added. Settings shows the key's id afterwards. If the lines are lost, the person removes the key and adds a new one.
- What a person may approve (their highest risk, and which templates) is set in the Executor's configuration only. **[X]**
- A removed key stops working in core at once, and an approval it signed that has not been applied is taken back, or signed again if it still waited for a second person. The page says to remove it from the Executor's configuration too.

### 4.3 The signature

- The approver signs the bytes the Executor already defines: the approval names the change's hash, the Executor, the kind, the approver, and the times it starts and ends.
- A passkey signs a challenge together with the site's address. The challenge is the SHA-256 of those bytes. The browser's record and the authenticator's record travel in the envelope beside the signature.
- The browser builds the hash from the document it displays, never from a hash the server gives it. If the two differ, the button does not work.
- **One form in three places.** The Executor (Python), core (Python) and the browser (TypeScript) must turn a document into the same bytes. One file of examples is tested by all three. Core refuses what they could disagree on: whole numbers beyond 2^53 - 1, and field names that are not plain ASCII.

## 5. The board side, in core

**Three tables.** `approval_grants` stays the one list of approvals, and gains the subject `change_proposal`.

- `change_proposals`: the ticket, the Executor it is for, the template and values asked for, the drafted document as text, its hash, the signed envelope, and where it stands. A drafted document can be up to 1 MB, and every inbox read returns an approval's `details`, so it cannot live there.
- `approver_keys`: a person's public keys for approving.
- `change_executors`: each Executor a workspace has, when it was last in touch, and what it said it allows. Without it an agent could not know which templates exist, and a card could not say that a key is not registered yet. It never holds a patch, a query or a credential.

**States.** `requested` → `drafted` → `signed` → `applying` → `applied` → `verified`, or `held` until a person looks. A failed check goes `rolling_back` → `rolled_back`, or `rollback_blocked` when undoing it would write over someone else's work. Or it ends at `refused`, `declined` or `expired`. Only the Executor's reports move it past `signed`.

**Routes.**

| Route | Who | What |
|---|---|---|
| `GET /api/v1/changes/options` | Whoever can see the board | What can be asked for: each connected Executor, its templates and their limits |
| `POST /api/v1/changes` | A person who can edit | Ask for a change on a ticket |
| `GET /api/v1/changes?task_id=` | Whoever can see the ticket | The ticket's changes, newest first |
| `GET /api/v1/changes/{id}` | Whoever can see the ticket | The change and its history |
| `POST /api/v1/changes/{id}/sign` | An owner, admin or editor, with an approval key | Check and store the signature |
| `POST /api/v1/changes/{id}/decline` | An owner, admin or editor | Say no, or take back a yes. If the Executor had already collected it, the answer says that the change may still be applied |
| `GET /api/v1/changes/work` | The Executor's key | What to draft, and what is signed, for this Executor only |
| `POST /api/v1/changes/hello` | The Executor's key | What this Executor allows: template names and limits, and the ids of the keys it knows |
| `POST /api/v1/changes/{id}/draft`, `/report` | The Executor's key | The exact change; each result |
| `GET`, `POST`, `DELETE /api/v1/approver-keys` | The person, for their own keys | Manage keys |

- **One new scope, `changes:execute`,** for the four Executor routes and nothing else. The Executor's module lists it, so its key is minted when the module is switched on.
- **One key speaks for an Executor.** The first key to say hello as an Executor keeps its name while that key works. Another key that uses the name gets a 403, so a second key cannot take its work or report for it.
- **Limits.** At most 10 changes wait on a ticket and 50 in a workspace. Asking for the same change twice gives back the one that already waits, for the same person only.
- **One agent tool, `platform_propose_change`.** It files the request and cannot sign, approve or read a signature. If no person is in the conversation, the one who asked is whoever asked for the work the agent is on: the person who filed the ticket, who it was filed for in chat, who started the Mission or the Playbook, or who set the schedule. Work that came from outside through a server key was asked for by nobody here.
- **No other way to say yes.** `approval_values` refuses the subject `change_proposal` unless the call comes from the sign route, so the plain approve button, the MCP server, Slack, Telegram and a click in a room all answer "open this change to sign it". Declining works everywhere.
- **Audit.** Asked, drafted, signed (with the key's id), collected (once), declined or taken back, a removed key, and each result write to the audit trail.
- **Off until used.** With no Executor module on, there is no menu entry, no tool and no card.
- **Editions.** The code is the same in all three. A browser allows passkeys only over HTTPS or on `localhost`, so an install reached over plain HTTP by its address cannot sign, and the page says why.

## 6. The Executor's side

- **`draft` becomes part of the running program.** Today it sits with the code that can sign, which the running Executor must never load. It moves to a module of its own.
- **`sync`,** a new command run after `tick`: collect signed approvals and apply them, collect requests and draft them, then send every result, `tick`'s included. It applies first, so a draft never describes a target that the same pass has just changed. A result that cannot be sent is kept and sent next time. If Automatos does not say what work there is, nothing is sent in that pass.
- **It accepts a passkey signature** beside today's Ed25519 one. It checks the challenge, the site's address, that the person was present and verified, and the signature. No new library: `cryptography` already does this.
- **Configuration:** Automatos's address, the file that holds its key, the site address passkeys are made for, and a key type on each approver.
- **The timer.** A change waits for two passes, one to draft and one to apply. At today's five minutes that is up to ten. The recommended setting is one minute.

## 7. Errors a person will see

| What happened | What the ticket says |
|---|---|
| The values are outside the customer's limits | Which value, and that nothing was drafted |
| The target moved after signing | "The repository changed after you approved this. Nothing was applied." with **Draft again** |
| The Executor does not know the key | That it would refuse the signature. Settings names the Executor, and says what to do if the lines were lost |
| No Executor has asked for work in 15 minutes | "The Executor has not been in touch since …", before anyone signs |
| The approval ran out | "Not applied in time", with **Draft again**. If the Executor had collected it and said nothing since: to check the target first |
| The approval was taken back after the Executor had collected it | That the change may still be applied, and that the ticket says so if it is |
| The check failed and the change was undone | The reading that failed, and that the rollback is in |

## 8. Waves

**Wave 1: one change, end to end.** One pull request in each repository.
- **US-101** Ask, draft and show. *Done when:* a request comes back as an exact change, and a value outside the limits is refused before anything is drafted.
- **US-102** Approval keys. *Done when:* a person adds and removes a passkey after a fresh sign-in check, and nobody can add one for someone else.
- **US-103** Sign. *Done when:* a signature over another change, by another person's key, from another site, or without the person verified is refused by core and, on its own, by the Executor.
- **US-104** No other yes. *Done when:* a test walks every way to approve and each one refuses a change.
- **US-105** Collect, apply, report. *Done when:* the ticket shows every end state in section 7, and a lost connection loses no result.
- **US-106** The whole path in CI: a browser with a test passkey signs, the Executor's real code applies to its in-memory target, and a replay, an edited change and a second use are refused.
- **US-107** One live run on a scratch GitHub repository and a real Prometheus. *Done when:* a change is applied, a bad one is rolled back, and both are written up. Until then the claim says "tested", not "run".

**Wave 2: where people work.**
- **US-201** A button on a War Room fix option that files the change.
- **US-202** Signing in Automatos Go: the phone shows the change, works out the hash itself and signs.

## 9. Decisions

All four were decided on 22 Dec 2026, each as recommended.

| # | Question | Recommendation | Instead |
|---|---|---|---|
| **D1** | How does an approver sign? | A passkey in the web app first, then the phone. Most devices already have one, and each approval needs a touch | A key stored in the browser: less work in the Executor, but code in the page could use it without a touch |
| **D2** | Who writes the exact change? | The Executor, on the customer's side. Core never holds access to their repository | Core. Drafts appear at once, but core needs read access and a copy of every template |
| **D3** | Changes with no person, under a template the customer pre-approved | Leave out of this PRD until the policy engine is on. The Executor already supports them | Build them now, with a cap on how many an hour |
| **D4** | May someone approve a change they asked for? | Yes for low risk, no for medium and high | Never, which stops a team of one from using it |

## 10. Risks

| Risk | What we do |
|---|---|
| The three hash forms drift apart | One file of examples, tested in all three. A mismatch stops the approval, never the check |
| An approver loses their device | They add a second key in advance. A lost key is removed in two places, and the page says so |
| A passkey copied between a person's devices by Apple or Google is not good enough for a bank | The Executor's configuration can require a key that stays on one device |
| People sign without reading | The card shows the change itself, not a summary by a model, and the button comes after it |
| It gets described as more than it is | Section 4.1's fourth row stays in the product docs until Wave 2 |

## 11. The contract between the two halves

Both repositories build to this section. All routes sit under `/api/v1/changes` and take `Authorization: Bearer <server key>`, where the key holds `changes:execute`. Every body is JSON. An unknown field is refused.

### 11.1 Hello and work

`GET /work?executor_id=<id>&hello=<digest>` answers:

```json
{
  "hello_wanted": false,
  "requests": [{
    "change_id": "5f0c…", "ticket": "#142", "option": "A", "proposed_by": "agent:12",
    "template": "scale-service", "params": {"service": "payments-api", "replicas": 12},
    "resource": "acme/payments", "paths": ["deploy/values.yaml"],
    "pass_if": "< 0.01", "window_seconds": 600, "blast_radius": "payments-api only"
  }],
  "approved": [{"change_id": "5f0c…", "grant_id": "chg-5f0c…", "document": "<text>", "envelope": "<text>"}]
}
```

- `digest` is `domain_hash("automatos.executor-hello.v1", <the hello body>)`. When core does not hold that digest it answers `hello_wanted: true` with both lists empty, and the Executor sends its hello and asks again. A hello is a write and leaves an audit row, so it is sent only when it has changed.
- At most 10 requests and 3 approved changes come in one answer. An item comes back in every answer until its draft or its first report arrives.
- The Executor asks in every pass, even while paused, because asking is how core knows it is there. While paused it drafts and applies nothing.
- In one pass it applies what is approved before it drafts what is asked for.
- An approved change whose target cannot be read stays as it is, and the next pass tries again. The approval's own time limit ends it: nobody has to sign again because a Git host was away for a minute.

`POST /hello`:

```json
{
  "schema": "automatos.executor-hello.v1", "executor_id": "prod-eu-1", "paused": false,
  "max_grant_ttl_seconds": 3600, "high_risk_approvers": 2,
  "approver_keys": [{"keyid": "pk-3f…", "subject": "user:12", "max_risk": "medium", "templates": ["*"]}],
  "templates": [{
    "name": "scale-service", "adapter": "gitops", "risk": "low",
    "resources": ["acme/payments"], "path_globs": ["deploy/*.yaml"],
    "params": [{"name": "replicas", "type": "int", "min": 2, "max": 20},
               {"name": "service", "type": "enum", "values": ["payments-api"]},
               {"name": "tag", "type": "string", "pattern": "v[0-9.]+", "max_length": 32}],
    "pass_if": {"ops": ["<"], "threshold_min": "0.001", "threshold_max": "0.05"},
    "window_seconds": {"min": 300, "max": 3600}
  }]
}
```

A template that leaves its patch or rollback to be written by hand cannot be drafted for Automatos and is left out. The patches and the queries of the others are not sent.

At most 200 keys, 200 templates and 200 entries in any list; ids of 1 to 256 characters; names, patterns and list entries of at most 512; 1 to 8 people for a high-risk change. A hello past any of them is refused with 422. The answer is `{"hello": "<digest>"}`.

### 11.2 Draft

`POST /{change_id}/draft` with either `{"executor_id", "document"}` or `{"executor_id", "refused": {"code", "detail"}}`.

- `document` is the text of an `automatos.fix-proposal.v1`. Core checks it, refuses one that does not match what was asked, and stores its canonical form.
- `code` is one of the Executor's refusal codes, and `detail` is a sentence of at most 500 characters.
- A target that cannot be reached is not a refusal. The request stays, and the next pass tries again.
- The answer is `{"state"}`.

### 11.3 Report

`POST /{change_id}/report` with `{"executor_id", "grant_id", "status", "code", "detail", "at"}`.

- `status` is one of `applying`, `applied`, `held`, `verified`, `rolling_back`, `rolled_back`, `rollback_blocked`, `refused`. `code` is a refusal code or null, `detail` a sentence or null, `at` Unix seconds.
- The same report twice changes nothing, and one older than what core holds is ignored. Both answer 200 with `{"state"}`.
- The Executor's report stands even if core had marked the approval `expired`: it knows what it did.
- 404, 409 and 422 mean that sending it again will not help. After any other failure the report is kept and sent next time.
- **Core's 404 says a sentence of its own in `detail`.** One with no `detail`, or with only "Not Found", comes from an address that is not there, such as an older core during a rollback, so the report is kept.
- **An approved change that comes back is never applied again.** If the ledger already holds that approval for that same document, the Executor reports where the change stands.

### 11.4 The approval and the passkey

- The payload is the `automatos.grant.v1` the Executor already reads: `kind` is `standard`, `audience` is the Executor's id, `approver` is `user:<id>` of the first person to sign, and `grant_id` is `chg-<change id>`. One change has one approval id, so it can be spent once.
- Core takes an approval that started up to 3 minutes ago or up to 1 minute ahead of its own clock. A passkey prompt may stay open for 2 minutes.
- `challenge` = SHA-256 of `pae(payloadType, payload)`.
- A passkey's signature is `{"keyid", "sig", "authenticator_data", "client_data_json"}` in the envelope's `signatures`, each value in standard base64. `sig` is the ECDSA signature in DER form, over `authenticator_data || SHA-256(client_data_json)`.
- It verifies only if all of these hold: `type` is `webauthn.get`; `challenge` matches (base64url without padding); `origin` is exactly the configured site; `crossOrigin` is not true; the first 32 bytes of `authenticator_data` are the SHA-256 of the site's host name; the user-present (0x01) and user-verified (0x04) flags are set; and the ECDSA P-256 signature is good.
- `public_key` is the key's SubjectPublicKeyInfo in DER form, in standard base64. `keyid` is `pk-` and the first 32 hex digits of its SHA-256.
- An approver who must use a key that stays on one device has `one_device_only = true`. The backup-eligible flag (0x08) must then be clear.

### 11.5 Adding an approval key

The browser makes the passkey, then uses it once. What it signs is this statement, with the challenge `SHA-256("automatos.approver-key.v1\n" + canonical JSON)`:

```json
{"schema": "automatos.approver-key.v1", "workspace": "<id>", "subject": "user:12",
 "public_key": "<base64>", "name": "Work laptop", "issued_at": 1797940000}
```

Core accepts it within five minutes. It proves that the person holds the private half and that the passkey verifies them, with nothing for core to remember in between. Sent again, it can only add the same key for the same person.
