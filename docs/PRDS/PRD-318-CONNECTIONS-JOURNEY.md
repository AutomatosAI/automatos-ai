# PRD-318: Connect my X

**Status:** Approved (Dave, 23 Dec 2026 `/grill-me` — all maintainer decisions D1, D2, D3, D7, D10–D13 signed off; second-pass adversarial review against `origin/main @ bd0232fe0` completed 23 Dec 2026)
**Owner:** Dave (daarthur) · **Reviewer:** Gerard Kavanagh
**Type:** Correct, then join up. Most of the parts exist. This PRD makes them say what is true, then makes them one journey.
**Repo:** `automatos-ai`
**Builds on:** PRD-286 (Tools in one place), PRD-293 (Settings), PRD-295 (MCP servers and custom connectors), PRD-307 (OpenAPI import, Wave 4), PRD-309 (credential sources), PRD-315 (the five page rules)

---

## 1. The problem

A person arrives with one thought: "I want my agents to use my Gmail", or "our own API", or "our database". The product asks them first to know which kind of thing that is. An app is on Tools. An API of their own is under "For developers", as JSON. A database is in Knowledge, but its sign-in is in Settings. Then some screens tell them it worked when it did not.

A review on 23 December 2026 read the code for these journeys and wrote down 118 findings, many of them one fault met from two sides. A second pass checked each against the code. Nothing was run and no screen was opened. The findings used here have three causes:

1. **Some screens promise what the system does not do.** A switch is saved and nothing reads it. A connector says "1 agent(s) assigned" and the agent never gets it. A test says "failed" when there is no test.
2. **Some journeys stop without a word, or cannot be finished.** A sign-in slower than five minutes is called closed. A first database needs a sign-in the dialog cannot make.
3. **Nobody can see who can use what.** Not on the app, and not on the agent.

### The counts

| What | Count | How it was counted |
|---|---|---|
| Credential types offered in Settings > Credentials | 425 | Rows in `orchestrator/core/database/credential_types_seed.json`, all active |
| Types the code looks for by name | 15 | Table below |
| Types that work when picked in a form made for them | 4 | Two PostgreSQL, two MySQL |
| Types used by the SSH tool | 1 | `ssh_credentials`. No screen has a form for it: an agent passes the credential's id to `ssh_execute` (`orchestrator/modules/tools/registry/tool_registry.py:1069`) |
| Types that could work if picked for an MCP server | 40 | They have a field an MCP call can send: `api_key`, `access_token`, or `username` with `password` |
| **Types nothing reads** | **365 (86%)** | What is left |
| Types whose Test button does a real check | 18 | Mapped in `orchestrator/core/credentials/tester.py` to a method that is written |
| Types whose Test only checks that a value is there | 3 | The telemetry types, `orchestrator/core/credentials/service.py:698` |
| Types whose Test always answers "failed" | 404 | 18 are "not yet implemented", 386 have no test at all |

**The 15 found by name.** Five of them are read only from the install's own workspace, so on a shared install most workspaces can use ten. One of those ten, the OAuth type, has no screen that signs it in.

| Types | What reads them |
|---|---|
| `openai_api`, `anthropic_api`, `huggingface_api`, `aws_bedrock_api`, `xai_api` | Model calls, for the install's own workspace only: `orchestrator/core/llm/manager.py:162` |
| `generic_api`, `http_basic_auth`, `github_app`, `oauth2_app_connection` | Custom connectors: `orchestrator/modules/tools/partner/store.py:39`, and workspace git |
| `telemetry_bearer_token`, `telemetry_basic_auth`, `telemetry_custom_header` | Telemetry datasources: `orchestrator/services/dashboards/telemetry/credential_binding.py:28` |
| `shopifyAccessTokenApi`, `shopifyOAuth2Api` | The Shopify connection: `orchestrator/core/credentials/integration_bridges/shopify.py` |
| `linkedInCommunityManagementOAuth2Api` | LinkedIn pictures: `orchestrator/core/composio/linkedin_image_workaround.py:72` |

**How the 15 were found.** All 425 names were searched for, in quotes, in the backend's Python. Tests, migrations, the type list and the tester were left out, because a test is not a use. 27 names appear. Twelve were then dropped by reading the line: six are ordinary words there (`aws`, `kafka`, `ldap`, `redis`, `s3`, `snowflake`), `shopifyApi` is only told it is not supported, three are only listed or checked on saving, and the two PostgreSQL names are read by id.

**To repeat the split**, from the root of the repo:

```python
import json
seed = json.load(open('orchestrator/core/database/credential_types_seed.json'))
def fields(t):
    s = t['schema_definition']
    return set(s['properties']) if isinstance(s, dict) else {f['name'] for f in s}
F = {t['name']: fields(t) for t in seed}
by_name = set('''openai_api anthropic_api huggingface_api aws_bedrock_api xai_api generic_api http_basic_auth
github_app oauth2_app_connection telemetry_bearer_token telemetry_basic_auth telemetry_custom_header
shopifyAccessTokenApi shopifyOAuth2Api linkedInCommunityManagementOAuth2Api'''.split())
in_a_form, by_ssh = {'postgres_credentials', 'postgres', 'mysql_credentials', 'mySql'}, {'ssh_credentials'}
sendable = {n for n, f in F.items() if f & {'api_key', 'access_token'} or {'username', 'password'} <= f}
groups = [by_name, in_a_form, by_ssh, sendable - by_name - in_a_form - by_ssh]
print(len(F), *map(len, groups), len(set(F).difference(*groups)))  # 425 15 4 1 40 365
```

**What the count does not say.** The 40 are matched on field names; no call was made. The SSH tool checks no type, only the fields `host`, `username`, `password` and `private_key` (`orchestrator/modules/tools/execution/exec_shell.py:186`). So two of the 40, `sshPassword` and `sftp` with a password, can work for SSH today. Three of the 365 (TimescaleDB, QuestDB, CrateDB) have the fields of a PostgreSQL sign-in and might work if picked for one. An install's own model key can also be found by the credential's *name*, whatever its type.

## 2. The journey today

**Connect an app (Gmail).** The best of the three.
1. Open Tools & Integrations, search, press Connect. A sign-in window opens.
2. Finish within five minutes, or the page says the window closed, even while it is open (`frontend/hooks/use-connect-app.ts:30`). The link itself lasts ten.
3. "GMAIL is now connected and ready to use." True for an agent that has never had an app ticked, because it may use every connected app. Not true for an agent with a list of its own, until someone ticks Gmail on that agent's page.
4. Open the app to limit it. Every switch shows off, though agents can use all of it. Turn one on or off and save: nothing changes for the agents.

**Connect a custom API.** The hardest.
1. Search finds nothing, because it covers apps only. The form is at the foot of the page, under the developer blocks, and only where `PARTNER_TOOLS_ENABLED` is on.
2. Add a connection: six kinds of sign-in, of which a connector accepts three.
3. Add a connector: paste "Pack JSON" and type agent numbers. A name typed there is dropped without a word.
4. The page says it is installed. The dry run works. No agent has the tool, because the agent's own settings must list the connector too and no screen writes that.
5. There is no Edit. To change one agent, paste the whole thing again.

**Connect a database.** A dead end the first time.
1. Knowledge > Database > Add. The list of sign-ins is empty, with the words "Create a database credential in Settings → Credentials first" and no link. Leaving loses what was typed.
2. In Settings, choose from 425 types. "PostgreSQL" and "Postgres" are both there, and "MySQL" is there twice.
3. Back in the dialog, the kind of database starts as PostgreSQL whatever sign-in is chosen. With more than 20 credentials the new one may not be in the list. If adding fails, the reason is not shown.
4. The Test uses the SSL mode that was saved. The live PostgreSQL queries do not (`orchestrator/modules/nl2sql/connection.py:157`).

## 3. Goals

- A person who types the name of what they have finds where to connect it.
- Every connection ends in words: connected, refused, blocked, closed or still waiting.
- A switch, a tick, a badge or a test result is true, or it is not on the screen.
- From an app, a connector or an agent, a person can see who can use it.
- Someone who is not a developer can add their own API without reading JSON.
- **No agent gains or loses access without a person's click.** An upgrade alone changes nothing that an agent may do.

## 4. Rules

These are added to the five page rules of PRD-315, which still hold: no block on Tools moves, and the page stays within its limit of 3.0 screens (`e2e/browser/support/page-lengths/pages.ts:102`).

| Rule | What it means |
|---|---|
| **Say what is true** | A control that nothing enforces is not drawn. A state we do not know is called "not tested", never "failed" or "working". |
| **End in words** | Whatever a person starts ends in a sentence that says what happened and what to do next. |
| **Name who it reaches** | A connection says which agents can use it. An agent says what reaches it. Both read one answer from the server. |
| **Finish where you started** | A form can make what it needs. A person is never sent to another page and back. |
| **Ask before access changes** | Old data is shown for review. It is not enforced, and it grants nothing, until someone saves. |
| **One name** | People read "Tools & Integrations". The supplier's name is for whoever sets its key. |

## 5. Decisions (signed off 23 Dec 2026)

All eight maintainer decisions (**D1, D2, D3, D7, D10–D13**) and defaults (**D4–D6, D8–D9**) were approved as recommended by Dave on 23 December 2026 (`/grill-me`).

| # | Question | Decision |
|---|---|---|
| **D1. Approved (Dave, 23 Dec 2026)** | How does an agent say which apps it may use? Today no rows means every connected app, and unticking the last one means none. Both read "0 on of N", and there is no way back to every app. | A visible choice on the agent: **Every connected app**, or **Only the apps ticked here**. It writes the rows the rule in `orchestrator/core/composio/agent_apps.py` already reads: the first removes them, the second keeps at least one, switched off if need be. No agent changes until someone saves. |
| **D2. Approved (Dave, 23 Dec 2026)** | Should search stay on Tools when the app catalogue is off? It is hidden today on purpose, and a test holds that (`frontend/components/tools/__tests__/tools-page.test.tsx:614`, #1813). | Yes. The empty app lists stay hidden as #1813 asked. Search stays, because it will also find connectors, MCP servers, databases and channels, which such an install does have. |
| **D3. Approved (Dave, 23 Dec 2026)** | Should the 365 types nothing reads still be offered? | Hide them in the Add list only. Never switch a type off or delete it: a saved credential of a hidden type can still be opened, edited and deleted. The list comes from one map on the server. The 40 stay: `sshPassword` and `sftp` under SSH, the rest under "For an MCP server". |
| D4 | What happens to app switches saved before they worked? | They are never enforced. The page that saved them showed every switch as off, so a short list may be an accident. The dialog shows a review line until someone saves. |
| D5 | Do the switches stop Automatos' own jobs, such as cloud sync, dashboards and Socials? | No. Those run as the platform, not as an agent. The words are "Agents cannot use this", so the switch does not promise more. |
| D6 | Repair connectors that never reached their agents during the upgrade? | No. Show "Not reaching: Writer" and grant it when someone presses Save. |
| **D7. Approved (Dave, 23 Dec 2026)** | Live PostgreSQL queries ignore the saved SSL mode today. Applying it can stop sources that work now: Require or Verify that the server cannot meet, and Disable on a server that insists on SSL. Apply it? | Yes. Refuse, and say why. Never change the mode that was saved. Live queries follow the rules the Test has now, where Verify-CA checks the name as well. The release note says which sources may stop. |
| D8 | Who sees Add database? The server lets editors add one, but only owners and admins may read or test a credential, so an editor cannot finish. | Owners and admins. Others read "Ask an owner or admin". Letting editors pick a sign-in by name is a later question. |
| D9 | One merged list of everything connected? | Not here. It would undo the folds and order PRD-315 has just shipped. Try search first. |
| **D10. Approved (Dave, 23 Dec 2026)** | US-101 adds a block that every agent call to an app must pass. May it? | Yes. It only takes away. Owners and admins set it, as now, and nothing is blocked until one saves. |
| **D11. Approved (Dave, 23 Dec 2026)** | US-102 makes saving a connector write to the agents' own settings, which gives them its tools. May it? | Yes, for owners and admins only, as saving is now. MCP servers already work this way. |
| **D12. Approved (Dave, 23 Dec 2026)** | US-302.5 shows editors the names of connectors and MCP servers. Both lists need `workspace:manage` today. | Yes: the name, and whether it reaches this agent. The two lists stay closed to editors. |
| **D13. Approved (Dave, 23 Dec 2026)** | US-304 adds a route that turns a file into tools agents can call. It belongs to PRD-307's Wave 4, which is still a draft. Build that one route early? | Yes, for owners and admins only. US-304 waits for the answer; the rest of Wave 3 does not. |

## 6. Work

Three waves. Each is useful without the next. A story is one or two pull requests, to stay near the 400 changed lines `AGENTS.md` asks for.

| Wave | Stories | Needs |
|---|---|---|
| 1. Say what is true | 101 App switches · 102 Connectors reach the agents you name · 103 Database SSL · 104 The Credential Store | D10 for 101, D11 for 102, D7 for 103. 104 needs nothing. |
| 2. Every sign-in ends in words, and forms you can finish | 201 The sign-in · 202 Chat · 203 Add a database · 204 Forms and lists that load | No maintainer decision. 202 needs 201. |
| 3. One search, who can use it, add your own API | 301 One search · 302 Who can use it · 303 Only types something uses · 304 Add your own API | D2 for 301, D1 and D12 for 302, D3 for 303, D13 for 304. 302 and 304 need 102. |

File paths start at `frontend/components/` unless they start with `frontend/`, `orchestrator/` or `docs/`. *(new)* marks a file that does not exist yet.

### Wave 1: Say what is true

**US-101. App switches that work.** As an owner, I want a switch I turn off to stop my agents, so that I can trust it. *(needs D10)*

| # | Today | Done when | Start from |
|---|---|---|---|
| 101.1 | Saving writes `enabled_actions`, and only the dialog reads it back. | Saving writes a new `disabled_actions` list on the same workspace row. | `orchestrator/api/tools.py:456` |
| 101.2 | The executor checks the platform's block list, the app and the agent, never this list. | It refuses a switched-off action, right after its check of the agent's access. Not inside `validate_feature_access`, which is about one agent. It holds up to three names for one action: the one asked for, the catalogue's (`original_action`) and the rebuilt `APP_...` one. A match on any of them refuses. | `orchestrator/core/composio/tool_executor.py:736` |
| 101.3 | Agents are still offered the action. | It is left out everywhere actions are offered to a model: the per-action tools, the list inside `composio_execute`, the hints, and the names suggested after a failed call (both in `chatbot/service.py` and `tool_executor.py`'s `composio_action_not_mapped` suggestion lookup). | `orchestrator/modules/tools/services/composio_tool_service.py`, `orchestrator/modules/tools/tool_router.py:1067`, `orchestrator/modules/tools/services/composio_hint_service.py`, `orchestrator/consumers/chatbot/service.py:2181`, `orchestrator/core/composio/tool_executor.py:622` |
| 101.4 | A newly connected app shows every switch off. | Never saved means everything on, and it shows so. | `orchestrator/api/tools.py:416` |
| 101.5 | An old list looks as if it works. | "These switches were saved before they had any effect. Agents can use every action. Review and save." Expose the legacy-only review flag from `orchestrator/api/tools.py` alongside the actions list (or response header/wrapper compatible with existing callers). | `orchestrator/api/tools.py:397`, `tools/tool-details-modal.tsx` |

Acceptance:
- With Delete email off, an agent's call is refused by the single-action tool and by `composio_execute`, by each of its three names. The refusal says where to switch it on.
- A platform job that uses the same action still runs.
- If the list cannot be read, the agent's call is refused, not let through.
- An old `enabled_actions` list changes nothing for an agent before and after the upgrade.

**US-102. Connectors reach the agents you name.** As an owner with our own API, I want the agents I name to get the connector, and I want to change it later. *(needs D11)*

| # | Today | Done when | Start from |
|---|---|---|---|
| 102.1 | Installing writes the connector's row only. The agent's `partner_packs` must list it too. | Install, edit and remove set both sides in one transaction. MCP servers already do this; the two share one function. | `orchestrator/modules/tools/partner/store.py:188`, `orchestrator/modules/tools/mcp_out/agent_grants.py` |
| 102.2 | Agents are typed as numbers, and anything else is dropped. | The tick list of names that MCP servers use. | `tools/connector-pack-editor.tsx:50`, `tools/mcp-agents-field.tsx` |
| 102.3 | Nothing says an agent was missed. | "Not reaching: Writer" on the connector, until someone saves. | `orchestrator/api/partner_packs.py:74`, `tools/connector-installed-packs.tsx` |
| 102.4 | No Edit. | Edit opens the stored connector, filled in (backend exposes the stored pack definition via `_described()` or `GET /api/partner-packs/{name}`). The card names its connection and agents. | `orchestrator/api/partner_packs.py:74`, `tools/use-custom-connectors.ts` |
| 102.5 | If its credential was deleted, a connector still looks fine. | "No connection", with Choose. The route exists. | `orchestrator/api/partner_packs.py:220` |
| 102.6 | A module's connector looks like your own, says "0 agent(s)" and can be removed. | "From the module X", with no Remove. The server refuses it too (`DELETE /api/partner-packs/{name}` catches `PackError` cleanly instead of 500). | `orchestrator/modules/tools/partner/store.py:237`, `orchestrator/api/partner_packs.py:238` |

Acceptance:
- A test installs a connector for Writer through the route, then reads Writer's tools and finds it. Removing it takes it away.
- An unknown agent, or one that already has 10 connectors, is refused by name and nothing is saved.
- Upgrading grants nothing. Edit shows which agents Save will add before it is pressed.
- The MCP server tests pass unchanged.

**US-103. Database SSL is what you chose.** As an admin, I want live queries to use the SSL mode I saved, so that the Test and the real thing agree. *(needs D7)*

| # | Today | Done when | Start from |
|---|---|---|---|
| 103.1 | The PostgreSQL Test reads `ssl_mode`, then the older `ssl`. Live queries read neither, so the driver uses `prefer`: SSL if the server has it, no check of the certificate. MySQL reads its own field in both. | One function turns the saved value (including legacy boolean/free-text `ssl` values) into a mode. The Test (`asyncpg`) and the live connection (`psycopg2`) both use it, each through its own driver: for `psycopg2`, map `verify-ca` → `verify-full` (per D7), downgrade `verify-*` → `require` when `allowUnauthorizedCerts=True`, and pass `sslrootcert` pointing to the system CA bundle (e.g. `ssl.get_default_verify_paths().cafile` or `"system"` on libpq ≥ 16) so public-CA verification matches `asyncpg` on containers without `~/.postgresql/root.crt`. | `orchestrator/modules/nl2sql/connection.py:137`, `orchestrator/core/credentials/destinations.py:71` |
| 103.2 | A second PostgreSQL type has "allow unauthorised certificates", which live queries ignore. | It means the same in both. | `orchestrator/core/credentials/tester.py:206` |
| 103.3 | A refusal would read as a general failure. | "The server does not support SSL, and this sign-in requires it", and the like. | `orchestrator/modules/nl2sql/service.py:255` |

Acceptance:
- All six modes are proved against a real PostgreSQL server with SSL, one without, and one whose certificate is not trusted. The Test and a live query give the same answer in every case, including Disable on a server that insists on SSL: refused by both, with the reason.
- Reading the tables, asking a question and running a saved query all use it.
- The release note says that PostgreSQL sources which answer today can stop: Require where the server has no SSL, Verify where its certificate is not trusted, and Disable where the server insists on SSL. It asks people to press Test on each before upgrading.

**US-104. The Credential Store says what is true.** As an admin, I want a result, a use and a warning I can act on.

| # | Today | Done when | Start from |
|---|---|---|---|
| 104.1 | 404 types answer "Test failed", GitHub App and basic auth among them. Tools then counts them as not working. | "Not tested: there is no test for this type", and never a fault. For a type with no real test, a stored passed or failed is ignored when read, unless it is a failed read of the secret or came from a completed sign-in. | `orchestrator/core/credentials/service.py:746`, `orchestrator/api/credentials.py:266`, `orchestrator/api/partner_packs.py:115` |
| 104.2 | The three telemetry types pass if any value is there. | "Not tested", with a link to the datasource, whose own test is real. If the secret is held in AWS or Azure (PRD-309), Test does fetch it: "Read from the vault; sign-in not tested", for every type with no real test. A failed read stays a failure. | `orchestrator/core/credentials/service.py:674`, `:698` |
| 104.3 | On Tools, a connection that failed its test says "Not tested". | Failed and Expired have words of their own in both places, and the name links to the credential. | `orchestrator/api/partner_packs.py:112`, `tools/connector-types.ts` |
| 104.4 | "Not referenced by any integration yet", for a GitHub App, Shopify or LinkedIn credential in use. | Uses found by type are listed. For SSH, "Agents may use this". | `orchestrator/core/credentials/usage.py:128` |
| 104.5 | A database's "Used by" link goes back to the credentials page. | It opens the database. | `orchestrator/core/credentials/usage.py:96` |
| 104.6 | Deleting a database's sign-in also deletes the database source and all that was saved with it. The dialog says "NL2SQL artifacts" and "?force=true". | It names each loss: metrics, dimensions, saved query templates, training examples, benchmark results and query history. | `orchestrator/core/credentials/usage.py:188`, `orchestrator/api/credentials.py:632`, `settings/sections/credential-store/credential-delete.tsx` |
| 104.7 | Force-deleting one telemetry credential blanks the figures of every datasource in the workspace. | Only the tiles that used it (resolving dependent `(dashboard_id, feed_key)` pairs from dashboard definitions, since `dashboard_feed_values` has no `datasource_id` column), and the dialog says so. | `orchestrator/core/credentials/usage.py:143`, `orchestrator/services/dashboards/telemetry/datasources.py` |

Acceptance:
- A script goes through all 425 types and finds none that can store "failed" without a check having run. A secret that cannot be read counts as a check.
- Old rows: a basic-auth credential stored as failed and a telemetry one stored as passed, both by the old Test, read "Not tested" on both pages without anyone pressing Test. A failed vault read still reads Failed, and a later good read clears it.
- Each wording is tested against the server's real answer, not a made-up one.
- `?force=true` is on no screen.

### Wave 2: Every sign-in ends in words, and forms you can finish

**US-201. The sign-in.** As someone connecting an app, I want to be told how it ended, whatever happened to the window.

| # | Today | Done when | Start from |
|---|---|---|---|
| 201.1 | After five minutes: "window closed before it finished". A later success is ignored. | Wait the link's ten minutes. If the window is open, say "Still waiting for the sign-in". Accept a late success, and read the list again when the person returns to the page. | `frontend/hooks/use-connect-app.ts:30` |
| 201.2 | With the window blocked, the whole page goes to the sign-in and comes back to a silent Tools. Nothing reads `?error=connection_failed`. | Tools says connected, refused or not settled yet, by the app's name, and tidies the address. | `frontend/app/tools/callback/page.tsx:79` |
| 201.3 | The Socials button has its own code, drops the server's reason, and is drawn for people who may not connect. | It uses the shared hook, and says "Ask an owner or admin to connect". | `deliverables/socials/connect-toolkit.tsx` |
| 201.4 | "Connected and ready to use." | Says only what is true: "Notion is connected." Story 302 adds the agents. | `tools/composio-connection-message.ts:55` |
| 201.5 | "Connect it in Composio", "Settings > Composio", "Workspace → Tools & Accounts". The last two do not exist. | "Connect X on Tools & Integrations", with a link (and remove literal "Composio" from workspace-member modals such as `tools/tool-details-modal.tsx:141`). | `widgets/CodingCanvasWidget/RepoSelector.tsx:139`, `tools/tool-details-modal.tsx:141`, `orchestrator/api/workspace_github.py:49`, `orchestrator/services/result_substance.py:111`, `orchestrator/api/socials_targets.py:139`, `deliverables/socials/plans/`, `deliverables/socials/socials-voice-picker.tsx:153`, `deliverables/brand/brand-ai-tools.tsx:135`; under `orchestrator/modules/socials/`: `plan_health.py`, `plan_draft.py`, `media_tools.py`, `channel_adapters.py`, `recipes/voice.py`, `recipes/footage_routes.py` |

Acceptance: one test per ending (connected, refused, blocked, closed, slow, late) for each place that has a Connect button. A search for "in Composio" finds no sentence a member of a workspace can read.

**US-202. Chat.** As someone asking Auto for work, I want the way to fix a missing connection in the reply.

| # | Today | Done when | Start from |
|---|---|---|---|
| 202.1 | The connect card opens its window after the server answers, when browsers tend to block it. It then goes back to Connect without a word. | The window opens on the click, and a blocked one says "Allow pop-ups for this site". The agent's Tools tab already does this. | `onboarding/connect-app-card.tsx:198`, `agents/tools-picker/use-picker-connect.ts:65` |
| 202.2 | A call to an app that is not connected ends the turn on the executor's own sentence, agent number and all. | A plain sentence and the connect card. | `orchestrator/consumers/chatbot/service.py:2098`, `orchestrator/consumers/chatbot/turn_parts.py` |
| 202.3 | The forced stop returns before the call's result is recorded, so the card cannot know. | Record first, then stop. | `orchestrator/modules/tools/execution/tool_loop.py:473` |

Acceptance: 202.3 is proved in chat, the only caller that can force this stop (`on_tool_result`). Missions and Playbooks share the loop, so their tests are a regression check: nothing changes there. The test that holds the executor's own words (`orchestrator/tests/test_prd286_w5_detectors.py`) passes unchanged.

**US-203. Add a database in one place.** As an admin, I want to add my first database without leaving the dialog.

| # | Today | Done when | Start from |
|---|---|---|---|
| 203.1 | "Create a database credential in Settings → Credentials first." | New sign-in, inside the dialog, as telemetry has. What was typed stays. | `knowledge/AddDatabaseModal.tsx:276`, `tools/inline-create-credential.tsx` |
| 203.2 | The kind starts as PostgreSQL. | It follows the sign-in. | `knowledge/AddDatabaseModal.tsx:34` |
| 203.3 | Redis and MongoDB sign-ins are offered, and so is anything with "db" in its name. Each row ends in "()". | PostgreSQL and MySQL only, with the type's name. | `knowledge/AddDatabaseModal.tsx:53` |
| 203.4 | "Failed to create database source". | The server's reason. | `knowledge/AddDatabaseModal.tsx:148` |
| 203.5 | Credential rows are written to the browser's console. | They are not. | `knowledge/AddDatabaseModal.tsx:75` |
| 203.6 | Everyone sees Add. An editor is told there are no credentials when there are. | D8, in both places that draw the button. | `documents/sections/knowledge-head-actions.tsx`, `documents/sections/database-section.tsx` |

Acceptance: from an empty workspace, an admin adds a MySQL database without leaving the dialog. A failed Test keeps the form as it was.

**US-204. Forms and lists that load.** As an admin, I want to finish a form I started, and to know when a list failed to load.

| # | Today | Done when | Start from |
|---|---|---|---|
| 204.1 | Three pickers ask for credentials once and get the first 20. | One shared function reads them all. | `frontend/lib/api/credentials.ts:196`, `settings/sections/credential-store/use-credentials.ts:42` |
| 204.2 | Saving a telemetry datasource ten minutes after signing in answers "Confirm it's you" with nothing to press. | The same prompt credentials have, for save, delete and one-press connect. | `frontend/lib/api/datasources.ts`, `shared/credentials/use-credential-requests.ts` |
| 204.3 | On enterprise that prompt leaves the page, and the form is lost. | Ask when the form opens, before anything is typed; expose `step_up_max_age_minutes` (or expiry timestamp) on `GET /api/v1/auth/me` so the frontend does not hardcode 10 minutes. | `orchestrator/api/auth_web.py:83`, `frontend/lib/enterprise/step-up.ts` |
| 204.4 | Test, Edit and Delete are drawn on datasources for people who may not use them. | Only for owners and admins. | `tools/telemetry-datasource-cards.tsx`, `tools/developer-blocks.tsx:35` |
| 204.5 | Any failed read hides a developer block, as if it were not installed. For apps it says "No apps connected yet". | Hidden only when it is off here or not yours to see. Otherwise "Could not be loaded", with Try again. | `tools/use-mcp-connectors.ts:157`, `tools/use-custom-connectors.ts:149`, `tools/use-tools-page.ts` |
| 204.6 | Shopify's second secret says "leave blank if using shpat_", then must be filled in. | Optional for that kind of token. | `orchestrator/core/seeds/credential_type_overrides.py` |
| 204.7 | Bedrock's two lists, sign-in method and region, are empty (the seed puts them under top-level `"options"` instead of `"typeOptions": {"options": [...]}` which `field-row.tsx:42` reads). | Both use `"typeOptions": {"options": [...]}` so the choices render, and a test fails if any `type == "options"` field in the seed lacks non-empty `typeOptions.options`. | `orchestrator/core/database/credential_types_seed.json:14809`, `settings/sections/credential-store/field-row.tsx:42` |

Acceptance: a workspace with 25 credentials sees all 25 in each picker. A 500 from any of these lists shows words and Try again; a 403 or 404 hides the block.

### Wave 3: One search, who can use it, add your own API

**US-301. One search.** As anyone, I want to type what I have and be taken to where it connects. *(needs D2)*

| # | Today | Done when | Start from |
|---|---|---|---|
| 301.1 | Search covers apps. | It also finds connectors, MCP servers and datasources on the page, by name. | `tools/use-tools-page.ts`, `tools/search-results.tsx` *(new)* |
| 301.2 | "postgres", "telegram" and "openai" find nothing useful. | "Somewhere else" names the place and opens it: Knowledge, Channels, Models. | `tools/other-places.ts` *(new)*, `frontend/lib/tools/links.ts` |
| 301.3 | No match is a dead end. | "Not listed? Add your own API", with the typed name carried over. If connectors are off on this install, it says so. | `tools/catalogue-section.tsx` |
| 301.4 | With the catalogue off, search goes and nothing says why, while the intro still promises Slack and Stripe. | Search stays, and the intro names what this install has. | `tools/tools-dashboard.tsx:87`, `tools/tools-header.tsx:25` |

Acceptance: "postgres", "telegram", "openai", "prometheus" and the name of an installed connector each lead to the right place, with the catalogue on and off. `/tools?q=postgres` opens with the search filled in. An editor is not sent to a page they may not open.

**US-302. Who can use it.** As an owner, I want to choose who uses a new app, and to see on an agent everything that reaches it. *(needs D1, and D12 for 302.5)*

| # | Today | Done when | Start from |
|---|---|---|---|
| 302.1 | The server lists only agents with the app ticked, and leaves out those that use every app. | One function answers "who can use this app", ticked or by having every app. `agents_by_app` keeps its meaning, because Needs connecting reads it. | `orchestrator/core/composio/agent_apps.py`, `orchestrator/core/composio/workspace_apps.py:106` |
| 302.2 | After connecting, nothing asks. | "Which agents should use it?", with those that already can shown as such. | `tools/use-tools-connect.ts` |
| 302.3 | The app's card and popup name no agent. Disconnect says "No agent has Gmail assigned" while several use it. | All three name them. | `tools/connected-app-card.tsx`, `tools/copy.ts:84` |
| 302.4 | An agent that may use every app reads "This agent has no app on". One tick takes the rest away. | The choice in D1, with a warning before the first tick. | `agents/tools-picker/picker-copy.ts:20`, `orchestrator/api/agents.py:489` |
| 302.5 | An agent's Tools tab leaves out connectors and MCP servers. | A read-only card: name, and whether it reaches this agent, fed by a read-only agent-scoped backend seam accessible to editors while keeping `/api/partner-packs` and `/api/mcp-connectors` gated on `workspace:manage`. No addresses, no credential ids. | `orchestrator/api/agents.py`, `agents/page/tabs/tools-tab.tsx` |
| 302.6 | Auto can assign an app that is not in the catalogue, which also ends that agent's use of every app. | Refused, with the closest names. | `orchestrator/modules/tools/discovery/handlers_assignments.py` |

Acceptance: the four states of an agent (no rows, all off, some on, and back to every app) are tested on the server and on the page. Needs connecting gives the same answers as before. An editor can read the card in 302.5, and is still refused both lists behind it.

**US-303. Only the types something uses.** As an admin adding a credential, I want to be offered only what will work. *(needs D3)*

| # | Today | Done when | Start from |
|---|---|---|---|
| 303.1 | One list of 425, with no word on what uses them. | One map on the server says what reads each type. The Add list is grouped by use: connectors, databases, telemetry, SSH (`ssh_credentials`, `sshPassword`, `sftp`), shops and social, MCP servers. | `orchestrator/core/credentials/type_uses.py` *(new)*, `settings/sections/credential-store/credential-add.tsx` |
| 303.2 | A model key saved here passes its test, and on a shared install agents never use it. | Model types are offered only where they are read. Elsewhere, one line links to Settings > Models. | `orchestrator/core/llm/install_credentials.py` |
| 303.3 | Slack, Stripe and the like are offered as credentials nothing reads. | Typing one points to Tools or Channels. | `settings/sections/credential-store/copy.ts:26` |
| 303.4 | Add a connection offers six kinds. A connector accepts three; client certificates and AWS roles are used by nothing. | Only kinds with a use, each described by what it is for. | `tools/connector-credential-form.tsx:36` |

Acceptance: a test compares the map with the names the code looks for, and fails when either gains one the other lacks. Another checks that each type under SSH has the fields the SSH tool reads. Saved credentials of all 425 types still open, edit and delete.

**US-304. Add your own API.** As someone with an API and no wish to write JSON, I want to upload its description and tick what agents may do. *(needs D13)*

| # | Today | Done when | Start from |
|---|---|---|---|
| 304.1 | The converter is a command-line script. | It is a module the script and the route share. | `orchestrator/scripts/import_openapi_pack.py`, `orchestrator/modules/tools/partner/openapi_import.py` *(new)* |
| 304.2 | No route. | `POST /api/partner-packs/import-openapi`, as PRD-307 §4.4 describes: JSON or YAML, OpenAPI 3.x, for owners and admins, only where connectors are on. It is added to the route and audit lists. | `orchestrator/api/partner_packs.py`, `orchestrator/reports/route-manifest.json`, `orchestrator/reports/audit-coverage.json` |
| 304.3 | The converter stops at 20 operations without a word. | The form says the limit and how many the file has, and the person ticks which. | `orchestrator/scripts/import_openapi_pack.py:203` |
| 304.4 | "Pack JSON (v1 or v2)". | Four steps: file, what agents may do, sign-in, agents. Each operation says "only reads" or "changes things". JSON stays under Advanced. | `tools/connector-pack-editor.tsx:61` |

Acceptance: a person adds an API from a file and an agent calls it, without seeing JSON. The route limits the file's size, loads YAML safely and never fetches an address found in the file. A file with 60 operations says so before saving.

## 7. Not in this PRD

- **Sign-in with OAuth for your own API**, and renewing it. The server half exists and no screen uses it. US-303 stops offering the type until one does. This is the first thing to do next.
- Showing which account is connected, changing it, or choosing how to sign in. The page has no account name to show today.
- App triggers. They are listed, and no screen can use one.
- Vault references, the Environment label and expiry dates: PRD-309's area.
- Checking apps before a Playbook or Mission starts, and running work again after a reconnect.
- One merged list of everything connected (D9), and switches that also stop the platform's own jobs (D5).

## 8. Risks

| Risk | What we do |
|---|---|
| Old switched-off actions stay usable until someone reviews them (US-101). | The dialog says so. The release note names it. |
| A PostgreSQL source stops when its saved mode is applied: Require, Verify or Disable (US-103). | It refuses with the reason, and the release note comes first. |
| Saving an old connector gives access to agents that never had it (US-102). | The form names them before Save. |
| A mistake in the app choice widens or removes access (US-302). | Four-state tests on the server. No migration of rows. |
| The type map hides something a person needs (US-303). | Hidden in the Add list only, and a test ties the map to the code. |
| The change to the shared tool loop (US-202) reaches Missions and Playbooks, which do not use the forced stop. | A regression check on both, in the same pull request. |
| Several stories edit the same connector files. | 102, 204, 304 in that order, never at the same time. |

**Reach.** Custom connectors and telemetry are off by default (`PARTNER_TOOLS_ENABLED`, `DASHBOARD_TELEMETRY_ENABLED` in `orchestrator/config.py`) and on in `deploy/kind/enterprise/values.yaml`. US-102 and US-304 help only installs that turn them on.

## 9. How we will know

| Question | Measure |
|---|---|
| Do the switches work? | A switched-off action is refused in a test on a real connected app, before Wave 1 is called done. |
| Can a new person finish? | Three people who have not seen the page each connect an app, a database and an API of their own. We write down where they stop. Do it before Wave 2 and after Wave 3. |
| Do we still offer what nothing reads? | The script in section 1, run over the Add list, prints 0 for the last figure. |
| Is anything left "Not reaching"? | Zero on our own workspaces two weeks after Wave 1. |

No usage figures are given here because none were taken. How many workspaces have old switch lists, connectors that reach nobody, or databases saved as Require, Verify or Disable is not known.

## 10. Open questions

| # | Question | Default if nobody answers |
|---|---|---|
| Q1 | Where are connectors and telemetry on today, hosted included? | Treat both as off, and do 101, 103 and 104 first. |
| Q2 | "Only the apps ticked here", when the workspace has no app yet: there is no row to keep. | Offer the choice once an app is connected. |
| Q3 | Should new actions the catalogue adds later start on? | Yes, as today, and the dialog says so. |
| Q4 | A private certificate authority for a database has nowhere to be entered. | Verify checks public authorities, as the Test does now. The refusal says so. A field for it is a separate issue. |
| Q5 | Should the list of 40 be shorter? | Leave them until we know which are used. |
