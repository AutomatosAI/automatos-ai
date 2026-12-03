# PRD-290: What a module brings — its agents and Playbooks, its room kinds, and records an agent can use

**Status:** Draft for review, 3 Dec 2026. Nothing is built. Decisions D1 to D9 (§8) each carry a recommendation, and the recommendation stands unless the owner changes it.
**Owner:** Gerard · **Reviewer:** Dave
**Grounded on:** `automatos-ai` `main @ 3fd579905`, read on 3 Dec 2026. 290 is the next free number (`PRD-288` is in review). Also read: `automatos-enterprise` `main @ 3bdad02` (`docs/module-standard.md`, ENT-013).
**Labels:** **[T]** read in code at `3fd579905`; **[E]** read in `automatos-enterprise` at `3bdad02`; **[I]** intended, to be confirmed during build; **[?]** open for decision.
**Relates to:** `PRD-288` (the module host), `PRD-289` (team chat), `PRD-270` (Marketplace bundles), `PRD-275` (partner packs). In `automatos-enterprise`: ENT-013 (the module standard) and ENT-014 (a module's cluster reader).
**Type:** Extension. The module host, records, described pages, rooms and the shared installer all exist. This PRD joins them.

---

## 1. Introduction

A module can be added to an install and switched on in a workspace. Switching it on does two things: it mints the module's key, and it records that the module is on **[T]**. Its records and its described pages then work.

Everything else a module lists is accepted and never read. A module cannot bring an agent. It cannot give a room a kind of its own. An agent cannot read or write a module's records. And a module with a program of its own cannot be switched on at all on an install with no licence code.

The first real module needs all four. It is specified outside this repository, and nothing here is particular to it: every change below is one any module can use.

---

## 2. What exists today

| Area | Today | Where |
|---|---|---|
| Switching a module on | Mints its key, sets it on, writes one audit row. Installs nothing | `orchestrator/services/module_host/switching.py:97-121` **[T]** |
| The sockets a manifest may name | Ten. Core reads three of them: `records`, `screens` and `service` | `services/module_host/manifest.py:48-60` **[T]** |
| Who may use a module | A provider registered at start-up, then the hosted plan's list, then core's default: a module made only of data parts | `services/module_host/entitlement.py:1-20, 105-109` **[T]** |
| Installing an agent or a Playbook | From a Marketplace row, by reference. A second install finds the first | `services/package_installer.py:212, 313, 423` **[T]** |
| A bundle document | Becomes a Marketplace row, which every workspace on the install can then see | `services/marketplace_bundles/import_agents.py:110` **[T]** |
| Where an agent came from | The row it was cloned from, and that row's owner | `core/models/core.py:311-314` **[T]** |
| An installed agent's model | Chosen for the install, including one locked to a single provider | `services/agent_install_model.py` **[T]** |
| Module records | Served to a person with the module's permission keys, and to the module's own key | `api/module_records.py`, `services/module_host/records/access.py` **[T]** |
| Agent tools for a module | Read a page, change a page. Nothing for records | `modules/tools/discovery/actions_module_pages.py:62, 84` **[T]** |
| A room's kind | `channel` or `standup`. The model says a module may add one; the request refuses any other | `core/models/rooms.py:43-46`, `api/rooms_models.py:91-96` **[T]** |
| Who makes a room | A person. No agent tool and no key can | `api/rooms.py:72-87`, `api/rooms_common.py` **[T]** |
| A page's button | Runs a record action, or opens another page of the module | `services/described_pages/catalogue.py` **[T]** |

---

## 3. What stops the first module today

| # | Fact | Where |
|---|---|---|
| B1 | Switching on installs nothing. Seven sockets are accepted and never read | `switching.py:97-121`, `manifest.py:48-51` **[T]** |
| B2 | No installer takes a document. Each takes a reference to a Marketplace row | `package_installer.py:212, 313` **[T]** |
| B3 | A document imported as a Marketplace row is offered to every workspace on the install | `import_agents.py:110` **[T]** |
| B4 | No agent tool reads or writes a module's records | §2 **[T]** |
| B5 | A room's kind must be one of core's two | `api/rooms_models.py:91-96` **[T]** |
| B6 | A module with a service or built-in part is refused wherever no provider is registered and no plan lists it. So a module with a program of its own cannot be switched on, and cannot get its key | `entitlement.py:105-109` **[T]** |
| B7 | A page cannot point at a room or a board ticket | §2 **[T]** |
| B8 | The manifest's list of sockets is closed, and has no word for a set of named reads | `manifest.py:48-51` **[T]** |

---

## 4. Goals and non-goals

### Goals

- **A module brings its agents and Playbooks.** Switching it on puts them in the workspace, and switching it off stops them.
- **An agent can use a module's records,** as the person who asked, under the rules the routes already hold.
- **A module gives a room a kind,** with the agents that belong in it.
- **The person who runs an install can allow a module that has a program of its own,** without licence code.
- **Nothing a workspace changed is overwritten by an upgrade,** and nothing is deleted by switching off.

### Non-goals

- **A module key that raises a notification, writes an audit event of its own, or asks for an approval.** The first module needs these for its second slice, and they are built with it (D8).
- **Installing a module's partner packs.** No module needs it yet (D9).
- **Automatos Go.** It has no code for modules today **[T]**.
- **An agent that makes a room.** A person makes the room; §5.4 only fills it.
- **Any module.**

---

## 5. Design

### 5.1 The operator's list (Wave 1)

One setting, `MODULES_ALLOWED`: the ids of modules the person who runs the install allows, although they have a service or built-in part **[I]**.

- **The order of answers does not change.** A registered provider answers first, then the hosted plan's list, then core's default **[T]**. The list widens the default only.
- **It is set where the install's other settings are:** `config.py`, and the chart's values.
- **The Modules screen says why** a module is allowed: by a provider, by the plan, by the operator's list, or because it is made only of data parts.

Why it belongs in open core: the standard lets a customer build a program for its own install **[E]**, and today core would refuse to switch it on (B6). A check in open code protects nothing that is sold; what is sold ships in its own images (D1).

### 5.2 A module's agents and Playbooks (Wave 1)

**Which parts.** A `marketplace-item` part of data form. It lists agent and Playbook bundle documents (JSON) of the format the Marketplace already checks **[T]**, and `SKILL.md` files, which is how a skill travels. A file is a skill when the last segment of its path is exactly `SKILL.md`. Its frontmatter: `name` (required), `description`, `version`, `category`, `tags`, and `agents`: the externalIds of the module's own agent documents and/or `auto`. A plugin document in a module is refused.

**When the package is added.** Each agent and Playbook document is checked with the Marketplace's own check, and core's static scan runs on each `SKILL.md`. A document that fails, or a skill with a critical finding, refuses the package, with the file's name.

**When the module is switched on,** in the same transaction as the key:

1. **The module's own source row.** Each document becomes a row owned by the module (`owner_type` `module`, `owner_id` the module's id), through the importer bundles already use **[T]**. A row owned by a module is never listed in the Marketplace (B3).
2. **The workspace's copy.** The shared installer clones it into the workspace, and finds an existing copy first, so switching on twice adds nothing twice **[T]**.
3. **The model** is chosen as for any installed agent **[T]**.
4. **A module's skills** are enabled for the workspace and given to the agents each `SKILL.md` names. A skill may name Auto, so a module can teach Auto its own part.

- **Where it came from.** An agent's module is the owner of the row it was cloned from. No new column **[I]**.
- **Shown first.** Before switching on, the person sees the agents and Playbooks that will be added, beside the key's scopes.
- **The quota.** On the hosted service a module's agents count against the plan's agents. Past it, switching on is refused with what to free (D3).

**When the module is switched off.** Its agents and Playbooks in that workspace are paused. They cannot run or be mentioned. Nothing is deleted. Switched on again, they resume.

**When the package changes.** A workspace's copy is never overwritten, which the installer already holds for Playbooks **[T]**. The Modules screen says a newer default exists, and offers a comparison and a replacement for each one. It is the rule module pages follow (`PRD-288` D10).

**When the package is removed.** The copies stay, paused, and say their module is no longer on this install.

### 5.3 Records an agent can use (Wave 1)

Four tools, offered to an agent while the module is on in its workspace:

| Tool | What it does |
|---|---|
| `platform_list_module_records` | Lists a type's records, with the filters the route takes |
| `platform_get_module_record` | Reads one. With `wait_seconds` and a field, it waits until that field leaves a named value, or the time runs out |
| `platform_create_module_record` | Creates one |
| `platform_change_module_record` | Changes fields, or runs a declared action |

- **As the person who asked.** Each tool applies the access the routes apply **[T]**, with that person's permission keys. An agent gains nothing its asker lacks.
- **Who writes.** Any agent lists and reads. Only the module's own agents and Auto create and change (D6, §11).
- **The same record.** A write through a tool writes the audit row a route's write does **[T]**, naming the agent.
- **Data, never instruction.** A record's values reach the model marked as data from a record, as text from outside is marked.
- **Sensitive fields** are withheld by the rule the routes hold **[T]**.
- **In a room,** the tools follow the room's turn rules: a run set to happen later is read-only **[T]** (`core/security/room_turn.py`), so it creates and changes nothing.
- **Bounded.** A turn makes at most `MODULE_RECORD_TOOL_WRITES_PER_TURN` writes (20 unless set). A wait is at most `MODULE_RECORD_WAIT_MAX_SECONDS` (60 unless set), holds no database transaction, and says plainly when it timed out.

The wait is what lets a module's program do slow work for an agent. The agent creates a record that asks, the program answers by changing it with its own key, and the agent reads the answer. The agent never calls the program, as a page never does (`PRD-288` D3).

### 5.4 A module's room kinds (Wave 2)

A new socket word, `rooms`, of data form. Its file is `automatos-room-kinds/v1`:

```json
{
  "format": "automatos-room-kinds/v1",
  "kinds": [
    {"name": "review", "label": "Review", "agents": ["<externalId of one of the module's agent documents>"], "auto": true}
  ]
}
```

- **The kind's name** is `<module id>/<name>`, which fits the column **[T]** (`ROOM_KIND_MAX`, 64).
- **Making a room.** The request accepts a module's kind while that module is on in the workspace. Core then adds the kind's agents, and Auto when it says so, as members, where each may be one **[T]** (`services/rooms/eligibility.py`). The room's limits apply.
- **The Rooms page** offers the kinds of the modules that are on.
- **A person still makes the room.** Nothing here lets an agent, a key or a job make one.
- **Switched off.** No new room of that kind. A room that exists stays readable, and its module's agents are paused (§5.2).

### 5.5 Two socket words (Wave 2)

| Word | Form | Core's part |
|---|---|---|
| `rooms` | Data | Reads it (§5.4) |
| `toolset` | Data | Checks the file is listed and whole, and does nothing else. The format belongs to the program that serves it, in the customer's cluster (ENT-014 **[E]**) |

The manifest's rule for every part holds: the file is listed with its digest, and core never adds a field to it **[T]**.

### 5.6 A page can open a room or a ticket (Wave 2)

A `Button` may open a room or a board ticket whose id is held in a field of the record the page shows:

```json
{"id": "to-room", "component": "Button", "label": "Open the room", "open": {"room": {"field": "room"}}}
```

- **Core checks the viewer may open it.** A person who is not a member of the room does not see the button.
- **Nothing scripted.** The page names a field, never an address.

### 5.7 Settings

Through `config.py`, and listed in the config surface: `MODULES_ALLOWED` (empty), `MODULE_RECORD_TOOL_WRITES_PER_TURN` (20), `MODULE_RECORD_WAIT_MAX_SECONDS` (60).

### 5.8 Fields a module's program owns, defaults, and who made a record (Wave 2)

Three additions to a field of `automatos-records/v1`:

```json
{"name": "state", "label": "State", "type": "choice", "choices": ["new", "answered"], "required": true,
 "written_by": "module", "default": "new"},
{"name": "answer", "label": "Answer", "type": "long_text", "written_by": "module"},
{"name": "made_by", "label": "Made by", "type": "maker"}
```

- **`"written_by": "module"`.** Optional; `module` is its only value. Only the module's own key (scope `records:write`) writes the field. A create or a change by anyone else, a person through the routes or an agent through `platform_create_module_record` and `platform_change_module_record`, whose data names the field is refused with a sentence naming the field (the routes' 422; the tools return the same sentence). A declared action's `set` may name the field, and running the action stays under the action's key.
- **`"default": <value>`.** Optional. Core writes it when a create leaves the field out, whoever creates. The value must fit the field, checked when the package is added, which refuses the file naming the field. A field that is `required` and `written_by` the module must have a default, or the package is refused. A change to a record stored without a required field that has a default writes that default, whoever changes the record and whichever field they change, so a module that adds such a field in an upgrade reads the default, not an absent value, once a stored record is next changed.
- **The field type `maker`.** Core fills it on create from the caller, and data naming it, on a create or a change, from anyone, the module's key included, is refused naming the field. Never `required`, never `written_by`, never a `default`, never set by an action; `sensitive` as any field. The stored value is `{"by": "person"|"agent"|"module", "person": <user id or null>, "agent": <agent id or null>, "module": <module id or null>}`: a person, with their id; an agent's tool call, with the agent's id and the person it acts for; the module's key, with the module's id.
- **Reading it.** Served as stored, plus `names: {"person", "agent"}`: the person's display name while they are active in the workspace, and the name of an agent of the workspace, else null. A described page shows it as plain text: "Kube for Ana Silva", "Ana Silva", "the module". It is neither a filter nor a sort. The export and the audit row of a create carry the value as stored.
- **An upgrade** that adds any of these to a type rewrites no stored record, and a record stored before a `maker` field existed reads without it.

---

## 6. Waves and user stories

Every story ships with the test that fails without it. CI is the gate. Wave 1 is enough for a module whose agents work in an ordinary room.

### Wave 1 — Agents, Playbooks and records for agents

- **US-101: The operator's list.**
  - [ ] A module with a service part is refused by default, and allowed when `MODULES_ALLOWED` names it.
  - [ ] A registered provider and a plan's list still answer first. A test holds the order.
  - [ ] The module list gives the reason a module is allowed.
- **US-102: A module's agents and Playbooks arrive.** As a workspace manager, I want a module's agents to be there when I switch it on, so that I do not build them by hand.
  - [ ] A package whose agent or Playbook document fails the Marketplace's check, whose `SKILL.md` has no `name` or a critical scan finding, or which lists a plugin document, is refused, naming the file.
  - [ ] Switching on adds each agent and Playbook to the workspace once. Switching on again adds none.
  - [ ] A row owned by a module is in no Marketplace list, in any workspace.
  - [ ] The agents and Playbooks to be added are shown before the switch, with the scopes.
  - [ ] An installed agent's model follows the install's rule, on an install locked to one provider too.
  - [ ] A module's skills (its `SKILL.md` files) are enabled, and given to the agents each names, Auto included.
  - [ ] Past the plan's quota, switching on is refused and changes nothing.
- **US-103: Off, changed and removed.**
  - [ ] Switched off, the module's agents and Playbooks cannot run or be mentioned, and every one is still there. Switched on, they run again.
  - [ ] A newer package leaves a workspace's copy as it is, says a newer default exists, and offers a comparison and a replacement.
  - [ ] Removing the package deletes no copy.
- **US-104: Records an agent can use.**
  - [ ] Each of the four tools returns what the route returns for the asker, and is refused where the route refuses the asker.
  - [ ] A write through a tool writes the audit row, naming the agent.
  - [ ] A sensitive field is withheld from an asker who may not change the type.
  - [ ] A record's text reaches the model marked as data.
  - [ ] A run set for later in a room is refused a write.
  - [ ] A wait returns when the field changes, and says so when the time runs out. No transaction is held while it waits.
  - [ ] Past the writes allowed in one turn, a write is refused.

### Wave 2 — Room kinds, two socket words, and a page that opens a room

- **US-201: A module's room kinds.**
  - [ ] A manifest may list a `rooms` part. A file off the format refuses the package.
  - [ ] A room of a module's kind is made only while the module is on, and gets the kind's agents and Auto as members.
  - [ ] An agent the kind names that is not in the workspace, or is paused, is left out and reported.
  - [ ] With the module off, no room of the kind is made, and a room that exists is still read.
- **US-202: Two socket words.**
  - [ ] The manifest accepts `rooms` and `toolset`, each of data form only.
  - [ ] A `toolset` part's file is checked against its digest, and nothing in core reads it.
- **US-203: A page opens a room or a ticket.**
  - [ ] A button that names a record's field opens the room or ticket whose id the field holds.
  - [ ] A viewer who may not open it does not see the button.
- **US-204: A module's program owns some fields; a record says who made it** (§5.8).
  - [ ] A person whose role holds the type's change key is refused a create or a change that names a `written_by: module` field, with a sentence naming it, and nothing is written.
  - [ ] The same through `platform_create_module_record` and `platform_change_module_record`.
  - [ ] The module's key writes the field, and a declared action that sets it runs.
  - [ ] A create that leaves out a field with a default gets the default, for a person, an agent and the module's key.
  - [ ] A default that does not fit its field refuses the package, naming the field. A field that is required and `written_by` the module with no default refuses it too, and so does a `maker` field that is required, `written_by` or has a default.
  - [ ] A `maker` field holds the caller: a person, an agent with the person it acted for, the module for its key. No caller sets it.
  - [ ] A read serves the maker value with the names it points at in the workspace; a described page shows it as plain text.
  - [ ] An upgrade that adds these to a type leaves stored records readable and unchanged.
  - [ ] The export and the audit row of a create carry the maker value as stored.

---

## 7. Changes that need the maintainer's yes

AGENTS.md asks for a maintainer's yes before these:

- **Who may use a module.** The operator's list changes core's default answer.
- **Quotas.** Agents added by switching a module on count against a plan.
- **Tools that write.** Two of the four record tools change data.
- **A new owner of an agent row,** `module`, and what the Marketplace lists.

---

## 8. Decisions

Each recommendation stands unless the owner changes it.

| # | Decision | Recommended |
|---|---|---|
| D1 | May the operator allow a module that has a program of its own? | Yes, by naming it. A provider and a plan's list still answer first |
| D2 | How a module's agents arrive | Through the Marketplace's check and the shared installer, from a source row the module owns. No second installer |
| D3 | Do a module's agents count against a plan's quota? | Yes. Switching on is refused past it |
| D4 | What switching off does to them | Pauses them. Nothing is deleted |
| D5 | What an upgrade does to a workspace's copy | Nothing. A newer default is offered, as for pages |
| D6 | Whose access an agent has on records, and which agents write them | The asker's. No access of the agent's own. Any agent reads a module's records; only the module's own agents and Auto create and change them |
| D7 | Who makes a room of a module's kind | A person. Core fills it with the kind's agents |
| D8 | A module key that notifies, writes its own audit events, or asks for an approval | Built with the first module's second slice, not here |
| D9 | A module's partner packs | Not here. Built when a module needs one |

---

## 9. How we will know it worked

- **A module needs no hand work.** Switching the first module on puts its agents in the workspace, and a room of its kind opens with them in it.
- **An agent's reach is its asker's.** No test finds a record an agent read that its asker could not.
- **Nothing is lost.** Switching a module off and on leaves every agent, Playbook and record as it was.
- **A program of the customer's own can be switched on** with one setting, and nothing else in the install changes.

---

## 10. Not checked

- Nothing was run. Every **[T]** is a read of the code at `3fd579905`.
- That the bundle importers can write a row owned by a module without change. They write rows owned by the Marketplace today.
- What pausing an agent takes. The agent's own active flag was not traced through every place that starts one.
- How a plugin's skills reach Auto. The path that gives a system agent a workspace's skill was not read.
- The quota check's wording and where it runs for a package install.
- Whether the Rooms page and the page renderer need anything from the theme SDK for §5.4 and §5.6.

---

## 11. As built: Wave 1 (3 Dec 2026)

Where the build differs from §5 and §8, this section holds. The owner may change any of it.

- **A module's skill travels as a `SKILL.md` file, not a plugin document** (changes §5.2 and US-102's plugin box). A plugin document carries no skill text, and its required `scan` is Automatos Cloud's verdict, which a module author cannot honestly write. So a `marketplace-item` part lists agent and Playbook bundle documents (JSON) and `SKILL.md` files. A file is a skill when the last segment of its path is exactly `SKILL.md`. Its frontmatter: `name` (required), `description`, `version`, `category`, `tags`, and `agents`: the externalIds of the module's own agent documents and/or `auto`. Core's static scan runs when the package is added; a critical finding refuses the package, naming the file. A plugin document in a module is refused.
- **On switch-on** a skill becomes a workspace skill (`skill_source` `module`, the module's id in its metadata), enabled and given to the agents it names. A name the workspace already holds refuses the switch with a sentence. **Switched off,** the module's skills are switched off too, and switching on again turns back on only the ones the module turned off.
- **Pausing.** An agent copy's status becomes `paused` (a new value of the agent status). One setter changes an agent's status for every writer, and it refuses any runnable status for a copy whose module is off or gone. A Playbook copy has no status: it cannot start while its module is off. Guarded run paths: an agent chosen in chat, a ticket's assignee (create and change), the board's claim, heartbeat, proactive check-ins, scheduled tasks, every Playbook start, and the agent factory's activation.
- **A migration** widens the owner checks on `agents` and `workflow_recipes` to allow `module` (`prd290_w1_module_owner_20261203`). Its downgrade deletes nothing.
- **Shown first** lists, per agent, the apps and plugins it carries and whether it brings its own prompt; per skill, the agents it is given to, saying so when it is Auto.
- **A newer default** is replaced through `POST /api/modules/{module_id}/defaults/{kind}/{key}/replace`, for a workspace manager with step-up, only while the module is on.
- **The record tools** act only for a person: a run with no person (board dispatch, a Mission, a heartbeat) is refused, and a room's later run refuses all four, reads included. An agent answering another agent's ask in a room acts as the person whose message started the chain. Writes are counted per agent turn; a run with no turn is counted per person over ten minutes.
- **Who writes a module's records** (D6). Any agent lists and reads them. Only the module's own agents (the agents it brought into this workspace when it was switched on) and Auto create and change them, still with the role of the person who asked and within the turn's limit. Any other agent's write, or a write that names no agent, is refused before anything is read or counted, with the sentence "Only {module}'s own agents and Auto can change its records. Ask one of them, or change it on the module's page." The tools stay listed for every agent while a module is on, since the listing is decided per workspace; the refusal is where an agent learns it cannot write.
- **The operator's list** reaches the module list as a reason: `provider`, `plan`, `operator` or `data_only`.
- **The bytes a module's signature signs live in a standalone file**, `orchestrator/services/module_host/signed_bytes.py`: `SIGNATURE_FORM`, `signed_payload(manifest)` (`{form, id, version, digest}`) and `signed_bytes(manifest)` (that payload's canonical text, as ASCII). It imports only the standard library, `module_host/manifest.py` (and what that imports) and `themes/digest.py`, which now holds the one canonical-text rule (`canonical_text`: JSON, sorted keys, no spaces, ASCII only) that theme and module signatures share. So a tool that runs the manifest check on its own can make the exact bytes a signer signs. `module_host/signature.py` and `themes/signing.py` re-export these names.
- **A signing key says what it signs.** An entry of the keys file (`orchestrator/services/themes/data/signing-keys.json`) may carry `signs`: a non-empty list of `themes` and `modules`, each once. An entry without it signs themes only, so the shipped theme key signs themes only. A malformed `signs` makes the file refuse to load, like any other bad entry. Every signature check names its kind (`signature_verify.verify(..., kind=...)`): a theme's signature is checked only against keys that sign themes, a module's only against keys that sign modules, and a module's stored signer counts only while its key still signs modules. A key that verifies a module's signature but does not sign modules counts as no key: the module is refused, and in the `automatos` namespace it is not taken.
- **Sign a module** (`.github/workflows/sign-module.yml`) signs a manifest with Automatos's module key, run by hand, in three jobs. *prepare* (no secrets) reads the manifest with core's check (`orchestrator/scripts/sign_module.py`), refuses anything that is not a module's manifest, not in a namespace Automatos signs for, or not at the optional `expect_digest`, and shows who started the run, the id, version, digest, what the module asks for and the exact signed text. *sign* runs on `main` only, in the `module-signing` environment (a required reviewer approves it); it checks out only `orchestrator/scripts/module_signer.py` and installs only cryptography by hash, so the key is never in a process that loaded core, and signs the text only if it is canonical, in an `automatos` namespace and at the approved digest. *verify* (no secrets) re-reads the manifest, requires its signed text to be the one signed, and keeps the envelope only when core's own `verify(..., kind=modules)` verifies it by an active key marked `"signs": ["modules"]`. It returns `signature.json` (the envelope) and `signed.json` (`{id, version, digest}`). The key's setup: [docs/module-host/signing-a-module.md](../module-host/signing-a-module.md).
