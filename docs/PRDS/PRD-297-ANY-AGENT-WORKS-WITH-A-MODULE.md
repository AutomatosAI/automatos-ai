# PRD-297: Any agent can work with a module — a module's tools, a room kind's crew, and work handed on from a room

**Status:** Draft for review, 9 Dec 2026. Nothing is built. Decisions D1 and D2 (§8) are the owner's, of 9 Dec 2026. D3 to D9 each carry a recommendation, and the recommendation stands unless the owner changes it. Reviewed by Dave on 9 Dec 2026: his four points are in §5.4, §5.6, §5.7 and §10.
**Owner:** Gerard · **Reviewer:** Dave
**Grounded on:** `automatos-ai` `main @ 990ee35db`, read on 9 Dec 2026. 297 is the next free number (no open pull request, remote branch or local worktree holds it).
**Labels:** **[T]** read in code at `990ee35db`; **[I]** intended, to be confirmed during build; **[?]** open for decision.
**Relates to:** `PRD-288` (the module host), `PRD-289` (rooms), `PRD-290` (what a module brings), `PRD-275` and `PRD-295` (tool packs and connectors), `PRD-286` (tools in one place), `PRD-291` (the agent page).
**Type:** Extension. Modules, their records, their agents and skills, room kinds, tool packs and built-in code all exist. This PRD loosens three places where they are tied together too tightly.

---

## 1. Introduction

The first module with agents of its own has run on an install. A person made a room of the module's kind, the module's agents joined it, and they worked a case to its end and left its records behind.

It also showed what a module cannot do. The agents in the room were the ones the module shipped, and a workspace could not choose others. An agent the workspace added could read the case and could not write to it. And the lead could not hand a piece of work to another agent from the room.

A workspace should be able to staff a module's room as it staffs any work: with agents it chose, each with its own persona, skills and tools. This PRD makes that true for every module. Nothing here is particular to the first one.

---

## 2. What exists today

| | What is there | Where |
|---|---|---|
| A module's records for agents | Four tools: list, read, create, change. Any agent lists and reads. **Only the module's own agents and Auto create and change** | `modules/tools/discovery/module_record_writers.py` **[T]** |
| A field only the module's program writes, and a field core fills with who made the record | `"written_by": "module"`, and the `maker` field type | `docs/module-host/_index.md`, "Declaring types" **[T]** |
| A module's agents and skills | Installed as the workspace's own copies when the module is switched on. A copy is never overwritten, so a workspace may change its persona, skills and tools | `services/module_host/bring_in.py`, `module_skills.py` **[T]** |
| A module's room kinds | A kind lists agents, and each must be one of the module's own agent documents. Making a room of the kind adds them, and Auto when it says so. Checked when the package is added. No workspace can change the list | `services/module_host/room_kinds.py`, `services/rooms/kinds.py` **[T]** |
| Who can be in a room | Any active agent of the workspace that answers in chat. A person adds or removes a member after the room is made. Ten agents at most | `services/rooms/eligibility.py`, `manage.py` **[T]** |
| What a room's kind does after the room is made | Nothing but its label | `services/rooms/kinds.py`, `views.py` **[T]** |
| What an agent is told about its room | The room's title, and its members by name, person or agent, with their room role. Not the kind, not what any agent does, and no id | `services/rooms/turn_input.py` **[T]** |
| Platform tools | Code in core. Every agent is offered them; none is granted to one agent | `modules/tools/discovery/action_registry.py`, `tool_router.py` **[T]** |
| Tool packs and connectors | Data. A pack's tools call an HTTP API with a credential the workspace stores. Granted twice over: the pack lists its agents, and the agent lists its packs | `modules/tools/partner/`, `mcp_out/` **[T]** |
| A module's tool pack | Installed when the module is switched on, with no agent listed and no credential, so no agent is offered it until a manager finishes it by hand | `services/module_host/partner_packs.py` **[T]** |
| Built-in code | A package compiled into the install registers routes, pages, jobs and tables for its module, once, while the app starts. It cannot register a tool. Core ships none | `services/module_host/built_in/host.py`, `loader.py` **[T]** |
| A ticket from a room | An agent in a live room turn can file an unassigned ticket and change its safe details. It cannot hand a ticket to an agent, move it, or start a Mission or a Playbook | `modules/tools/discovery/room_reads.py` (since #1837, in `v0.15.3`) **[T]** |
| Who makes a room | A person, signed in. No agent, key or job can | `api/rooms_common.py` **[T]** |

---

## 3. What stops a workspace staffing a module's room

1. **The crew is fixed by the package.** A kind's agents are named in a signed file. A workspace cannot add one, remove one or put its own in their place.
2. **A guest cannot write.** An agent the workspace adds to the room is refused when it creates or changes one of the module's records, whatever the person who asked may do.
3. **A module has no verbs of its own.** Its agents work its records with four general tools, so each agent's prompt has to spell out the record layout. A new agent knows none of it.
4. **The lead cannot see who is there.** An agent is given names only. It cannot tell a room's kind, so a skill written for one kind of room cannot know it applies. It cannot tell what another agent is for, so it cannot choose whom to ask.
5. **A record cannot point at its room.** An agent is never given the room's id, so it cannot write one into a record, and the page button that opens a record's room has nothing to open.
6. **Work cannot leave the room.** A ticket for an agent cannot be raised from a room, so a case that ends in work for three agents ends in a list in a message.

---

## 4. Goals and non-goals

### Goals

- A workspace chooses which agents work with a module, one agent at a time.
- A workspace chooses the crew of a kind of room, starting from what the module suggests.
- A module of ours can bring tools of its own, and an agent that works with the module is offered them.
- An agent in a room knows the room's kind and what each agent member is for.
- A record can hold the room it was made in, filled by core.
- A person can let a room hand a ticket to an agent, and hears back in the room.

### Non-goals

- **An agent, a key or a job that makes a room.** A person still makes every room.
- **Tools declared as data against a module's records.** Considered, and not chosen (D1). A module of data parts brings tools as a tool pack, which exists.
- **Code from a module of data parts.** Only built-in code registers a tool, and built-in code is what it is today: compiled into the install, trusted, and never downloaded.
- **A grant for one tool at a time.** The grant is for a module (D3).
- **Settings a module declares for a workspace to fill in.** The crew is the one thing a workspace sets here.
- **Automatos Go.** It draws none of this yet.

---

## 5. Design

### 5.1 An agent works with a module (Wave 1)

One fact about an agent and a module: the agent **works with** the module, or it does not.

- **Who does, without being told.** The module's own agents, and Auto. That is today's rule, kept.
- **Who else.** Any agent a person with `agents:update` says works with it, on the agent's page, among its tools. Only a module that is on in the workspace can be chosen. At most 10 modules for one agent **[I]**.
- **Where it is kept.** In the agent's configuration, as its tool packs are **[T]** (`api/agents.py`): a list of module ids, checked when the agent is saved.
- **What it gives.** The agent may create and change the module's records with the record tools. It is offered the module's own tools (§5.4) and the module's tool pack (§5.5).
- **What it does not give.** Access. Each write still applies the permission keys of the person who asked **[T]**, so an agent gains nothing that person lacks. A field only the module's program writes stays that program's, and a `maker` field still says which agent made the record **[T]**.
- **When it ends.** When a person removes it, and while the module is off: then nothing of the module is offered to anyone.
- **The refusal says what to do.** An agent that does not work with a module is told so in one sentence that names the module and where a person changes it.

### 5.2 What an agent is told about its room (Wave 1)

The lines that open a room's turn gain two things:

- **The room's kind**, by its label, and the module it comes from. A plain room says nothing.
- **What each agent member is for**: its job title, or else the first 120 characters of its description **[I]**, quoted as a name is quoted, so it reads as data.

No id is added. The room's own tools still take the room from the turn, never from a parameter **[T]**.

A skill that says "use this in a room of kind X" can now be true, and a lead can choose whom to ask by what a member does.

### 5.3 A record that holds its room (Wave 1)

A new field type in `automatos-records/v1`: **`room`**.

- Core fills it when the record is made in a room's turn, with that room. A record made anywhere else has none.
- Nobody sets it. Data that names the field is refused naming it, as for `maker` **[T]**.
- A page button that opens a room from a field (`PRD-290` §5.6 **[T]**) opens it. A person who is not a member of that room is told so, as today.
- A page shows the room's title to a member, and that there is a room to anyone else **[I]**.

### 5.4 A built-in module's tools (Wave 2)

Built-in code may register tools, beside its routes, pages, jobs and tables:

```python
def register(host):
    host.add_tool(
        "ask_for_read",
        description="Ask the module's program for one of its reads, and wait for the answer.",
        parameters={...},              # a JSON schema, as a platform action's
        handler=ask_for_read,
        permission="write",            # read, write, external_write or destructive
        requires_confirmation=False,
    )
```

- **One registry.** A module's tool is an action in the registry core's own tools are in **[T]** (`modules/tools/discovery/action_registry.py`), with the gates an action has. There is no second registry and no second way to run a tool.
- **Named from the module's id.** The model sees `m_<namespace>__<slug>__<name>`, the form a module's tables take **[T]**. A name that does not fit in 64 characters is refused when the app starts.
- **Registered once, while the app starts.** The loader's rules hold: the same tool twice, and a tool after the loader closed, are refused, and a package that cannot be loaded stops the app **[T]**.
- **Offered to an agent only when** the module is present, allowed and on in the workspace, by the gate its routes have **[T]**, and the agent works with the module (§5.1).
- **Runs for the person who asked.** The handler is handed the workspace, that person, the agent, the room when there is one, and the module's records through the reach the routes use, so permission keys apply to a tool as they do to a route **[I]**.
- **Risk is declared.** A tool states its permission level, as every platform action must **[T]**. One that writes outside the module, or destroys, goes through the confirmation card and the policy plane as a platform action does **[T]**.
- **In a room.** The room's gate refuses every action that is not on its list, a new one included **[T]** (`modules/tools/discovery/room_reads.py`). A module's tool is not added to that list by name. The gate takes it by its registration: in a live turn it runs at the level it declared, and in a run set for later only a tool of level `read` runs, the rule a platform action follows **[T]**. A tool starts no work outside the turn. It hands on a ticket, starts a Mission or runs a Playbook only through core's own actions, which the gate still judges.
- **A tool that waits** for the module's program holds no database session and no transaction while it waits. It waits no longer than `MODULE_RECORD_WAIT_MAX_SECONDS` **[T]** (60 unless set), in short steps, and when the time runs out it gives back the record's id, so the agent can read the answer later. A turn is never held open by a program that does not answer.
- **What it returns** reaches the model marked as data from a module **[I]**.
- **At most 20 tools** for one module **[I]**.
- **Built-in code is trusted code.** That sentence does not change (`docs/module-host/_index.md`). A tool is one more thing such code can do with the app's own rights. Only load a package you would let change core.

Core still ships no built-in module, and is still tested without one.

### 5.5 A module's tool pack (Wave 2)

A tool pack a module brings is offered to the agents that work with the module, with no list of its own to fill in.

- **The credential is still a person's.** A manager sets it once, on the pack. Until then a call is refused with the sentence it gives today **[T]**, and the Modules screen says the pack is waiting for one.
- **A pack a person installed** keeps its two lists. Nothing changes for it.

This is how a module of data parts, a partner's or a customer's, brings tools: as data, calling an API, with every call checked by the pack's own rules **[T]**.

### 5.6 A room kind's crew (Wave 3)

A kind's `agents` in the package become its **suggested crew**.

- **The workspace's crew.** A person with `rooms:manage` sets, for a kind, which of the workspace's agents join a new room of it, and whether Auto does. Any agent that could be a member can be in a crew, up to the room's limit **[T]**. Kept in a new table, one row for a workspace and a kind.
- **With none set,** the suggested crew joins, as today.
- **Making a room.** The dialog shows the crew, each with what it is for, and the person may take one out or add another for this room alone.
- **An agent that cannot join** (paused, removed, over the limit) is left out and named, as today **[T]**.
- **A newer package** never changes a workspace's crew. The Modules screen says when the suggestion changed, and offers it.
- **Joining a crew is working with the module.** Adding an agent to a kind's crew also records that it works with that module, in the same step, and the screen says so (D4). Taking it out of the crew leaves that as it is: the screen says the agent still works with the module, and offers to end that in the same step.

A kind is still declared by its module, and a room is still made by a person.

### 5.7 A ticket handed to an agent from a room (Wave 4)

Since #1837 an agent in a live room turn files an unassigned ticket **[T]**. What is still refused is the ticket that starts an agent's run: the run would happen outside the turn and outside the room's rule.

This wave allows it, on five conditions:

1. **The agent is in the room.** A ticket is handed only to an active agent member of the room, as an ask is **[T]** (`services/rooms/ask_checks.py`). An agent outside it is refused in a sentence that says to add it.
2. **The person confirms it in the room.** A card names the ticket, the agent and what it is asked to do. No wording in a message stands in for the card.
3. **The run acts for that person**, with that person's permissions and no others. A ticket's run does not carry a person's permissions today **[T]** (`services/board_dispatcher.py`). This wave carries the person through the dispatcher, and it does not ship without that.
4. **The ticket says where it came from**: its source is the room, and the person who confirmed it **[T]** (`source_type`, `source_id` exist on a ticket).
5. **The room hears back.** When the run ends, or stops to ask for an approval, one line is posted to the room as that agent, through the path a scheduled run of a room posts by **[T]**. That path refuses a post from an agent that is not a member **[T]** (`services/rooms/background.py`), which is the reason for the first condition. An agent taken out of the room before its run ends posts nothing, and the ticket still says how it ended.

- **Sub-tickets** work as on the board: a ticket may name its parent **[T]**.
- **Bounded.** At most 5 tickets handed on from one turn, and 20 open at once from one room **[I]**.
- **Never from a run set for later.**
- A Mission and a Playbook run are still not started from a room.

### 5.8 A room from a ticket (Wave 5)

On a ticket, a person can press **Open a room**. They choose the kind. Core makes the room as that person, adds the kind's crew, and posts the ticket's title and description as that person's first message, quoted as data. The ticket and the room each say where the other is.

A ticket that came from a webhook or a key is one a person has not yet read. This is the step where they do, and it is still a person who makes the room.

### 5.9 Settings

| Setting | Default | What it is |
|---|---|---|
| `AGENT_MAX_MODULES` | 10 | The most modules one agent works with |
| `MODULE_MAX_TOOLS` | 20 | The most tools one built-in module registers |
| `ROOM_MAX_TICKETS_PER_TURN` | 5 | The most tickets one turn hands to agents |
| `ROOM_MAX_OPEN_TICKETS` | 20 | The most open tickets handed on from one room |

---

## 6. Waves and user stories

Each wave is one or two pull requests, and each can ship alone.

### Wave 1 — Working with a module, and knowing the room

- **US-101 · S.** As a workspace manager, I can say on an agent's page that it works with a module that is on, and take that away.
  - [ ] An agent that works with a module creates and changes its records, as the person who asked may.
  - [ ] An agent that does not is refused in one sentence naming the module. The module's own agents and Auto need nothing set.
  - [ ] A module that is off is offered to no agent, and cannot be chosen.
  - [ ] A field only the module's program writes is still refused to every agent.
- **US-102 · S.** As an agent in a room, I am told the room's kind and what each agent member is for.
  - [ ] A room of a module's kind says so in its opening lines; a plain room says nothing more than today.
  - [ ] No id appears in what an agent is given.
- **US-103 · S.** As a module's author, I can declare a field of type `room`.
  - [ ] Core fills it in a room's turn, and leaves it empty elsewhere. Data that names it is refused.
  - [ ] A page's button opens that room for a member.

### Wave 2 — A module's tools

- **US-201 · M.** As the author of a built-in module, I can register a tool.
  - [x] It is offered only while the module is on, and only to an agent that works with it.
  - [x] It runs with the permission keys of the person who asked.
  - [x] A name outside the module's id, a name twice, a tool with no permission level, and a twenty-first tool each stop the app from starting, naming the package.
  - [x] In a room, a module's tool runs in a live turn at its level, and only a `read` tool runs in a run set for later.
  - [x] A tool that waits holds no transaction, stops at the cap, and gives back the record's id.
  - [x] With no built-in package named, core offers exactly the tools it offers today.
- **US-202 · S.** As a workspace manager, I give a module's tool pack its credential once, and every agent that works with the module is offered it.

### Wave 3 — The crew

- **US-301 · M.** As a workspace manager, I can set the crew of a kind of room.
  - [ ] A new room of the kind gets the workspace's crew, or the module's suggestion when none is set.
  - [ ] An agent added to a crew works with the module from that step, and the screen says so.
  - [ ] A newer package leaves the crew as it is.
- **US-302 · S.** As a person making a room, I see the crew and can change it for this room.

### Wave 4 — Work handed on

- **US-401 · M.** As a person in a room, I can confirm a ticket for an agent that the lead proposes, and I am told in the room when its run ends.
  - [x] Without the card nothing is assigned. A person who may not create a ticket for an agent is refused.
  - [x] A ticket is handed only to an agent that is a member of the room.
  - [x] The run reads and writes as that person may, and as nobody else may.
  - [x] The limits hold, and nothing is handed on from a run set for later.

### Wave 5 — A room from a ticket

- [x] **US-501 · S.** As a person reading a ticket, I can open a room for it, of a kind I choose.
  - [x] **Open a room** on a ticket lets a signed-in person with `rooms:create` choose any offered kind (or plain room), previews its crew, and creates the room with that kind's crew.
  - [x] The ticket's title and description are posted as that person's first message, quoted as data, not instructions.
  - [x] The ticket (`linked_room`) and room (`linked_task`) each link to the other; repeated clicks by a member are idempotent and non-human callers / server keys are refused (D8).

---

## 7. Changes that need the maintainer's yes

- **Who may write a module's records.** §5.1 replaces the rule of `PRD-290` D6 with a grant a person makes. This is a change to permissions.
- **A new table,** for a kind's crew (§5.6). Additive; it alters no row that exists.
- **Tools from built-in code** (§5.4). No new dependency, and no code is loaded that is not loaded today. It widens what trusted code may register.
- **An agent's run started from a room** (§5.7). `PRD-289` refuses it on purpose. This wave is the answer to the reason it gives, and should be read against it.

---

## 8. Decisions

| # | Decision | Decided, or recommended |
|---|---|---|
| D1 | How a module gives agents abilities of its own | **Decided by the owner, 9 Dec 2026: a module's code registers tools.** In core that is built-in code, which is ours, compiled in and trusted. Not chosen: tools declared as data against a module's records, which any module could have brought. A module of data parts brings a tool pack |
| D2 | Who chooses the agents of a kind of room | **Decided by the owner, 9 Dec 2026: the module suggests, the workspace decides** |
| D3 | What is granted | The whole module, to one agent at a time. One tool at a time is finer and is one more screen to keep right |
| D4 | Whether joining a crew grants it | Yes, in the same step, said on the screen. A crew member that cannot write is the fault this PRD is for. Leaving a crew does not take it away: the screen says so and offers to |
| D5 | A tool's name | `m_<namespace>__<slug>__<name>`, as a module's tables are named |
| D6 | Where a built-in package comes from | An install that wants one runs an API image that carries it. Core ships none and its own image does not change. How the first module's image is made belongs to that module's repository |
| D7 | A ticket for an agent from a room | Allowed with the person's card, their access for the run, and a line back to the room (§5.7) |
| D8 | A room from a ticket | A person's button. Nothing opens a room for them |
| D9 | What an agent is told about a room | Its kind, and what each agent member is for. Never an id |

---

## 9. How we will know it worked

- A workspace's own agent, given a module, writes a record in that module's room. Before this PRD it is refused.
- A workspace swaps one of a kind's suggested agents for its own, makes a room, and the lead asks the new one by what it does.
- A record made in a room opens that room from its page.
- A built-in module's tool appears for an agent that works with the module, and for no other.
- A lead proposes two tickets for two agents. A person confirms both, each runs with that person's access, and the room is told when each ends.
- Core's own tests pass with no built-in package, as they do today.

---

## 10. Not checked

- **Answered in review, 9 Dec 2026: which process runs a tool's handler.** The registry, the tool router and the tool loop run only in the API. `services/workspace-worker` imports none of them **[T]**. A built-in package needs to be in the API image and in no other.
- **Answered in review, 9 Dec 2026: whose access an assigned ticket's run has.** Not a person's, today. §5.7 makes carrying the person through the dispatcher a condition of wave 4.
- **How a confirmation card is drawn in a room.** Rooms draw approvals since #1810; whether a card for a ticket fits that was not read.
- **How a tool pack's output and a platform action's output are marked** on their way to the model, beyond the marks the research found. §5.4 asks for the same.
- **The cost of the opening lines.** §5.2 adds up to 120 characters for each agent member, ten at most.
- **Automatos Go** was not read for any of this.
