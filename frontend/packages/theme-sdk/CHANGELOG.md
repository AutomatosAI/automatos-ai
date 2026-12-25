# @automatos/theme-sdk — changelog

What each version of the SDK's types added, and the one thing a version removed. A `1.x` adds, so a theme built
against an older `1.x` keeps working on a newer host, with one exception: 1.8.0 removes one optional field from a
declared type (`RosterAgent.priority_level`, below). The host refuses a theme whose `engines.sdk` its version does not
meet, so a theme that uses a name below asks for the version that added it (`^1.5.0` for what 1.5.0 added).

## 1.9.0

Workflows in what needs you (PRD-320). Two lists of values grow and one optional field is added. The host contract stays
1.1.0.

- **pages/command-center:** `NeedsYouAskRow.source` gains `'workflow'`: a yes, a piece of work or a question that a
  workflow's run has for this person. `NeedsYouTicketRow.why` gains `'workflow_stuck'`: a run waits for something that
  nobody can give. Both rows gain an optional `run_id`, the run they are about: it opens at
  `/assignments?tab=workflows&run=<run_id>`.
- A theme that knows neither keeps working: the row has a title and a time as any other. One that sends every ask to its
  ticket or Mission should send these to their run.

## 1.8.0

Sub-entries in the menu (PRD-291). One name and one type are added, one optional field is removed from a declared
type, and the host contract stays 1.1.0.

- **navigation:** `CoreNavItem` gains an optional `children` (`CoreNavChild`: `id`, `label`, `href`): the item's
  sub-entries, in order. Agent Management carries Roster, Org Chart and Skills; Knowledge Base carries Documents,
  Database, CodeGraph, Knowledge Graph and Memory. An item with none carries no `children`.
- **navigation:** `resolveActiveNavChildId(pathname)`: the id of the active sub-entry within the item
  `resolveActiveNavId` names (the one whose address is the longest match), or null. A sub-entry carries no `match`:
  ask this.
- **The rule for a frame.** A frame built for 1.8.0 or later draws each item's `children` under it and marks the one
  `resolveActiveNavChildId` names; the item is marked as holding the active page, not as the page. The host cannot
  see what a frame draws, so it goes by `engines.sdk`: under a theme whose range starts at 1.8.0 or later, Agent
  Management and Knowledge Base leave out their own tab row and rely on the frame; under a theme that asks for less
  they keep it. A theme that asks for `^1.7.0` (or `^1.5.0`, `^1.6.0`) loads unchanged and keeps the tab rows.
- **pages/agents: a removal.** `RosterAgent` no longer declares its optional `priority_level`. Its value never did
  anything: no part of Automatos acts on an agent's priority level, which is "medium" unless the agent was made from
  a template that set another, and the field is leaving the API's answers (PRD-291 §4.11). A theme that reads
  `priority_level` in TypeScript no longer compiles against 1.8.0: delete the read. A theme that never read it
  changes nothing, and a theme already built keeps loading on this host. `useAgentStats` stays, for a theme's own
  page; the core page draws no counts.

- **pages/assignments: a correction (PRD-315).** `MissionRunState` now lists `replanning`, which a Mission's `state`
  could already be: Auto is planning it again after a step failed. No value changed and no name was added, so the
  version stays 1.8.0. A theme with a table keyed by every state adds this one.

## 1.7.0

Conversations of several people and agents (PRD-289, rooms). Three types are added, and every new field is optional;
the host contract stays 1.1.0.

- **chat:** `HostChatMessage` gains an optional `author` (`HostChatAuthor`: `type` `user` or `agent`, `id`, `name`):
  who wrote the message, where a conversation has several authors. A message with no author is the person's own, or
  Auto's reply, as before 1.7.0.
- **chat:** `HostChatConversation` gains an optional `kind` (`HostConversationKind`: `user`, `auto` or `room`) and
  optional `members` (`HostChatMember`: `type`, `id`, `name` and `roomRole`).
- The chat area reads the person's own chats, never a room, so the host sets none of these today: a theme reads each
  only where it is set. A theme built against `^1.6.0` loads unchanged.

## 1.6.0

Every card in every theme. Two names are added, and the host contract stays 1.1.0.

- **cards:** `ReplyExtras` (`ReplyExtrasProps`, `ReplyExtraKind`): the host's own cards under one of Auto's replies,
  for what the reply carries, drawn as Studio draws them and in Studio's order: the day's brief and the suggestions
  (each while it is open and not pinned above a composer), the inline "Connect <App>" cards, the calibration card,
  the follow-up lines (each while the person's own list holds it), then the reply chips. A theme that draws its own
  chat page places it once under each reply, so a card core adds later appears with no release of the theme.
  - `message`: a message from the controller's `messages`. It reads the reply the host holds behind that copy, so a
    message the SDK did not hand out (a plain object, or a copy of a real one) draws nothing, and so does a person's
    message.
  - `skip`: the kinds the theme draws itself (`brief`, `suggestion`, `connect_app`, `calibration`, `follow_up`,
    `reply_chips`), which the host leaves out. A name it doesn't know is ignored, so a theme that names a kind a later
    1.x adds still loads; a `skip` that is not a list throws a TypeError.
  - `onReply(reply)`: sends a chip's text as the person's message (the controller's `send`). Chips are drawn only when
    it is given; give it on the conversation's newest message only. A false answer gives the chips back. The
    calibration card's Something's off goes through it too, and is disabled without it. Anything but a function throws
    a TypeError.
  - `className`: on the wrapper of each group it draws. The cards take the width the theme gives them.
  It renders nothing at all when it has nothing to draw. A theme that places `BriefCard`, `SuggestionCard`,
  `CalibrationCard` or `ReplyChips` under a reply itself skips those kinds.
- **cards:** `replyWordsAreInExtras(message, skip?)`: true when a card ReplyExtras draws for the message holds the
  reply's own words (the day's brief, or the calibration), exactly when Studio draws the reply without its text. A
  theme asks it before drawing `message.text` under ReplyExtras, so the words don't show twice. Give it the same
  `skip` as ReplyExtras: a skipped kind is not counted. False for a message the chat area did not hand out; a `skip`
  that is not a list throws a TypeError.

## 1.5.0

Themes talk to individual agents and use Plan. No name is added (fields only), and the host contract stays 1.1.0.

- **chat:** `HostChatController` gains who answers and Plan, as Studio's chat has them:
  - `agentId` (`number | null`): the agent the next message goes to; null is Auto, as every conversation starts.
  - `chooseAgent(id)`: picks an agent of the roster (`pages/agents`' `useAgents`) for this conversation, or Auto with
    null, and returns true. It returns false, changing nothing, for a session agent (`configuration.runtime` 'cli'),
    which is never a chat partner (Studio opens its Claude Code session instead), for an id the roster doesn't have,
    and while the roster loads. Anything but a whole number or null throws a TypeError.
  - `planMode` and `setPlanMode(on)`: Plan (research and a plan, nothing run), the host's own switch, the one
    Studio's Plan button and a `/chat?mode=plan` link set; turning it on turns Mission mode off. Anything but true or
    false throws a TypeError.
  The next message goes with both, and the host's AI label names the agent while it answers.
- **pages/agents:** `RosterAgent.configuration` (`{ runtime?: string | null } | null`, optional), which the roster
  already carried: `runtime` 'cli' marks a session agent.
- **A link, not a name:** `/chat?agent=<id>` (`HostLink`, `useHostRouter`) opens the host's own chat with that agent
  picked, as a pick in Studio's message box: a session agent's Claude Code session opens in the chat's canvas. The
  link keeps the host's chat page under a theme that owns `/chat`.

Fakes that build a `HostChatController` (a harness's sample data) add the four fields.

## 1.4.0

PRD-268 Wave K, for themes that own `/chat` (Play, HUD). No area is added, and the host contract stays 1.1.0.

- **chat:** `HostChatMessage.knownParts`, the message's parts of the types a theme can read, in its order, each
  checked and frozen: `HostTextPart` (`text`), `HostBriefPart` (`brief@1`, the day's Brief), `HostSuggestionPart`
  (`suggestion@1`, a suggestion's id) and `HostReplyChipsPart` (`reply_chips@1`, the chips the host draws), as the
  union `HostMessagePart`. A part of any other type, or one that isn't what its type says, is left out; brief,
  suggestion and chip parts count on Auto's messages only. A theme finds the brief by its part, not by its prose. A
  chip has no route of its own: a tap is the person's message, sent with the controller's `send`.
- **voice:** `BriefVoice` takes `BriefVoiceProps`: `onSpeakingRow(row)` hears the brief row Auto starts reading (its
  index in the brief's rows, in the sections' order: the number Auto says, less one) and null between rows, during the
  greeting and once the reading ends. Its root also carries `data-voice-row="<index>"` while a row is read.
- **proactive:** `useRateBrief(stateHash?)`, the brief's thumbs up or down (`RateBriefInput`: `state_hash`, `rating`
  of `BriefRating`, `up` or `down`; it answers `BriefRated`), through the host's existing digest feedback route, the one
  `cards.BriefCard` posts. It is a `RateBriefAction`: given the brief's `state_hash`, its `rating` is the person's own
  rating of that brief (`up`, `down` or null), read from the server and shared with `BriefCard`'s thumbs, so a press
  in either shows in both. The server keeps one rating per person per brief: a second press changes it.
- **cards:** `BriefCard` takes `thumbs` (default true). Its thumbs show the person's remembered rating; `thumbs={false}`
  draws none, for a theme that draws its own with `useRateBrief` beside the card.
- **proactive (docs):** `useSuggestions` is the signed-in person's own open suggestions, never a row addressed to
  someone else.

Fakes that build a `HostChatMessage` (a harness's sample data) add `knownParts`.

## 1.3.0

PRD-268 (#1375): the `proactive` area (the brief, readiness, suggestions with Start and Hide, calibration), the cards
area's proactive defaults (`BriefCard`, `SuggestionCard`, `StatusLabel`, `ReadinessList`, `CalibrationCard`,
`ReplyChips`), `voice.BriefVoice` and `theme.DISPLAY_STATE_LABELS`.

## 1.2.0

Theme voice (#1334): the `voice` area (`VoiceButton`, `useVoice`, `readVoiceLevels`).

## 1.1.0

PRD-261 W-E3 (#1249): the `storage` area, small per-user theme state through the host.

## 1.0.0

PRD-261 Phase A: the SDK's areas and names (`theme`, `context`, `navigation`, `notices`, `events`, `chat`,
`deliverables`, `cards`, `looks`, `assets` and the `pages/*` data hooks).
