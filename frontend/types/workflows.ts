/** PRD-320: what the workflow routes answer (orchestrator/services/workflow_engine/views.py, picture/__init__.py). */

export type Kind = 'text' | 'number' | 'yes/no' | 'time' | 'json' | { one_of: Array<string | number | boolean> } | { list_of: Kind } | { [part: string]: Kind }

export interface Part {
  text?: string
  /** The name of a fact the run knows, drawn as a chip. */
  fact?: string
}

export type LineSort = 'who' | 'does' | 'with' | 'gives' | 'when' | 'yes' | 'rule' | 'acts' | 'danger'
export type CardKind = 'agent' | 'people' | 'check' | 'approval' | 'wait' | 'wait_for_signal' | 'tell' | 'transform' | 'repeat'

export interface Place {
  row: number
  column: number
}

export interface PictureCard {
  id: string
  kind: CardKind
  title: string
  after: string[]
  changes: boolean
  unapproved: boolean
  lines: PictureLine[]
  place: Place
  /** Set on the picture of a change. */
  state?: ChangeState
  /** What a changed card said before. */
  was?: { title: string; after: string[]; lines: PictureLine[] } | null
  /** Connected account alias for external tool checks (PRD-324 US-304). */
  account?: string | null
  /** Track D governance scope tier for external tool checks (PRD-324 US-304). */
  scope_tier?: 'read_only' | 'standard' | 'write_approved' | string | null
}

export interface PictureLine {
  sort: LineSort
  parts: Part[]
  /** On a changed card: this line is new or says something else now. */
  new?: boolean
}

export type ChangeState = 'same' | 'new' | 'changed' | 'gone'

export interface PictureArrow {
  from: string
  to: string
  through: Place[]
  maybe: boolean
  /** Set on the picture of a change. */
  state?: ChangeState
}

export interface WantedFact {
  name: string
  label: string
  kind: Kind
  says: string
}

export interface Picture {
  head: {
    title: string
    name: string
    about: Part[]
    starts: string
    /** What it fills in when it starts by itself. */
    given: Array<{ label: string; parts: Part[] }>
    facts: WantedFact[]
  }
  cards: PictureCard[]
  arrows: PictureArrow[]
}

export type RunState = 'running' | 'paused' | 'finished' | 'failed' | 'stopped'

export interface Wait {
  step: string
  title: string
  why: string
  since: string
  stuck?: boolean
  error?: string
}

export interface WorkflowRunRow {
  id: string
  definition_id: string
  version: number
  title: string
  about: string
  state: RunState
  outcome: string | null
  started_at: string
  ended_at: string | null
  waiting_since: string | null
  waits: Wait[]
  stuck: boolean
}

export interface WorkflowRow {
  id: string
  name: string
  title: string
  version: number
  /** The latest version changes something outside and may not run yet: a second person has to say so. */
  waits: boolean
  updated_at: string
  archived: boolean
  open_runs: number
  last_run: WorkflowRunRow | null
}

export interface WorkflowsPage {
  workflows: WorkflowRow[]
  examples: Example[]
  /** Why the reader can look and do nothing, because the server cannot tell who they are. */
  only_looking: string | null
  /** Why new workflows are not written here: the workspace keeps them in a repository. */
  kept_elsewhere: string | null
}

export interface Repository {
  repo: string
  branch: string
  folder: string
}

export interface LoadedFile {
  /** Empty for a workflow that is here and has no file there. */
  path: string
  name: string | null
  result: 'new' | 'changed' | 'same' | 'only here' | 'read' | 'refused'
  version: number | null
  error: string | null
  line: number | null
  /** Once it is saved: the workflow, whether this version waits for a second person, and the version that runs until then. */
  id: string | null
  waits: boolean
  runs: number | null
}

/** What loading a commit would do, or did. */
export interface Loaded {
  commit: string
  good: boolean
  saved: boolean
  files: LoadedFile[]
}

export interface Example {
  name: string
  title: string
  for: string
  source: string
  agents: string[]
}

export interface Workflow {
  id: string
  name: string
  title: string
  archived: boolean
  version: number
  latest_version: number
  source: string
  picture: Picture
  /** What can be changed on the picture, by step. The workflow's own title is under an empty name. */
  edits: Edits
  /** The changes that wait to be saved. */
  drafts: DraftRow[]
  versions: WorkflowVersionRow[]
  /** The latest version that may run, which is what Start runs. Null when none may. */
  runs_version: number | null
  /** What a start asks for and says it is about: that of the version that runs, which is not the latest while that one waits. */
  runs_head: Picture['head'] | null
  /** Set when the version on the screen waits for a second person's yes. */
  waiting: WaitingVersion | null
  /** Why this file is not changed here: a module brought it, or the workspace keeps its files in a repository. */
  kept_elsewhere: string | null
  /** Why it starts no runs: the module that brought it is not on. */
  module_is_off: string | null
  /** What starts it when no person does. Null when only a person can. */
  by_itself: ByItself | null
  /** Pre-run deadlock warnings for independent approval steps in solo/under-staffed workspaces (displayed version). */
  approval_warnings?: string[]
  /** Pre-run deadlock warnings evaluated against the runnable version (``runs_version``) for the Start dialog. */
  runs_approval_warnings?: string[]
  /** Workspace approval policy and org lock metadata. */
  approval_policy?: {
    policy: string
    is_default: boolean
    org_lock: string
    org_lock_enforced: boolean
  }
}

export type StartSort = 'hand' | 'schedule' | 'ticket' | 'webhook' | 'event' | 'alert'

export type WebhookSignatureProfile = 'standard_webhooks' | 'shopify_hmac' | 'github_hmac' | 'stripe_v1' | 'bearer_secret'

export interface ByItself {
  sort: StartSort
  says: string
  on: boolean
  /** Why it is turned on and starts nothing any more. */
  problem: string | null
  /** Why it started nothing the last time. */
  last_problem: { why: string; at: string } | null
  /** Tickets whose run could not start. Nobody does their work unless a person sees to it. */
  lost: Array<{ why: string; at: string }>
  turned_on_by: string | null
  turned_on_at: string | null
  /** The next time, on a schedule that is on. */
  next: string | null
  /** Where a signed call goes, under this server's own address. */
  address: string | null
  can_turn_on: boolean
  why_not: string | null
  can_turn_off: boolean
  /** Active webhook signature verification profile (PRD-324 US-203). */
  signature_profile?: WebhookSignatureProfile | string | null
  /** Whether a webhook signing secret is configured without exposing its value. */
  secret_configured?: boolean
  /** When the previous secret expires during a zero-downtime rotation grace window. */
  grace_expires_at?: string | null
  /** How many days redacted webhook delivery receipts are retained for replay. */
  replay_retention_days?: number
  /** Connected event or alert source name (PRD-324 US-304). */
  source?: string | null
  /** Subscribed event type for event triggers (PRD-324 US-304). */
  event_type?: string | null
  /** Severity filters for alert triggers (PRD-324 US-304). */
  severity?: string[] | null
}

export interface TurnOnOptions {
  secret?: string
  signature_profile?: string
}

export interface WebhookSecretResponse {
  ok: boolean
  signature_profile: string
  secret_configured: boolean
  secret: string | null
  grace_expires_at: string | null
}

export interface WebhookDelivery {
  id: string
  received_at: string
  signature_profile: string
  delivery_key: string | null
  outcome: string
  http_status: number
  run_id: string | null
  error: string | null
  payload_preview: Record<string, unknown> | null
  can_replay: boolean
  replayed_at: string | null
}

export interface WebhookDeliveriesResponse {
  deliveries: WebhookDelivery[]
}

export interface WebhookReplayResponse {
  ok: boolean
  run_id: string
  delivery_id: string
}

export interface WebhookTestResponse {
  ok: boolean
  mapped_facts: Record<string, unknown>
  ran: string[]
  skipped: string[]
  transformed: Record<string, Record<string, unknown>>
  error: string | null
}

/** What started a run, when no person did. */
export type Because =
  | { by: 'schedule'; planned: string; late: boolean }
  | { by: 'ticket'; ticket: number; number: string; column: string }
  | { by: 'webhook'; call: string }

export interface WorkflowVersionRow {
  version: number
  note: string | null
  saved_at: string
  saved_by: string | null
  digest: string
  waits: boolean
  /** Who said that it may run. Null when nobody had to. */
  let_run_by: string | null
  let_run_at: string | null
}

export interface WaitingVersion {
  /** The version that runs now, which this one is compared with. */
  since: number | null
  changes: Change[]
  warnings: string[]
  written_by: string
  /** Who has said yes already, when that was not enough. */
  said_yes: string | null
  /** Whether the reader's yes counts, and why not. */
  may: boolean
  why_not: string | null
  /** The reader wrote it, and is the only one here who may change workflows. */
  alone: boolean
}

export interface Value {
  label: string
  value: unknown
}

export type StepState = 'waiting' | 'working' | 'done' | 'off' | 'failed' | 'stopped'

export interface TicketSaid {
  says: string
  /** Why it is no yes. Null when it says yes. */
  short_of: string | null
  at: string | null
  /** The accounts that set its status, by their names in the other system. */
  set_by: string
  found: Value[]
}

export interface StepItems {
  of: number
  done: number
  failed: number
  rows: Array<{ item: string; state: StepState | null; why: string | null; found: Value[] }>
}

export interface RepeatAttemptStep {
  id?: string
  step?: string
  title?: string
  state?: StepState | null
  error?: string | null
  why?: string | null
  found?: Value[]
}

export interface RepeatAttempt {
  attempt: number
  state: string
  error?: string | null
  began?: string
  ended?: string
  steps?: RepeatAttemptStep[] | Record<string, RepeatAttemptStep>
}

export interface RunStep {
  /** Absent: the step has not begun. */
  state?: StepState
  began?: string
  ended?: string
  why?: string
  since?: string
  stuck?: boolean
  error?: string
  by: string | null
  found: Value[]
  /** A step that is done once for each thing in a list: how far it is. Those that failed or wait are first in the rows. */
  items: StepItems | null
  /** Each ticket that an approval waits for, as it was read last. */
  tickets: TicketSaid[]
  approvals: Array<{ card: number; by: string; at: string; for: string; reason: string | null; can_take_back: boolean; taken_back: { by: string; at: string } | null }>
  /** Bounded retry-loop progress metadata from backend views.py (PRD-324 US-104). */
  repeat?: { attempt?: number; max_attempts?: number; attempts?: RepeatAttempt[] } | null
  attempt?: number
  max_attempts?: number
  attempts?: RepeatAttempt[]
  /** Optional raw deterministic output payload (e.g. transform step outputs). */
  outputs?: Record<string, unknown>
  /** Optional alternate answer envelope carrying repeat attempt history. */
  answer?: { attempts?: RepeatAttempt[]; attempt?: number; max_attempts?: number; [key: string]: unknown }
}

export type CardAnswer = 'yes' | 'no' | 'done' | 'happened' | 'did_not'

/** What the run asks of people: a yes, a piece of work, or whether something outside happened. */
export interface RunCard {
  id: number
  step: string
  sort: 'approval' | 'work' | 'ask'
  opened: string
  from: string
  yours: boolean
  why_not: string | null
  /** ``does``: what a person is asked to do, in the file's own words, with [names] where the inputs go. */
  covers: Array<{ says: string; does: string | null; inputs: Value[] }>
  does: string | null
  says: string | null
  error: string | null
  /** On a question about somebody's work: why it may not be done any more. */
  gone: string | null
  /** How many people still have to answer, this one included. */
  still_needed: number
  valid_for: number | null
  gives: WantedFact[]
  /** What the steps before it found. */
  found: Array<{ step: string; by: string | null; found: Value[] }>
  stand_in: string | null
  can_name_stand_in: boolean
}

export interface WorkflowRun extends WorkflowRunRow {
  latest_version: number
  mission_id: string | null
  started_by: string | null
  /** Null when a person started it. */
  because: Because | null
  picture: Picture
  facts: Value[]
  steps: Record<string, RunStep>
  cards: RunCard[]
  /** Why it is paused, when no person paused it here. */
  paused_because: string | null
  /** What it has already changed outside, which a stop does not undo. */
  changed: string[]
  /** Whom an owner or admin can name as a stand-in. Empty for anyone else. */
  people: Array<{ id: number; name: string }>
}

export interface DrawnFile {
  picture: Picture | null
  problem: { message: string; line: number | null } | null
}

/** One value of the file that a person can change on the picture. */
export interface Editable {
  path: Array<string | number>
  label: string
  kind: 'title' | 'number' | 'length' | 'time' | 'who' | 'boolean'
  value: string | number | boolean
  /** True when the UI checkbox polarity is inverted relative to the stored YAML boolean (e.g. requester_may_approve). */
  invert?: boolean
  /** True when Layer 1 org policy locks this field so it cannot be weakened. */
  locked?: boolean
  lock_reason?: string | null
}

export type Edits = Record<string, Editable[]>

export interface DraftRow {
  id: string
  /** Null for a workflow that is new. */
  definition_id: string | null
  based_on: number | null
  title: string
  note: string | null
  by_auto: boolean
  created_at: string
  state: 'open' | 'saved' | 'thrown_away' | 'replaced'
}

export interface Change {
  what: ChangeState
  title: string
  was: string[]
  now: string[]
}

/** A proposed change: the picture of both versions, what is different in words, and each way in which it asks for less. */
export interface Draft extends DraftRow {
  source: string
  made_for: string | null
  /** Why it cannot be saved any more. */
  closed: string | null
  replaced_by: string | null
  saved_version: number | null
  /** The version that is there now, when a newer one was saved after this was made. */
  out_of_date: number | null
  edits: Edits
  picture: Picture
  changes: Change[]
  warnings: string[]
  approval_warnings?: string[]
}

/** The way that a made-up case takes: the steps that run, and what the way depends on. */
export interface CasePath {
  ran: string[]
  questions: Array<{ path: string; label: string; values: Array<{ value: unknown; says: string }>; taken: unknown }>
  /** Deterministic transform preview outputs keyed by step id from backend views.path (PRD-324 US-104). */
  transformed?: Record<string, Record<string, unknown>>
  /** Optional alternate keys for simulation outputs keyed by step id. */
  transforms?: Record<string, Record<string, unknown>>
  outputs?: Record<string, Record<string, unknown>>
  /** Optional list of skipped step ids. */
  skipped?: string[]
}

/** A yes that an admin gave ahead to one kind of change, until a day (PRD-320 US-304). */
export interface StandingRule {
  id: string
  name: string
  check: string
  /** What it says yes to, in words. */
  covers: string
  reason: string
  on: boolean
  ends_at: string
  turned_on_at: string
  turned_on_by: string
  /** Why it says yes to nothing, though it is on. */
  counts_for_nothing: string | null
  turned_off_at: string | null
  turned_off_by: string | null
}

export interface StandingRules {
  rules: StandingRule[]
  /** The changes that a rule can cover, and what each takes. */
  checks: Array<{ name: string; title: string; takes: WantedFact[] }>
  /** Whether whoever looks may turn one on or off. */
  may: boolean
}
