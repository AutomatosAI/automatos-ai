/** PRD-320: what the workflow routes answer (orchestrator/services/workflow_engine/views.py, picture/__init__.py). */

export type Kind = 'text' | 'number' | 'yes/no' | 'time' | { one_of: Array<string | number | boolean> } | { list_of: Kind } | { [part: string]: Kind }

export interface Part {
  text?: string
  /** The name of a fact the run knows, drawn as a chip. */
  fact?: string
}

export type LineSort = 'who' | 'does' | 'with' | 'gives' | 'when' | 'yes' | 'rule' | 'acts' | 'danger'
export type CardKind = 'agent' | 'people' | 'check' | 'approval' | 'wait'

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
  lines: Array<{ sort: LineSort; parts: Part[] }>
  place: Place
}

export interface PictureArrow {
  from: string
  to: string
  through: Place[]
  maybe: boolean
}

export interface WantedFact {
  name: string
  label: string
  kind: Kind
  says: string
}

export interface Picture {
  head: { title: string; name: string; about: Part[]; starts: string; facts: WantedFact[] }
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
  versions: Array<{ version: number; note: string | null; saved_at: string; saved_by: string | null; digest: string }>
}

export interface Value {
  label: string
  value: unknown
}

export type StepState = 'waiting' | 'working' | 'done' | 'off' | 'failed' | 'stopped'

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
  approvals: Array<{ card: number; by: string; at: string; for: string; reason: string | null; can_take_back: boolean; taken_back: { by: string; at: string } | null }>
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
