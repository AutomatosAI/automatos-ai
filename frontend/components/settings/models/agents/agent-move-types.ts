/**
 * PRD-287 §4.6 and §4.7 (US-402, US-403, US-405) — agents that cannot run, and moving them, as the routes
 * answer. Mirrors `orchestrator/api/model_moves_out.py` and `orchestrator/api/agent_model_moves.py`:
 *
 * - `GET  /api/models/agents/cannot-run`: each agent that cannot run, its reason and its fix; and each agent
 *   that runs through a fallback (R6), with the server's sentence;
 * - `POST /api/models/agents/move`: `{ agent_ids, to: "default" | "fix" }`, answered with who moved and who
 *   did not, each with why;
 * - the key Save (`POST /api/keys`) and Test (`POST /api/keys/{id}/test`) answers' `auto_move` and
 *   `agents_to_move`, both null unless the key passed (R16).
 *
 * Reason codes are read as an open set: the screens show the server's sentence.
 */

export const CANNOT_RUN_PATH = '/api/models/agents/cannot-run'
export const MOVE_AGENTS_PATH = '/api/models/agents/move'
export const CANNOT_RUN_KEY = ['models-agents-cannot-run'] as const

/** Where a move sends the agents: the workspace's default, or each one's fix. */
export type MoveTarget = 'default' | 'fix'

/** The two reason codes a provider's key can open: their rows link to the provider's block. */
export const KEY_REASONS: ReadonlySet<string> = new Set(['not_callable', 'key_refused'])

export interface MoveReason {
  code: string
  message: string
}

/** An agent, by its name in this workspace, and the model it runs on. */
export interface AgentOnModel {
  agent_id: number
  name: string
  provider: string
  provider_label: string
  model_id: string
}

/** An agent whose model cannot run (a key's `agents_to_move` lists these). */
export interface AgentNotCallable extends AgentOnModel {
  is_auto: boolean
  reason: MoveReason
}

/** The one-press fix: a suggested model the save would take. */
export interface AgentFix {
  provider: string
  provider_label: string
  model_id: string
  display_name: string
}

export interface AgentCannotRun extends AgentNotCallable {
  /** Null: no provider can be called, or no model a save would take. */
  fix: AgentFix | null
}

/** An agent that runs through a fallback (R6). */
export interface AgentByFallback extends AgentOnModel {
  is_auto: boolean
  served_by: string
  served_by_label: string
  /** "running through OpenRouter (no OpenAI key)" */
  message: string
}

export interface CannotRunRead {
  agents: AgentCannotRun[]
  total: number
  /** How many were not listed (at most `listed_max` are). */
  more: number
  listed_max: number
  running_by_fallback: AgentByFallback[]
  limited: boolean
}

export interface NotMovedAgent {
  agent_id: number
  /** Null: no agent with this id in the workspace. */
  name: string | null
  reason: string
}

export interface MoveAnswer {
  moved: AgentOnModel[]
  not_moved: NotMovedAgent[]
}

/** What a passing key did to Auto (US-402, PRD-322 D6). */
export interface AutoMove {
  moved: boolean
  /** moved | auto_can_run | no_suggested_model | refused | no_auto | failed (an open set). */
  code: string
  provider?: string | null
  model_id?: string | null
  /** "Auto still needs a model: …" */
  reason?: string | null
  /** Validated 1-click switch offer when Auto can already run on another provider/model (PRD-322 D6). */
  suggested_provider?: string | null
  suggested_model_id?: string | null
}

/** The agents whose model still cannot be called after the key (US-403), for "Move them too". */
export interface AgentsToMove {
  agents: AgentNotCallable[]
  total: number
  more: number
  listed_max: number
  /** The list could not be read; the key is saved all the same. */
  error?: string | null
}

/** The two fields a key's Save and Test answers carry (R16); null unless the key passed. */
export interface KeyFollowUpFields {
  auto_move?: AutoMove | null
  agents_to_move?: AgentsToMove | null
}
