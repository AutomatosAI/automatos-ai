/**
 * PRD-287 §4.5 item 5 (US-401, D2, D21) — the owner's limit as its routes answer it.
 *
 * Mirrors `LimitOut`, `ChangeOut`, `PreviewOut`, `AgentOut`, `DefaultOut` and `ListedModelOut` in
 * `orchestrator/api/model_limit.py`:
 *
 * - `GET  /api/models/limit/models`: the switch, the list, the workspace's default, whether the caller may change them;
 * - `PUT  /api/models/limit/switch`: `{ limited, confirm?, move_agents? }`;
 * - `POST /api/models/limit/models`: `{ models: [{ provider, model_id }] }` (adding stops nothing: no preview);
 * - `POST /api/models/limit/models/remove`: `{ models, confirm?, move_agents? }`.
 *
 * Without `confirm` the switch and the removal answer a preview (`done: false`) and change nothing.
 */

export const LIMIT_PATH = '/api/models/limit/models'
export const LIMIT_SWITCH_PATH = '/api/models/limit/switch'
export const LIMIT_REMOVE_PATH = '/api/models/limit/models/remove'
export const MODEL_LIMIT_KEY = ['model-limit'] as const

/** One model on the list, by its route. */
export interface ListedModel {
  provider: string
  provider_label: string
  model_id: string
  display_name: string
}

/** An agent, by its name in this workspace, and the model it runs on. */
export interface LimitAgent {
  agent_id: number
  name: string
  provider: string
  model_id: string
}

/** The workspace's default (the model Auto runs on, D23); `inside`: on the list (after the change, in a preview). */
export interface LimitDefault {
  provider: string
  model_id: string
  inside: boolean
}

export interface LimitPreview {
  would_stop: LimitAgent[]
  default: LimitDefault
  move_offered: boolean
  no_move_reason?: string | null
}

export interface LimitRead {
  limited: boolean
  can_change: boolean
  models: ListedModel[]
  default: LimitDefault
}

export interface LimitChange {
  /** False: the preview; nothing changed. */
  done: boolean
  preview: LimitPreview
  moved: LimitAgent[]
  limit: LimitRead
}

/** A change waiting for the person's confirm, with what the server said it would do. */
export type PendingChange =
  | { kind: 'switch-on'; preview: LimitPreview; startsWith: readonly ListedModel[] }
  | { kind: 'switch-off' }
  | { kind: 'remove'; model: ListedModel; preview: LimitPreview }
