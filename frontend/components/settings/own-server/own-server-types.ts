/**
 * PRD-285 §5.4: the models on a workspace's own model server, as the routes under
 * `/api/marketplace/llm/own-server/` send and take them.
 *
 * The models already added are not a separate list: they are the rows of
 * `GET /api/marketplace/llm/installed` whose `serving_provider` is `own_server`
 * (`useWorkspaceModels`), so the agent model picker sees an add or a remove at once.
 */

/** The provider slug of "Your own model server". */
export const OWN_SERVER_PROVIDER = 'own_server'

export const OWN_SERVER_MODELS_PATH = '/api/marketplace/llm/own-server/models'
export const OWN_SERVER_AVAILABLE_PATH = `${OWN_SERVER_MODELS_PATH}/available`

/** One model the server lists. `context_window` is null when the server does not report it. */
export interface ServerModel {
  model_id: string
  context_window: number | null
  /** Already added to this workspace. */
  added: boolean
}

/** `GET …/own-server/models/available`: the host the list came from, and its models. */
export interface AvailableServerModels {
  host: string
  models: ServerModel[]
}

/** `PATCH …/own-server/models/{id}`: any of these. */
export interface OwnServerModelChanges {
  context_window?: number
  max_output_tokens?: number
  supports_functions?: boolean
  supports_vision?: boolean
  display_name?: string
}

/** `POST …/own-server/models`. */
export interface OwnServerModelCreate extends OwnServerModelChanges {
  model_id: string
  context_window: number
}

/** What the add and edit form holds; the two token fields as typed. */
export interface ServerModelFormValues {
  model_id: string
  context_window: string
  max_output_tokens: string
  supports_functions: boolean
  supports_vision: boolean
}

/** The form open in the dialog: a model to add, or an added one (its row `id`) to change. */
export type ServerModelFormTarget =
  | { mode: 'add'; values: ServerModelFormValues }
  | { mode: 'edit'; id: number; values: ServerModelFormValues }
