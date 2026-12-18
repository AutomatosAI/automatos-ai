/**
 * PRD-285 §5.4: the models on a workspace's own model server, as the routes under
 * `/api/marketplace/llm/own-server/` send and take them.
 *
 * The models already added are not a separate list: they are the catalogue's rows on `own_server`
 * (`GET /api/marketplace/llm/catalog?provider=own_server`, `useAddedServerModels`), so the model popup
 * sees an add or a remove at once.
 */

/** The provider slug of "Your own model server". */
export const OWN_SERVER_PROVIDER = 'own_server'

/** How the provider slug `own_server` reads where a select lists provider slugs (PRD-285 US-303). */
export const OWN_SERVER_LABEL = 'Your own model server'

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

/** The fields a model is added and changed with. */
interface OwnServerModelFields {
  context_window?: number
  supports_functions?: boolean
  supports_vision?: boolean
  /** It thinks before it answers: an agent's thinking level is sent to it. */
  supports_reasoning?: boolean
  display_name?: string
}

/** `PATCH …/own-server/models/{id}`: any of these. `max_output_tokens: null` resets it to the default. */
export interface OwnServerModelChanges extends OwnServerModelFields {
  max_output_tokens?: number | null
}

/** `POST …/own-server/models`. `max_output_tokens` left out takes the default. */
export interface OwnServerModelCreate extends OwnServerModelFields {
  model_id: string
  context_window: number
  max_output_tokens?: number
}

/** What the add and edit form holds; the two token fields as typed. */
export interface ServerModelFormValues {
  model_id: string
  context_window: string
  max_output_tokens: string
  supports_functions: boolean
  supports_vision: boolean
  supports_reasoning: boolean
}

/** The form open in the dialog: a model to add, or an added one (its row `id`) to change. */
export type ServerModelFormTarget =
  | { mode: 'add'; values: ServerModelFormValues }
  | { mode: 'edit'; id: number; values: ServerModelFormValues }
