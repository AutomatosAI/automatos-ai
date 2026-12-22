/**
 * PRD-287 §4.3 (US-301) — the model catalogue read as the model popup sees it.
 *
 * Mirrors `CatalogOut`, `LLMModelOut`, `ProviderGroupOut` and `ReasonOut` in
 * `orchestrator/api/llm_marketplace.py` (only the fields the popup reads). Reason and note codes
 * are an open set: the server may add one (the limit, Azure deployments), so nothing here
 * switches on a closed list of them; a screen shows the server's own sentence.
 */
import { canonicalProvider } from '@/lib/api/model-policy'

/** What the model is chosen for: Auto's seat, an agent, or a list to read. */
export type ModelPurpose = 'auto' | 'agent' | 'list'

/** `accepts`: an input the model takes (its `input_modalities`). */
export type AcceptsFilter = 'text' | 'image' | 'file' | 'audio' | 'video'

/** `can`: what the model can do. A fact that is not known is not "yes". */
export type AbilityFilter = 'tools' | 'vision' | 'json' | 'reasoning'

/** `who_pays`: the access answer's stable words (PRD-287 R5). */
export type WhoPays = 'own_key' | 'credits' | 'install_key' | 'free' | 'own_server'

/** A stable code and the plain sentence the server wrote for it. */
export interface ModelReason {
  code: string
  message: string
}

/** One route of the catalogue: a model as one serving provider offers it. */
export interface CatalogModel {
  id: number
  /** The maker (vendor), e.g. `anthropic`. */
  provider: string
  vendor: string
  /** The provider that serves the call, e.g. `openrouter`: what a model save stores as `provider`. */
  serving_provider: string
  serving_provider_label: string
  route_label: string
  model_id: string
  display_name: string
  model_family: string | null
  description: string | null
  /** 0 when the provider does not publish it. */
  context_window: number
  max_output_tokens: number
  input_cost_per_1k: number
  output_cost_per_1k: number
  is_free: boolean
  /** False: no price is published for this route (it is not free). */
  price_known: boolean
  supports_functions: boolean
  supports_vision: boolean
  status: string
  /** Its serving provider's suggested model: the one editorial mark (R12). */
  is_suggested: boolean
  input_modalities?: string[] | null
  supports_json_mode?: boolean | null
  supports_reasoning?: boolean | null
  /** Auto's thinking level reaches this route and model: the server's own rule for sending it. */
  takes_thinking_level?: boolean
  /** This workspace can call the model's provider now. */
  callable: boolean
  /** Who pays a call; empty while the model is not callable. Read as an open string. */
  who_pays?: string | null
  choosable?: boolean | null
  not_choosable_reason?: ModelReason | null
  /** A fact that does not bar choosing it (no tool calling, or not known). */
  note?: ModelReason | null
  /**
   * R6 (US-405): the provider that serves an agent already on this model while its own provider cannot be
   * called (`openrouter`), or null. The model stays not choosable: a new choice never relies on it.
   */
  served_by?: string | null
}

/** One chat provider as this workspace can call it: a closed group is drawn from this. */
export interface ProviderGroupInfo {
  provider: string
  label: string
  callable: boolean
  who_pays?: string | null
  reason?: ModelReason | null
  /** The workspace's own key: `works`, `refused`, `not_checked`; empty with no key. */
  key_state?: string | null
  model_count: number
  models_a_key_would_add: number
  /** Bedrock only: the region the install's Bedrock calls go to; null for every other provider. */
  region?: string | null
}

/** `GET /api/marketplace/llm/catalog`, as far as the popup reads it. */
export interface CatalogAnswer {
  models: CatalogModel[]
  total: number
  provider_labels?: Record<string, string>
  /** Null under the install lock: no closed groups and no key to add. */
  provider_groups?: ProviderGroupInfo[] | null
  /**
   * The workspace is limited to its chosen models (US-401). For Auto and an agent the server lists
   * only the list; for `list` every model, those off the list not choosable (`outside_limit`).
   */
  limited?: boolean
}

/** The pair every model save stores: the model id and the provider that serves it. */
export interface ModelRoute {
  model_id: string
  provider: string
}

/** A route as a page holds it before anything is chosen: either part may be missing. */
export interface ModelValue {
  model_id?: string | null
  provider?: string | null
}

/** The popup's filters; each runs on the server. */
export interface CatalogFilters {
  accepts: AcceptsFilter | null
  can: AbilityFilter | null
  whoPays: WhoPays | null
  callableOnly: boolean
}

export const NO_FILTERS: CatalogFilters = { accepts: null, can: null, whoPays: null, callableOnly: false }

/** The key state the server sends for a key the provider refused. */
export const KEY_REFUSED = 'refused'

/** The reason the catalogue gives a model off the owner's list while the workspace is limited (US-401). */
export const REASON_OUTSIDE_LIMIT = 'outside_limit'

/** The reason the catalogue gives a model whose provider refused the workspace's own key (D26, US-405). */
export const REASON_KEY_REFUSED = 'key_refused'

/** True when nothing bars choosing the model for the purpose asked (a note never does). */
export function isChoosable(model: CatalogModel): boolean {
  return !model.not_choosable_reason && model.choosable !== false
}

/** True when the page's route names this catalogue row; providers are compared by their canonical names. */
export function isSameRoute(route: ModelValue | null | undefined, model: CatalogModel): boolean {
  if (!route?.model_id || route.model_id !== model.model_id) return false
  return !route.provider || canonicalProvider(route.provider) === canonicalProvider(model.serving_provider)
}

/** The route a pick stores. */
export function routeOf(model: CatalogModel): ModelRoute {
  return { model_id: model.model_id, provider: model.serving_provider }
}

/** True when any filter is set. */
export function hasFilters(filters: CatalogFilters): boolean {
  return Boolean(filters.accepts || filters.can || filters.whoPays || filters.callableOnly)
}
