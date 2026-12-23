/**
 * A new agent's model settings, and where its model comes from.
 *
 * The model is data: the platform default (system_settings orchestrator_llm), which a
 * platform admin sets in System Settings > System & Embeddings. The UI reads it from
 * GET /api/models/platform-default (the backend's default_route) into a module-level
 * cache and keeps no provider or model id of its own, so changing the default needs no
 * frontend release; orchestrator/tests/test_auto_model_from_config_frontend_parity.py
 * fails if one comes back. Only the sampling defaults below live here.
 *
 * LLM_DEFAULTS.provider and .model_id are getters on that cache. Read before the API
 * has answered they are ''. A model_config that names no model is harmless: the backend
 * refuses to save one (422, api/agent_model_config.py), so the agent keeps the model it has.
 *
 * PRD-315 2.12: the API is asked only once a session is ready (hooks/use-llm-defaults-loader.ts
 * says when). Asked while this module loaded, before sign-in was, it answered 401, and on a slow
 * connection a signed-in person was told their session had ended.
 */
import { apiClient } from '@/lib/api-client'

const PLATFORM_DEFAULT_ROUTE_PATH = '/api/models/platform-default'

/** A model route: the model and the provider that serves it. */
export interface ModelRoute {
  provider: string
  model_id: string
}

/** No model picked yet: the platform default fills it in once the API answers. */
export const NO_MODEL_ROUTE: ModelRoute = { provider: '', model_id: '' }

/** A new agent's model_config: the platform default's route and the sampling defaults. */
export interface LLMDefaults extends ModelRoute {
  temperature: number
  max_tokens: number
  top_p: number
  frequency_penalty: number
  presence_penalty: number
}

// The platform default as last read from the API, and the read in flight (one at a time).
let platformDefaultRoute: ModelRoute = NO_MODEL_ROUTE
let priming: Promise<void> | null = null
// Whether there is a session to ask with. Until there is, nothing here calls the API.
let sessionReady = false

/** Remember the platform default route (a reply naming no model leaves the cache as it was). */
export function setPlatformDefaultRoute(route: ModelRoute | null | undefined): void {
  if (route?.model_id) platformDefaultRoute = { provider: route.provider, model_id: route.model_id }
}

/** Say whether a session is ready to ask with; once it is, the cache is filled. */
export function setPlatformDefaultSession(ready: boolean): void {
  sessionReady = ready
  if (ready) void primePlatformDefaultRoute()
}

/** The platform default route, from the API. */
export function fetchPlatformDefaultRoute(): Promise<ModelRoute> {
  return apiClient.get<ModelRoute>(PLATFORM_DEFAULT_ROUTE_PATH)
}

/**
 * Read the platform default into the cache. Concurrent calls share one read; a read
 * that leaves the cache empty (a failure, a reply naming no model, a stub apiClient
 * that throws or returns no promise) is swallowed, and the next call reads again. With no
 * session yet, it asks nothing.
 */
export function primePlatformDefaultRoute(): Promise<void> {
  if (!sessionReady) return Promise.resolve()
  if (!priming) {
    priming = Promise.resolve()
      .then(() => fetchPlatformDefaultRoute())
      .then((route) => setPlatformDefaultRoute(route))
      .catch(() => undefined)
      .then(() => { if (!platformDefaultRoute.model_id) priming = null })
  }
  return priming
}

/** The cached route; an empty cache asks the API (again), once a session is ready. */
function cachedRoute(): ModelRoute {
  if (!platformDefaultRoute.model_id) void primePlatformDefaultRoute()
  return platformDefaultRoute
}

export const LLM_DEFAULTS: LLMDefaults = {
  get provider() { return cachedRoute().provider },
  get model_id() { return cachedRoute().model_id },
  temperature: 0.7,
  max_tokens: 2000,
  top_p: 1.0,
  frequency_penalty: 0.0,
  presence_penalty: 0.0,
}

/**
 * A fresh model_config for useState initializers: a snapshot (the spread reads the
 * getters once) on ``route`` when given, else on the cached platform default.
 */
export function getDefaultModelConfig(route?: ModelRoute): LLMDefaults {
  return { ...LLM_DEFAULTS, ...route }
}
