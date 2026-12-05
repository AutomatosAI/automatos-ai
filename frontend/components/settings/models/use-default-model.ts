/**
 * PRD-287 §4.5 and D23 — the route and query keys of the workspace's default model, which is the model Auto runs
 * on. There is no separate setting: Settings → Models (`../sections/models/use-auto-model.ts`) reads and saves the
 * same route Auto's settings do, `GET`/`PUT /api/workspaces/current/orchestrator`, whose `llm` block is the Auto
 * row's model; the install's default pair is `GET /api/models/platform-default`. A move of agents reads Auto's
 * model again (`agents/use-move-agents.ts`).
 */

export const ORCHESTRATOR_PATH = '/api/workspaces/current/orchestrator'
export const ORCHESTRATOR_KEY = ['orchestrator-config'] as const
export const PLATFORM_DEFAULT_KEY = ['platform-default-route'] as const

/** As much of the orchestrator read as the default model uses. */
export interface OrchestratorLlmRead {
  llm?: { provider?: string | null; model_id?: string | null; follows_install_default?: boolean } | null
}
