/**
 * PRD-286 Wave 2 — the API shapes behind Tools & Integrations, typed once.
 *
 * An app is a service a workspace connects (Gmail); a tool is one action an app gives an agent.
 * `GET /api/tools/connected` answers the connected apps and the apps agents need that are not
 * connected; `GET /api/tools/marketplace` answers one page of the catalogue; the per-app actions
 * route answers the app's tools with this workspace's on/off. Every field the server may leave out
 * is optional here, and the readers in hooks/use-tools-api.ts default the lists.
 */

/** An agent, by id and name: one that has the app assigned. */
export interface AgentRef {
  readonly id: number
  readonly name: string
}

/** One trigger an app offers, as the catalogue's synced metadata holds it: an object, or (in
 * older synced rows) just its name as a string. */
export type AppTrigger = string | AppTriggerDetails

export interface AppTriggerDetails {
  readonly name?: string
  readonly display_name?: string
  readonly description?: string
  readonly trigger_name?: string
}

/** One connected app of `GET /api/tools/connected`; its status is always `active`. */
export interface ConnectedApp {
  readonly id?: number | null
  readonly app_name: string
  readonly status?: string
  readonly connected_at?: string | null
  readonly connection_id?: string | null
  readonly display_name?: string | null
  readonly description?: string | null
  readonly logo_url?: string | null
  readonly categories?: readonly string[] | null
  readonly action_count?: number | null
  readonly trigger_count?: number | null
  readonly triggers?: readonly AppTrigger[] | null
  /** The agents that have it assigned. */
  readonly agents?: readonly AgentRef[] | null
}

/** An app at least one agent has assigned and switched on, which the workspace has not connected.
 * Described from the catalogue cache with the same keys as a connected app. */
export interface NeedsConnectingApp {
  readonly app_name: string
  readonly display_name?: string | null
  readonly description?: string | null
  readonly logo_url?: string | null
  readonly categories?: readonly string[] | null
  readonly action_count?: number | null
  readonly trigger_count?: number | null
  readonly auth_schemes?: readonly string[] | null
  readonly triggers?: readonly AppTrigger[] | null
  /** The agents that need it. */
  readonly agents?: readonly AgentRef[] | null
}

/** `GET /api/tools/connected`. */
export interface WorkspaceAppsAnswer {
  readonly apps: readonly ConnectedApp[]
  readonly total: number
  readonly needs_connecting: readonly NeedsConnectingApp[]
}

/** One app of `GET /api/tools/marketplace` (orchestrator/api/tools.py AppOut). */
export interface CatalogueApp {
  readonly id?: number
  readonly app_name: string
  readonly display_name?: string | null
  readonly description?: string | null
  readonly logo_url?: string | null
  readonly categories?: readonly string[] | null
  readonly auth_schemes?: readonly string[] | null
  readonly action_count?: number | null
  readonly trigger_count?: number | null
  readonly triggers?: readonly AppTrigger[] | null
}

/** One page of `GET /api/tools/marketplace`. */
export interface CataloguePage {
  readonly apps: readonly CatalogueApp[]
  readonly total_apps: number
  readonly last_synced?: string | null
}

/** One tool of `GET /api/tools/{app}/actions`, with this workspace's on/off. */
export interface AppAction {
  readonly name: string
  readonly display_name?: string | null
  readonly description?: string | null
  readonly enabled: boolean
}

/** `DELETE /api/composio/connections/{app}` when it disconnected. */
export interface DisconnectAnswer {
  readonly status: string
  readonly app_name: string
}
