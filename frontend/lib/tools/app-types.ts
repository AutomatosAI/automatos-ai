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

/**
 * Why an app is under Needs connecting (PRD-286 §4.7): `agents`, an agent has it assigned and the
 * workspace has not connected it; `expired`, it was connected and the provider ended the sign-in
 * (listed whether or not an agent has it; the server sends these first).
 */
export type NeedsConnectingReason = 'agents' | 'expired'

/** An app the workspace has not connected that it should: one an agent has assigned and switched
 * on, or one whose sign-in expired. Described from the catalogue cache with the same keys as a
 * connected app. */
export interface NeedsConnectingApp {
  readonly app_name: string
  /** Read with needsConnectingReason: an older server sends none. */
  readonly reason?: string | null
  readonly display_name?: string | null
  readonly description?: string | null
  readonly logo_url?: string | null
  readonly categories?: readonly string[] | null
  readonly action_count?: number | null
  readonly trigger_count?: number | null
  readonly auth_schemes?: readonly string[] | null
  readonly triggers?: readonly AppTrigger[] | null
  /** The agents that need it (or, for an expired app, that use it; possibly none). */
  readonly agents?: readonly AgentRef[] | null
}

/** Why the app is listed: `expired` only when the server says so; anything else (none, from an
 * older server, or a reason this build does not know) reads as `agents`, so the entry still draws. */
export function needsConnectingReason(app: Pick<NeedsConnectingApp, 'reason'>): NeedsConnectingReason {
  return app.reason === 'expired' ? 'expired' : 'agents'
}

/** The names of the apps whose sign-in expired, upper-cased, from a `needs_connecting` list. */
export function expiredAppNames(needed: readonly NeedsConnectingApp[]): ReadonlySet<string> {
  return new Set(needed.filter((app) => needsConnectingReason(app) === 'expired').map((app) => app.app_name.toUpperCase()))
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
