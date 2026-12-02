/**
 * PRD-286 Wave 2 — one shape for an app wherever Tools & Integrations draws it: a connected app,
 * an app agents need, or a catalogue app. Cards and the details popup read only this, so the three
 * API shapes (lib/tools/app-types.ts) are mapped once, here.
 */
import type {
  AgentRef,
  AppTrigger,
  CatalogueApp,
  ConnectedApp,
  NeedsConnectingApp,
} from '@/lib/tools/app-types'
import { needsConnectingReason } from '@/lib/tools/app-types'
import { appSlug } from '@/lib/tools/links'

export const NO_DESCRIPTION = 'No description available'
const FALLBACK_CATEGORY = 'Integration'

export interface AppView {
  /** The app's name as the API knows it (GMAIL). */
  readonly name: string
  readonly displayName: string
  readonly description: string
  readonly logo?: string
  readonly categories: readonly string[]
  readonly actionCount: number
  readonly triggerCount: number
  /** How the app signs in (the catalogue's `auth_schemes`). */
  readonly authSchemes: readonly string[]
  readonly triggers: readonly AppTrigger[]
  readonly connected: boolean
  /** The agents that have it assigned. */
  readonly agents: readonly AgentRef[]
  readonly connectedAt: string | null
  /** The connection row's id, when connected. */
  readonly id?: number
  /** PRD-286 §4.7: it was connected and the provider ended the sign-in (Needs connecting, reason
   * `expired`). Its Connect reads Reconnect; the flow is the same. */
  readonly expired?: boolean
}

export type SortKey = 'name' | 'updated'

export interface ToolsStatsValues {
  readonly connectedApps: number
  readonly needsConnecting: number
  readonly toolsAvailable: number
  readonly triggers: number
}

function countOf(value: number | null | undefined): number {
  return typeof value === 'number' && value > 0 ? value : 0
}

function textOf(value: string | null | undefined): string | undefined {
  return typeof value === 'string' && value.trim() ? value.trim() : undefined
}

interface Common {
  readonly app_name: string
  readonly display_name?: string | null
  readonly description?: string | null
  readonly logo_url?: string | null
  readonly categories?: readonly string[] | null
  readonly action_count?: number | null
  readonly trigger_count?: number | null
  readonly agents?: readonly AgentRef[] | null
}

function commonView(app: Common): Omit<AppView, 'connected' | 'authSchemes' | 'triggers' | 'connectedAt'> {
  return {
    name: app.app_name,
    displayName: textOf(app.display_name) ?? app.app_name,
    description: textOf(app.description) ?? NO_DESCRIPTION,
    logo: textOf(app.logo_url),
    categories: app.categories ?? [],
    actionCount: countOf(app.action_count),
    triggerCount: countOf(app.trigger_count),
    agents: app.agents ?? [],
  }
}

export function connectedAppView(app: ConnectedApp): AppView {
  return {
    ...commonView(app),
    authSchemes: [],
    triggers: app.triggers ?? [],
    connected: true,
    connectedAt: app.connected_at ?? null,
    id: typeof app.id === 'number' ? app.id : undefined,
  }
}

export function needsConnectingView(app: NeedsConnectingApp): AppView {
  return {
    ...commonView(app),
    authSchemes: app.auth_schemes ?? [],
    triggers: app.triggers ?? [],
    connected: false,
    connectedAt: null,
    expired: needsConnectingReason(app) === 'expired',
  }
}

export function catalogueAppView(app: CatalogueApp): AppView {
  return {
    ...commonView({ ...app, agents: [] }),
    authSchemes: app.auth_schemes ?? [],
    triggers: app.triggers ?? [],
    connected: false,
    connectedAt: null,
  }
}

export function slugOf(app: Pick<AppView, 'name'>): string {
  return appSlug(app.name)
}

export function sameApp(a: string, b: string): boolean {
  return a.toUpperCase() === b.toUpperCase()
}

export function firstCategory(app: AppView): string {
  return app.categories[0] ?? FALLBACK_CATEGORY
}

/** The browser-side search of Your apps and Needs connecting: name, display name, description. */
export function matchesSearch(app: AppView, query: string): boolean {
  const wanted = query.trim().toLowerCase()
  if (!wanted) return true
  return [app.displayName, app.name, app.description].some((text) => text.toLowerCase().includes(wanted))
}

function connectedTime(app: AppView): number {
  const time = app.connectedAt ? new Date(app.connectedAt).getTime() : 0
  return Number.isNaN(time) ? 0 : time
}

/** Name: A to Z by display name. Updated: the most recently connected first. */
export function sortApps(apps: readonly AppView[], sortBy: SortKey): AppView[] {
  const byName = (a: AppView, b: AppView) => a.displayName.localeCompare(b.displayName)
  const byUpdated = (a: AppView, b: AppView) => connectedTime(b) - connectedTime(a)
  return [...apps].sort(sortBy === 'updated' ? byUpdated : byName)
}

/** The stats row: what is connected, what agents still need, and what the connected apps give them. */
export function toolsStats(connected: readonly AppView[], needed: readonly AppView[]): ToolsStatsValues {
  return {
    connectedApps: connected.length,
    needsConnecting: needed.length,
    toolsAvailable: connected.reduce((sum, app) => sum + app.actionCount, 0),
    triggers: connected.reduce((sum, app) => sum + app.triggerCount, 0),
  }
}

/** "OAuth2", "API Key" … as the catalogue's cards have always written a sign-in method. */
export function formatAuthScheme(scheme: string): string {
  const normalized = scheme.toLowerCase()
  if (normalized.includes('oauth')) return 'OAuth2'
  if (normalized.includes('bearer')) return 'Bearer Token'
  if (normalized.includes('api_key') || normalized.includes('apikey')) return 'API Key'
  if (normalized.includes('basic')) return 'Basic Auth'
  return scheme.replace(/_/g, ' ').toUpperCase()
}
