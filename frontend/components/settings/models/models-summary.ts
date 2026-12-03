/**
 * PRD-287 §4.5 — what the Models tab's header reads from the catalogue (`GET /api/marketplace/llm/catalog`,
 * `CatalogOut` in `orchestrator/api/llm_marketplace.py`): the providers block (`provider_groups`), the
 * per-provider counts, when each list was last refreshed and which providers have a list to refresh.
 */
import type { CatalogAnswer, ModelValue } from '@/components/models/model-types'

/** The catalogue answer with the fields only the Models tab reads. */
export interface ModelsSummaryAnswer extends CatalogAnswer {
  /** Serving provider → how many models (unfiltered). */
  providers?: Record<string, number>
  /** Serving provider → when its list was last refreshed (ISO, UTC), or null. */
  last_synced?: Record<string, string | null>
  /** The providers whose list a system admin can refresh. */
  syncable?: string[]
}

export interface UsableCount {
  models: number
  providers: number
}

/**
 * How many models from how many providers this workspace can use: the callable providers of the block.
 * Under the install lock there is no block, and every model listed is the lock's: all of them count.
 */
export function usableCount(answer: ModelsSummaryAnswer): UsableCount {
  const groups = answer.provider_groups
  if (groups) {
    const open = groups.filter((group) => group.callable)
    return { models: open.reduce((sum, group) => sum + group.model_count, 0), providers: open.length }
  }
  const counted = Object.values(answer.providers ?? {}).filter((count) => count > 0)
  return { models: answer.total, providers: counted.length }
}

/** The latest refresh of any provider's list, as an ISO time, or null when none was ever made. */
export function lastUpdated(lastSynced: Record<string, string | null> | undefined): string | null {
  const times = Object.values(lastSynced ?? {}).filter((when): when is string => Boolean(when && !Number.isNaN(Date.parse(when))))
  if (times.length === 0) return null
  return times.reduce((latest, when) => (Date.parse(when) > Date.parse(latest) ? when : latest))
}

/** A refresh time as the person's locale writes it. */
export function readableTime(iso: string): string {
  return new Date(iso).toLocaleString()
}

/** A link's model key: `<serving provider>:<model id>` (the old Marketplace's route key), or a bare model id. */
const ROUTE_KEY = /^([a-z0-9][a-z0-9_-]{0,63}):(\S+)$/

export function parseModelKey(key: string): ModelValue {
  const trimmed = key.trim()
  const route = ROUTE_KEY.exec(trimmed)
  if (!route) return { model_id: trimmed, provider: null }
  return { model_id: route[2], provider: route[1] }
}
