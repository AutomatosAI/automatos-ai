/**
 * PRD-287 §4.3 — how the model popup asks the catalogue (`GET /api/marketplace/llm/catalog`).
 *
 * Search, the filters and the paging all run on the server, so a model outside the first page is
 * found by name. Every read goes through `apiClient`, and every query key starts with
 * MODEL_CATALOG_KEY, so a saved key refreshes the popup and every field at once.
 */
import { apiClient } from '@/lib/api-client'
import type { CatalogAnswer, CatalogFilters, ModelPurpose } from './model-types'

export const CATALOG_PATH = '/api/marketplace/llm/catalog'
/** PRD-287 §4.4: sixty models load at a time. */
export const CATALOG_PAGE_SIZE = 60
/** The field reads its own model by name, on its provider; a page this size holds nearly every match. */
export const CURRENT_LOOKUP_LIMIT = 200
export const MODEL_CATALOG_KEY = ['model-catalog'] as const

export interface CatalogRequest {
  purpose: ModelPurpose
  search: string
  filters: CatalogFilters
  includeNoTools: boolean
  /** One serving provider only (the field's lookup); the server normalises an alias. */
  provider?: string | null
  offset: number
  limit: number
}

/** The filters as the server's parameters; a filter left empty sends nothing. */
function filterParams(filters: CatalogFilters): [string, string][] {
  const params: [string, string][] = []
  if (filters.accepts) params.push(['accepts', filters.accepts])
  if (filters.can) params.push(['can', filters.can])
  if (filters.whoPays) params.push(['who_pays', filters.whoPays])
  if (filters.callableOnly) params.push(['callable_only', 'true'])
  return params
}

/** The catalogue path for one request, query string included. */
export function catalogPath(request: CatalogRequest): string {
  const params = new URLSearchParams([['purpose', request.purpose], ...filterParams(request.filters)])
  const search = request.search.trim()
  if (search) params.set('search', search)
  if (request.provider) params.set('provider', request.provider)
  if (request.includeNoTools) params.set('include_no_tools', 'true')
  params.set('offset', String(request.offset))
  params.set('limit', String(request.limit))
  return `${CATALOG_PATH}?${params.toString()}`
}

export function fetchCatalogPage(request: CatalogRequest): Promise<CatalogAnswer> {
  return apiClient.get<CatalogAnswer>(catalogPath(request))
}

/** The offset of the next page, or undefined once every model the answer counts is loaded. */
export function nextOffset(pages: readonly CatalogAnswer[]): number | undefined {
  const last = pages[pages.length - 1]
  if (!last || last.models.length === 0) return undefined
  const loaded = pages.reduce((count, page) => count + page.models.length, 0)
  return loaded < last.total ? loaded : undefined
}
