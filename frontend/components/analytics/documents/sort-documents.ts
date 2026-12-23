/** The Documents table's order (PRD-315 6.3): one column at a time, either way. */
import type { AnalyticsDocument } from '@/hooks/unified-analytics/documents'

export type SortField = 'name' | 'size' | 'lastAccessed' | 'ragQueries'

export interface Sort {
  readonly field: SortField
  readonly direction: 'asc' | 'desc'
}

/** Documents no agent has read come first: they are what a person opens the tab to find. */
export const FIRST_SORT: Sort = { field: 'lastAccessed', direction: 'asc' }

/** Pressing a column sorts by it, largest first; pressing it again turns the order round. */
export function sortAfterPress(sort: Sort, field: SortField): Sort {
  if (sort.field !== field) return { field, direction: 'desc' }
  return { field, direction: sort.direction === 'asc' ? 'desc' : 'asc' }
}

/** A document never read is older than any that was. */
function lastRead(document: AnalyticsDocument): number {
  return document.lastAccessed ? new Date(document.lastAccessed).getTime() : Number.NEGATIVE_INFINITY
}

function ascending(field: SortField, a: AnalyticsDocument, b: AnalyticsDocument): number {
  if (field === 'name') return a.name.localeCompare(b.name)
  const [left, right] = field === 'lastAccessed' ? [lastRead(a), lastRead(b)] : [a[field], b[field]]
  if (left === right) return 0
  return left < right ? -1 : 1
}

export function sortedDocuments(documents: readonly AnalyticsDocument[], { field, direction }: Sort): AnalyticsDocument[] {
  const sign = direction === 'asc' ? 1 : -1
  return [...documents].sort((a, b) => sign * ascending(field, a, b))
}
