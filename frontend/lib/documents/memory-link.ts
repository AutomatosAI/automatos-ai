/**
 * PRD-315 8.2 — the address of Knowledge Base's Memory with its search filled in: where a memory ⌘K found opens.
 * Memory has no address for one memory, so the search that found it is carried over.
 */
import { sectionHref } from './sections'

export const MEMORY_SEARCH_PARAM = 'q'

export function memorySearchHref(query: string): string {
  const wanted = query.trim()
  const memory = sectionHref('memory')
  return wanted ? `${memory}?${MEMORY_SEARCH_PARAM}=${encodeURIComponent(wanted)}` : memory
}
