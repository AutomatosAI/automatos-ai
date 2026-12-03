/**
 * PRD-288 §11.6 — a described page as this caller sees it (`GET /api/modules/{id}/pages/{page_id}`).
 *
 * React Query over apiClient.getModulePage, keyed by workspace so switching workspaces clears it. An answer
 * the browser cannot read (a document off the catalogue) is not asked for again: the page is refused whole.
 * Nothing is read from the browser's own storage (§11.7).
 */
import { useQuery } from '@tanstack/react-query'

import { useWorkspace } from '@/components/workspace-provider'
import { apiClient } from '@/lib/api-client'
import { isRefusedDocument } from '@/lib/described-pages/requests'
import type { ModulePageAnswer } from '@/lib/described-pages/types'

export const modulePageKeys = {
  page: (ws: string | undefined, moduleId: string, pageId: string) => ['modules', ws, 'page', moduleId, pageId] as const,
}

const PAGE_STALE_MS = 15_000
const PAGE_READ_RETRIES = 2
const CLIENT_ERROR_FLOOR = 400
const SERVER_ERROR_FLOOR = 500

/** True for a refusal the same request will meet again: a 4xx, or a document the browser cannot read. */
export function isLastingRefusal(error: unknown): boolean {
  if (isRefusedDocument(error)) return true
  const status = (error as { status?: unknown } | null | undefined)?.status
  return typeof status === 'number' && status >= CLIENT_ERROR_FLOOR && status < SERVER_ERROR_FLOOR
}

/** The page as this caller sees it: its document, where it comes from, and what they may do with it. */
export function useModulePage(moduleId: string, pageId: string) {
  const ws = useWorkspace().workspace?.id
  return useQuery<ModulePageAnswer>({
    queryKey: modulePageKeys.page(ws, moduleId, pageId),
    enabled: !!ws && moduleId !== '' && pageId !== '',
    queryFn: () => apiClient.getModulePage(moduleId, pageId),
    retry: (failures, error) => !isLastingRefusal(error) && failures < PAGE_READ_RETRIES,
    staleTime: PAGE_STALE_MS,
  })
}
