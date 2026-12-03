/**
 * PRD-290 §5.6 (US-203) — what a described page's room and ticket buttons open for the record the address names
 * (lib/described-pages/opens.ts), asked only when the page has such a button and the address names a record. Keyed by
 * workspace, so switching workspaces asks again.
 */
import { useQuery } from '@tanstack/react-query'

import { useWorkspace } from '@/components/workspace-provider'
import { getPageOpens } from '@/lib/described-pages/opens'
import type { PageOpens } from '@/lib/described-pages/types'

const OPENS_STALE_MS = 15_000

export const pageOpensKeys = {
  opens: (ws: string | undefined, moduleId: string, pageId: string, recordId: string | null) =>
    ['modules', ws, 'page-opens', moduleId, pageId, recordId] as const,
}

export function useModulePageOpens(moduleId: string, pageId: string, recordId: string | null) {
  const ws = useWorkspace().workspace?.id
  return useQuery<PageOpens>({
    queryKey: pageOpensKeys.opens(ws, moduleId, pageId, recordId),
    enabled: !!ws && moduleId !== '' && pageId !== '' && recordId !== null,
    queryFn: () => getPageOpens(moduleId, pageId, recordId as string),
    staleTime: OPENS_STALE_MS,
    retry: false,
  })
}
