/**
 * PRD-288 Wave 3 (§11.6) — changing a described page by hand: save the workspace's version, go back
 * to the default, approve or refuse a version that waits, and compare two versions.
 * ==================================================================================================
 *
 * Each write answers with the page as the server now shows it, and that answer replaces the page
 * query (`modulePageKeys.page`), so the page redraws without another request. The menu is not
 * reloaded: a page change adds and removes no menu entry. Saving does not toast a refusal: the
 * editor shows the server's sentence beside the document, so nothing the person did is lost. The
 * other writes toast it (`themeErrorMessage`).
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import { useWorkspace } from '@/components/workspace-provider'
import { modulePageKeys } from '@/hooks/use-module-page'
import { apiClient } from '@/lib/api-client'
import type { PageMessage } from '@/lib/dashboards/types'
import type { ModulePageAnswer, PageComparison } from '@/lib/described-pages/types'
import { themeErrorMessage } from '@/lib/theme-host/api'

export type CompareAgainst = 'default' | 'waiting'

export interface SaveVersionInput {
  readonly document: PageMessage
  readonly note?: string
}

export interface DecideInput {
  readonly versionId: string
  readonly decision: 'approve' | 'refuse'
}

const COMPARE_PART = 'compare'

function usePageKeys(moduleId: string, pageId: string) {
  const workspaceId = useWorkspace().workspace?.id
  return {
    page: modulePageKeys.page(workspaceId, moduleId, pageId),
    compare: [...modulePageKeys.page(workspaceId, moduleId, pageId), COMPARE_PART] as const,
  }
}

/** The page answer into the page query, and any comparison left over from the old state dropped. */
function usePutAnswer(moduleId: string, pageId: string) {
  const queryClient = useQueryClient()
  const keys = usePageKeys(moduleId, pageId)
  return (answer: ModulePageAnswer) => {
    queryClient.setQueryData(keys.page, answer)
    queryClient.removeQueries({ queryKey: keys.compare })
  }
}

/** Saves the workspace's version (a manager; a waiting one on an install that needs approval). */
export function useSaveModulePageVersion(moduleId: string, pageId: string) {
  const putAnswer = usePutAnswer(moduleId, pageId)
  return useMutation<ModulePageAnswer, unknown, SaveVersionInput>({
    mutationFn: ({ document, note }) => apiClient.saveModulePageVersion(moduleId, pageId, document, note),
    onSuccess: putAnswer,
  })
}

/** Removes the workspace's version (and a waiting one): the default is shown again. */
export function useBackToDefault(moduleId: string, pageId: string) {
  const putAnswer = usePutAnswer(moduleId, pageId)
  return useMutation<ModulePageAnswer, unknown, void>({
    mutationFn: () => apiClient.removeModulePageVersion(moduleId, pageId),
    onSuccess: putAnswer,
    onError: (error) => {
      toast.error(themeErrorMessage(error))
    },
  })
}

/** Approves or refuses the version that waits (another manager's, never one's own). */
export function useDecideModulePageVersion(moduleId: string, pageId: string) {
  const putAnswer = usePutAnswer(moduleId, pageId)
  return useMutation<ModulePageAnswer, unknown, DecideInput>({
    mutationFn: ({ versionId, decision }) => apiClient.decideModulePageVersion(moduleId, pageId, versionId, decision),
    onSuccess: putAnswer,
    onError: (error) => {
      toast.error(themeErrorMessage(error))
    },
  })
}

/** The shown version beside the default, or beside the one that waits; `null` asks for nothing. */
export function useModulePageComparison(moduleId: string, pageId: string, against: CompareAgainst | null) {
  const keys = usePageKeys(moduleId, pageId)
  return useQuery<PageComparison>({
    queryKey: [...keys.compare, against],
    enabled: against !== null,
    queryFn: () => apiClient.compareModulePage(moduleId, pageId, against as CompareAgainst),
    retry: false,
  })
}
