/**
 * PRD-288 Wave 3 (§11.3, D39) — the two data actions of Settings › Modules: export a module's
 * records, and delete them (the workspace's owner, after an export).
 * =====================================================================================================
 *
 * Export reads `exportModuleRecords` page after page until `next_cursor` is null, joins the pages
 * into ONE file and downloads it. A page that fails part-way stops the export and downloads
 * nothing. Delete goes through `useStepUp` (the fresh sign-in check); the server's refusal
 * sentence stays on the mutation's `error` for the dialog to show as it is. After either, the
 * module's record types (which carry `exported_at`) are read again.
 */
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import { useWorkspace } from '@/components/workspace-provider'
import { moduleRecordKeys } from '@/hooks/use-module-records'
import { apiClient } from '@/lib/api-client'
import {
  downloadJson,
  exportFileName,
  fetchAllExportPages,
  joinExportPages,
} from '@/lib/described-pages/edit/records-export'
import { exportFailedSentence } from '@/components/settings/modules/module-data-labels'
import { themeErrorMessage, useStepUp } from '@/lib/theme-host/api'

export interface ExportResult {
  readonly fileName: string
  readonly count: number
}

export interface DeleteResult {
  readonly deleted: number
  readonly kept: number
}

function useReloadTypes(moduleId: string): () => Promise<void> {
  const workspaceId = useWorkspace().workspace?.id
  const queryClient = useQueryClient()
  return () => queryClient.invalidateQueries({ queryKey: moduleRecordKeys.types(workspaceId, moduleId) })
}

/** Takes every page of the export and downloads one file; nothing is downloaded when a page fails. */
export function useExportModuleRecords(moduleId: string) {
  const reload = useReloadTypes(moduleId)
  return useMutation<ExportResult, unknown, void>({
    mutationFn: async () => {
      const pages = await fetchAllExportPages((cursor) => apiClient.exportModuleRecords(moduleId, cursor))
      const file = joinExportPages(pages)
      const fileName = exportFileName(moduleId, file.exported_at)
      downloadJson(fileName, file)
      const count = Object.values(file.records).reduce((total, records) => total + records.length, 0)
      return { fileName, count }
    },
    onSuccess: async () => {
      await reload()
    },
    onError: (error) => {
      toast.error(exportFailedSentence(themeErrorMessage(error)))
    },
  })
}

/** Deletes the module's records in this workspace (owner, step-up, after an export). */
export function useDeleteModuleRecords(moduleId: string) {
  const reload = useReloadTypes(moduleId)
  const remove = useStepUp((id: string) => apiClient.deleteModuleRecords(id))
  return useMutation<DeleteResult, unknown, void>({
    mutationFn: () => remove(moduleId),
    onSuccess: async () => {
      await reload()
    },
  })
}
