'use client'

/**
 * PRD-293 US-405, US-111 — the operator's writes on the install's model rows, mounted only for the operator (the
 * rows' route answers a system admin only). The rows of `orchestrator_llm`, `system_llm` and `embeddings` are read
 * through the shell's `useSystemSettings` (`GET /api/system-settings/by-category`).
 *
 * - **A card's rows** save with the section's Save: only the rows a person edited, each marked `set_here` so the
 *   server stores a value equal to the default as set here, in one `bulk-update`. A save that moved the platform
 *   default for Auto says how many Auto agents moved with it.
 * - **The reranking switch** saves at once and alone, marked `set_here` too.
 * - **Reset** of one row set here (`POST /api/system-settings/reset-to-defaults?category&key`); the server refuses a
 *   row the environment holds.
 * - **Reset all** resets each of the three categories; it never touches a key.
 *
 * Every write rejects when refused, so its control says why. After one, the rows, the catalogue and every read
 * of an agent's model are read again (a new default for Auto moves the Auto agents still on it).
 */
import { useCallback, useMemo } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import { MODEL_CATALOG_KEY } from '@/components/models/catalog-query'
import { refreshAgentReads } from '@/components/settings/models/agents/use-move-agents'
import { useSystemSettings } from '@/components/settings/shell/use-system-settings'
import { bulkUpdateSettings, resetSetting, resetSettingsToDefaults } from '@/lib/api/system-settings'
import type { BulkUpdateRequest, SystemSetting } from '@/lib/api/system-settings'
import { useStepUp } from '@/lib/theme-host/api'
import { autoModelsMoved } from './copy'
import { MODEL_CATEGORIES } from './install-rows'
import type { ModelCategory } from './install-rows'

export type InstallRows = Readonly<Record<ModelCategory, readonly SystemSetting[]>>

export type InstallRowsRead =
  | { readonly state: 'loading' }
  | { readonly state: 'failed'; readonly retry: () => void }
  | { readonly state: 'ready'; readonly rows: InstallRows }

export interface InstallModels {
  readonly rows: InstallRowsRead
  saveRows(updates: readonly BulkUpdateRequest[]): Promise<void>
  resetRow(category: ModelCategory, key: string): Promise<void>
  resetAll(): Promise<void>
}

function rowsReadOf(rows: InstallRows, loading: boolean, failed: boolean, retry: () => void): InstallRowsRead {
  const any = MODEL_CATEGORIES.some((category) => rows[category].length > 0)
  if (failed && !any) return { state: 'failed', retry }
  if (loading && !any) return { state: 'loading' }
  return { state: 'ready', rows }
}

export function useInstallModels(): InstallModels {
  const client = useQueryClient()
  const settings = useSystemSettings()
  const { reload, settingsOf } = settings
  const rows = useMemo<InstallRows>(() => ({
    orchestrator_llm: settingsOf('orchestrator_llm'),
    system_llm: settingsOf('system_llm'),
    embeddings: settingsOf('embeddings'),
  }), [settingsOf])
  const readAgain = useCallback(async () => {
    void client.invalidateQueries({ queryKey: [...MODEL_CATALOG_KEY] })
    refreshAgentReads(client)
    await reload()
  }, [client, reload])

  const runBulkUpdate = useStepUp(bulkUpdateSettings)
  const runResetSetting = useStepUp(resetSetting)
  const runResetCategory = useStepUp(resetSettingsToDefaults)

  const saveRows = useCallback(async (updates: readonly BulkUpdateRequest[]) => {
    if (updates.length === 0) return
    try {
      const reply = await runBulkUpdate([...updates])
      const moved = reply.auto_models?.moved
      if (typeof moved === 'number' && moved > 0) toast.success(autoModelsMoved(moved))
    } finally {
      await readAgain()
    }
  }, [readAgain, runBulkUpdate])

  const resetRow = useCallback(async (category: ModelCategory, key: string) => {
    try {
      await runResetSetting(category, key)
    } finally {
      await readAgain()
    }
  }, [readAgain, runResetSetting])

  const resetAll = useCallback(async () => {
    try {
      for (const category of MODEL_CATEGORIES) await runResetCategory(category)
    } finally {
      await readAgain()
    }
  }, [readAgain, runResetCategory])

  const retry = useCallback(() => { void reload() }, [reload])
  return {
    rows: rowsReadOf(rows, settings.loading, settings.error !== null, retry),
    saveRows, resetRow, resetAll,
  }
}
