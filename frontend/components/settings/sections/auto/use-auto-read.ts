'use client'

/**
 * PRD-293 US-404, US-207 — what Settings → Auto reads and saves, through apiClient: Auto's settings with their
 * defaults, what is stored and what can be reset (`GET /api/workspaces/current/orchestrator`), a save of the
 * changed fields (`PUT` on the same address, owners and admins) and the reset of one setting
 * (`POST …/orchestrator/reset`, owners and admins).
 *
 * The read is the section's own, under its own key: a failed read shows as failed, never as defaults, so it can
 * never be saved over real settings. A save's answer is put in place at once and the read is made again for the
 * facts beside the values; a reset answers the whole read, so only the Models section's read is made stale by it.
 *
 * The read's key sits under the key of the Models section's read of the same address (`ORCHESTRATOR_KEY`), so a
 * Models change that reads Auto's model again (a new default model, a key that moved Auto, agents moved) marks
 * this read stale too, and Auto shows the new model as soon as it is opened. A save here marks both stale.
 */
import { useCallback } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'

import { ORCHESTRATOR_KEY } from '@/components/settings/models/use-default-model'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'
import { apiClient } from '@/lib/api-client'
import { AUTO_SETTINGS_PATH, resetAutoSetting } from '@/lib/settings/auto-settings'
import type { AutoSettingPath } from '@/lib/settings/auto-settings'
import { autoReadOf } from './auto-values'
import type { AutoRead } from './auto-values'
import { FAILED_DETAIL } from './copy'

export const AUTO_READ_KEY = [...ORCHESTRATOR_KEY, 'auto-section'] as const

/** What a save answers: the values as stored, Auto's model included. */
interface SavedAuto {
  readonly orchestrator?: Partial<AutoRead>
}

export interface AutoReadState {
  readonly read: SectionRead
  /** Undefined until read. */
  readonly data: AutoRead | undefined
  /** Saves these fields; rejects when the server refused them. */
  save(body: Readonly<Record<string, unknown>>): Promise<void>
  /** Takes one setting back to its default; rejects when refused. */
  reset(path: AutoSettingPath): Promise<void>
}

export function useAutoRead(): AutoReadState {
  const client = useQueryClient()
  const query = useQuery({
    queryKey: AUTO_READ_KEY,
    queryFn: async () => autoReadOf(await apiClient.get<unknown>(AUTO_SETTINGS_PATH)),
    refetchOnWindowFocus: false,
  })
  const save = useCallback(async (body: Readonly<Record<string, unknown>>) => {
    const answer = await apiClient.put<SavedAuto>(AUTO_SETTINGS_PATH, body)
    const stored = answer?.orchestrator
    client.setQueryData<AutoRead>(AUTO_READ_KEY, (previous) => (previous && stored ? { ...previous, ...stored } : previous))
    void client.invalidateQueries({ queryKey: [...ORCHESTRATOR_KEY] })
  }, [client])
  const reset = useCallback(async (path: AutoSettingPath) => {
    client.setQueryData<AutoRead>(AUTO_READ_KEY, autoReadOf(await resetAutoSetting<AutoRead>(path)))
    void client.invalidateQueries({ queryKey: [...ORCHESTRATOR_KEY], exact: true })
  }, [client])
  return { read: sectionReadOf([query], FAILED_DETAIL), data: query.data, save, reset }
}
