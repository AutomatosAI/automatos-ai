'use client'

/**
 * PRD-293 US-406 — one change of the workspace's theme settings, saved at once: `PUT /api/themes/settings` with only
 * the key that changed (manage + step-up, through the theme hook, which reads the settings again on success). A
 * refusal rejects with the server's own sentence and its status, so the row says why and puts its value back.
 */
import { useCallback } from 'react'

import { usePutThemeSettings } from '@/hooks/use-installed-themes'
import type { ThemeSettingsChange } from '@/lib/api-client'
import { themeErrorMessage } from '@/lib/theme-host/api'

function statusOf(error: unknown): number | undefined {
  const status = (error as { status?: unknown } | null | undefined)?.status
  return typeof status === 'number' ? status : undefined
}

/** The refusal in the server's words, with its status (a part shows a 4xx sentence as it is). */
function themeRefusalOf(error: unknown): Error {
  return Object.assign(new Error(themeErrorMessage(error)), { status: statusOf(error) })
}

export type SaveThemeSettings = (change: ThemeSettingsChange) => Promise<void>

export function useThemeSettingsSave(): SaveThemeSettings {
  const { mutateAsync } = usePutThemeSettings()
  return useCallback(async (change: ThemeSettingsChange) => {
    try {
      await mutateAsync(change)
    } catch (error) {
      throw themeRefusalOf(error)
    }
  }, [mutateAsync])
}
