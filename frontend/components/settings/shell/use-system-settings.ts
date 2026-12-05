'use client'

/**
 * PRD-293 §4.2 — the read of the install-wide settings (`GET /api/system-settings/by-category`) that the operator's
 * cards on Models, Voice and Socials, and the Blocked actions section, draw from.
 *
 * Each mount reads for itself and offers its rows by category. A failed read is an error with its message, never
 * an empty list. The writes are each section's own (`bulkUpdateSettings`, `resetSetting`,
 * `resetSettingsToDefaults` in `@/lib/api/system-settings`): each sends only the rows a person changed, and reads
 * again through `reload`.
 */
import { useCallback, useEffect, useState } from 'react'
import { toast } from 'sonner'

import { getSettingsByCategory } from '@/lib/api/system-settings'
import type { SystemSetting, SystemSettingsByCategory } from '@/lib/api/system-settings'

const LOAD_FAILED = 'Failed to load settings'
const LOAD_FAILED_TOAST = 'Failed to load system settings'

export interface SystemSettingsState {
  readonly loading: boolean
  /** The failed read's message; null when the read answered. */
  readonly error: string | null
  readonly settingsOf: (category: string) => SystemSetting[]
  readonly reload: () => Promise<void>
}

export function useSystemSettings(): SystemSettingsState {
  const [categories, setCategories] = useState<SystemSettingsByCategory[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const reload = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      setCategories(await getSettingsByCategory())
    } catch (err) {
      console.error('Failed to load system settings:', err)
      setError(err instanceof Error ? err.message : LOAD_FAILED)
      toast.error(LOAD_FAILED_TOAST)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void reload()
  }, [reload])

  const settingsOf = useCallback(
    (category: string) => categories.find((entry) => entry.category === category)?.settings ?? [],
    [categories],
  )
  return { loading, error, settingsOf, reload }
}
