'use client'

/**
 * PRD-293 §4.2 — the install-wide settings (`/api/system-settings`) a Platform section, or an install card, edits.
 *
 * The System Settings container used to read every category once and hand each sub-tab its rows, a save and a
 * reset. Each sub-tab is its own section now and mounts alone, so each mount reads through this hook. A save sends
 * the category's rows as the container did (the edited values, the others as loaded); a reset returns the category
 * to its defaults. Both read the settings again afterwards.
 */
import { useCallback, useEffect, useState } from 'react'
import { toast } from 'sonner'

import { bulkUpdateSettings, getSettingsByCategory, resetSettingsToDefaults } from '@/lib/api/system-settings'
import type { SystemSetting, SystemSettingsByCategory } from '@/lib/api/system-settings'

export interface SystemSettingsState {
  readonly loading: boolean
  /** The failed read's message; null when the read answered. */
  readonly error: string | null
  readonly saving: boolean
  readonly settingsOf: (category: string) => SystemSetting[]
  readonly save: (category: string, updates: Record<string, string>) => Promise<void>
  readonly reset: (category: string) => Promise<void>
  readonly reload: () => Promise<void>
}

/** The props every sub-tab body takes for one category. */
export interface CategoryProps {
  readonly settings: SystemSetting[]
  readonly onSave: (updates: Record<string, string>) => Promise<void>
  readonly saving: boolean
  readonly onReset: () => Promise<void>
}

export function categoryProps(state: SystemSettingsState, category: string): CategoryProps {
  return {
    settings: state.settingsOf(category),
    onSave: (updates) => state.save(category, updates),
    saving: state.saving,
    onReset: () => state.reset(category),
  }
}

/**
 * The rows a save sends: every row of the category but its secrets, an edited value where there is one. A secret
 * is saved on its own (PRD-293 §4.7), so a section's Save never sends one.
 */
function rowsToSave(rows: readonly SystemSetting[], updates: Record<string, string>) {
  return rows.filter((setting) => !setting.is_sensitive).map((setting) => ({
    id: setting.id,
    value: updates[setting.key] !== undefined ? updates[setting.key] : (setting.value || setting.default_value || ''),
  }))
}

// The statuses whose answer is a sentence for the person: a value its check refuses (422), a row the environment
// holds (409). Any other failure says only that the save failed.
const REFUSAL_STATUSES: ReadonlySet<number> = new Set([409, 422])

/** The server's sentence when it refused the save (apiClient's error carries the body's `detail`), else null. */
export function refusalOf(err: unknown): string | null {
  if (!(err instanceof Error) || !err.message) return null
  const status = (err as Error & { status?: number }).status
  return status !== undefined && REFUSAL_STATUSES.has(status) ? err.message : null
}

function useCategoryWrites(categories: readonly SystemSettingsByCategory[], reload: () => Promise<void>) {
  const [saving, setSaving] = useState(false)

  const save = useCallback(async (category: string, updates: Record<string, string>) => {
    setSaving(true)
    try {
      const rows = categories.find((entry) => entry.category === category)?.settings ?? []
      if (rows.length === 0) {
        toast.warning(`No settings found in ${category}`)
        return
      }
      const sent = rowsToSave(rows, updates)
      await bulkUpdateSettings(sent)
      toast.success(`Updated ${sent.length} settings in ${category}`)
      await reload()
    } catch (err) {
      console.error(`Failed to save ${category} settings:`, err)
      toast.error(refusalOf(err) ?? `Failed to save ${category} settings`)
    } finally {
      setSaving(false)
    }
  }, [categories, reload])

  const reset = useCallback(async (category: string) => {
    setSaving(true)
    try {
      await resetSettingsToDefaults(category)
      toast.success(`Reset ${category} settings to defaults`)
      await reload()
    } catch (err) {
      console.error('Failed to reset settings:', err)
      toast.error('Failed to reset settings to defaults')
    } finally {
      setSaving(false)
    }
  }, [reload])

  return { saving, save, reset }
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
      setError(err instanceof Error ? err.message : 'Failed to load settings')
      toast.error('Failed to load system settings')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void reload()
  }, [reload])

  const writes = useCategoryWrites(categories, reload)
  const settingsOf = useCallback(
    (category: string) => categories.find((entry) => entry.category === category)?.settings ?? [],
    [categories],
  )
  return { loading, error, settingsOf, reload, ...writes }
}
