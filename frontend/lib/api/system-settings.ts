/**
 * System Settings API Client
 * ==========================
 *
 * API client for managing system-wide configuration settings.
 * Replaces .env file with database-backed settings management.
 *
 * A row marked `is_sensitive` never carries its value (PRD-293 §4.7): the server
 * sends `is_set`, and when and by whom it was set. A secret is saved on its own
 * (`saveSecret`) and removed on its own (`removeSecret`); a bulk update that sends
 * a secret empty keeps the value it has.
 *
 * Each row says where its value comes from (PRD-293 §4.6): `here` (set on a screen
 * or through Auto), `environment` (the row's value is then the environment's) or
 * `default`; and whether it is `locked` (only the environment can change it: the
 * server refuses a write or a reset). `resetSetting` resets one row.
 */

import { apiClient } from '../api-client'

export interface SystemSetting {
  id: number
  category: string
  key: string
  /** Always null for a row marked `is_sensitive`. */
  value: string | null
  value_type: string
  description: string | null
  is_sensitive: boolean
  is_required: boolean
  /** Always null for a row marked `is_sensitive`. */
  default_value: string | null
  validation_rules: Record<string, any> | null
  created_at: string
  updated_at: string
  created_by: string
  /** Whether the row holds a value; the only thing a secret's row says about its value. */
  is_set?: boolean
  /** When a person last saved the row (from a screen or through Auto); null when nobody has. */
  set_at?: string | null
  /** That person's name, when it is known. */
  set_by_name?: string | null
  /** The Settings section that draws the row, from the settings register; null for a row it does not list. */
  section?: string | null
  /** The row's label on a screen, from the register. */
  label?: string | null
  /** One sentence saying what the setting does, from the register. */
  help?: string | null
  /** Where the value in force comes from. */
  source?: SettingSource
  /** True when only the environment can change it. */
  locked?: boolean
}

/** Set here (a screen or Auto), by the environment, or the default. */
export type SettingSource = 'default' | 'here' | 'environment'

export interface SystemSettingsByCategory {
  category: string
  settings: SystemSetting[]
  total_count: number
}

export interface BulkUpdateRequest {
  id: number
  /** A secret sent empty keeps the value it has. */
  value?: string
  /** Empties a secret; refused for any other row. */
  remove?: boolean
  /** The person chose this value on the screen: a row not yet set here is set here even at the value it shows. */
  set_here?: boolean
}

/** What a save that moved the platform default for Auto did to the Auto agents (api/system_settings.py). */
export interface AutoModelsRestamp {
  target?: string
  moved?: number
  current?: number
  chosen?: number
  by_route?: Record<string, number>
}

export interface BulkUpdateReply {
  message: string
  /** The rows the update changed, as the list answers them. */
  settings: SystemSetting[]
  /** Present when the update changed orchestrator_llm provider or model. */
  auto_models?: AutoModelsRestamp
}

export interface ResetReply {
  message: string
  /** The rows the reset changed. A reset never changes a secret. */
  settings: SystemSetting[]
}

/**
 * Get settings grouped by category
 */
export async function getSettingsByCategory(): Promise<SystemSettingsByCategory[]> {
  const response = await apiClient.request('/api/system-settings/by-category')
  return response.data || response
}

/**
 * Bulk update multiple settings
 */
export async function bulkUpdateSettings(updates: BulkUpdateRequest[]): Promise<BulkUpdateReply> {
  const response = await apiClient.request('/api/system-settings/bulk-update', {
    method: 'POST',
    body: updates
  })
  return response.data || response
}

/**
 * Save one secret on its own; answers its row (without the value) as it now is.
 */
export async function saveSecret(id: number, value: string): Promise<SystemSetting | undefined> {
  const reply = await bulkUpdateSettings([{ id, value }])
  return reply.settings?.find((row) => row.id === id)
}

/**
 * Remove one secret; answers its row as it now is.
 */
export async function removeSecret(id: number): Promise<SystemSetting | undefined> {
  const reply = await bulkUpdateSettings([{ id, remove: true }])
  return reply.settings?.find((row) => row.id === id)
}

/**
 * Reset settings to default values
 */
export async function resetSettingsToDefaults(category?: string): Promise<ResetReply> {
  const params = category ? { category } : {}
  const response = await apiClient.request('/api/system-settings/reset-to-defaults', {
    method: 'POST',
    params
  })
  return response.data || response
}

/**
 * Reset one row: it returns to the environment's value or the default, and loses
 * who set it and when. Refused for a locked row; a secret is never reset.
 */
export async function resetSetting(category: string, key: string): Promise<ResetReply> {
  const response = await apiClient.request('/api/system-settings/reset-to-defaults', {
    method: 'POST',
    params: { category, key }
  })
  return response.data || response
}
