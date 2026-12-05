/**
 * System Settings API Client
 * ==========================
 * 
 * API client for managing system-wide configuration settings.
 * Replaces .env file with database-backed settings management.
 */

import { apiClient } from '../api-client'

export interface SystemSetting {
  id: number
  category: string
  key: string
  value: string | null
  value_type: string
  description: string | null
  is_sensitive: boolean
  is_required: boolean
  default_value: string | null
  validation_rules: Record<string, any> | null
  created_at: string
  updated_at: string
  created_by: string
}

export interface SystemSettingsByCategory {
  category: string
  settings: SystemSetting[]
  total_count: number
}

export interface BulkUpdateRequest {
  id: number
  value: string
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
  /** Present when the update changed orchestrator_llm provider or model. */
  auto_models?: AutoModelsRestamp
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
 * Reset settings to default values
 */
export async function resetSettingsToDefaults(category?: string): Promise<{ message: string }> {
  const params = category ? { category } : {}
  const response = await apiClient.request('/api/system-settings/reset-to-defaults', {
    method: 'POST',
    params
  })
  return response.data || response
}
