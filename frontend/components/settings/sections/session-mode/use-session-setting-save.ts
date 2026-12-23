'use client'

/**
 * PRD-239 S6c — saving one of Session mode's two choices (the default permission mode, where a folder-less ticket
 * runs): `PUT /api/v1/cli-hosts/settings` with the one field, then the settings are read again. Each choice applies
 * at once, outside the section's Save; a refusal rejects, so the choice goes back and the card says why.
 */
import { useCallback } from 'react'
import { useQueryClient } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'
import type { SessionSettingChange } from './session-mode-state'
import { SESSION_SETTINGS_KEY } from './use-session-mode-read'

export function useSessionSettingSave(): (change: SessionSettingChange) => Promise<void> {
  const client = useQueryClient()
  return useCallback(async (change: SessionSettingChange) => {
    await apiClient.request('/api/v1/cli-hosts/settings', { method: 'PUT', body: JSON.stringify(change) })
    await client.invalidateQueries({ queryKey: SESSION_SETTINGS_KEY })
  }, [client])
}
