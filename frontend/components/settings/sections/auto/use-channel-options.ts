'use client'

/**
 * PRD-293 US-404 (PRD-55) — the channels Auto can send approvals to, for the "Channel for approvals" row: in-app,
 * each connected platform once (the workspace's integrations, then its channels: `connectedChannelsFrom`), and
 * the webhook. A failed read of either list only leaves its platforms out, as before; the value stored is always
 * offered, so a save never changes it unasked. Read only for a person who may change the row.
 */
import { useQuery } from '@tanstack/react-query'

import { connectedChannelsFrom } from '@/components/settings/orchestrator-settings-config'
import { apiClient } from '@/lib/api-client'
import { IN_APP_CHANNEL, WEBHOOK_CHANNEL, platformLabel } from './copy'
import type { ChoiceOption } from './controls'

const INTEGRATIONS_PATH = '/api/workspaces/current/integrations'
const CHANNELS_PATH = '/api/channels'

async function connectedPlatforms(): Promise<readonly string[]> {
  const [integrations, channels] = await Promise.all([
    apiClient.get<unknown>(INTEGRATIONS_PATH).catch((error: unknown) => {
      console.error('[settings] the integrations for the approvals channel did not load', error)
      return {}
    }),
    apiClient.get<unknown>(CHANNELS_PATH).catch((error: unknown) => {
      console.error('[settings] the channels for the approvals channel did not load', error)
      return []
    }),
  ])
  return connectedChannelsFrom(integrations, channels).map((channel) => channel.platform)
}

/** The words for a stored channel value. */
export function channelLabel(value: string): string {
  if (value === IN_APP_CHANNEL.value) return IN_APP_CHANNEL.label
  if (value === WEBHOOK_CHANNEL.value) return WEBHOOK_CHANNEL.label
  return platformLabel(value)
}

/** The options, with `stored` among them. */
function channelOptions(platforms: readonly string[], stored: string): readonly ChoiceOption[] {
  const values = [IN_APP_CHANNEL.value, ...platforms, WEBHOOK_CHANNEL.value]
  const all = values.includes(stored) || !stored ? values : [...values, stored]
  return all.map((value) => ({ value, label: channelLabel(value) }))
}

export function useChannelOptions(enabled: boolean, stored: string): readonly ChoiceOption[] {
  const platforms = useQuery({
    queryKey: ['settings', 'auto', 'approval-channels'],
    queryFn: connectedPlatforms,
    enabled,
    refetchOnWindowFocus: false,
  })
  return channelOptions(platforms.data ?? [], stored)
}
