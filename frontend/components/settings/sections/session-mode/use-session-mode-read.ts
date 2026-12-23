'use client'

/**
 * PRD-234 S4, PRD-293 US-411 — what Settings → Session mode reads: `GET /health` (is session mode on), then, while it
 * is on, the paired computers (`GET /api/v1/cli-hosts`, every 15 s) and the session settings
 * (`GET /api/v1/cli-hosts/settings`, every 30 s).
 *
 * `/health` is the one shared query (hooks/use-backend-health.ts, P260-FX-27 M88): inside a theme's frame whose asleep
 * gate owns the poll (the theme's layout renders and its entry has the asleep slot) the section reads it; anywhere
 * else the section polls it. The section's first read is all three together, so a computers list that did not load
 * is the failed card with Retry, never "No computer paired yet".
 */
import { useQuery } from '@tanstack/react-query'

import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'
import { useBackendHealthQuery } from '@/hooks/use-backend-health'
import { useActiveTheme, useThemeLayout } from '@/hooks/use-studio-theme'
import { apiClient } from '@/lib/api-client'
import type { SlotId } from '@/lib/theme-host/registry-types'
import { FAILED_DETAIL } from './copy'
import type { HostRow, SessionModeSettings } from './session-mode-state'

/** The theme's frame owns the /health poll where it renders and the theme fills the asleep screen. */
const FRAME_POLL_SLOT: SlotId = 'asleep@1'
const HOSTS_POLL_MS = 15_000
const SETTINGS_POLL_MS = 30_000

export const SESSION_SETTINGS_KEY = ['cli-hosts', 'settings'] as const
const HOSTS_KEY = ['cli-hosts'] as const

/** What the section reads from GET /health. */
interface SessionModeHealth {
  edition?: string
  cli_runtime_enabled?: boolean
}

function useSessionModeHealth() {
  const gatePolls = useActiveTheme()?.slots.includes(FRAME_POLL_SLOT) ?? false
  const layout = useThemeLayout()
  const framePolls = gatePolls && layout === 'theme'
  return useBackendHealthQuery<SessionModeHealth>({ poll: !framePolls })
}

export interface SessionModeRead {
  readonly read: SectionRead
  /** Session mode is on on this install. */
  readonly enabled: boolean
  /** Undefined until read, and while session mode is off. */
  readonly hosts: readonly HostRow[] | undefined
  readonly settings: SessionModeSettings | undefined
}

export function useSessionModeRead(): SessionModeRead {
  const health = useSessionModeHealth()
  const enabled = health.data?.cli_runtime_enabled === true
  const hosts = useQuery({
    queryKey: HOSTS_KEY,
    queryFn: () => apiClient.request<{ hosts: HostRow[] }>('/api/v1/cli-hosts'),
    enabled,
    refetchInterval: HOSTS_POLL_MS,
  })
  const settings = useQuery({
    queryKey: SESSION_SETTINGS_KEY,
    queryFn: () => apiClient.request<SessionModeSettings>('/api/v1/cli-hosts/settings'),
    enabled,
    refetchInterval: SETTINGS_POLL_MS,
  })
  const reads = enabled ? [health, hosts, settings] : [health]
  return {
    read: sectionReadOf(reads, FAILED_DETAIL),
    enabled,
    hosts: hosts.data?.hosts,
    settings: settings.data,
  }
}
