/**
 * The answers Settings → Voice's tests read: the section's one read (`GET /api/voice/live-status`, for a member
 * and for the operator), the install's `voice` rows, and a refusal as apiClient throws it. Each test file mocks
 * the modules itself; this file only builds the data and the render.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render } from '@testing-library/react'

import type { SystemSetting } from '@/lib/api/system-settings'
import type { VoiceInstallCard, VoiceSettingsRead } from '@/lib/voice/live/settings-read'
import { VoiceSection } from '../voice-section'

export const SETTER = 'Install Operator'
export const SET_DAY = '5 December 2026'
const SET = { set_at: '2026-12-05T09:30:00+00:00', set_by_name: SETTER }
const NOBODY = { set_at: null, set_by_name: null }

export const INSTALL_CARD: VoiceInstallCard = {
  armed: false,
  live_enabled: { on: true, ...SET },
  retell_api_key: { is_set: true, ...SET },
  retell_webhook_secret: { is_set: false, ...NOBODY },
  retell_agent_id: { value: 'agent_fixture_id', is_set: true, ...SET },
}

export function voiceAnswer(over: Partial<VoiceSettingsRead> = {}): VoiceSettingsRead {
  return {
    available: true,
    reason: null,
    platform_enabled: true,
    workspace_enabled: true,
    retell_voice_id: null,
    used_minutes: 12,
    cap_minutes: 100,
    active_calls: 0,
    max_call_minutes: 15,
    viewer_is_admin: false,
    install: null,
    ...over,
  }
}

export function operatorAnswer(over: Partial<VoiceSettingsRead> = {}): VoiceSettingsRead {
  return voiceAnswer({ viewer_is_admin: true, install: INSTALL_CARD, ...over })
}

function row(id: number, key: string, value: string | null, defaultValue: string | null, sensitive = false): SystemSetting {
  return {
    id, category: 'voice', key, value, value_type: 'string', description: null, is_sensitive: sensitive,
    is_required: false, default_value: defaultValue, validation_rules: null, created_at: '2026-09-23T00:00:00Z',
    updated_at: '2026-09-23T00:00:00Z', created_by: 'seed',
  }
}

/** The install's rows: the switch at `live`, the agent id at `agentId`; both defaults are off and empty. */
export function voiceRows(live = 'false', agentId = ''): SystemSetting[] {
  return [
    row(1, 'live_enabled', live, 'false'),
    row(2, 'retell_api_key', null, null, true),
    row(3, 'retell_webhook_secret', null, null, true),
    row(4, 'retell_agent_id', agentId, ''),
  ]
}

export function byCategory(rows: SystemSetting[]) {
  return rows.length ? [{ category: 'voice', settings: rows, total_count: rows.length }] : []
}

/** A refusal as apiClient throws it: the status, and the parsed body with its detail. */
export function refusal(status: number, detail: unknown): Error {
  const message = typeof detail === 'string' ? detail : JSON.stringify(detail)
  return Object.assign(new Error(message), { status, body: { detail } })
}

export function renderSection(isOperator: boolean, readOnly = false, extra: ReactNode = null) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <VoiceSection isOperator={isOperator} readOnly={readOnly} />
      {extra}
    </QueryClientProvider>,
  )
}
