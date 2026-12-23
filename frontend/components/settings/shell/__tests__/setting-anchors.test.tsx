/**
 * PRD-315 1.11 — a settings search result lands on its setting. "Search settings" links each setting of the register
 * to `settingAnchor(category, key)`; this walks the register and holds every setting outside an Advanced card to an
 * element with that id in the section the register puts it in. (The Advanced card draws its own rows' ids:
 * ../advanced/__tests__/advanced-card.test.tsx.)
 *
 * - The rows of the Models section are held in that section's own tests.
 * - While Socials is off its other rows are not drawn, as with the heartbeat's: sections/socials/__tests__.
 * - While the heartbeat is off its other rows are not drawn; a result for one of them lands on the line that says so.
 */
import type { ComponentType } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), put: vi.fn(), post: vi.fn(), request: vi.fn(), getSocialMediaTools: vi.fn() }))
const system = vi.hoisted(() => ({
  getSettingsByCategory: vi.fn(), bulkUpdateSettings: vi.fn(), resetSetting: vi.fn(), resetSettingsToDefaults: vi.fn(),
  saveSecret: vi.fn(), removeSecret: vi.fn(),
}))
const voiceApi = vi.hoisted(() => ({ getVoiceSettings: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/api/system-settings', () => system)
vi.mock('@/lib/voice/live/settings-read', () => voiceApi)
vi.mock('@/components/workspace-provider', () => {
  const workspace = { id: 'ws-1', name: 'Acme', role: 'owner', socials: { available: true, enabled: true } }
  return {
    useWorkspace: () => ({ workspace, isLoading: false, error: null, refreshWorkspace: vi.fn() }),
    useWorkspaceOptional: () => ({ workspace }),
  }
})
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }), usePathname: () => '/settings' }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), warning: vi.fn() } }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/hooks/use-model-policy', () => ({ useModelPolicy: () => ({ locked: false }) }))
vi.mock('@/components/models/model-field', () => ({ ModelField: () => null }))
vi.mock('@/components/settings/what-auto-depends-on', () => import('../../sections/auto/__tests__/depends-on-double'))

import type { SettingsSectionId } from '@/lib/settings/sections'
import { autoRead, serve } from '../../sections/auto/__tests__/auto-fixture'
import { AutoSection } from '../../sections/auto/auto-section'
import { BlockedActionsSection } from '../../sections/blocked-actions/blocked-actions-section'
import { category, row } from '../../sections/limits/__tests__/rows-fixture'
import { budget } from '../../sections/limits/budget/__tests__/budget-fixture'
import { LimitsSection } from '../../sections/limits/limits-section'
import { LoggingSection } from '../../sections/logging/logging-section'
import { SocialsSection } from '../../sections/socials/socials-section'
import { byCategory, operatorAnswer, voiceRows } from '../../sections/voice/__tests__/voice-fixtures'
import { VoiceSection } from '../../sections/voice/voice-section'
import type { SectionBodyProps } from '../section-bodies'
import { SETTINGS_REGISTER, searchedSettings, settingAnchor } from '../settings-register'
import type { RegisterSetting } from '../settings-register'

const BODIES: Readonly<Partial<Record<SettingsSectionId, ComponentType<SectionBodyProps>>>> = {
  auto: AutoSection,
  'blocked-actions': BlockedActionsSection,
  limits: LimitsSection,
  logging: LoggingSection,
  socials: SocialsSection,
  voice: VoiceSection,
}
/** Held to the same rule in its own tests. */
const HELD_ELSEWHERE: readonly SettingsSectionId[] = ['models']

const anchorOf = (setting: RegisterSetting) => settingAnchor(setting.category, setting.key)
const SEARCHED = searchedSettings().filter((setting) => !setting.advanced)

const INSTALL_ROWS = [
  category('api_rate_limiting', [
    row(1, 'api_rate_limiting', 'requests_per_minute', '60'), row(2, 'api_rate_limiting', 'server_key_requests_per_minute', '600'),
  ]),
  category('llm_cost_audit', [row(3, 'llm_cost_audit', 'spend_ceiling_usd', '20', { source: 'here' })]),
  category('system_logging', [row(4, 'system_logging', 'log_level', 'INFO'), row(5, 'system_logging', 'log_format', 'json')]),
  category('composio', [row(6, 'composio', 'denied_actions', '["SOME_ACTION"]')]),
  category('socials', [row(7, 'socials', 'enabled', 'true')]),
  ...byCategory(voiceRows()),
]

/** The media caps, which only Socials asks for. */
const MEDIA_TOOLS = {
  toolkits: [], offered: {}, defaults: {}, caps: { monthly_usd: 30, per_post_usd: 10, problem: null },
  spend: { month_usd: 0, period_end: '2027-01-01T00:00:00+00:00' },
}

/** The day's spend, which only Limits asks for. */
const DAILY_SPEND = {
  limit_usd: 20, limit_source: 'setting', spent_today_usd: 1,
  spend_day_started_at: '2026-12-05T00:00:00+00:00', spend_day_ends_at: '2026-12-06T00:00:00+00:00',
}

function draw(section: SettingsSectionId): void {
  const Body = BODIES[section]
  if (!Body) throw new Error(`no body for ${section}`)
  if (section === 'limits') {
    api.request.mockResolvedValue(DAILY_SPEND)
    api.get.mockResolvedValue(budget())
  }
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <Body isOperator readOnly={false} />
    </QueryClientProvider>,
  )
}

function missing(anchors: readonly string[]): readonly string[] {
  return anchors.filter((anchor) => document.getElementById(anchor) === null)
}

beforeEach(() => {
  window.localStorage.clear()
  serve(api)
  system.getSettingsByCategory.mockResolvedValue(INSTALL_ROWS)
  api.getSocialMediaTools.mockResolvedValue(MEDIA_TOOLS)
  voiceApi.getVoiceSettings.mockResolvedValue(operatorAnswer({ retell_voice_id: 'voice_fixture' }))
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('every setting a search finds has a row to land on (PRD-315 1.11)', () => {
  it('offers every setting of the register that has a name', () => {
    expect(searchedSettings()).toEqual(SETTINGS_REGISTER.filter((setting) => setting.label.trim() !== ''))
  })

  it('knows every section that holds one', () => {
    const sections = new Set(SEARCHED.map((setting) => setting.section))
    expect([...sections].sort()).toEqual([...Object.keys(BODIES), ...HELD_ELSEWHERE].sort())
  })

  it.each(Object.keys(BODIES) as SettingsSectionId[])('%s draws each of its settings with its id, once', async (section) => {
    const expected = SEARCHED.filter((setting) => setting.section === section).map(anchorOf)
    draw(section)
    await waitFor(() => expect(missing(expected)).toEqual([]))
    for (const anchor of expected) expect(document.querySelectorAll(`[id="${anchor}"]`)).toHaveLength(1)
  })

  it('a heartbeat setting still has somewhere to land while the heartbeat is off', async () => {
    const read = autoRead()
    serve(api, { read: { ...read, heartbeat: { ...read.heartbeat, enabled: false } } })
    draw('auto')
    const heartbeat = SEARCHED.map(anchorOf).filter((anchor) => anchor.includes('orchestrator.heartbeat.'))
    expect(heartbeat).toHaveLength(6)
    await waitFor(() => expect(missing(heartbeat)).toEqual([]))
    expect(document.getElementById(heartbeat[0])?.closest('[data-testid="auto-card-heartbeat"]')).not.toBeNull()
  })

  it('a voice that is not chosen lands beside the month it would be used in', async () => {
    voiceApi.getVoiceSettings.mockResolvedValue(operatorAnswer({ retell_voice_id: null }))
    draw('voice')
    const anchor = settingAnchor('workspace', 'voice_live.retell_voice_id')
    await waitFor(() => expect(missing([anchor])).toEqual([]))
    expect(document.getElementById(anchor)?.closest('[data-testid="voice-month"]')).not.toBeNull()
  })
})
