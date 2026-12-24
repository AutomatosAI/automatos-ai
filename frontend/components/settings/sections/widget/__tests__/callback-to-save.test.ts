/**
 * A site's callback is saved as one block, which the server puts in place of the stored one. The form shows the switch
 * and one destination, so everything else stored in the block goes back as it was read.
 */
import { describe, expect, it } from 'vitest'

import type { CallbackDestination, CallbackSettings, Site } from '@/lib/sites/types'

import { callbackOf, callbackToSave } from '../site-model'

const SET_OVER_THE_API = {
  sla_hours: 24, team_capacity: 'full', working_hours_only: true, rate_limit_per_hour: 10,
  working_hours: { tz: 'Europe/Lisbon', mon: { start: '09:00', end: '18:00' } },
}
const TELEGRAM: CallbackDestination = { platform: 'telegram', chat_id: '-100123' }
const HOOK: CallbackDestination = { platform: 'webhook', webhook_url: 'https://example.com/hook' }

function siteWith(callback: unknown): Site {
  return {
    id: 's1', workspace_id: 'w1', type: 'custom', external_id: null, display_name: 'Docs', status: 'active',
    settings: callback === undefined ? {} : { callback: callback as CallbackSettings },
    capabilities: {
      has_cart: false, has_catalog: false, has_volume_discounts: false, has_customer_records: false,
      has_working_hours_source: false, supports_theme_override: false,
    },
    created_at: '2026-11-01T00:00:00Z', updated_at: '2026-11-01T00:00:00Z',
  }
}

describe('callbackToSave', () => {
  const site = siteWith({ ...SET_OVER_THE_API, enabled: true, destinations: [TELEGRAM, HOOK] })

  it('the switch changes only the switch', () => {
    expect(callbackToSave(site, { enabled: false }))
      .toEqual({ ...SET_OVER_THE_API, enabled: false, destinations: [TELEGRAM, HOOK] })
  })

  it('a new destination replaces the one shown and keeps the rest of the block', () => {
    const slack: CallbackDestination = { platform: 'slack', channel_id: 'C01' }
    expect(callbackToSave(site, { destinations: [slack] }))
      .toEqual({ ...SET_OVER_THE_API, enabled: true, destinations: [slack, HOOK] })
  })

  it('keeps what else is stored in the shown destination while its platform stays', () => {
    const stored = siteWith({ enabled: true, destinations: [{ ...TELEGRAM, note: 'sales' }] })
    expect(callbackToSave(stored, { destinations: [{ platform: 'telegram', chat_id: '-100999' }] }).destinations)
      .toEqual([{ platform: 'telegram', chat_id: '-100999', note: 'sales' }])
  })

  it('Off leaves nowhere to send to', () => {
    expect(callbackToSave(site, { destinations: [] })).toEqual({ ...SET_OVER_THE_API, enabled: true, destinations: [] })
  })

  it('leaves out a stored entry that names no platform, so the switch is not refused for it', () => {
    const stored = siteWith({ enabled: true, destinations: [{ type: 'email', to: 'shop@example.com' }, HOOK] })
    expect(callbackOf(stored).destinations).toEqual([HOOK])
    expect(callbackToSave(stored, { enabled: false }).destinations).toEqual([HOOK])
  })

  it('a site that never saved one starts off, with no destination', () => {
    expect(callbackToSave(siteWith(undefined), { enabled: true })).toEqual({ enabled: true, destinations: [] })
  })
})
