/**
 * The pure helpers Settings → Auto draws from (PRD-263 PR-1E-a, US-017, US-054): one connected channel per
 * platform for the approvals list, and the weekly review's three modes, where a stored mode the list does not
 * offer shows as Report only.
 */
import { describe, it, expect } from 'vitest'
import {
  HARNESS_MODE_OPTIONS,
  connectedChannelsFrom,
  harnessModeOption,
} from '../orchestrator-settings-config'

describe('connectedChannelsFrom', () => {
  it('lists configured integrations first, then one channel per platform not yet seen', () => {
    const integrations = { telegram_bot_token: { configured: true }, slack_bot_token: { configured: false } }
    const channels = [{ id: 5, platform: 'telegram' }, { id: 6, platform: 'slack' }, { id: 7, platform: 'slack' }]

    expect(connectedChannelsFrom(integrations, channels)).toEqual([
      { key: 'telegram_bot_token', platform: 'telegram' },
      { key: 'channel:6', platform: 'slack' },
    ])
    expect(connectedChannelsFrom({}, [])).toEqual([])
  })
})

describe('harnessModeOption', () => {
  it('shows an offered mode as itself and anything else as Report only', () => {
    // PRD-263 US-054 offers Propose, so a stored propose now shows as itself.
    expect(HARNESS_MODE_OPTIONS.map((option) => option.value)).toEqual(['report_only', 'propose', 'disabled'])
    expect(harnessModeOption('disabled').label).toBe('Disabled')
    expect(harnessModeOption('propose').label).toBe('Propose')
    for (const mode of ['full_auto', 'manual', undefined]) {
      expect(harnessModeOption(mode).value).toBe('report_only')
    }
  })
})
