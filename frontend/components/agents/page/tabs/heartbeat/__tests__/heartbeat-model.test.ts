/** PRD-291 §4.3 — the Heartbeat tab's pure helpers. */
import { describe, expect, it } from 'vitest'

import {
  DEFAULT_HEARTBEAT, INTERVAL_OPTIONS, MAX_INTERVAL_MINUTES, MIN_INTERVAL_MINUTES, heartbeatConfigOf, heartbeatPayload,
  intervalOptionsFor, reportChoiceOf, sameHeartbeat, withHeartbeatField,
} from '../heartbeat-model'

describe('the interval choices', () => {
  it("offers only intervals the config route accepts (5 to 1440 minutes), so no Weekly", () => {
    expect(MIN_INTERVAL_MINUTES).toBe(5)
    expect(MAX_INTERVAL_MINUTES).toBe(1440)
    expect(INTERVAL_OPTIONS.length).toBeGreaterThan(0)
    for (const option of INTERVAL_OPTIONS) {
      expect(option.minutes).toBeGreaterThanOrEqual(MIN_INTERVAL_MINUTES)
      expect(option.minutes).toBeLessThanOrEqual(MAX_INTERVAL_MINUTES)
    }
    expect(INTERVAL_OPTIONS.map((option) => option.label)).not.toContain('Weekly')
  })

  it('adds a stored interval that is not offered as its own choice, in order, and leaves a listed one alone', () => {
    expect(intervalOptionsFor(60)).toEqual(INTERVAL_OPTIONS)
    const options = intervalOptionsFor(45)
    expect(options).toContainEqual({ minutes: 45, label: 'Every 45 minutes' })
    expect(options.map((option) => option.minutes)).toEqual([15, 30, 45, 60, 120, 240, 480, 1440])
  })
})

describe('heartbeatConfigOf', () => {
  it('lays the read over the defaults and keeps channel_id', () => {
    const config = heartbeatConfigOf({ enabled: true, interval_minutes: 30, channel_id: 'C01', report_to: 'slack' })
    expect(config).toMatchObject({ enabled: true, interval_minutes: 30, channel_id: 'C01', prompt: '' })
  })

  it('keeps the default for a field of the wrong type, and for a non-object', () => {
    expect(heartbeatConfigOf({ enabled: 'yes', prompt: 5 })).toEqual(DEFAULT_HEARTBEAT)
    expect(heartbeatConfigOf(null)).toEqual(DEFAULT_HEARTBEAT)
  })
})

describe('sameHeartbeat and the payload', () => {
  it('compares drawn fields only and is clean again when a change is put back', () => {
    const base = heartbeatConfigOf({ enabled: true, channel_id: 'C01' })
    const changed = withHeartbeatField(base, 'prompt', 'check')
    expect(sameHeartbeat(base, changed)).toBe(false)
    expect(sameHeartbeat(base, withHeartbeatField(changed, 'prompt', ''))).toBe(true)
    expect(sameHeartbeat(base, { ...base, channel_id: 'other' })).toBe(true)
  })

  it('sends the stored channel_id as read', () => {
    const saved = heartbeatConfigOf({ channel_id: 'C01' })
    const draft = withHeartbeatField(saved, 'enabled', true)
    expect(heartbeatPayload(draft, saved)).toEqual({ ...saved, enabled: true })
  })
})

describe('reportChoiceOf', () => {
  it('keeps auto and webhook and reads every other stored value as the workspace choice', () => {
    expect(reportChoiceOf('auto')).toBe('auto')
    expect(reportChoiceOf('webhook')).toBe('webhook')
    for (const stored of ['orchestrator', 'slack', 'telegram', '', 'old-value']) {
      expect(reportChoiceOf(stored)).toBe('orchestrator')
    }
  })
})
