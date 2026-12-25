/** PRD-291 §4.3 — the Heartbeat tab's pure helpers. */
import { describe, expect, it } from 'vitest'

import {
  DEFAULT_HEARTBEAT, INTERVAL_OPTIONS, MAX_INTERVAL_MINUTES, MIN_INTERVAL_MINUTES, findingsText,
  heartbeatConfigOf, intervalOptionsFor, reportChoiceOf, runProblemOf, sameHeartbeat, withHeartbeatField,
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
  it('lays the read over the defaults and leaves out a key the API no longer answers (channel_id)', () => {
    const config = heartbeatConfigOf({ enabled: true, interval_minutes: 30, channel_id: 'C01', report_to: 'slack' })
    expect(config).toMatchObject({ enabled: true, interval_minutes: 30, report_to: 'slack', prompt: '' })
    expect(config).not.toHaveProperty('channel_id')
    expect(Object.keys(config).sort()).toEqual(Object.keys(DEFAULT_HEARTBEAT).sort())
  })

  it('keeps the default for a field of the wrong type, and for a non-object', () => {
    expect(heartbeatConfigOf({ enabled: 'yes', prompt: 5 })).toEqual(DEFAULT_HEARTBEAT)
    expect(heartbeatConfigOf(null)).toEqual(DEFAULT_HEARTBEAT)
  })
})

describe('sameHeartbeat', () => {
  it('compares every field and is clean again when a change is put back', () => {
    const base = heartbeatConfigOf({ enabled: true })
    const changed = withHeartbeatField(base, 'prompt', 'check')
    expect(sameHeartbeat(base, changed)).toBe(false)
    expect(sameHeartbeat(base, withHeartbeatField(changed, 'prompt', ''))).toBe(true)
    expect(sameHeartbeat(base, withHeartbeatField(base, 'webhook_url', 'https://example.test/hook'))).toBe(false)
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

describe('findingsText', () => {
  it('reads the detail of each finding, one paragraph each, and leaves out the empty ones', () => {
    expect(findingsText([{ check: 'llm_analysis', detail: 'All quiet' }, { check: 'x' }, { check: 'y', detail: 'Two emails' }]))
      .toBe('All quiet\n\nTwo emails')
  })

  it('reads findings stored as text, and says nothing for none', () => {
    expect(findingsText('raw text')).toBe('raw text')
    for (const none of [[], null, undefined, {}]) expect(findingsText(none)).toBe('')
  })
})

describe('runProblemOf', () => {
  it('finds no problem in a run that worked', () => {
    expect(runProblemOf({ status: 'success', findings: [] })).toBeNull()
  })

  it("gives the route's own sentence first, then the reason's words, then what it found", () => {
    expect(runProblemOf({ status: 'skipped', reason: 'spending_limit', detail: 'The monthly limit is reached.' }))
      .toBe('The heartbeat did not run. The monthly limit is reached.')
    expect(runProblemOf({ status: 'skipped', reason: 'outside_active_hours' }))
      .toBe('The heartbeat did not run. It is outside its active hours.')
    expect(runProblemOf({ status: 'skipped', findings: [{ check: 'paused', detail: 'The agent is paused.' }] }))
      .toBe('The heartbeat did not run. The agent is paused.')
  })

  it('says it did not run for an unknown reason and for an empty answer, and tells an error apart', () => {
    expect(runProblemOf({ status: 'skipped', reason: 'something_new' })).toBe('The heartbeat did not run.')
    expect(runProblemOf(null)).toBe('The heartbeat did not run.')
    expect(runProblemOf({ status: 'error' })).toContain('ended in an error')
  })
})
