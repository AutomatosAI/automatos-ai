/** PRD-319 US-103: a timer that is off reads "Off", then its usual time. */
import { describe, expect, it } from 'vitest'

import { describeTrigger } from '../studio/playbook-trigger'

const DAILY = { type: 'cron', cron_expression: '0 9 * * *', timezone: Intl.DateTimeFormat().resolvedOptions().timeZone }

describe('what starts a Playbook', () => {
  it('says a switched-off timer is off, then its usual time', () => {
    expect(describeTrigger({ schedule_config: { ...DAILY, enabled: false } }).label).toBe('Off · Every day at 09:00')
  })

  it('says only the time of a timer that is on', () => {
    expect(describeTrigger({ schedule_config: { ...DAILY, enabled: true } }).label).toBe('Every day at 09:00')
    expect(describeTrigger({ schedule_config: DAILY }).label).toBe('Every day at 09:00')
  })
})
