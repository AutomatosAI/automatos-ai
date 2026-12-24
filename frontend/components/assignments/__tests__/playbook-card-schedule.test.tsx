/**
 * PRD-319 US-103, US-105: a timer that is off, held or unpaid says so before its usual time. The state is the
 * server's (`schedule_state`), and the card shows the server's sentence for a timer that was stopped.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { PlaybookCard } from '../studio/playbook-card'

import { describeTrigger } from '../studio/playbook-trigger'

const DAILY = { type: 'cron', cron_expression: '0 9 * * *', timezone: Intl.DateTimeFormat().resolvedOptions().timeZone }

const HELD = 'Held: the last 3 runs failed. Run it now; if it works, the timer starts again.'
const ACTIONS = { onDetails: () => {}, onLatestRun: () => {}, onEdit: () => {}, onDelete: () => {}, onRun: () => {} }

afterEach(cleanup)

describe('what starts a Playbook', () => {
  it.each([
    ['off', 'Off · Every day at 09:00'],
    ['held', 'Held · Every day at 09:00'],
    ['unpaid', 'Unpaid · Every day at 09:00'],
    ['on', 'Every day at 09:00'],
    [null, 'Every day at 09:00'],
  ])('says a timer whose state is %s as "%s"', (schedule_state, label) => {
    expect(describeTrigger({ schedule_config: DAILY, schedule_state }).label).toBe(label)
  })

  it('leaves the state to the server, and does not read the stored switch itself', () => {
    expect(describeTrigger({ schedule_config: { ...DAILY, enabled: false }, schedule_state: 'on' }).label)
      .toBe('Every day at 09:00')
  })

  it('shows on the card why a timer was stopped', () => {
    render(
      <PlaybookCard
        playbook={{ id: 1, name: 'Digest', schedule_config: DAILY, schedule_state: 'held', schedule_note: HELD }}
        onRun={() => {}}
        actions={ACTIONS}
      />,
    )
    expect(screen.getByText(HELD)).toBeInTheDocument()
  })
})
