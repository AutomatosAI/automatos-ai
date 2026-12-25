import { describe, expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'

import type { TicketSaid } from '@/types/workflows'
import { RunCardPanel } from '../run-card'
import { Tickets } from '../tickets'
import { CARD, show } from './stand-ins'

const SAID: TicketSaid = {
  says: 'Read change CHG0030001 in ServiceNow', short_of: 'approval: requested', at: '2026-12-25T01:06:00Z', set_by: 'ann',
  found: [{ label: 'approval', value: 'requested' }],
}

describe('A ticket that an approval waits for (PRD-320 US-303)', () => {
  it('says what it is short of, and who set its status', () => {
    const { container } = render(<Tickets tickets={[SAID]} />)
    expect(container.textContent).toContain('Read change CHG0030001 in ServiceNow: no yes yet. approval: requested')
    expect(container.textContent).toContain('Its status was set by ann')
  })

  it('says yes when it does, and nothing of a reading that is not there', () => {
    const { container } = render(<Tickets tickets={[{ ...SAID, short_of: null, at: null, set_by: '', found: [] }]} />)
    expect(container.textContent).toBe('Read change CHG0030001 in ServiceNow: it says yes')
  })

  it('stands beside the yes that is asked of a person', () => {
    show(<RunCardPanel run="run-1" card={CARD} tickets={[SAID]} title="Approve the change" people={[]} onSaved={() => {}} />)
    expect(screen.getByText('It also needs this ticket to say yes:')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Approve' })).toBeTruthy()
  })

  it('does not stand on a card that asks no yes', () => {
    show(<RunCardPanel run="run-1" card={{ ...CARD, sort: 'work', does: 'Ship it' }} tickets={[SAID]} title="Ship it" people={[]} onSaved={() => {}} />)
    expect(screen.queryByText(/It also needs/)).toBeNull()
  })
})
