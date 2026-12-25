import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { Items } from '../step-items'

const ROWS = [
  { item: 'b.txt', state: 'failed' as const, why: 'It could not be read', found: [] },
  { item: 'c.txt', state: null, why: null, found: [] },
  { item: 'a.txt', state: 'done' as const, why: null, found: [{ label: 'risk', value: 'low' }] },
]

describe('A step that is done once for each thing in a list (PRD-320 US-401)', () => {
  it('says how far it is, and which one failed and why', () => {
    render(<Items items={{ of: 60, done: 58, failed: 1, rows: ROWS }} />)
    expect(screen.getByText('58 of 60 done, 1 failed')).toBeInTheDocument()
    expect(within(screen.getByRole('list', { name: 'Each of them' })).getAllByRole('listitem').map((row) => row.textContent)).toEqual([
      'b.txt: Failed. It could not be read', 'c.txt: Not reached yet', 'a.txt: Donerisk:low'])
    expect(screen.getByRole('group')).toHaveAttribute('open')
    expect(screen.getByText('And 57 more')).toBeInTheDocument()
  })

  it('is folded while nothing is wrong, and absent for any other step', () => {
    const { container, rerender } = render(<Items items={{ of: 2, done: 2, failed: 0, rows: ROWS.slice(1) }} />)
    expect(screen.getByRole('group')).not.toHaveAttribute('open')
    rerender(<Items items={null} />)
    expect(container).toBeEmptyDOMElement()
  })
})
