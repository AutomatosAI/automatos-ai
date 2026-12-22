/**
 * PRD-293 US-401 — the one read-only line every page shows to someone who may only read: the shared words, a
 * status a screen reader announces, the page's own test id and margin, and anything it draws after the words.
 */
import { cleanup, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { ReadOnlyLine } from '../read-only-line'

afterEach(cleanup)

describe('ReadOnlyLine', () => {
  it('says the shared words as a status, under a neutral test id by default', () => {
    render(<ReadOnlyLine />)
    const line = screen.getByRole('status')
    expect(line).toHaveTextContent('You have read-only access.')
    expect(line).toHaveAttribute('data-testid', 'read-only-line')
  })

  it("takes the page's own test id and merges its classes", () => {
    render(<ReadOnlyLine testId="cc-read-only" className="mt-4" />)
    const line = screen.getByTestId('cc-read-only')
    expect(line).toHaveClass('mt-4', 'rounded-lg', 'border-info/40', 'bg-info/10', 'text-foreground')
  })

  it('draws what it is given after the words, on the same line', () => {
    render(<ReadOnlyLine><a href="/agents">Back to the agents</a></ReadOnlyLine>)
    const line = screen.getByRole('status')
    expect(line).toHaveTextContent('You have read-only access.')
    const link = within(line).getByRole('link', { name: 'Back to the agents' })
    expect(link).toHaveAttribute('href', '/agents')
    expect(line.lastElementChild).toBe(link)
  })
})
