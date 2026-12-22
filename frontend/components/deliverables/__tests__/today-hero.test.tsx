/**
 * PRD-315 4.2: a day with nothing in it is one line above the rows; a day with work in it keeps its panel.
 * The same component is drawn by both styles' Deliverables page.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'

const read = vi.hoisted(() => ({
  current: {} as { data?: unknown; isLoading: boolean; isError: boolean; refetch: () => void },
}))
vi.mock('@/hooks/use-deliverables-api', () => ({ FEED_DEFAULT_FILTERS: {}, useDeliverables: () => read.current }))
vi.mock('@/components/workspace/gallery-view/deliverable-card', () => ({
  DeliverableCard: ({ deliverable }: { deliverable: { title: string } }) => <div>{deliverable.title}</div>,
}))
vi.mock('@/components/workspace/gallery-view/deliverable-preview', () => ({ DeliverablePreview: () => null }))

import { TodayHero } from '../today-hero'

const page = (deliverables: unknown[]) => ({ pages: [{ deliverables, total: deliverables.length }] })
const answers = (over: Partial<typeof read.current>) => {
  read.current = { isLoading: false, isError: false, refetch: vi.fn(), ...over }
}

beforeEach(() => answers({ data: page([]) }))
afterEach(cleanup)

describe('what shipped today', () => {
  it('nothing: one line, no panel and no heading', () => {
    const { container } = render(<TodayHero />)
    expect(screen.getByTestId('today-line')).toHaveTextContent('Nothing shipped today yet.')
    expect(container.childElementCount).toBe(1)
    expect(container.firstElementChild?.tagName).toBe('P')
    expect(screen.queryByRole('heading')).not.toBeInTheDocument()
  })

  it('something: the panel as it was, with its count, its types and its cards', () => {
    answers({
      data: page([
        { id: 'a', title: 'Weekly report', artifact_type: 'report' },
        { id: 'b', title: 'Launch deck', artifact_type: 'slide' },
      ]),
    })
    render(<TodayHero />)
    expect(screen.getByRole('heading', { name: 'Your team made 2 things today' })).toBeInTheDocument()
    expect(screen.getByText('report')).toBeInTheDocument()
    expect(screen.getByText('Weekly report')).toBeInTheDocument()
    expect(screen.getByText('Launch deck')).toBeInTheDocument()
    expect(screen.queryByTestId('today-line')).not.toBeInTheDocument()
  })

  it('a day that could not be read says so, and offers to read it again', () => {
    answers({ isError: true })
    render(<TodayHero />)
    expect(screen.getByTestId('today-line')).toHaveTextContent('What shipped today could not be read.')
    expect(screen.queryByText(/Nothing shipped/)).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(read.current.refetch).toHaveBeenCalledTimes(1)
  })

  it('still reading: a line that says so, never "nothing shipped"', () => {
    answers({ isLoading: true })
    render(<TodayHero />)
    expect(screen.getByTestId('today-line')).toHaveTextContent(/Loading/)
    expect(screen.queryByText(/Nothing shipped/)).not.toBeInTheDocument()
  })
})
