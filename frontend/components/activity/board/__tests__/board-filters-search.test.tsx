/** Classic's search is applied to the filters as they are when the typing stops, and not at all once the board is left. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'

vi.mock('@/hooks/use-agent-api', () => ({ useAssignableAgents: () => ({ data: [] }) }))
vi.mock('@/components/shared', () => ({ PremiumIcon: () => null }))

import type { BoardFilters } from '@/hooks/use-board-tasks'
import { BoardFiltersBar, SEARCH_DELAY_MS } from '../board-filters'

const changed = vi.fn()
const bar = (filters: BoardFilters) => (
  <BoardFiltersBar filters={filters} onFiltersChange={changed} selectedAgentId={null} onSelectAgent={vi.fn()} agentCount={0} taskCount={0} />
)
const type = (value: string) => fireEvent.change(screen.getByPlaceholderText('Search tickets...'), { target: { value } })

beforeEach(() => {
  vi.useFakeTimers()
  changed.mockReset()
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe('the Classic board search', () => {
  it('keeps a filter changed while the search was waiting', () => {
    const { rerender } = render(bar({}))
    type('me')
    type('menu')
    rerender(bar({ priority: 'urgent' }))
    act(() => void vi.advanceTimersByTime(SEARCH_DELAY_MS))
    expect(changed).toHaveBeenCalledTimes(1)
    expect(changed).toHaveBeenCalledWith({ priority: 'urgent', search: 'menu' })
  })

  it('does not search for a board that was left', () => {
    const { unmount } = render(bar({}))
    type('menu')
    unmount()
    vi.advanceTimersByTime(SEARCH_DELAY_MS)
    expect(changed).not.toHaveBeenCalled()
  })
})
