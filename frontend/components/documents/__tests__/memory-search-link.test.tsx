/** PRD-315 8.2: a memory ⌘K found opens Memory with the search that found it, and a second one searches again. */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const at = vi.hoisted(() => ({ search: '' }))
const browse = vi.hoisted(() => vi.fn((_filters: { query?: string }) => ({ data: { memories: [], total: 0 }, isLoading: false })))
vi.mock('next/navigation', () => ({ useSearchParams: () => new URLSearchParams(at.search) }))
vi.mock('@/hooks/use-memory-explorer-api', () => ({
  useMemoryBrowse: browse,
  useDeleteMemory: () => ({ mutate: vi.fn() }),
  useConsolidateMemories: () => ({ mutate: vi.fn() }),
}))
vi.mock('@/components/activity/memory', () => ({
  HealthBanner: () => null,
  MemorySidebar: ({ searchInput, hasActiveQuery }: { searchInput: string; hasActiveQuery: boolean }) => (
    <p data-testid="search">{hasActiveQuery ? `searching ${searchInput}` : 'no search'}</p>
  ),
  MemoryViewer: () => null,
}))

import { MemorySection } from '../sections/memory-section'
import { memorySearchHref } from '@/lib/documents/memory-link'

const openAt = (href: string) => {
  at.search = href.split('?')[1] ?? ''
}
const lastQuery = () => browse.mock.calls.at(-1)?.[0].query

afterEach(cleanup)

describe('Memory opened from ⌘K', () => {
  it('starts with the search in its address, and reads by it', () => {
    openAt(memorySearchHref('tea & biscuits'))
    render(<MemorySection />)
    expect(screen.getByTestId('search')).toHaveTextContent('searching tea & biscuits')
    expect(lastQuery()).toBe('tea & biscuits')
  })

  it('searches again when another memory is opened from the page itself', () => {
    openAt(memorySearchHref('tea'))
    const { rerender } = render(<MemorySection />)
    openAt(memorySearchHref('coffee'))
    rerender(<MemorySection />)
    expect(screen.getByTestId('search')).toHaveTextContent('searching coffee')
    expect(lastQuery()).toBe('coffee')
  })

  it('has no search at its own address', () => {
    openAt(memorySearchHref(' '))
    render(<MemorySection />)
    expect(screen.getByTestId('search')).toHaveTextContent('no search')
    expect(lastQuery()).toBeUndefined()
  })
})
