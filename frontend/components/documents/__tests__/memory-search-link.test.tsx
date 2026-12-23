/** PRD-315 8.2: a memory ⌘K found opens Memory with the search that found it, and a second one searches again. */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

interface SidebarProps {
  searchInput: string
  hasActiveQuery: boolean
  activeFilter: string
  onSearchChange: (text: string) => void
  onSearchSubmit: () => void
  onFilterChange: (filter: string) => void
}

const at = vi.hoisted(() => ({ search: '' }))
const browse = vi.hoisted(() => vi.fn((_filters: { query?: string }) => ({ data: { memories: [], total: 0 }, isLoading: false })))
vi.mock('next/navigation', () => ({ useSearchParams: () => new URLSearchParams(at.search) }))
vi.mock('@/hooks/use-memory-explorer-api', () => ({
  useMemoryBrowse: browse,
  useDeleteMemories: () => ({ mutateAsync: vi.fn() }),
  useConsolidateMemories: () => ({ mutate: vi.fn() }),
}))
vi.mock('@/components/activity/memory', () => ({
  HealthBanner: () => null,
  MemorySidebar: ({ searchInput, hasActiveQuery, onSearchChange, onSearchSubmit, onFilterChange, activeFilter }: SidebarProps) => (
    <>
      <p data-testid="search">{hasActiveQuery ? `searching ${searchInput}` : 'no search'}</p>
      <input aria-label="Search memories" value={searchInput} onChange={(event) => onSearchChange(event.target.value)} />
      <button type="button" onClick={onSearchSubmit}>Search</button>
      <button type="button" aria-pressed={activeFilter === 'facts'} onClick={() => onFilterChange('facts')}>Facts</button>
    </>
  ),
  MemoryViewer: () => null,
}))

import { MemorySection } from '../sections/memory-section'
import { memorySearchHref } from '@/lib/documents/memory-link'

const openAt = (href: string) => {
  at.search = href.split('?')[1] ?? ''
}
const lastQuery = () => browse.mock.calls.at(-1)?.[0].query

/** The browser's address, as the router reads it after a `replaceState`. */
const followAddress = () => { at.search = window.location.search.slice(1) }
const searchOnThePage = (text: string) => {
  fireEvent.change(screen.getByRole('textbox', { name: 'Search memories' }), { target: { value: text } })
  fireEvent.click(screen.getByRole('button', { name: 'Search' }))
}

afterEach(() => {
  cleanup()
  window.history.replaceState(null, '', '/')
})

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

  it('opens the same memory again after a search made on the page', () => {
    openAt(memorySearchHref('tea'))
    const { rerender } = render(<MemorySection />)
    searchOnThePage('coffee')
    expect(`${window.location.pathname}${window.location.search}`).toBe(memorySearchHref('coffee'))
    followAddress()
    rerender(<MemorySection />)
    expect(lastQuery()).toBe('coffee')

    openAt(memorySearchHref('tea'))
    rerender(<MemorySection />)
    expect(screen.getByTestId('search')).toHaveTextContent('searching tea')
    expect(lastQuery()).toBe('tea')
  })

  it('keeps the filter chosen on the page through a search made on it', () => {
    openAt(memorySearchHref('tea'))
    const { rerender } = render(<MemorySection />)
    fireEvent.click(screen.getByRole('button', { name: 'Facts' }))
    searchOnThePage('coffee')
    followAddress()
    rerender(<MemorySection />)
    expect(screen.getByRole('button', { name: 'Facts' })).toHaveAttribute('aria-pressed', 'true')
  })

  it('has no search at its own address', () => {
    openAt(memorySearchHref(' '))
    render(<MemorySection />)
    expect(screen.getByTestId('search')).toHaveTextContent('no search')
    expect(lastQuery()).toBeUndefined()
  })
})
