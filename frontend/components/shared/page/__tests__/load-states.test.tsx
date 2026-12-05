/**
 * PRD-293 US-401 — a section's states before it can be edited. A failed load says what did not load, says
 * nothing was changed and offers Retry, in place of the cards and never as an empty list. Loading says so in
 * words and holds the cards' shape in the section's own columns.
 */
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { LoadFailedCard, PageLoading, SkeletonCard } from '../load-states'

afterEach(cleanup)

describe('LoadFailedCard', () => {
  it('says what did not load and that nothing was changed', () => {
    render(<LoadFailedCard name="Auto's settings" onRetry={() => {}} />)
    const card = screen.getByRole('alert')
    expect(card).toHaveAttribute('data-testid', 'load-failed-card')
    expect(within(card).getByRole('heading', { name: "Auto's settings did not load" })).toBeInTheDocument()
    expect(card).toHaveTextContent('Nothing was changed.')
  })

  it("adds the caller's one more sentence after it", () => {
    render(<LoadFailedCard name="Channels" detail="Messages still arrive." onRetry={() => {}} />)
    expect(screen.getByRole('alert')).toHaveTextContent('Nothing was changed. Messages still arrive.')
  })

  it('offers Retry, which asks the caller to read again', () => {
    const onRetry = vi.fn()
    render(<LoadFailedCard name="Channels" onRetry={onRetry} testId="channels-failed" />)
    fireEvent.click(within(screen.getByTestId('channels-failed')).getByRole('button', { name: 'Retry' }))
    expect(onRetry).toHaveBeenCalledOnce()
  })

  it('is never an empty list: no list, no rows, no Save', () => {
    render(<LoadFailedCard name="Channels" onRetry={() => {}} />)
    expect(screen.queryByRole('list')).toBeNull()
    expect(screen.queryByRole('listitem')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Save' })).toBeNull()
    expect(screen.getAllByRole('button')).toHaveLength(1)
  })
})

describe('PageLoading', () => {
  it('says what is loading in words and tells readers the section is busy', () => {
    render(<PageLoading name="Auto's settings" />)
    expect(screen.getByRole('status')).toHaveTextContent("Loading Auto's settings…")
    expect(screen.getByTestId('page-loading')).toHaveAttribute('aria-busy', 'true')
  })

  it('holds two cards in the main column and no side by default', () => {
    render(<PageLoading name="Channels" />)
    expect(within(screen.getByTestId('tab-main')).getAllByTestId('skeleton-card')).toHaveLength(2)
    expect(screen.queryByTestId('tab-side')).toBeNull()
    expect(screen.getByTestId('page-loading-columns')).toBeInTheDocument()
  })

  it('holds the cards the loaded section will draw, in its own columns', () => {
    render(<PageLoading name="Auto's settings" mainCards={3} sideCards={1} columns={{ sideBasis: '296px' }} testId="auto-loading" />)
    expect(within(screen.getByTestId('tab-main')).getAllByTestId('skeleton-card')).toHaveLength(3)
    const side = screen.getByTestId('tab-side')
    expect(within(side).getAllByTestId('skeleton-card')).toHaveLength(1)
    expect(side.style.flexBasis).toBe('296px')
    expect(screen.getByTestId('auto-loading-columns')).toBeInTheDocument()
  })
})

describe('SkeletonCard', () => {
  it('is hidden from readers and draws the rows asked for', () => {
    render(<SkeletonCard rows={4} />)
    const card = screen.getByTestId('skeleton-card')
    expect(card).toHaveAttribute('aria-hidden', 'true')
    expect(within(card).getAllByTestId('skeleton-row')).toHaveLength(4)
  })
})
