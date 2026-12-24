/**
 * PRD-315 6.3: the documents table of Analytics is a page at a time, with no scroll box in the page. It says how many
 * there are in all, sorts every document read and not the page alone, and reads the next batch only when asked.
 */
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { AnalyticsDocument, MoreDocuments } from '@/hooks/unified-analytics/documents'

const more = vi.hoisted(() => ({ asked: [] as unknown[], answer: {} as Partial<MoreDocuments>, readMore: vi.fn() }))
vi.mock('@/hooks/use-unified-analytics', () => ({
  useMoreDocuments: (first: AnalyticsDocument[], total?: number) => {
    more.asked = [first, total]
    return { documents: first, hasMore: false, busy: false, readMore: more.readMore, ...more.answer }
  },
}))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: vi.fn() }, getAdminWorkspaceOverride: () => null }))

import { DocumentsTable } from '../documents-table'

const document_ = (index: number, over: Partial<AnalyticsDocument> = {}): AnalyticsDocument => ({
  id: index, name: `file-${String(index).padStart(2, '0')}.pdf`, type: 'pdf', size: index * 1024, uploaded: null, lastAccessed: null,
  ragQueries: 0, status: 'processed', tags: [], ...over,
})
const FORTY_FIVE = Array.from({ length: 45 }, (_, index) => document_(index + 1))

const names = () => within(screen.getByRole('table')).getAllByRole('row').slice(1).map((row) => within(row).getAllByRole('cell')[0].textContent)
const press = (name: string) => fireEvent.click(screen.getByRole('button', { name }))

beforeEach(() => {
  more.asked = []
  more.answer = {}
  more.readMore.mockReset()
})
afterEach(cleanup)

describe('the documents table', () => {
  it('shows twenty at a time, says how many there are in all, and has no scroll box down', () => {
    const { container } = render(<DocumentsTable documents={FORTY_FIVE} total={45} failed={false} />)
    expect(screen.getByRole('heading', { name: '45 documents' })).toBeInTheDocument()
    expect(names()).toHaveLength(20)
    expect(screen.getByText('1 to 20 of 45')).toBeInTheDocument()
    expect(container.querySelector('[class*="max-h-"]')).toBeNull()
    expect(container.querySelector('[class*="overflow-y-"]')).toBeNull()
  })

  it('turns its pages, and stops at the first and the last', () => {
    render(<DocumentsTable documents={FORTY_FIVE} total={45} failed={false} />)
    expect(screen.getByRole('button', { name: 'Previous' })).toBeDisabled()
    press('Next')
    expect(names()[0]).toBe('file-21.pdf')
    press('Next')
    expect(names()).toHaveLength(5)
    expect(screen.getByText('41 to 45 of 45')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled()
  })

  it('sorts every document, not the page alone, and goes back to the first page', () => {
    render(<DocumentsTable documents={FORTY_FIVE} total={45} failed={false} />)
    press('Next')
    press('Size')
    expect(names()[0]).toBe('file-45.pdf')
    expect(screen.getByRole('columnheader', { name: 'Size' })).toHaveAttribute('aria-sort', 'descending')
    press('Size')
    expect(names()[0]).toBe('file-01.pdf')
  })

  it('writes a size as the rest of the app does', () => {
    render(<DocumentsTable documents={[document_(2), document_(0, { name: 'empty.pdf' })]} total={2} failed={false} />)
    expect(screen.getByRole('cell', { name: '2.0 KB' })).toBeInTheDocument()
    expect(screen.getByRole('cell', { name: '0 B' })).toBeInTheDocument()
  })

  it('opens with the documents no agent has used', () => {
    const used = document_(1, { lastAccessed: '2026-01-02T00:00:00Z' })
    render(<DocumentsTable documents={[used, document_(2)]} total={2} failed={false} />)
    expect(names()).toEqual(['file-02.pdf', 'file-01.pdf'])
    expect(screen.getByText('Never used')).toBeInTheDocument()
    expect(screen.queryByRole('navigation')).toBeNull()
  })

  it('says how much of a longer list it has read, and reads more only when asked', () => {
    more.answer = { hasMore: true }
    render(<DocumentsTable documents={FORTY_FIVE} total={1942} failed={false} />)
    expect(more.asked).toEqual([FORTY_FIVE, 1942])
    expect(screen.getByRole('heading', { name: '1,942 documents' })).toBeInTheDocument()
    expect(screen.getByText('Looked through 45 of 1,942 so far')).toBeInTheDocument()
    expect(more.readMore).not.toHaveBeenCalled()
    press('Show more')
    expect(more.readMore).toHaveBeenCalledTimes(1)
  })

  it('counts the rows it has when the total could not be read, and says when the rows could not', () => {
    render(<DocumentsTable documents={[document_(1)]} failed={false} />)
    expect(screen.getByRole('heading', { name: '1 document' })).toBeInTheDocument()
    cleanup()
    render(<DocumentsTable documents={[]} failed />)
    expect(screen.getByText('The documents did not load')).toBeInTheDocument()
  })
})
