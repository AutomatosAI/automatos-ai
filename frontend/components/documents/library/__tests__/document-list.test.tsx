/**
 * PRD-315 4.11 — the Library's list: the newest twenty documents first, twenty more at a time from those loaded and
 * then from the server, and everything a document's row could do before. PRD-315 3.3 — its title counts what the
 * server holds, and gives no number it does not know.
 */
import type { ReactNode } from 'react'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { BackendDocument } from '../../sections/types'

const bulk = vi.hoisted(() => ({ mutateAsync: vi.fn(), isLoading: false }))
vi.mock('@/hooks/use-teams', () => ({ useBulkUpdateTeamAccess: () => bulk }))
vi.mock('../../team-multi-select', () => ({
  TeamMultiSelect: ({ onChange }: { onChange: (teams: string[]) => void }) => <button type="button" onClick={() => onChange(['sales'])}>Pick Sales</button>,
}))
// The menu's own opening is not under test: its items, always drawn.
vi.mock('@/components/ui/dropdown-menu', () => {
  const Plain = ({ children }: { children?: ReactNode }) => <>{children}</>
  return {
    DropdownMenu: Plain, DropdownMenuTrigger: Plain,
    DropdownMenuContent: ({ children, onClick }: { children?: ReactNode; onClick?: () => void }) => <div role="menu" tabIndex={-1} onClick={onClick} onKeyDown={onClick}>{children}</div>,
    DropdownMenuItem: ({ children, onClick }: { children?: ReactNode; onClick?: () => void }) => <button type="button" role="menuitem" onClick={onClick}>{children}</button>,
  }
})
// The tile the empty card draws is a theme's to replace; here it is the plain one.
vi.mock('@/components/theme-host/placement-slot', () => ({
  EMPTY_STATE_MASCOT_SLOT: 'empty-state.mascot@1', usePlacementBase: () => ({}), PlacementSlot: ({ fallback }: { fallback: ReactNode }) => fallback,
}))

import { DocumentList } from '../document-list'

type Props = Parameters<typeof DocumentList>[0]

const loaded = (count: number, first: Partial<BackendDocument> = {}): BackendDocument[] =>
  Array.from({ length: count }, (_, index) => ({
    id: index + 1, filename: `file-${index + 1}.pdf`, file_type: 'pdf', file_size: 2048, status: 'processed', chunk_count: 3, upload_date: '2020-10-01T09:00:00Z',
    ...(index === 0 ? first : {}),
  }))

function renderList(props: Partial<Props> = {}) {
  const handlers = { onShowMore: vi.fn(), onUpload: vi.fn(), onViewDetails: vi.fn(), onDownload: vi.fn(), onDelete: vi.fn() }
  render(
    <DocumentList
      documents={loaded(3)} hasMore={false} loadingMore={false} empty={{ title: 'No documents yet', hint: 'Upload a file.' }} canEdit
      {...handlers} {...props}
    />,
  )
  return handlers
}

const rows = () => screen.getAllByTestId('library-document')
const search = (value: string) => fireEvent.change(screen.getByRole('textbox', { name: 'Search files' }), { target: { value } })
const pressShowMore = () => fireEvent.click(screen.getByRole('button', { name: 'Show more' }))

beforeEach(() => {
  localStorage.clear()
  bulk.mutateAsync = vi.fn().mockResolvedValue(undefined)
})
afterEach(cleanup)

describe('how much of the list shows', () => {
  it('opens on the first twenty, shows twenty more from those loaded, then asks the server for the next', () => {
    const { onShowMore } = renderList({ documents: loaded(100), total: 1942, hasMore: true })
    expect(screen.getByText('Documents (1,942)')).toBeInTheDocument()
    expect(rows()).toHaveLength(20)
    expect(screen.getByRole('status')).toHaveTextContent('Showing 20 of 1,942')
    pressShowMore()
    expect(rows()).toHaveLength(40)
    expect(onShowMore).not.toHaveBeenCalled()
    pressShowMore()
    pressShowMore()
    pressShowMore()
    expect(rows()).toHaveLength(100)
    pressShowMore()
    expect(onShowMore).toHaveBeenCalledTimes(1)
  })

  it('has no foot once every document is on screen, and no number the server has not given', () => {
    renderList()
    expect(screen.getByText('Documents (3)')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Show more' })).toBeNull()
    cleanup()
    renderList({ documents: loaded(100), hasMore: true })
    expect(screen.getByText('Documents')).toBeInTheDocument()
    expect(screen.queryByText(/^Documents \(/)).toBeNull()
  })

  it('a search counts its matches, and says it covers only what is loaded while there is more', () => {
    renderList({ documents: loaded(100), total: 1942, hasMore: true })
    search('file-1')
    expect(screen.getByText('Documents (12)')).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('Looked through 100 of 1,942 so far')
    search('file')
    expect(screen.getByRole('status')).toHaveTextContent('Showing 20 of 100')
    search('nothing-like-this')
    expect(screen.getByText('No match in the 100 documents looked through so far')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Show more' })).toBeInTheDocument()
  })
})

describe('a document', () => {
  it.each(['list', 'grid'])('opens from its name, and its menu shows, downloads and deletes it, once each (%s)', (mode) => {
    localStorage.setItem('automatos-view-documents', mode)
    const { onViewDetails, onDownload, onDelete } = renderList()
    const second = within(rows()[1])
    fireEvent.click(second.getByRole('button', { name: 'file-2.pdf' }))
    expect(onViewDetails.mock.calls).toEqual([[2]])
    fireEvent.click(second.getByRole('menuitem', { name: 'Download' }))
    fireEvent.click(second.getByRole('menuitem', { name: 'Delete' }))
    expect(onDownload.mock.calls).toEqual([[2, 'file-2.pdf']])
    expect(onDelete.mock.calls).toEqual([[2, 'file-2.pdf']])
    fireEvent.click(second.getByRole('menuitem', { name: 'View Details' }))
    expect(onViewDetails.mock.calls).toEqual([[2], [2]])
  })

  it('says what it is, where it came from and how it stands', () => {
    const documents = loaded(4, { created_by: 'cloud_sync_GOOGLEDRIVE', team_access: ['sales'], partial: true, kept_pct: 40 })
    renderList({ documents: documents.map((document, index) => ({ ...document, status: ['processed', 'failed', 'processing', 'completed'][index] })) })
    expect(rows()[0]).toHaveTextContent(/PDF · 2\.0 KB · .*2020 · From Google Drive/)
    expect(rows()[0]).toHaveTextContent('sales')
    expect(rows()[0]).toHaveTextContent('Partial: 40% kept')
    expect(rows().map((row) => /Failed|Processing|3 chunks/.exec(row.textContent ?? '')?.[0])).toEqual(['3 chunks', 'Failed', 'Processing', '3 chunks'])
    expect(rows()[1]).not.toHaveTextContent('From')
  })

  it('several can be ticked and given teams at once; the selection stays when that fails', async () => {
    bulk.mutateAsync = vi.fn().mockRejectedValueOnce(new Error('network')).mockResolvedValue(undefined)
    renderList()
    fireEvent.click(screen.getByRole('checkbox', { name: 'Select file-1.pdf' }))
    fireEvent.click(screen.getByRole('checkbox', { name: 'Select file-3.pdf' }))
    expect(screen.getByText(/Set teams for 2 selected documents/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Pick Sales' }))
    fireEvent.click(screen.getByRole('button', { name: 'Apply teams' }))
    await waitFor(() => expect(bulk.mutateAsync).toHaveBeenCalledTimes(1))
    expect(screen.getByText(/Set teams for 2 selected documents/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Apply teams' }))
    await waitFor(() => expect(screen.queryByText(/Set teams for/)).toBeNull())
    expect(bulk.mutateAsync).toHaveBeenLastCalledWith({ ids: [1, 3], teamAccess: ['sales'] })
  })
})

describe('before the first document', () => {
  it('shows what the list is for and the button that uploads, which a viewer cannot press', () => {
    const { onUpload } = renderList({ documents: [] })
    expect(screen.getByText('No documents yet')).toBeInTheDocument()
    expect(screen.queryByRole('textbox')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Upload documents' }))
    expect(onUpload).toHaveBeenCalledTimes(1)
    cleanup()
    renderList({ documents: [], canEdit: false })
    expect(screen.getByRole('button', { name: 'Upload documents' })).toBeDisabled()
  })
})
