/** PRD-315 3.3: the title over the list of uploaded files counts what the server holds, and gives no number it does not know. */
import type { ReactNode } from 'react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('framer-motion', () => ({
  motion: { div: ({ children }: { children?: ReactNode }) => <div>{children}</div> },
  AnimatePresence: ({ children }: { children?: ReactNode }) => <>{children}</>,
}))
vi.mock('@/hooks/use-teams', () => ({ useBulkUpdateTeamAccess: () => ({ mutateAsync: vi.fn(), isLoading: false }) }))
vi.mock('@/hooks/use-view-mode', () => ({ useViewMode: () => ['list', vi.fn()] }))
vi.mock('../team-multi-select', () => ({ TeamMultiSelect: () => null }))

import { LocalStorageBrowser } from '../local-storage-browser'

type Props = Parameters<typeof LocalStorageBrowser>[0]

const LOADED = ['prices.pdf', 'terms.pdf', 'prices-old.pdf'].map((filename, at) => ({
  id: at + 1, filename, file_type: 'pdf', file_size: 10, status: 'completed', chunk_count: 2, upload_date: '2026-10-01T09:00:00Z',
}))

function renderList(props: Partial<Props>) {
  render(
    <LocalStorageBrowser
      documents={LOADED as Props['documents']} hasMore={false} loadingMore={false} onShowMore={vi.fn()} onBack={vi.fn()}
      onUpload={vi.fn()} onViewDetails={vi.fn()} onDownload={vi.fn()} onDelete={vi.fn()} {...props}
    />,
  )
}

afterEach(cleanup)

describe('the title', () => {
  it('has the number the server holds, not the number loaded', () => {
    renderList({ total: 1942, hasMore: true })
    expect(screen.getByText('Documents (1,942)')).toBeInTheDocument()
  })

  it('has no number while the server has not counted and there are more', () => {
    renderList({ hasMore: true })
    expect(screen.getByText('Documents')).toBeInTheDocument()
    expect(screen.queryByText(/^Documents \(/)).toBeNull()
  })

  it('counts the files loaded when they are all there are, and the matches in a search', () => {
    renderList({})
    expect(screen.getByText('Documents (3)')).toBeInTheDocument()
    fireEvent.change(screen.getByPlaceholderText('Search files...'), { target: { value: 'prices' } })
    expect(screen.getByText('Documents (2)')).toBeInTheDocument()
  })
})
