/**
 * PRD-315 3.3 — a figure for the documents is the server's count of all of them. The page loads the first 100, so the
 * storage card, the storage browser and the team filter never show what is loaded as the total.
 */
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'

import type { BackendDocument } from '../types'

const counted = vi.hoisted(() => ({
  totals: undefined as { total: number; chunks: number; statuses: Record<string, number> } | undefined,
  teams: undefined as { counts: Record<string, number>; untagged: number; total: number } | undefined,
  askedTeam: [] as Array<string | null>,
  hasMore: true,
  showMore: vi.fn(),
}))

vi.mock('framer-motion', () => ({
  AnimatePresence: ({ children }: { children?: ReactNode }) => <>{children}</>,
  motion: { div: ({ children, onClick }: { children?: ReactNode; onClick?: () => void }) => <div onClick={onClick}>{children}</div> },
}))
vi.mock('@/hooks/use-document-lists', () => ({
  useDocumentTotals: (team: string | null) => {
    counted.askedTeam.push(team)
    return { data: counted.totals }
  },
  useDocumentPages: ({ firstPage = [] }: { firstPage?: BackendDocument[] }) => ({
    documents: firstPage, loading: false, error: null, hasMore: counted.hasMore, loadingMore: false, showMore: counted.showMore, retry: vi.fn(),
  }),
}))
vi.mock('@/hooks/use-teams', () => ({
  useTeams: () => ({ data: [{ id: 1, name: 'Sales', normalized_name: 'sales' }, { id: 2, name: 'Ops', normalized_name: 'ops' }] }),
  useDocumentTeamCounts: () => ({ data: counted.teams }),
  useBulkUpdateTeamAccess: () => ({ mutateAsync: vi.fn(), isLoading: false }),
}))
vi.mock('@/hooks/use-cloud-storage', () => ({
  useCloudConnections: () => ({ data: [], isLoading: false, error: null }),
  useTriggerSync: () => ({ mutateAsync: vi.fn() }),
  useSelectRootFolder: () => ({ mutateAsync: vi.fn() }),
}))
vi.mock('@/hooks/use-view-mode', () => ({ useViewMode: () => ['list', vi.fn()] }))
vi.mock('../../team-multi-select', () => ({ TeamMultiSelect: () => null }))
vi.mock('../../provider-browser', () => ({ ProviderBrowser: () => null }))
// The select's own drawing is not under test: its options, as text.
vi.mock('@/components/ui/select', () => {
  const Plain = ({ children }: { children?: ReactNode }) => <div>{children}</div>
  return { Select: Plain, SelectContent: Plain, SelectTrigger: Plain, SelectValue: () => null, SelectItem: ({ children }: { children?: ReactNode }) => <div role="option" aria-selected={false}>{children}</div> }
})

import { DocumentProviderView } from '../document-provider-view'
import { DocumentsLibraryTab } from '../documents-library-tab'
import { DocumentsTeamFilter } from '../documents-team-filter'
import type { DocumentActions } from '../use-document-actions'

const LOADED: BackendDocument[] = Array.from({ length: 100 }, (_, index) => ({ id: index + 1, filename: `file-${index + 1}.pdf`, chunk_count: 1 }))
const ALL = { total: 1942, chunks: 8123, statuses: { processed: 1942 } }

beforeEach(() => {
  Object.assign(counted, { totals: ALL, teams: undefined, askedTeam: [], hasMore: true, showMore: vi.fn() })
})
afterEach(cleanup)

describe('the storage card in Library', () => {
  it('shows the count of every document and chunk, for the team filter on screen', () => {
    render(<DocumentsLibraryTab team="sales" onOpenProvider={vi.fn()} />)
    expect(screen.getByText('1,942')).toBeInTheDocument()
    expect(screen.getByText('8,123')).toBeInTheDocument()
    expect(counted.askedTeam).toContain('sales')
  })

  it('shows no figure until the server has counted', () => {
    counted.totals = undefined
    render(<DocumentsLibraryTab team={null} onOpenProvider={vi.fn()} />)
    expect(screen.getAllByText('…')).toHaveLength(2)
    expect(screen.queryByText('0')).toBeNull()
  })
})

describe('the storage browser', () => {
  function openBrowser(showDetails = vi.fn()) {
    render(
      <DocumentProviderView
        provider={{ name: 'Automatos Storage', type: 'manual' }} documents={LOADED} team={null}
        actions={{ showDetails, askDelete: vi.fn() } as unknown as DocumentActions}
        onBack={vi.fn()} onProviderChange={vi.fn()} onOpenUpload={vi.fn()}
      />,
    )
  }

  it('heads the list with the total, says how much of it is on screen, and brings more', () => {
    openBrowser()
    expect(screen.getByText('Documents (1,942)')).toBeInTheDocument()
    expect(screen.getByText('Showing 100 of 1,942')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    expect(counted.showMore).toHaveBeenCalledTimes(1)
  })

  it('a search with no match says it covers only what is on screen, while there is more', () => {
    openBrowser()
    fireEvent.change(screen.getByPlaceholderText('Search files...'), { target: { value: 'nothing-like-this' } })
    expect(screen.getByText('No match in the 100 documents shown so far')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Show more' })).toBeInTheDocument()
  })

  it('has no foot once every document is on screen', () => {
    counted.hasMore = false
    openBrowser()
    expect(screen.queryByRole('button', { name: 'Show more' })).toBeNull()
  })
})

describe('the team filter', () => {
  const options = () => screen.getAllByRole('option').map((option) => option.textContent)

  it("says all documents for all teams, and that a team's figure is its own part", () => {
    counted.teams = { counts: { sales: 40 }, untagged: 1902, total: 1942 }
    render(<DocumentsTeamFilter teamFilter={null} onTeamFilterChange={vi.fn()} />)
    expect(options()).toEqual(['All teams (1,942)', 'Sales (40 of its own)', 'Ops (0 of its own)'])
  })

  it('shows no figure until the server has counted', () => {
    const { container } = render(<DocumentsTeamFilter teamFilter={null} onTeamFilterChange={vi.fn()} />)
    expect(options()).toEqual(['All teams', 'Sales', 'Ops'])
    expect(within(container).queryByText(/\d/)).toBeNull()
  })
})
