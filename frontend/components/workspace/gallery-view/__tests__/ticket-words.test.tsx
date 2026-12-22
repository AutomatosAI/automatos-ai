/**
 * PRD-315 8.4: a file a board ticket made says "Ticket", as the board does, on its row, in the source
 * filter and where no agent is named.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

vi.mock('@/components/widgets/FileWidget/FilePreview', () => ({
  useAuthenticatedBlobUrl: () => ({ src: null, error: null }),
}))
vi.mock('@/components/deliverables/deliverable-artwork', () => ({
  DeliverableArtwork: () => <div data-testid="artwork" />,
}))
vi.mock('@/components/ui/select', () => ({
  Select: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  SelectTrigger: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  SelectContent: ({ children }: { children: React.ReactNode }) => <ul>{children}</ul>,
  SelectItem: ({ children, value }: { children: React.ReactNode; value: string }) => <li data-value={value}>{children}</li>,
  SelectValue: () => null,
}))

import { DEFAULT_FILTERS, type Deliverable } from '@/hooks/use-deliverables-api'
import { DeliverableRow } from '../deliverable-row'
import { FilterBar } from '../filter-bar'
import { madeBy } from '../made-by'

afterEach(cleanup)

const INVOICE = {
  id: '5f0c2a8e-2b7d-4c55-9a51-0d6f1e2b2981',
  artifact_type: 'document',
  source_type: 'task',
  title: 'Invoice INV-0043',
  agent_name: 'Ledger',
  created_at: '2026-10-05T09:00:00Z',
  file_size_bytes: 20480,
  preview_url: '/api/documents/generated/inv-0043.pdf',
  thumbnail_url: null,
} as unknown as Deliverable

describe('a file made by a board ticket', () => {
  it('says Ticket on its row', () => {
    render(<DeliverableRow deliverable={INVOICE} />)
    expect(screen.getByText('Ticket')).toBeInTheDocument()
    expect(screen.queryByText('Task')).toBeNull()
  })

  it('is found under Tickets in the source filter, which still asks for the same source', () => {
    render(<FilterBar filters={{ ...DEFAULT_FILTERS }} onFiltersChange={() => {}} total={1} viewMode="grid" onViewModeChange={() => {}} />)
    expect(screen.getByText('Tickets')).toHaveAttribute('data-value', 'task')
    expect(screen.queryByText('Tasks')).toBeNull()
  })

  it('says Ticket when no agent is named', () => {
    expect(madeBy(null, 'task')).toBe('Ticket')
  })
})
