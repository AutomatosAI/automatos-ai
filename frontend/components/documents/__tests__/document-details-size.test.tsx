/** The details of a document say its size as the rest of the app does, and 0 B when none is recorded. */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { request } }))
vi.mock('@/hooks/use-teams', () => ({ useUpdateDocumentTeamAccess: () => ({ isLoading: false, mutate: vi.fn() }) }))
vi.mock('../team-multi-select', () => ({ TeamMultiSelect: () => null }))

import { DocumentDetailsModal } from '../document-details-modal'

afterEach(cleanup)

describe('the size in the document details', () => {
  it.each([[512, '512 B'], [2048, '2.0 KB'], [undefined, '0 B']] as const)('%s bytes reads %s', async (file_size, words) => {
    request.mockResolvedValue({ id: 7, filename: 'notes.md', file_type: 'md', file_size, team_access: [] })
    render(<DocumentDetailsModal documentId={7} open onClose={() => undefined} />)
    expect(await screen.findByText(words)).toBeInTheDocument()
  })
})
