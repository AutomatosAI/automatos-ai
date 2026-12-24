/**
 * The details dialog shows and changes one document only: opened on another, nothing of the last one is left in it. It is
 * drawn as the Documents section draws it: DocumentDialogs with useDocumentActions.
 */
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({ request: vi.fn(), saveTeams: vi.fn() }))

vi.mock('@/hooks/use-document-api', () => ({ useDeleteDocument: () => ({ mutateAsync: vi.fn() }) }))
vi.mock('@/hooks/use-teams', () => ({ useUpdateDocumentTeamAccess: () => ({ mutate: world.saveTeams, isLoading: false }) }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: world.request } }))
vi.mock('../team-multi-select', () => ({ TeamMultiSelect: ({ value }: { value: string[] }) => <p>{`teams: ${value.join(', ')}`}</p> }))
vi.mock('../sections/download-document', () => ({ downloadDocument: vi.fn() }))

import { DocumentDialogs } from '../sections/document-dialogs'
import { useDocumentActions } from '../sections/use-document-actions'

const TERMS = { id: 7, filename: 'terms.pdf', status: 'completed', team_access: ['legal'], upload_date: '2026-01-02T00:00:00Z' }

function DocumentsPage() {
  const actions = useDocumentActions()
  return (
    <>
      <button type="button" onClick={() => actions.showDetails(7)}>show terms</button>
      <button type="button" onClick={() => actions.showDetails(8)}>show prices</button>
      <DocumentDialogs actions={actions} />
    </>
  )
}

/** Reads the terms, closes them and opens the prices, which `readPrices` answers. */
async function openPricesAfterTerms(readPrices: () => Promise<unknown>) {
  world.request.mockImplementation((path: string) => (path === '/api/documents/7' ? Promise.resolve(TERMS) : readPrices()))
  render(<DocumentsPage />)
  fireEvent.click(screen.getByText('show terms'))
  expect(await screen.findByText('teams: legal')).toBeInTheDocument()
  fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' })
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  fireEvent.click(screen.getByText('show prices'))
}

beforeEach(() => {
  world.request.mockReset()
  world.saveTeams.mockReset()
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the document details', () => {
  it('show nothing of the last document while the next one loads, then save its own teams', async () => {
    let answer = (_: unknown) => {}
    await openPricesAfterTerms(() => new Promise((resolve) => { answer = resolve }))
    expect(screen.getByText('Loading document details...')).toBeInTheDocument()
    expect(screen.queryByText('terms.pdf')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Save teams' })).toBeNull()

    await act(async () => answer({ ...TERMS, id: 8, filename: 'prices.csv', team_access: ['sales'] }))
    fireEvent.click(screen.getByRole('button', { name: 'Save teams' }))
    expect(world.saveTeams).toHaveBeenCalledWith({ id: 8, teamAccess: ['sales'] })
  })

  it('offer no Delete or Save teams of the last document when the next one cannot be read', async () => {
    await openPricesAfterTerms(() => Promise.reject(new Error('offline')))
    expect(await screen.findByText('Error: offline')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Delete' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Save teams' })).toBeNull()
  })

  it('do not offer to save teams the server did not tell', async () => {
    world.request.mockResolvedValue({ ...TERMS, team_access: null })
    render(<DocumentsPage />)
    fireEvent.click(screen.getByText('show terms'))
    expect(await screen.findByText('The teams of this document could not be read, so they cannot be changed here.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Save teams' })).toBeDisabled()
  })

  it('have no tab that can only be blank, and name no path that does not exist', async () => {
    world.request.mockResolvedValue(TERMS)
    render(<DocumentsPage />)
    fireEvent.click(screen.getByText('show terms'))
    expect((await screen.findAllByRole('tab')).map((tab) => tab.textContent)).toEqual(['Overview', 'Activity'])
    fireEvent.mouseDown(screen.getByRole('tab', { name: 'Activity' }), { button: 0 })
    expect(await screen.findByText('System Information')).toBeInTheDocument()
    expect(screen.queryByText('Storage Path')).toBeNull()
  })
})
