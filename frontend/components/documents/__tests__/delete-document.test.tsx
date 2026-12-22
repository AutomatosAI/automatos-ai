/**
 * PRD-315 8.5 — deleting a document asks in the shared dialog, by the file's name, with what goes with it and two boxes
 * to tick first. It is drawn as the Documents section draws it: DocumentDialogs with useDocumentActions.
 */
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({ remove: vi.fn(), request: vi.fn() }))

vi.mock('@/hooks/use-document-api', () => ({ useDeleteDocument: () => ({ mutateAsync: world.remove }) }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: world.request } }))
vi.mock('../document-details-modal', () => ({ DocumentDetailsModal: () => null }))
vi.mock('../sections/download-document', () => ({ downloadDocument: vi.fn() }))

import { DocumentDialogs } from '../sections/document-dialogs'
import { useDocumentActions } from '../sections/use-document-actions'

const IMPACT = {
  vector_chunks: 1200, embeddings: 1200, references: 1, storage_freed: '2.40 MB', workflows_affected: [], dependencies: [],
}

function DocumentsPage() {
  const actions = useDocumentActions()
  return (
    <>
      <button type="button" onClick={() => actions.askDelete(7, 'terms.pdf')}>delete terms</button>
      <button type="button" onClick={() => actions.askDelete(8, 'prices.csv')}>delete prices</button>
      <DocumentDialogs actions={actions} />
    </>
  )
}

const question = () => screen.getByRole('alertdialog', { name: 'Delete the document terms.pdf?' })
const deleteButton = () => within(question()).getByRole('button', { name: 'Delete' })
const tickBoth = () => within(question()).getAllByRole('checkbox').forEach((box) => fireEvent.click(box))

async function askToDelete() {
  render(<DocumentsPage />)
  fireEvent.click(screen.getByText('delete terms'))
  await within(question()).findByRole('list', { name: 'What goes with it' })
}

beforeEach(() => {
  world.remove.mockReset()
  world.request.mockReset().mockResolvedValue(IMPACT)
})
afterEach(cleanup)

describe('deleting a document', () => {
  it('names it, shows what goes with it, and waits for both ticks', async () => {
    await askToDelete()
    expect(world.request).toHaveBeenCalledWith('/api/documents/7/delete-impact')
    const figures = within(question()).getByRole('list', { name: 'What goes with it' })
    expect(figures).toHaveTextContent('1,200 chunks')
    expect(figures).toHaveTextContent('1 use so far')
    expect(figures).toHaveTextContent('2.40 MB freed')

    const [first, second] = within(question()).getAllByRole('checkbox')
    expect(deleteButton()).toBeDisabled()
    fireEvent.click(first)
    expect(deleteButton()).toBeDisabled()
    fireEvent.click(second)
    expect(deleteButton()).toBeEnabled()
  })

  it('lists what uses it, when the server names something', async () => {
    world.request.mockResolvedValue({
      ...IMPACT, workflows_affected: ['Weekly digest'], dependencies: [{ type: 'agent', name: 'Invoice Desk', impact: 'high' }],
    })
    await askToDelete()
    expect(within(question()).getByText('Weekly digest')).toBeInTheDocument()
    expect(within(question()).getByText('Invoice Desk (agent, high impact)')).toBeInTheDocument()
  })

  it('still asks when what goes with it could not be counted', async () => {
    world.request.mockRejectedValue(new Error('offline'))
    render(<DocumentsPage />)
    fireEvent.click(screen.getByText('delete terms'))

    expect(await screen.findByText('What goes with it could not be counted.')).toBeInTheDocument()
    tickBoth()
    expect(deleteButton()).toBeEnabled()
  })

  it('Cancel deletes nothing, and the next document starts with its boxes unticked', async () => {
    await askToDelete()
    tickBoth()
    fireEvent.click(within(question()).getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(world.remove).not.toHaveBeenCalled()

    fireEvent.click(screen.getByText('delete prices'))
    const next = screen.getByRole('alertdialog', { name: 'Delete the document prices.csv?' })
    for (const box of within(next).getAllByRole('checkbox')) expect(box).not.toBeChecked()
    await within(next).findByRole('list', { name: 'What goes with it' })
  })

  it('deletes it once confirmed, and closes', async () => {
    world.remove.mockResolvedValue({})
    await askToDelete()
    tickBoth()
    fireEvent.click(deleteButton())

    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(world.remove).toHaveBeenCalledWith('7')
  })

  it('stays open, ready to try again, when the server refuses', async () => {
    world.remove.mockRejectedValue(new Error('refused'))
    await askToDelete()
    tickBoth()
    fireEvent.click(deleteButton())

    await waitFor(() => expect(world.remove).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(deleteButton()).toBeEnabled())
    expect(question()).toBeInTheDocument()
  })
})
