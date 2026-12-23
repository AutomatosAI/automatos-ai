/**
 * PRD-315 8.5 — deleting a database source, and an example its SQL is learned from, asks in the shared dialog, by name.
 * Cancel sends nothing; a refusal is said once and keeps the question open.
 */
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
const toast = vi.hoisted(() => ({ error: vi.fn(), success: vi.fn(), info: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ default: { request }, apiClient: { request } }))
vi.mock('sonner', () => ({ toast }))
vi.mock('../SimpleDataVisualization', () => ({ SimpleDataVisualization: () => null }))

import { DatabaseQueryExplorer } from '../DatabaseQueryExplorer'
import { TrainingExamplesManager } from '../TrainingExamplesManager'

const SOURCES = [{ id: 4, name: 'Orders' }, { id: 5, name: 'Stock' }]
const EXAMPLE = {
  id: 9, question: 'How many orders today?', sql: 'select count(*) from orders', tables_used: ['orders'], is_verified: true,
  verification_source: 'user', usage_count: 0, last_used_at: null, created_at: null, metadata: {},
}
const EXAMPLES_PATH = '/api/knowledge/sources/database/4/examples'
const STATS = { total_examples: 1, verified_count: 1, unverified_count: 0, auto_generated_count: 0, most_used_examples: [] }

const question = (name: string) => within(screen.getByRole('alertdialog', { name }))

beforeEach(() => {
  request.mockReset()
  Object.values(toast).forEach((said) => said.mockReset())
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('deleting a database source', () => {
  const TITLE = 'Delete the database source Orders?'

  function askToDelete() {
    const onSourceDeleted = vi.fn()
    render(<DatabaseQueryExplorer selectedSource={SOURCES[0]} sources={SOURCES} onSourceDeleted={onSourceDeleted} />)
    fireEvent.click(screen.getByRole('button', { name: 'Delete this database source' }))
    return onSourceDeleted
  }

  it('names it and says what goes with it; Cancel deletes nothing', () => {
    askToDelete()
    expect(screen.getByRole('alertdialog', { name: TITLE })).toHaveTextContent('The database itself is not touched. This cannot be undone.')
    fireEvent.click(question(TITLE).getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByRole('alertdialog')).toBeNull()
    expect(request).not.toHaveBeenCalled()
  })

  it('deletes it once confirmed, closes, and has the list read again', async () => {
    request.mockResolvedValue({ message: 'Deleted' })
    const onSourceDeleted = askToDelete()
    fireEvent.click(question(TITLE).getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(request).toHaveBeenCalledWith('/api/knowledge/sources/database/4', { method: 'DELETE' })
    expect(onSourceDeleted).toHaveBeenCalledTimes(1)
  })

  it('says why once and stays open when the server refuses', async () => {
    request.mockRejectedValue(new Error('It is in use.'))
    const onSourceDeleted = askToDelete()
    fireEvent.click(question(TITLE).getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('It is in use.'))
    await waitFor(() => expect(question(TITLE).getByRole('button', { name: 'Delete' })).toBeEnabled())
    expect(toast.error).toHaveBeenCalledTimes(1)
    expect(onSourceDeleted).not.toHaveBeenCalled()
  })
})

describe('deleting a training example', () => {
  const TITLE = 'Delete the training example “How many orders today?”?'

  /** The section reads and deletes with fetch; `status` answers the delete. */
  async function askToDelete(status: number) {
    const send = vi.fn(async (url: string, init?: { method?: string }) => {
      if (init?.method === 'DELETE') return new Response(null, { status })
      return new Response(JSON.stringify(url.endsWith('/stats') ? STATS : [EXAMPLE]), { status: 200 })
    })
    vi.stubGlobal('fetch', send)
    render(<TrainingExamplesManager sourceId={4} />)
    fireEvent.click(await screen.findByRole('button', { name: 'Delete' }))
    return () => send.mock.calls.filter(([, init]) => init?.method === 'DELETE').map(([url]) => url)
  }

  it('names it; Cancel deletes nothing', async () => {
    const deletes = await askToDelete(200)
    fireEvent.click(question(TITLE).getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByRole('alertdialog')).toBeNull()
    expect(deletes()).toEqual([])
  })

  it('deletes it once confirmed, and closes', async () => {
    const deletes = await askToDelete(200)
    fireEvent.click(question(TITLE).getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(deletes()).toEqual([`${EXAMPLES_PATH}/9`])
    expect(toast.success).toHaveBeenCalledWith('Example deleted')
  })

  it('says it was not deleted and stays open when the server refuses', async () => {
    await askToDelete(500)
    fireEvent.click(question(TITLE).getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('Failed to delete example'))
    await waitFor(() => expect(question(TITLE).getByRole('button', { name: 'Delete' })).toBeEnabled())
  })
})
