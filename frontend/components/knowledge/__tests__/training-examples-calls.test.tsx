/**
 * The Training tab talks to the API through apiClient, which adds the address, the sign-in and the workspace, and says
 * so when something was refused.
 */
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), put: vi.fn(), post: vi.fn(), delete: vi.fn() }))
const toast = vi.hoisted(() => ({ error: vi.fn(), success: vi.fn(), info: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ default: api, apiClient: api }))
vi.mock('sonner', () => ({ toast }))

import { TrainingExamplesManager } from '../TrainingExamplesManager'

const PATH = '/api/knowledge/sources/database/4/examples'
const EXAMPLE = {
  id: 9, question: 'How many orders today?', sql: 'select 1', tables_used: [], is_verified: false,
  verification_source: 'auto', usage_count: 0, last_used_at: null, created_at: null, metadata: {},
}
const STATS = { total_examples: 1, verified_count: 0, unverified_count: 1, auto_generated_count: 1, most_used_examples: [] }

async function openTab() {
  render(<TrainingExamplesManager sourceId={4} />)
  await screen.findByText(EXAMPLE.question)
}

function paste(text: string) {
  fireEvent.click(screen.getByRole('button', { name: 'Import' }))
  fireEvent.change(screen.getByRole('textbox'), { target: { value: text } })
  fireEvent.click(screen.getAllByRole('button', { name: 'Import' })[1])
}

beforeEach(() => {
  for (const call of [...Object.values(api), ...Object.values(toast)]) call.mockReset()
  api.get.mockImplementation(async (path: string) => (path.endsWith('/stats') ? STATS : [EXAMPLE]))
})
afterEach(cleanup)

describe('the training examples of a database', () => {
  it('lists them with their figures', async () => {
    await openTab()
    expect(api.get).toHaveBeenCalledWith(`${PATH}?verified_only=false`)
    expect(api.get).toHaveBeenCalledWith(`${PATH}/stats`)
  })

  it('says when they could not be read, and reads them again on Try again', async () => {
    api.get.mockRejectedValue(new Error('offline'))
    render(<TrainingExamplesManager sourceId={4} />)
    expect(await screen.findByText('Training examples could not be loaded')).toBeInTheDocument()
    expect(screen.queryByText('No training examples yet.')).toBeNull()

    api.get.mockImplementation(async (path: string) => (path.endsWith('/stats') ? STATS : [EXAMPLE]))
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByText(EXAMPLE.question)).toBeInTheDocument()
  })

  it('keeps the newest list when an older answer comes late', async () => {
    let answerOlder = (_: unknown) => {}
    api.get.mockImplementation((path: string) => {
      if (path.endsWith('/stats')) return Promise.resolve(STATS)
      if (path.startsWith(PATH)) return new Promise((resolve) => { answerOlder = resolve })
      return Promise.resolve([{ ...EXAMPLE, question: 'How much stock?' }])
    })
    const { rerender } = render(<TrainingExamplesManager sourceId={4} />)
    rerender(<TrainingExamplesManager sourceId={5} />)
    expect(await screen.findByText('How much stock?')).toBeInTheDocument()
    await act(async () => answerOlder([EXAMPLE]))
    expect(screen.getByText('How much stock?')).toBeInTheDocument()
    expect(screen.queryByText(EXAMPLE.question)).toBeNull()
  })

  it('saves edited SQL', async () => {
    api.put.mockResolvedValue({ success: true })
    await openTab()
    fireEvent.click(screen.getByRole('button', { name: 'Edit SQL' }))
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'select 2' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save SQL edit' }))
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith('SQL updated'))
    expect(api.put).toHaveBeenCalledWith(`${PATH}/9`, { sql: 'select 2' })
  })

  it('says when an edit or a verification was refused, and keeps the edit', async () => {
    api.put.mockRejectedValue(new Error('refused'))
    await openTab()
    fireEvent.click(screen.getByRole('button', { name: 'Verify (Golden SQL)' }))
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('Failed to verify example'))
    expect(api.put).toHaveBeenCalledWith(`${PATH}/9/verify`)

    fireEvent.click(screen.getByRole('button', { name: 'Edit SQL' }))
    fireEvent.click(screen.getByRole('button', { name: 'Save SQL edit' }))
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('Failed to update'))
    expect(screen.getByRole('textbox')).toHaveValue('select 1')
  })

  it('imports pasted examples', async () => {
    api.post.mockResolvedValue({ imported: 1, total: 1 })
    await openTab()
    paste('{"question": "q", "sql": "select 3"}')
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith('Imported 1 of 1 examples'))
    expect(api.post).toHaveBeenCalledWith(`${PATH}/import`, { examples: [{ question: 'q', sql: 'select 3' }] })
  })

  it('tells text that is not JSON from an import the server refused', async () => {
    api.post.mockRejectedValue(new Error('refused'))
    await openTab()
    paste('not json')
    expect(toast.error).toHaveBeenCalledWith('Invalid JSON. Expected array of {question, sql} objects.')
    expect(api.post).not.toHaveBeenCalled()

    fireEvent.change(screen.getByRole('textbox'), { target: { value: '[]' } })
    fireEvent.click(screen.getAllByRole('button', { name: 'Import' })[1])
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('Failed to import examples'))
  })
})
