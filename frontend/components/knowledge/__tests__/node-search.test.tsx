/** The large-graph explorer asks once the typing pauses, and shows an answer only beside the words it was asked with. */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ graphSearchNodes: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import { NODE_SEARCH_DELAY_MS, NodeMatches, useNodeSearch } from '../node-search'

const onPick = vi.fn()

function Explorer() {
  const search = useNodeSearch('w1')
  return (
    <>
      <input aria-label="nodes" value={search.typed} onChange={(event) => search.setTyped(event.target.value)} />
      {search.searching ? <NodeMatches search={search} onPick={onPick} /> : <p>clusters</p>}
    </>
  )
}

const type = (words: string) => fireEvent.change(screen.getByLabelText('nodes'), { target: { value: words } })
const open = () => {
  const client = new QueryClient({ logger: { log: () => {}, warn: () => {}, error: () => {} } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  render(<Explorer />, { wrapper })
}

beforeEach(() => {
  api.graphSearchNodes.mockReset()
  onPick.mockReset()
})
afterEach(cleanup)

describe('searching the nodes of a large graph', () => {
  it('asks once for the words typed, and picks a match', async () => {
    api.graphSearchNodes.mockResolvedValue({ matches: [{ id: 'n1', label: 'Invoice' }] })
    open()
    for (const words of ['i', 'in', 'inv']) type(words)
    fireEvent.click(await screen.findByRole('button', { name: 'Invoice' }))
    expect(api.graphSearchNodes.mock.calls).toEqual([['inv']])
    expect(onPick).toHaveBeenCalledWith({ id: 'n1', label: 'Invoice' })
  })

  it('does not bring matches back after the box was cleared', async () => {
    let answer = (_: unknown) => {}
    api.graphSearchNodes.mockReturnValue(new Promise((resolve) => { answer = resolve }))
    open()
    type('inv')
    await waitFor(() => expect(api.graphSearchNodes).toHaveBeenCalledTimes(1))
    type('')
    await act(async () => answer({ matches: [{ id: 'n1', label: 'Invoice' }] }))
    expect(screen.getByText('clusters')).toBeInTheDocument()
    expect(screen.queryByText('Invoice')).toBeNull()
  })

  it('does not show the answer to a shorter word under a longer one', async () => {
    let answerLonger = (_: unknown) => {}
    api.graphSearchNodes.mockImplementation((words: string) => (
      words === 'in' ? Promise.resolve({ matches: [{ id: 'n2', label: 'Inbox' }] }) : new Promise((resolve) => { answerLonger = resolve })
    ))
    open()
    type('in')
    expect(await screen.findByText('Inbox')).toBeInTheDocument()
    type('inv')
    expect(screen.queryByText('Inbox')).toBeNull()
    await waitFor(() => expect(api.graphSearchNodes).toHaveBeenCalledWith('inv'), { timeout: NODE_SEARCH_DELAY_MS * 4 })
    await act(async () => answerLonger({ matches: [] }))
    expect(await screen.findByText('No matches')).toBeInTheDocument()
  })

  it('says when the search failed', async () => {
    api.graphSearchNodes.mockRejectedValue(new Error('offline'))
    open()
    type('inv')
    expect(await screen.findByText('The search failed. Try again.')).toBeInTheDocument()
  })
})
