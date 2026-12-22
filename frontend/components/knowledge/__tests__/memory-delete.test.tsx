/**
 * PRD-315 8.5: a memory, and every memory ticked, asks before it is deleted. "Delete (3)" deleted all three on the
 * click, with a message each; a refusal the server answered with 200 was said as "Memory deleted".
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
const toasts = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request } }))
vi.mock('sonner', () => ({ toast: toasts }))

import { useMemoryDelete } from '../use-memory-delete'

const onDeleted = vi.fn()

function Page({ memoryIds }: { memoryIds: readonly string[] }) {
  const deleting = useMemoryDelete(onDeleted)
  return (
    <>
      <button type="button" onClick={() => deleting.ask(memoryIds)}>Delete them</button>
      {deleting.question}
    </>
  )
}

function ask(memoryIds: readonly string[]) {
  render(<QueryClientProvider client={new QueryClient()}><Page memoryIds={memoryIds} /></QueryClientProvider>)
  fireEvent.click(screen.getByRole('button', { name: 'Delete them' }))
  return screen.getByRole('alertdialog')
}

const confirm = () => fireEvent.click(within(screen.getByRole('alertdialog')).getByRole('button', { name: 'Delete' }))
const deletedPaths = () => request.mock.calls.map(([path]) => path)

beforeEach(() => {
  request.mockReset().mockResolvedValue({ success: true })
  onDeleted.mockReset()
  toasts.success.mockReset()
  toasts.error.mockReset()
  vi.spyOn(console, 'warn').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('deleting memories', () => {
  it('asks how many first, then deletes each and says so once', async () => {
    expect(ask(['a', 'b', 'c'])).toHaveAccessibleName('Delete 3 memories?')
    expect(request).not.toHaveBeenCalled()
    confirm()
    await waitFor(() => expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument())
    expect(deletedPaths()).toEqual(['/api/v1/memory/a', '/api/v1/memory/b', '/api/v1/memory/c'])
    expect(toasts.success.mock.calls).toEqual([['3 memories deleted']])
    expect(onDeleted).toHaveBeenCalledWith(['a', 'b', 'c'])
  })

  it('deletes nothing on Cancel', async () => {
    expect(ask(['a'])).toHaveAccessibleName('Delete this memory?')
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument())
    expect(request).not.toHaveBeenCalled()
  })

  it('says a refusal answered with 200 is a refusal, and stays open on what is left', async () => {
    const refused = 'Only the person it belongs to can delete it.'
    request.mockImplementation(async (path: string) => (path.endsWith('/b') ? { success: false, error: refused } : { success: true }))
    ask(['a', 'b'])
    confirm()
    await waitFor(() => expect(toasts.error).toHaveBeenCalledWith(`1 of 2 memories were not deleted. ${refused}`))
    expect(toasts.success).not.toHaveBeenCalled()
    expect(onDeleted).toHaveBeenCalledWith(['a'])
    await waitFor(() => expect(screen.getByRole('alertdialog')).toHaveAccessibleName('Delete this memory?'))
  })
})
