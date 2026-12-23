/** PRD-315 8.5: rejecting plugins asks for the reason in the shared dialog, and a refusal is shown there. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

const post = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { post } }))

import { RejectPluginsQuestion } from '../reject-plugins-question'

const calls = { onClose: vi.fn(), onRejected: vi.fn(), onRefused: vi.fn() }
const ask = (ids: readonly string[]) => render(<RejectPluginsQuestion ids={ids} {...calls} />)
const reject = () => screen.getByRole('button', { name: 'Reject' })
const giveReason = (reason: string) => fireEvent.change(screen.getByRole('textbox', { name: 'Reason' }), { target: { value: reason } })
const sent = (id: string, reason: string) => [`/api/admin/plugins/${id}/reject`, { reason }]

beforeEach(() => {
  post.mockReset()
  Object.values(calls).forEach((call) => call.mockReset())
})
afterEach(cleanup)

describe('RejectPluginsQuestion', () => {
  it('waits for a reason, then rejects each plugin with it', async () => {
    post.mockResolvedValue({})
    ask(['a', 'b'])
    expect(screen.getByRole('alertdialog', { name: 'Reject 2 plugins?' })).toBeInTheDocument()
    expect(reject()).toBeDisabled()
    giveReason('  It asks for too much. ')
    fireEvent.click(reject())
    await waitFor(() => expect(calls.onRejected).toHaveBeenCalledTimes(1))
    expect(post.mock.calls).toEqual([sent('a', 'It asks for too much.'), sent('b', 'It asks for too much.')])
    expect(calls.onClose).toHaveBeenCalled()
  })

  it('shows why one was refused, stays open, and tries only those that are left', async () => {
    post.mockResolvedValueOnce({}).mockRejectedValueOnce(new Error('Plugin is not pending.')).mockResolvedValueOnce({})
    ask(['a', 'b'])
    giveReason('No')
    fireEvent.click(reject())
    expect(await screen.findByRole('alert')).toHaveTextContent('Plugin is not pending.')
    expect(calls.onRefused).toHaveBeenCalledTimes(1)
    expect(calls.onClose).not.toHaveBeenCalled()
    expect(screen.getByRole('alertdialog', { name: 'Reject this plugin?' })).toBeInTheDocument()
    await waitFor(() => expect(reject()).toBeEnabled())
    fireEvent.click(reject())
    await waitFor(() => expect(calls.onRejected).toHaveBeenCalledTimes(1))
    expect(post.mock.calls[2]).toEqual(sent('b', 'No'))
  })
})
