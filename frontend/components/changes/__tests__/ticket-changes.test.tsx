/** PRD-316 §4 — the changes on a ticket, and asking for one. */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react'

const { api, toast, host } = vi.hoisted(() => ({
  api: { get: vi.fn(), post: vi.fn(), delete: vi.fn() },
  toast: { success: vi.fn(), error: vi.fn() },
  host: { canEdit: true },
}))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { id: 'ws', role: 'member' }, isLoading: false, canEdit: host.canEdit }),
}))

import { TicketChanges } from '../ticket-changes'
import { DETAIL, EXECUTOR, SUMMARY, withQueries } from './helpers'

function answer(changes: readonly unknown[], executors: readonly unknown[]) {
  api.get.mockImplementation(async (address: string) => {
    if (address.endsWith('/options')) return { executors }
    return address.includes('?') ? { changes } : { change: DETAIL }
  })
}
const fill = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } })
const openForm = async () => fireEvent.click(await screen.findByRole('button', { name: 'Ask for a change' }))
const send = () => fireEvent.click(screen.getAllByRole('button', { name: 'Ask for a change' }).at(-1) as HTMLElement)

afterEach(() => { cleanup(); vi.clearAllMocks(); vi.useRealTimers(); host.canEdit = true })

describe('the changes on a ticket', () => {
  it('shows nothing where no Executor is connected and no change was asked for', async () => {
    answer([], [])
    const { container } = withQueries(<TicketChanges taskId="142" />)
    await waitFor(() => expect(api.get).toHaveBeenCalledTimes(2))
    expect(container).toBeEmptyDOMElement()
  })

  it('opens the change a link named', async () => {
    answer([{ ...SUMMARY, id: 'other', approval_grant_id: 5, state: 'declined' }, SUMMARY], [])
    withQueries(<TicketChanges taskId="142" focusGrantId={77} />)
    const cards = await screen.findAllByTestId('change-card')
    expect(cards.map((card) => card.parentElement?.getAttribute('data-focused') ?? null)).toEqual([null, 'true'])
    expect(await screen.findByTestId('change-facts')).toBeInTheDocument()
  })

  it('reads a quiet ticket again while an Executor is connected, for a change an agent asks for', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    answer([], [EXECUTOR])
    withQueries(<TicketChanges taskId="142" />)
    await screen.findByRole('button', { name: 'Ask for a change' })
    answer([SUMMARY], [EXECUTOR])
    await vi.advanceTimersByTimeAsync(60_000)
    expect(await screen.findByTestId('change-card')).toBeInTheDocument()
  })

  it('offers no way to ask to a viewer', async () => {
    host.canEdit = false
    answer([SUMMARY], [EXECUTOR])
    withQueries(<TicketChanges taskId="142" />)
    await screen.findByTestId('change-card')
    expect(screen.queryByRole('button', { name: 'Ask for a change' })).toBeNull()
  })

  it('asks for a template of the Executor with its values', async () => {
    answer([], [EXECUTOR])
    api.post.mockResolvedValue({ change: SUMMARY })
    withQueries(<TicketChanges taskId="142" />)
    await openForm()
    send()
    expect(await screen.findByText('replicas needs a value.')).toBeInTheDocument()
    expect(api.post).not.toHaveBeenCalled()

    fill('service', 'ledger')
    fill('replicas', '12')
    fill('Files', ' deploy/values.yaml \n\n')
    fill('Limit', '0.01')
    fill('What it could affect', 'The ledger only.')
    send()
    await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/v1/changes', {
      task_id: 142, executor_id: EXECUTOR.id, template: 'scale-service', params: { service: 'ledger', replicas: 12 },
      resource: 'acme/payments', paths: ['deploy/values.yaml'], pass_if: '< 0.01', window_seconds: 300, blast_radius: 'The ledger only.',
    }))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  })

  it('keeps the form and says why when the ask is refused', async () => {
    answer([], [EXECUTOR])
    api.post.mockRejectedValue(Object.assign(new Error('x'), { status: 422, body: { detail: 'replicas must be a whole number from 2 to 20.' } }))
    withQueries(<TicketChanges taskId="142" />)
    await openForm()
    fill('replicas', '900')
    fill('Files', 'deploy/values.yaml')
    fill('Limit', '0.01')
    fill('What it could affect', 'Payments.')
    send()
    expect(await screen.findByText('replicas must be a whole number from 2 to 20.')).toBeInTheDocument()
    expect(screen.getByLabelText('replicas')).toHaveValue('900')
  })
})
