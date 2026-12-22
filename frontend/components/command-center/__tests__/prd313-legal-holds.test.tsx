/** PRD-313 US-303 — the holds and the retention window as an admin uses them. */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn() }))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast }))
vi.mock('@/lib/theme-host/api', () => ({
  useStepUp: <T,>(action: T): T => action,
  themeErrorMessage: (error: Error) => error.message,
}))

import { LegalHolds } from '../governance/legal-holds'

const HOLDS = '/api/v1/governance/legal-holds'
const inForce = { id: 'h1', covers: 'person', person: 'customer-7', reason: 'Claim 7', placed_at: '2026-12-01T10:00:00Z', lifted_at: null }
const retention = { days: 365, install_days: 365, longest_days: 3650, own_days: null, reason: null }

function show(answer: object = {}) {
  api.get.mockResolvedValue({ holds: [inForce], waiting: [], retention, ...answer })
  render(<QueryClientProvider client={new QueryClient()}><LegalHolds /></QueryClientProvider>)
}

describe('LegalHolds', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    api.post.mockResolvedValue({})
    api.put.mockResolvedValue({})
  })

  it('places a hold on the whole log, with a reason, and reads them again', async () => {
    show()
    const place = await screen.findByRole('button', { name: 'Place hold' })
    expect(place).toBeDisabled()
    fireEvent.change(screen.getByLabelText('Reason for the hold'), { target: { value: ' Claim 8 ' } })
    fireEvent.click(place)
    await waitFor(() => expect(api.get).toHaveBeenCalledTimes(2))
    expect(api.post).toHaveBeenCalledWith(HOLDS, { reason: 'Claim 8' })
  })

  it('asks again before it lifts one, because what waits is then erased', async () => {
    show({ waiting: [{ reference: 'ref-1', what: 'subject', asked_at: '2026-12-02T10:00:00Z' }] })
    expect(await screen.findByText('ref-1')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Lift' }))
    expect(api.post).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Lift and erase what waits' }))
    await waitFor(() => expect(api.post).toHaveBeenCalledWith(`${HOLDS}/h1/lift`))
  })

  it('shows a lifted hold without a way to lift it, and no name once they were erased', async () => {
    show({ holds: [{ ...inForce, person: null, reason: '', lifted_at: '2026-12-03T10:00:00Z' }] })
    expect(await screen.findByText('Somebody who was erased since')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Lift' })).toBeNull()
  })

  it('shows the operator\'s hold without a way to lift it', async () => {
    show({ holds: [{ ...inForce, person: null, reason: '', by_operator: true }] })
    expect(await screen.findByText('Somebody')).toBeInTheDocument()
    expect(screen.getByText(/placed by the operator of this install/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Lift' })).toBeNull()
  })

  it('keeps the log for longer with a reason, never for less', async () => {
    show()
    const days = await screen.findByLabelText('Days to keep the audit log')
    const save = screen.getByRole('button', { name: 'Save' })
    fireEvent.change(screen.getByLabelText('Reason to keep the audit log for longer'), { target: { value: 'Tax law' } })
    fireEvent.change(days, { target: { value: '200' } })
    expect(save).toBeDisabled()
    fireEvent.change(days, { target: { value: '730' } })
    fireEvent.click(save)
    await waitFor(() => expect(api.put).toHaveBeenCalledWith('/api/v1/governance/retention', { days: 730, reason: 'Tax law' }))
  })

  it('says what the server said when a change is refused', async () => {
    api.post.mockRejectedValue(new Error('There is no such hold in force'))
    show()
    fireEvent.click(await screen.findByRole('button', { name: 'Lift' }))
    fireEvent.click(screen.getByRole('button', { name: 'Lift and erase what waits' }))
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('There is no such hold in force'))
  })
})
