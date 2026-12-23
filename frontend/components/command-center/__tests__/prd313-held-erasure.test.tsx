/** PRD-313 US-303 — an erasure that a hold keeps waiting is listed at once, and is not called a success. */
import { beforeEach, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const api = vi.hoisted(() => ({ get: vi.fn(), eraseGdprSubject: vi.fn() }))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn(), warning: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast }))
vi.mock('@/lib/theme-host/api', () => ({ useStepUp: <T,>(action: T): T => action, themeErrorMessage: String }))

import { CompliancePane } from '../governance/compliance-pane'

const retention = { days: 365, install_days: 365, longest_days: 3650, own_days: null, reason: null }
const waits = { reference: 'ref-1', what: 'subject', asked_at: '2026-12-22T10:00:00Z' }

beforeEach(() => vi.clearAllMocks())

it('shows what waits as soon as it waits', async () => {
  api.get.mockResolvedValueOnce({ holds: [], waiting: [], retention }).mockResolvedValue({ holds: [], waiting: [waits], retention })
  api.eraseGdprSubject.mockResolvedValue({ subject_id: 'customer-42', held: true, reference: 'ref-1', gaps: [] })
  const client = new QueryClient({ defaultOptions: { queries: { staleTime: 60_000 } } })
  render(<QueryClientProvider client={client}><CompliancePane /></QueryClientProvider>)
  await screen.findByText('Legal holds')
  fireEvent.change(screen.getByLabelText('Subject id'), { target: { value: 'customer-42' } })
  fireEvent.click(screen.getByRole('button', { name: 'Erase subject' }))
  // It asks first (PRD-315 8.5).
  fireEvent.click(within(screen.getByRole('alertdialog')).getByRole('button', { name: 'Erase subject' }))
  expect(await screen.findByText('Waiting for a hold')).toBeInTheDocument()
  await waitFor(() => expect(toast.warning).toHaveBeenCalled())
  expect(toast.success).not.toHaveBeenCalled()
})
