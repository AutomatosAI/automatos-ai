/** PRD-313 US-301 — the audit log shows what was just done, though the app keeps other answers for a minute. */
import { expect, it, vi } from 'vitest'
import { render, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const read = vi.hoisted(() => vi.fn().mockResolvedValue({ rows: [], total: 0 }))
vi.mock('@/lib/api-client', () => ({ apiClient: { getGovernanceAuditLog: read } }))

import { useGovernanceAuditLog } from '../use-governance'

function Log() {
  useGovernanceAuditLog({ limit: 25 })
  return null
}

it('is read again each time it is opened', async () => {
  const client = new QueryClient({ defaultOptions: { queries: { staleTime: 60_000 } } })
  const open = () => render(<QueryClientProvider client={client}><Log /></QueryClientProvider>)
  const first = open()
  await waitFor(() => expect(client.isFetching()).toBe(0))
  first.unmount()
  open()
  await waitFor(() => expect(read).toHaveBeenCalledTimes(2))
})
