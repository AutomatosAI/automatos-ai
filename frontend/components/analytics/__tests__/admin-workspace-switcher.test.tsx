/**
 * A super admin picks another workspace in Analytics. Requests go to the picked workspace from that moment, so nothing
 * may be read again under the last workspace's keys: its figures would then be the other workspace's.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

const looking = vi.hoisted(() => ({ at: null as string | null }))
vi.mock('@/lib/api-client', () => ({
  apiClient: { request: vi.fn() }, getAdminWorkspaceOverride: () => looking.at, setAdminWorkspaceOverride: (id: string | null) => { looking.at = id },
}))
vi.mock('@/contexts/role-context', () => ({ useSystemRole: () => ({ isSuperAdmin: true }) }))
vi.mock('@/hooks/use-unified-analytics', () => ({
  useAdminWorkspaceAnalytics: () => ({
    data: { workspaces: [{ id: 'ws-a', name: 'Acme' }, { id: 'ws-b', name: 'Birch' }, { id: 'ws-c', name: 'Birch' }] },
  }),
}))
vi.mock('next/navigation', () => ({ useRouter: () => ({ replace: vi.fn() }), useSearchParams: () => new URLSearchParams() }))
// The tabs that load when they are opened: only Overview is, and it draws one figure.
vi.mock('next/dynamic', () => ({ default: () => () => null }))
vi.mock('../analytics-overview', () => ({ AnalyticsOverview: () => <Figure /> }))
// A native select: jsdom has no layout for the app's own.
vi.mock('@/components/ui/select', () => ({
  Select: ({ value, onValueChange, children }: { value: string; onValueChange: (value: string) => void; children: ReactNode }) => (
    <select value={value} onChange={(event) => onValueChange(event.target.value)}>{children}</select>
  ),
  SelectTrigger: () => null,
  SelectValue: () => null,
  SelectContent: ({ children }: { children: ReactNode }) => <>{children}</>,
  SelectItem: ({ value, children }: { value: string; children: ReactNode }) => <option value={value}>{children}</option>,
}))

import { unifiedAnalyticsKeys } from '@/hooks/unified-analytics/shared'
import { AnalyticsPage } from '../analytics-page'

/** The workspace each read was sent to. */
const read = vi.fn(async () => `figures of ${looking.at ?? 'my own'}`)
const keyAt = (workspaceId: string | null) => ['unified-analytics', workspaceId ?? 'own', 'overview', 30]

/** A figure of the page, read under the key of the workspace on screen. */
function Figure() {
  const { data } = useQuery({ queryKey: unifiedAnalyticsKeys.overview(30), queryFn: read, staleTime: 60_000 })
  return <p>{data}</p>
}

let client: QueryClient
async function pick(workspaceId: string) {
  const picker = screen.getByRole('option', { name: 'Acme' }).closest('select') as HTMLSelectElement
  await act(async () => { fireEvent.change(picker, { target: { value: workspaceId } }) })
}

beforeEach(async () => {
  looking.at = null
  read.mockClear()
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(<QueryClientProvider client={client}><AnalyticsPage /></QueryClientProvider>)
  await screen.findByText('figures of my own')
})
afterEach(cleanup)

it("keeps each workspace's figures under its own key, and reads once for a switch", async () => {
  await pick('ws-a')
  expect(await screen.findByText('figures of ws-a')).toBeInTheDocument()
  expect(client.getQueryData(keyAt(null))).toBe('figures of my own')
  expect(client.getQueryData(keyAt('ws-a'))).toBe('figures of ws-a')
  expect(read).toHaveBeenCalledTimes(2)
})

it('reads again when the page comes back to a workspace', async () => {
  await pick('ws-a')
  await pick('mine')
  expect(await screen.findByText('figures of my own')).toBeInTheDocument()
  expect(read).toHaveBeenCalledTimes(3)
})

it('keeps the figures of two workspaces of one name apart', async () => {
  await pick('ws-b')
  await screen.findByText('figures of ws-b')
  await pick('ws-c')
  expect(await screen.findByText('figures of ws-c')).toBeInTheDocument()
  expect(client.getQueryData(keyAt('ws-b'))).toBe('figures of ws-b')
  expect(client.getQueryData(keyAt('ws-c'))).toBe('figures of ws-c')
  expect(read).toHaveBeenCalledTimes(3)
})
