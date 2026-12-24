/**
 * The Tools page shows the custom connectors only when the install has them on, so their block waits for the
 * integrations status. On a switch of workspace the block must wait for the new answer too: reading with the last
 * workspace's answer and again with the new one would ask for every connector list twice.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), getAgents: vi.fn(), getIntegrationsStatus: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/auth-hooks', () => ({
  useAuth: () => ({ isLoaded: true, isSignedIn: true, getToken: async () => null }),
  useOrganization: () => ({ organization: null }),
}))
vi.mock('next/navigation', () => ({ usePathname: () => '/tools' }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))

import { WorkspaceProvider, useWorkspace } from '@/components/workspace-provider'
import { useIntegrationsStatus } from '@/hooks/use-tools-api'
import { useCustomConnectors } from '../use-custom-connectors'
import { answerOf, connection, CONNECTIONS_PATH, filledWorld, INTEGRATIONS_ON, pack, PACKS_PATH } from './tools-world'

const CATALOGUE_PATH = '/api/partner-packs/catalog'

/** The workspace every request names, as the api client reads it. */
const askedFor = () => window.localStorage.getItem('last_active_workspace') ?? 'ws-1'

/** The block with the status it waits for, as the page gives it. */
function usePage() {
  const { switchWorkspace } = useWorkspace()
  const status = useIntegrationsStatus()
  const connectors = useCustomConnectors(status.isLoading ? null : status.data?.partner_tools_enabled)
  return { switchWorkspace, names: connectors.packs.map((one) => one.name) }
}

function openPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}><WorkspaceProvider>{children}</WorkspaceProvider></QueryClientProvider>
  )
  return renderHook(usePage, { wrapper })
}

/** Lets every answer land, and what is asked because of it. */
const settled = () => act(async () => {
  for (let round = 0; round < 5; round += 1) await new Promise((resolve) => setTimeout(resolve, 0))
})

const timesRead = (path: string) => api.get.mock.calls.filter(([asked]) => asked === path).length

beforeEach(() => {
  window.localStorage.clear()
  api.getIntegrationsStatus.mockResolvedValue({ ...INTEGRATIONS_ON, partner_tools_enabled: true })
  api.get.mockImplementation(async (path: string) =>
    answerOf(filledWorld({ packs: [pack({ name: `pack of ${askedFor()}` })], connections: [connection()] }), path))
  vi.stubGlobal('fetch', vi.fn(async (_url: string, init?: RequestInit) => {
    const id = (init?.headers as Record<string, string> | undefined)?.['X-Workspace-ID'] ?? 'ws-1'
    return { ok: true, status: 200, json: async () => ({ id, name: id, settings: {} }) }
  }))
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.resetAllMocks()
})

describe('the custom connectors of the Tools page', () => {
  it('are read once when the page opens, and once for the workspace switched to', async () => {
    const { result } = openPage()
    await waitFor(() => expect(result.current.names).toEqual(['pack of ws-1']))
    await settled()
    expect(api.getIntegrationsStatus).toHaveBeenCalledTimes(1)
    expect(timesRead(PACKS_PATH)).toBe(1)

    api.get.mockClear()
    await act(async () => { await result.current.switchWorkspace?.('ws-2') })
    await waitFor(() => expect(result.current.names).toEqual(['pack of ws-2']))
    await settled()
    expect(api.getIntegrationsStatus).toHaveBeenCalledTimes(2)
    expect([PACKS_PATH, CONNECTIONS_PATH, CATALOGUE_PATH].map(timesRead)).toEqual([1, 1, 1])
  })
})
