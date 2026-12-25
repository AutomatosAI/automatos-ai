/**
 * Adding a connector whose name is already installed changes nothing: the server would put the new pack, its
 * connection and its agents in place of the installed one. An edit of the installed connector still saves.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { StarterPackView } from '../connector-types'
import { useCustomConnectors } from '../use-custom-connectors'
import { CONNECTIONS_PATH, PACKS_PATH, connection, pack } from './tools-world'

const get = vi.hoisted(() => vi.fn())
const put = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { get, put, getAgents: () => Promise.resolve([]) } }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'ws-1', loading: false, error: null }) }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

function starter(name: string): StarterPackView {
  return {
    id: name, name, title: 'Orders', version: '1.0.0', schema: 'automatos-partner-pack/v2', auth_driver: 'generic_api',
    description: '', pack: { name },
  }
}

const installed = pack({ name: 'orders', agents: [1, 2], pack: { name: 'orders' } })

async function openConnectors() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  const { result } = renderHook(() => useCustomConnectors(true), { wrapper })
  await waitFor(() => expect(result.current.packs).toHaveLength(1))
  return result
}

beforeEach(() => {
  vi.clearAllMocks()
  put.mockResolvedValue({})
  get.mockImplementation((path: string) => {
    if (path === PACKS_PATH) return Promise.resolve({ packs: [installed] })
    if (path === CONNECTIONS_PATH) return Promise.resolve({ connections: [connection()] })
    return Promise.resolve({ starters: [] })
  })
})

describe('Adding a connector', () => {
  it.each(['orders', 'Orders'])('refuses the installed name "%s" and sends nothing', async (name) => {
    const connectors = await openConnectors()
    act(() => connectors.current.loadStarter(starter(name)))
    act(() => connectors.current.setSelectedCredId('1'))
    await act(async () => { await connectors.current.handleInstall() })

    expect(put).not.toHaveBeenCalled()
    expect(connectors.current.statusMsg).toContain(`"${name}" is already installed`)
    expect(connectors.current.showEditor).toBe(true)
  })

  it('installs a name nothing has yet', async () => {
    const connectors = await openConnectors()
    act(() => connectors.current.loadStarter(starter('invoices')))
    act(() => connectors.current.setSelectedCredId('1'))
    await act(async () => { await connectors.current.handleInstall() })

    expect(put).toHaveBeenCalledWith('/api/partner-packs/invoices', {
      pack: { name: 'invoices' }, credential_id: 1, agents: [], workflows: false,
    })
  })

  it('still saves an edit of the installed connector', async () => {
    const connectors = await openConnectors()
    act(() => connectors.current.startEdit(installed))
    await act(async () => { await connectors.current.handleInstall() })

    expect(put).toHaveBeenCalledWith('/api/partner-packs/orders', {
      pack: { name: 'orders' }, credential_id: 1, agents: [1, 2], workflows: false,
    })
  })
})
