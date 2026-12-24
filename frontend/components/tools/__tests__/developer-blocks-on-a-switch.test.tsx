/**
 * Which developer blocks are open follows the workspace on screen. The page stays open while the person switches, so a
 * block judged by the last workspace's faults would stay closed over the new one's, or open over none.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), request: vi.fn(), getAgents: vi.fn() }))
const current = vi.hoisted(() => ({ workspaceId: 'ws-1', loading: false }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ ...current, error: null }) }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))

import { useDeveloperBlocks } from '../use-developer-blocks'
import { answerOf, connection, datasource, filledWorld, sandboxes, server, session } from './tools-world'
import type { ToolsWorld } from './tools-world'

const HEALTHY = filledWorld()
/** One fault in each block. */
const FAULTY = filledWorld({
  connections: [connection({ health: 'expired' })],
  servers: [server({ agents: [] })],
  datasources: [datasource({ has_credential: false })],
  sandboxes: sandboxes({ sessions: [session({ status: 'failed' })] }),
})
const ALL_CLOSED = { connectors: false, servers: false, datasources: false, sandboxes: false }
const ALL_OPEN = { connectors: true, servers: true, datasources: true, sandboxes: true }

let worlds: Readonly<Record<string, ToolsWorld>>

/** The page's blocks: whether every one has read its data, and which are open. */
function useOpenBlocks() {
  const { settled, anyShown, openings } = useDeveloperBlocks(true)
  const open = {
    connectors: openings.connectors.open, servers: openings.servers.open,
    datasources: openings.datasources.open, sandboxes: openings.sandboxes.open,
  }
  return { read: settled && anyShown, open }
}

function openPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return renderHook(useOpenBlocks, { wrapper })
}

beforeEach(() => {
  window.localStorage.clear()
  current.workspaceId = 'ws-1'
  api.get.mockImplementation(async (path: string) => answerOf(worlds[current.workspaceId], path))
})

afterEach(() => {
  cleanup()
  vi.resetAllMocks()
})

describe('the developer blocks on a switch of workspace', () => {
  it.each([
    { name: 'open for the faults of the workspace switched to', from: HEALTHY, to: FAULTY, before: ALL_CLOSED, after: ALL_OPEN },
    { name: 'close when the workspace switched to has none', from: FAULTY, to: HEALTHY, before: ALL_OPEN, after: ALL_CLOSED },
  ])('$name', async ({ from, to, before, after }) => {
    worlds = { 'ws-1': from, 'ws-2': to }
    const { result, rerender } = openPage()
    await waitFor(() => expect(result.current).toEqual({ read: true, open: before }))

    current.workspaceId = 'ws-2'
    rerender()
    expect(result.current.read).toBe(false)
    await waitFor(() => expect(result.current).toEqual({ read: true, open: after }))
  })
})
