/**
 * The developer blocks keep their rows in state of their own, and the page stays open when the person switches
 * workspace. A block reads once its workspace is known; on a switch it drops the last workspace's rows, closes its
 * form and reads again, and an answer that comes late for the last workspace changes nothing.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), request: vi.fn(), getAgents: vi.fn() }))
const current = vi.hoisted(() => ({ workspaceId: null as string | null, loading: false }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ ...current, error: null }) }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))

import { useCodingSandboxes } from '../use-coding-sandboxes'
import { useCustomConnectors } from '../use-custom-connectors'
import { useMcpConnectors } from '../use-mcp-connectors'
import { useTelemetryDatasources } from '../use-telemetry-datasources'
import {
  answerOf, connection, datasource, DATASOURCES_PATH, filledWorld, pack, PACKS_PATH, sandboxes, SANDBOXES_PATH, server, SERVERS_PATH, session,
} from './tools-world'

/** What core holds for a workspace: one row in each block, named after it. */
const worldOf = (workspaceId: string | null) => filledWorld({
  packs: [pack({ name: `pack of ${workspaceId}` })],
  connections: [connection()],
  servers: [server({ name: `server of ${workspaceId}` })],
  datasources: [datasource({ name: `datasource of ${workspaceId}` })],
  sandboxes: sandboxes({ sessions: [session({ repo: `repo of ${workspaceId}` })] }),
})

interface Asked {
  readonly path: string
  readonly workspaceId: string | null
  readonly answer: () => void
}
let asked: Asked[] = []

const wasAsked = (path: string, workspaceId?: string) =>
  asked.filter((one) => one.path.split('?')[0] === path && (workspaceId === undefined || one.workspaceId === workspaceId)).length

/** Answers what `workspaceId` was asked for, and what is asked because of those answers. */
async function answerAll(workspaceId: string): Promise<void> {
  await act(async () => {
    for (let round = 0; round < 3; round += 1) {
      asked.filter((one) => one.workspaceId === workspaceId).forEach((one) => one.answer())
      await new Promise((resolve) => setTimeout(resolve, 0))
    }
  })
}

const BLOCKS = [
  { name: 'custom connectors', path: PACKS_PATH, row: 'pack of', useNames: () => useCustomConnectors(true).packs.map((p) => p.name) },
  { name: 'MCP servers', path: SERVERS_PATH, row: 'server of', useNames: () => useMcpConnectors().servers.map((s) => s.name) },
  { name: 'telemetry datasources', path: DATASOURCES_PATH, row: 'datasource of', useNames: () => useTelemetryDatasources().datasources.map((d) => d.name) },
  { name: 'coding sandboxes', path: SANDBOXES_PATH, row: 'repo of', useNames: () => (useCodingSandboxes().status?.sessions ?? []).map((s) => s.repo) },
] as const

/** A block's form: how it is opened, whether it is, and the lists it picks from. */
interface FormView {
  readonly open: () => void
  readonly shown: boolean
  readonly agents?: readonly { readonly id: number; readonly name: string }[]
  readonly credentials?: readonly { readonly id: number }[]
}

function useConnectorForm(): FormView {
  const { openAddForm, showEditor, agents } = useCustomConnectors(true)
  return { open: () => openAddForm(), shown: showEditor, agents }
}
function useServerForm(): FormView {
  const { openAddForm, showForm, agents, credentials } = useMcpConnectors()
  return { open: openAddForm, shown: showForm, agents, credentials }
}
function useDatasourceForm(): FormView {
  const { openAddForm, showForm, credentials } = useTelemetryDatasources()
  return { open: openAddForm, shown: showForm, credentials }
}
const FORMS: readonly { readonly name: string; readonly useForm: () => FormView }[] = [
  { name: 'custom connectors', useForm: useConnectorForm },
  { name: 'MCP servers', useForm: useServerForm },
  { name: 'telemetry datasources', useForm: useDatasourceForm },
]

function read<Result>(hook: () => Result) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return renderHook(hook, { wrapper })
}

beforeEach(() => {
  asked = []
  Object.assign(current, { workspaceId: 'ws-1', loading: false })
  api.get.mockImplementation((path: string) => new Promise((resolve) => {
    const { workspaceId } = current
    asked = [...asked, { path, workspaceId, answer: () => resolve(answerOf(worldOf(workspaceId), path)) }]
  }))
  api.getAgents.mockResolvedValue([{ id: 7, name: ' Writer ' }, { id: 8, name: null }])
  api.request.mockResolvedValue({ items: [{ id: 3, name: 'Metrics key' }], total: 1 })
})

afterEach(() => {
  cleanup()
  vi.resetAllMocks()
})

describe.each(BLOCKS)('$name', ({ path, row, useNames }) => {
  it('asks once, when the workspace is known', async () => {
    Object.assign(current, { workspaceId: null, loading: true })
    const { result, rerender } = read(useNames)
    expect(api.get).not.toHaveBeenCalled()

    Object.assign(current, { workspaceId: 'ws-1', loading: false })
    rerender()
    await answerAll('ws-1')
    expect(result.current).toEqual([`${row} ws-1`])
    expect(wasAsked(path)).toBe(1)
  })

  it('drops the last workspace\'s rows on a switch and reads the new one\'s', async () => {
    const { result, rerender } = read(useNames)
    await answerAll('ws-1')
    expect(result.current).toEqual([`${row} ws-1`])

    current.workspaceId = 'ws-2'
    rerender()
    expect(result.current).toEqual([])
    await answerAll('ws-2')
    expect(result.current).toEqual([`${row} ws-2`])
    expect(wasAsked(path, 'ws-2')).toBe(1)
  })

  it('keeps no late answer for the last workspace', async () => {
    const { result, rerender } = read(useNames)
    current.workspaceId = 'ws-2'
    rerender()
    await answerAll('ws-1')
    expect(result.current).toEqual([])

    await answerAll('ws-2')
    expect(result.current).toEqual([`${row} ws-2`])
  })
})

describe.each(FORMS)('the form of $name', ({ useForm }) => {
  it('is what asks for the agents and the credentials: closed, the block asks for neither', async () => {
    const { result } = read(useForm)
    await answerAll('ws-1')
    expect(api.getAgents).not.toHaveBeenCalled()
    expect(api.request).not.toHaveBeenCalled()

    act(() => result.current.open())
    const { agents, credentials } = result.current
    if (agents) {
      await waitFor(() => expect(result.current.agents).toEqual([{ id: 7, name: 'Writer' }, { id: 8, name: 'Agent #8' }]))
      expect(api.getAgents).toHaveBeenCalledTimes(1)
    }
    if (credentials) {
      await waitFor(() => expect(result.current.credentials).toMatchObject([{ id: 3 }]))
      expect(api.request).toHaveBeenCalledTimes(1)
    }
  })

  it('closes when the person switches workspace', async () => {
    const { result, rerender } = read(useForm)
    await answerAll('ws-1')
    act(() => result.current.open())
    expect(result.current.shown).toBe(true)

    current.workspaceId = 'ws-2'
    rerender()
    expect(result.current.shown).toBe(false)
  })
})

describe('two open forms', () => {
  it('share one read of the agents', async () => {
    const { result } = read(() => ({ connectors: useCustomConnectors(true), servers: useMcpConnectors() }))
    await answerAll('ws-1')
    act(() => {
      result.current.connectors.openAddForm()
      result.current.servers.openAddForm()
    })
    await waitFor(() => expect(result.current.servers.agents).toHaveLength(2))
    expect(result.current.connectors.agents).toHaveLength(2)
    expect(api.getAgents).toHaveBeenCalledTimes(1)
  })
})
