/**
 * PRD-291 §4.4, D19, US-114 — three editions, one page. The Runtime choice is drawn while the server says
 * session mode is on (`GET /health`'s `cli_runtime_enabled`, read through the real shared `/health` query),
 * and in no edition does the edition's name decide it.
 *
 * Each case builds the install as it answers: the edition flags the browser carries (`lib/edition-name`,
 * `lib/auth-edition`) and what `/health` says. Enterprise does not expose `/health` on the install's host:
 * the shared query asks whether the API answers instead and gets no body (`lib/enterprise/api-reachable`).
 * A session agent is drawn so every case ends on something visible: its session fields where session mode
 * is on, and the "session mode is off" sentence where it is not. PRD-291 §4.9a: in every edition the choice,
 * where drawn, is in the main column, and the "off" sentence is the card alone, with no side column.
 */
import type { ReactNode } from 'react'
import { cleanup, screen, waitFor, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { SESSION_MODE_OFF_LINE } from '../model-copy'
import { loadModelTab, renderModelTab, unloadModelTab } from './model-tab-stand-in'

type Edition = 'local' | 'saas' | 'enterprise'

const CLI_AGENT = { runtime: 'cli', provider: 'claude' }
const API_AGENT = { runtime: 'api' }

const reachable = vi.hoisted(() => ({ fetchApiReachable: vi.fn(async () => null) }))

/** apiClient.request by path: `/health` as this install answers it, the session reads, the agent, the profiles. */
function apiMock(health: Record<string, unknown>, configuration: Record<string, unknown>) {
  return vi.fn(async (path: string) => {
    if (path === '/health') return health
    if (path === '/api/v1/cli-hosts/health') return { registry: [], providers_online: [] }
    if (path === '/api/v1/cli-hosts/settings') return { session_tools: [] }
    if (path === '/api/v1/memory/profiles') return { profiles: [], enabled: true }
    if (path.startsWith('/api/agents/7')) return { configuration }
    throw new Error(`unexpected path ${path}`)
  })
}

async function loadInstall(edition: Edition, request: ReturnType<typeof apiMock>) {
  vi.doMock('@/lib/edition-name', () => ({ isEnterprise: edition === 'enterprise', resolveEdition: () => edition }))
  vi.doMock('@/lib/auth-edition', () => ({
    authEdition: edition,
    isLocal: edition === 'local',
    isSaaS: edition === 'saas',
    isEnterprise: edition === 'enterprise',
  }))
  vi.doMock('@/lib/enterprise/api-reachable', () => reachable)
  return loadModelTab(request, { realSessionMode: true })
}

function withQueryClient() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return function Wrapper({ children }: { children: ReactNode }) {
    return <QueryClientProvider client={client}>{children}</QueryClientProvider>
  }
}

async function renderInstall(edition: Edition, health: Record<string, unknown>, configuration = CLI_AGENT) {
  const request = apiMock(health, configuration)
  const loaded = await loadInstall(edition, request)
  renderModelTab(loaded, { configuration, wrapper: withQueryClient() })
  return request
}

const runtimeChoice = () => screen.queryByRole('radiogroup', { name: 'Runtime' })
/** §4.9a: a session agent where session mode is off is the columns with the card alone: a main, no side. */
const expectNoSide = () => {
  expect(screen.queryByTestId('tab-side')).not.toBeInTheDocument()
  expect(screen.getByTestId('tab-columns')).toContainElement(screen.getByTestId('tab-main'))
}

afterEach(() => {
  cleanup()
  for (const path of ['@/lib/edition-name', '@/lib/auth-edition', '@/lib/enterprise/api-reachable']) vi.doUnmock(path)
  unloadModelTab()
  reachable.fetchApiReachable.mockClear()
  vi.restoreAllMocks()
})

describe('local (self-hosted, no accounts)', () => {
  it('with session mode on: the Runtime choice is drawn, and a session agent gets its fields', async () => {
    await renderInstall('local', { edition: 'local', cli_runtime_enabled: true })
    expect(await screen.findByTestId('model-shape-session')).toBeInTheDocument()
    expect(runtimeChoice()).toBeInTheDocument()
    expect(within(screen.getByTestId('tab-main')).getByTestId('runtime-section')).toBeInTheDocument()
    expect(within(screen.getByTestId('tab-main')).getByTestId('model-shape-session')).toBeInTheDocument()
    expect(screen.queryAllByRole('slider')).toHaveLength(0)
  })

  it('with session mode on: an API agent is offered the choice too', async () => {
    await renderInstall('local', { edition: 'local', cli_runtime_enabled: true }, API_AGENT)
    expect(await screen.findByRole('radiogroup', { name: 'Runtime' })).toBeInTheDocument()
    expect(screen.getByTestId('model-shape-api')).toBeInTheDocument()
    expect(within(screen.getByTestId('tab-main')).getByRole('radiogroup', { name: 'Runtime' })).toBeInTheDocument()
    expect(within(screen.getByTestId('tab-side')).getAllByRole('slider')).toHaveLength(5)
  })

  it('with session mode off: an API agent keeps its columns, with no choice in either', async () => {
    const request = await renderInstall('local', { edition: 'local', cli_runtime_enabled: false }, API_AGENT)
    await waitFor(() => expect(request.mock.calls.some(([path]) => path === '/health')).toBe(true))
    expect(await screen.findByTestId('tab-side')).toBeInTheDocument()
    expect(within(screen.getByTestId('tab-main')).getByTestId('model-shape-api')).toBeInTheDocument()
    expect(runtimeChoice()).not.toBeInTheDocument()
  })

  it('with session mode off: no choice, though the edition is local, and no session read', async () => {
    const request = await renderInstall('local', { edition: 'local', cli_runtime_enabled: false })
    expect(await screen.findByTestId('session-mode-off')).toHaveTextContent(SESSION_MODE_OFF_LINE)
    expect(runtimeChoice()).not.toBeInTheDocument()
    expectNoSide()
    expect(request.mock.calls.some(([path]) => String(path).startsWith('/api/v1/cli-hosts'))).toBe(false)
  })
})

describe('hosted', () => {
  it('no choice: the server says session mode is off', async () => {
    await renderInstall('saas', { edition: 'saas', cli_runtime_enabled: false })
    expect(await screen.findByTestId('session-mode-off')).toHaveTextContent(SESSION_MODE_OFF_LINE)
    expect(runtimeChoice()).not.toBeInTheDocument()
    expectNoSide()
  })

  it('the edition name does not decide: were the server to say on, the choice would be drawn', async () => {
    await renderInstall('saas', { edition: 'saas', cli_runtime_enabled: true })
    expect(await screen.findByRole('radiogroup', { name: 'Runtime' })).toBeInTheDocument()
  })
})

describe('enterprise (self-hosted, the organisation sign-in)', () => {
  it('no choice: the reachability answer has no body, which reads as session mode off', async () => {
    const request = await renderInstall('enterprise', { edition: 'enterprise', cli_runtime_enabled: true })
    expect(await screen.findByTestId('session-mode-off')).toHaveTextContent(SESSION_MODE_OFF_LINE)
    expect(runtimeChoice()).not.toBeInTheDocument()
    expectNoSide()
    await waitFor(() => expect(reachable.fetchApiReachable).toHaveBeenCalled())
    expect(request).not.toHaveBeenCalledWith('/health', expect.anything())
  })
})
