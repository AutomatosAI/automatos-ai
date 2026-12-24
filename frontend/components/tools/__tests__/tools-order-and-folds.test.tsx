/**
 * PRD-315 4.3, 4.5 — Tools & Integrations in both styles, top to bottom: the head and the search, one row for the apps
 * whose sign-in expired, Your apps, All apps, and the developer blocks, folded. Drawn for real over an api client
 * double that answers a whole workspace (tools-world.ts).
 */
import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  get: vi.fn(), post: vi.fn(), put: vi.fn(), patch: vi.fn(), delete: vi.fn(), request: vi.fn(), getAgents: vi.fn(),
  getToolCategories: vi.fn(), getToolsStats: vi.fn(), syncToolsCache: vi.fn(), getIntegrationsStatus: vi.fn(),
}))
const ws = vi.hoisted(() => ({ role: 'owner' }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/lib/auth-hooks', () => ({ useAuth: () => ({ isLoaded: true, isSignedIn: true }) }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: { role: ws.role }, isLoading: false }) }))
vi.mock('@/contexts/role-context', () => {
  const role = () => ({ systemRole: 'user', isAdmin: false, isLoading: false })
  return { useSystemRoleOptional: role, useSystemRole: role }
})
vi.mock('next/navigation', () => ({ useSearchParams: () => new URLSearchParams() }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))

import { CLOSE_ALL, OPEN_ALL, SHOW_MORE, shownOf } from '@/components/shared/fold/fold-copy'
import { SEARCH_APPS } from '../copy'
import { CONNECTORS_LINE, DATASOURCES_LINE, SANDBOXES_LINE, SERVERS_LINE } from '../developer-copy'
import { DEVELOPER_BLOCKS } from '../developer-block-ids'
import { ROW_FIRST_APPS } from '../needs-connecting-section'
import { YOUR_APPS_FIRST } from '../your-apps-section'
import { BLOCKS, STYLES, blockOf, blocksDrawn, drawTools, headerOf, isOpen, openBlocks, summaryOf } from './draw-tools'
import {
  CLUSTER, DATASOURCES_PATH, INTEGRATIONS_ON, MANAGERS_ONLY, NoObserver, SERVERS_PATH, answerOf, catalogueApp, connectedApp, connection,
  emptyWorld, expiredApp, filledWorld, many, server,
} from './tools-world'
import type { ToolsWorld } from './tools-world'

const CONNECTED_PATH = '/api/tools/connected'
const scrollIntoView = vi.fn()
const originalScroll = Element.prototype.scrollIntoView

let world: ToolsWorld

const readPaths = () => api.get.mock.calls.map(([path]) => String(path))
const connectedCards = () => within(screen.getByTestId('your-apps')).queryAllByTestId('connected-app-card')
/** Drawn, and not folded away in a closed block. (Not `toBeVisible`: the Classic page fades in from nothing.) */
const isShown = (element: HTMLElement) => element.closest('[hidden]') === null
const pressForAll = (name: string) => fireEvent.click(within(screen.getByTestId('developer-blocks')).getByRole('button', { name }))

/** Presses Show more until every row is drawn; more presses than any list here needs would mean it does not work. */
const MOST_PRESSES = 5
function showEveryRow(testId: string) {
  for (let press = 0; press < MOST_PRESSES && screen.queryByTestId(testId); press += 1) {
    fireEvent.click(within(screen.getByTestId(testId)).getByRole('button', { name: SHOW_MORE }))
  }
}

/** Each part comes after the one before it in the page. */
function expectInOrder(...parts: readonly HTMLElement[]) {
  parts.slice(1).forEach((part, i) => {
    const follows = parts[i].compareDocumentPosition(part) & Node.DOCUMENT_POSITION_FOLLOWING
    expect(follows, `part ${i + 2} is after part ${i + 1}`).toBeTruthy()
  })
}

beforeEach(() => {
  window.localStorage.clear()
  ws.role = 'owner'
  world = filledWorld()
  api.get.mockImplementation(async (path: string) => answerOf(world, path))
  api.request.mockResolvedValue([])
  api.getAgents.mockResolvedValue([])
  api.getToolCategories.mockResolvedValue([])
  api.getToolsStats.mockResolvedValue({ total_tools: 900, last_synced: null })
  api.getIntegrationsStatus.mockResolvedValue(INTEGRATIONS_ON)
  vi.stubGlobal('IntersectionObserver', NoObserver)
  vi.stubGlobal('ResizeObserver', NoObserver)
  scrollIntoView.mockReset()
  Element.prototype.scrollIntoView = scrollIntoView
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  Object.values(api).forEach((spy) => spy.mockReset())
  Element.prototype.scrollIntoView = originalScroll
  window.history.replaceState(null, '', '/')
})

describe.each(STYLES)('%s: the page, top to bottom', (variant) => {
  it('head and search, the sign-in row, Your apps, All apps, then the developer blocks', async () => {
    world = filledWorld({ waiting: many(2, expiredApp) })
    drawTools(variant)
    await blocksDrawn()
    await screen.findByTestId('sign-in-again')

    expectInOrder(
      screen.getByTestId('tools-add'), screen.getByPlaceholderText(SEARCH_APPS), screen.getByTestId('sign-in-again'),
      screen.getByTestId('your-apps'), screen.getByTestId('all-apps'), screen.getByTestId('developer-blocks'),
      ...BLOCKS.map(blockOf),
    )
  })

  it('names the apps whose sign-in expired in one row, each with Reconnect, and lists them nowhere else', async () => {
    world = filledWorld({ waiting: many(2, expiredApp), catalogue: [expiredApp(1), ...many(3, catalogueApp)] })
    drawTools(variant)
    const row = await screen.findByTestId('sign-in-again')

    expect(within(row).getByRole('heading', { name: '2 apps need you to sign in again' })).toBeInTheDocument()
    for (const name of ['Expired 01', 'Expired 02']) {
      expect(within(row).getByText(name)).toBeInTheDocument()
      expect(within(row).getByRole('button', { name: `Reconnect ${name}` })).toBeInTheDocument()
    }
    await within(screen.getByTestId('all-apps')).findByText('Catalogue 01')
    expect(screen.getAllByText('Expired 01')).toHaveLength(1)
  })

  it('has no such row when nothing waits for a sign-in', async () => {
    drawTools(variant)
    await within(await screen.findByTestId('your-apps')).findByText('Connected 01')

    expect(screen.queryByTestId('needs-connecting')).not.toBeInTheDocument()
  })

  it('keeps 14 expired apps to one line of them, then Show more reaches every one', async () => {
    world = filledWorld({ waiting: many(14, expiredApp) })
    drawTools(variant)
    const row = await screen.findByTestId('sign-in-again')
    const entries = () => within(row).getAllByTestId('needs-connecting-app')

    expect(row).toHaveTextContent('14 apps need you to sign in again')
    expect(entries()).toHaveLength(ROW_FIRST_APPS)
    expect(row).toHaveTextContent(shownOf(ROW_FIRST_APPS, 14))

    showEveryRow('needs-connecting-more')
    expect(entries()).toHaveLength(14)
  })

  it('shows the first of 30 connected apps, then Show more reaches every one', async () => {
    world = filledWorld({ connected: many(30, connectedApp) })
    drawTools(variant)
    await within(await screen.findByTestId('your-apps')).findByText('Connected 01')

    expect(connectedCards()).toHaveLength(YOUR_APPS_FIRST)
    expect(screen.getByTestId('your-apps-more')).toHaveTextContent(shownOf(YOUR_APPS_FIRST, 30))

    showEveryRow('your-apps-more')
    expect(connectedCards()).toHaveLength(30)
  })

  it('searches every connected app, the ones not shown too', async () => {
    world = filledWorld({ connected: many(30, connectedApp) })
    drawTools(variant)
    const yours = await screen.findByTestId('your-apps')
    await within(yours).findByText('Connected 01')
    expect(within(yours).queryByText('Connected 29')).not.toBeInTheDocument()

    fireEvent.change(screen.getByPlaceholderText(SEARCH_APPS), { target: { value: 'connected 29' } })

    expect(await within(yours).findByText('Connected 29')).toBeInTheDocument()
    expect(within(yours).getByRole('heading', { name: /^Your apps/ })).toHaveTextContent(/^Your apps · 1$/)
  })
})

describe.each(STYLES)('%s: the developer blocks', (variant) => {
  it('start folded, each saying what it holds', async () => {
    drawTools(variant)
    await blocksDrawn()

    expect(openBlocks()).toEqual([])
    expect(BLOCKS.map(summaryOf)).toEqual(['1 connector, 2 connections', '2 servers, 14 tools', '1 datasource', '1 running'])
    expect(isShown(within(blockOf('servers')).getByText('Alpha'))).toBe(false)
  })

  it('say "None yet" when they hold nothing', async () => {
    world = emptyWorld()
    drawTools(variant)
    await blocksDrawn()

    expect(BLOCKS.map(summaryOf)).toEqual(['None yet', 'None yet', 'None yet', 'None running'])
    cleanup()

    world = emptyWorld({ cluster: CLUSTER })
    drawTools(variant)
    await blocksDrawn()
    await waitFor(() => expect(summaryOf('datasources')).toBe('None yet. Cluster Prometheus is ready to connect'))
  })

  it('open and close together, and say in plain words what each is for', async () => {
    drawTools(variant)
    await blocksDrawn()

    pressForAll(OPEN_ALL)
    expect(openBlocks()).toEqual(BLOCKS)
    const lines = { connectors: CONNECTORS_LINE, servers: SERVERS_LINE, datasources: DATASOURCES_LINE, sandboxes: SANDBOXES_LINE }
    for (const block of BLOCKS) {
      expect(isShown(within(blockOf(block)).getByText(lines[block])), block).toBe(true)
      expect(blockOf(block).textContent, block).not.toMatch(/Streamable HTTP|DNS pinning|icon stripping|fail-closed|Declarative|Ephemeral|In-VPC/)
    }

    pressForAll(CLOSE_ALL)
    expect(openBlocks()).toEqual([])
  })

  it('come back as they were left', async () => {
    drawTools(variant)
    await blocksDrawn()
    fireEvent.click(headerOf('datasources'))
    expect(openBlocks()).toEqual(['datasources'])
    cleanup()

    drawTools(variant)
    await blocksDrawn()
    expect(openBlocks()).toEqual(['datasources'])
  })

  it('with a fault starts open; closing it is remembered for that fault, and a new one opens it again', async () => {
    const beta = server({ name: 'beta', agents: [] })
    world = filledWorld({ servers: [server(), beta] })
    drawTools(variant)
    await blocksDrawn()
    expect(openBlocks()).toEqual(['servers'])

    fireEvent.click(headerOf('servers'))
    expect(summaryOf('servers')).toBe('2 servers, 14 tools. No agent can use 1 of them')
    cleanup()
    drawTools(variant)
    await blocksDrawn()
    expect(openBlocks()).toEqual([])
    cleanup()

    world = filledWorld({ servers: [server(), beta, server({ name: 'gamma', agents: [] })] })
    drawTools(variant)
    await blocksDrawn()
    expect(openBlocks()).toEqual(['servers'])
  })

  it('stays open while its fault is put right', async () => {
    world = filledWorld({ connections: [connection({ health: 'expired', test_status: 'expired' })] })
    api.request.mockImplementation(async (path: string) => {
      if (!path.endsWith('/test')) return []
      world = filledWorld({ connections: [connection()] })
      return { success: true, message: 'It answers.' }
    })
    drawTools(variant)
    await blocksDrawn()
    expect(openBlocks()).toEqual(['connectors'])

    fireEvent.click(within(blockOf('connectors')).getByRole('button', { name: 'Test connection Orders key' }))

    expect(isShown(await within(blockOf('connectors')).findByText('Connected'))).toBe(true)
    expect(openBlocks()).toEqual(['connectors'])
  })

  it('that core refuses this person stay hidden, with no heading once none is left', async () => {
    ws.role = 'viewer'
    world = filledWorld({ refused: MANAGERS_ONLY })
    drawTools(variant)
    await blocksDrawn(['datasources'])
    await act(async () => {})
    for (const block of ['custom-connectors', 'mcp-servers', 'coding-sandboxes']) {
      expect(screen.queryByTestId(`${block}-section`), block).not.toBeInTheDocument()
    }
    cleanup()

    api.get.mockClear()
    world = filledWorld({ refused: [...MANAGERS_ONLY, DATASOURCES_PATH] })
    drawTools(variant)
    await within(await screen.findByTestId('your-apps')).findByText('Connected 01')
    await waitFor(() => expect(readPaths()).toEqual(expect.arrayContaining([SERVERS_PATH, DATASOURCES_PATH])))
    await act(async () => {})
    expect(screen.queryByTestId('developer-blocks')).not.toBeInTheDocument()
  })

  it('stay on the page of an edition that connects no apps, without the connectors it switched off', async () => {
    api.getIntegrationsStatus.mockResolvedValue({ ...INTEGRATIONS_ON, available: false, edition_disabled: true, partner_tools_enabled: false })
    drawTools(variant)
    await blocksDrawn(['servers', 'datasources', 'sandboxes'])

    await waitFor(() => expect(screen.queryByTestId('your-apps')).not.toBeInTheDocument())
    expect(screen.queryByTestId('custom-connectors-section')).not.toBeInTheDocument()
  })
})

describe.each(STYLES)('%s: a link to a developer block', (variant) => {
  it('opens that block and goes to it once, after the lists above it are drawn', async () => {
    let answerLists: () => void = () => {}
    const listsAnswered = new Promise<void>((resolve) => { answerLists = resolve })
    api.get.mockImplementation(async (path: string) => {
      if (path === CONNECTED_PATH) await listsAnswered
      return answerOf(world, path)
    })
    window.history.replaceState(null, '', `/tools#${DEVELOPER_BLOCKS.datasources}`)
    drawTools(variant)
    await blocksDrawn()
    await act(async () => {})
    expect(scrollIntoView).not.toHaveBeenCalled()

    act(() => answerLists())

    await waitFor(() => expect(scrollIntoView).toHaveBeenCalledTimes(1))
    expect(scrollIntoView.mock.contexts[0]).toBe(blockOf('datasources'))
    expect(isOpen('datasources')).toBe(true)
    expect(openBlocks()).toEqual(['datasources'])
  })
})
