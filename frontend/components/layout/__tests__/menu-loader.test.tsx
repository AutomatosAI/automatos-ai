/**
 * PRD-288 §9.4 — MenuLoader keeps the last menu on the device and refreshes it.
 *
 * - The menu kept for the workspace is drawn at once, then replaced by the one the server serves,
 *   which is kept for the next visit. Before the workspace is known, the kept menu of the
 *   workspace this browser last used is drawn.
 * - A failed load with nothing kept: the rail says so in one sentence and "Try again" asks again.
 *   A failed refresh with a kept menu keeps the kept one. A workspace that did not load: "Try
 *   again" reloads the workspace.
 * - A kept value that is unreadable or the wrong shape is ignored; a served answer of the wrong
 *   shape is a failed load.
 * - Invalidating the `['menu']` prefix (a module switched on or off) asks again.
 * - It is mounted once in components/providers.tsx, inside the query client and the workspace.
 */
import { readFileSync } from 'fs'
import path from 'path'
import React from 'react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from 'vitest'

interface WorkspaceStub {
  workspace: { id: string } | null
  isLoading: boolean
  error: Error | null
  refreshWorkspace: () => Promise<void>
}

const getMenu = vi.hoisted(() => vi.fn())
const refreshWorkspace = vi.hoisted(() => vi.fn())
const ws = vi.hoisted(() => ({ context: null as WorkspaceStub | null }))

vi.mock('@/lib/api-client', () => ({
  apiClient: { getMenu: (...args: unknown[]) => getMenu(...args) },
}))
// One stable object per test (set in beforeEach): a fresh one per render would loop effects.
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => ws.context }))
vi.mock('next/navigation', () => ({ usePathname: () => '/chat' }))

import { MenuLoader } from '../menu-loader'
import { StudioSidebar } from '../studio-sidebar'
import { menuQueryKeys } from '@/hooks/use-menu'
import { keptMenuKey } from '@/lib/menu/keep'
import { getMenuState, resetMenu, subscribeMenu } from '@/lib/menu/store'
import { CORE_MENU, menuWithModule, menuWithout } from '@/lib/menu/__tests__/menu-fixture'

const UNAVAILABLE = 'The menu could not be loaded.'
/** The menu kept from an earlier visit: no Workforce entries yet. */
const KEPT = menuWithout(CORE_MENU, ['agents', 'tools', 'kb', 'market'])

function deferred<T>() {
  let resolve: (value: T) => void = () => undefined
  const promise = new Promise<T>((done) => {
    resolve = done
  })
  return { promise, resolve }
}

/** The served answer, as the wire carries it. */
const wire = (value: unknown): unknown => JSON.parse(JSON.stringify(value))

function keep(workspaceId: string, value: unknown): void {
  window.localStorage.setItem(keptMenuKey(workspaceId), typeof value === 'string' ? value : JSON.stringify(value))
}

function tree(client: QueryClient) {
  return (
    <QueryClientProvider client={client}>
      <MenuLoader />
      <StudioSidebar />
    </QueryClientProvider>
  )
}

/** A page load: a fresh query client, the loader and Studio's sidebar. */
function load() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const view = render(tree(client))
  return { ...view, client }
}

/** The workspace becomes known: the same page, drawn again with the workspace context set. */
function workspaceBecomes(view: ReturnType<typeof load>, id: string) {
  ws.context = { workspace: { id }, isLoading: false, error: null, refreshWorkspace }
  view.rerender(tree(view.client))
}

let warn: MockInstance<typeof console.warn>

beforeEach(() => {
  ws.context = { workspace: { id: 'ws-1' }, isLoading: false, error: null, refreshWorkspace }
  refreshWorkspace.mockResolvedValue(undefined)
  warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
})

afterEach(() => {
  cleanup()
  act(() => resetMenu())
  window.localStorage.clear()
  getMenu.mockReset()
  refreshWorkspace.mockReset()
  vi.restoreAllMocks()
})

describe('PRD-288 §9.4 — the kept menu, then the fresh one', () => {
  it('draws the kept menu at once, replaces it with the served one, and keeps that', async () => {
    keep('ws-1', KEPT)
    const answer = deferred<unknown>()
    getMenu.mockReturnValue(answer.promise)
    load()

    await waitFor(() => expect(screen.getByText('Chat')).toBeInTheDocument())
    expect(screen.queryByText('Agent Management')).toBeNull()

    await act(async () => answer.resolve(wire(CORE_MENU)))
    await waitFor(() => expect(screen.getByText('Agent Management')).toBeInTheDocument())
    expect(JSON.parse(window.localStorage.getItem(keptMenuKey('ws-1')) ?? 'null')).toEqual(CORE_MENU)
    expect(getMenu).toHaveBeenCalledTimes(1)
  })

  it('before the workspace is known, draws the menu kept for the workspace this browser last used, and asks nothing', async () => {
    ws.context = { workspace: null, isLoading: true, error: null, refreshWorkspace }
    window.localStorage.setItem('last_active_workspace', 'ws-1')
    keep('ws-1', KEPT)
    load()

    await waitFor(() => expect(screen.getByText('Chat')).toBeInTheDocument())
    expect(getMenu).not.toHaveBeenCalled()
  })

  it('asks again when the menu prefix is invalidated (a module switched on), and draws the answer', async () => {
    getMenu.mockResolvedValueOnce(wire(CORE_MENU)).mockResolvedValueOnce(wire(menuWithModule(CORE_MENU)))
    const { client } = load()
    await waitFor(() => expect(screen.getByText('Agent Management')).toBeInTheDocument())

    await act(async () => client.invalidateQueries({ queryKey: menuQueryKeys.all }))
    await waitFor(() => expect(screen.getByText('Example')).toBeInTheDocument())
    expect(getMenu).toHaveBeenCalledTimes(2)
  })
})

describe('PRD-288 §9.4 — the workspace becomes known', () => {
  /** A page that drew the menu kept for the last used workspace, with the workspace not yet known. */
  async function loadBeforeWorkspace() {
    ws.context = { workspace: null, isLoading: true, error: null, refreshWorkspace }
    window.localStorage.setItem('last_active_workspace', 'ws-1')
    keep('ws-1', KEPT)
    getMenu.mockReturnValue(deferred<unknown>().promise)
    const view = load()
    await waitFor(() => expect(screen.getByText('Chat')).toBeInTheDocument())
    return view
  }

  it('draws nothing again when the known workspace is the one whose kept menu is drawn', async () => {
    const view = await loadBeforeWorkspace()
    const drawn = getMenuState()
    const changed = vi.fn()
    const unsubscribe = subscribeMenu(changed)

    workspaceBecomes(view, 'ws-1')
    await waitFor(() => expect(getMenu).toHaveBeenCalled())
    unsubscribe()

    expect(changed).not.toHaveBeenCalled()
    expect(getMenuState()).toBe(drawn)
  })

  it('keeps the menu drawn when nothing is kept for the workspace that became known and it is the same one', async () => {
    const view = await loadBeforeWorkspace()
    window.localStorage.removeItem(keptMenuKey('ws-1'))

    workspaceBecomes(view, 'ws-1')
    await waitFor(() => expect(getMenu).toHaveBeenCalled())

    expect(screen.getByText('Chat')).toBeInTheDocument()
    expect(getMenuState().status).toBe('ready')
  })

  it('never leaves one workspace menu drawn under another: a different workspace with nothing kept empties it', async () => {
    const view = await loadBeforeWorkspace()

    workspaceBecomes(view, 'ws-2')
    await waitFor(() => expect(getMenu).toHaveBeenCalled())

    expect(getMenuState()).toEqual({ status: 'loading', menu: null })
    expect(screen.queryByText('Chat')).toBeNull()
  })

  it('draws the menu kept for a different workspace that became known', async () => {
    const view = await loadBeforeWorkspace()
    keep('ws-2', menuWithModule(KEPT))

    workspaceBecomes(view, 'ws-2')

    await waitFor(() => expect(screen.getByText('Example')).toBeInTheDocument())
  })
})

describe('PRD-288 §9.4 — when the menu cannot be loaded', () => {
  it('with nothing kept, says so; Try again asks again and draws the answer', async () => {
    getMenu.mockRejectedValueOnce(new Error('down')).mockResolvedValueOnce(wire(CORE_MENU))
    load()

    expect(await screen.findByText(UNAVAILABLE)).toBeInTheDocument()
    expect(warn).toHaveBeenCalledWith('[menu]', 'The menu was not loaded', expect.any(Error))
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))

    await waitFor(() => expect(screen.getByText('Agent Management')).toBeInTheDocument())
    expect(screen.queryByText(UNAVAILABLE)).toBeNull()
    expect(getMenu).toHaveBeenCalledTimes(2)
  })

  it('with a menu kept, keeps drawing it when the refresh fails', async () => {
    keep('ws-1', KEPT)
    getMenu.mockRejectedValue(new Error('down'))
    load()

    await waitFor(() => expect(warn).toHaveBeenCalled())
    expect(screen.getByText('Chat')).toBeInTheDocument()
    expect(screen.queryByText(UNAVAILABLE)).toBeNull()
    expect(getMenuState().status).toBe('ready')
  })

  it('refuses a served answer of the wrong shape as a failed load', async () => {
    getMenu.mockResolvedValue({ schema: 'automatos-menu/v1', sections: 'everything' })
    load()

    expect(await screen.findByText(UNAVAILABLE)).toBeInTheDocument()
    expect(window.localStorage.getItem(keptMenuKey('ws-1'))).toBeNull()
  })

  it('when the workspace did not load, says so and Try again reloads the workspace', async () => {
    ws.context = { workspace: null, isLoading: false, error: new Error('no workspace'), refreshWorkspace }
    load()

    expect(await screen.findByText(UNAVAILABLE)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(refreshWorkspace).toHaveBeenCalledTimes(1)
    expect(getMenu).not.toHaveBeenCalled()
  })
})

describe('PRD-288 §9.4 — a kept value is external data', () => {
  it.each([
    ['text that is not JSON', '{not json'],
    ['the wrong shape', { schema: 'automatos-menu/v1', sections: [{ id: 'x' }], footer: [] }],
    ['an entry that links to a script', { ...KEPT, footer: [{ ...KEPT.footer[1], href: 'javascript:alert(1)' }] }],
  ])('ignores %s, and draws the served menu when it comes', async (_label, value) => {
    keep('ws-1', value)
    const answer = deferred<unknown>()
    getMenu.mockReturnValue(answer.promise)
    const { container } = load()

    await waitFor(() => expect(getMenu).toHaveBeenCalled())
    expect(container.querySelectorAll('nav a')).toHaveLength(0)
    expect(getMenuState().status).toBe('loading')

    await act(async () => answer.resolve(wire(CORE_MENU)))
    await waitFor(() => expect(screen.getByText('Agent Management')).toBeInTheDocument())
  })
})

describe('PRD-288 §9.4 — where it is mounted', () => {
  it('is mounted once in the providers, inside the query client and the workspace', () => {
    const src = readFileSync(path.resolve(__dirname, '../../providers.tsx'), 'utf8')
    expect(src.match(/<MenuLoader \/>/g)).toHaveLength(1)
    const at = (needle: string) => src.indexOf(needle)
    expect(at('<QueryClientProvider')).toBeLessThan(at('<WorkspaceProvider>'))
    expect(at('<WorkspaceProvider>')).toBeLessThan(at('<MenuLoader />'))
    expect(at('<MenuLoader />')).toBeLessThan(at('</WorkspaceProvider>'))
  })
})
