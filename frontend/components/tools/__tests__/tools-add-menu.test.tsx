/**
 * PRD-315 4.4 — the one Add button of Tools & Integrations, in both styles: what each person may add, and that every
 * item opens the form that exists for it, in its block, with the cursor in the first field. Drawn for real over an api
 * client double that answers a whole workspace (tools-world.ts).
 */
import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  get: vi.fn(), post: vi.fn(), put: vi.fn(), patch: vi.fn(), delete: vi.fn(), request: vi.fn(), getAgents: vi.fn(),
  getToolCategories: vi.fn(), getToolsStats: vi.fn(), syncToolsCache: vi.fn(), getIntegrationsStatus: vi.fn(),
}))
const ws = vi.hoisted(() => ({ role: 'owner' }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/auth-hooks', () => ({ useAuth: () => ({ isLoaded: true, isSignedIn: true }) }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: { role: ws.role }, isLoading: false }) }))
vi.mock('@/contexts/role-context', () => {
  const role = () => ({ systemRole: 'user', isAdmin: false, isLoading: false })
  return { useSystemRoleOptional: role, useSystemRole: role }
})
vi.mock('next/navigation', () => ({ useSearchParams: () => new URLSearchParams() }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))
// The connection form saves through step-up; credential-create-step-up.test.tsx proves the prompt.
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))

import { OPEN_ALL, UNSAVED } from '@/components/shared/fold/fold-copy'
import { ALL_APPS_ID } from '../catalogue-section'
import { SEARCH_APPS } from '../copy'
import { ADD_CONNECTION, ADD_CONNECTOR, ADD_DATASOURCE, ADD_SERVER, CONNECT_AN_APP, NO_DATASOURCES } from '../developer-copy'
import { ADD_FORMS } from '../use-show-form'
import { STYLES, blockOf, blocksDrawn, chooseFromAdd, drawTools, headerOf, isOpen, openAddMenu, openBlocks } from './draw-tools'
import type { Block } from './draw-tools'
import { INTEGRATIONS_ON, MANAGERS_ONLY, NoObserver, answerOf, emptyWorld, filledWorld } from './tools-world'
import type { ToolsWorld } from './tools-world'

interface AddCase {
  readonly label: string
  readonly block: Block
  readonly form: string
  /** The form's first field. */
  readonly field: () => HTMLElement
}

const SLUG_PLACEHOLDER = 'e.g. githubmcp'

const CASES: readonly AddCase[] = [
  { label: ADD_CONNECTOR, block: 'connectors', form: ADD_FORMS.connector, field: () => screen.getByLabelText('Connection Credential') },
  { label: ADD_CONNECTION, block: 'connectors', form: ADD_FORMS.connection, field: () => screen.getByLabelText('Connection Type') },
  { label: ADD_SERVER, block: 'servers', form: ADD_FORMS.server, field: () => screen.getByPlaceholderText(SLUG_PLACEHOLDER) },
  { label: ADD_DATASOURCE, block: 'datasources', form: ADD_FORMS.datasource, field: () => screen.getByPlaceholderText('e.g. Prod Prometheus') },
]

const scrollIntoView = vi.fn()
const originalScroll = Element.prototype.scrollIntoView

let world: ToolsWorld

/** The label of each item, without the few words under it. */
const labelsIn = (menu: HTMLElement) => within(menu).getAllByRole('menuitem').map((item) => item.firstElementChild?.textContent)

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
})

describe.each(STYLES)('%s: who may add what', (variant) => {
  it('gives an owner every item, from one button', async () => {
    drawTools(variant)
    await blocksDrawn()

    expect(screen.getAllByRole('button', { name: 'Add' })).toHaveLength(1)
    expect(labelsIn(await openAddMenu())).toEqual([CONNECT_AN_APP, ADD_CONNECTOR, ADD_CONNECTION, ADD_SERVER, ADD_DATASOURCE])
  })

  it('leaves out what this install does not have', async () => {
    api.getIntegrationsStatus.mockResolvedValue({ ...INTEGRATIONS_ON, available: false, edition_disabled: true, partner_tools_enabled: false })
    drawTools(variant)
    await blocksDrawn(['servers', 'datasources', 'sandboxes'])
    await waitFor(() => expect(screen.queryByTestId('all-apps')).not.toBeInTheDocument())

    expect(labelsIn(await openAddMenu())).toEqual([ADD_SERVER, ADD_DATASOURCE])
  })

  it.each(['editor', 'viewer'])('gives no button to an %s, who may add nothing here, nor one in the block they can read', async (role) => {
    ws.role = role
    world = emptyWorld({ refused: MANAGERS_ONLY })
    drawTools(variant)
    await blocksDrawn(['datasources'])
    await act(async () => {})
    fireEvent.click(headerOf('datasources'))

    expect(within(blockOf('datasources')).getByText(NO_DATASOURCES)).toBeInTheDocument()
    expect(within(blockOf('datasources')).queryByRole('button', { name: ADD_DATASOURCE })).not.toBeInTheDocument()
    expect(screen.queryByTestId('tools-add')).not.toBeInTheDocument()
  })
})

describe.each(STYLES)('%s: what an item does', (variant) => {
  it.each(CASES)('$label opens its block, then its form, with the cursor in the first field', async ({ label, block, form, field }) => {
    drawTools(variant)
    await blocksDrawn()
    expect(openBlocks()).toEqual([])
    expect(document.getElementById(form)).toBeNull()

    await chooseFromAdd(label)

    await waitFor(() => expect(field()).toHaveFocus())
    const frame = document.getElementById(form)
    expect(frame).toContainElement(field())
    expect(blockOf(block)).toContainElement(frame)
    expect(openBlocks()).toEqual([block])
    expect(scrollIntoView.mock.contexts).toEqual([frame])
  })

  it('Connect an app goes to All apps, with the cursor in the search that filters it', async () => {
    drawTools(variant)
    await blocksDrawn()

    await chooseFromAdd(CONNECT_AN_APP)

    await waitFor(() => expect(screen.getByPlaceholderText(SEARCH_APPS)).toHaveFocus())
    expect(scrollIntoView.mock.contexts).toEqual([document.getElementById(ALL_APPS_ID)])
    expect(openBlocks()).toEqual([])
  })

  it('keeps what was typed when the block was closed and the item is chosen again', async () => {
    drawTools(variant)
    await blocksDrawn()
    await chooseFromAdd(ADD_SERVER)
    await waitFor(() => expect(screen.getByPlaceholderText(SLUG_PLACEHOLDER)).toHaveFocus())
    fireEvent.change(screen.getByPlaceholderText(SLUG_PLACEHOLDER), { target: { value: 'stock' } })

    fireEvent.click(headerOf('servers'))
    expect(isOpen('servers')).toBe(false)
    expect(within(blockOf('servers')).getByText(UNSAVED)).toBeInTheDocument()

    await chooseFromAdd(ADD_SERVER)
    await waitFor(() => expect(isOpen('servers')).toBe(true))
    expect(screen.getByPlaceholderText(SLUG_PLACEHOLDER)).toHaveValue('stock')
  })
})

describe.each(STYLES)('%s: a block’s own Add button', (variant) => {
  it('is there only while the block is empty, in the same words, and opens the same form', async () => {
    world = emptyWorld()
    drawTools(variant)
    await blocksDrawn()
    fireEvent.click(screen.getByRole('button', { name: OPEN_ALL }))

    for (const { label, block, form } of CASES) {
      fireEvent.click(within(blockOf(block)).getByRole('button', { name: label }))
      expect(blockOf(block), label).toContainElement(document.getElementById(form))
      expect(within(blockOf(block)).queryByRole('button', { name: label }), label).not.toBeInTheDocument()
    }
    cleanup()

    world = filledWorld()
    drawTools(variant)
    await blocksDrawn()
    for (const { label, block } of CASES) {
      expect(within(blockOf(block)).queryByRole('button', { name: label, hidden: true }), label).not.toBeInTheDocument()
    }
  })
})
