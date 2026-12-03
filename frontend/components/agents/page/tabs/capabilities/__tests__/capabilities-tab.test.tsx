/**
 * PRD-291 US-103, US-105, US-108 — the Capabilities tab: a switch calls its route at once (the Configure
 * popup's PUT for plugins, POST or DELETE for skills), shows "Saved" beside itself, and goes back with a
 * sentence when the save fails; the empty state links to the Marketplace; a failed read says so; a viewer
 * reads On or Off and has no switch.
 */
import type { ReactNode } from 'react'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({
  canEdit: true,
  refetch: vi.fn(),
  routes: {} as Record<string, unknown>,
  api: { get: vi.fn(), put: vi.fn(), post: vi.fn(), delete: vi.fn() },
}))

vi.mock('@/lib/api-client', () => ({ apiClient: world.api }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: { id: 'ws-1' }, canEdit: world.canEdit }) }))
vi.mock('../../../agent-page-context', () => ({
  useAgentPage: () => ({ agentId: 12, canEdit: world.canEdit, refetch: world.refetch }),
}))
vi.mock('next/link', async () => {
  const { forwardRef } = await import('react')
  return {
    default: forwardRef<HTMLAnchorElement, { href: string; children: ReactNode }>(function Link({ href, children, ...rest }, ref) {
      return <a ref={ref} href={href} {...rest}>{children}</a>
    }),
  }
})

import CapabilitiesTab from '../../capabilities-tab'
import { EMPTY_PLUGINS_TITLE, NOT_SAVED, PLUGINS_FAILED } from '../capabilities-copy'

const FAIL = Symbol('fail')
const PLUGINS = {
  items: [
    { plugin_id: 'a1', name: 'Invoice reader', version: '1.2', description: 'Reads invoices.', security_status: 'safe',
      skills_count: 3, commands_count: 2, token_estimate: 1200 },
    { plugin_id: 'b2', name: 'Converter', version: '0.9', token_estimate: 400 },
  ],
}
const SKILLS = {
  items: [
    { skill_id: 7, name: 'Approval policy', estimated_tokens: 300 },
    { skill_id: 8, name: 'Brand voice', estimated_tokens: 50 },
  ],
}

function answer(overrides: Record<string, unknown> = {}) {
  world.routes = {
    '/api/workspaces/ws-1/plugins': PLUGINS,
    '/api/agents/12/plugins': { items: [{ plugin_id: 'a1' }] },
    '/api/workspaces/ws-1/skills': SKILLS,
    '/api/agents/12/skills': { data: [{ id: 7, name: 'Approval policy' }] },
    ...overrides,
  }
}

async function renderTab() {
  render(<CapabilitiesTab />)
  await act(async () => {})
}

function row(name: string): HTMLElement {
  return screen.getByText(name).closest('li') as HTMLElement
}

/** A promise the test answers when it chooses. */
function deferred() {
  let resolve: (value: unknown) => void = () => undefined
  const promise = new Promise<unknown>((settle) => { resolve = settle })
  return { promise, resolve: (value: unknown) => resolve(value) }
}

async function press(name: string) {
  await act(async () => { fireEvent.click(screen.getByRole('switch', { name })) })
}

beforeEach(() => {
  world.canEdit = true
  answer()
  world.api.get.mockImplementation((path: string) => {
    const route = world.routes[path]
    if (route === FAIL || route === undefined) return Promise.reject(new Error(`offline: ${path}`))
    return Promise.resolve(route)
  })
  world.api.put.mockResolvedValue({ success: true })
  world.api.post.mockResolvedValue({ data: {} })
  world.api.delete.mockResolvedValue({ data: {} })
  vi.spyOn(console, 'error').mockImplementation(() => {})
})
afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  vi.restoreAllMocks()
})

describe('CapabilitiesTab, plugins', () => {
  it('shows each row as the popup did, with the estimate of the ones that are on', async () => {
    await renderTab()
    expect(screen.getByRole('switch', { name: 'Invoice reader' })).toHaveAttribute('aria-checked', 'true')
    expect(screen.getByRole('switch', { name: 'Converter' })).toHaveAttribute('aria-checked', 'false')
    expect(within(row('Invoice reader')).getByText('Verified')).toBeInTheDocument()
    expect(within(row('Invoice reader')).getByText('3 skills · 2 commands · ~1,200 tokens')).toBeInTheDocument()
    expect(screen.getAllByTestId('capability-estimate')[0]).toHaveTextContent('~1,200 tokens1 assigned')
  })

  it('saves a switch at once with the full id list and says Saved beside it', async () => {
    await renderTab()
    await press('Converter')
    expect(world.api.put).toHaveBeenCalledWith('/api/agents/12/plugins', { plugin_ids: ['a1', 'b2'] })
    expect(screen.getByRole('switch', { name: 'Converter' })).toHaveAttribute('aria-checked', 'true')
    expect(within(row('Converter')).getByText('Saved')).toBeInTheDocument()
    expect(within(row('Invoice reader')).queryByText('Saved')).toBeNull()
    expect(world.refetch).toHaveBeenCalled()
    const skillReads = world.api.get.mock.calls.filter(([path]) => path === '/api/agents/12/skills')
    expect(skillReads).toHaveLength(2)
  })

  it('puts the switch back and says so when the save fails', async () => {
    world.api.put.mockRejectedValue(new Error('down'))
    await renderTab()
    await press('Invoice reader')
    expect(world.api.put).toHaveBeenCalledWith('/api/agents/12/plugins', { plugin_ids: [] })
    expect(screen.getByRole('switch', { name: 'Invoice reader' })).toHaveAttribute('aria-checked', 'true')
    expect(within(row('Invoice reader')).getByText(NOT_SAVED)).toBeInTheDocument()
    expect(world.refetch).not.toHaveBeenCalled()
  })

  it('links to the Skills page at its own address, not an old ?tab= link (PRD-291 §4.10)', async () => {
    await renderTab()
    expect(screen.getByRole('link', { name: 'Skills' })).toHaveAttribute('href', '/agents/skills')
  })

  it('shows the empty state with a link to the Marketplace', async () => {
    answer({ '/api/workspaces/ws-1/plugins': { items: [] } })
    await renderTab()
    expect(screen.getByText(EMPTY_PLUGINS_TITLE)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Browse Marketplace' })).toHaveAttribute('href', '/marketplace')
  })

  it('says the list did not load, never that it is empty, and reads again on Retry', async () => {
    answer({ '/api/agents/12/plugins': FAIL })
    await renderTab()
    expect(screen.getByText(PLUGINS_FAILED)).toBeInTheDocument()
    expect(screen.queryByText(EMPTY_PLUGINS_TITLE)).toBeNull()
    answer()
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Retry' })) })
    expect(screen.getByRole('switch', { name: 'Converter' })).toBeInTheDocument()
  })
})

describe('CapabilitiesTab, skills', () => {
  it('adds a skill with POST and its id', async () => {
    await renderTab()
    await press('Brand voice')
    expect(world.api.post).toHaveBeenCalledWith('/api/agents/12/skills', [8])
    expect(screen.getByRole('switch', { name: 'Brand voice' })).toHaveAttribute('aria-checked', 'true')
    expect(within(row('Brand voice')).getByText('Saved')).toBeInTheDocument()
  })

  it('removes a skill with DELETE on its id', async () => {
    await renderTab()
    await press('Approval policy')
    expect(world.api.delete).toHaveBeenCalledWith('/api/agents/12/skills/7')
    expect(screen.getByRole('switch', { name: 'Approval policy' })).toHaveAttribute('aria-checked', 'false')
  })

  it('keeps a skill switch while the read after a plugin save is on its way, and reads again once the skill saved', async () => {
    await renderTab()
    const staleSkills = deferred()
    world.routes['/api/agents/12/skills'] = staleSkills.promise
    await press('Converter')
    const skillSave = deferred()
    world.api.post.mockReturnValue(skillSave.promise)
    await press('Brand voice')
    expect(screen.getByRole('switch', { name: 'Brand voice' })).toHaveAttribute('aria-checked', 'true')

    await act(async () => { staleSkills.resolve({ data: [{ id: 7, name: 'Approval policy' }] }) })
    expect(screen.getByRole('switch', { name: 'Brand voice' })).toHaveAttribute('aria-checked', 'true')

    world.routes['/api/agents/12/skills'] = { data: [{ id: 7, name: 'Approval policy' }, { id: 8, name: 'Brand voice' }] }
    await act(async () => { skillSave.resolve({ data: {} }) })
    const skillReads = () => world.api.get.mock.calls.filter(([path]) => path === '/api/agents/12/skills').length
    await waitFor(() => expect(skillReads()).toBe(3))
    expect(screen.getByRole('switch', { name: 'Brand voice' })).toHaveAttribute('aria-checked', 'true')
  })

  it('puts a skill switch back when the save fails', async () => {
    world.api.post.mockRejectedValue(new Error('down'))
    await renderTab()
    await press('Brand voice')
    expect(screen.getByRole('switch', { name: 'Brand voice' })).toHaveAttribute('aria-checked', 'false')
    expect(within(row('Brand voice')).getByText(NOT_SAVED)).toBeInTheDocument()
  })
})

describe('CapabilitiesTab, for a viewer', () => {
  it('reads On or Off as words and has no switch', async () => {
    world.canEdit = false
    await renderTab()
    expect(screen.queryByRole('switch')).toBeNull()
    expect(within(row('Invoice reader')).getByTestId('capability-word')).toHaveTextContent('On')
    expect(within(row('Converter')).getByTestId('capability-word')).toHaveTextContent('Off')
    expect(within(row('Brand voice')).getByTestId('capability-word')).toHaveTextContent('Off')
    expect(world.api.put).not.toHaveBeenCalled()
  })
})
