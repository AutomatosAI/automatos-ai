/**
 * PRD-315 7.5 — the Capabilities tab's switches wait for the page's one Save. A press calls no route: the switch
 * shows its new state, the row, its list and its closed card say "Unsaved", and the tab is marked. Save sends every
 * change through the routes the switches always used, the plugins first; Discard puts them back; a failure names the
 * list that was not saved and keeps the presses.
 */
import type { ReactNode } from 'react'
import { cleanup, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({
  canEdit: true,
  refetch: vi.fn(),
  routes: {} as Record<string, unknown>,
  api: { get: vi.fn(), put: vi.fn(), post: vi.fn(), delete: vi.fn() },
}))

vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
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

import {
  AGENT_SKILLS_PATH, FAIL, answer, discardAll, isUnsaved, openAll, press, renderTab, resetWorld, saveAll, switchOf,
} from './capabilities-stand-in'

const refusal = (message: string) => Object.assign(new Error(message), { status: 404 })
const nothingSent = () => {
  expect(world.api.put).not.toHaveBeenCalled()
  expect(world.api.post).not.toHaveBeenCalled()
  expect(world.api.delete).not.toHaveBeenCalled()
}
const agentSkillReads = () => world.api.get.mock.calls.filter(([path]) => path === AGENT_SKILLS_PATH).length

beforeEach(() => resetWorld(world))
afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  vi.restoreAllMocks()
})

describe('a press waits for Save', () => {
  it('shows the new state at once, says Unsaved, marks the tab, and sends nothing', async () => {
    await renderTab()
    openAll()
    press('Converter')
    press('Approval policy')
    expect(switchOf('Converter')).toHaveAttribute('aria-checked', 'true')
    expect(switchOf('Approval policy')).toHaveAttribute('aria-checked', 'false')
    expect(isUnsaved('Converter')).toBe(true)
    expect(isUnsaved('Invoice reader')).toBe(false)
    expect(isUnsaved('Approval policy')).toBe(true)
    expect(within(screen.getByTestId('other-capabilities').querySelector('h2') as HTMLElement).getByText('Unsaved')).toBeInTheDocument()
    expect(within(screen.getByTestId('other-skills').querySelector('h2') as HTMLElement).queryByText('Unsaved')).toBeNull()
    expect(screen.getByTestId('tabs')).toHaveTextContent('capabilities')
    nothingSent()
  })

  it('has nothing to save once the same switch is pressed back', async () => {
    await renderTab()
    press('Invoice reader')
    expect(screen.getByTestId('dirty')).toHaveTextContent('true')
    press('Invoice reader')
    expect(screen.getByTestId('dirty')).toHaveTextContent('false')
    expect(screen.queryByTestId('unsaved-chip')).toBeNull()
  })

  it('puts every switch back on Discard', async () => {
    await renderTab()
    openAll()
    press('Converter')
    press('Brand voice')
    discardAll()
    expect(switchOf('Converter')).toHaveAttribute('aria-checked', 'false')
    expect(switchOf('Brand voice')).toHaveAttribute('aria-checked', 'false')
    expect(screen.getByTestId('dirty')).toHaveTextContent('false')
    await saveAll()
    nothingSent()
  })
})

describe('Save sends every change', () => {
  it('sends the plugins as the full id list, the ones that were on first, then reads the skills again', async () => {
    await renderTab()
    openAll()
    press('Invoice reader')
    press('Invoice reader')
    press('Converter')
    await saveAll()
    expect(world.api.put).toHaveBeenCalledTimes(1)
    expect(world.api.put).toHaveBeenCalledWith('/api/agents/12/plugins', { plugin_ids: ['a1', 'b2'] })
    expect(agentSkillReads()).toBe(2)
    expect(world.refetch).toHaveBeenCalled()
    expect(screen.getByTestId('dirty')).toHaveTextContent('false')
    expect(screen.queryByTestId('unsaved-chip')).toBeNull()
    expect(switchOf('Converter')).toHaveAttribute('aria-checked', 'true')
  })

  it('sends the skills switched on in one POST and each one switched off with its DELETE', async () => {
    await renderTab()
    openAll()
    press('Brand voice')
    press('Tax rules')
    press('Approval policy')
    await saveAll()
    expect(world.api.post).toHaveBeenCalledTimes(1)
    expect(world.api.post).toHaveBeenCalledWith(AGENT_SKILLS_PATH, [8, 9])
    expect(world.api.delete).toHaveBeenCalledTimes(1)
    expect(world.api.delete).toHaveBeenCalledWith(`${AGENT_SKILLS_PATH}/7`)
    expect(world.api.put).not.toHaveBeenCalled()
    expect(world.refetch).toHaveBeenCalled()
    expect(screen.getByTestId('dirty')).toHaveTextContent('false')
  })

  it('saves the plugins first, and the skills from what the server has after it', async () => {
    await renderTab()
    openAll()
    press('Converter')
    press('Brand voice')
    press('Approval policy')
    // Turning the plugin on attaches its skills on the server: Brand voice, which the person switched on too.
    world.api.put.mockImplementation(async () => {
      world.routes[AGENT_SKILLS_PATH] = { data: [{ id: 7 }, { id: 8 }, { id: 9 }] }
      return { success: true }
    })
    await saveAll()
    expect(world.api.post).not.toHaveBeenCalled()
    expect(world.api.delete).toHaveBeenCalledWith(`${AGENT_SKILLS_PATH}/7`)
    expect(world.api.put.mock.invocationCallOrder[0]).toBeLessThan(world.api.delete.mock.invocationCallOrder[0])
    expect(switchOf('Approval policy')).toHaveAttribute('aria-checked', 'false')
    expect(switchOf('Tax rules')).toHaveAttribute('aria-checked', 'true')
    expect(screen.getByTestId('dirty')).toHaveTextContent('false')
  })

  it('counts the plugins as saved when only the read after them fails', async () => {
    await renderTab()
    openAll()
    world.routes[AGENT_SKILLS_PATH] = FAIL
    press('Converter')
    await saveAll()
    expect(screen.getByTestId('failure')).toBeEmptyDOMElement()
    expect(screen.getByTestId('dirty')).toHaveTextContent('false')
    expect(switchOf('Approval policy')).toHaveAttribute('aria-checked', 'true')
  })
})

describe('a failed Save', () => {
  it('names the list that was not saved, saves the other, and keeps the press', async () => {
    world.api.put.mockRejectedValue(new Error('down'))
    await renderTab()
    openAll()
    press('Converter')
    press('Brand voice')
    await saveAll()
    expect(screen.getByTestId('failure')).toHaveTextContent(/^The plugin list was not saved\./)
    expect(screen.getByTestId('failure')).not.toHaveTextContent('The skill list was not saved')
    expect(world.api.post).toHaveBeenCalledWith(AGENT_SKILLS_PATH, [8])
    expect(switchOf('Converter')).toHaveAttribute('aria-checked', 'true')
    expect(isUnsaved('Converter')).toBe(true)
    expect(isUnsaved('Brand voice')).toBe(false)
    expect(screen.getByTestId('dirty')).toHaveTextContent('true')
  })

  it('keeps only the skills that failed, and the next Save sends only those', async () => {
    world.api.delete.mockRejectedValueOnce(refusal('Skill not found'))
    await renderTab()
    openAll()
    press('Brand voice')
    press('Approval policy')
    await saveAll()
    expect(screen.getByTestId('failure')).toHaveTextContent('The skill list was not saved: Skill not found')
    expect(isUnsaved('Brand voice')).toBe(false)
    expect(isUnsaved('Approval policy')).toBe(true)
    expect(switchOf('Approval policy')).toHaveAttribute('aria-checked', 'false')
    await saveAll()
    expect(world.api.post).toHaveBeenCalledTimes(1)
    expect(world.api.delete).toHaveBeenCalledTimes(2)
    expect(screen.getByTestId('dirty')).toHaveTextContent('false')
  })
})

describe('for a viewer', () => {
  it('reads On or Off as words, has no switch, and is not told about Save', async () => {
    world.canEdit = false
    answer(world)
    await renderTab()
    openAll()
    // The only switch a viewer has is the filter's own "On only" (view state, saves nothing).
    expect(screen.getAllByRole('switch').map((item) => item.getAttribute('id'))).toEqual(['agent-skills-on-only'])
    const word = (name: string) => within(screen.getByText(name).closest('li') as HTMLElement).getByTestId('capability-word')
    expect(word('Invoice reader')).toHaveTextContent('On')
    expect(word('Converter')).toHaveTextContent('Off')
    expect(word('Brand voice')).toHaveTextContent('Off')
    expect(screen.queryByText(/when you press Save/)).toBeNull()
  })
})
