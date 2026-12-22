/**
 * The Capabilities tab's tests' stand-in: the routes the tab reads and saves through, the page's draft around the
 * tab with a readout of it, and the presses a person makes. The mocks themselves are in each test file (vitest
 * hoists them), on the `world` it makes with `makeWorld`.
 */
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { expect, vi } from 'vitest'

import { useDraft } from '@/components/shared/page/draft/draft-registry'
import { AgentDraftProvider } from '../../../agent-draft'
import CapabilitiesTab from '../../capabilities-tab'

export interface World {
  canEdit: boolean
  refetch: ReturnType<typeof vi.fn>
  routes: Record<string, unknown>
  api: Record<'get' | 'put' | 'post' | 'delete', ReturnType<typeof vi.fn>>
}

/** A route that answers with an error. */
export const FAIL = Symbol('fail')

export const PLUGINS = {
  items: [
    { plugin_id: 'a1', name: 'Invoice reader', version: '1.2', description: 'Reads invoices.', security_status: 'safe',
      skills_count: 3, commands_count: 2, token_estimate: 1200 },
    { plugin_id: 'b2', name: 'Converter', version: '0.9', token_estimate: 400 },
  ],
}
export const SKILLS = {
  items: [
    { skill_id: 7, name: 'Approval policy', estimated_tokens: 300 },
    { skill_id: 8, name: 'Brand voice', estimated_tokens: 50 },
    { skill_id: 9, name: 'Tax rules', estimated_tokens: 20 },
  ],
}

export const AGENT_SKILLS_PATH = '/api/agents/12/skills'

/** What the server answers: one plugin and one skill on, unless a test says otherwise. */
export function answer(world: World, overrides: Record<string, unknown> = {}): void {
  world.routes = {
    '/api/workspaces/ws-1/plugins': PLUGINS,
    '/api/agents/12/plugins': { items: [{ plugin_id: 'a1' }] },
    '/api/workspaces/ws-1/skills': SKILLS,
    [AGENT_SKILLS_PATH]: { data: [{ id: 7, name: 'Approval policy' }] },
    ...overrides,
  }
}

export function resetWorld(world: World): void {
  window.localStorage.clear()
  world.canEdit = true
  answer(world)
  world.api.get.mockImplementation((path: string) => {
    const route = world.routes[path]
    if (route === FAIL || route === undefined) return Promise.reject(new Error(`offline: ${path}`))
    return Promise.resolve(route)
  })
  world.api.put.mockResolvedValue({ success: true })
  world.api.post.mockResolvedValue({ data: {} })
  world.api.delete.mockResolvedValue({ data: {} })
  vi.spyOn(console, 'error').mockImplementation(() => {})
}

function Readout() {
  const draft = useDraft()
  return (
    <div>
      <span data-testid="dirty">{String(draft.dirty)}</span>
      <span data-testid="tabs">{draft.dirtyAreas.join(',')}</span>
      <span data-testid="saving">{String(draft.saving)}</span>
      <span data-testid="failure">{draft.failure ?? ''}</span>
      <button type="button" onClick={() => { void draft.saveAll() }}>save all</button>
      <button type="button" onClick={draft.discardAll}>discard all</button>
    </div>
  )
}

export async function renderTab() {
  const view = render(<AgentDraftProvider><CapabilitiesTab /><Readout /></AgentDraftProvider>)
  await act(async () => {})
  return view
}

/** The page's Save, waited for until every part is done. */
export async function saveAll(): Promise<void> {
  await act(async () => { fireEvent.click(screen.getByText('save all')) })
  await waitFor(() => expect(screen.getByTestId('saving')).toHaveTextContent('false'))
}

export function discardAll(): void {
  fireEvent.click(screen.getByText('discard all'))
}

export function openAll(): void {
  fireEvent.click(screen.getByRole('button', { name: 'Open all' }))
}

export function row(name: string): HTMLElement {
  return screen.getByText(name).closest('li') as HTMLElement
}

export function switchOf(name: string): HTMLElement {
  return screen.getByRole('switch', { name })
}

export function press(name: string): void {
  fireEvent.click(switchOf(name))
}

export function isUnsaved(name: string): boolean {
  return within(row(name)).queryByTestId('unsaved-chip') !== null
}
