/**
 * The Marketplace's Skills tab: the workspace's own skills have no Remove here, the cards stay on screen while the
 * lists are read again after a change, and a list that did not load says so instead of reading as empty.
 */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), delete: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn(), info: vi.fn() }) }))
vi.mock('@/contexts/role-context', () => ({ useSystemRole: () => ({ isAdmin: true }) }))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: {} }) }))
vi.mock('@/hooks/use-view-mode', () => ({ useViewMode: () => ['list', vi.fn()] }))
vi.mock('../github-import-modal', () => ({ GitHubImportModal: () => null }))

import { MarketplaceSkillsTab } from '../marketplace-skills-tab'

const AVAILABLE = '/api/workspaces/ws-1/skills/available'
const ENABLED = '/api/workspaces/ws-1/skills'
const FIELDS = { description: null, category: null, skill_version: null, tags: null, estimated_tokens: 0, skill_source: null }
const toAdd = (id: number, name: string) => ({ ...FIELDS, id, name, is_enabled: false })
const added = (id: number, name: string, origin: string) => ({ ...FIELDS, skill_id: id, name, enabled_at: null, origin })

/** What each read answers: its items, or the error it fails with. */
let reads: Record<string, unknown[] | Error>

async function readOf(path: string) {
  const answer = reads[path]
  if (answer instanceof Error) throw answer
  return { items: answer }
}

const open = () => render(<MarketplaceSkillsTab searchQuery="" workspaceId="ws-1" />)

beforeEach(() => {
  for (const call of Object.values(api)) call.mockReset()
  reads = { [AVAILABLE]: [toAdd(1, 'PDF')], [ENABLED]: [added(3, 'Invoices', 'marketplace'), added(4, 'House style', 'workspace')] }
  api.get.mockImplementation(readOf)
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the skills in the workspace', () => {
  it('offers Remove for a Marketplace skill, and none for the workspace’s own', async () => {
    open()
    expect(await screen.findByRole('button', { name: 'Remove Invoices' })).toBeInTheDocument()
    expect(screen.getByText('House style')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Remove House style' })).toBeNull()
  })
})

describe('adding a skill', () => {
  it('keeps the cards on screen while the lists are read again', async () => {
    api.post.mockResolvedValue({ success: true })
    open()
    const add = await screen.findByRole('button', { name: 'Add PDF' })
    let answer: (value: unknown) => void = () => undefined
    api.get.mockImplementation((path: string) => (path === AVAILABLE ? new Promise((resolve) => { answer = resolve }) : readOf(path)))
    fireEvent.click(add)
    await waitFor(() => expect(api.get.mock.calls.filter(([path]) => path === AVAILABLE)).toHaveLength(2))
    expect(screen.getByText('PDF')).toBeInTheDocument()
    expect(screen.getByText('Skills Library')).toBeInTheDocument()
    await act(async () => { answer({ items: [] }) })
    await waitFor(() => expect(screen.queryByText('PDF')).toBeNull())
  })
})

describe('a list that did not load', () => {
  it('says so instead of an empty Marketplace, offers no import, and tries both lists again', async () => {
    reads = { [AVAILABLE]: new Error('Internal server error'), [ENABLED]: new Error('Internal server error') }
    open()
    expect(await screen.findByText('The skills did not load')).toBeInTheDocument()
    expect(screen.queryByText('No skills found')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Import the baseline skills' })).toBeNull()
    expect(screen.queryByText('0 Available')).toBeNull()
    expect(screen.queryByText('0 Added')).toBeNull()

    reads = { [AVAILABLE]: [toAdd(1, 'PDF')], [ENABLED]: [added(3, 'Invoices', 'marketplace')] }
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByText('PDF')).toBeInTheDocument()
    expect(await screen.findByText('Invoices')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('says the workspace’s own list did not load, beside the skills to add', async () => {
    reads = { ...reads, [ENABLED]: new Error('timeout') }
    open()
    expect(await screen.findByText('PDF')).toBeInTheDocument()
    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent('The skills in your workspace did not load')
    reads = { ...reads, [ENABLED]: [added(3, 'Invoices', 'marketplace')] }
    fireEvent.click(within(alert).getByRole('button', { name: 'Try again' }))
    expect(await screen.findByText('Invoices')).toBeInTheDocument()
  })
})
