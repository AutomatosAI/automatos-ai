/**
 * PRD-315 8.5, 8.4 — taking a plugin or a skill out of the workspace, and an admin's delete of a listed agent, ask in
 * the page and name the thing. Nothing is sent before the answer, and a refusal is said and keeps the question open.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), delete: vi.fn(), listPlugins: vi.fn() }))
const toast = vi.hoisted(() => Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn(), info: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast }))
vi.mock('@/contexts/role-context', () => ({ useSystemRole: () => ({ isAdmin: false }) }))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: {} }) }))
vi.mock('@/hooks/use-view-mode', () => ({ useViewMode: () => ['list', vi.fn()] }))
vi.mock('../github-import-modal', () => ({ GitHubImportModal: () => null }))
vi.mock('../cloud/cloud-item-badges', () => ({ CloudItemBadges: () => null }))

import { AgentGridCard, useAgentAdminActions } from '../marketplace-agent-cards'
import type { MarketplaceAgent } from '../marketplace-agent-cards'
import { MarketplacePluginsTab } from '../marketplace-plugins-tab'
import { MarketplaceSkillsTab } from '../marketplace-skills-tab'

const PLUGIN = {
  id: 'p-1', slug: 'code-review', name: 'Code review', version: '1.0.0', description: null, category_id: null, category_name: null,
  tags: [], skills_count: 0, commands_count: 0, agents_count: 0, hooks_count: 0, token_estimate: 0, enable_count: 3, is_featured: false,
  is_active: true, security_status: 'safe', approval_status: 'approved', original_author: null, license: null, created_at: null,
}
const SKILL = {
  skill_id: 3, name: 'Invoices', description: null, category: null, skill_version: null, tags: null, estimated_tokens: 0,
  skill_source: null, enabled_at: null,
}
const AGENT: MarketplaceAgent = {
  id: 7, name: 'Research Assistant', description: 'Finds sources.', creator_name: null, category: 'research', install_count: 0,
  is_approved: true, metadata: {},
}

/** The answer to each read, by the end of its address. */
const READS: Record<string, unknown> = {
  '/categories': [],
  '/api/workspaces/ws-1/plugins': { items: [{ plugin_id: 'p-1' }] },
  '/api/marketplace/plugins/p-1': PLUGIN,
  '/skills/available': { items: [] },
  '/api/workspaces/ws-1/skills': { items: [SKILL] },
}

function renderIt(ui: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>)
}

const question = () => screen.findByRole('alertdialog')
const answer = async (name: string) => fireEvent.click(within(await question()).getByRole('button', { name }))

beforeEach(() => {
  for (const call of Object.values(api)) call.mockReset()
  toast.mockReset()
  toast.success.mockReset()
  toast.error.mockReset()
  localStorage.clear()
  api.get.mockImplementation(async (url: string) => READS[Object.keys(READS).find((end) => url.endsWith(end)) ?? ''] ?? { items: [] })
  api.listPlugins.mockResolvedValue({ items: [PLUGIN], total: 1, page: 1, limit: 100 })
  vi.spyOn(console, 'warn').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('a plugin', () => {
  async function askToRemove() {
    renderIt(<MarketplacePluginsTab searchQuery="" workspaceId="ws-1" />)
    expect(await screen.findByText('1 Added')).toBeInTheDocument()
    fireEvent.click(screen.getByText('Code review'))
    fireEvent.click(await screen.findByRole('button', { name: 'Remove from Workspace' }))
  }

  it('is removed only after the question that names it', async () => {
    api.delete.mockResolvedValue({ success: true })
    await askToRemove()
    expect(await question()).toHaveTextContent('Remove Code review from this workspace?')
    expect(await question()).toHaveTextContent('Every agent here that uses the plugin Code review loses it.')
    expect(api.delete).not.toHaveBeenCalled()

    await answer('Remove')
    await waitFor(() => expect(api.delete).toHaveBeenCalledWith('/api/workspaces/ws-1/plugins/p-1'))
    expect(await screen.findByText('0 Added')).toBeInTheDocument()
    expect(toast).toHaveBeenCalledWith('Plugin removed', { description: 'Code review is no longer in your workspace.' })
    expect(screen.queryByRole('alertdialog')).toBeNull()
  })

  it('stays when the question is cancelled', async () => {
    await askToRemove()
    await answer('Cancel')
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(api.delete).not.toHaveBeenCalled()
  })

  it('a refusal is said, and the question stays to try again', async () => {
    api.delete.mockRejectedValue(new Error('Only a workspace admin can do this.'))
    await askToRemove()
    await answer('Remove')
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('The plugin was not removed', { description: 'Only a workspace admin can do this.' }))
    expect(await question()).toBeInTheDocument()
    expect(screen.getByText('1 Added')).toBeInTheDocument()
  })
})

describe('a skill', () => {
  async function askToRemove() {
    renderIt(<MarketplaceSkillsTab searchQuery="" workspaceId="ws-1" />)
    fireEvent.click(await screen.findByRole('button', { name: 'Remove Invoices' }))
  }

  it('is removed only after the question that names it', async () => {
    api.delete.mockResolvedValue({ skill_id: 3 })
    await askToRemove()
    expect(await question()).toHaveTextContent('Remove Invoices from this workspace?')
    expect(api.delete).not.toHaveBeenCalled()

    await answer('Remove')
    await waitFor(() => expect(api.delete).toHaveBeenCalledWith('/api/workspaces/ws-1/skills/3'))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(toast.success).toHaveBeenCalledWith('Skill removed', { description: 'Invoices is no longer in your workspace.' })
  })

  it('a refusal is said, and the question stays to try again', async () => {
    api.delete.mockRejectedValue(new Error('network'))
    await askToRemove()
    await answer('Remove')
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('The skill was not removed', { description: 'network' }))
    expect(await question()).toBeInTheDocument()
  })
})

describe('an admin deletes a listed agent', () => {
  const onOpen = vi.fn()
  const onChanged = vi.fn()

  function AdminCard() {
    const admin = useAgentAdminActions(onChanged)
    return (
      <AgentGridCard agent={AGENT} iconMappings={{}} isAdmin admin={admin} onOpen={onOpen}
        installState={{ installingId: null, installedIds: new Set(), install: vi.fn() }} />
    )
  }

  async function askToDelete() {
    renderIt(<AdminCard />)
    fireEvent.keyDown(screen.getByRole('button', { name: 'Agent actions' }), { key: 'Enter' })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Delete' }))
  }

  beforeEach(() => {
    onOpen.mockReset()
    onChanged.mockReset()
  })

  it('asks by name, and answering does not open the card behind it', async () => {
    api.delete.mockResolvedValue({ success: true })
    await askToDelete()
    expect(await question()).toHaveTextContent('Delete Research Assistant from the Marketplace?')
    expect(await question()).toHaveTextContent('cannot be undone')
    expect(api.delete).not.toHaveBeenCalled()

    await answer('Delete')
    await waitFor(() => expect(api.delete).toHaveBeenCalledWith('/api/marketplace/items/7?type=agent'))
    await waitFor(() => expect(onChanged).toHaveBeenCalledTimes(1))
    expect(onOpen).not.toHaveBeenCalled()
  })

  it('a refusal is said, and the question stays to try again', async () => {
    api.delete.mockRejectedValue(new Error('network'))
    await askToDelete()
    await answer('Delete')
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('The agent was not deleted', { description: 'network' }))
    expect(await question()).toBeInTheDocument()
    expect(onChanged).not.toHaveBeenCalled()
  })
})
