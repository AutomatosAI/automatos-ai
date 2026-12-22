/**
 * PRD-315 3.8, 6.2, 2.35 — the Marketplace's lists open with their first cards, say how much of the list that is, and
 * bring more on asking. The Skills tab is searched from the page's one search box.
 * PRD-315 4.6, 4.7: a search filters everything a tab shows, and Plugins has no title or featured row of its own.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), delete: vi.fn(), getMarketplaceItems: vi.fn(), listPlugins: vi.fn() }))
const toastError = vi.hoisted(() => vi.fn())
const role = vi.hoisted(() => ({ isAdmin: false }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: toastError, info: vi.fn() }) }))
vi.mock('@/contexts/role-context', () => ({ useSystemRole: () => role }))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: {} }) }))
vi.mock('@/hooks/use-view-mode', () => ({ useViewMode: () => ['list', vi.fn()] }))
vi.mock('@/hooks/use-playbook-api', () => ({ useInstallPlaybookFromMarketplace: () => ({ mutateAsync: vi.fn() }) }))
vi.mock('@/components/workflows/view-playbook-modal', () => ({ ViewPlaybookModal: () => null }))
vi.mock('../marketplace-item-modal', () => ({ MarketplaceItemModal: () => null }))
vi.mock('../marketplace-plugin-detail-modal', () => ({ MarketplacePluginDetailModal: () => null }))
vi.mock('../github-import-modal', () => ({ GitHubImportModal: () => null }))
vi.mock('../cloud/cloud-item-badges', () => ({ CloudItemBadges: () => null }))

import { MarketplaceAgentsTab } from '../marketplace-agents-tab'
import { MarketplacePlaybooksTab } from '../marketplace-playbooks-tab'
import { MarketplacePluginsTab } from '../marketplace-plugins-tab'
import { MarketplaceSkillsTab } from '../marketplace-skills-tab'
import { NO_ITEM_MATCHES, NO_ITEMS } from '../public/copy'

const items = (count: number, category = 'custom') => Array.from({ length: count }, (_, index) => ({
  id: index + 1, name: `Item ${index + 1}`, description: '', creator_name: null, category, install_count: 0, metadata: {}, steps: [],
}))
const plugin = (number: number, more: Record<string, unknown> = {}) => ({
  id: `p-${number}`, slug: `plugin-${number}`, name: `Plugin ${number}`, version: '1.0.0', description: null, category_id: null,
  category_name: null, tags: [], skills_count: 0, commands_count: 0, agents_count: 0, hooks_count: 0, token_estimate: 0,
  enable_count: 0, is_featured: false, security_status: null, approval_status: null, original_author: null, license: null,
  created_at: null, ...more,
})
const cards = (name: RegExp) => screen.queryAllByText(name).length
const showMore = () => act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Show more' })) })

function renderTab(tab: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } }, logger: { log: vi.fn(), warn: vi.fn(), error: vi.fn() } })
  const ui = (content: ReactNode) => <QueryClientProvider client={client}>{content}</QueryClientProvider>
  const view = render(ui(tab))
  return { rerenderTab: (next: ReactNode) => view.rerender(ui(next)) }
}

/** The server's own count of the items a list holds in all. */
function serverCounts(total: number) {
  const before = api.get.getMockImplementation()
  api.get.mockImplementation(async (url: string) => (url.startsWith('/api/marketplace/items/count?') ? { total, installs: 0 } : before?.(url)))
}

/** The server's list of items, paged by offset as its route pages. */
function serverLists(all: ReturnType<typeof items>, counted = true) {
  if (counted) serverCounts(all.length)
  api.getMarketplaceItems.mockImplementation(async ({ limit, offset }: { limit: number; offset: number }) => all.slice(offset, offset + limit))
}

/** What the other reads answer, by the end of their address: nothing, unless a test says so. */
function serverReads(answers: Record<string, unknown>) {
  const known: Record<string, unknown> = { '/categories': [], ...answers }
  api.get.mockImplementation(async (url: string) => {
    const end = Object.keys(known).find((part) => url.endsWith(part))
    return end === undefined ? { items: [] } : known[end]
  })
}

beforeEach(() => {
  for (const call of Object.values(api)) call.mockReset()
  toastError.mockReset()
  role.isAdmin = false
  localStorage.clear()
  serverReads({})
})
afterEach(cleanup)

describe('Playbooks', () => {
  it('shows the first page, how many that is, then the next page from the server', async () => {
    serverLists(items(53))
    renderTab(<MarketplacePlaybooksTab searchQuery="" />)
    await waitFor(() => expect(cards(/^Item \d+$/)).toBe(50))
    expect(await screen.findByText('Showing 50 of 53')).toBeInTheDocument()
    await showMore()
    await waitFor(() => expect(cards(/^Item \d+$/)).toBe(53))
    expect(api.getMarketplaceItems).toHaveBeenLastCalledWith(expect.objectContaining({ limit: 50, offset: 50 }))
    expect(screen.queryByRole('button', { name: 'Show more' })).toBeNull()
  })
})

describe('agents (PRD-315 6.2)', () => {
  const agents = () => cards(/^Item \d+$/)

  it('opens with twenty-four, says how many there are, and shows twenty-four more until the server has no more', async () => {
    serverLists(items(103))
    renderTab(<MarketplaceAgentsTab searchQuery="" />)
    await waitFor(() => expect(agents()).toBe(24))
    expect(await screen.findByText('Showing 24 of 103')).toBeInTheDocument()
    for (const shown of [48, 72, 96]) {
      await showMore()
      expect(agents()).toBe(shown)
    }
    expect(api.getMarketplaceItems).toHaveBeenCalledTimes(1)
    await showMore()
    await waitFor(() => expect(agents()).toBe(103))
    expect(api.getMarketplaceItems).toHaveBeenLastCalledWith(expect.objectContaining({ limit: 100, offset: 100 }))
    expect(screen.queryByRole('button', { name: 'Show more' })).toBeNull()
  })

  it('says how many it shows when the total could not be read', async () => {
    serverLists(items(120), false)
    api.get.mockRejectedValue(new Error('network'))
    renderTab(<MarketplaceAgentsTab searchQuery="" />)
    expect(await screen.findByText('Showing the first 24')).toBeInTheDocument()
  })

  it('a list that is all on screen has no foot', async () => {
    serverLists(items(3))
    renderTab(<MarketplaceAgentsTab searchQuery="" />)
    await waitFor(() => expect(agents()).toBe(3))
    expect(screen.queryByRole('button', { name: 'Show more' })).toBeNull()
  })

  it('searches on the server, so it finds an agent not drawn yet', async () => {
    serverLists(items(103))
    const { rerenderTab } = renderTab(<MarketplaceAgentsTab searchQuery="" />)
    await waitFor(() => expect(agents()).toBe(24))
    expect(screen.queryByText('Item 90')).toBeNull()
    api.getMarketplaceItems.mockImplementation(async ({ search }: { search?: string }) => items(103).filter((item) => item.name.includes(search ?? '')))
    rerenderTab(<MarketplaceAgentsTab searchQuery="Item 90" />)
    expect(await screen.findByText('Item 90')).toBeInTheDocument()
    expect(agents()).toBe(1)
    expect(api.getMarketplaceItems).toHaveBeenLastCalledWith(expect.objectContaining({ search: 'Item 90' }))
  })

  it('a category is looked for among all the agents loaded, not the ones drawn', async () => {
    const all = items(60).map((item) => (item.id > 30 ? { ...item, category: 'legal' } : item))
    serverLists(all)
    renderTab(<MarketplaceAgentsTab searchQuery="" />)
    await waitFor(() => expect(agents()).toBe(24))
    fireEvent.click(screen.getByRole('button', { name: 'Legal' }))
    expect(agents()).toBe(24)
    expect(screen.getByText('Item 31')).toBeInTheDocument()
    expect(screen.getByText('Showing 24 of 30')).toBeInTheDocument()
    await showMore()
    expect(agents()).toBe(30)
    expect(screen.queryByRole('button', { name: 'Show more' })).toBeNull()
  })

  it('says how many a category looked through while the server holds more', async () => {
    serverLists(items(120))
    renderTab(<MarketplaceAgentsTab searchQuery="" />)
    await waitFor(() => expect(agents()).toBe(24))
    fireEvent.click(screen.getByRole('button', { name: 'Legal' }))
    expect(agents()).toBe(0)
    expect(await screen.findByText('Looked through 100 of 120 so far')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Show more' })).toBeInTheDocument()
  })

  it('says so when the next page cannot be read, and keeps the cards', async () => {
    serverLists(items(120))
    renderTab(<MarketplaceAgentsTab searchQuery="" />)
    await waitFor(() => expect(agents()).toBe(24))
    for (let press = 0; press < 3; press += 1) await showMore()
    api.getMarketplaceItems.mockRejectedValue(new Error('network'))
    await showMore()
    await waitFor(() => expect(toastError).toHaveBeenCalledWith('Could not load more from the Marketplace'))
    expect(agents()).toBe(100)
  })

  it('a failed read says so and can be tried again, and does not say there are none', async () => {
    api.getMarketplaceItems.mockRejectedValue(new Error('network'))
    renderTab(<MarketplaceAgentsTab searchQuery="" />)
    expect(await screen.findByText('The agents did not load')).toBeInTheDocument()
    expect(screen.queryByText(/No agents found/)).toBeNull()
    serverLists(items(2))
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    await waitFor(() => expect(agents()).toBe(2))
  })
})

describe('a search that finds nothing (PRD-315 4.6)', () => {
  it('says so in Playbooks, and not that there are none', async () => {
    serverLists([])
    const { rerenderTab } = renderTab(<MarketplacePlaybooksTab searchQuery="payroll" />)
    expect(await screen.findByText(NO_ITEM_MATCHES)).toBeInTheDocument()
    rerenderTab(<MarketplacePlaybooksTab searchQuery="" />)
    expect(await screen.findByText(NO_ITEMS)).toBeInTheDocument()
  })
})

describe('plugins', () => {
  const ALL = Array.from({ length: 130 }, (_, index) => plugin(index + 1))

  function serverHolds(all: ReturnType<typeof plugin>[]) {
    api.listPlugins.mockImplementation(async ({ page, limit }: { page: number; limit: number }) =>
      ({ items: all.slice((page - 1) * limit, page * limit), total: all.length, page, limit }))
  }
  const plugins = () => cards(/^Plugin \d+$/)

  it('opens with twenty, counts them all, and shows twenty more until the server has no more', async () => {
    serverHolds(ALL)
    renderTab(<MarketplacePluginsTab searchQuery="" workspaceId="ws-1" />)
    await waitFor(() => expect(plugins()).toBe(20))
    expect(screen.getByText('130 Available')).toBeInTheDocument()
    expect(screen.getByText('Showing 20 of 130')).toBeInTheDocument()
    for (const shown of [40, 60, 80, 100, 120, 130]) {
      await showMore()
      await waitFor(() => expect(plugins()).toBe(shown))
    }
    expect(api.listPlugins).toHaveBeenCalledTimes(2)
    expect(screen.queryByRole('button', { name: 'Show more' })).toBeNull()
  })

  it('asks the server for the chosen category and order', async () => {
    serverHolds(ALL)
    serverReads({ '/categories': [{ id: 'c-1', slug: 'writing', name: 'Writing', icon: null }] })
    renderTab(<MarketplacePluginsTab searchQuery="" workspaceId="ws-1" />)
    fireEvent.click(await screen.findByRole('button', { name: 'Writing' }))
    await waitFor(() => expect(api.listPlugins).toHaveBeenLastCalledWith({ category: 'writing', sort: 'popular', page: 1, limit: 100 }))
  })

  it('has no title and no featured row of its own: a featured plugin leads the list, marked (PRD-315 4.7)', async () => {
    serverHolds([...ALL.slice(0, 60), plugin(500, { is_featured: true }), ...ALL.slice(60)])
    renderTab(<MarketplacePluginsTab searchQuery="" workspaceId="ws-1" />)
    await waitFor(() => expect(plugins()).toBe(20))
    expect(screen.queryByText('Capabilities Marketplace')).toBeNull()
    expect(screen.queryByText('Featured Capabilities')).toBeNull()
    expect(screen.getAllByText(/^Plugin \d+$/).slice(0, 3).map((name) => name.textContent)).toEqual(['Plugin 500', 'Plugin 1', 'Plugin 2'])
    expect(screen.getAllByRole('img', { name: 'Featured' })).toHaveLength(1)
  })

  it('leaves a chosen category in the order the server gave', async () => {
    serverHolds([plugin(1), plugin(2, { is_featured: true })])
    serverReads({ '/categories': [{ id: 'c-1', slug: 'writing', name: 'Writing', icon: null }] })
    renderTab(<MarketplacePluginsTab searchQuery="" workspaceId="ws-1" />)
    const names = () => screen.queryAllByText(/^Plugin \d+$/).map((name) => name.textContent)
    await waitFor(() => expect(names()).toEqual(['Plugin 2', 'Plugin 1']))
    fireEvent.click(await screen.findByRole('button', { name: 'Writing' }))
    await waitFor(() => expect(names()).toEqual(['Plugin 1', 'Plugin 2']))
  })

  it('a search looks through what is loaded and says how much that is', async () => {
    serverHolds([...ALL.slice(0, 99), plugin(500, { tags: ['invoices'] }), ...ALL.slice(99)])
    renderTab(<MarketplacePluginsTab searchQuery="invoices" workspaceId="ws-1" />)
    expect(await screen.findByText('Plugin 500')).toBeInTheDocument()
    expect(plugins()).toBe(1)
    expect(screen.getByText('Looked through 100 of 131 so far')).toBeInTheDocument()
  })

  it('an admin sees the plugins waiting for approval without asking for more', async () => {
    role.isAdmin = true
    serverHolds(ALL)
    serverReads({ '/api/admin/plugins/pending?limit=100': { items: [plugin(900)] } })
    renderTab(<MarketplacePluginsTab searchQuery="" workspaceId="ws-1" />)
    expect(await screen.findByText('Plugin 900')).toBeInTheDocument()
    expect(plugins()).toBe(21)
  })

  it('says it could not load, not that there are none', async () => {
    api.listPlugins.mockRejectedValue(new Error('Internal server error'))
    renderTab(<MarketplacePluginsTab searchQuery="" workspaceId="ws-1" />)
    expect(await screen.findByText('The plugins did not load')).toBeInTheDocument()
    expect(screen.queryByText('No plugins found')).toBeNull()
  })
})

describe('skills (PRD-315 2.35)', () => {
  const skill = (id: number, name: string) => ({
    id, name, description: null, category: null, skill_version: null, tags: null, estimated_tokens: 0, skill_source: null, is_enabled: false,
  })

  it('has no search box of its own: the page search filters it', async () => {
    serverReads({ '/available': { items: [skill(1, 'PDF'), skill(2, 'Slides')] } })
    const { rerenderTab } = renderTab(<MarketplaceSkillsTab searchQuery="" workspaceId="ws-1" />)
    expect(await screen.findByText('PDF')).toBeInTheDocument()
    expect(screen.getByText('Slides')).toBeInTheDocument()
    expect(screen.queryByRole('textbox')).toBeNull()
    rerenderTab(<MarketplaceSkillsTab searchQuery="slid" workspaceId="ws-1" />)
    expect(screen.queryByText('PDF')).toBeNull()
    expect(screen.getByText('Slides')).toBeInTheDocument()
  })

  it('the search filters the enabled skills too (PRD-315 4.6)', async () => {
    const enabled = (id: number, name: string) => ({ ...skill(id, name), skill_id: id, is_enabled: true, enabled_at: null })
    serverReads({ '/available': { items: [skill(1, 'PDF')] }, '/skills': { items: [enabled(3, 'Invoices'), enabled(4, 'Contracts')] } })
    const { rerenderTab } = renderTab(<MarketplaceSkillsTab searchQuery="" workspaceId="ws-1" />)
    for (const name of ['PDF', 'Invoices', 'Contracts']) expect(await screen.findByText(name)).toBeInTheDocument()

    rerenderTab(<MarketplaceSkillsTab searchQuery="invoice" workspaceId="ws-1" />)
    expect(screen.getByText('Invoices')).toBeInTheDocument()
    expect(screen.queryByText('Contracts')).toBeNull()
    expect(screen.queryByText('PDF')).toBeNull()
    expect(screen.queryByText('No skills found')).toBeNull()

    rerenderTab(<MarketplaceSkillsTab searchQuery="payroll" workspaceId="ws-1" />)
    expect(screen.getByText('No skills match "payroll"')).toBeInTheDocument()
    expect(screen.queryByText('Added to Workspace')).toBeNull()
  })
})
