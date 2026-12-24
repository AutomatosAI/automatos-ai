/**
 * PRD-315 4.6: the Marketplace is its search, its tabs and the open tab's results. Featured and Recommended open
 * from one button at the end of the row of tabs: closed at first, kept as the person left them, and not drawn while
 * there is a search. Everything they offered is still one click away. The tabs' contents are doubles.
 */
import type { ReactNode } from 'react'
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const nav = vi.hoisted(() => ({ params: new URLSearchParams(), replace: vi.fn() }))
const role = vi.hoisted(() => ({ isAdmin: false, isSuperAdmin: false }))
const api = vi.hoisted(() => ({ setCurrentPage: vi.fn(), get: vi.fn() }))
const toggleFeatured = vi.hoisted(() => vi.fn())
/** One answer for every render, as react-query's is; a test changes `current.answer` before it draws the page. */
const current = vi.hoisted(() => ({ answer: { data: [] as unknown[] | undefined, isLoading: false } }))

vi.mock('framer-motion', () => ({ motion: { div: ({ children }: { children?: ReactNode }) => <div>{children}</div> } }))
vi.mock('next/navigation', () => ({ useSearchParams: () => nav.params, useRouter: () => ({ replace: nav.replace }) }))
vi.mock('@/lib/api-client', () => ({ apiClient: api, getAdminWorkspaceOverride: () => null }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'ws-1' }) }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: { id: 'ws-1' } }) }))
vi.mock('@/contexts/role-context', () => ({ useSystemRole: () => role }))
vi.mock('@/hooks/use-marketplace-api', () => ({
  useFeaturedItems: () => current.answer,
  useToggleFeatured: () => ({ mutate: toggleFeatured, isLoading: false }),
}))
vi.mock('@/components/analytics/admin-workspace-switcher', () => ({ AdminWorkspaceSwitcher: () => null }))
vi.mock('@/components/marketplace/cloud/sync-button', () => ({ SyncButton: () => null }))
vi.mock('@/components/marketplace/cloud/cloud-items-layer', () => ({ CloudItemsLayer: () => null }))
vi.mock('@/components/shared', () => ({
  PageHeader: ({ title }: { title: string }) => <h1>{title}</h1>,
  SearchInput: ({ value, onChange }: { value: string; onChange: (value: string) => void }) => (
    <input aria-label="Search the marketplace" value={value} onChange={(event) => onChange(event.target.value)} />
  ),
}))
vi.mock('@/components/marketplace/marketplace-item-modal', () => ({
  MarketplaceItemModal: ({ itemId, itemType }: { itemId: number; itemType: string }) => (
    <div role="dialog">{`${itemType} ${itemId}`}</div>
  ),
}))
vi.mock('@/components/marketplace/featured-showcase-card', () => ({
  FeaturedShowcaseCard: ({ item, onItemClick }: { item: { id: number; name: string }; onItemClick: (id: number) => void }) => (
    <button type="button" onClick={() => onItemClick(item.id)}>{item.name}</button>
  ),
}))
vi.mock('@/components/marketplace/marketplace-packages-tab', () => ({ MarketplacePackagesTab: () => null }))
vi.mock('@/components/marketplace/marketplace-agents-tab', () => ({ MarketplaceAgentsTab: () => null }))
vi.mock('@/components/marketplace/marketplace-playbooks-tab', () => ({ MarketplacePlaybooksTab: () => null }))
vi.mock('@/components/marketplace/marketplace-plugins-tab', () => ({ MarketplacePluginsTab: () => null }))
vi.mock('@/components/marketplace/marketplace-skills-tab', () => ({ MarketplaceSkillsTab: () => null }))
vi.mock('@/components/marketplace/themes/tab', async () => {
  const { THEMES_TAB_LABEL, THEMES_TAB_VALUE } = await import('../../themes/listing-format')
  return {
    THEMES_TAB_LABEL,
    THEMES_TAB_VALUE,
    MarketplaceThemesTab: ({ searchQuery }: { searchQuery?: string }) => (
      <div data-testid="results">{`search: ${searchQuery ?? ''}`}</div>
    ),
  }
})

import { MarketplaceHomepage } from '../../marketplace-homepage'
import { FEATURED_AND_RECOMMENDED, FEATURED_TITLE, RECOMMENDED_TITLE } from '../../public/copy'
import { useMarketplaceShelf } from '../use-marketplace-shelf'

const item = (id: number, name: string) => ({
  id, type: 'agent', name, description: '', creator_name: null, tags: [], install_count: 100 - id, is_featured: false,
  version: '1.0.0', metadata: {}, created_at: '', updated_at: '',
})
const FEATURED = [1, 2, 3, 4, 5].map((id) => item(id, `Featured agent ${id}`))
const OTHERS = [item(11, 'Recommended agent 11'), item(12, 'Recommended agent 12')]

const shelfButton = () => screen.findByRole('button', { name: FEATURED_AND_RECOMMENDED })
const search = (text: string) => fireEvent.change(screen.getByRole('textbox'), { target: { value: text } })
const comesBefore = (first: Element, second: Element) =>
  Boolean(first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING)

/** What the server features, and the most installed items it lists. */
function serverHolds(featured: ReturnType<typeof item>[], listed: ReturnType<typeof item>[]) {
  current.answer = { data: featured, isLoading: false }
  api.get.mockImplementation(async (url: string) => (url.includes('/count') ? { total: 9, installs: 3 } : listed))
}

beforeEach(() => {
  window.localStorage.clear()
  toggleFeatured.mockReset()
  api.get.mockReset()
  role.isAdmin = false
  serverHolds(FEATURED, [...FEATURED, ...OTHERS])
})
afterEach(cleanup)

describe('Featured and Recommended on the Marketplace', () => {
  it('are closed behind a button after the search and the tabs, before the results', async () => {
    render(<MarketplaceHomepage />)
    const button = await shelfButton()
    const inOrder = [screen.getByRole('textbox'), screen.getByRole('tablist'), button, screen.getByTestId('results')]
    inOrder.slice(1).forEach((element, index) => expect(comesBefore(inOrder[index], element)).toBe(true))

    const shelf = screen.getByTestId('marketplace-shelf')
    expect(button).toHaveAttribute('aria-expanded', 'false')
    expect(button).toHaveAttribute('aria-controls', shelf.id)
    expect(shelf).toHaveAttribute('hidden')
    expect(shelf).toBeEmptyDOMElement()
  })

  it('open to every featured item and every recommended one', async () => {
    render(<MarketplaceHomepage />)
    const button = await shelfButton()
    fireEvent.click(button)

    expect(button).toHaveAttribute('aria-expanded', 'true')
    const shelf = within(screen.getByTestId('marketplace-shelf'))
    expect(shelf.getByRole('heading', { name: FEATURED_TITLE })).toBeInTheDocument()
    expect(shelf.getByRole('heading', { name: RECOMMENDED_TITLE })).toBeInTheDocument()
    for (const { name } of [...FEATURED, ...OTHERS]) expect(shelf.getByText(name)).toBeInTheDocument()
    expect(comesBefore(screen.getByTestId('marketplace-shelf'), screen.getByTestId('results'))).toBe(true)

    fireEvent.click(button)
    expect(screen.getByTestId('marketplace-shelf')).toBeEmptyDOMElement()
  })

  it.each([
    ['the large featured card', 'Featured agent 1', 'agent 1'],
    ['a featured card beside it', 'Featured agent 3', 'agent 3'],
    ['a recommended card', 'Recommended agent 12', 'agent 12'],
  ])('%s opens the item', async (_which, name, opened) => {
    render(<MarketplaceHomepage />)
    fireEvent.click(await shelfButton())
    fireEvent.click(screen.getByText(name))
    expect(screen.getByRole('dialog')).toHaveTextContent(opened)
  })

  it('let an admin take an item off Featured without opening it', async () => {
    role.isAdmin = true
    render(<MarketplaceHomepage />)
    fireEvent.click(await shelfButton())
    fireEvent.click(screen.getAllByRole('button', { name: 'Toggle featured' })[0])
    expect(toggleFeatured).toHaveBeenCalledWith({ id: 2, type: 'agent' })
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('stay open for the next visit once a person opens them', async () => {
    const visit = render(<MarketplaceHomepage />)
    fireEvent.click(await shelfButton())
    visit.unmount()

    render(<MarketplaceHomepage />)
    expect(await shelfButton()).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByRole('heading', { name: FEATURED_TITLE })).toBeInTheDocument()
  })

  it('are not drawn while there is a search, and come back when it is cleared', async () => {
    render(<MarketplaceHomepage />)
    fireEvent.click(await shelfButton())

    search('invoice')
    expect(screen.queryByTestId('marketplace-shelf-toggle')).toBeNull()
    expect(screen.queryByTestId('marketplace-shelf')).toBeNull()
    expect(screen.queryByText('Featured agent 1')).toBeNull()
    expect(screen.getByTestId('results')).toHaveTextContent('search: invoice')

    search('')
    expect(screen.getByText('Featured agent 1')).toBeInTheDocument()
  })

  it('are named by what there is, and leave no button when there is nothing', async () => {
    serverHolds([], OTHERS)
    render(<MarketplaceHomepage />)
    expect(await screen.findByRole('button', { name: RECOMMENDED_TITLE })).toBeInTheDocument()
    cleanup()

    serverHolds([], [])
    render(<MarketplaceHomepage />)
    await waitFor(() => expect(api.get).toHaveBeenCalledWith(expect.stringContaining('/api/marketplace/items?limit=')))
    expect(screen.queryByTestId('marketplace-shelf-toggle')).toBeNull()
  })
})

describe('the recommendations', () => {
  const listed = () => api.get.mock.calls.filter(([url]) => String(url).includes('/items?limit=')).length
  const names = (items: readonly { name: string }[]) => items.map(({ name }) => name)

  it('are asked for once, when the featured items are known', async () => {
    current.answer = { data: undefined, isLoading: true }
    const { result, rerender } = renderHook(() => useMarketplaceShelf(''))
    expect(listed()).toBe(0)

    current.answer = { data: FEATURED, isLoading: false }
    rerender()
    await waitFor(() => expect(names(result.current.recommended)).toEqual(names(OTHERS)))
    expect(listed()).toBe(1)
  })

  it('are still read when the featured items could not be', async () => {
    current.answer = { data: undefined, isLoading: false }
    const { result } = renderHook(() => useMarketplaceShelf(''))
    await waitFor(() => expect(result.current.recommended.length).toBeGreaterThan(0))
  })

  it('keep the newest answer when an earlier one arrives after it', async () => {
    const answers: ((items: unknown[]) => void)[] = []
    api.get.mockImplementation(() => new Promise((resolve) => { answers.push(resolve) }))
    current.answer = { data: [], isLoading: false }
    const { result, rerender } = renderHook(() => useMarketplaceShelf(''))
    current.answer = { data: FEATURED, isLoading: false }
    rerender()
    expect(answers).toHaveLength(2)

    await act(async () => answers[1]([...FEATURED, ...OTHERS]))
    await act(async () => answers[0]([...FEATURED, ...OTHERS]))
    expect(names(result.current.recommended)).toEqual(names(OTHERS))
  })
})
