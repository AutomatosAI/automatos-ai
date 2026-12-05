/**
 * PRD-293 US-409 — the side column of a site opened in Settings → Widget: the catalog sync's last run and Sync
 * now; a start the server refused says its reason, any other failure a line of ours; a run stuck far past its
 * time can be started again; the order patterns sync sends the chosen window; a status that did not load says
 * so with Retry; a Shopify site shows its store, its links and what it can do, and another site does not.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  listSites: vi.fn(), updateSiteSettings: vi.fn(), listCallbackChannels: vi.fn(), sendCallbackTest: vi.fn(),
  getShopifySyncStatus: vi.fn(), startShopifySync: vi.fn(), getShopifyOrdersSyncStatus: vi.fn(), startShopifyOrdersSync: vi.fn(),
}))
vi.mock('@/lib/sites/api', () => api)
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/widget',
  useSearchParams: () => new URLSearchParams('?open=s1'),
}))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children: ReactNode; className?: string }) => (
    <a href={href} {...rest}>{children}</a>
  ),
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import type { Site } from '@/lib/sites/types'
import { WidgetSection } from '../widget-section'

const SECONDS_AGO_STUCK = 1_000
const MS_PER_SECOND = 1_000

function aSite(overrides: Partial<Site> = {}): Site {
  return {
    id: 's1', workspace_id: 'w1', type: 'shopify', external_id: 'shop.myshopify.com', display_name: 'Main store',
    status: 'active', settings: {},
    capabilities: {
      has_cart: true, has_catalog: true, has_volume_discounts: false, has_customer_records: false,
      has_working_hours_source: false, supports_theme_override: true,
    },
    created_at: '2026-11-01T00:00:00Z', updated_at: '2026-11-01T00:00:00Z',
    ...overrides,
  }
}

function refusal(status: number, message: string): Error {
  return Object.assign(new Error(message), { status })
}

function renderSection(readOnly = false) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <WidgetSection isOperator={false} readOnly={readOnly} />
    </QueryClientProvider>,
  )
}

async function card(testId: string) {
  return within(await screen.findByTestId(testId))
}

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset())
  api.listSites.mockResolvedValue([aSite()])
  api.listCallbackChannels.mockResolvedValue([])
  api.getShopifySyncStatus.mockResolvedValue({ status: 'never_synced' })
  api.getShopifyOrdersSyncStatus.mockResolvedValue({ status: 'never_synced' })
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → Widget, the catalog sync', () => {
  it('shows the last run and starts a new one for the site’s workspace', async () => {
    api.getShopifySyncStatus.mockResolvedValue({ status: 'complete', node_count: 40, edge_count: 7, duration_seconds: 12.34 })
    api.startShopifySync.mockResolvedValue({ status: 'complete', workspace_id: 'w1', node_count: 55, edge_count: 9, duration_seconds: 10 })
    renderSection()
    const catalog = await card('catalog-sync')
    expect(await catalog.findByTestId('sync-state')).toHaveTextContent('Synced')
    expect(catalog.getByTestId('sync-facts')).toHaveTextContent('Products + variants indexed40')
    expect(catalog.getByTestId('sync-facts')).toHaveTextContent('12.3s')
    await act(async () => { fireEvent.click(catalog.getByRole('button', { name: 'Sync now' })) })
    expect(api.startShopifySync).toHaveBeenCalledWith('w1')
    expect(catalog.getByTestId('sync-facts')).toHaveTextContent('Products + variants indexed55')
  })

  it('a start the server refused says its reason', async () => {
    api.startShopifySync.mockRejectedValue(refusal(400, 'No Composio entity for workspace'))
    renderSection()
    const catalog = await card('catalog-sync')
    await act(async () => { fireEvent.click(await catalog.findByRole('button', { name: 'Sync now' })) })
    expect(catalog.getByRole('alert')).toHaveTextContent('No Composio entity for workspace')
  })

  it('any other failure says a line of ours, never the server’s text', async () => {
    api.startShopifySync.mockRejectedValue(refusal(502, 'Bulk Op failed: internal detail'))
    renderSection()
    const catalog = await card('catalog-sync')
    await act(async () => { fireEvent.click(await catalog.findByRole('button', { name: 'Sync now' })) })
    expect(catalog.getByRole('alert')).toHaveTextContent('The sync did not start. Try again in a moment.')
    expect(catalog.queryByText(/internal detail/)).toBeNull()
  })

  it('waits while a run is going, and can start again once a run is stuck', async () => {
    const now = Date.now() / MS_PER_SECOND
    api.getShopifySyncStatus.mockResolvedValue({ status: 'running', started_at: now })
    api.getShopifyOrdersSyncStatus.mockResolvedValue({ status: 'running', started_at: now - SECONDS_AGO_STUCK })
    renderSection()
    expect(await (await card('catalog-sync')).findByTestId('sync-state')).toHaveTextContent('Running')
    expect(screen.getByRole('button', { name: 'Sync now' })).toBeDisabled()
    const orders = await card('orders-sync')
    expect(await orders.findByText('Previous sync didn’t finish cleanly. You can re-run it now.')).toBeInTheDocument()
    expect(orders.getByRole('button', { name: 'Sync orders' })).toBeEnabled()
  })

  it('can start again when a run says it is running but has no start time, so it is never locked for ever', async () => {
    api.getShopifySyncStatus.mockResolvedValue({ status: 'running' })
    renderSection()
    const catalog = await card('catalog-sync')
    expect(await catalog.findByText('Previous sync didn’t finish cleanly. You can re-run it now.')).toBeInTheDocument()
    expect(catalog.getByRole('button', { name: 'Sync now' })).toBeEnabled()
  })

  it('says when the status did not load, and Retry reads it again', async () => {
    api.getShopifySyncStatus.mockRejectedValueOnce(new Error('offline'))
    renderSection()
    const catalog = await card('catalog-sync')
    expect(await catalog.findByText('The sync status did not load.')).toBeInTheDocument()
    fireEvent.click(catalog.getByRole('button', { name: 'Retry' }))
    expect(await catalog.findByText(/hasn’t been synced yet/)).toBeInTheDocument()
    expect(api.getShopifySyncStatus).toHaveBeenCalledTimes(2)
  })
})

describe('Settings → Widget, the order patterns sync', () => {
  it('sends the chosen window, with more orders in common asked of a wide one', async () => {
    api.startShopifyOrdersSync.mockResolvedValue({ status: 'complete', fbt_edges_added: 3, total_orders_analysed: 20, days_window: 0 })
    renderSection()
    const orders = await card('orders-sync')
    fireEvent.click(orders.getByRole('button', { name: 'All time' }))
    expect(orders.getByRole('button', { name: 'All time' })).toHaveAttribute('aria-pressed', 'true')
    await act(async () => { fireEvent.click(orders.getByRole('button', { name: 'Sync orders' })) })
    expect(api.startShopifyOrdersSync).toHaveBeenCalledWith('w1', { days: 0, minSupport: 3 })
  })

  it('sends the last 90 days by default', async () => {
    api.startShopifyOrdersSync.mockResolvedValue({ status: 'running' })
    renderSection()
    const orders = await card('orders-sync')
    await act(async () => { fireEvent.click(orders.getByRole('button', { name: 'Sync orders' })) })
    expect(api.startShopifyOrdersSync).toHaveBeenCalledWith('w1', { days: 90, minSupport: 2 })
  })
})

describe('Settings → Widget, the Shopify store', () => {
  it('shows the store’s domain, its links and what it can do', async () => {
    renderSection()
    const store = await card('shopify-store')
    expect(store.getByText('shop.myshopify.com')).toBeInTheDocument()
    expect(store.getByRole('link', { name: /Open theme editor/ }))
      .toHaveAttribute('href', 'https://shop.myshopify.com/admin/themes/current/editor')
    expect(store.getByRole('link', { name: /Open Shopify admin/ })).toHaveAttribute('href', 'https://shop.myshopify.com/admin')
    expect(store.getByTestId('shopify-capabilities')).toHaveTextContent('Cart eventsYes')
    expect(store.getByTestId('shopify-capabilities')).toHaveTextContent('Volume discountsNo')
  })

  it('is not drawn for a site that is not a Shopify store', async () => {
    api.listSites.mockResolvedValue([aSite({ type: 'custom', external_id: null })])
    renderSection()
    expect(await screen.findByTestId('catalog-sync')).toBeInTheDocument()
    expect(screen.queryByTestId('shopify-store')).toBeNull()
  })
})
