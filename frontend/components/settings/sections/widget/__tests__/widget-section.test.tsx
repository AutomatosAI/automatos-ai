/**
 * PRD-293 US-409 — Settings → Widget on the section frame: the sites from the read in the list shape; no site
 * says how the first appears; a failed read shows the failed card with Retry and no list and no Save; a site
 * opens in place from `?open=`; read-only draws values as text with no control, no test and no Save; Save sends
 * only the changed form's key, as read with the change set; a problem or a refusal says why and keeps the edit;
 * an edit survives going back to the list; leaving with an edit asks; the switches save at once; the callback
 * keeps its saved chat, offers only connected channels and tests the saved destination.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  listSites: vi.fn(), updateSiteSettings: vi.fn(), listCallbackChannels: vi.fn(), sendCallbackTest: vi.fn(),
  getShopifySyncStatus: vi.fn(), startShopifySync: vi.fn(), getShopifyOrdersSyncStatus: vi.fn(), startShopifyOrdersSync: vi.fn(),
}))
const nav = vi.hoisted(() => ({ search: '' }))
vi.mock('@/lib/sites/api', () => api)
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/widget',
  useSearchParams: () => new URLSearchParams(nav.search),
}))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children: ReactNode; className?: string }) => (
    <a href={href} {...rest}>{children}</a>
  ),
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import { SECTION_LEAVE_DIALOG_TEST_ID, SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import type { Site } from '@/lib/sites/types'
import { WidgetSection } from '../widget-section'

const CART_IDLE = { enabled: true, idle_seconds: 120, greeting: 'Need a hand?', frequency_cap: { scope: 'day' as const, max_pops: 2 } }

function aSite(overrides: Partial<Site> = {}): Site {
  return {
    id: 's1', workspace_id: 'w1', type: 'shopify', external_id: 'shop.myshopify.com', display_name: 'Main store',
    status: 'active',
    settings: { cart_idle: CART_IDLE, callback: { enabled: true, destinations: [{ platform: 'telegram', chat_id: '-100123' }] } },
    capabilities: {
      has_cart: true, has_catalog: true, has_volume_discounts: false, has_customer_records: false,
      has_working_hours_source: false, supports_theme_override: true,
    },
    created_at: '2026-11-01T00:00:00Z', updated_at: '2026-11-01T00:00:00Z',
    ...overrides,
  }
}

const OTHER = aSite({
  id: 's2', type: 'custom', external_id: null, display_name: 'Docs site', status: 'paused', settings: {},
  capabilities: { ...aSite().capabilities, has_cart: false },
})

function refusal(status: number, message: string): Error {
  return Object.assign(new Error(message), { status })
}

function renderSection({ readOnly = false, extra = null }: { readOnly?: boolean; extra?: ReactNode } = {}) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const tree = () => (
    <QueryClientProvider client={client}>
      <WidgetSection isOperator={false} readOnly={readOnly} />
      {extra}
    </QueryClientProvider>
  )
  const view = render(tree())
  return { rerender: () => view.rerender(tree()) }
}

function saveBar() {
  return screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)
}

async function pressSave() {
  await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
}

async function idleInput() {
  return within(await screen.findByTestId('cart-idle-seconds')).getByRole('spinbutton')
}

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset())
  nav.search = ''
  api.listSites.mockResolvedValue([aSite(), OTHER])
  api.listCallbackChannels.mockResolvedValue([{ id: 'c1', platform: 'telegram', status: 'active', message_count: 0, last_activity_at: null }])
  api.getShopifySyncStatus.mockResolvedValue({ status: 'never_synced' })
  api.getShopifyOrdersSyncStatus.mockResolvedValue({ status: 'never_synced' })
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → Widget, the list of sites', () => {
  it('draws each site with its type, domain and state, opens it in place, and points to the key', async () => {
    renderSection()
    const row = within(await screen.findByTestId('site-row-s1'))
    expect(row.getByText('Shopify · shop.myshopify.com')).toBeInTheDocument()
    expect(row.getByTestId('site-state')).toHaveTextContent('Active')
    expect(row.getByRole('link', { name: 'Open Main store' })).toHaveAttribute('href', '/settings/widget?open=s1')
    expect(within(screen.getByTestId('site-row-s2')).getByText('Custom embed')).toBeInTheDocument()
    expect(within(screen.getByTestId('widget-key')).getByRole('link', { name: 'Settings → API keys' }))
      .toHaveAttribute('href', '/settings/api-keys')
    expect(saveBar()).toBeNull()
  })

  it('says how the first site appears when there is none', async () => {
    api.listSites.mockResolvedValue([])
    renderSection()
    expect(await screen.findByTestId('widget-no-sites')).toHaveTextContent('No sites yet.')
    expect(screen.queryByText('Widget did not load')).toBeNull()
  })

  it('shows the failed card with Retry and no list when the read fails; Retry reads again', async () => {
    api.listSites.mockRejectedValueOnce(new Error('offline'))
    renderSection()
    expect(await screen.findByText('Widget did not load')).toBeInTheDocument()
    expect(screen.queryByTestId('widget-sites')).toBeNull()
    expect(saveBar()).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('site-row-s1')).toBeInTheDocument()
    expect(api.listSites).toHaveBeenCalledTimes(2)
  })

  it('opens the only site with no click, and its way back reaches the list', async () => {
    api.listSites.mockResolvedValue([aSite()])
    renderSection()
    const head = within(await screen.findByTestId('site-head'))
    expect(head.getByText('Main store')).toBeInTheDocument()
    expect(screen.queryByTestId('widget-sites')).toBeNull()
    expect(head.getByRole('link', { name: 'Sites' })).toHaveAttribute('href', '/settings/widget?sites=all')
  })

  it('draws the list for one site when the address asks for it', async () => {
    api.listSites.mockResolvedValue([aSite()])
    nav.search = '?sites=all'
    renderSection()
    expect(await screen.findByTestId('site-row-s1')).toBeInTheDocument()
    expect(screen.queryByTestId('site-head')).toBeNull()
  })

  it('keeps more than one site as the list', async () => {
    renderSection()
    expect(await screen.findByTestId('widget-sites')).toBeInTheDocument()
    expect(screen.queryByTestId('site-head')).toBeNull()
  })

  it('says so when the address names a site the workspace does not have', async () => {
    nav.search = '?open=gone'
    renderSection()
    expect(await screen.findByTestId('site-not-found')).toBeInTheDocument()
    expect(screen.getByTestId('widget-sites')).toBeInTheDocument()
  })
})

describe('Settings → Widget, a site opened in place', () => {
  it('draws the site and its saved forms, the saved Telegram chat included', async () => {
    nav.search = '?open=s1'
    renderSection()
    expect(within(await screen.findByTestId('site-head')).getByText('Main store')).toBeInTheDocument()
    expect(await idleInput()).toHaveValue(120)
    expect(within(screen.getByTestId('cart-idle-greeting')).getByRole('textbox')).toHaveValue('Need a hand?')
    expect(within(screen.getByTestId('callback-send-to')).getByRole('combobox')).toHaveValue('telegram')
    expect(within(screen.getByTestId('callback-chat_id')).getByRole('textbox')).toHaveValue('-100123')
    expect(screen.getByTestId('shopify-store')).toBeInTheDocument()
  })

  it('read-only: values as text, no control, no test, no sync and no Save', async () => {
    nav.search = '?open=s1'
    renderSection({ readOnly: true })
    expect(within(await screen.findByTestId('cart-idle-seconds')).getByTestId('setting-row-value')).toHaveTextContent('120')
    expect(within(screen.getByTestId('cart-idle-enabled')).getByTestId('setting-row-value')).toHaveTextContent('On')
    expect(screen.queryByRole('spinbutton')).toBeNull()
    expect(screen.queryByRole('switch')).toBeNull()
    expect(screen.queryByRole('combobox')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Send test' })).toBeNull()
    expect(screen.queryByRole('button', { name: /Sync now/ })).toBeNull()
    expect(saveBar()).toBeNull()
  })
})

describe('Settings → Widget, cart-idle', () => {
  it('Save sends the cart-idle key only, as read with the change set, then the bar goes', async () => {
    nav.search = '?open=s1'
    api.updateSiteSettings.mockImplementation(async (_id: string, patch: Site['settings']) => aSite({ settings: { ...aSite().settings, ...patch } }))
    renderSection()
    fireEvent.change(await idleInput(), { target: { value: '45' } })
    expect(saveBar()).toHaveTextContent('on Cart-idle')
    expect(within(screen.getByTestId('cart-idle-card')).getByTestId('unsaved-chip')).toBeInTheDocument()
    await pressSave()
    expect(api.updateSiteSettings).toHaveBeenCalledOnce()
    expect(api.updateSiteSettings).toHaveBeenCalledWith('s1', { cart_idle: { ...CART_IDLE, idle_seconds: 45 } })
    await waitFor(() => expect(saveBar()).toBeNull())
    expect(await idleInput()).toHaveValue(45)
  })

  it('a value back at the saved one is no change', async () => {
    nav.search = '?open=s1'
    renderSection()
    const input = await idleInput()
    fireEvent.change(input, { target: { value: '45' } })
    fireEvent.change(input, { target: { value: '120' } })
    expect(saveBar()).toBeNull()
  })

  it('refuses a threshold out of range, says why, and sends nothing', async () => {
    nav.search = '?open=s1'
    renderSection()
    fireEvent.change(await idleInput(), { target: { value: '5' } })
    await pressSave()
    expect(within(saveBar() as HTMLElement).getByRole('alert'))
      .toHaveTextContent('Cart-idle was not saved: Main store: The idle threshold must be between 10 and 600 seconds.')
    expect(api.updateSiteSettings).not.toHaveBeenCalled()
  })

  it('a refused save says why and keeps the edit', async () => {
    nav.search = '?open=s1'
    api.updateSiteSettings.mockRejectedValue(refusal(422, 'The notice must name the AI'))
    renderSection()
    fireEvent.change(within(await screen.findByTestId('cart-idle-greeting')).getByRole('textbox'), { target: { value: 'Hi' } })
    await pressSave()
    expect(within(saveBar() as HTMLElement).getByRole('alert')).toHaveTextContent('Cart-idle was not saved: The notice must name the AI.')
    expect(within(screen.getByTestId('cart-idle-greeting')).getByRole('textbox')).toHaveValue('Hi')
  })

  it('keeps an edit when going back to the list, and asks before leaving the section with it', async () => {
    nav.search = '?open=s1'
    const view = renderSection({ extra: <a href="/settings/about">About</a> })
    fireEvent.change(await idleInput(), { target: { value: '45' } })
    nav.search = ''
    view.rerender()
    expect(await screen.findByTestId('widget-sites')).toBeInTheDocument()
    expect(saveBar()).toHaveTextContent('on Cart-idle')
    fireEvent.click(screen.getByText('About'))
    expect(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeInTheDocument()
    expect(screen.getByText('Widget has unsaved changes on Cart-idle. Save them before you leave?')).toBeInTheDocument()
  })

  it('the switch saves at once, outside the Save bar', async () => {
    nav.search = '?open=s1'
    api.updateSiteSettings.mockResolvedValue(aSite({ settings: { cart_idle: { ...CART_IDLE, enabled: false } } }))
    renderSection()
    fireEvent.click(within(await screen.findByTestId('cart-idle-enabled')).getByRole('switch'))
    expect(api.updateSiteSettings).toHaveBeenCalledWith('s1', { cart_idle: { ...CART_IDLE, enabled: false } })
    expect(await screen.findByText('Saved')).toBeInTheDocument()
    expect(saveBar()).toBeNull()
  })

  it('says a site without cart events has no cart-idle', async () => {
    nav.search = '?open=s2'
    renderSection()
    expect(await screen.findByText(/doesn’t expose cart events/)).toBeInTheDocument()
    expect(screen.queryByTestId('cart-idle-seconds')).toBeNull()
  })
})

describe('Settings → Widget, the callback', () => {
  it('offers only connected chat channels and saves a webhook as the one destination', async () => {
    nav.search = '?open=s1'
    api.updateSiteSettings.mockResolvedValue(aSite())
    renderSection()
    const select = within(await screen.findByTestId('callback-send-to')).getByRole('combobox')
    expect(within(select).getByRole('option', { name: 'Slack — not connected' })).toBeDisabled()
    fireEvent.change(select, { target: { value: 'webhook' } })
    fireEvent.change(within(screen.getByTestId('callback-webhook_url')).getByRole('textbox'), { target: { value: 'https://example.com/hook' } })
    expect(saveBar()).toHaveTextContent('on Callback')
    await pressSave()
    expect(api.updateSiteSettings).toHaveBeenCalledWith('s1', {
      callback: { enabled: true, destinations: [{ platform: 'webhook', webhook_url: 'https://example.com/hook' }] },
    })
  })

  it('the switch and a new destination keep what the form does not show', async () => {
    nav.search = '?open=s1'
    const hidden = { sla_hours: 24, rate_limit_per_hour: 10 }
    const hook = { platform: 'webhook' as const, webhook_url: 'https://example.com/hook' }
    const telegram = { platform: 'telegram' as const, chat_id: '-100123' }
    const stored = { ...hidden, enabled: true, destinations: [telegram, hook] }
    api.listSites.mockResolvedValue([aSite({ settings: { callback: stored } })])
    api.updateSiteSettings.mockResolvedValue(aSite({ settings: { callback: stored } }))
    renderSection()
    const enabled = within(await screen.findByTestId('callback-enabled')).getByRole('switch')
    await act(async () => { fireEvent.click(enabled) })
    expect(api.updateSiteSettings).toHaveBeenLastCalledWith('s1', { callback: { ...stored, enabled: false } })
    fireEvent.change(within(screen.getByTestId('callback-chat_id')).getByRole('textbox'), { target: { value: '-100999' } })
    await pressSave()
    expect(api.updateSiteSettings).toHaveBeenLastCalledWith('s1', {
      callback: { ...stored, destinations: [{ ...telegram, chat_id: '-100999' }, hook] },
    })
  })

  it('sends a test through the saved destination and lists each result in words', async () => {
    nav.search = '?open=s1'
    api.sendCallbackTest.mockResolvedValue({
      request_id: 'r1', destinations_attempted: 1,
      results: [{ destination_type: 'telegram', success: true, latency_ms: 12, platform: 'telegram', target: '-100123' }],
    })
    renderSection()
    const button = await screen.findByRole('button', { name: 'Send test' })
    await act(async () => { fireEvent.click(button) })
    expect(api.sendCallbackTest).toHaveBeenCalledWith('s1')
    expect(await screen.findByTestId('callback-test-result')).toHaveTextContent('Delivered: Telegram → -100123 (12ms)')
  })

  it('waits, saying why, while the callback has unsaved changes', async () => {
    nav.search = '?open=s1'
    renderSection()
    fireEvent.change(within(await screen.findByTestId('callback-send-to')).getByRole('combobox'), { target: { value: 'off' } })
    expect(screen.getByText('Save your changes first, then send a test.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Send test' })).toBeDisabled()
  })
})

describe('Settings → Widget, typing while a save is out', () => {
  it('keeps a cart-idle value typed during the save, unsaved, and clears only what was sent', async () => {
    nav.search = '?open=s1'
    let finish: () => void = () => undefined
    api.updateSiteSettings.mockImplementation((_id: string, patch: Site['settings']) => new Promise((resolve) => {
      finish = () => resolve(aSite({ settings: { ...aSite().settings, ...patch } }))
    }))
    renderSection()
    fireEvent.change(await idleInput(), { target: { value: '45' } })
    await pressSave()
    fireEvent.change(await idleInput(), { target: { value: '60' } })
    await act(async () => { finish() })
    expect(api.updateSiteSettings).toHaveBeenCalledWith('s1', { cart_idle: { ...CART_IDLE, idle_seconds: 45 } })
    expect(await idleInput()).toHaveValue(60)
    expect(saveBar()).toHaveTextContent('on Cart-idle')
  })
})
