/**
 * PRD-293 US-409 — Settings → API keys on the section frame: it draws each key from the read (name, prefix, type,
 * state, scopes; never a value) and what is in use; a failed read, or an answer that is not a list, shows the
 * failed card with Retry and no list, and Retry reads again; an empty list says so; read-only draws the same facts
 * with no Create, no Revoke and no edit; Revoke asks first, with a box to tick, then revokes and reads the list
 * again; a refused revoke says why and keeps the box open; nothing here has a Save bar. Each key is one line whose name
 * opens the rest, and a long list shows its first keys, then Show more (PRD-315 1.16).
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn(), patch: vi.fn(), post: vi.fn() }))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/api-keys',
}))

import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { LIST_PAGE_SIZE } from '@/components/shared/fold/show-more'
import { ApiKeysHeadAction } from '../api-keys-head-action'
import { ApiKeysSection } from '../api-keys-section'
import { CREATE_KEY, EMPTY_TITLE, EMPTY_WHERE, KEY_REVOKED_TOAST } from '../copy'

const LIST = '/api/api-keys'

function key(id: string, name: string, changes: Record<string, unknown> = {}) {
  return {
    id, name, key_prefix: `ak_srv_${id}...`, key_type: 'server', permissions: ['agents:chat'], allowed_domains: null,
    rate_limit_requests: null, expires_at: null, created_at: '2026-12-01T10:00:00', last_used_at: null,
    is_active: true, model_allow_list: null, ...changes,
  }
}

const KEYS = [
  key('k1', 'Backend', { permissions: ['chat', 'tasks:read', 'tasks:write', 'memory:read'] }),
  key('k2', 'Widget', { key_type: 'public', key_prefix: 'ak_pub_k2...' }),
  key('k3', 'Old', { is_active: false }),
]

function refusal(status: number, message: string): Error {
  return Object.assign(new Error(message), { status })
}

/** The list answers `list`; a DELETE answers `revoke` (resolved by default). */
function answer(list: unknown = KEYS, revoke: () => Promise<unknown> = async () => ({ revoked: true })) {
  api.request.mockImplementation(async (url: string, init?: { method?: string }) => {
    if (init?.method === 'DELETE') return revoke()
    if (url === LIST) return list
    throw new Error(`unexpected ${url}`)
  })
}

function listReads(): number {
  return api.request.mock.calls.filter(([url, init]) => url === LIST && !init).length
}

function renderSection(readOnly = false) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <ApiKeysHeadAction isOperator={false} readOnly={readOnly} />
      <ApiKeysSection isOperator={false} readOnly={readOnly} />
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
  api.request.mockReset()
  toast.success.mockReset()
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('Settings → API keys, read', () => {
  it('draws each key from the read, and what is in use; no Save bar', async () => {
    answer()
    renderSection()
    const backend = within(await screen.findByTestId('api-key-k1'))
    expect(backend.getByText('Backend')).toBeInTheDocument()
    expect(backend.getByTestId('key-prefix')).toHaveTextContent('ak_srv_k1...')
    expect(backend.getByText('Server key')).toBeInTheDocument()
    expect(backend.getByTestId('key-status')).toHaveTextContent('Active')
    expect(backend.getByTestId('key-scopes')).toHaveTextContent('chat')
    expect(backend.getByTestId('key-scopes')).toHaveTextContent('+2 more')
    expect(within(screen.getByTestId('api-key-k2')).getByText('Public key')).toBeInTheDocument()
    expect(within(screen.getByTestId('api-key-k3')).getByTestId('key-status')).toHaveTextContent('Revoked')
    expect(screen.getByTestId('api-keys-facts')).toHaveTextContent('2 keys in use: 1 server, 1 public.')
    expect(screen.getByTestId('api-keys-facts')).toHaveTextContent('1 key revoked or expired.')
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeNull()
  })

  it('shows the failed card with Retry and no list when the read fails; Retry reads again', async () => {
    api.request.mockRejectedValueOnce(new Error('offline'))
    renderSection()
    expect(await screen.findByText('API keys did not load')).toBeInTheDocument()
    expect(screen.getByText('Nothing was changed. Every key keeps working as it is.')).toBeInTheDocument()
    expect(screen.queryByText(EMPTY_TITLE)).toBeNull()
    answer()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('api-key-k1')).toBeInTheDocument()
  })

  it('an answer that is not a list is a failed read, never an empty list', async () => {
    answer({ detail: 'not a list' })
    renderSection()
    expect(await screen.findByText('API keys did not load')).toBeInTheDocument()
    expect(screen.queryByText(EMPTY_TITLE)).toBeNull()
  })

  it('an empty list says so, and where the Create button is', async () => {
    answer([])
    renderSection()
    expect(await screen.findByText(EMPTY_TITLE)).toBeInTheDocument()
    expect(screen.getByText(EMPTY_WHERE)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: CREATE_KEY })).toBeInTheDocument()
  })

  it('read-only draws the same facts with no Create, no Revoke and no edit', async () => {
    answer()
    renderSection(true)
    expect(await screen.findByTestId('api-key-k1')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Backend' }))
    expect(screen.queryByRole('button', { name: CREATE_KEY })).toBeNull()
    expect(screen.queryByRole('button', { name: /^Revoke/ })).toBeNull()
    expect(screen.queryByRole('button', { name: /Edit allowed models/ })).toBeNull()
  })
})

describe('Settings → API keys, one line for each key (PRD-315 1.16)', () => {
  it('shows what tells keys apart, and Revoke, on the line; the rest opens under the name and closes again', async () => {
    answer()
    renderSection()
    const row = within(await screen.findByTestId('api-key-k1'))
    const name = row.getByRole('button', { name: 'Backend' })
    expect(name).toHaveAttribute('aria-expanded', 'false')
    expect(row.getByTestId('key-prefix')).toBeVisible()
    expect(row.getByTestId('key-status')).toBeVisible()
    expect(row.getByText('Last used: Never')).toBeVisible()
    expect(row.getByRole('button', { name: 'Revoke Backend' })).toBeVisible()
    expect(row.getByTestId('key-detail')).not.toBeVisible()

    fireEvent.click(name)
    expect(name).toHaveAttribute('aria-expanded', 'true')
    expect(row.getByText(/^Made /)).toBeVisible()
    expect(row.getByTestId('key-scopes')).toBeVisible()
    expect(row.getByRole('button', { name: 'Edit allowed models: Backend' })).toBeVisible()
    expect(within(screen.getByTestId('api-key-k2')).getByTestId('key-detail')).not.toBeVisible()

    fireEvent.click(name)
    expect(row.getByTestId('key-detail')).not.toBeVisible()
  })

  it('says when a key was last used as the rest of the app does', async () => {
    const ago = (minutes: number) => new Date(Date.now() - minutes * 60_000).toISOString()
    answer([
      key('k1', 'Now', { last_used_at: ago(0) }),
      key('k2', 'Hours', { last_used_at: ago(3 * 60) }),
      key('k3', 'Days', { last_used_at: ago(30 * 24 * 60) }),
    ])
    renderSection()
    expect(await screen.findByText('Last used: just now')).toBeInTheDocument()
    expect(screen.getByText('Last used: 3h ago')).toBeInTheDocument()
    expect(screen.getByText('Last used: 30d ago')).toBeInTheDocument()
  })

  it('a long list shows its first keys, then Show more with how many there are', async () => {
    const total = LIST_PAGE_SIZE + 3
    answer(Array.from({ length: total }, (_, index) => key(`n${index}`, `Key ${index}`)))
    renderSection()
    await screen.findByTestId('api-key-n0')
    expect(screen.queryByTestId(`api-key-n${LIST_PAGE_SIZE}`)).toBeNull()
    expect(screen.getByTestId('api-keys-more')).toHaveTextContent(`${LIST_PAGE_SIZE} of ${total} shown`)
    expect(screen.getByTestId('api-keys-facts')).toHaveTextContent(`${total} keys in use`)
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    expect(screen.getByTestId(`api-key-n${total - 1}`)).toBeInTheDocument()
    expect(screen.queryByTestId('api-keys-more')).toBeNull()
  })
})

describe('Settings → API keys, revoking a key', () => {
  it('a revoked key has no Revoke button', async () => {
    answer()
    renderSection()
    await screen.findByTestId('api-key-k3')
    expect(screen.queryByRole('button', { name: 'Revoke Old' })).toBeNull()
    expect(screen.getByRole('button', { name: 'Revoke Backend' })).toBeInTheDocument()
  })

  it('asks first, waits for the tick, then revokes and reads the list again', async () => {
    answer()
    renderSection()
    fireEvent.click(await screen.findByRole('button', { name: 'Revoke Backend' }))
    const box = within(await screen.findByTestId('confirm-with-tick'))
    expect(box.getByTestId('confirm-changes')).toHaveTextContent('loses access at once')
    expect(box.getByRole('button', { name: 'Revoke key' })).toBeDisabled()
    fireEvent.click(box.getByRole('checkbox'))
    await act(async () => { fireEvent.click(box.getByRole('button', { name: 'Revoke key' })) })
    expect(api.request).toHaveBeenCalledWith('/api/api-keys/k1', { method: 'DELETE' })
    await waitFor(() => expect(listReads()).toBe(2))
    expect(toast.success).toHaveBeenCalledWith(KEY_REVOKED_TOAST)
    await waitFor(() => expect(screen.queryByTestId('confirm-with-tick')).toBeNull())
  })

  it('a refused revoke says why, keeps the box open and reads nothing again', async () => {
    answer(KEYS, async () => { throw refusal(403, 'Only owners and admins can revoke a key.') })
    renderSection()
    fireEvent.click(await screen.findByRole('button', { name: 'Revoke Backend' }))
    const box = within(await screen.findByTestId('confirm-with-tick'))
    fireEvent.click(box.getByRole('checkbox'))
    await act(async () => { fireEvent.click(box.getByRole('button', { name: 'Revoke key' })) })
    expect(await box.findByRole('alert')).toHaveTextContent('Only owners and admins can revoke a key.')
    expect(screen.getByTestId('confirm-with-tick')).toBeInTheDocument()
    expect(listReads()).toBe(1)
    expect(toast.success).not.toHaveBeenCalled()
  })
})
