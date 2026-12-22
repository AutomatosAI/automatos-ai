/**
 * PRD-299 US-204 — on a server key's row: what an AI client holding the key may call over MCP.
 *
 * - Closed until asked, and nothing is read from the scope route until then.
 * - Opened on a key with mcp:connect, it lists the actions the key's own scopes open (and none of a scope the key
 *   lacks), an action that waits for a person or cannot be undone saying so.
 * - A key without mcp:connect is told it cannot connect, and no action is listed.
 * - While the install has the MCP route off, the row says so.
 * - A read that fails says so, never an empty list.
 * - A public key and a revoked key have no such control.
 *
 * `apiClient` is a double. The row is drawn for a reader, so it has no Revoke and no edit.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))

import type { SdkApiKey } from '@/components/settings/api-keys/api-key-types'
import {
  DESTRUCTIVE_ACTION, KEY_CALLS_FAILED, KEY_CALLS_NOTHING, KEY_CALLS_SERVER_OFF, KEY_CALLS_TITLE, WAITS_FOR_A_PERSON,
  keyCannotConnect, opensLine,
} from '../copy'
import { KeyRow } from '../key-row'
import { KEY_SCOPES_URL, scopeChoices } from './key-scopes-fixture'

function key(changes: Partial<SdkApiKey> = {}): SdkApiKey {
  return {
    id: 'k1', name: 'Client', key_prefix: 'ak_srv_k1...', key_type: 'server',
    permissions: ['mcp:connect', 'tasks:read', 'agents:write'], allowed_domains: null, rate_limit_requests: null,
    expires_at: null, created_at: '2026-12-01T10:00:00', last_used_at: null, is_active: true, model_allow_list: null,
    ...changes,
  }
}

function renderRow(apiKey: SdkApiKey) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const view = render(
    <QueryClientProvider client={client}>
      <KeyRow apiKey={apiKey} readOnly onRevoked={vi.fn().mockResolvedValue(undefined)} />
    </QueryClientProvider>,
  )
  // The key's line opens its detail, where this control is (PRD-315 1.16).
  fireEvent.click(screen.getByRole('button', { name: apiKey.name }))
  return view
}

const opener = () => screen.getByRole('button', { name: KEY_CALLS_TITLE })
const scopeReads = () => api.request.mock.calls.filter(([url]) => url === KEY_SCOPES_URL).length

beforeEach(() => {
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
  api.request.mockReset()
  api.request.mockImplementation(async (url: string) => {
    if (url === KEY_SCOPES_URL) return scopeChoices()
    throw new Error(`unexpected ${url}`)
  })
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('what an AI client may call with a key, on its row', () => {
  it('is closed until asked, and reads nothing until then', () => {
    renderRow(key())
    expect(opener()).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByTestId('mcp-action-platform_list_tasks')).toBeNull()
    expect(api.request).not.toHaveBeenCalled()
  })

  it('opened, lists what the key’s own scopes open and nothing of a scope it lacks', async () => {
    renderRow(key())
    fireEvent.click(opener())

    const calls = screen.getByTestId('key-mcp-actions')
    expect(await within(calls).findByTestId('mcp-action-platform_list_tasks')).toBeInTheDocument()
    expect(opener()).toHaveAttribute('aria-expanded', 'true')
    expect(within(calls).getByText(opensLine(4))).toBeInTheDocument()
    expect(within(calls).getByTestId('mcp-action-platform_create_agent')).not.toHaveTextContent(WAITS_FOR_A_PERSON)
    expect(within(calls).getByTestId('mcp-action-platform_delete_agent')).toHaveTextContent(WAITS_FOR_A_PERSON)
    expect(within(calls).getByTestId('mcp-action-platform_delete_agent')).toHaveTextContent(DESTRUCTIVE_ACTION)
    expect(within(calls).getByTestId('mcp-action-platform_configure_agent_heartbeat')).toHaveTextContent(WAITS_FOR_A_PERSON)
    expect(within(calls).queryByTestId('mcp-action-platform_create_task')).toBeNull()
    expect(within(calls).queryByTestId('mcp-action-platform_list_agents')).toBeNull()
    expect(scopeReads()).toBe(1)
  })

  it('closes again when asked', async () => {
    renderRow(key())
    fireEvent.click(opener())
    await screen.findByTestId('mcp-action-platform_list_tasks')
    fireEvent.click(opener())
    expect(screen.queryByTestId('mcp-action-platform_list_tasks')).toBeNull()
    expect(opener()).toHaveAttribute('aria-expanded', 'false')
  })

  it('a key without mcp:connect is told it cannot connect, and no action is listed', async () => {
    renderRow(key({ permissions: ['tasks:read', 'agents:write'] }))
    fireEvent.click(opener())
    expect(await screen.findByText(keyCannotConnect('mcp:connect'))).toBeInTheDocument()
    expect(screen.queryByTestId('mcp-action-platform_list_tasks')).toBeNull()
  })

  it('a key that can connect and whose scopes open nothing says so', async () => {
    renderRow(key({ permissions: ['mcp:connect', 'reports:write'] }))
    fireEvent.click(opener())
    expect(await screen.findByText(KEY_CALLS_NOTHING)).toBeInTheDocument()
  })

  it('says so while the install has the MCP route off, and still lists the key’s actions', async () => {
    api.request.mockImplementation(async () => scopeChoices(false))
    renderRow(key())
    fireEvent.click(opener())
    expect(await screen.findByText(KEY_CALLS_SERVER_OFF)).toBeInTheDocument()
    expect(screen.getByTestId('mcp-action-platform_list_tasks')).toBeInTheDocument()
  })

  it('is not mentioned while the route is on', async () => {
    renderRow(key())
    fireEvent.click(opener())
    await screen.findByTestId('mcp-action-platform_list_tasks')
    expect(screen.queryByText(KEY_CALLS_SERVER_OFF)).toBeNull()
  })

  it('a read that fails says so, never an empty list', async () => {
    api.request.mockRejectedValue(new Error('offline'))
    renderRow(key())
    fireEvent.click(opener())
    expect(await screen.findByText(KEY_CALLS_FAILED)).toBeInTheDocument()
    expect(screen.queryByText(KEY_CALLS_NOTHING)).toBeNull()
  })

  it('a public key and a revoked key have no such control', () => {
    renderRow(key({ key_type: 'public', key_prefix: 'ak_pub_k1...', permissions: ['chat'] }))
    expect(screen.queryByRole('button', { name: KEY_CALLS_TITLE })).toBeNull()
    cleanup()
    renderRow(key({ is_active: false }))
    expect(screen.queryByRole('button', { name: KEY_CALLS_TITLE })).toBeNull()
  })
})
