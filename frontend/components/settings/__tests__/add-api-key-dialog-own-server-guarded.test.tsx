/**
 * PRD-285 Wave 4 (§5.12, US-401): "Your own model server" on a shared install (saas, enterprise).
 *
 * The registry offers the provider for a workspace key on every edition. Where the edition guards a
 * workspace's endpoint, it sends a public https:// example for the address and a note that says only a
 * public https:// address is called; the dialog shows both, so nobody types `http://model-server:8000/v1`
 * there. The save itself is the backend's guard: the dialog sends the address as typed.
 *
 * The registry comes from the mocked `apiClient.get` (one stable object), as in
 * add-api-key-dialog-own-server.test.tsx; the provider <Select> is a native <select>.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React from 'react'

const postMock = vi.hoisted(() => vi.fn())
const NOTE = vi.hoisted(
  () => 'This install calls only a public https:// address: one inside a private network, or plain http://, is refused.',
)
const registry = vi.hoisted(() => {
  const base = {
    chat: true,
    embeddings: false,
    byok: true,
    platform_key: false,
    hosts_vendor_models: false,
    docs_url: null,
    terms_note: null,
    rate_limit_note: null,
  }
  return {
    edition: 'saas',
    providers: [
      { ...base, slug: 'openai', label: 'OpenAI', kind: 'direct', free: false, key_placeholder: 'sk-…', key_optional: false },
      {
        ...base,
        slug: 'own_server',
        label: 'Your own model server',
        kind: 'own',
        free: true,
        key_placeholder: 'Leave empty if your server needs no key',
        endpoint_placeholder: 'https://models.example.com/v1',
        endpoint_note: NOTE,
        setup_note: 'Include /v1 in the address if your server needs it.',
        key_optional: true,
      },
    ],
  }
})

vi.mock('@/lib/api-client', () => ({
  apiClient: {
    get: (path: string) =>
      path === '/api/keys/providers' ? Promise.resolve(registry) : Promise.reject(new Error(`unexpected ${path}`)),
    post: (path: string, body: unknown) => postMock(path, body),
  },
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
type MockSelectProps = { value: string; onValueChange: (value: string) => void; children: React.ReactNode }
type MockWrapperProps = { children: React.ReactNode }
type MockSelectItemProps = { value: string; children: React.ReactNode }
vi.mock('@/components/ui/select', () => ({
  Select: ({ value, onValueChange, children }: MockSelectProps) => (
    <select data-testid="provider-select" value={value} onChange={(e) => onValueChange(e.target.value)}>
      <option value="">Select provider</option>
      {children}
    </select>
  ),
  SelectTrigger: ({ children }: MockWrapperProps) => <>{children}</>,
  SelectValue: () => null,
  SelectContent: ({ children }: MockWrapperProps) => <>{children}</>,
  SelectItem: ({ value, children }: MockSelectItemProps) => <option value={value}>{children}</option>,
}))

import { AddApiKeyDialog } from '../AddApiKeyDialog'
import { resetProviderRegistryCache } from '@/hooks/use-provider-registry'

const PROVIDERS = [
  { value: 'openai', label: 'OpenAI' },
  { value: 'own_server', label: 'Your own model server' },
]

function openDialog(provider: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <AddApiKeyDialog providers={PROVIDERS} />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: /add api key/i }))
  fireEvent.change(screen.getByTestId('provider-select'), { target: { value: provider } })
}

beforeEach(() => {
  resetProviderRegistryCache()
  postMock.mockResolvedValue({
    id: 7,
    provider: 'own_server',
    display_name: null,
    masked_key: '',
    is_active: true,
    last_used_at: null,
    usage_count: 0,
    created_at: '2026-12-02T00:00:00Z',
    validation: { valid: true, message: 'API key is valid', tested_at: '2026-12-02T00:00:00Z' },
  })
})

afterEach(() => {
  cleanup()
  postMock.mockReset()
})

describe('AddApiKeyDialog: your own model server on a shared install (PRD-285 Wave 4)', () => {
  it('asks for a public https:// address and says why under the field', async () => {
    openDialog('own_server')

    const address = await screen.findByLabelText('Address')
    expect(address).toHaveAttribute('placeholder', 'https://models.example.com/v1')
    expect(screen.getByTestId('endpoint-note')).toHaveTextContent(NOTE)
  })

  it('sends the address as typed: the backend guards it', async () => {
    openDialog('own_server')
    fireEvent.change(await screen.findByLabelText('Address'), { target: { value: 'https://models.example.com/v1' } })
    fireEvent.click(screen.getByRole('button', { name: /^add key$/i }))

    await waitFor(() => expect(postMock).toHaveBeenCalled())
    expect(postMock).toHaveBeenCalledWith('/api/keys', {
      provider: 'own_server',
      api_key: '',
      display_name: '',
      base_url: 'https://models.example.com/v1',
    })
  })

  it('shows no address note for a provider whose key takes no address', async () => {
    openDialog('own_server')
    await screen.findByLabelText('Address')
    fireEvent.change(screen.getByTestId('provider-select'), { target: { value: 'openai' } })
    expect(screen.queryByTestId('endpoint-note')).toBeNull()
  })
})
