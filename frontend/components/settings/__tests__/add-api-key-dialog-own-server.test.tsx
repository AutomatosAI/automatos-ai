/**
 * PRD-285 §5.3 (US-106): a key for "Your own model server" may be left empty.
 *
 * The registry marks that provider `key_optional`; the dialog then labels the key field
 * optional, calls the address field "Address", shows the provider's setup note, and saves
 * with an empty key. Every other provider still needs a key before anything is sent.
 *
 * The registry comes from the mocked `apiClient.get` (one stable object), so the hook's own
 * helpers run as they do in the app. The provider <Select> is a native <select>, as in
 * add-api-key-dialog.test.tsx (Radix's listbox needs layout jsdom does not have).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React from 'react'

const postMock = vi.hoisted(() => vi.fn())
const toastError = vi.hoisted(() => vi.fn())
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
    edition: 'local',
    providers: [
      { ...base, slug: 'openai', label: 'OpenAI', kind: 'direct', free: false, key_placeholder: 'sk-…', key_optional: false },
      {
        ...base,
        slug: 'own_server',
        label: 'Your own model server',
        kind: 'own',
        free: true,
        key_placeholder: 'Leave empty if your server takes no key',
        endpoint_placeholder: 'http://model-server:8000/v1',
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
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: toastError } }))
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
    id: 5,
    provider: 'own_server',
    display_name: null,
    masked_key: '',
    is_active: true,
    last_used_at: null,
    usage_count: 0,
    created_at: '2026-12-01T00:00:00Z',
    validation: { valid: true, message: 'Your model server answered.', tested_at: '2026-12-01T00:00:00Z' },
  })
})

afterEach(() => {
  cleanup()
  postMock.mockReset()
  toastError.mockReset()
})

describe('AddApiKeyDialog: your own model server (PRD-285)', () => {
  it('marks the key optional, asks for an Address, shows the setup note, and saves with no key', async () => {
    openDialog('own_server')

    expect(await screen.findByLabelText('API Key (optional)')).toHaveValue('')
    const address = screen.getByLabelText('Address')
    expect(address).toHaveAttribute('placeholder', 'http://model-server:8000/v1')
    expect(screen.queryByLabelText('Endpoint')).toBeNull()
    expect(screen.queryByTestId('endpoint-note')).toBeNull() // local: any address, no public-only note
    expect(screen.getByTestId('provider-notes')).toHaveTextContent('Include /v1 in the address if your server needs it.')

    fireEvent.change(address, { target: { value: ' http://10.0.0.5:8000/v1 ' } })
    fireEvent.click(screen.getByRole('button', { name: /^add key$/i }))

    await waitFor(() => expect(postMock).toHaveBeenCalled())
    expect(toastError).not.toHaveBeenCalled()
    expect(postMock).toHaveBeenCalledWith('/api/keys', {
      provider: 'own_server',
      api_key: '',
      display_name: '',
      base_url: 'http://10.0.0.5:8000/v1',
    })
  })

  it('still refuses an empty key for a provider whose key is not optional', async () => {
    // Wait for the registry (the optional label comes only from it), then pick OpenAI.
    openDialog('own_server')
    await screen.findByLabelText('API Key (optional)')
    fireEvent.change(screen.getByTestId('provider-select'), { target: { value: 'openai' } })

    expect(screen.getByLabelText('API Key')).toHaveValue('')
    fireEvent.click(screen.getByRole('button', { name: /^add key$/i }))

    expect(toastError).toHaveBeenCalledWith('Provider and API key are required')
    expect(postMock).not.toHaveBeenCalled()
  })
})
